#!/usr/bin/env python3
"""Unit tests for closed-loop thermal-target Pearl watchdog & self-healing state machine."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "pearl_watchdog", Path(__file__).resolve().parent / "pearl-watchdog.py"
)
pw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pw)


class TestWatchdogController(unittest.TestCase):
    def test_thermal_profiles_and_med_recommended(self):
        self.assertEqual(pw.PROFILES["low"]["target_temp_c"], 62.0)
        self.assertEqual(pw.PROFILES["med"]["target_temp_c"], 70.0)
        self.assertEqual(pw.PROFILES["high"]["target_temp_c"], 78.0)
        self.assertTrue(pw.PROFILES["med"]["recommended"])

    def test_closed_loop_ramps_up_locks_and_cools_down(self):
        c = pw.WatchdogController(profile="med", adjust_cooldown_s=15.0)  # target <= 70C, deadband [67.5, 71.5]
        # Cool cluster (64C < 67.5C) -> ramps UP power % smoothly
        pct, chg = c.step_thermal({"spark-1": 60.0, "spark-3": 64.0}, 100.0)
        self.assertTrue(chg)
        self.assertGreater(pct, 45)
        self.assertEqual(c.thermal_state, "ramping")

        # Inside deadband [67.5C, 71.5C] -> locks steady with zero oscillation!
        locked_pct = pct
        pct2, chg2 = c.step_thermal({"spark-1": 65.0, "spark-3": 69.5}, 120.0)
        self.assertEqual(pct2, locked_pct)
        self.assertFalse(chg2)
        self.assertEqual(c.thermal_state, "locked")

        # Warms above 71.5C (74C) after cooldown -> steps DOWN gently!
        pct3, chg3 = c.step_thermal({"spark-1": 67.0, "spark-3": 74.0}, 140.0)
        self.assertTrue(chg3)
        self.assertLess(pct3, locked_pct)
        self.assertEqual(c.thermal_state, "cooling")

        # Derivative damping: if already cooling (74C -> 73.0C, slope -1.0C), hold steady!
        pct4, chg4 = c.step_thermal({"spark-1": 66.0, "spark-3": 73.0}, 165.0)
        self.assertEqual(pct4, pct3)
        self.assertFalse(chg4)
        self.assertEqual(c.thermal_state, "cooling_hold")

    def test_inference_active_freezes_idle_pct_and_grace_period(self):
        c = pw.WatchdogController(profile="med", post_infer_grace_s=25.0)
        # During active LLM prefill (76C > 70C), freeze effective_pct instead of ratcheting to 0%
        pct, chg = c.step_thermal({"spark-1": 72.0, "spark-3": 76.0}, 200.0, infer_active=True)
        self.assertEqual(pct, 45)
        self.assertFalse(chg)
        self.assertEqual(c.thermal_state, "infer_yield")
        # Immediately after inference (10s < 25s grace), hold while residual prefill heat settles
        pct2, chg2 = c.step_thermal({"spark-1": 71.0, "spark-3": 75.5}, 210.0, infer_active=False)
        self.assertEqual(pct2, 45)
        self.assertFalse(chg2)
        self.assertEqual(c.thermal_state, "post_infer_cool")

    def test_critical_cutoff(self):
        c = pw.WatchdogController(profile="high")  # target <= 78C, crit 84C
        pct, chg = c.step_thermal({"spark-1": 70.0, "spark-3": 84.5}, 200.0, infer_active=True)
        self.assertEqual(pct, 0)
        self.assertTrue(chg)
        self.assertEqual(c.thermal_state, "critical_cutoff")

    def test_manual_pct_override_holds_until_crit(self):
        c = pw.WatchdogController(profile="med")
        c.apply_manual_pct(30, 300.0)
        self.assertEqual(c.mode, "manual")
        pct, chg = c.step_thermal({"spark-1": 55.0, "spark-3": 62.0}, 310.0)
        self.assertEqual(pct, 30)
        self.assertFalse(chg)

    def test_gateway_self_heal_stale_and_cooldown(self):
        c = pw.WatchdogController(stale_job_s=480.0, gw_disconnect_s=60.0, gw_restart_cooldown_s=300.0)
        # Normal Pearl block time (~194s, up to 350s) must NOT trigger a false gateway restart!
        heal, _ = c.check_gateway_heal({"connected": True, "job_age_s": 240.0, "ts": 1000}, 1005.0)
        self.assertFalse(heal)
        heal, reason = c.check_gateway_heal({"connected": True, "job_age_s": 510.0, "ts": 1000}, 1005.0)
        self.assertTrue(heal)
        self.assertIn("stale", reason)
        heal, _ = c.check_gateway_heal({"connected": True, "job_age_s": 520.0, "ts": 1000}, 1020.0)
        self.assertFalse(heal)

    def test_memory_guard_and_infer_gateway_heal(self):
        c = pw.WatchdogController(profile="med", min_mem_gib=2.0, gw_disconnect_s=60.0)
        # Drop below 2.0 GiB MemAvailable -> immediately pause idle mining to protect LLM engine
        pct, chg = c.step_thermal(
            {"spark-1": 65.0, "spark-2": 64.0}, 500.0, min_mem_avail_gib=1.6, mem_tight_host="spark-2"
        )
        self.assertEqual(pct, 0)
        self.assertTrue(chg)
        self.assertEqual(c.thermal_state, "mem_guard")
        # Stay paused inside hysteresis band [2.0, 3.0) GiB
        pct2, chg2 = c.step_thermal(
            {"spark-1": 60.0, "spark-2": 60.0}, 530.0, min_mem_avail_gib=2.4, mem_tight_host="spark-2"
        )
        self.assertEqual(pct2, 0)
        self.assertFalse(chg2)
        # Once >= 3.0 GiB, resumes ramping smoothly
        pct3, chg3 = c.step_thermal(
            {"spark-1": 60.0, "spark-2": 60.0}, 560.0, min_mem_avail_gib=4.5, mem_tight_host="spark-2"
        )
        self.assertGreater(pct3, 0)
        self.assertTrue(chg3)

        # Testnet2 infer gateway self-heal after >= 60s disconnect
        heal, _ = c.check_infer_gateway_heal({"infer_network": "testnet2", "infer_gateway_connected": False}, 1000.0)
        self.assertFalse(heal)
        heal2, reason2 = c.check_infer_gateway_heal(
            {"infer_network": "testnet2", "infer_gateway_connected": False}, 1065.0
        )
        self.assertTrue(heal2)
        self.assertIn("testnet2", reason2)

    def test_vision_self_heal_cuda_oom_and_cooldown(self):
        c = pw.WatchdogController(profile="med", vision_unhealthy_s=30.0, vision_restart_cooldown_s=180.0)
        heal0, _ = c.check_vision_heal(False, "CUDA error: out of memory", 1000.0)
        self.assertFalse(heal0)
        heal1, reason1 = c.check_vision_heal(False, "CUDA error: out of memory", 1035.0)
        self.assertTrue(heal1)
        self.assertIn("CUDA error: out of memory", reason1)
        self.assertEqual(c.vision_restarts, 1)
        # Cooldown prevents thrashing
        c.check_vision_heal(False, "CUDA error: out of memory", 1050.0)
        heal2, _ = c.check_vision_heal(False, "CUDA error: out of memory", 1100.0)
        self.assertFalse(heal2)
        # Recovery clears timer
        c.check_vision_heal(True, "", 1150.0)
        self.assertEqual(c.vision_unhealthy_since, 0.0)


if __name__ == "__main__":
    unittest.main()
