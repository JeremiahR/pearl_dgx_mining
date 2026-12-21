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
        c = pw.WatchdogController(profile="med")  # target <= 70C, seed=45%, max=85%, deadband [68, 71]
        # Cool cluster (64C < 68C) -> automatically ramps UP power % to harvest free hashrate!
        pct, chg = c.step_thermal({"spark-1": 60.0, "spark-3": 64.0}, 100.0)
        self.assertTrue(chg)
        self.assertGreater(pct, 45)
        self.assertEqual(c.thermal_state, "ramping")

        # Inside deadband [68C, 71C] -> locks steady with zero oscillation!
        locked_pct = pct
        pct2, chg2 = c.step_thermal({"spark-1": 65.0, "spark-3": 69.5}, 110.0)
        self.assertEqual(pct2, locked_pct)
        self.assertFalse(chg2)
        self.assertEqual(c.thermal_state, "locked")

        # Warms above 71C (74C) -> proportionally steps DOWN!
        pct3, chg3 = c.step_thermal({"spark-1": 67.0, "spark-3": 74.0}, 120.0)
        self.assertTrue(chg3)
        self.assertLess(pct3, locked_pct)
        self.assertEqual(c.thermal_state, "cooling")

    def test_critical_cutoff(self):
        c = pw.WatchdogController(profile="high")  # target <= 78C, crit 84C
        pct, chg = c.step_thermal({"spark-1": 70.0, "spark-3": 84.5}, 200.0)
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
        c = pw.WatchdogController(stale_job_s=150.0, gw_disconnect_s=60.0, gw_restart_cooldown_s=300.0)
        heal, _ = c.check_gateway_heal({"connected": True, "job_age_s": 25.0, "ts": 1000}, 1005.0)
        self.assertFalse(heal)
        heal, reason = c.check_gateway_heal({"connected": True, "job_age_s": 185.0, "ts": 1000}, 1005.0)
        self.assertTrue(heal)
        self.assertIn("stale", reason)
        heal, _ = c.check_gateway_heal({"connected": True, "job_age_s": 195.0, "ts": 1000}, 1020.0)
        self.assertFalse(heal)


if __name__ == "__main__":
    unittest.main()
