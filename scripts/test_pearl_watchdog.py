#!/usr/bin/env python3
"""Unit tests for Pearl thermal-aware watchdog controller & self-healing state machine."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "pearl_watchdog", Path(__file__).resolve().parent / "pearl-watchdog.py"
)
pw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pw)


class TestWatchdogController(unittest.TestCase):
    def test_profiles_exist_and_med_recommended(self):
        self.assertIn("off", pw.PROFILES)
        self.assertIn("low", pw.PROFILES)
        self.assertIn("med", pw.PROFILES)
        self.assertIn("high", pw.PROFILES)
        self.assertTrue(pw.PROFILES["med"]["recommended"])
        self.assertEqual(pw.PROFILES["med"]["target_pct"], 45)

    def test_thermal_backoff_and_hysteresis_recovery(self):
        c = pw.WatchdogController(profile="med")  # target=45%, warn=75C, crit=82C, hyst=5C
        # Cool cluster -> stays at 45%
        pct, chg = c.step_thermal({"spark-1": 62.0, "spark-3": 71.0}, 100.0)
        self.assertEqual(pct, 45)
        self.assertFalse(chg)
        self.assertEqual(c.thermal_state, "warm")

        # spark-3 hits warn (75C) -> steps down 45 -> 35%
        pct, chg = c.step_thermal({"spark-1": 64.0, "spark-3": 76.0}, 110.0)
        self.assertEqual(pct, 35)
        self.assertTrue(chg)
        self.assertEqual(c.thermal_state, "throttled")

        # spark-3 cools to 72C (inside deadband [70, 75)) -> holds at 35% (no oscillation!)
        pct, chg = c.step_thermal({"spark-1": 62.0, "spark-3": 72.0}, 120.0)
        self.assertEqual(pct, 35)
        self.assertFalse(chg)
        self.assertEqual(c.thermal_state, "warm_hold")

        # spark-3 cools to 69.5C (<= 70C) -> recovers +5% to 40%
        pct, chg = c.step_thermal({"spark-1": 60.0, "spark-3": 69.5}, 130.0)
        self.assertEqual(pct, 40)
        self.assertTrue(chg)
        self.assertEqual(c.thermal_state, "recovering")

        # Next cool tick -> back to target 45%
        pct, chg = c.step_thermal({"spark-1": 60.0, "spark-3": 69.0}, 140.0)
        self.assertEqual(pct, 45)
        self.assertTrue(chg)

    def test_critical_cutoff(self):
        c = pw.WatchdogController(profile="high")  # target=100%, warn=80C, crit=84C
        pct, chg = c.step_thermal({"spark-1": 70.0, "spark-3": 84.5}, 200.0)
        self.assertEqual(pct, 0)
        self.assertTrue(chg)
        self.assertEqual(c.thermal_state, "critical_cutoff")

    def test_manual_pct_override_does_not_fight_user(self):
        c = pw.WatchdogController(profile="med")
        c.apply_manual_pct(30, 300.0)
        self.assertEqual(c.target_pct, 30)
        self.assertEqual(c.effective_pct, 30)
        pct, chg = c.step_thermal({"spark-1": 55.0, "spark-3": 62.0}, 310.0)
        self.assertEqual(pct, 30)
        self.assertFalse(chg)

    def test_gateway_self_heal_stale_and_cooldown(self):
        c = pw.WatchdogController(stale_job_s=150.0, gw_disconnect_s=60.0, gw_restart_cooldown_s=300.0)
        # Healthy gateway -> no restart
        heal, _ = c.check_gateway_heal({"connected": True, "job_age_s": 25.0, "ts": 1000}, 1005.0)
        self.assertFalse(heal)
        # Stale job > 150s -> restart triggered!
        heal, reason = c.check_gateway_heal({"connected": True, "job_age_s": 185.0, "ts": 1000}, 1005.0)
        self.assertTrue(heal)
        self.assertIn("stale", reason)
        self.assertEqual(c.gw_restarts, 1)
        # Immediate retry within 300s cooldown -> suppressed
        heal, _ = c.check_gateway_heal({"connected": True, "job_age_s": 195.0, "ts": 1000}, 1020.0)
        self.assertFalse(heal)


if __name__ == "__main__":
    unittest.main()
