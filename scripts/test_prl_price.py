#!/usr/bin/env python3
"""Unit tests for scripts/fetch_prl_price.py."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MOD_PATH = Path(__file__).resolve().parent / "fetch_prl_price.py"
SPEC = importlib.util.spec_from_file_location("fetch_prl_price", MOD_PATH)
FPP = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(FPP)


SAMPLE_CMC_LITE = {
    "data": {
        "id": 41876,
        "statistics": {
            "price": 1.479656,
            "priceChangePercentage24h": 5.1915,
        },
    }
}

SAMPLE_CMC_CHART = {
    "data": {
        "points": {
            "1795406400": {"v": [2.10, 17401259.47]},
            "1796011200": {"v": [1.70, 15000000.0]},
            "1796702400": {"v": [1.50, 12000000.0]},
            "1797393600": {"v": [1.40, 11000000.0]},
            "1798000923": {"v": [1.35, 10763678.67]},
            # Malformed/non-positive rows must be ignored gracefully
            "bad_ts": {"v": [99.0]},
            "1798000999": {"v": [-1.0]},
            "1798001000": {"v": []},
        }
    }
}

SAMPLE_PERYN = {
    "pool": {
        "networkHashrate": 106454638141766100000.0,
        "blockRewardPrl": 2076.3231,
        "shareOfNetwork": 0.16906056,
        "networkHeight": 160724,
        "networkDifficulty": 67695915.73,
        "activeWorkersLastHour": 34138,
    }
}


class TestFetchPrlPrice(unittest.TestCase):
    def test_cmc_primary_30d_avg_and_peryn_yield(self):
        def fake_fetch(url, _timeout):
            if "detail/lite" in url:
                return SAMPLE_CMC_LITE
            if "detail/chart?id=41876&range=1M" in url:
                return SAMPLE_CMC_CHART
            if "peryn.ai/api/live" in url:
                return SAMPLE_PERYN
            raise AssertionError(f"Unexpected URL: {url}")

        snap = FPP.collect_prl_snapshot(fetcher=fake_fetch, now_ts=1798001000)
        self.assertEqual(snap["basis"], "30d_avg")
        # Mean of [2.10, 1.70, 1.50, 1.40, 1.35] = 8.05 / 5 = 1.61
        self.assertAlmostEqual(snap["active_price_usd"], 1.61, places=6)
        self.assertAlmostEqual(snap["price_30d"]["avg_usd"], 1.61, places=6)
        self.assertAlmostEqual(snap["price_30d"]["median_usd"], 1.50, places=6)
        self.assertAlmostEqual(snap["price_30d"]["min_usd"], 1.35, places=6)
        self.assertAlmostEqual(snap["price_30d"]["max_usd"], 2.10, places=6)
        self.assertEqual(snap["price_30d"]["samples"], 5)
        self.assertEqual(snap["price_30d"]["window_days"], 30)
        self.assertEqual(snap["price_30d"]["start_date"], "2026-11-23")
        self.assertEqual(snap["price_30d"]["end_date"], "2026-12-23")
        self.assertEqual(snap["price_30d"]["window_range"], "2026-11-23..2026-12-23")
        self.assertEqual(snap["price_30d"]["cmc_id"], 41876)

        # Spot preserved separately from 30d avg
        self.assertAlmostEqual(snap["spot"]["price_usd"], 1.479656, places=6)
        self.assertAlmostEqual(snap["spot"]["change_24h_pct"], 5.1915, places=4)

        # Peryn yield uses active 30d avg price
        net = snap["network"]
        self.assertEqual(net["network_height"], 160724)
        expected_prl_per_tmac = (1e12 / 106454638141766100000.0) * ((86400.0 / 194.0) * 2076.3231)
        self.assertAlmostEqual(net["prl_per_day_per_tmac"], expected_prl_per_tmac, places=7)
        self.assertAlmostEqual(net["usd_per_day_per_tmac"], expected_prl_per_tmac * 1.61, places=7)

        # Workload & per-TF USD estimates at 30d avg price
        wl = snap["workload_estimates"]
        self.assertIsNotNone(wl)
        expected_prl_per_tf = expected_prl_per_tmac / 172800.0
        self.assertAlmostEqual(wl["usd_per_1m_tf"], expected_prl_per_tf * 1_000_000.0 * 1.61, places=5)
        self.assertAlmostEqual(wl["est_64k_236tf_per_1k_reqs_usd"], round(236_000.0 * expected_prl_per_tf * 1.61, 4), places=4)
        self.assertAlmostEqual(wl["est_92k_346tf_per_1k_reqs_usd"], round(346_000.0 * expected_prl_per_tf * 1.61, 4), places=4)
        self.assertAlmostEqual(wl["est_256k_1005tf_per_1k_reqs_usd"], round(1_005_000.0 * expected_prl_per_tf * 1.61, 4), places=4)
        self.assertAlmostEqual(wl["est_44tfs_monthly_gross_usd"], round(22.0 * expected_prl_per_tmac * 30.0 * 1.61, 2), places=2)
        self.assertAlmostEqual(wl["est_260tmac_18h_monthly_gross_usd"], round(260.0 * 0.75 * expected_prl_per_tmac * 30.0 * 1.61, 2), places=2)
        self.assertEqual(snap["errors"], [])

    def test_coingecko_fallback_when_cmc_chart_fails(self):
        def fake_fetch(url, _timeout):
            if "detail/lite" in url:
                return SAMPLE_CMC_LITE
            if "detail/chart" in url:
                raise RuntimeError("CMC rate limited")
            if "coingecko.com" in url:
                return {
                    "prices": [
                        [1795406400000, 1.90],
                        [1796702400000, 1.60],
                        [1798000923000, 1.30],
                    ]
                }
            if "peryn.ai/api/live" in url:
                return SAMPLE_PERYN
            raise AssertionError(f"Unexpected URL: {url}")

        snap = FPP.collect_prl_snapshot(fetcher=fake_fetch, now_ts=1798001000)
        self.assertEqual(snap["basis"], "30d_avg")
        self.assertAlmostEqual(snap["active_price_usd"], 1.60, places=6)
        self.assertIn("CoinGecko", snap["price_30d"]["source"])
        self.assertEqual(snap["price_30d"]["samples"], 3)
        self.assertEqual(snap["price_30d"]["window_range"], "2026-11-23..2026-12-23")
        self.assertTrue(any("cmc_chart_1m" in e for e in snap["errors"]))

    def test_spot_fallback_when_all_30d_sources_fail(self):
        def fake_fetch(url, _timeout):
            if "coinbase.com" in url:
                return {"data": {"amount": "1.52"}}
            if "peryn.ai/api/live" in url:
                return SAMPLE_PERYN
            raise RuntimeError("upstream unavailable")

        snap = FPP.collect_prl_snapshot(fetcher=fake_fetch, now_ts=1798001000)
        self.assertEqual(snap["basis"], "spot")
        self.assertAlmostEqual(snap["active_price_usd"], 1.52, places=6)
        self.assertIsNone(snap["price_30d"])
        self.assertIn("Coinbase", snap["spot"]["source"])
        self.assertAlmostEqual(
            snap["network"]["usd_per_day_per_tmac"],
            snap["network"]["prl_per_day_per_tmac"] * 1.52,
            places=7,
        )

    def test_markdown_and_cli_out_write(self):
        def fake_fetch(url, _timeout):
            if "detail/lite" in url:
                return SAMPLE_CMC_LITE
            if "detail/chart" in url:
                return SAMPLE_CMC_CHART
            if "peryn.ai/api/live" in url:
                return SAMPLE_PERYN
            raise AssertionError(f"Unexpected URL: {url}")

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "prl_price_30d.json"
            buf = io.StringIO()
            with mock.patch.object(FPP, "fetch_json", side_effect=fake_fetch), contextlib.redirect_stdout(buf):
                rc = FPP.main(["--out", str(out_file), "--markdown"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_file.exists())
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["basis"], "30d_avg")
            self.assertAlmostEqual(saved["active_price_usd"], 1.61, places=6)

            md = buf.getvalue()
            self.assertIn("30-day average `PRL` price", md)
            self.assertIn("2026-11-23..2026-12-23", md)
            self.assertIn("$1.6100", md)
            self.assertIn("Med (<=70C, Rec)", md)
            self.assertIn("Key Workload & Per-TF Gross USD Estimates", md)
            self.assertIn("236,000 TF", md)
            self.assertIn("346,000 TF", md)
            self.assertIn("1,005,000 TF", md)
            self.assertIn("44 TF/s", md)
            self.assertIn("260 T-MAC/s", md)

    def test_self_test_entrypoint(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(FPP.main(["--self-test"]), 0)
        self.assertIn("OK", buf.getvalue())

    def test_duplex_margin_and_exact_workload_math(self):
        # Exact numbers from benchmarks/prl_price_30d.json snapshot
        net = {"prl_per_day_per_tmac": 0.0087986}
        wl = FPP.compute_workload_estimates(net, 1.609441, kwh_rate=0.145)
        self.assertIsNotNone(wl)
        assert wl is not None
        prl_per_tf = 0.0087986 / 172800.0
        expected_prl_1m = prl_per_tf * 1_000_000.0
        expected_usd_1m = expected_prl_1m * 1.609441
        expected_elec_1m = (1_000_000.0 * 0.447 / 3_600_000.0) * 0.145
        expected_net_1m = expected_usd_1m - expected_elec_1m
        expected_margin = (expected_net_1m / expected_usd_1m) * 100.0

        self.assertAlmostEqual(wl["prl_per_1m_tf"], expected_prl_1m, places=6)
        self.assertAlmostEqual(wl["usd_per_1m_tf"], expected_usd_1m, places=6)
        self.assertAlmostEqual(wl["duplex_elec_usd_per_1m_tf"], expected_elec_1m, places=6)
        self.assertAlmostEqual(wl["duplex_net_usd_per_1m_tf"], expected_net_1m, places=6)
        self.assertAlmostEqual(wl["duplex_margin_pct"], 78.03, places=2)
        self.assertAlmostEqual(wl["duplex_margin_pct"], expected_margin, places=2)
        self.assertAlmostEqual(wl["est_64k_236tf_per_1k_reqs_usd"], 0.0193, places=4)
        self.assertAlmostEqual(wl["est_92k_346tf_per_1k_reqs_usd"], 0.0284, places=4)
        self.assertAlmostEqual(wl["est_256k_1005tf_per_1k_reqs_usd"], 0.0824, places=4)
        self.assertAlmostEqual(wl["est_44tfs_monthly_gross_usd"], 9.35, places=2)
        self.assertAlmostEqual(wl["est_260tmac_18h_monthly_gross_usd"], 82.84, places=2)
        self.assertAlmostEqual(wl["est_260tmac_24h_monthly_gross_usd"], 110.45, places=2)

        # Missing prl_per_day_per_tmac (e.g. typo key prl_per_day_per_tmac_s) must return None, not fallback
        self.assertIsNone(FPP.compute_workload_estimates({"prl_per_day_per_tmac_s": 0.0087986}, 1.609441))

        with self.assertRaises(ValueError):
            FPP.compute_workload_estimates(net, 1.609441, kwh_rate=-0.01)

    def test_committed_prl_price_30d_json_key_and_math_contract(self):
        prl_json = Path(__file__).resolve().parent.parent / "benchmarks" / "prl_price_30d.json"
        if not prl_json.exists():
            self.skipTest("benchmarks/prl_price_30d.json not present")
        doc = json.loads(prl_json.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["basis"], "30d_avg")
        self.assertAlmostEqual(doc["active_price_usd"], doc["price_30d"]["avg_usd"], places=6)
        # Recompute network yield from raw network_hashrate_mac_s and block_reward_prl
        net = doc["network"]
        recomp = FPP.parse_peryn_live(
            {
                "pool": {
                    "networkHashrate": net["network_hashrate_mac_s"],
                    "blockRewardPrl": net["block_reward_prl"],
                    "networkHeight": net["network_height"],
                }
            },
            active_price_usd=doc["active_price_usd"],
        )
        self.assertAlmostEqual(net["prl_per_day_per_tmac"], recomp["prl_per_day_per_tmac"], places=8)
        self.assertAlmostEqual(net["usd_per_day_per_tmac"], recomp["usd_per_day_per_tmac"], places=8)
        recomp_wl = FPP.compute_workload_estimates(net, doc["active_price_usd"])
        assert recomp_wl is not None
        for key in (
            "prl_per_1m_tf",
            "usd_per_1m_tf",
            "est_64k_236tf_per_1k_reqs_usd",
            "est_92k_346tf_per_1k_reqs_usd",
            "est_256k_1005tf_per_1k_reqs_usd",
            "est_44tfs_monthly_gross_usd",
            "est_260tmac_18h_monthly_gross_usd",
            "est_260tmac_24h_monthly_gross_usd",
        ):
            self.assertAlmostEqual(doc["workload_estimates"][key], recomp_wl[key], places=6, msg=f"mismatch on {key}")

    def test_parsers_reject_missing_or_invalid_required_fields(self):
        with self.assertRaises(ValueError):
            FPP.parse_peryn_live({"pool": {"blockRewardPrl": 2000.0}})
        with self.assertRaises(ValueError):
            FPP.parse_peryn_live({"pool": {"networkHashrate": 0, "blockRewardPrl": 2000.0}})
        with self.assertRaises(ValueError):
            FPP.parse_peryn_live({"pool": {"networkHashrate": "bad", "blockRewardPrl": 2000.0}})
        with self.assertRaises(ValueError):
            FPP.parse_cmc_lite({"data": {"id": 41876, "statistics": {"price": 0}}})
        with self.assertRaises(ValueError):
            FPP.parse_coinbase_spot({"data": {"amount": "-1.0"}})


if __name__ == "__main__":
    unittest.main()
