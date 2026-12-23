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


if __name__ == "__main__":
    unittest.main()
