#!/usr/bin/env python3
"""Unit tests for scripts/fetch_tee_prices.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_tee_prices as ftp


class TestFetchTeePrices(unittest.TestCase):
    def test_catalog_parsing_and_50pct_batch_derivation(self) -> None:
        def mock_get(url: str):
            if "1214:tee" in url:
                return {"data": {"endpoints": [
                    {"provider_name": "Tinfoil", "pricing": {"prompt": "0.0000006", "completion": "0.00000145", "input_cache_read": "0.00000001"}},
                    {"provider_name": "Chutes", "pricing": {"prompt": "0.00000055", "completion": "0.0000014", "input_cache_read": "0.000000077"}},
                ]}}
            if "1017:tee" in url:
                return {"data": {"endpoints": [
                    {"provider_name": "Near AI", "pricing": {"prompt": "0.0000003", "completion": "0.0000012", "input_cache_read": "0.000000006"}},
                ]}}
            if "1214:batch" in url:
                return {"data": {"endpoints": [
                    {"provider_name": "Morph", "pricing": {"prompt": "0.000000037", "completion": "0.000000144", "input_cache_read": "0.000000001"}},
                ]}}
            if "redpill" in url:
                return {"data": [{"id": "deepseek/deepseek-v4.1-flash-1214", "pricing": {"prompt": "0.0000003", "completion": "0.0000012", "input_cache_read": "0.000000006"}}]}
            return {"data": {"endpoints": []}}

        cat = ftp.fetch_tee_catalog(fetcher=mock_get)
        self.assertEqual(len(cat["tee_providers"]), 4)
        self.assertEqual(cat["errors"], [])
        tinfoil = [p for p in cat["tee_providers"] if p["provider"] == "Tinfoil"][0]
        self.assertAlmostEqual(tinfoil["in_per_m_usd"], 0.60, places=4)
        self.assertAlmostEqual(tinfoil["out_per_m_usd"], 1.45, places=4)
        self.assertAlmostEqual(tinfoil["blended_80_20_per_m_usd"], 0.77, places=4)
        self.assertAlmostEqual(tinfoil["batch_50pct_blended_per_m_usd"], 0.385, places=4)

    def test_subsidy_math_and_markdown(self) -> None:
        prl_doc = {
            "price": {"mean_30d_usd": 1.6104, "window_utc": {"start_date": "2026-11-23", "end_date": "2026-12-23"}},
            "network": {"prl_per_day_per_tmac_s": 0.0086864, "network_hashrate_emac_s": 106.45},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prl.json"
            p.write_text(json.dumps(prl_doc), encoding="utf-8")
            prl = ftp.load_prl_economics(p)
        cat = {
            "tee_providers": [
                {"provider": "Phala", "model": "deepseek/deepseek-v4.1-flash-1214", "source": "RedPill",
                 "in_per_m_usd": 0.30, "out_per_m_usd": 1.20, "cache_per_m_usd": 0.006,
                 "blended_80_20_per_m_usd": 0.48, "batch_50pct_in_per_m_usd": 0.15,
                 "batch_50pct_out_per_m_usd": 0.60, "batch_50pct_blended_per_m_usd": 0.24},
                {"provider": "Tinfoil", "model": "deepseek/deepseek-v4.1-flash-1214:tee", "source": "OpenRouter",
                 "in_per_m_usd": 0.60, "out_per_m_usd": 1.45, "cache_per_m_usd": 0.010,
                 "blended_80_20_per_m_usd": 0.77, "batch_50pct_in_per_m_usd": 0.30,
                 "batch_50pct_out_per_m_usd": 0.725, "batch_50pct_blended_per_m_usd": 0.385},
            ],
            "batch_non_tee": [],
            "reference_sync": [],
            "errors": [],
        }
        sub = ftp.compute_tee_subsidies(cat, prl)
        self.assertGreater(sub["cluster_monthly_net"]["high_75w_hybrid"]["net_usd_mo"], 65.0)
        sc100 = sub["volume_scenarios_80_20"][0]
        self.assertEqual(sc100["monthly_tokens_m"], 100)
        self.assertEqual(sc100["batch_tee_reduction_pct_high"], [100.0, 100.0])
        md = ftp.render_markdown({"timestamp_utc": "2026-12-23T05:15:00Z", "prl_economics": prl, "catalog": cat, "subsidy_analysis": sub})
        self.assertIn("Phala", md)
        self.assertIn("Tinfoil", md)

    def test_self_test(self) -> None:
        ftp.run_self_test()


if __name__ == "__main__":
    unittest.main()
