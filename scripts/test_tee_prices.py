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
        self.assertAlmostEqual(tinfoil["batch_50pct_blended_80_20_per_m_usd"], 0.385, places=4)

    def test_70pct_busy_provider_pass_through_and_markdown(self) -> None:
        prl_doc = {
            "active_price_usd": 1.609441,
            "price_30d": {
                "avg_usd": 1.609441,
                "start_date": "2026-11-23",
                "end_date": "2026-12-23",
                "window_range": "2026-11-23..2026-12-23",
            },
            "network": {"prl_per_day_per_tmac": 0.0087986, "network_hashrate_emac_s": 105.0918},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prl.json"
            p.write_text(json.dumps(prl_doc), encoding="utf-8")
            prl = ftp.load_prl_economics(p)
        self.assertAlmostEqual(prl["prl_30d_avg_usd"], 1.609441, places=6)
        self.assertAlmostEqual(prl["prl_day_per_tmac_s"], 0.0087986, places=7)
        self.assertAlmostEqual(prl["network_emac_s"], 105.09, places=2)
        self.assertEqual(prl["prl_window_range"], "2026-11-23..2026-12-23")
        cat = {
            "tee_providers": [
                {"provider": "Phala", "model": "deepseek/deepseek-v4.1-flash-1214", "source": "RedPill",
                 "in_per_m_usd": 0.30, "out_per_m_usd": 1.20, "cache_per_m_usd": 0.006,
                 "blended_80_20_per_m_usd": 0.48, "batch_50pct_in_per_m_usd": 0.15,
                 "batch_50pct_out_per_m_usd": 0.60, "batch_50pct_blended_80_20_per_m_usd": 0.24,
                 "batch_50pct_blended_95_5_per_m_usd": 0.1725},
                {"provider": "Tinfoil", "model": "deepseek/deepseek-v4.1-flash-1214:tee", "source": "OpenRouter",
                 "in_per_m_usd": 0.60, "out_per_m_usd": 1.45, "cache_per_m_usd": 0.010,
                 "blended_80_20_per_m_usd": 0.77, "batch_50pct_in_per_m_usd": 0.30,
                 "batch_50pct_out_per_m_usd": 0.725, "batch_50pct_blended_80_20_per_m_usd": 0.385,
                 "batch_50pct_blended_95_5_per_m_usd": 0.32125},
            ],
            "batch_non_tee": [],
            "reference_sync": [],
            "errors": [],
        }
        sub = ftp.compute_provider_pass_through(cat, prl)
        dpt = sub["direct_per_token_v4_fp8_100pct_busy"]
        self.assertAlmostEqual(dpt["gross_usd_per_1m_input"], 0.000305, places=6)
        self.assertAlmostEqual(dpt["elec_usd_per_1m_input"], 0.000067, places=6)
        self.assertAlmostEqual(dpt["net_usd_per_1m_input"], 0.000238, places=6)
        self.assertAlmostEqual(dpt["duplex_margin_pct"], 78.03, places=2)
        r70 = [r for r in sub["provider_utilization_models"][0]["utilization_rows"] if r["busy_pct"] == 70][0]
        self.assertAlmostEqual(r70["tokens_served_m_mo"], 2107.4, delta=1.0)
        self.assertAlmostEqual(r70["pass_through_discount_per_m_usd"], 0.0124, delta=0.0002)
        self.assertAlmostEqual(r70["batch_tee_discount_pct_range"][0], 3.21, delta=0.05)
        self.assertAlmostEqual(r70["batch_tee_discount_pct_range"][1], 5.15, delta=0.05)
        md = ftp.render_markdown({"timestamp_utc": "2026-12-23T05:25:00Z", "prl_economics": prl, "catalog": cat, "subsidy_analysis": sub})
        self.assertIn("70% busy / 30% idle", md)
        self.assertIn("Tinfoil", md)
        self.assertIn("$0.145/kWh", md)

        # Custom kwh_rate propagates into both JSON assumptions and rendered Markdown
        sub_20 = ftp.compute_provider_pass_through(cat, prl, kwh_rate=0.20)
        md_20 = ftp.render_markdown({"timestamp_utc": "2026-12-23T05:25:00Z", "kwh_rate_usd": 0.20, "prl_economics": prl, "catalog": cat, "subsidy_analysis": sub_20})
        self.assertIn("$0.200/kWh", md_20)
        self.assertNotIn("$0.145/kWh", md_20)

    def test_reads_real_prl_price_30d_schema_without_fallback(self) -> None:
        if ftp.DEFAULT_PRL_JSON.exists():
            raw = json.loads(ftp.DEFAULT_PRL_JSON.read_text(encoding="utf-8"))
            prl = ftp.load_prl_economics(ftp.DEFAULT_PRL_JSON)
            self.assertAlmostEqual(
                prl["prl_30d_avg_usd"],
                float(raw["price_30d"]["avg_usd"]),
                places=6,
            )
            self.assertEqual(prl["prl_window_range"], raw["price_30d"]["window_range"])
            self.assertAlmostEqual(
                prl["prl_day_per_tmac_s"],
                float(raw["network"]["prl_per_day_per_tmac"]),
                places=8,
            )
            self.assertAlmostEqual(
                prl["network_emac_s"],
                round(float(raw["network"]["network_hashrate_emac_s"]), 2),
                places=2,
            )

    def test_strict_schema_validation_rejects_typos_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            missing = td_path / "does_not_exist.json"
            with self.assertRaises(FileNotFoundError):
                ftp.load_prl_economics(missing)
            offline = ftp.load_prl_economics(missing, allow_offline_defaults=True)
            self.assertTrue(offline.get("offline_default"))

            # Typo key prl_per_day_per_tmac_s MUST fail instead of silently falling back
            typo_doc = {
                "active_price_usd": 1.61,
                "price_30d": {"avg_usd": 1.61, "start_date": "2026-11-23", "end_date": "2026-12-23"},
                "network": {"prl_per_day_per_tmac_s": 0.0087986, "network_hashrate_emac_s": 105.09},
            }
            p_typo = td_path / "typo.json"
            p_typo.write_text(json.dumps(typo_doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                ftp.load_prl_economics(p_typo)

            # Missing price MUST fail (no silent 1.6104 fallback)
            no_price = {
                "price_30d": {"start_date": "2026-11-23", "end_date": "2026-12-23"},
                "network": {"prl_per_day_per_tmac": 0.0087986, "network_hashrate_emac_s": 105.09},
            }
            p_np = td_path / "no_price.json"
            p_np.write_text(json.dumps(no_price), encoding="utf-8")
            with self.assertRaises(ValueError):
                ftp.load_prl_economics(p_np)

            # Missing dates MUST fail (no silent 2026-11-23..2026-12-23 fallback)
            no_dates = {
                "price_30d": {"avg_usd": 1.61},
                "network": {"prl_per_day_per_tmac": 0.0087986, "network_hashrate_emac_s": 105.09},
            }
            p_nd = td_path / "no_dates.json"
            p_nd.write_text(json.dumps(no_dates), encoding="utf-8")
            with self.assertRaises(ValueError):
                ftp.load_prl_economics(p_nd)

            # Missing network_hashrate_emac_s MUST fail
            no_emac = {
                "price_30d": {"avg_usd": 1.61, "window_range": "2026-11-23..2026-12-23"},
                "network": {"prl_per_day_per_tmac": 0.0087986},
            }
            p_ne = td_path / "no_emac.json"
            p_ne.write_text(json.dumps(no_emac), encoding="utf-8")
            with self.assertRaises(ValueError):
                ftp.load_prl_economics(p_ne)

            # Spot-only snapshot (price_30d is None) uses active_price_usd + fetched_at_utc date
            spot_doc = {
                "basis": "spot",
                "fetched_at_utc": "2026-12-23T05:00:00Z",
                "active_price_usd": 1.50,
                "price_30d": None,
                "network": {"prl_per_day_per_tmac": 0.0088, "network_hashrate_emac_s": 105.0},
            }
            p_spot = td_path / "spot.json"
            p_spot.write_text(json.dumps(spot_doc), encoding="utf-8")
            prl_spot = ftp.load_prl_economics(p_spot)
            self.assertAlmostEqual(prl_spot["prl_30d_avg_usd"], 1.50, places=6)
            self.assertEqual(prl_spot["prl_window_range"], "spot 2026-12-23")

            # Empty tee_providers MUST fail (no silent $0.30..$0.60 default prices)
            with self.assertRaises(ValueError):
                ftp.compute_provider_pass_through({"tee_providers": []}, prl_spot)

    def test_measured_constants_match_committed_benchmarks(self) -> None:
        report = ftp.verify_measured_constants()
        self.assertEqual(len(report), 6)
        self.assertAlmostEqual(report["DUPLEX_J_PER_TF"]["measured"], 0.4471, places=3)
        self.assertAlmostEqual(report["MEASURED_IDLE_TMAC_S"]["measured"], 259.585, places=2)
        self.assertAlmostEqual(report["MEASURED_IDLE_DW_KW"]["measured"], 0.23823, places=4)
        self.assertAlmostEqual(report["MEASURED_DECODE_TOK_S"]["measured"], 251.99, places=2)

    def test_self_test(self) -> None:
        ftp.run_self_test()


if __name__ == "__main__":
    unittest.main()
