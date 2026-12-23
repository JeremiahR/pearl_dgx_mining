#!/usr/bin/env python3
"""Comprehensive unit tests for all JSON-backed SVG chart generators:
  - scripts/gen_viability_chart.py   -> assets/inference-mining-viability.svg
  - scripts/gen_economics_chart.py   -> assets/daily-yield-economics-4x-spark.svg
  - scripts/gen_release_charts.py    -> assets/release-progression.svg,
                                        assets/efficiency-progression.svg

Verifies:
  1. Exact mathematical formulas against committed benchmarks/*.json
  2. Cross-generator numerical consistency
  3. Strict schema validation with ZERO silent fallbacks
  4. Full dynamic recomputation under synthetic inputs (zero hardcoded numbers)
  5. XML validity of all generated and committed SVGs
  6. Byte-for-byte freshness of committed SVGs vs generators
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPTS_DIR.parent
BENCH_DIR = ROOT_DIR / "benchmarks"
ASSETS_DIR = ROOT_DIR / "assets"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gen_economics_chart
import gen_release_charts
import gen_viability_chart


def _copy_benchmarks(dst: Path) -> None:
    for src in BENCH_DIR.glob("*.json"):
        shutil.copy2(src, dst / src.name)


class TestViabilityChartGenerator(unittest.TestCase):
    def test_exact_viability_formulas_against_committed_json(self) -> None:
        m = gen_viability_chart.compute_viability_metrics(BENCH_DIR)
        prl = json.loads((BENCH_DIR / "prl_price_30d.json").read_text(encoding="utf-8"))
        tee = json.loads((BENCH_DIR / "tee_prices_live.json").read_text(encoding="utf-8"))
        b1 = json.loads((BENCH_DIR / "goal10_modeA_1_stock_mia.json").read_text(encoding="utf-8"))
        b3 = json.loads((BENCH_DIR / "goal10_modeA_3_pearl_opt_only.json").read_text(encoding="utf-8"))

        p_now = prl["active_price_usd"]
        h_now = prl["network"]["network_hashrate_emac_s"]
        daily_prl = prl["network"]["daily_network_prl"]
        kwh = tee["kwh_rate_usd"]
        k_coeff = 0.5 * (daily_prl / 86400.0)

        self.assertAlmostEqual(m["p_now"], p_now, places=6)
        self.assertAlmostEqual(m["h_now"], h_now, places=6)
        self.assertAlmostEqual(m["k_coeff"], k_coeff, places=6)
        self.assertAlmostEqual(m["duplex_j_per_tf"], 0.447123, places=4)
        self.assertAlmostEqual(m["idle_j_per_tf"], 0.582374, places=4)

        expected_elec_dup = (m["duplex_j_per_tf"] * 1e6 / 3.6e6) * kwh
        expected_elec_idle = (m["idle_j_per_tf"] * 1e6 / 3.6e6) * kwh
        expected_usd_mtf = k_coeff * (p_now / h_now)
        expected_margin = (1.0 - expected_elec_dup / expected_usd_mtf) * 100.0

        self.assertAlmostEqual(m["elec_duplex_per_mtf"], expected_elec_dup, places=8)
        self.assertAlmostEqual(m["elec_idle_per_mtf"], expected_elec_idle, places=8)
        self.assertAlmostEqual(m["usd_per_mtf_now"], expected_usd_mtf, places=8)
        self.assertAlmostEqual(m["usd_per_mtf_now"], prl["workload_estimates"]["usd_per_1m_tf"], places=4)
        self.assertAlmostEqual(m["duplex_margin_pct"], expected_margin, places=6)

        # Breakeven prices at current H
        self.assertAlmostEqual(m["p_duplex_be_now"], expected_elec_dup / k_coeff * h_now, places=8)
        self.assertAlmostEqual(m["p_idle_be_now"], expected_elec_idle / k_coeff * h_now, places=8)

        # 1% pure-duplex batched TEE cut
        batch_floor = min(p["batch_50pct_in_per_m_usd"] for p in tee["catalog"]["tee_providers"])
        flash_tf = tee["subsidy_analysis"]["direct_per_token_v4_fp8_100pct_busy"]["tf_per_1m_cold_input_tokens"]
        expected_gross_1pct = (0.01 * batch_floor) / (flash_tf / 1e6) + expected_elec_dup
        self.assertAlmostEqual(m["gross_for_1pct_tee"], expected_gross_1pct, places=8)
        self.assertAlmostEqual(m["p_tee_1pct_now"], expected_gross_1pct / k_coeff * h_now, places=8)

        # Wait pay derived from goal10 Mode A Build 3 vs Build 1
        d_ttft_s = (
            b3["c1"]["64k_code_frozen"]["ttft_ms"]["median"]
            - b1["c1"]["64k_code_frozen"]["ttft_ms"]["median"]
        ) / 1000.0
        tf_92k = b3["c1"]["64k_code_frozen"]["cluster_tf_total"]["median"]
        expected_wait_mtf_hr = tf_92k / d_ttft_s * 3600.0 / 1e6
        self.assertAlmostEqual(m["wait_mtf_per_hr"], expected_wait_mtf_hr, places=6)
        self.assertAlmostEqual(m["wait_now_hr"], expected_wait_mtf_hr * expected_usd_mtf, places=8)
        self.assertAlmostEqual(m["gross_for_wait_1hr"], 1.0 / expected_wait_mtf_hr, places=8)
        self.assertAlmostEqual(m["gross_for_wait_10hr"], 10.0 / expected_wait_mtf_hr, places=8)
        self.assertAlmostEqual(
            m["gross_for_dense_10hr"],
            (10.0 / expected_wait_mtf_hr) / gen_viability_chart.DENSE_70B_MULT,
            places=8,
        )

    def test_zero_silent_fallbacks_on_missing_or_invalid_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _copy_benchmarks(td)

            # Missing active_price_usd
            prl_path = td / "prl_price_30d.json"
            prl = json.loads(prl_path.read_text(encoding="utf-8"))
            del prl["active_price_usd"]
            prl_path.write_text(json.dumps(prl), encoding="utf-8")
            with self.assertRaises(ValueError):
                gen_viability_chart.compute_viability_metrics(td)

            # Non-positive hashrate
            _copy_benchmarks(td)
            prl = json.loads(prl_path.read_text(encoding="utf-8"))
            prl["network"]["network_hashrate_emac_s"] = 0.0
            prl_path.write_text(json.dumps(prl), encoding="utf-8")
            with self.assertRaises(ValueError):
                gen_viability_chart.compute_viability_metrics(td)

            # Missing crossover file
            (td / "e2e_economic_crossover_v02.json").unlink()
            with self.assertRaises(FileNotFoundError):
                gen_viability_chart.compute_viability_metrics(td)

    def test_synthetic_prl_recomputes_all_labels_with_zero_hardcodes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _copy_benchmarks(td)

            prl_path = td / "prl_price_30d.json"
            prl = json.loads(prl_path.read_text(encoding="utf-8"))
            prl["active_price_usd"] = 3.20
            prl["price_30d"]["window_range"] = "2027-01-01..2027-01-31"
            prl["price_30d"]["samples"] = 744
            prl["network"]["network_hashrate_emac_s"] = 200.0
            prl["network"]["network_difficulty"] = 135_000_000.0
            prl_path.write_text(json.dumps(prl), encoding="utf-8")

            tee_path = td / "tee_prices_live.json"
            tee = json.loads(tee_path.read_text(encoding="utf-8"))
            tee["kwh_rate_usd"] = 0.200
            for prov in tee["catalog"]["tee_providers"]:
                prov["batch_50pct_in_per_m_usd"] = 0.250
            tee_path.write_text(json.dumps(tee), encoding="utf-8")

            out_svg = td / "viability.svg"
            m = gen_viability_chart.generate(bench_dir=td, out_svg=out_svg)
            svg = out_svg.read_text(encoding="utf-8")
            ET.fromstring(svg)  # valid XML

            # Every dynamic computed value appears in SVG
            self.assertIn("$3.20/PRL (2027-01-01..2027-01-31 30d avg, n=744) @ 200.0 E-MAC/s", svg)
            self.assertIn("$0.200/kWh", svg)
            self.assertIn(f"D ≈ {m['d_per_emac']:.3f}M × E-MAC/s", svg)
            self.assertIn(f"Duplex Power Floor (${m['p_duplex_be_now']:.2f} @ 200E)", svg)
            self.assertIn(f"Idle Power Floor (${m['p_idle_be_now']:.2f} @ 200E)", svg)
            self.assertIn(f"1% Pure-TEE Cut &amp; ~$1/hr Wait (${m['p_tee_1pct_now']:.1f} @ 200E)", svg)
            self.assertIn(f"Dense 70B FP8: $10/hr Wait (~${m['p_dense_10hr_now']:.0f} @ 200E)", svg)
            self.assertIn(f"Sparse Flash: $10/hr Wait / 10% TEE (${m['p_wait_10hr_now']:.0f} @ 200E)", svg)
            self.assertIn(f"${m['gross_for_1pct_tee']:.2f}–${m['gross_for_wait_1hr']:.2f}", svg)
            self.assertIn(f"${m['gross_for_dense_10hr']:.2f} (×4.5)", svg)
            self.assertIn(f"≥ ${m['gross_for_wait_10hr']:.2f}", svg)
            self.assertIn(f"{m['duplex_margin_pct']:.0f}% electricity margin", svg)

            # None of the old hardcoded live anchor strings leaked
            for stale in ("@ 105E", "$1.61", "$0.145/kWh", "$0.98 (×4.5)", "2026-11-23..2026-12-23"):
                self.assertNotIn(stale, svg)


class TestEconomicsChartGenerator(unittest.TestCase):
    def test_exact_economics_formulas_and_cross_generator_consistency(self) -> None:
        em = gen_economics_chart.compute_economics_metrics(BENCH_DIR)
        vm = gen_viability_chart.compute_viability_metrics(BENCH_DIR)

        # Exact cross-generator parity
        self.assertAlmostEqual(em["dup_j"], vm["duplex_j_per_tf"], places=8)
        self.assertAlmostEqual(em["idle_v4_j"], vm["idle_j_per_tf"], places=8)
        self.assertAlmostEqual(em["elec_dup_per_mtf"], vm["elec_duplex_per_mtf"], places=8)
        self.assertAlmostEqual(em["usd_per_mtf"], vm["usd_per_mtf_now"], places=8)
        self.assertAlmostEqual(em["dup_cost_prl"], vm["p_duplex_be_now"], places=8)
        self.assertAlmostEqual(em["idle_v4_cost_prl"], vm["p_idle_be_now"], places=8)
        self.assertAlmostEqual(em["dup_margin_pct"], vm["duplex_margin_pct"], places=6)

        # Exact Panel 1 cliffs & margins
        self.assertAlmostEqual(em["dup_cliff_x"], em["p_now"] / em["dup_cost_prl"], places=8)
        self.assertAlmostEqual(em["idle_v4_cliff_x"], em["p_now"] / em["idle_v4_cost_prl"], places=8)
        self.assertAlmostEqual(em["dup_margin_pct"], 78.02, places=1)
        self.assertAlmostEqual(em["dup_cost_prl"], 0.3537, places=3)
        self.assertAlmostEqual(em["idle_v4_cost_prl"], 0.4607, places=3)

        # Dedicated 24/7 ROI strictly negative when including 3yr hardware depreciation
        self.assertLess(em["dedicated_roi_mo"], -300.0)
        self.assertAlmostEqual(em["hw_depr_mo"], 16000.0 / (3.0 * 365.0) * 30.0, places=6)

        # Panel 2 workloads all obey net = gross - elec and exact duplex margin
        for w in em["workloads"]:
            self.assertAlmostEqual(w["net_mo"], w["gross_mo"] - w["elec_mo"], places=8)
            self.assertAlmostEqual(w["net_mo"] / w["gross_mo"] * 100.0, em["dup_margin_pct"], places=5)

        # Panel 3 hybrid cards strictly increase net profit from 0% idle -> 75W TMA High
        nets = [c["net_mo"] for c in em["cards"]]
        self.assertEqual(nets, sorted(nets))
        self.assertGreater(nets[-1], 60.0)

    def test_zero_silent_fallbacks_in_economics_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _copy_benchmarks(td)

            # Missing profile in v03_idle_profile_sweep.json
            sw_path = td / "v03_idle_profile_sweep.json"
            sw = json.loads(sw_path.read_text(encoding="utf-8"))
            sw["sweep"] = [r for r in sw["sweep"] if r["profile"] != "med"]
            sw_path.write_text(json.dumps(sw), encoding="utf-8")
            with self.assertRaises(ValueError):
                gen_economics_chart.compute_economics_metrics(td)

            # Missing network daily_network_prl
            _copy_benchmarks(td)
            prl_path = td / "prl_price_30d.json"
            prl = json.loads(prl_path.read_text(encoding="utf-8"))
            del prl["network"]["daily_network_prl"]
            prl_path.write_text(json.dumps(prl), encoding="utf-8")
            with self.assertRaises(ValueError):
                gen_economics_chart.compute_economics_metrics(td)

    def test_synthetic_economics_updates_all_cards_and_bars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _copy_benchmarks(td)

            prl_path = td / "prl_price_30d.json"
            prl = json.loads(prl_path.read_text(encoding="utf-8"))
            prl["active_price_usd"] = 3.20
            prl["price_30d"]["window_range"] = "2027-02-01..2027-03-03"
            prl["price_30d"]["samples"] = 720
            prl["network"]["network_hashrate_emac_s"] = 200.0
            prl_path.write_text(json.dumps(prl), encoding="utf-8")

            tee_path = td / "tee_prices_live.json"
            tee = json.loads(tee_path.read_text(encoding="utf-8"))
            tee["kwh_rate_usd"] = 0.210
            tee_path.write_text(json.dumps(tee), encoding="utf-8")

            out_svg = td / "economics.svg"
            m = gen_economics_chart.generate(bench_dir=td, out_svg=out_svg)
            svg = out_svg.read_text(encoding="utf-8")
            ET.fromstring(svg)

            self.assertIn("PRL = $3.20 (2027-02-01..2027-03-03 30d avg, n=720)", svg)
            self.assertIn("$0.210/kWh", svg)
            self.assertIn("200.0 E-MAC/s", svg)
            self.assertIn(f"${m['dup_cost_prl']:.2f}/PRL", svg)
            self.assertIn(f"{m['dup_margin_pct']:.0f}% margin", svg)
            self.assertIn(f"+${m['cards'][-1]['net_mo']:.2f}/mo", svg)
            for stale in ("$1.35", "$1.61", "$0.09", "$0.14/PRL", "$0.145/kWh", "105.1 E-MAC/s", "0.008905"):
                self.assertNotIn(stale, svg)


class TestReleaseChartsGenerator(unittest.TestCase):
    def test_exact_release_chart_formulas(self) -> None:
        ai = gen_release_charts.compute_ai_metrics(BENCH_DIR)
        eff = gen_release_charts.compute_efficiency_metrics(BENCH_DIR)

        self.assertEqual(ai["prompt_tokens"], 92732)
        self.assertEqual(ai["reps"], 10)
        self.assertAlmostEqual(ai["stk_drafts"], 1.82, places=2)
        self.assertAlmostEqual(ai["stk_norm"], 101.19, places=1)
        self.assertAlmostEqual(ai["p3_norm"], 97.92, places=1)
        self.assertAlmostEqual(ai["p4_ms_vs_stk"], -0.30, places=1)
        self.assertAlmostEqual(ai["p6_norm_vs_stk"], -2.92, places=1)
        self.assertAlmostEqual(ai["pf_tf3"], 345.84, places=1)
        self.assertAlmostEqual(ai["c8_tfs3"], 44.13, places=1)

        self.assertAlmostEqual(eff["tmac3"], 259.585, places=2)
        self.assertAlmostEqual(eff["tmac_gain"], 12.57, places=1)
        self.assertAlmostEqual(eff["tpw3"], 1.8205, places=3)
        self.assertAlmostEqual(eff["tpw_gain"], 14.12, places=1)
        self.assertAlmostEqual(eff["c8_tfw2"], 0.20531, places=4)
        self.assertAlmostEqual(eff["c8_tfw3"], 0.20777, places=4)
        self.assertAlmostEqual(eff["c8_tfw5"], 0.20848, places=4)
        self.assertAlmostEqual(eff["gap_64k_ttft_d"], -8.71, places=1)
        self.assertAlmostEqual(eff["gap_c8_wall_d"], 0.0, places=1)

    def test_zero_silent_fallbacks_in_release_charts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _copy_benchmarks(td)

            b3_path = td / "goal10_modeA_3_pearl_opt_only.json"
            b3 = json.loads(b3_path.read_text(encoding="utf-8"))
            del b3["concurrent"]["c8_prefill_64k_1"]["useful_tfs_per_w"]
            b3_path.write_text(json.dumps(b3), encoding="utf-8")
            with self.assertRaises(ValueError):
                gen_release_charts.compute_efficiency_metrics(td)

            _copy_benchmarks(td)
            b1_path = td / "goal10_modeA_1_stock_mia.json"
            b1 = json.loads(b1_path.read_text(encoding="utf-8"))
            del b1["c1"]["64k_code_frozen"]["drafts_accepted"]
            b1_path.write_text(json.dumps(b1), encoding="utf-8")
            with self.assertRaises(ValueError):
                gen_release_charts.compute_ai_metrics(td)

    def test_synthetic_release_charts_update_all_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            _copy_benchmarks(td)

            b3_path = td / "goal10_modeA_3_pearl_opt_only.json"
            b3 = json.loads(b3_path.read_text(encoding="utf-8"))
            b3["c1"]["64k_code_frozen"]["cluster_tf_total"]["median"] = 412.0
            b3["concurrent"]["c8_prefill_64k_1"]["useful_fp8_tfs_4x"]["median"] = 52.4
            b3["concurrent"]["c8_prefill_64k_1"]["useful_tfs_per_w"] = 0.251
            b3_path.write_text(json.dumps(b3), encoding="utf-8")

            ib3_path = td / "goal10_modeB_idle75_3_pearl_opt_only.json"
            ib3 = json.loads(ib3_path.read_text(encoding="utf-8"))
            ib3["tmac_s"]["median"] = 275.0
            ib3["tops_per_w"]["median"] = 1.950
            ib3_path.write_text(json.dumps(ib3), encoding="utf-8")

            ai_svg_path = td / "ai.svg"
            eff_svg_path = td / "eff.svg"
            gen_release_charts.write_ai_chart(bench_dir=td, out_svg=ai_svg_path)
            gen_release_charts.write_efficiency_chart(bench_dir=td, out_svg=eff_svg_path)

            ai_svg = ai_svg_path.read_text(encoding="utf-8")
            eff_svg = eff_svg_path.read_text(encoding="utf-8")
            ET.fromstring(ai_svg)
            ET.fromstring(eff_svg)

            self.assertIn("412 TF testnet2", ai_svg)
            self.assertIn("52.4 TF/s prefill", ai_svg)
            self.assertNotIn("346 TF testnet2", ai_svg)
            self.assertNotIn("44.1 TF/s prefill", ai_svg)

            self.assertIn("275.0 T-MAC/s", eff_svg)
            self.assertIn("1.950 TOP/W", eff_svg)
            self.assertIn("52.4 TF/s (0.251 TF/W)", eff_svg)
            self.assertNotIn("259.6 T-MAC/s", eff_svg)
            self.assertNotIn("44.1 TF/s (0.208 TF/W)", eff_svg)


class TestCommittedSvgIntegrity(unittest.TestCase):
    def test_all_committed_svgs_are_valid_xml(self) -> None:
        svgs = sorted(ASSETS_DIR.glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 10)
        for svg in svgs:
            with self.subTest(svg=svg.name):
                root = ET.fromstring(svg.read_text(encoding="utf-8"))
                self.assertTrue(root.tag.endswith("svg"))

    def test_generated_svgs_match_committed_assets_exactly(self) -> None:
        v_metrics = gen_viability_chart.compute_viability_metrics(BENCH_DIR)
        self.assertEqual(
            gen_viability_chart.render_svg(v_metrics),
            (ASSETS_DIR / "inference-mining-viability.svg").read_text(encoding="utf-8"),
        )

        e_metrics = gen_economics_chart.compute_economics_metrics(BENCH_DIR)
        econ_svg = (ASSETS_DIR / "daily-yield-economics-4x-spark.svg").read_text(encoding="utf-8")
        self.assertEqual(gen_economics_chart.render_svg(e_metrics), econ_svg)
        # Ensure zero legacy stale economics figures remain
        for stale in ("$1.35", "$0.09–$0.14", "89–93%", "0.008905", "104 E-MAC/s", "-$377/mo"):
            self.assertNotIn(stale, econ_svg)

        ai_metrics = gen_release_charts.compute_ai_metrics(BENCH_DIR)
        self.assertEqual(
            gen_release_charts.render_ai_svg(ai_metrics),
            (ASSETS_DIR / "release-progression.svg").read_text(encoding="utf-8"),
        )

        eff_metrics = gen_release_charts.compute_efficiency_metrics(BENCH_DIR)
        self.assertEqual(
            gen_release_charts.render_efficiency_svg(eff_metrics),
            (ASSETS_DIR / "efficiency-progression.svg").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
