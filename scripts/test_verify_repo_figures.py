#!/usr/bin/env python3
"""Comprehensive unittest suite for scripts/verify_repo_figures.py."""

from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_repo_figures as vrf  # noqa: E402


class TestStrictJsonValidation(unittest.TestCase):
    """Ensure ZERO silent fallbacks: missing/invalid keys MUST raise ValueError."""

    def setUp(self) -> None:
        self.bench = vrf.REPO_ROOT / "benchmarks"
        self.prl_doc = vrf.load_json_strict(self.bench / "prl_price_30d.json")
        self.tee_doc = vrf.load_json_strict(self.bench / "tee_prices_live.json")
        self.eco_doc = vrf.load_json_strict(self.bench / "e2e_economic_crossover_v02.json")

    def test_missing_file_raises_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            vrf.load_json_strict(self.bench / "does_not_exist_12345.json")

    def test_invalid_json_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                vrf.load_json_strict(bad)

    def test_missing_prl_yield_key_raises_value_error(self) -> None:
        doc = copy.deepcopy(self.prl_doc)
        del doc["network"]["prl_per_day_per_tmac"]
        with self.assertRaises(ValueError):
            vrf.compute_prl_snapshot(doc)

    def test_missing_network_hashrate_raises_value_error(self) -> None:
        doc = copy.deepcopy(self.prl_doc)
        del doc["network"]["network_hashrate_emac_s"]
        with self.assertRaises(ValueError):
            vrf.compute_prl_snapshot(doc)

    def test_non_positive_and_bool_values_raise_value_error(self) -> None:
        for bad_val in (0, -1.5, float("nan"), float("inf"), True, "abc", None):
            doc = copy.deepcopy(self.prl_doc)
            doc["active_price_usd"] = bad_val
            with self.assertRaises(ValueError, msg=f"Should reject {bad_val!r}"):
                vrf.compute_prl_snapshot(doc)

    def test_prl_internal_inconsistency_raises_value_error(self) -> None:
        doc = copy.deepcopy(self.prl_doc)
        doc["network"]["prl_per_day_per_tmac"] = 0.0086864  # stale yield vs 105.09 E-MAC/s
        with self.assertRaises(ValueError):
            vrf.compute_prl_snapshot(doc)

    def test_prl_price_mismatch_raises_value_error(self) -> None:
        doc = copy.deepcopy(self.prl_doc)
        doc["active_price_usd"] = 1.6104  # mismatch vs price_30d.avg_usd
        with self.assertRaises(ValueError):
            vrf.compute_prl_snapshot(doc)

    def test_tee_cross_file_mismatch_raises_value_error(self) -> None:
        prl_snap = vrf.compute_prl_snapshot(self.prl_doc)
        doc = copy.deepcopy(self.tee_doc)
        doc["prl_economics"]["network_emac_s"] = 106.45
        with self.assertRaises(ValueError):
            vrf.compute_tee_verification(doc, prl_snap)

    def test_tee_tampered_rebate_raises_value_error(self) -> None:
        prl_snap = vrf.compute_prl_snapshot(self.prl_doc)
        doc = copy.deepcopy(self.tee_doc)
        doc["subsidy_analysis"]["provider_utilization_models"][0]["utilization_rows"][1]["bulk_15b_mo"]["total_rebate_usd_mo"] = 182.00
        with self.assertRaises(ValueError):
            vrf.compute_tee_verification(doc, prl_snap)

    def test_crossover_incomplete_trials_raises_value_error(self) -> None:
        prl_snap = vrf.compute_prl_snapshot(self.prl_doc)
        doc = copy.deepcopy(self.eco_doc)
        doc["trials"].pop()
        with self.assertRaises(ValueError):
            vrf.compute_crossover_metrics(doc, prl_snap)


class TestQuantitativeFormulas(unittest.TestCase):
    """Verify every quantitative economic & benchmark formula against committed JSONs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.figs = vrf.compute_all_figures(vrf.REPO_ROOT)

    def test_prl_snapshot_values(self) -> None:
        prl = self.figs["prl"]
        self.assertAlmostEqual(prl["price_30d_usd"], 1.609441, places=6)
        self.assertAlmostEqual(prl["network_hashrate_emac_s"], 105.0918, places=4)
        self.assertAlmostEqual(prl["prl_per_day_per_tmac"], 0.0087986, places=6)
        self.assertAlmostEqual(prl["usd_per_day_per_tmac"], 0.01416083, places=6)
        self.assertAlmostEqual(prl["usd_per_mo_per_tmac"], 0.4248248, places=5)
        self.assertAlmostEqual(prl["usd_per_1m_tf"], 0.081949, places=5)
        self.assertAlmostEqual(prl["k_coeff"], 5.351045, places=4)
        self.assertAlmostEqual(prl["d_per_emac"], 0.6448, places=3)

    def test_crossover_duplex_undercuts_idle_by_23_percent(self) -> None:
        cross = self.figs["crossover"]
        self.assertEqual(cross["total_trials"], 36)
        dup = cross["cells"][("low_util_mixed", "duplex_only")]
        idle = cross["cells"][("low_util_mixed", "standalone_idle_only")]
        self.assertAlmostEqual(dup["j_per_tf"], 0.4471, places=3)
        self.assertAlmostEqual(idle["j_per_tf"], 0.5824, places=3)
        self.assertAlmostEqual((1.0 - dup["j_per_tf"] / idle["j_per_tf"]) * 100.0, 23.2, places=1)
        self.assertAlmostEqual(dup["breakeven_prl"], 0.354, places=3)
        self.assertAlmostEqual(idle["breakeven_prl"], 0.461, places=3)

    def test_path1_idle_and_path2_hybrid_economics(self) -> None:
        econ = self.figs["econ"]
        idle = econ["idle_18h"]
        hyb = econ["hybrid_18h"]
        # Path 1 Idle-Only (18h/day)
        self.assertAlmostEqual(idle["low"]["net_mo"], 10.90, places=2)
        self.assertAlmostEqual(idle["med"]["net_mo"], 43.88, places=2)
        self.assertAlmostEqual(idle["high_75w"]["net_mo"], 64.06, places=2)
        # Path 2 Hybrid (10.3 T-MAC/s infer + 18h/day idle)
        self.assertAlmostEqual(hyb["infer_only"]["net_mo"], 3.41, places=2)
        self.assertAlmostEqual(hyb["infer_only"]["margin_pct"], 78.0, places=1)
        self.assertAlmostEqual(hyb["low"]["net_mo"], 14.32, places=2)
        self.assertAlmostEqual(hyb["med"]["net_mo"], 47.30, places=2)
        self.assertAlmostEqual(hyb["high_75w"]["net_mo"], 67.47, places=2)
        self.assertAlmostEqual(hyb["uncapped_100"]["net_mo"], 66.14, places=2)
        # 75W TMA beats uncapped 100% on net monthly profit
        self.assertGreater(hyb["high_75w"]["net_mo"], hyb["uncapped_100"]["net_mo"])

    def test_section3_inference_only_uniform_78pct_margin(self) -> None:
        inf = self.figs["econ"]["infer_scaling"]
        for key in ("500m_flash", "100pct_prefill", "80pct_fp4_shared", "80pct_dense_70b"):
            self.assertAlmostEqual(inf[key]["margin_pct"], 78.0, places=1)
            self.assertAlmostEqual(inf[key]["cost_per_prl"], 0.354, places=2)
        self.assertAlmostEqual(inf["100pct_prefill"]["gross_mo"], 9.37, places=2)
        self.assertAlmostEqual(inf["100pct_prefill"]["net_mo"], 7.31, places=2)
        ded = self.figs["econ"]["dedicated_24_7"]
        self.assertAlmostEqual(ded["gross_mo"], 113.81, places=2)
        self.assertAlmostEqual(ded["elec_mo"], 35.42, places=2)
        self.assertAlmostEqual(ded["cost_per_prl"], 0.50, places=2)
        self.assertAlmostEqual(ded["net_mo_with_hw"], -359.61, places=1)

    def test_section4_batched_tee_bulk_15b(self) -> None:
        tee = self.figs["tee"]
        r70_80 = tee["models"]["balanced_80_20"]["rows"][70]
        self.assertAlmostEqual(r70_80["bulk_tot"], 185.29, places=2)
        self.assertAlmostEqual(r70_80["disc_per_m"], 0.0124, places=4)
        self.assertAlmostEqual(r70_80["pct_lo"], 3.21, places=1)
        self.assertAlmostEqual(r70_80["pct_hi"], 5.15, places=1)
        r70_95 = tee["models"]["prefill_heavy_95_5"]["rows"][70]
        self.assertAlmostEqual(r70_95["bulk_tot"], 62.37, places=2)
        self.assertAlmostEqual(r70_95["disc_per_m"], 0.0042, places=4)
        # Morph live batch prices
        self.assertAlmostEqual(tee["morph_batch"]["in_per_m_usd"], 0.035, places=3)
        self.assertAlmostEqual(tee["morph_batch"]["out_per_m_usd"], 0.133, places=3)

    def test_section5_viability_and_wait_pay(self) -> None:
        viab = self.figs["viability"]
        self.assertAlmostEqual(viab["p_duplex_floor"], 0.354, places=2)
        self.assertAlmostEqual(viab["p_idle_floor"], 0.461, places=2)
        self.assertAlmostEqual(viab["p_tee_1pct"], 8.27, places=1)
        self.assertAlmostEqual(viab["p_wait_1hr"], 8.84, places=1)
        self.assertAlmostEqual(viab["p_dense_10hr"], 19.65, places=1)
        self.assertAlmostEqual(viab["p_flash_10hr"], 88.45, places=1)
        # Wait pay from sparkDash & goal10
        sd = self.figs["sparkdash"]
        self.assertAlmostEqual(sd["prefill"]["4k"]["usd_per_hr"], 0.048, places=3)
        self.assertAlmostEqual(sd["prefill"]["64k"]["usd_per_hr"], 0.066, places=3)
        self.assertAlmostEqual(sd["prefill"]["256k"]["usd_per_hr"], 0.155, places=3)
        self.assertAlmostEqual(sd["prefill"]["256k"]["pf_only_usd_per_hr"], 0.246, places=3)
        g10 = self.figs["goal10"]
        self.assertAlmostEqual(g10["b3_92k_usd_hr"], 0.182, places=3)
        self.assertAlmostEqual(g10["b3_c8p_usd_hr"], 0.256, places=3)


class TestDiscrepancyDetectionAndLiveRepo(unittest.TestCase):
    """Prove mutation detection (zero false negatives) AND that live repo passes 100%."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.figs = vrf.compute_all_figures(vrf.REPO_ROOT)
        cls.readme_text = (vrf.REPO_ROOT / "README.md").read_text(encoding="utf-8")
        cls.v051_text = (vrf.REPO_ROOT / "docs" / "releases" / "v0.5.1.md").read_text(encoding="utf-8")

    def test_live_repo_passes_all_checks(self) -> None:
        report, _ = vrf.audit_repo(vrf.REPO_ROOT)
        self.assertTrue(
            report.ok,
            msg="Live repo has discrepancies:\n"
            + "\n".join(f"  {d.location} {d.metric}: exp={d.expected} act={d.actual}" for d in report.discrepancies),
        )
        self.assertGreaterEqual(report.checked, 500)

    def test_cli_exits_zero_and_valid_json_on_live_repo(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = vrf.main(["--root", str(vrf.REPO_ROOT), "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["discrepancy_count"], 0)
        self.assertGreaterEqual(payload["checked"], 500)

    def test_mutated_readme_margin_or_yield_is_caught(self) -> None:
        mutations = [
            ("78.0%", "91.0%"),
            ("+$64.06/mo", "+$62.83/mo"),
            ("105.09 E-MAC/s", "106.45 E-MAC/s"),
            ("-$185.29/mo", "-$182.00/mo"),
            ("$0.354/PRL", "$0.349/PRL"),
            ("+$3.41/mo", "+$3.93/mo"),
        ]
        for old, new in mutations:
            self.assertIn(old, self.readme_text)
            mutated = self.readme_text.replace(old, new, 1)
            auditor = vrf._Auditor(usd_tol=0.02, pct_tol=0.2)
            vrf.audit_readme(mutated, self.figs, auditor)
            self.assertGreater(
                len(auditor.discrepancies),
                0,
                msg=f"Mutation {old!r} -> {new!r} was NOT caught by audit_readme!",
            )

    def test_mutated_v051_release_is_caught(self) -> None:
        for old, new in [("$1.6094/PRL", "$1.6104/PRL"), ("-$185.29/mo", "-$182.00/mo")]:
            self.assertIn(old, self.v051_text)
            mutated = self.v051_text.replace(old, new, 1)
            auditor = vrf._Auditor(usd_tol=0.02, pct_tol=0.2)
            vrf.audit_v051_release(mutated, self.figs, auditor)
            self.assertGreater(
                len(auditor.discrepancies),
                0,
                msg=f"Mutation {old!r} -> {new!r} was NOT caught by audit_v051_release!",
            )

    def test_cli_exits_nonzero_on_drifted_repo_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "benchmarks").symlink_to(vrf.REPO_ROOT / "benchmarks")
            (root / "docs" / "releases").mkdir(parents=True)
            (root / "docs" / "releases" / "v0.5.1.md").write_text(self.v051_text, encoding="utf-8")
            (root / "README.md").write_text(
                self.readme_text.replace("+$64.06/mo", "+$62.83/mo", 1),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = vrf.main(["--root", str(root)])
            self.assertEqual(rc, 1)
            self.assertIn("FAIL:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
