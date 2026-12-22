#!/usr/bin/env python3
"""Comprehensive zero-SSH, zero-GPU unit test suite for kpi_ledger.py and bench_kpi_suite.py."""
from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_kpi_suite as bks  # noqa: E402
import kpi_ledger as kl  # noqa: E402


SAMPLE_V3_STDOUT = """\
=== Test 1: V3 INT7 SM121 Multi-Lane Verification (10 hits + Plonky2 ZK Prove/Verify) ===
  [PASS #10] iter= 2 row_base= 128 (g=1) col_base= 256 (t=2) + Plonky2 ZK OK
=== Test 2: V3 INT7 SM121 Benchmark (4096x4096x4096) ===
  GEMM+Lottery:   0.892 ms/iter -> 77.04 T-MAC/s (154.08 TOP/s)
  E2E (unfused):  1.137 ms/iter -> 60.47 T-MAC/s (120.94 TOP/s) [4x Sparks = 241.9 T-MAC/s]
  E2E (fused):    1.076 ms/iter -> 63.88 T-MAC/s (127.76 TOP/s) [4x Sparks = 255.5 T-MAC/s]
"""

SAMPLE_V4_STDOUT = """\
=== Test 5: GB10 Idle Mining Variant & Shape Sweep ===
  4096x16384x4096 [BEST E2E pingpong       ] = 4.310 ms -> 127.7 TFLOP/s (4x Sparks: 510.9 TFLOP/s)
ALL TESTS PASSED!
"""

SAMPLE_TMA_STDOUT = """\
  [VERIFY] TMA 2D SWIZZLE_64B vs cp.async 512x512x512: max_abs_diff = 0 -> BIT-EXACT PASS!
  DS41F wo_b   (3072-row prefill)   | cp.async(3s)= 186.3 TF/s (0.346ms) | TMA(3s)= 203.0 | TMA(4s)= 157.4 | delta=+8.96%
  DS41F TOA_qb (3072-row prefill)   | cp.async(3s)= 179.6 TF/s (0.365ms) | TMA(3s)= 201.4 | TMA(4s)= 152.3 | delta=+12.14%
  Pearl V4 Idle (4096x16384x4096)   | cp.async(3s)= 187.0 TF/s (2.940ms) | TMA(3s)= 208.6 | TMA(4s)= 156.0 | delta=+11.55%
"""

SAMPLE_E8_STDOUT = """\
  E8-3bit + RHT      | 200 B/entry (1.44x vs MXFP4 288B) | SQNR=14.72 dB cos=0.98304 | comp=137.4 GB/s (0.49ms) decomp=190.6 GB/s (0.35ms)
  T=524288 (1024K ctx): MXFP4= 410.0 us ( 87.0 GB/s) | E8-2bit=  48.4 us (8.47x faster, 368.1 GB/s) | E8+QJL= 112.1 us (3.66x)
"""

SAMPLE_TREE_STDOUT = """\
  [VERIFY] GPU 12-node Tree Verifier (path 0->2->5->9 + bonus): len=4 -> EXACT PASS!
  [BENCH]  GPU Tree Verifier kernel latency: 2.29 us/step (zero overhead inside CUDA graph!)
  SAM indexed 100K tokens (102661 states) in 7.5 ms | draft-16 lookup = 0.12 us (drafted 16 tokens, 0 ms GPU cost!)
"""


def make_e2e_fixture(
    ttft_64k: float = 7523.8,
    ttlt_64k: float = 15877.0,
    tps_64k: float = 122.5,
    tps_12k: float = 107.0,
    tps_25k: float = 114.5,
    tps_min: float = 127.1,
    fp8_64k: float = 307.384,
    content_suffix: str = "",
) -> dict:
    return {
        "label": "fixture",
        "tiers": [
            {
                "tier": "minimal",
                "prompt_tokens": 74,
                "completion_tokens": 1024,
                "ttft_ms": 158.6,
                "ttlt_ms": 8209.7,
                "resp_tps": tps_min,
                "cluster_fp8_tflops": 1.03,
                "content": f"LRU cache impl{content_suffix}",
                "reasoning": "minimal reasoning",
            },
            {
                "tier": "12k_code",
                "prompt_tokens": 17930,
                "completion_tokens": 1024,
                "ttft_ms": 2022.4,
                "ttlt_ms": 11580.2,
                "resp_tps": tps_12k,
                "cluster_fp8_tflops": 67.35,
                "content": f"12k analysis{content_suffix}",
                "reasoning": "12k reasoning",
            },
            {
                "tier": "25k_code",
                "prompt_tokens": 34658,
                "completion_tokens": 1024,
                "ttft_ms": 3240.2,
                "ttlt_ms": 12177.2,
                "resp_tps": tps_25k,
                "cluster_fp8_tflops": 129.74,
                "content": f"25k review{content_suffix}",
                "reasoning": "25k reasoning",
            },
            {
                "tier": "64k_code",
                "prompt_tokens": 82408,
                "completion_tokens": 1024,
                "ttft_ms": ttft_64k,
                "ttlt_ms": ttlt_64k,
                "resp_tps": tps_64k,
                "cluster_fp8_tflops": fp8_64k,
                "content": f"64k opt review{content_suffix}",
                "reasoning": "64k reasoning",
            },
        ],
    }


def make_conc_fixture(
    idle_w: float = 38.19,
    c1_w: float = 124.82,
    mix_ctps: float = 54.8,
    mix_wall: float = 149.41,
    mix_w: float = 118.11,
    pf_ptps: float = 9530.4,
    pf_wall: float = 58.14,
    pf_tfs: float = 35.51,
    pf_w: float = 179.13,
) -> dict:
    return {
        "label": "conc_fixture",
        "ts": 1797940000,
        "quiet_idle_cluster_w": idle_w,
        "regimes": [
            {
                "regime": "c1_single_32k_512",
                "wall_s": 18.31,
                "agg_prompt_tps": 3782.9,
                "agg_completion_tps": 55.9,
                "sustained_cluster_tflops_s": 14.12,
                "power": {"cluster_avg_w": c1_w, "cluster_peak_w": 190.0},
            },
            {
                "regime": "c8_mixed_16k_512",
                "wall_s": mix_wall,
                "agg_prompt_tps": 1913.4,
                "agg_completion_tps": mix_ctps,
                "sustained_cluster_tflops_s": 7.17,
                "power": {"cluster_avg_w": mix_w, "cluster_peak_w": 190.0},
            },
            {
                "regime": "c8_prefill_32k_16",
                "wall_s": pf_wall,
                "agg_prompt_tps": pf_ptps,
                "agg_completion_tps": 4.4,
                "sustained_cluster_tflops_s": pf_tfs,
                "power": {"cluster_avg_w": pf_w, "cluster_peak_w": 198.0},
            },
        ],
    }


class TestKpiLedger(unittest.TestCase):
    def test_seed_historical_baselines_from_committed_benchmarks(self):
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "kpi_ledger.json"
            ledger = kl.seed_historical_baselines(ROOT / "benchmarks", lp, preserve_candidates=False)
            ids = [r["id"] for r in ledger["runs"]]
            self.assertEqual(ids, ["stock_mia", "v0.2_off", "v0.2_on", "v0.3.0", "v0.3.3"])

            # Verify every row contains all 26 Official KPI keys
            for r in ledger["runs"]:
                for field in kl.ALL_KPI_FIELDS:
                    self.assertIn(field, r["kpis"], f"{r['id']} missing KPI {field}")

            # Spot-check exact values derived from committed JSONs
            stk = kl.find_run(ledger, "stock_mia")["kpis"]
            self.assertEqual(stk["e2e_ttft_ov_pct"], 0.0)
            self.assertEqual(stk["e2e_ttlt_ov_pct"], 0.0)
            self.assertEqual(stk["c1_64k_tps"], 118.0)
            self.assertAlmostEqual(stk["c1_mean_code_tps"], 120.67, places=2)

            v02_on = kl.find_run(ledger, "v0.2_on")["kpis"]
            self.assertAlmostEqual(v02_on["useful_64k_tf"], 312.04, places=2)
            self.assertAlmostEqual(v02_on["useful_c8_pf_tfs"], 38.83, places=2)
            self.assertAlmostEqual(v02_on["useful_tfs_per_total_w"], 0.1647, places=4)
            self.assertAlmostEqual(v02_on["useful_tfs_per_dw"], 2.195, places=3)
            self.assertAlmostEqual(v02_on["useless_v4_tfs"], 343.46, places=2)

            v030 = kl.find_run(ledger, "v0.3.0")["kpis"]
            self.assertEqual(v030["c1_64k_tps"], 121.1)
            self.assertEqual(v030["useless_v3_tmac_s"], 296.4)
            self.assertAlmostEqual(v030["useless_tops_per_w"], 1.703, places=3)
            self.assertAlmostEqual(v030["useless_tops_per_dw"], 1.987, places=3)

            v033 = kl.find_run(ledger, "v0.3.3")["kpis"]
            self.assertAlmostEqual(v033["e2e_ttft_ov_pct"], 7.33, places=2)
            self.assertAlmostEqual(v033["e2e_ttlt_ov_pct"], 1.24, places=2)
            self.assertEqual(v033["c1_64k_tps"], 122.5)
            self.assertEqual(v033["pwr_idle_w"], 38.19)
            self.assertEqual(v033["pwr_c8_pf_w"], 179.13)
            self.assertAlmostEqual(v033["useful_tfs_per_total_w"], 0.1982, places=4)
            self.assertAlmostEqual(v033["useless_v4_tfs"], 832.4, places=1)
            self.assertTrue(v033["lossless_parity_ok"])
            self.assertTrue(v033["zk_proof_ok"])

            # Committed benchmarks/kpi_ledger.json also exists and has all 5 baselines
            committed = kl.load_ledger(ROOT / "benchmarks" / "kpi_ledger.json")
            self.assertEqual([r["id"] for r in committed["runs"][:5]], ids)

    def test_lossless_parity_exact_vs_lossy_and_mismatch(self):
        base = make_e2e_fixture()
        same = copy.deepcopy(base)
        p_ok = kl.check_lossless_parity(same, base)
        self.assertTrue(p_ok["ok"])
        self.assertEqual(p_ok["exact_tiers"], 4)
        self.assertEqual(p_ok["compared_tiers"], 4)

        # Single-char drift fails parity
        drifted = make_e2e_fixture(content_suffix="!")
        p_bad = kl.check_lossless_parity(drifted, base)
        self.assertFalse(p_bad["ok"])
        self.assertEqual(p_bad["exact_tiers"], 0)

        # Prompt token mismatch fails parity even if text somehow matched
        ptok_bad = copy.deepcopy(base)
        ptok_bad["tiers"][0]["prompt_tokens"] = 99
        p_ptok = kl.check_lossless_parity(ptok_bad, base)
        self.assertFalse(p_ptok["ok"])
        self.assertEqual(p_ptok["prompt_mismatch_tiers"], ["minimal"])

        # Real committed lossy OEA vs lossless trace MUST fail parity!
        lossless_real = json.loads((ROOT / "benchmarks" / "v032_iso_e2e_1024_lossless.json").read_text())
        oea_real = json.loads((ROOT / "benchmarks" / "v032_iso_e2e_1024_oea.json").read_text())
        p_oea = kl.check_lossless_parity(oea_real, lossless_real)
        self.assertFalse(p_oea["ok"])
        self.assertEqual(p_oea["compared_tiers"], 4)
        self.assertEqual(p_oea["exact_tiers"], 0)

    def test_record_gate_verdicts_and_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            lp = td_p / "ledger.json"
            kl.seed_historical_baselines(ROOT / "benchmarks", lp, preserve_candidates=False)

            base_e2e_p = td_p / "base_e2e.json"
            base_e2e_p.write_text(json.dumps(make_e2e_fixture()))

            # 1) Neutral candidate within +/-1.5% -> PASS (exit 0)
            p_pass_e2e = td_p / "pass_e2e.json"
            p_pass_conc = td_p / "pass_conc.json"
            p_pass_e2e.write_text(json.dumps(make_e2e_fixture(tps_64k=122.0, ttlt_64k=15900.0)))
            p_pass_conc.write_text(json.dumps(make_conc_fixture()))
            rc_rec = kl.main([
                "record", "--id", "cand_pass", "--ledger", str(lp),
                "--e2e", str(p_pass_e2e), "--concurrent", str(p_pass_conc),
                "--baseline-e2e", str(base_e2e_p), "--env", "TMA=3s",
            ])
            self.assertEqual(rc_rec, 0)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_gate = kl.main(["gate", "--candidate", "cand_pass", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_gate, 0)
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "PASS")

            # 2) Strictly improved candidate (+6% 64K speed, -4% prefill wall, -5% power) -> KEEP (exit 0)
            p_keep_e2e = td_p / "keep_e2e.json"
            p_keep_conc = td_p / "keep_conc.json"
            p_keep_e2e.write_text(json.dumps(make_e2e_fixture(tps_64k=130.0, ttft_64k=7100.0, ttlt_64k=15100.0)))
            p_keep_conc.write_text(json.dumps(make_conc_fixture(pf_ptps=10300.0, pf_wall=53.8, pf_w=172.0)))
            kl.record_run(
                "cand_keep", ledger_path=lp, e2e_path=p_keep_e2e, concurrent_path=p_keep_conc,
                baseline_e2e_path=base_e2e_p,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_gate = kl.main(["gate", "--candidate", "cand_keep", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_gate, 0)
            res_keep = json.loads(buf.getvalue())
            self.assertEqual(res_keep["verdict"], "KEEP")
            self.assertTrue(len(res_keep["improvements"]) >= 3)

            # 3) Quantitative regression (-3% 64K decode) -> REGRESSION (exit 1)
            p_reg_e2e = td_p / "reg_e2e.json"
            p_reg_e2e.write_text(json.dumps(make_e2e_fixture(tps_64k=118.5)))
            kl.record_run("cand_reg", ledger_path=lp, e2e_path=p_reg_e2e, baseline_e2e_path=base_e2e_p)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_gate = kl.main(["gate", "--candidate", "cand_reg", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_gate, 1)
            res_reg = json.loads(buf.getvalue())
            self.assertEqual(res_reg["verdict"], "REGRESSION")
            self.assertIn("c1_64k_tps", [r["kpi"] for r in res_reg["regressions"]])

            # Relaxed tolerance 4.0% allows cand_reg to PASS
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_tol = kl.main(["gate", "--candidate", "cand_reg", "--tolerance", "4.0", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_tol, 0)

            # 4) Lossy parity failure -> REJECT (exit 2), even if faster!
            p_lossy_e2e = td_p / "lossy_e2e.json"
            p_lossy_e2e.write_text(json.dumps(make_e2e_fixture(tps_64k=140.0, content_suffix=" LOSSY")))
            kl.record_run("cand_lossy", ledger_path=lp, e2e_path=p_lossy_e2e, baseline_e2e_path=base_e2e_p)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_rej = kl.main(["gate", "--candidate", "cand_lossy", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_rej, 2)
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "REJECT")

            # 5) ZK proof failure -> REJECT (exit 2)
            kl.record_run(
                "cand_badzk", ledger_path=lp, e2e_path=p_keep_e2e,
                baseline_e2e_path=base_e2e_p, zk_proof_override=False,
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_zk = kl.main(["gate", "--candidate", "cand_badzk", "--ledger", str(lp), "--json"])
            self.assertEqual(rc_zk, 2)
            self.assertEqual(json.loads(buf.getvalue())["verdict"], "REJECT")

            # 6) Markdown report contains all 3 sections and recorded runs
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_rep = kl.main(["report", "--ledger", str(lp)])
            self.assertEqual(rc_rep, 0)
            md = buf.getvalue()
            self.assertIn("## 1. AI Speed, E2E Overhead & Consensus Gate", md)
            self.assertIn("## 2. Useful vs Useless Hashrate & 4-Spark Cluster Power", md)
            self.assertIn("## 3. Energy Efficiency & Baseline Deltas", md)
            self.assertIn("`cand_keep`", md)
            self.assertIn("**KEEP**", md)
            self.assertIn("**REJECT**", md)
            self.assertIn("`v0.3.3`", md)
            self.assertIn("`stock_mia`", md)

            # 7) Re-seeding without --force preserves candidate rows
            reseeded = kl.seed_historical_baselines(ROOT / "benchmarks", lp, preserve_candidates=True)
            self.assertIsNotNone(kl.find_run(reseeded, "cand_keep"))

    def test_concurrent_dw_derivation_with_matched_off_trace(self):
        on = make_conc_fixture(pf_tfs=40.0, pf_w=195.0)
        off = make_conc_fixture(pf_tfs=0.0, pf_w=175.0)
        k = kl.parse_concurrent_json(on, off_data=off)
        self.assertAlmostEqual(k["useful_tfs_per_total_w"], 40.0 / 195.0, places=4)
        self.assertAlmostEqual(k["useful_tfs_per_dw"], 2.0, places=3)

        # If OFF trace had higher W (e.g., different clock regime), never emit bogus negative dW!
        off_higher = make_conc_fixture(pf_tfs=0.0, pf_w=218.08)
        k2 = kl.parse_concurrent_json(on, off_data=off_higher)
        self.assertNotIn("useful_tfs_per_dw", k2)


class TestBenchKpiSuite(unittest.TestCase):
    def test_preflight_pass_and_failure_modes(self):
        def ok_exec(cmd, **kw):
            return bks.RunResult(0, "2184, 61.5, 42.10, 12\nMemAvailable:    6291456 kB\n")

        def ok_http(url, **kw):
            return 200, "tensorfold:requests_running 0\ntensorfold:requests_waiting 0\n"

        pf = bks.run_preflight(exec_cmd=ok_exec, http_get=ok_http, local_hostname="spark-1")
        self.assertTrue(pf["ok"])
        self.assertEqual(len(pf["nodes"]), 4)
        self.assertEqual(pf["traffic"]["requests_running"], 0)

        # Clock drift failure (2392 MHz outside 2184-2190)
        def drift_exec(cmd, **kw):
            if "spark-3" in cmd:
                return bks.RunResult(0, "2392, 62.0, 50.0, 20\nMemAvailable:    6291456 kB\n")
            return ok_exec(cmd)

        pf_clk = bks.run_preflight(exec_cmd=drift_exec, http_get=ok_http, local_hostname="spark-1")
        self.assertFalse(pf_clk["ok"])
        self.assertTrue(any("spark-3" in f and "2392" in f for f in pf_clk["failures"]))

        # Over-temp (>= 72C) & low MemAvailable (< 3.5 GiB) & active traffic
        def bad_exec(cmd, **kw):
            if "spark-2" in cmd:
                return bks.RunResult(0, "2190, 74.5, 80.0, 99\nMemAvailable:    2097152 kB\n")
            return ok_exec(cmd)

        def busy_http(url, **kw):
            return 200, "tensorfold:requests_running 2\ntensorfold:requests_waiting 1\n"

        pf_bad = bks.run_preflight(exec_cmd=bad_exec, http_get=busy_http, local_hostname="spark-1")
        self.assertFalse(pf_bad["ok"])
        joined = " | ".join(pf_bad["failures"])
        self.assertIn("74.5C", joined)
        self.assertIn("MemAvailable", joined)
        self.assertIn("external traffic active", joined)

    def test_summarize_trials_median_and_iqr_jitter(self):
        st = bks.summarize_trials([200.0, 208.0, 204.0])
        self.assertEqual(st["n"], 3)
        self.assertEqual(st["median"], 204.0)
        self.assertEqual(st["q1"], 202.0)
        self.assertEqual(st["q3"], 206.0)
        self.assertEqual(st["iqr"], 4.0)
        self.assertAlmostEqual(st["iqr_jitter_pct"], (4.0 / 204.0) * 100.0, places=2)

    def test_micro_suite_multi_trial_and_guaranteed_profile_restore(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Create fake executables so exe.exists() is True
            pearl_dir = root / "ds41f-engine" / "engine" / "build" / "pearl"
            exp_dir = root / "experiments" / "build"
            pearl_dir.mkdir(parents=True)
            exp_dir.mkdir(parents=True)
            for p in [
                pearl_dir / "test_pearl_v3_e2e",
                pearl_dir / "test_pearl_v4_e2e",
                exp_dir / "bench_tma_sm121",
                exp_dir / "bench_kv_e8",
                exp_dir / "bench_spec_tree",
            ]:
                p.write_text("#!/bin/sh\nexit 0\n")

            calls: list[list[str]] = []
            tma_vals = [207.8, 208.6, 209.0]
            tma_idx = [0]

            def mock_exec(cmd, **kw):
                calls.append(list(cmd))
                exe = Path(cmd[0]).name
                if exe == "pearl-ctl.sh":
                    return bks.RunResult(0, "ok\n")
                if exe == "test_pearl_v3_e2e":
                    return bks.RunResult(0, SAMPLE_V3_STDOUT, elapsed_s=1.2)
                if exe == "test_pearl_v4_e2e":
                    return bks.RunResult(0, SAMPLE_V4_STDOUT, elapsed_s=2.5)
                if exe == "bench_tma_sm121":
                    v = tma_vals[tma_idx[0] % len(tma_vals)]
                    tma_idx[0] += 1
                    return bks.RunResult(0, SAMPLE_TMA_STDOUT.replace("208.6", f"{v:.1f}"), elapsed_s=0.7)
                if exe == "bench_kv_e8":
                    return bks.RunResult(0, SAMPLE_E8_STDOUT, elapsed_s=1.8)
                if exe == "bench_spec_tree":
                    return bks.RunResult(0, SAMPLE_TREE_STDOUT, elapsed_s=0.4)
                return bks.RunResult(0, "")

            out_json = root / "benchmarks" / "micro_out.json"
            payload = bks.run_micro_suite(
                trials=3, root=root, settle_s=0.0, restore_profile="high",
                out_path=out_json, exec_cmd=mock_exec, sleep_fn=lambda _: None,
            )
            self.assertTrue(payload["zk_proof_ok"])
            self.assertEqual(payload["benchmarks"]["test_pearl_v3_e2e"]["summary"]["v3_4x_tmac_s"]["median"], 255.5)
            self.assertEqual(payload["benchmarks"]["test_pearl_v4_e2e"]["summary"]["v4_4x_tfs"]["median"], 510.9)
            self.assertAlmostEqual(
                payload["benchmarks"]["bench_tma_sm121"]["summary"]["tma_3s_4096_4x_tfs"]["median"], 834.4, places=1
            )
            # First call paused mining, last call restored profile high
            self.assertEqual(calls[0][-2:], ["profile", "off"])
            self.assertEqual(calls[-1][-2:], ["profile", "high"])
            # Micro JSON ingests cleanly into kpi_ledger
            parsed_k = kl.parse_micro_or_idle_json(json.loads(out_json.read_text()))
            self.assertEqual(parsed_k["useless_v3_tmac_s"], 255.5)
            self.assertAlmostEqual(parsed_k["useless_v4_tfs"], 834.4, places=1)
            self.assertTrue(parsed_k["zk_proof_ok"])

            # Verify finally: STILL restores profile high even if a binary raises!
            calls_err: list[list[str]] = []

            def crash_exec(cmd, **kw):
                calls_err.append(list(cmd))
                if Path(cmd[0]).name == "test_pearl_v3_e2e":
                    raise RuntimeError("boom")
                return bks.RunResult(0, "")

            with self.assertRaises(RuntimeError):
                bks.run_micro_suite(
                    trials=2, root=root, settle_s=0.0, restore_profile="high",
                    exec_cmd=crash_exec, sleep_fn=lambda _: None,
                )
            self.assertEqual(calls_err[-1][-2:], ["profile", "high"])

    def test_isolated_systemd_cmd_has_no_wait_flag(self):
        cmd = bks.build_isolated_systemd_cmd(root=Path("/tmp/fp8"), extra_env={"PEARL_TMA": "1"})
        self.assertNotIn("--wait", cmd)
        self.assertIn("--unit=ds41f-bench", cmd)
        self.assertIn("Type=oneshot", cmd)
        self.assertIn("RemainAfterExit=yes", cmd)
        self.assertIn("KillMode=none", cmd)
        self.assertIn("LimitMEMLOCK=infinity", cmd)
        self.assertIn("--setenv=LISTEN_ADDRS=127.0.0.1", cmd)
        self.assertIn("--setenv=PORT=8899", cmd)
        self.assertIn("--setenv=PEARL_TMA=1", cmd)

    def test_isolated_ab_watchdog_lifecycle_happy_and_crash_restore(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lp = root / "benchmarks" / "kpi_ledger.json"
            kl.seed_historical_baselines(ROOT / "benchmarks", lp, preserve_candidates=False)

            base_e2e = root / "benchmarks" / "base_e2e.json"
            base_e2e.write_text(json.dumps(make_e2e_fixture()))

            cmds_run: list[list[str]] = []

            def happy_exec(cmd, **kw):
                cmds_run.append(list(cmd))
                joined = " ".join(cmd)
                if "bench_code_e2e.py" in joined:
                    out_idx = cmd.index("--out") + 1
                    Path(cmd[out_idx]).write_text(json.dumps(make_e2e_fixture(tps_64k=126.0)))
                elif "bench_concurrent_saturation.py" in joined:
                    out_idx = cmd.index("--out") + 1
                    Path(cmd[out_idx]).write_text(json.dumps(make_conc_fixture(pf_w=175.0)))
                elif "is-failed" in joined:
                    return bks.RunResult(1, "active\n")
                return bks.RunResult(0, "ok\n")

            def happy_http(url, **kw):
                return 200, "ok"

            res = bks.run_isolated_ab(
                label="cand_tma_iso",
                root=root,
                ledger_path=lp,
                baseline_e2e_path=base_e2e,
                extra_env={"PEARL_TMA": "1"},
                exec_cmd=happy_exec,
                http_get=happy_http,
                sleep_fn=lambda _: None,
            )
            self.assertTrue(res["parity_report"]["ok"])
            self.assertEqual(res["entry"]["kpis"]["gate_verdict"], "KEEP")

            # Verify exact safety ordering:
            flat = [" ".join(c) for c in cmds_run]
            idx_stop_wd = next(i for i, s in enumerate(flat) if "stop spark-cluster-watchdog.timer" in s)
            idx_stop_prod = next(i for i, s in enumerate(flat) if "stop ds41f-1214.service" in s)
            idx_launch = next(i for i, s in enumerate(flat) if "systemd-run" in s and "--unit=ds41f-bench" in s)
            idx_start_prod = next(i for i, s in enumerate(flat) if "start ds41f-1214.service" in s)
            idx_start_wd = next(i for i, s in enumerate(flat) if "start spark-cluster-watchdog.timer" in s)
            idx_prof_high = next(i for i, s in enumerate(flat) if "pearl-ctl.sh profile high" in s)

            self.assertLess(idx_stop_wd, idx_stop_prod)
            self.assertLess(idx_stop_prod, idx_launch)
            self.assertLess(idx_launch, idx_start_prod)
            self.assertLess(idx_launch, idx_start_wd)
            self.assertLess(idx_launch, idx_prof_high)

            # Crash path: bench_code_e2e.py fails -> MUST STILL restore :8888, watchdog timer, and profile high!
            crash_cmds: list[list[str]] = []

            def crash_exec(cmd, **kw):
                crash_cmds.append(list(cmd))
                joined = " ".join(cmd)
                if "bench_code_e2e.py" in joined:
                    return bks.RunResult(1, "", "simulated OOM crash")
                if "is-failed" in joined:
                    return bks.RunResult(1, "active\n")
                return bks.RunResult(0, "ok\n")

            with self.assertRaises(RuntimeError):
                bks.run_isolated_ab(
                    label="cand_crash",
                    root=root,
                    ledger_path=lp,
                    exec_cmd=crash_exec,
                    http_get=happy_http,
                    sleep_fn=lambda _: None,
                )
            crash_flat = [" ".join(c) for c in crash_cmds]
            self.assertTrue(any("start ds41f-1214.service" in s for s in crash_flat))
            self.assertTrue(any("start spark-cluster-watchdog.timer" in s for s in crash_flat))
            self.assertTrue(any("pearl-ctl.sh profile high" in s for s in crash_flat))

    def test_idle_v3_sample_and_contamination_guard(self):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "idle_v3.json"
            clock_t = [1000.0]

            def fake_mono():
                v = clock_t[0]
                return v

            def fake_sleep(dt_s):
                clock_t[0] += dt_s

            stat_calls = [0]

            def fake_stats():
                # 5 seconds of 240 T-MAC/s cluster -> 480 TOP/s cluster -> 120 TOP/s rank 0 -> +600 TOP over 5s
                i = stat_calls[0]
                stat_calls[0] += 1
                # First call is st_start (t=0), middle calls are samples, last call is st_end (t=5s)
                elapsed = clock_t[0] - 1000.0
                return {
                    "cert_version": 3,
                    "protocol": "v3-int7",
                    "tmac_s": 60.0,
                    "cluster_est_tmac_s": 240.0,
                    "idle_tflops": 10000.0 + 120.0 * elapsed,
                    "idle_duty": 0.85,
                    "proofs_submitted": 10 + (1 if elapsed >= 4.0 else 0),
                    "proofs_accepted": 10 + (1 if elapsed >= 4.0 else 0),
                }

            def fake_exec(cmd, **kw):
                return bks.RunResult(0, "2190, 68.0, 70.0, 95\nMemAvailable:    6291456 kB\n")

            def clean_http(url, **kw):
                return 200, "tensorfold:requests_running 0\ntensorfold:requests_waiting 0\n"

            res = bks.run_idle_v3_sample(
                duration_s=5,
                quiet_idle_w=38.0,
                out_path=out_p,
                exec_cmd=fake_exec,
                http_get=clean_http,
                read_stats=fake_stats,
                sleep_fn=fake_sleep,
                monotonic_fn=fake_mono,
                local_hostname="spark-1",
            )
            # 4 Sparks * 70W = 280W, dW = 242W; 240 T-MAC/s = 480 TOP/s
            self.assertFalse(res["contaminated"])
            self.assertAlmostEqual(res["cluster_avg_w"], 280.0, places=1)
            self.assertAlmostEqual(res["cluster_tmac_s"], 240.0, places=1)
            self.assertAlmostEqual(res["cluster_tops_s"], 480.0, places=1)
            self.assertAlmostEqual(res["useless_tops_per_w"], 480.0 / 280.0, places=3)
            self.assertAlmostEqual(res["useless_tops_per_dw"], 480.0 / 242.0, places=3)

            # Ingest idle-v3 output into kpi_ledger cleanly
            k = kl.parse_micro_or_idle_json(json.loads(out_p.read_text()))
            self.assertAlmostEqual(k["useless_v3_tmac_s"], 240.0, places=1)
            self.assertAlmostEqual(k["useless_tops_per_w"], 480.0 / 280.0, places=3)
            self.assertAlmostEqual(k["useless_tops_per_dw"], 480.0 / 242.0, places=3)

            # Contamination guard: requests_running spikes mid-window -> raises RuntimeError
            tick = [0]

            def spike_http(url, **kw):
                tick[0] += 1
                if tick[0] >= 3:
                    return 200, "tensorfold:requests_running 1\n"
                return 200, "tensorfold:requests_running 0\n"

            with self.assertRaises(RuntimeError):
                bks.run_idle_v3_sample(
                    duration_s=5,
                    quiet_idle_w=38.0,
                    exec_cmd=fake_exec,
                    http_get=spike_http,
                    read_stats=fake_stats,
                    sleep_fn=fake_sleep,
                    monotonic_fn=fake_mono,
                    local_hostname="spark-1",
                )


if __name__ == "__main__":
    unittest.main()
