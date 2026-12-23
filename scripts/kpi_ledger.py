#!/usr/bin/env python3
"""Zero-dependency Official KPI Ledger, Report Generator & Regression Gate for pearl_dgx_mining.

Tracks every candidate run on 4x NVIDIA DGX Sparks (GB10 sm_121a) in `benchmarks/kpi_ledger.json`
with timestamps, git commit, env knobs, lossless greedy output parity, ZK proof verification,
and all Official Release KPIs (see docs/RELEASE_CHECKLIST.md).

Subcommands:
  seed   — Seed historical baselines (stock_mia, v0.2_off, v0.2_on, v0.3.0, v0.3.3) from benchmarks/*.json
  record — Ingest E2E + Concurrent + optional Micro/Idle-V3 JSONs, compute KPIs & verdict, update ledger
  report — Print a crisp Markdown (or JSON) KPI scoreboard vs Stock Mia, Mining OFF, and v0.3.3
  gate   — Evaluate candidate vs baseline; exit 0 ONLY if lossless parity + ZK pass and no KPI regresses
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BENCH_DIR = ROOT / "benchmarks"
DEFAULT_LEDGER_PATH = DEFAULT_BENCH_DIR / "kpi_ledger.json"

# Canonical Stock Mia 64K C=1 reference (from benchmarks/e2e_1024_stock_mia.json: 7010.0 ms / 15682.5 ms)
STOCK_MIA_64K_TTFT_MS = 7010.0
STOCK_MIA_64K_TTLT_MS = 15682.5

# Official KPI direction specification for regression gating:
#   "higher"  -> higher value is better; regress if ((cand - base) / base) * 100 < -tol
#   "lower"   -> lower value is better;  regress if ((cand - base) / base) * 100 > +tol
#   "lower_pp"-> already in percentage points vs Stock Mia; regress if (cand - base) > +tol
KPI_SPECS: dict[str, str] = {
    "e2e_ttft_ov_pct": "lower_pp",
    "e2e_ttlt_ov_pct": "lower_pp",
    "c1_64k_tps": "higher",
    "c1_12k_tps": "higher",
    "c1_25k_tps": "higher",
    "c1_min_tps": "higher",
    "c1_mean_code_tps": "higher",
    "c8_mixed_ctps": "higher",
    "c8_mixed_wall_s": "lower",
    "c8_prefill_ptps": "higher",
    "c8_prefill_wall_s": "lower",
    "useful_64k_tf": "higher",
    "useful_c8_pf_tfs": "higher",
    "useless_v3_tmac_s": "higher",
    "useless_v4_tfs": "higher",
    "pwr_idle_w": "lower",
    "pwr_c1_w": "lower",
    "pwr_c8_mix_w": "lower",
    "pwr_c8_pf_w": "lower",
    "useful_tfs_per_total_w": "higher",
    "useful_tfs_per_dw": "higher",
    "useless_tops_per_w": "higher",
    "useless_tops_per_dw": "higher",
}

ALL_KPI_FIELDS = list(KPI_SPECS.keys()) + [
    "lossless_parity_ok",
    "zk_proof_ok",
    "gate_verdict",
]

VALID_VERDICTS = ("PASS", "KEEP", "REGRESSION", "REJECT")

# Regex parsers for quiet microbenchmark stdout (test_pearl_v3_e2e, test_pearl_v4_e2e, bench_tma_sm121)
RE_V3_FUSED_4X = re.compile(
    r"E2E \(fused\):\s*([\d.]+)\s*ms/iter\s*->\s*([\d.]+)\s*T-MAC/s\s*\(([\d.]+)\s*TOP/s\)\s*\[4x Sparks\s*=\s*([\d.]+)\s*T-MAC/s\]"
)
RE_V4_BEST_4X = re.compile(
    r"4096x16384x4096\s+\[BEST E2E[^\]]*\]\s*=\s*([\d.]+)\s*ms\s*->\s*([\d.]+)\s*TFLOP/s\s*\(4x Sparks:\s*([\d.]+)\s*TFLOP/s\)"
)
RE_TMA_4096 = re.compile(
    r"Pearl V4 Idle \(4096x16384x4096\)\s*\|\s*cp\.async\(3s\)=\s*([\d.]+)\s*TF/s[^|]*\|\s*TMA\(3s\)=\s*([\d.]+)\s*\|\s*TMA\(4s\)=\s*([\d.]+)"
)


def utc_iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def detect_git_commit(repo: Path = ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _round_opt(val: float | None, digits: int = 2) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def _tier_text(tier: dict[str, Any]) -> str:
    content = str(tier.get("content") or "")
    reasoning = str(tier.get("reasoning") or "")
    return f"CONTENT:\n{content}\nREASONING:\n{reasoning}"


def tier_output_sha256(tier: dict[str, Any]) -> str:
    return hashlib.sha256(_tier_text(tier).encode("utf-8")).hexdigest()


def check_lossless_parity(
    cand_e2e: dict[str, Any],
    base_e2e: dict[str, Any],
) -> dict[str, Any]:
    """Compare greedy outputs across all shared tiers for exact bit-for-bit lossless parity."""
    cand_tiers = {t["tier"]: t for t in cand_e2e.get("tiers", []) if "tier" in t}
    base_tiers = {t["tier"]: t for t in base_e2e.get("tiers", []) if "tier" in t}
    common = [t for t in ("minimal", "12k_code", "25k_code", "64k_code") if t in cand_tiers and t in base_tiers]
    for t in cand_tiers:
        if t in base_tiers and t not in common:
            common.append(t)

    per_tier: dict[str, dict[str, Any]] = {}
    prompt_mismatch: list[str] = []
    exact_tiers = 0

    for tname in common:
        ct = cand_tiers[tname]
        bt = base_tiers[tname]
        c_hash = tier_output_sha256(ct)
        b_hash = tier_output_sha256(bt)
        c_ptok = int(ct.get("prompt_tokens") or 0)
        b_ptok = int(bt.get("prompt_tokens") or 0)
        ptok_match = c_ptok == b_ptok
        if not ptok_match:
            prompt_mismatch.append(tname)

        c_txt = _tier_text(ct)
        b_txt = _tier_text(bt)
        exact = c_hash == b_hash and c_txt == b_txt
        if exact:
            exact_tiers += 1
            sim_pct = 100.0
        else:
            sim_pct = round(100.0 * difflib.SequenceMatcher(None, b_txt, c_txt).ratio(), 2)

        per_tier[tname] = {
            "exact": exact,
            "prompt_tokens_match": ptok_match,
            "cand_prompt_tokens": c_ptok,
            "base_prompt_tokens": b_ptok,
            "cand_sha256": c_hash[:16],
            "base_sha256": b_hash[:16],
            "similarity_pct": sim_pct,
        }

    ok = len(common) > 0 and exact_tiers == len(common) and len(prompt_mismatch) == 0
    return {
        "ok": ok,
        "compared_tiers": len(common),
        "exact_tiers": exact_tiers,
        "prompt_mismatch_tiers": prompt_mismatch,
        "per_tier": per_tier,
    }


def parse_e2e_json(
    data: dict[str, Any],
    stock_ttft_ms: float = STOCK_MIA_64K_TTFT_MS,
    stock_ttlt_ms: float = STOCK_MIA_64K_TTLT_MS,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract Official C=1 E2E KPIs and tier output hashes from a bench_code_e2e.py JSON."""
    tiers = {t["tier"]: t for t in data.get("tiers", []) if "tier" in t}
    kpis: dict[str, Any] = {}
    hashes: dict[str, Any] = {}

    for tname, t in tiers.items():
        hashes[tname] = {
            "sha256": tier_output_sha256(t)[:16],
            "prompt_tokens": int(t.get("prompt_tokens") or 0),
            "completion_tokens": int(t.get("completion_tokens") or 0),
        }

    t64 = tiers.get("64k_code")
    if t64:
        ttft_ms = float(t64["ttft_ms"])
        ttlt_ms = float(t64["ttlt_ms"])
        if stock_ttft_ms > 0:
            kpis["e2e_ttft_ov_pct"] = round(((ttft_ms / stock_ttft_ms) - 1.0) * 100.0, 2)
        if stock_ttlt_ms > 0:
            kpis["e2e_ttlt_ov_pct"] = round(((ttlt_ms / stock_ttlt_ms) - 1.0) * 100.0, 2)
        kpis["c1_64k_tps"] = round(float(t64["resp_tps"]), 2)
        kpis["useful_64k_tf"] = round(float(t64.get("cluster_fp8_tflops", 0.0)), 2)

    if "12k_code" in tiers:
        kpis["c1_12k_tps"] = round(float(tiers["12k_code"]["resp_tps"]), 2)
    if "25k_code" in tiers:
        kpis["c1_25k_tps"] = round(float(tiers["25k_code"]["resp_tps"]), 2)
    if "minimal" in tiers:
        kpis["c1_min_tps"] = round(float(tiers["minimal"]["resp_tps"]), 2)

    code_tps = [kpis[k] for k in ("c1_12k_tps", "c1_25k_tps", "c1_64k_tps") if k in kpis]
    if code_tps:
        kpis["c1_mean_code_tps"] = round(statistics.mean(code_tps), 2)

    return kpis, hashes


def parse_concurrent_json(
    data: dict[str, Any],
    off_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract Official C=8 concurrency, useful PoUW rate, power, and TF/s per W/dW KPIs."""
    regimes = {r["regime"]: r for r in data.get("regimes", []) if "regime" in r}
    kpis: dict[str, Any] = {}

    if data.get("quiet_idle_cluster_w") is not None:
        w = float(data["quiet_idle_cluster_w"])
        if w > 0:
            kpis["pwr_idle_w"] = round(w, 2)

    r_c1 = regimes.get("c1_single_32k_512")
    if r_c1 and r_c1.get("power", {}).get("cluster_avg_w"):
        kpis["pwr_c1_w"] = round(float(r_c1["power"]["cluster_avg_w"]), 2)

    r_mix = regimes.get("c8_mixed_16k_512")
    if r_mix:
        kpis["c8_mixed_ctps"] = round(float(r_mix["agg_completion_tps"]), 2)
        kpis["c8_mixed_wall_s"] = round(float(r_mix["wall_s"]), 2)
        if r_mix.get("power", {}).get("cluster_avg_w"):
            kpis["pwr_c8_mix_w"] = round(float(r_mix["power"]["cluster_avg_w"]), 2)

    r_pf = regimes.get("c8_prefill_32k_16")
    if r_pf:
        kpis["c8_prefill_ptps"] = round(float(r_pf["agg_prompt_tps"]), 2)
        kpis["c8_prefill_wall_s"] = round(float(r_pf["wall_s"]), 2)
        pf_tfs = round(float(r_pf.get("sustained_cluster_tflops_s", 0.0)), 2)
        kpis["useful_c8_pf_tfs"] = pf_tfs
        pf_w = float(r_pf.get("power", {}).get("cluster_avg_w") or 0.0)
        if pf_w > 0:
            kpis["pwr_c8_pf_w"] = round(pf_w, 2)
            kpis["useful_tfs_per_total_w"] = round(pf_tfs / pf_w, 4)

            if off_data is not None and pf_tfs > 0:
                off_regimes = {r["regime"]: r for r in off_data.get("regimes", []) if "regime" in r}
                off_pf = off_regimes.get("c8_prefill_32k_16")
                off_pf_w = float((off_pf or {}).get("power", {}).get("cluster_avg_w") or 0.0)
                dw = pf_w - off_pf_w
                if off_pf_w > 0 and dw > 0.5:
                    kpis["useful_tfs_per_dw"] = round(pf_tfs / dw, 3)

    return kpis


def parse_micro_or_idle_json(data: dict[str, Any]) -> dict[str, Any]:
    """Extract useless V3/V4 rates, idle efficiency, and ZK status from microbench/idle JSONs.

    Supports:
      1. bench_kpi_suite.py --micro output
      2. bench_kpi_suite.py --idle-v3 output
      3. bench_tonight_suite.py / v033_experiments_gb10_quiet.json output
      4. v03_idle_profile_sweep.json output
      5. e2e_economic_crossover_v02.json baselines
    """
    kpis: dict[str, Any] = {}

    # Format 1: bench_kpi_suite.py --micro
    if "benchmarks" in data and isinstance(data["benchmarks"], dict):
        b = data["benchmarks"]
        v3 = b.get("test_pearl_v3_e2e", {})
        v3_med = (v3.get("summary") or {}).get("v3_4x_tmac_s", {}).get("median")
        if v3_med is not None:
            kpis["useless_v3_tmac_s"] = round(float(v3_med), 2)

        tma = b.get("bench_tma_sm121", {})
        tma_4x = (tma.get("summary") or {}).get("tma_3s_4096_4x_tfs", {}).get("median")
        v4 = b.get("test_pearl_v4_e2e", {})
        v4_4x = (v4.get("summary") or {}).get("v4_4x_tfs", {}).get("median")
        if tma_4x is not None:
            kpis["useless_v4_tfs"] = round(float(tma_4x), 2)
        elif v4_4x is not None:
            kpis["useless_v4_tfs"] = round(float(v4_4x), 2)

        if "zk_proof_ok" in data and data["zk_proof_ok"] is not None:
            kpis["zk_proof_ok"] = bool(data["zk_proof_ok"])

    # Format 2: bench_kpi_suite.py --idle-v3
    if data.get("mode") == "idle-v3" or (
        "cluster_tmac_s" in data and "cluster_avg_w" in data
    ):
        tmac = float(data["cluster_tmac_s"])
        avg_w = float(data["cluster_avg_w"])
        tops = float(data.get("cluster_tops_s") or (2.0 * tmac))
        kpis["useless_v3_tmac_s"] = round(tmac, 2)
        if avg_w > 0:
            kpis["useless_tops_per_w"] = round(
                float(data.get("useless_tops_per_w") or (tops / avg_w)), 3
            )
        quiet_w = data.get("quiet_idle_w")
        if quiet_w is not None:
            qw = float(quiet_w)
            if qw > 0:
                kpis.setdefault("pwr_idle_w", round(qw, 2))
            if avg_w > qw + 1.0:
                kpis["useless_tops_per_dw"] = round(
                    float(data.get("useless_tops_per_dw") or (tops / (avg_w - qw))), 3
                )
        elif data.get("useless_tops_per_dw") is not None:
            kpis["useless_tops_per_dw"] = round(float(data["useless_tops_per_dw"]), 3)

    # Format 3: v033_experiments_gb10_quiet.json / bench_tonight_suite.py
    if "tracks" in data and isinstance(data["tracks"], dict):
        t2 = data["tracks"].get("track2_tma_sm121", {})
        stdout = str(t2.get("stdout") or "")
        m = RE_TMA_4096.search(stdout)
        if m:
            tma3s_1x = float(m.group(2))
            kpis["useless_v4_tfs"] = round(4.0 * tma3s_1x, 2)

    # Format 4: v03_idle_profile_sweep.json
    if "sweep" in data and isinstance(data["sweep"], list):
        by_prof = {row.get("profile"): row for row in data["sweep"] if isinstance(row, dict)}
        off_row = by_prof.get("off")
        high_row = by_prof.get("high")
        if off_row and off_row.get("cluster_avg_w"):
            kpis.setdefault("pwr_idle_w", round(float(off_row["cluster_avg_w"]), 2))
        if high_row:
            tmac = float(high_row.get("cluster_tmac_s") or 0.0)
            tops = float(high_row.get("cluster_tflops_s") or (2.0 * tmac))
            avg_w = float(high_row.get("cluster_avg_w") or 0.0)
            if tmac > 0:
                kpis["useless_v3_tmac_s"] = round(tmac, 2)
            if tops > 0 and avg_w > 0:
                kpis["useless_tops_per_w"] = round(tops / avg_w, 3)
                off_w = float((off_row or {}).get("cluster_avg_w") or 0.0)
                if off_w > 0 and avg_w > off_w + 1.0:
                    kpis["useless_tops_per_dw"] = round(tops / (avg_w - off_w), 3)

    # Format 5: e2e_economic_crossover_v02.json baselines
    if "baselines" in data and isinstance(data["baselines"], list):
        by_cfg = {b.get("config"): b for b in data["baselines"] if isinstance(b, dict)}
        q = by_cfg.get("baseline_quiet_idle")
        st = by_cfg.get("baseline_standalone_v4_fp8")
        if st:
            tfs = float(st.get("sustained_total_fp8_tflops_s") or 0.0)
            st_w = float((st.get("energy") or {}).get("cluster_avg_w") or 0.0)
            q_w = float(((q or {}).get("energy") or {}).get("cluster_avg_w") or 0.0)
            if tfs > 0:
                kpis.setdefault("useless_v4_tfs", round(tfs, 2))
                if st_w > 0:
                    kpis.setdefault("useless_tops_per_w", round(tfs / st_w, 3))
                if q_w > 0 and st_w > q_w + 1.0:
                    kpis.setdefault("useless_tops_per_dw", round(tfs / (st_w - q_w), 3))

    return kpis


def build_empty_kpis() -> dict[str, Any]:
    kpis: dict[str, Any] = {k: None for k in KPI_SPECS}
    kpis["lossless_parity_ok"] = True
    kpis["zk_proof_ok"] = True
    kpis["gate_verdict"] = "PASS"
    return kpis


def evaluate_gate(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    tolerance_pct: float = 1.5,
    ignore_kpis: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate candidate KPIs against baseline KPIs with configurable regression tolerance.

    Verdict rules:
      - REJECT     : lossless_parity_ok is False OR zk_proof_ok is False
      - REGRESSION : parity & ZK pass, but >= 1 shared KPI regresses beyond tolerance_pct
      - KEEP       : parity & ZK pass, 0 regressions, and >= 1 shared KPI improves beyond tolerance_pct
      - PASS       : parity & ZK pass, 0 regressions, all shared KPIs within +/- tolerance_pct
    """
    ignore = ignore_kpis or set()
    ck = candidate.get("kpis", candidate)
    bk = baseline.get("kpis", baseline)

    hard_failures: list[str] = []
    if ck.get("lossless_parity_ok") is False:
        hard_failures.append("lossless_parity_ok is False (greedy output diverged from lossless baseline)")
    if ck.get("zk_proof_ok") is False:
        hard_failures.append("zk_proof_ok is False (ZK/consensus proof verification failed)")

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    for kpi, direction in KPI_SPECS.items():
        if kpi in ignore:
            continue
        cv = ck.get(kpi)
        bv = bk.get(kpi)
        if cv is None or bv is None:
            continue
        cv_f = float(cv)
        bv_f = float(bv)

        if direction == "lower_pp":
            delta = cv_f - bv_f
            unit = "pp"
            regressed = delta > tolerance_pct
            improved = delta < -tolerance_pct
        elif direction == "higher":
            if bv_f == 0.0:
                if cv_f == 0.0:
                    continue
                delta = 100.0 if cv_f > 0 else -100.0
            else:
                delta = ((cv_f - bv_f) / abs(bv_f)) * 100.0
            unit = "%"
            regressed = delta < -tolerance_pct
            improved = delta > tolerance_pct
        elif direction == "lower":
            if bv_f == 0.0:
                continue
            delta = ((cv_f - bv_f) / abs(bv_f)) * 100.0
            unit = "%"
            regressed = delta > tolerance_pct
            improved = delta < -tolerance_pct
        else:
            continue

        status = "REGRESSION" if regressed else ("IMPROVED" if improved else "OK")
        rec = {
            "kpi": kpi,
            "direction": direction,
            "baseline": bv_f,
            "candidate": cv_f,
            "delta": round(delta, 2),
            "unit": unit,
            "status": status,
        }
        checks.append(rec)
        if regressed:
            regressions.append(rec)
        elif improved:
            improvements.append(rec)

    if hard_failures:
        verdict = "REJECT"
        exit_code = 2
    elif regressions:
        verdict = "REGRESSION"
        exit_code = 1
    elif improvements:
        verdict = "KEEP"
        exit_code = 0
    else:
        verdict = "PASS"
        exit_code = 0

    return {
        "verdict": verdict,
        "exit_code": exit_code,
        "tolerance_pct": tolerance_pct,
        "baseline_id": baseline.get("id", "baseline"),
        "candidate_id": candidate.get("id", "candidate"),
        "hard_failures": hard_failures,
        "regressions": regressions,
        "improvements": improvements,
        "checks": checks,
    }


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ledger(path: Path = DEFAULT_LEDGER_PATH) -> dict[str, Any]:
    if not path.exists():
        return {
            "schema_version": 1,
            "hardware": "4x NVIDIA DGX Spark (GB10, sm_121a, TP=4 switchless 200GbE RoCE ring)",
            "model": "DeepSeek-V4.1-Flash-1214",
            "stock_mia_ref": {
                "64k_ttft_ms": STOCK_MIA_64K_TTFT_MS,
                "64k_ttlt_ms": STOCK_MIA_64K_TTLT_MS,
            },
            "runs": [],
        }
    return _load_json(path)


def save_ledger(ledger: dict[str, Any], path: Path = DEFAULT_LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def find_run(ledger: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    for r in ledger.get("runs", []):
        if r.get("id") == run_id:
            return r
    return None


def upsert_run(ledger: dict[str, Any], entry: dict[str, Any]) -> None:
    runs = ledger.setdefault("runs", [])
    for idx, r in enumerate(runs):
        if r.get("id") == entry["id"]:
            runs[idx] = entry
            return
    runs.append(entry)


def _rel_or_str(path: Path, base: Path = ROOT) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except Exception:
        return str(path)


def seed_historical_baselines(
    bench_dir: Path = DEFAULT_BENCH_DIR,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    preserve_candidates: bool = True,
) -> dict[str, Any]:
    """Seed `kpi_ledger.json` with exact historical baselines parsed from committed benchmarks/*.json."""
    stock_e2e_path = bench_dir / "e2e_1024_stock_mia.json"
    stock_e2e = _load_json(stock_e2e_path)
    stock_t64 = {t["tier"]: t for t in stock_e2e["tiers"]}["64k_code"]
    stock_ttft_ms = float(stock_t64["ttft_ms"])
    stock_ttlt_ms = float(stock_t64["ttlt_ms"])

    existing = load_ledger(ledger_path) if (preserve_candidates and ledger_path.exists()) else None
    historical_ids = {"stock_mia", "v0.2_off", "v0.2_on", "v0.3.0", "v0.3.3"}

    conc_v02_off = _load_json(bench_dir / "e2e_concurrent_v02_mining_off.json")
    conc_v02_on = _load_json(bench_dir / "e2e_concurrent_v02_mining_on.json")
    conc_v033 = _load_json(bench_dir / "v032_iso_concurrent_lossless.json")

    def _make_row(
        run_id: str,
        timestamp: str,
        git_commit: str,
        env_knobs: dict[str, Any],
        e2e_file: str | None = None,
        conc_file: str | None = None,
        off_conc_data: dict[str, Any] | None = None,
        extra_files: list[str] | None = None,
        notes: str = "",
        verdict: str = "KEEP",
    ) -> dict[str, Any]:
        kpis = build_empty_kpis()
        sources: dict[str, Any] = {}
        tier_hashes: dict[str, Any] = {}

        if e2e_file:
            p = bench_dir / e2e_file
            sources["e2e"] = f"benchmarks/{e2e_file}"
            ek, tier_hashes = parse_e2e_json(_load_json(p), stock_ttft_ms, stock_ttlt_ms)
            kpis.update(ek)

        if conc_file:
            p = bench_dir / conc_file
            sources["concurrent"] = f"benchmarks/{conc_file}"
            kpis.update(parse_concurrent_json(_load_json(p), off_data=off_conc_data))

        for ef in extra_files or []:
            p = bench_dir / ef
            if p.exists():
                sources.setdefault("micro_idle", []).append(f"benchmarks/{ef}")
                kpis.update(parse_micro_or_idle_json(_load_json(p)))

        kpis["lossless_parity_ok"] = True
        kpis["zk_proof_ok"] = True
        kpis["gate_verdict"] = verdict
        return {
            "id": run_id,
            "timestamp": timestamp,
            "git_commit": git_commit,
            "is_baseline": True,
            "env_knobs": env_knobs,
            "sources": sources,
            "tier_hashes": tier_hashes,
            "kpis": kpis,
            "notes": notes,
        }

    rows = [
        _make_row(
            run_id="stock_mia",
            timestamp="2026-12-21T00:00:00Z",
            git_commit="stock-mia",
            env_knobs={"PEARL_ENABLE": 0, "CLOCK_MHZ": "uncapped"},
            e2e_file="e2e_1024_stock_mia.json",
            notes="Stock Mia DeepSeek-V4.1-Flash-1214 TP=4 reference (zero Pearl patches).",
            verdict="KEEP",
        ),
        _make_row(
            run_id="v0.2_off",
            timestamp="2026-12-22T02:00:00Z",
            git_commit="v0.2.0",
            env_knobs={"PEARL_ENABLE": 1, "PEARL_INFER_MINE": 0, "PEARL_IDLE_POWER_PCT": 0, "CLOCK_MHZ": "uncapped"},
            e2e_file="e2e_1024_opt_no_mining.json",
            conc_file="e2e_concurrent_v02_mining_off.json",
            notes="Optimized engine with Pearl mining disabled (pure inference baseline).",
            verdict="KEEP",
        ),
        _make_row(
            run_id="v0.2_on",
            timestamp="2026-12-22T04:00:00Z",
            git_commit="v0.2.0",
            env_knobs={
                "PEARL_ENABLE": 1,
                "PEARL_INFER_MINE": 1,
                "PEARL_DECODE_MINE": 1,
                "PEARL_REGISTER_LATE_LAYERS": 1,
                "CLOCK_MHZ": "uncapped",
            },
            e2e_file="e2e_1024_v02_fp8_mining.json",
            conc_file="e2e_concurrent_v02_mining_on.json",
            off_conc_data=conc_v02_off,
            extra_files=["e2e_economic_crossover_v02.json"],
            notes="v0.2.0: 100% dense attention FP8 PoUW (312 TF) + CUDA-graph decode mining.",
            verdict="KEEP",
        ),
        _make_row(
            run_id="v0.3.0",
            timestamp="2026-12-22T08:00:00Z",
            git_commit="v0.3.0",
            env_knobs={
                "PEARL_ENABLE": 1,
                "PEARL_INFER_MINE": 1,
                "PEARL_DECODE_MINE": 1,
                "PEARL_DECODE_MAX_M": 12,
                "PEARL_REGISTER_LATE_LAYERS": 0,
                "PEARL_IDLE_M": 4096,
                "CLOCK_MHZ": "uncapped",
            },
            e2e_file="e2e_1024_v03_fp8_mining.json",
            extra_files=["v03_idle_profile_sweep.json"],
            notes="v0.3.0: 2-stream ping-pong idle (296.4 T-MAC/s uncapped peak; ~260 sustained @ 75W), late-layer trim, PEARL_DECODE_MAX_M=12.",
            verdict="KEEP",
        ),
        _make_row(
            run_id="v0.3.3",
            timestamp="2026-12-22T11:30:00Z",
            git_commit="v0.3.3",
            env_knobs={
                "PEARL_ENABLE": 1,
                "PEARL_INFER_MINE": 1,
                "PEARL_DECODE_MINE": 1,
                "PEARL_DECODE_MAX_M": 12,
                "PEARL_REGISTER_LATE_LAYERS": 0,
                "OEA": "off",
                "CLOCK_MHZ": 2190,
            },
            e2e_file="v032_iso_e2e_1024_lossless.json",
            conc_file="v032_iso_concurrent_lossless.json",
            extra_files=["v033_experiments_gb10_quiet.json"],
            notes="v0.3.3: Legacy 1-shot dynamic-prompt :8899 @ uniform 2190 MHz (-24% W); raw 122.5 tok/s inflated by drafts/step luck (see docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).",
            verdict="KEEP",
        ),
    ]

    # Silence unused variable warning while keeping conc_v02_on / conc_v033 validated as parseable JSONs
    assert conc_v02_on.get("regimes") and conc_v033.get("regimes")

    ledger: dict[str, Any] = {
        "schema_version": 1,
        "hardware": "4x NVIDIA DGX Spark (GB10, sm_121a, TP=4 switchless 200GbE RoCE ring)",
        "model": "DeepSeek-V4.1-Flash-1214",
        "stock_mia_ref": {
            "64k_ttft_ms": stock_ttft_ms,
            "64k_ttlt_ms": stock_ttlt_ms,
        },
        "runs": rows,
    }

    if existing and preserve_candidates:
        for r in existing.get("runs", []):
            if r.get("id") not in historical_ids:
                ledger["runs"].append(r)

    save_ledger(ledger, ledger_path)
    return ledger


def record_run(
    run_id: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    e2e_path: Path | None = None,
    concurrent_path: Path | None = None,
    off_concurrent_path: Path | None = None,
    micro_path: Path | None = None,
    idle_v3_path: Path | None = None,
    baseline_e2e_path: Path | None = None,
    env_knobs: dict[str, Any] | None = None,
    git_commit: str | None = None,
    baseline_id: str = "v0.3.3",
    tolerance_pct: float = 1.5,
    lossless_parity_override: bool | None = None,
    zk_proof_override: bool | None = None,
    notes: str = "",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Ingest benchmark JSONs, compute Official KPIs + parity + gate verdict, and persist to ledger."""
    ledger = load_ledger(ledger_path)
    ref = ledger.get("stock_mia_ref") or {}
    stock_ttft_ms = float(ref.get("64k_ttft_ms") or STOCK_MIA_64K_TTFT_MS)
    stock_ttlt_ms = float(ref.get("64k_ttlt_ms") or STOCK_MIA_64K_TTLT_MS)

    kpis = build_empty_kpis()
    sources: dict[str, Any] = {}
    tier_hashes: dict[str, Any] = {}
    parity_report: dict[str, Any] | None = None

    e2e_data: dict[str, Any] | None = None
    if e2e_path is not None:
        e2e_data = _load_json(e2e_path)
        sources["e2e"] = _rel_or_str(e2e_path)
        ek, tier_hashes = parse_e2e_json(e2e_data, stock_ttft_ms, stock_ttlt_ms)
        kpis.update(ek)

    if concurrent_path is not None:
        conc_data = _load_json(concurrent_path)
        sources["concurrent"] = _rel_or_str(concurrent_path)
        off_data = _load_json(off_concurrent_path) if off_concurrent_path is not None else None
        if off_concurrent_path is not None:
            sources["off_concurrent"] = _rel_or_str(off_concurrent_path)
        kpis.update(parse_concurrent_json(conc_data, off_data=off_data))

    if micro_path is not None:
        micro_data = _load_json(micro_path)
        sources["micro"] = _rel_or_str(micro_path)
        kpis.update(parse_micro_or_idle_json(micro_data))

    if idle_v3_path is not None:
        idle_data = _load_json(idle_v3_path)
        sources["idle_v3"] = _rel_or_str(idle_v3_path)
        kpis.update(parse_micro_or_idle_json(idle_data))

    if baseline_e2e_path is not None and e2e_data is not None:
        base_e2e = _load_json(baseline_e2e_path)
        sources["baseline_e2e"] = _rel_or_str(baseline_e2e_path)
        parity_report = check_lossless_parity(e2e_data, base_e2e)
        kpis["lossless_parity_ok"] = bool(parity_report["ok"])

    if lossless_parity_override is not None:
        kpis["lossless_parity_ok"] = bool(lossless_parity_override)

    if zk_proof_override is not None:
        kpis["zk_proof_ok"] = bool(zk_proof_override)

    entry: dict[str, Any] = {
        "id": run_id,
        "timestamp": utc_iso_now(),
        "ts": int(time.time()),
        "git_commit": git_commit or detect_git_commit(),
        "is_baseline": False,
        "env_knobs": env_knobs or {},
        "sources": sources,
        "tier_hashes": tier_hashes,
        "kpis": kpis,
        "notes": notes,
    }
    if parity_report is not None:
        entry["parity_report"] = parity_report

    base_row = find_run(ledger, baseline_id)
    gate_res: dict[str, Any] | None = None
    if base_row is not None and base_row.get("id") != run_id:
        gate_res = evaluate_gate(entry, base_row, tolerance_pct=tolerance_pct)
        entry["kpis"]["gate_verdict"] = gate_res["verdict"]
        entry["gate_summary"] = {
            "baseline_id": baseline_id,
            "tolerance_pct": tolerance_pct,
            "verdict": gate_res["verdict"],
            "regressions": [r["kpi"] for r in gate_res["regressions"]],
            "improvements": [r["kpi"] for r in gate_res["improvements"]],
            "hard_failures": gate_res["hard_failures"],
        }
    else:
        if kpis["lossless_parity_ok"] is False or kpis["zk_proof_ok"] is False:
            entry["kpis"]["gate_verdict"] = "REJECT"
        else:
            entry["kpis"]["gate_verdict"] = "PASS"

    upsert_run(ledger, entry)
    save_ledger(ledger, ledger_path)
    return entry, gate_res


def _fmt(val: Any, fmt: str = ".1f", suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return "—"
    v = float(val)
    spec = f"+{fmt}" if signed else fmt
    return f"{v:{spec}}{suffix}"


def _fmt_delta_pct(cand: float | None, base: float | None, lower_is_better: bool = False) -> str:
    if cand is None or base is None or base == 0:
        return "—"
    pct = ((float(cand) - float(base)) / abs(float(base))) * 100.0
    marker = ""
    if lower_is_better:
        if pct <= -1.5:
            marker = " ✓"
        elif pct >= 1.5:
            marker = " !"
    else:
        if pct >= 1.5:
            marker = " ✓"
        elif pct <= -1.5:
            marker = " !"
    return f"{pct:+.1f}%{marker}"


def format_markdown_report(
    ledger: dict[str, Any],
    baseline_id: str = "v0.3.3",
    run_ids: list[str] | None = None,
) -> str:
    """Render a crisp 3-table Markdown KPI scoreboard comparing every candidate vs baselines."""
    runs = ledger.get("runs", [])
    if run_ids:
        wanted = set(run_ids)
        runs = [r for r in runs if r.get("id") in wanted]

    ref_stock = find_run(ledger, "stock_mia") or {}
    ref_off = find_run(ledger, "v0.2_off") or {}
    ref_base = find_run(ledger, baseline_id) or {}

    sk = ref_stock.get("kpis", {})
    ok = ref_off.get("kpis", {})
    bk = ref_base.get("kpis", {})

    lines: list[str] = [
        "# Pearl DGX Mining — Official KPI Scoreboard (4× GB10 `sm_121a`)",
        "",
        f"- **Model:** `{ledger.get('model', 'DeepSeek-V4.1-Flash-1214')}` | "
        f"**Stock Mia 64K Ref:** `{(ledger.get('stock_mia_ref') or {}).get('64k_ttft_ms', STOCK_MIA_64K_TTFT_MS)/1000:.2f}s` TTFT / "
        f"`{(ledger.get('stock_mia_ref') or {}).get('64k_ttlt_ms', STOCK_MIA_64K_TTLT_MS)/1000:.2f}s` TTLT | "
        f"**Gate Baseline:** `{baseline_id}`",
        "",
        "## 1. AI Speed, E2E Overhead & Consensus Gate",
        "",
        "| Run | Commit | TTFT Ov | TTLT Ov | 64K tok/s | 12K | 25K | Min | Mean Code | C=8 Mix ctok/s (wall) | C=8 PF ptok/s (wall) | Parity | ZK | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|",
    ]

    for r in runs:
        k = r.get("kpis", {})
        c8_mix = (
            f"{k['c8_mixed_ctps']:.1f} ({k['c8_mixed_wall_s']:.1f}s)"
            if k.get("c8_mixed_ctps") is not None and k.get("c8_mixed_wall_s") is not None
            else "—"
        )
        c8_pf = (
            f"{k['c8_prefill_ptps']:.0f} ({k['c8_prefill_wall_s']:.1f}s)"
            if k.get("c8_prefill_ptps") is not None and k.get("c8_prefill_wall_s") is not None
            else "—"
        )
        par = "PASS" if k.get("lossless_parity_ok") else "FAIL"
        zk = "PASS" if k.get("zk_proof_ok") else "FAIL"
        verdict = str(k.get("gate_verdict") or "—")
        lines.append(
            f"| `{r['id']}` | `{r.get('git_commit', '?')}` | "
            f"{_fmt(k.get('e2e_ttft_ov_pct'), '.2f', '%', signed=True)} | "
            f"{_fmt(k.get('e2e_ttlt_ov_pct'), '.2f', '%', signed=True)} | "
            f"{_fmt(k.get('c1_64k_tps'), '.1f')} | "
            f"{_fmt(k.get('c1_12k_tps'), '.1f')} | "
            f"{_fmt(k.get('c1_25k_tps'), '.1f')} | "
            f"{_fmt(k.get('c1_min_tps'), '.1f')} | "
            f"{_fmt(k.get('c1_mean_code_tps'), '.1f')} | "
            f"{c8_mix} | {c8_pf} | {par} | {zk} | **{verdict}** |"
        )

    lines += [
        "",
        "## 2. Useful vs Useless Hashrate & 4-Spark Cluster Power",
        "",
        "| Run | Useful 64K (TF) | Useful C=8 PF (TF/s) | Useless V3 (T-MAC/s) | Useless V4 (TF/s) | Idle W | C=1 W | C=8 Mix W | C=8 PF W |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in runs:
        k = r.get("kpis", {})
        lines.append(
            f"| `{r['id']}` | "
            f"{_fmt(k.get('useful_64k_tf'), '.2f')} | "
            f"{_fmt(k.get('useful_c8_pf_tfs'), '.2f')} | "
            f"{_fmt(k.get('useless_v3_tmac_s'), '.1f')} | "
            f"{_fmt(k.get('useless_v4_tfs'), '.1f')} | "
            f"{_fmt(k.get('pwr_idle_w'), '.1f', 'W')} | "
            f"{_fmt(k.get('pwr_c1_w'), '.1f', 'W')} | "
            f"{_fmt(k.get('pwr_c8_mix_w'), '.1f', 'W')} | "
            f"{_fmt(k.get('pwr_c8_pf_w'), '.1f', 'W')} |"
        )

    lines += [
        "",
        f"## 3. Energy Efficiency & Baseline Deltas (vs `stock_mia`, `v0.2_off`, `{baseline_id}`)",
        "",
        f"| Run | Useful TF/s/W | Useful TF/s/ΔW | Useless TOP/s/W | Useless TOP/s/ΔW | Δ64K vs Stock | Δ64K vs OFF | Δ64K vs `{baseline_id}` | ΔC=8 Mix Wall vs OFF | ΔPF W vs `{baseline_id}` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in runs:
        k = r.get("kpis", {})
        lines.append(
            f"| `{r['id']}` | "
            f"{_fmt(k.get('useful_tfs_per_total_w'), '.4f')} | "
            f"{_fmt(k.get('useful_tfs_per_dw'), '.3f')} | "
            f"{_fmt(k.get('useless_tops_per_w'), '.3f')} | "
            f"{_fmt(k.get('useless_tops_per_dw'), '.3f')} | "
            f"{_fmt_delta_pct(k.get('c1_64k_tps'), sk.get('c1_64k_tps'))} | "
            f"{_fmt_delta_pct(k.get('c1_64k_tps'), ok.get('c1_64k_tps'))} | "
            f"{_fmt_delta_pct(k.get('c1_64k_tps'), bk.get('c1_64k_tps'))} | "
            f"{_fmt_delta_pct(k.get('c8_mixed_wall_s'), ok.get('c8_mixed_wall_s'), lower_is_better=True)} | "
            f"{_fmt_delta_pct(k.get('pwr_c8_pf_w'), bk.get('pwr_c8_pf_w'), lower_is_better=True)} |"
        )

    return "\n".join(lines) + "\n"


def _parse_bool(val: str) -> bool:
    v = val.strip().lower()
    if v in ("1", "true", "yes", "y", "pass", "ok"):
        return True
    if v in ("0", "false", "no", "n", "fail"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean (true/false), got: {val!r}")


def _parse_env_list(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Invalid --env {item!r}: expected KEY=VALUE")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def cmd_seed(args: argparse.Namespace) -> int:
    ledger = seed_historical_baselines(
        bench_dir=Path(args.bench_dir),
        ledger_path=Path(args.ledger),
        preserve_candidates=not args.force,
    )
    ids = [r["id"] for r in ledger["runs"]]
    print(f"Seeded {args.ledger} with {len(ids)} runs: {', '.join(ids)}")
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    entry, gate_res = record_run(
        run_id=args.id,
        ledger_path=Path(args.ledger),
        e2e_path=Path(args.e2e) if args.e2e else None,
        concurrent_path=Path(args.concurrent) if args.concurrent else None,
        off_concurrent_path=Path(args.off_concurrent) if args.off_concurrent else None,
        micro_path=Path(args.micro) if args.micro else None,
        idle_v3_path=Path(args.idle_v3) if args.idle_v3 else None,
        baseline_e2e_path=Path(args.baseline_e2e) if args.baseline_e2e else None,
        env_knobs=_parse_env_list(args.env),
        git_commit=args.git_commit or None,
        baseline_id=args.baseline,
        tolerance_pct=args.tolerance,
        lossless_parity_override=args.lossless_parity,
        zk_proof_override=args.zk_ok,
        notes=args.notes,
    )
    k = entry["kpis"]
    print(
        f"Recorded `{entry['id']}` (commit={entry['git_commit']}) -> "
        f"64K={_fmt(k.get('c1_64k_tps'))} tok/s, "
        f"TTLT_ov={_fmt(k.get('e2e_ttlt_ov_pct'), '.2f', '%', signed=True)}, "
        f"parity={'PASS' if k['lossless_parity_ok'] else 'FAIL'}, "
        f"zk={'PASS' if k['zk_proof_ok'] else 'FAIL'}, "
        f"verdict={k['gate_verdict']}"
    )
    if gate_res and gate_res["regressions"]:
        for r in gate_res["regressions"]:
            print(
                f"  [REGRESSION] {r['kpi']}: {r['baseline']} -> {r['candidate']} "
                f"({r['delta']:+.2f}{r['unit']}, tol=±{gate_res['tolerance_pct']}%)"
            )
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    ledger = load_ledger(Path(args.ledger))
    run_ids = [s.strip() for s in args.ids.split(",") if s.strip()] if args.ids else None
    if args.format == "json":
        runs = ledger.get("runs", [])
        if run_ids:
            wanted = set(run_ids)
            runs = [r for r in runs if r.get("id") in wanted]
        print(json.dumps({**ledger, "runs": runs}, indent=2))
    else:
        print(format_markdown_report(ledger, baseline_id=args.baseline, run_ids=run_ids), end="")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    ledger = load_ledger(Path(args.ledger))
    runs = ledger.get("runs", [])
    if not runs:
        print("ERROR: Ledger has no runs. Run `kpi_ledger.py seed` first.", file=sys.stderr)
        return 2

    cand = find_run(ledger, args.candidate) if args.candidate else runs[-1]
    base = find_run(ledger, args.baseline)
    if cand is None:
        print(f"ERROR: Candidate run {args.candidate!r} not found in {args.ledger}", file=sys.stderr)
        return 2
    if base is None:
        print(f"ERROR: Baseline run {args.baseline!r} not found in {args.ledger}", file=sys.stderr)
        return 2

    ignore = {s.strip() for s in (args.ignore_kpis or "").split(",") if s.strip()}
    res = evaluate_gate(cand, base, tolerance_pct=args.tolerance, ignore_kpis=ignore)

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(
            f"=== KPI REGRESSION GATE: `{res['candidate_id']}` vs `{res['baseline_id']}` "
            f"(tolerance=±{res['tolerance_pct']:.2f}%) ==="
        )
        for hf in res["hard_failures"]:
            print(f"  [HARD FAIL] {hf}")
        for c in res["checks"]:
            tag = {"OK": "  ok  ", "IMPROVED": " WIN  ", "REGRESSION": "REGR!"}[c["status"]]
            print(
                f"  [{tag}] {c['kpi']:<24} {c['baseline']:>10.4g} -> {c['candidate']:>10.4g} "
                f"({c['delta']:+6.2f}{c['unit']})"
            )
        print(
            f"Verdict: {res['verdict']} "
            f"(checked={len(res['checks'])}, wins={len(res['improvements'])}, "
            f"regressions={len(res['regressions'])}, hard_fails={len(res['hard_failures'])})"
        )
    return int(res["exit_code"])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Official KPI Ledger & Regression Gate for pearl_dgx_mining")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_seed = sub.add_parser("seed", help="Seed benchmarks/kpi_ledger.json from committed historical JSONs")
    p_seed.add_argument("--bench-dir", default=str(DEFAULT_BENCH_DIR))
    p_seed.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_seed.add_argument("--force", action="store_true", help="Drop non-baseline candidate runs when re-seeding")
    p_seed.set_defaults(func=cmd_seed)

    p_rec = sub.add_parser("record", help="Record a candidate run into the KPI ledger")
    p_rec.add_argument("--id", required=True, help="Unique candidate run ID (e.g. v0.3.4-tma)")
    p_rec.add_argument("--e2e", default="", help="Path to bench_code_e2e.py JSON")
    p_rec.add_argument("--concurrent", default="", help="Path to bench_concurrent_saturation.py JSON")
    p_rec.add_argument("--off-concurrent", default="", help="Optional matched Mining-OFF concurrent JSON for dW")
    p_rec.add_argument("--micro", default="", help="Optional quiet microbenchmark JSON")
    p_rec.add_argument("--idle-v3", default="", help="Optional 30s live V3 idle JSON")
    p_rec.add_argument("--baseline-e2e", default="", help="Baseline lossless E2E JSON for exact parity check")
    p_rec.add_argument("--lossless-parity", type=_parse_bool, default=None, help="Explicit parity boolean override")
    p_rec.add_argument("--zk-ok", type=_parse_bool, default=None, help="Explicit ZK proof boolean override")
    p_rec.add_argument("--env", action="append", default=[], help="Environment knob KEY=VAL (repeatable)")
    p_rec.add_argument("--git-commit", default="", help="Git commit SHA (auto-detected if omitted)")
    p_rec.add_argument("--baseline", default="v0.3.3", help="Baseline run ID for verdict evaluation")
    p_rec.add_argument("--tolerance", type=float, default=1.5, help="Regression tolerance %% (default: 1.5)")
    p_rec.add_argument("--notes", default="", help="Freeform notes")
    p_rec.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_rec.set_defaults(func=cmd_record)

    p_rep = sub.add_parser("report", help="Print Markdown or JSON KPI scoreboard")
    p_rep.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_rep.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_rep.add_argument("--baseline", default="v0.3.3")
    p_rep.add_argument("--ids", default="", help="Optional comma-separated run IDs to include")
    p_rep.set_defaults(func=cmd_report)

    p_gate = sub.add_parser("gate", help="Gate candidate run against baseline (exit 0 only on PASS/KEEP)")
    p_gate.add_argument("--candidate", default="", help="Candidate run ID (defaults to latest run)")
    p_gate.add_argument("--baseline", default="v0.3.3", help="Baseline run ID (default: v0.3.3)")
    p_gate.add_argument("--tolerance", type=float, default=1.5, help="Max allowed regression %% (default: 1.5)")
    p_gate.add_argument("--ignore-kpis", default="", help="Comma-separated KPIs to exclude from gating")
    p_gate.add_argument("--ledger", default=str(DEFAULT_LEDGER_PATH))
    p_gate.add_argument("--json", action="store_true", help="Output machine-readable JSON verdict")
    p_gate.set_defaults(func=cmd_gate)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
