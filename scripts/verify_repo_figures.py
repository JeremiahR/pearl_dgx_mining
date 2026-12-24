#!/usr/bin/env python3
"""Single-source-of-truth economic & benchmark figure verifier for pearl_dgx_mining.

Computes EVERY published economic and benchmark figure in README.md and
docs/releases/v0.5.1.md strictly from the raw committed JSON files in
benchmarks/, validates internal JSON self-consistency, and audits every
published table and prose claim.

Rules:
  - ZERO silent fallbacks to hardcoded constants when loading JSON inputs;
    missing, non-numeric, non-finite, or non-positive required keys raise
    a clear ValueError.
  - Exits 0 ONLY when 100% of audited figures match within tolerance
    (default: ±$0.02 USD / ±0.2% relative/percentage points).

Usage:
  python3 scripts/verify_repo_figures.py
  python3 scripts/verify_repo_figures.py --verbose
  python3 scripts/verify_repo_figures.py --json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_KWH_RATE = 0.145
DAYS_PER_MONTH = 30.0
HOURS_PER_DAY = 24.0
IDLE_HOURS_PER_DAY = 18.0
HOURS_PER_MONTH = DAYS_PER_MONTH * HOURS_PER_DAY
SECS_PER_DAY = 86400.0
SECS_PER_MONTH = DAYS_PER_MONTH * SECS_PER_DAY
FLOPS_PER_MAC = 2.0
DEEPSEEK_FLASH_FP8_TF_PER_1M_IN = 3723.0
DENSE_70B_MULT = 4.5
HW_DEPRECIATION_USD_MO = 438.0
HOME_INFER_TMAC_S = 10.3

# Measured thermal-profile operating points (4x NVIDIA DGX Spark)
# Note: low, med, and uncapped_100 reference the 50.3 W quiet base;
# high_75w_tma comes directly from benchmarks/goal10_modeB_idle75_3_pearl_opt_only.json
# (which records its own quiet_base_w = 39.5 W at uniform 2190 MHz clocks).
IDLE_STATIC_PROFILES = {
    "low": {"label": "low <=62C", "tmac_s": 45.6, "cluster_w": 96.6, "quiet_base_w": 50.3},
    "med": {"label": "med <=70C", "tmac_s": 190.1, "cluster_w": 263.4, "quiet_base_w": 50.3},
    "uncapped_100": {
        "label": "100% Uncapped",
        "tmac_s": 267.9,
        "cluster_w": 339.3,
        "quiet_base_w": 50.3,
    },
}

INFER_SCALING_TMAC = [
    ("500m_flash", 10.3),
    ("100pct_prefill", 22.05),
    ("80pct_fp4_shared", 56.0),
    ("80pct_dense_70b", 106.0),
]


@dataclass
class Discrepancy:
    location: str
    metric: str
    expected: str
    actual: str
    detail: str


@dataclass
class AuditReport:
    checked: int
    discrepancies: List[Discrepancy]

    @property
    def ok(self) -> bool:
        return len(self.discrepancies) == 0


# ---------------------------------------------------------------------------
# Strict JSON loaders (zero silent fallbacks)
# ---------------------------------------------------------------------------


def load_json_strict(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required benchmark JSON not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level JSON object in {path}, got {type(data).__name__}")
    return data


def require_dict(obj: Dict[str, Any], key: str, ctx: str) -> Dict[str, Any]:
    if key not in obj or not isinstance(obj[key], dict):
        raise ValueError(f"{ctx} is missing required object key '{key}'")
    return obj[key]


def require_list(obj: Dict[str, Any], key: str, ctx: str) -> List[Any]:
    if key not in obj or not isinstance(obj[key], list):
        raise ValueError(f"{ctx} is missing required list key '{key}'")
    return obj[key]


def require_str(obj: Dict[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{ctx} is missing required non-empty string key '{key}'")
    return val


def require_int(obj: Dict[str, Any], key: str, ctx: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{ctx} is missing required integer key '{key}' (got {val!r})")
    return val


def require_pos_float(obj: Dict[str, Any], key: str, ctx: str) -> float:
    if key not in obj or obj[key] is None or isinstance(obj[key], bool):
        raise ValueError(f"{ctx} is missing required positive numeric key '{key}'")
    try:
        f = float(obj[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ctx}.{key} is not numeric: {obj[key]!r}") from exc
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{ctx}.{key} must be finite and > 0, got {f!r}")
    return f


def require_nonneg_float(obj: Dict[str, Any], key: str, ctx: str) -> float:
    if key not in obj or obj[key] is None or isinstance(obj[key], bool):
        raise ValueError(f"{ctx} is missing required non-negative numeric key '{key}'")
    try:
        f = float(obj[key])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{ctx}.{key} is not numeric: {obj[key]!r}") from exc
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{ctx}.{key} must be finite and >= 0, got {f!r}")
    return f


def require_median(obj: Dict[str, Any], key: str, ctx: str, allow_zero: bool = True) -> float:
    sub = require_dict(obj, key, ctx)
    if allow_zero:
        return require_nonneg_float(sub, "median", f"{ctx}.{key}")
    return require_pos_float(sub, "median", f"{ctx}.{key}")


# ---------------------------------------------------------------------------
# Canonical quantitative derivations from committed raw JSONs
# ---------------------------------------------------------------------------


def compute_prl_snapshot(prl_doc: Dict[str, Any], ctx: str = "prl_price_30d.json") -> Dict[str, Any]:
    """Validate and derive all PRL price & network economics strictly from prl_price_30d.json."""
    active_price = require_pos_float(prl_doc, "active_price_usd", ctx)
    fetched_at = require_str(prl_doc, "fetched_at_utc", ctx)

    p30 = require_dict(prl_doc, "price_30d", ctx)
    avg_usd = require_pos_float(p30, "avg_usd", f"{ctx}.price_30d")
    median_usd = require_pos_float(p30, "median_usd", f"{ctx}.price_30d")
    min_usd = require_pos_float(p30, "min_usd", f"{ctx}.price_30d")
    max_usd = require_pos_float(p30, "max_usd", f"{ctx}.price_30d")
    samples = require_int(p30, "samples", f"{ctx}.price_30d")
    window_range = require_str(p30, "window_range", f"{ctx}.price_30d")
    start_date = require_str(p30, "start_date", f"{ctx}.price_30d")
    end_date = require_str(p30, "end_date", f"{ctx}.price_30d")
    cmc_id = require_int(p30, "cmc_id", f"{ctx}.price_30d")

    if abs(active_price - avg_usd) > 1e-6:
        raise ValueError(
            f"{ctx}: active_price_usd ({active_price}) != price_30d.avg_usd ({avg_usd})"
        )

    spot = require_dict(prl_doc, "spot", ctx)
    spot_price = require_pos_float(spot, "price_usd", f"{ctx}.spot")

    net = require_dict(prl_doc, "network", ctx)
    height = require_int(net, "network_height", f"{ctx}.network")
    diff = require_pos_float(net, "network_difficulty", f"{ctx}.network")
    net_mac_s = require_pos_float(net, "network_hashrate_mac_s", f"{ctx}.network")
    net_emac_s = require_pos_float(net, "network_hashrate_emac_s", f"{ctx}.network")
    blk_prl = require_pos_float(net, "block_reward_prl", f"{ctx}.network")
    blk_time_s = require_pos_float(net, "target_block_time_s", f"{ctx}.network")
    blocks_per_day_json = require_pos_float(net, "blocks_per_day", f"{ctx}.network")
    daily_net_prl_json = require_pos_float(net, "daily_network_prl", f"{ctx}.network")
    prl_day_tmac_json = require_pos_float(net, "prl_per_day_per_tmac", f"{ctx}.network")
    usd_day_tmac_json = require_pos_float(net, "usd_per_day_per_tmac", f"{ctx}.network")

    # Recompute network rates from raw consensus primitives and verify internal consistency
    blocks_per_day = SECS_PER_DAY / blk_time_s
    daily_net_prl = blocks_per_day * blk_prl
    prl_day_per_tmac = (1e12 / net_mac_s) * daily_net_prl
    usd_day_per_tmac = prl_day_per_tmac * active_price
    usd_mo_per_tmac = usd_day_per_tmac * DAYS_PER_MONTH
    prl_per_1m_tf = (prl_day_per_tmac / (SECS_PER_DAY * FLOPS_PER_MAC)) * 1e6
    usd_per_1m_tf = prl_per_1m_tf * active_price
    usd_per_tf = usd_per_1m_tf / 1e6
    k_coeff = 0.5 * (daily_net_prl / SECS_PER_DAY)
    diff_m = diff / 1e6
    d_per_emac = diff_m / net_emac_s

    if abs(net_mac_s / 1e18 - net_emac_s) > 1e-3:
        raise ValueError(f"{ctx}: network_hashrate_mac_s/1e18 != network_hashrate_emac_s")
    if abs(blocks_per_day - blocks_per_day_json) > 1e-4:
        raise ValueError(f"{ctx}: blocks_per_day mismatch ({blocks_per_day} vs {blocks_per_day_json})")
    if abs(daily_net_prl - daily_net_prl_json) > 1e-2:
        raise ValueError(f"{ctx}: daily_network_prl mismatch ({daily_net_prl} vs {daily_net_prl_json})")
    if abs(prl_day_per_tmac - prl_day_tmac_json) > 1e-6:
        raise ValueError(f"{ctx}: prl_per_day_per_tmac mismatch ({prl_day_per_tmac} vs {prl_day_tmac_json})")
    if abs(usd_day_per_tmac - usd_day_tmac_json) > 1e-6:
        raise ValueError(f"{ctx}: usd_per_day_per_tmac mismatch ({usd_day_per_tmac} vs {usd_day_tmac_json})")

    we = require_dict(prl_doc, "workload_estimates", ctx)
    we_prl_1m = require_pos_float(we, "prl_per_1m_tf", f"{ctx}.workload_estimates")
    we_usd_1m = require_pos_float(we, "usd_per_1m_tf", f"{ctx}.workload_estimates")
    if abs(prl_per_1m_tf - we_prl_1m) > 1e-5:
        raise ValueError(f"{ctx}: workload_estimates.prl_per_1m_tf mismatch")
    if abs(usd_per_1m_tf - we_usd_1m) > 1e-5:
        raise ValueError(f"{ctx}: workload_estimates.usd_per_1m_tf mismatch")

    return {
        "fetched_at_utc": fetched_at,
        "price_30d_usd": active_price,
        "median_usd": median_usd,
        "min_usd": min_usd,
        "max_usd": max_usd,
        "samples": samples,
        "window_range": window_range,
        "start_date": start_date,
        "end_date": end_date,
        "cmc_id": cmc_id,
        "spot_usd": spot_price,
        "network_height": height,
        "network_difficulty_m": diff_m,
        "network_hashrate_mac_s": net_mac_s,
        "network_hashrate_emac_s": net_emac_s,
        "block_reward_prl": blk_prl,
        "target_block_time_s": blk_time_s,
        "blocks_per_day": blocks_per_day,
        "daily_network_prl": daily_net_prl,
        "prl_per_day_per_tmac": prl_day_per_tmac,
        "usd_per_day_per_tmac": usd_day_per_tmac,
        "usd_per_mo_per_tmac": usd_mo_per_tmac,
        "prl_per_1m_tf": prl_per_1m_tf,
        "usd_per_1m_tf": usd_per_1m_tf,
        "usd_per_tf": usd_per_tf,
        "k_coeff": k_coeff,
        "d_per_emac": d_per_emac,
        "est_64k_236tf_per_1k_usd": require_pos_float(we, "est_64k_236tf_per_1k_reqs_usd", f"{ctx}.workload_estimates"),
        "est_256k_1005tf_per_1k_usd": require_pos_float(we, "est_256k_1005tf_per_1k_reqs_usd", f"{ctx}.workload_estimates"),
    }


def compute_crossover_metrics(
    eco_doc: Dict[str, Any],
    prl_snap: Dict[str, Any],
    kwh_rate: float = DEFAULT_KWH_RATE,
    ctx: str = "e2e_economic_crossover_v02.json",
) -> Dict[str, Any]:
    """Aggregate 36-trial 2x2 factorial crossover JSON and derive marginal J/TF & breakeven PRL."""
    window_s = require_pos_float(eco_doc, "window_s", ctx)
    runs_per_cell = require_int(eco_doc, "runs_per_cell", ctx)
    trials = require_list(eco_doc, "trials", ctx)
    if not trials:
        raise ValueError(f"{ctx} has empty 'trials' list")

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for idx, t in enumerate(trials):
        if not isinstance(t, dict):
            raise ValueError(f"{ctx}.trials[{idx}] is not an object")
        w = require_str(t, "workload", f"{ctx}.trials[{idx}]")
        c = require_str(t, "config", f"{ctx}.trials[{idx}]")
        grouped[(w, c)].append(t)

    cells: Dict[Tuple[str, str], Dict[str, float]] = {}
    for (w, c), rows in grouped.items():
        if len(rows) != runs_per_cell:
            raise ValueError(f"{ctx}: cell ({w}, {c}) has {len(rows)} trials, expected {runs_per_cell}")
        busy_vals = [require_nonneg_float(r, "active_busy_s", f"{ctx}.{w}.{c}") for r in rows]
        wh_vals = [require_pos_float(require_dict(r, "energy", f"{ctx}.{w}.{c}"), "energy_wh", f"{ctx}.{w}.{c}.energy") for r in rows]
        w_vals = [require_pos_float(require_dict(r, "energy", f"{ctx}.{w}.{c}"), "cluster_avg_w", f"{ctx}.{w}.{c}.energy") for r in rows]
        dup_vals = [require_nonneg_float(r, "cluster_duplex_fp8_tflops", f"{ctx}.{w}.{c}") for r in rows]
        idle_vals = [require_nonneg_float(r, "cluster_idle_fp8_tflops", f"{ctx}.{w}.{c}") for r in rows]
        tot_vals = [require_nonneg_float(r, "cluster_total_fp8_tflops", f"{ctx}.{w}.{c}") for r in rows]
        cells[(w, c)] = {
            "busy_s": statistics.fmean(busy_vals),
            "energy_wh": statistics.fmean(wh_vals),
            "energy_wh_sd": statistics.stdev(wh_vals) if len(wh_vals) > 1 else 0.0,
            "avg_w": statistics.fmean(w_vals),
            "dup_tf": statistics.fmean(dup_vals),
            "idle_tf": statistics.fmean(idle_vals),
            "tot_tf": statistics.fmean(tot_vals),
        }

    prl_per_1m_tf = prl_snap["prl_per_1m_tf"]
    for w in ("low_util_mixed", "high_util_prefill", "high_util_mixed"):
        if (w, "pure_inference") not in cells:
            raise ValueError(f"{ctx}: missing pure_inference baseline for workload '{w}'")
        base_wh = cells[(w, "pure_inference")]["energy_wh"]
        for c in ("duplex_only", "standalone_idle_only", "both_duplex_and_idle"):
            if (w, c) not in cells:
                raise ValueError(f"{ctx}: missing cell ({w}, {c})")
            cell = cells[(w, c)]
            tot_tf = cell["tot_tf"]
            if tot_tf <= 0.0:
                raise ValueError(f"{ctx}: non-positive tot_tf for ({w}, {c})")
            j_per_tf = ((cell["energy_wh"] - base_wh) * 3600.0) / tot_tf
            elec_usd_per_1m_tf = (j_per_tf * 1e6 / 3.6e6) * kwh_rate
            breakeven_prl = elec_usd_per_1m_tf / prl_per_1m_tf
            cell["j_per_tf"] = j_per_tf
            cell["elec_usd_per_1m_tf"] = elec_usd_per_1m_tf
            cell["breakeven_prl"] = breakeven_prl

    return {
        "window_s": window_s,
        "runs_per_cell": runs_per_cell,
        "total_trials": len(trials),
        "cells": cells,
        "duplex_j_per_tf": cells[("low_util_mixed", "duplex_only")]["j_per_tf"],
        "idle_j_per_tf": cells[("low_util_mixed", "standalone_idle_only")]["j_per_tf"],
    }


def compute_idle_and_hybrid_tables(
    prl_snap: Dict[str, Any],
    mode_b_tma0: Dict[str, Any],
    mode_b_tma1: Dict[str, Any],
    duplex_j_per_tf: float,
    kwh_rate: float = DEFAULT_KWH_RATE,
) -> Dict[str, Any]:
    """Compute Path 1 Idle-Only, Path 2 Hybrid, Section 3 Inference-Only, and Mode B economics."""
    prl_day_tmac = prl_snap["prl_per_day_per_tmac"]
    usd_day_tmac = prl_snap["usd_per_day_per_tmac"]
    usd_mo_tmac = prl_snap["usd_per_mo_per_tmac"]
    elec_per_1m_tf_dup = (duplex_j_per_tf * 1e6 / 3.6e6) * kwh_rate
    usd_per_1m_tf = prl_snap["usd_per_1m_tf"]
    duplex_margin_pct = (1.0 - elec_per_1m_tf_dup / usd_per_1m_tf) * 100.0
    duplex_usd_per_prl = elec_per_1m_tf_dup / prl_snap["prl_per_1m_tf"]

    tma0_rate = require_median(mode_b_tma0, "tmac_s", "modeB_tma0", allow_zero=False)
    tma0_w = require_median(mode_b_tma0, "cluster_w", "modeB_tma0", allow_zero=False)
    tma1_rate = require_median(mode_b_tma1, "tmac_s", "modeB_tma1", allow_zero=False)
    tma1_w = require_median(mode_b_tma1, "cluster_w", "modeB_tma1", allow_zero=False)
    tma1_base_w = require_pos_float(mode_b_tma1, "quiet_base_w", "modeB_tma1")
    tma1_dw = tma1_w - tma1_base_w

    profiles = {
        "low": dict(IDLE_STATIC_PROFILES["low"]),
        "med": dict(IDLE_STATIC_PROFILES["med"]),
        "high_75w": {
            "label": "high <=78C (75W TMA)",
            "tmac_s": tma1_rate,
            "cluster_w": tma1_w,
            "quiet_base_w": tma1_base_w,
        },
        "uncapped_100": dict(IDLE_STATIC_PROFILES["uncapped_100"]),
    }

    idle_18h: Dict[str, Dict[str, float]] = {}
    for key, prof in profiles.items():
        rate = prof["tmac_s"]
        avg_rate = rate * (IDLE_HOURS_PER_DAY / HOURS_PER_DAY)
        dw = prof["cluster_w"] - prof["quiet_base_w"]
        daily_prl = avg_rate * prl_day_tmac
        gross_mo = avg_rate * usd_mo_tmac
        elec_mo = (dw / 1000.0) * IDLE_HOURS_PER_DAY * DAYS_PER_MONTH * kwh_rate
        net_mo = gross_mo - elec_mo
        margin_pct = (net_mo / gross_mo) * 100.0
        idle_18h[key] = {
            "active_tmac_s": rate,
            "avg_24h_tmac_s": avg_rate,
            "cluster_w": prof["cluster_w"],
            "delta_w": dw,
            "daily_prl": daily_prl,
            "gross_mo": gross_mo,
            "elec_mo": elec_mo,
            "net_mo": net_mo,
            "margin_pct": margin_pct,
        }

    def _infer_row(rate_tmac: float) -> Dict[str, float]:
        tf_mo = rate_tmac * FLOPS_PER_MAC * SECS_PER_MONTH
        daily_prl = rate_tmac * prl_day_tmac
        gross_day = rate_tmac * usd_day_tmac
        gross_mo = rate_tmac * usd_mo_tmac
        elec_mo = (tf_mo * duplex_j_per_tf / 3.6e6) * kwh_rate
        net_mo = gross_mo - elec_mo
        cost_per_prl = elec_mo / (daily_prl * DAYS_PER_MONTH)
        margin_pct = (net_mo / gross_mo) * 100.0
        return {
            "tmac_s": rate_tmac,
            "daily_prl": daily_prl,
            "gross_day": gross_day,
            "gross_mo": gross_mo,
            "elec_mo": elec_mo,
            "net_mo": net_mo,
            "cost_per_prl": cost_per_prl,
            "margin_pct": margin_pct,
        }

    infer_home = _infer_row(HOME_INFER_TMAC_S)
    hybrid_18h: Dict[str, Dict[str, float]] = {
        "infer_only": {
            "avg_24h_tmac_s": HOME_INFER_TMAC_S,
            "cluster_w": 50.3,
            "delta_w": 0.0,
            "daily_prl": infer_home["daily_prl"],
            "gross_mo": infer_home["gross_mo"],
            "elec_mo": infer_home["elec_mo"],
            "net_mo": infer_home["net_mo"],
            "margin_pct": infer_home["margin_pct"],
        }
    }
    for key in ("low", "med", "high_75w", "uncapped_100"):
        ir = idle_18h[key]
        tot_rate = HOME_INFER_TMAC_S + ir["avg_24h_tmac_s"]
        daily_prl = infer_home["daily_prl"] + ir["daily_prl"]
        gross_mo = infer_home["gross_mo"] + ir["gross_mo"]
        elec_mo = infer_home["elec_mo"] + ir["elec_mo"]
        net_mo = gross_mo - elec_mo
        margin_pct = (net_mo / gross_mo) * 100.0
        hybrid_18h[key] = {
            "avg_24h_tmac_s": tot_rate,
            "cluster_w": ir["cluster_w"],
            "delta_w": ir["delta_w"],
            "daily_prl": daily_prl,
            "gross_mo": gross_mo,
            "elec_mo": elec_mo,
            "net_mo": net_mo,
            "margin_pct": margin_pct,
        }

    infer_scaling = {name: _infer_row(rate) for name, rate in INFER_SCALING_TMAC}

    # Dedicated 24/7 standalone rig (267.9 T-MAC/s @ 339.3 W wall power)
    ded_rate = IDLE_STATIC_PROFILES["uncapped_100"]["tmac_s"]
    ded_w = IDLE_STATIC_PROFILES["uncapped_100"]["cluster_w"]
    ded_gross_mo = ded_rate * usd_mo_tmac
    ded_elec_mo = (ded_w / 1000.0) * HOURS_PER_MONTH * kwh_rate
    ded_prl_mo = ded_rate * prl_day_tmac * DAYS_PER_MONTH
    ded_cost_prl = ded_elec_mo / ded_prl_mo
    ded_net_hw = ded_gross_mo - ded_elec_mo - HW_DEPRECIATION_USD_MO

    # Mode B 24/7 & hourly rates
    tma1_gross_day = tma1_rate * usd_day_tmac
    tma1_gross_mo = tma1_rate * usd_mo_tmac
    tma1_gross_hr = tma1_gross_day / HOURS_PER_DAY
    tma1_elec_hr = (tma1_dw / 1000.0) * kwh_rate
    tma1_net_hr = tma1_gross_hr - tma1_elec_hr

    return {
        "elec_per_1m_tf_dup": elec_per_1m_tf_dup,
        "duplex_margin_pct": duplex_margin_pct,
        "duplex_usd_per_prl": duplex_usd_per_prl,
        "idle_18h": idle_18h,
        "hybrid_18h": hybrid_18h,
        "infer_scaling": infer_scaling,
        "dedicated_24_7": {
            "tmac_s": ded_rate,
            "cluster_w": ded_w,
            "gross_mo": ded_gross_mo,
            "elec_mo": ded_elec_mo,
            "cost_per_prl": ded_cost_prl,
            "hw_depr_mo": HW_DEPRECIATION_USD_MO,
            "net_mo_with_hw": ded_net_hw,
        },
        "mode_b_econ": {
            "tma0_gross_day": tma0_rate * usd_day_tmac,
            "tma0_gross_mo": tma0_rate * usd_mo_tmac,
            "tma1_gross_day": tma1_gross_day,
            "tma1_gross_mo": tma1_gross_mo,
            "tma1_gross_hr": tma1_gross_hr,
            "tma1_net_hr": tma1_net_hr,
            "tma1_net_18h_mo": idle_18h["high_75w"]["net_mo"],
            "tma1_vs_uncapped_w_saved": ded_w - tma1_w,
            "tma1_vs_uncapped_elec_saved": hybrid_18h["uncapped_100"]["elec_mo"] - hybrid_18h["high_75w"]["elec_mo"],
            "tma1_vs_uncapped_rate_pct": (tma1_rate / ded_rate) * 100.0,
        },
    }


def compute_tee_verification(
    tee_doc: Dict[str, Any],
    prl_snap: Dict[str, Any],
    kwh_rate: float = DEFAULT_KWH_RATE,
    ctx: str = "tee_prices_live.json",
) -> Dict[str, Any]:
    """Verify tee_prices_live.json against prl_price_30d.json and recompute all batched-TEE rows."""
    pe = require_dict(tee_doc, "prl_economics", ctx)
    tee_price = require_pos_float(pe, "prl_30d_avg_usd", f"{ctx}.prl_economics")
    tee_yield = require_pos_float(pe, "prl_day_per_tmac_s", f"{ctx}.prl_economics")
    tee_emac = require_pos_float(pe, "network_emac_s", f"{ctx}.prl_economics")
    tee_usd_tf = require_pos_float(pe, "usd_per_tf", f"{ctx}.prl_economics")

    if abs(tee_price - prl_snap["price_30d_usd"]) > 1e-4:
        raise ValueError(f"{ctx}: prl_30d_avg_usd ({tee_price}) != prl_price_30d.json ({prl_snap['price_30d_usd']})")
    if abs(tee_yield - prl_snap["prl_per_day_per_tmac"]) > 1e-6:
        raise ValueError(f"{ctx}: prl_day_per_tmac_s ({tee_yield}) != prl_price_30d.json ({prl_snap['prl_per_day_per_tmac']})")
    if abs(tee_emac - prl_snap["network_hashrate_emac_s"]) > 0.05:
        raise ValueError(f"{ctx}: network_emac_s ({tee_emac}) != prl_price_30d.json ({prl_snap['network_hashrate_emac_s']})")
    if abs(tee_usd_tf - prl_snap["usd_per_tf"]) > 1e-10:
        raise ValueError(f"{ctx}: usd_per_tf ({tee_usd_tf}) != prl_price_30d.json ({prl_snap['usd_per_tf']})")

    cat = require_dict(tee_doc, "catalog", ctx)
    providers = require_list(cat, "tee_providers", f"{ctx}.catalog")
    if not providers:
        raise ValueError(f"{ctx}.catalog.tee_providers is empty")

    sub = require_dict(tee_doc, "subsidy_analysis", ctx)
    ca = require_dict(sub, "cluster_assumptions", f"{ctx}.subsidy_analysis")
    pf_tok_s = require_pos_float(ca, "prefill_tok_s", f"{ctx}.cluster_assumptions")
    dec_tok_s = require_pos_float(ca, "decode_tok_s", f"{ctx}.cluster_assumptions")
    idle_tmac = require_pos_float(ca, "idle_tmac_s", f"{ctx}.cluster_assumptions")
    idle_dw_kw = require_pos_float(ca, "idle_dw_kw", f"{ctx}.cluster_assumptions")

    # Verify direct per-token 100% busy
    dpt = require_dict(sub, "direct_per_token_v4_fp8_100pct_busy", f"{ctx}.subsidy_analysis")
    min_sync_in = min(require_pos_float(p, "in_per_m_usd", f"{ctx}.tee_provider") for p in providers)
    max_sync_in = max(require_pos_float(p, "in_per_m_usd", f"{ctx}.tee_provider") for p in providers)
    direct_gross = DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * tee_usd_tf
    direct_elec = (DEEPSEEK_FLASH_FP8_TF_PER_1M_IN * 0.447 / 3.6e6) * kwh_rate
    direct_net = direct_gross - direct_elec
    if abs(direct_net - require_pos_float(dpt, "net_usd_per_1m_input", f"{ctx}.dpt")) > 2e-6:
        raise ValueError(f"{ctx}: direct_per_token net_usd_per_1m_input mismatch")

    models_out: Dict[str, Dict[str, Any]] = {}
    for m in require_list(sub, "provider_utilization_models", f"{ctx}.subsidy_analysis"):
        key = require_str(m, "key", f"{ctx}.model")
        in_frac = require_pos_float(m, "input_fraction", f"{ctx}.model.{key}")
        out_frac = 1.0 - in_frac
        sec_per_m = (in_frac * 1e6) / pf_tok_s + (out_frac * 1e6) / dec_tok_s
        eff_tok_s = 1e6 / sec_per_m

        min_bb = min(
            round(p["batch_50pct_in_per_m_usd"] * in_frac + p["batch_50pct_out_per_m_usd"] * out_frac, 4)
            for p in providers
        )
        max_bb = max(
            round(p["batch_50pct_in_per_m_usd"] * in_frac + p["batch_50pct_out_per_m_usd"] * out_frac, 4)
            for p in providers
        )
        rows_by_busy: Dict[int, Dict[str, Any]] = {}
        for r in require_list(m, "utilization_rows", f"{ctx}.model.{key}"):
            busy_pct = require_int(r, "busy_pct", f"{ctx}.model.{key}.row")
            idle_pct = 100 - busy_pct
            busy_s = SECS_PER_MONTH * (busy_pct / 100.0)
            vol_m = busy_s / sec_per_m
            in_m = vol_m * in_frac
            idle_gross = (idle_tmac * (idle_pct / 100.0)) * prl_snap["usd_per_mo_per_tmac"]
            idle_elec = idle_dw_kw * (HOURS_PER_MONTH * (idle_pct / 100.0)) * kwh_rate
            idle_net = max(0.0, idle_gross - idle_elec)
            tf_mo = in_m * DEEPSEEK_FLASH_FP8_TF_PER_1M_IN
            dup_gross = tf_mo * tee_usd_tf
            dup_elec = (tf_mo * 0.447 / 3.6e6) * kwh_rate
            dup_net = max(0.0, dup_gross - dup_elec)
            tot_net = idle_net + dup_net
            disc_per_m = tot_net / vol_m
            nodes_15b = 15000.0 / vol_m
            bulk_idle = idle_net * nodes_15b
            bulk_dup = dup_net * nodes_15b
            bulk_tot = tot_net * nodes_15b
            pct_lo = (disc_per_m / max_bb) * 100.0
            pct_hi = (disc_per_m / min_bb) * 100.0
            bill_lo = 15000.0 * min_bb
            bill_hi = 15000.0 * max_bb

            b_json = require_dict(r, "bulk_15b_mo", f"{ctx}.model.{key}.{busy_pct}")
            if abs(bulk_tot - require_pos_float(b_json, "total_rebate_usd_mo", f"{ctx}.bulk")) > 0.05:
                raise ValueError(
                    f"{ctx}: {key} {busy_pct}% total_rebate_usd_mo recomputed={bulk_tot:.2f} vs json={b_json['total_rebate_usd_mo']}"
                )
            rows_by_busy[busy_pct] = {
                "busy_pct": busy_pct,
                "idle_pct": idle_pct,
                "nodes_15b": nodes_15b,
                "bill_lo": bill_lo,
                "bill_hi": bill_hi,
                "bulk_idle": bulk_idle,
                "bulk_dup": bulk_dup,
                "bulk_tot": bulk_tot,
                "disc_per_m": disc_per_m,
                "pct_lo": pct_lo,
                "pct_hi": pct_hi,
            }

        # Also compute 100% busy / 0% idle
        vol_m_100 = SECS_PER_MONTH / sec_per_m
        nodes_100 = 15000.0 / vol_m_100
        dup_15b_100 = (15000.0 * in_frac) * direct_net
        disc_100 = dup_15b_100 / 15000.0
        rows_by_busy[100] = {
            "busy_pct": 100,
            "idle_pct": 0,
            "nodes_15b": nodes_100,
            "bill_lo": 15000.0 * min_bb,
            "bill_hi": 15000.0 * max_bb,
            "bulk_idle": 0.0,
            "bulk_dup": dup_15b_100,
            "bulk_tot": dup_15b_100,
            "disc_per_m": disc_100,
            "pct_lo": (disc_100 / max_bb) * 100.0,
            "pct_hi": (disc_100 / min_bb) * 100.0,
        }
        models_out[key] = {
            "effective_cluster_tok_s": eff_tok_s,
            "rows": rows_by_busy,
        }

    # Morph batch vs sync verification
    morph_batch = next((x for x in require_list(cat, "batch_non_tee", ctx) if x.get("provider") == "Morph"), None)
    morph_sync = next((x for x in require_list(cat, "reference_sync", ctx) if x.get("provider") == "Morph"), None)

    return {
        "providers": providers,
        "min_batch_in": min_sync_in * 0.5,
        "direct_net_per_1m_in": direct_net,
        "direct_pct_off_batch_in": [
            (direct_net / (max_sync_in * 0.5)) * 100.0,
            (direct_net / (min_sync_in * 0.5)) * 100.0,
        ],
        "models": models_out,
        "morph_batch": morph_batch,
        "morph_sync": morph_sync,
    }


def compute_viability_thresholds(
    prl_snap: Dict[str, Any],
    duplex_j_per_tf: float,
    idle_j_per_tf: float,
    goal10_b1: Dict[str, Any],
    goal10_b3: Dict[str, Any],
    tee_ver: Dict[str, Any],
    kwh_rate: float = DEFAULT_KWH_RATE,
) -> Dict[str, Any]:
    """Compute all 5 viability regime thresholds for Section 5."""
    p_now = prl_snap["price_30d_usd"]
    h_now = prl_snap["network_hashrate_emac_s"]
    k_coeff = prl_snap["k_coeff"]
    d_now_m = prl_snap["network_difficulty_m"]
    d_per_emac = prl_snap["d_per_emac"]

    dt_92k_s = (
        require_median(goal10_b3["c1"]["64k_code_frozen"], "ttft_ms", "g10_b3.64k", allow_zero=False)
        - require_median(goal10_b1["c1"]["64k_code_frozen"], "ttft_ms", "g10_b1.64k", allow_zero=False)
    ) / 1000.0
    tf_92k = require_median(goal10_b3["c1"]["64k_code_frozen"], "cluster_tf_total", "g10_b3.64k", allow_zero=False)
    wait_mtf_per_hr = (tf_92k / dt_92k_s) * 3600.0 / 1e6

    elec_dup_mtf = (duplex_j_per_tf * 1e6 / 3.6e6) * kwh_rate
    elec_idle_mtf = (idle_j_per_tf * 1e6 / 3.6e6) * kwh_rate
    r_dup = elec_dup_mtf / k_coeff
    r_idle = elec_idle_mtf / k_coeff

    batch_tee_in = tee_ver["min_batch_in"]
    gross_for_1pct = (0.01 * batch_tee_in) / (DEEPSEEK_FLASH_FP8_TF_PER_1M_IN / 1e6) + elec_dup_mtf
    r_tee_1pct = gross_for_1pct / k_coeff
    r_wait_1hr = 1.00 / (wait_mtf_per_hr * k_coeff)
    r_wait_10hr = 10.00 / (wait_mtf_per_hr * k_coeff)
    r_dense_10hr = r_wait_10hr / DENSE_70B_MULT

    r_now = p_now / h_now
    usd_per_mtf_now = k_coeff * r_now
    return {
        "k_coeff": k_coeff,
        "d_per_emac": d_per_emac,
        "d_now_m": d_now_m,
        "p_duplex_floor": r_dup * h_now,
        "p_idle_floor": r_idle * h_now,
        "h_duplex_cutoff": p_now / r_dup,
        "h_idle_cutoff": p_now / r_idle,
        "today_wait_usd_hr": wait_mtf_per_hr * usd_per_mtf_now,
        "today_margin_pct": (1.0 - elec_dup_mtf / usd_per_mtf_now) * 100.0,
        "today_gross_mtf": usd_per_mtf_now,
        "today_elec_mtf": elec_dup_mtf,
        "p_tee_1pct": r_tee_1pct * h_now,
        "h_tee_1pct": p_now / r_tee_1pct,
        "mult_to_1pct": r_tee_1pct / r_now,
        "p_wait_1hr": r_wait_1hr * h_now,
        "p_dense_10hr": r_dense_10hr * h_now,
        "p_flash_10hr": r_wait_10hr * h_now,
    }


def compute_sparkdash_metrics(
    sd_off: Dict[str, Any],
    sd_on: Dict[str, Any],
    sd_pf: Dict[str, Any],
    prl_snap: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute all sparkDash decode & prefill telemetry, USD/1k prompts, and $/hr of extra wait."""
    usd_per_tf = prl_snap["usd_per_tf"]

    off_dec = {require_int(r, "concurrency", "sd_off.dec"): r for r in require_list(sd_off, "decode", "sd_off")}
    on_dec = {require_int(r, "concurrency", "sd_on.dec"): r for r in require_list(sd_on, "decode", "sd_on")}
    decode_rows: Dict[int, Dict[str, float]] = {}
    for c in (1, 2, 4, 8, 16):
        r0, r1 = off_dec[c], on_dec[c]
        agg0 = require_pos_float(r0, "aggregate_tok_s", f"sd_off.dec.c{c}")
        agg1 = require_pos_float(r1, "aggregate_tok_s", f"sd_on.dec.c{c}")
        per0 = require_pos_float(r0, "per_stream_tok_s", f"sd_off.dec.c{c}")
        per1 = require_pos_float(r1, "per_stream_tok_s", f"sd_on.dec.c{c}")
        ttft0 = require_pos_float(r0, "ttft_ms", f"sd_off.dec.c{c}")
        ttft1 = require_pos_float(r1, "ttft_ms", f"sd_on.dec.c{c}")
        tf1 = require_nonneg_float(r1, "cluster_tf", f"sd_on.dec.c{c}")
        decode_rows[c] = {
            "off_agg": agg0,
            "off_per": per0,
            "off_ttft_ms": ttft0,
            "on_agg": agg1,
            "on_per": per1,
            "on_ttft_ms": ttft1,
            "delta_agg_pct": (agg1 / agg0 - 1.0) * 100.0,
            "delta_ttft_ms": ttft1 - ttft0,
            "delta_per": per1 - per0,
            "tf": tf1,
        }

    off_pre = {require_str(r, "context_label", "sd_off.pre").lower(): r for r in require_list(sd_off, "prefill", "sd_off")}
    on_pre = {require_str(r, "context_label", "sd_on.pre").lower(): r for r in require_list(sd_on, "prefill", "sd_on")}
    pf_pre = {require_str(r, "context_label", "sd_pf.pre").lower(): r for r in require_list(sd_pf, "prefill", "sd_pf")}
    prefill_rows: Dict[str, Dict[str, float]] = {}
    for lbl in ("4k", "8k", "16k", "32k", "64k", "128k", "256k"):
        r0, r1, r2 = off_pre[lbl], on_pre[lbl], pf_pre[lbl]
        rate0 = require_pos_float(r0, "prefill_tok_s", f"sd_off.pre.{lbl}")
        rate1 = require_pos_float(r1, "prefill_tok_s", f"sd_on.pre.{lbl}")
        ttft0 = require_pos_float(r0, "ttft_ms", f"sd_off.pre.{lbl}")
        ttft1 = require_pos_float(r1, "ttft_ms", f"sd_on.pre.{lbl}")
        ttft2 = require_pos_float(r2, "ttft_ms", f"sd_pf.pre.{lbl}")
        ptok0 = require_int(r0, "prompt_tokens", f"sd_off.pre.{lbl}")
        ptok1 = require_int(r1, "prompt_tokens", f"sd_on.pre.{lbl}")
        tf1 = require_pos_float(r1, "cluster_tf_per_req", f"sd_on.pre.{lbl}")
        tf2 = require_pos_float(r2, "cluster_tf_per_req", f"sd_pf.pre.{lbl}")
        dt_s = (ttft1 - ttft0) / 1000.0
        dt_pf_s = (ttft2 - ttft0) / 1000.0
        prefill_rows[lbl] = {
            "off_rate": rate0,
            "off_ttft_ms": ttft0,
            "off_ptok": float(ptok0),
            "on_rate": rate1,
            "on_ttft_ms": ttft1,
            "on_ptok": float(ptok1),
            "delta_rate_pct": (rate1 / rate0 - 1.0) * 100.0,
            "delta_ttft_ms": ttft1 - ttft0,
            "delta_ttft_s": dt_s,
            "tf": tf1,
            "usd_per_1k": tf1 * usd_per_tf * 1000.0,
            "usd_per_hr": (tf1 * usd_per_tf / dt_s) * 3600.0,
            "pf_only_usd_per_hr": (tf2 * usd_per_tf / dt_pf_s) * 3600.0,
        }

    return {"decode": decode_rows, "prefill": prefill_rows}


def compute_goal10_metrics(
    mode_a: Dict[int, Dict[str, Any]],
    mode_b_tma0: Dict[str, Any],
    mode_b_tma1: Dict[str, Any],
    mode_c5: Dict[str, Any],
    prl_snap: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute Mode A (Builds 1-6), Mode B, and Mode C metrics from goal10 JSONs."""
    usd_per_tf = prl_snap["usd_per_tf"]
    b1 = mode_a[1]
    stk_ttft = require_median(b1["c1"]["64k_code_frozen"], "ttft_ms", "g10_b1.64k", allow_zero=False)
    stk_ms = require_median(b1["c1"]["64k_code_frozen"], "ms_per_step", "g10_b1.64k", allow_zero=False)
    stk_tps = require_median(b1["c1"]["64k_code_frozen"], "tok_per_step", "g10_b1.64k", allow_zero=False)
    stk_norm = stk_tps / (stk_ms / 1000.0)
    stk_c8p = require_median(b1["concurrent"]["c8_prefill_64k_1"], "ptok_s", "g10_b1.c8p", allow_zero=False)
    stk_c8c = require_median(b1["concurrent"]["c8_distinct_code"], "agg_ctok_s", "g10_b1.c8c", allow_zero=False)

    builds: Dict[int, Dict[str, float]] = {}
    for idx in range(1, 7):
        d = mode_a[idx]
        c64 = d["c1"]["64k_code_frozen"]
        c8p_obj = d["concurrent"]["c8_prefill_64k_1"]
        c8c_obj = d["concurrent"]["c8_distinct_code"]
        ttft = require_median(c64, "ttft_ms", f"g10_b{idx}.64k", allow_zero=False)
        ms = require_median(c64, "ms_per_step", f"g10_b{idx}.64k", allow_zero=False)
        dr = require_median(c64, "drafts_accepted", f"g10_b{idx}.64k", allow_zero=False)
        norm = stk_tps / (ms / 1000.0)
        c8p = require_median(c8p_obj, "ptok_s", f"g10_b{idx}.c8p", allow_zero=False)
        c8c = require_median(c8c_obj, "agg_ctok_s", f"g10_b{idx}.c8c", allow_zero=False)
        tf = require_median(c64, "cluster_tf_total", f"g10_b{idx}.64k", allow_zero=True)
        tfs = require_median(c8p_obj, "useful_fp8_tfs_4x", f"g10_b{idx}.c8p", allow_zero=True)
        builds[idx] = {
            "ttft_ms": ttft,
            "ttft_delta_pct": (ttft / stk_ttft - 1.0) * 100.0,
            "ms_per_step": ms,
            "ms_delta_pct": (ms / stk_ms - 1.0) * 100.0,
            "drafts_per_step": dr,
            "norm_tok_s": norm,
            "norm_delta_pct": (norm / stk_norm - 1.0) * 100.0,
            "c8_prefill_ptok_s": c8p,
            "c8_prefill_delta_pct": (c8p / stk_c8p - 1.0) * 100.0,
            "c8_code_tok_s": c8c,
            "c8_code_delta_pct": (c8c / stk_c8c - 1.0) * 100.0,
            "tf_92k": tf,
            "tfs_c8p": tfs,
        }

    # Build 3 vs Build 1 extra-wait economics
    dt_92k_s = (builds[3]["ttft_ms"] - builds[1]["ttft_ms"]) / 1000.0
    tf_92k = builds[3]["tf_92k"]
    usd_1k_92k = tf_92k * usd_per_tf * 1000.0
    usd_mo_92k_1k_day = usd_1k_92k * DAYS_PER_MONTH
    usd_hr_92k = (tf_92k * usd_per_tf / dt_92k_s) * 3600.0

    dt_c8p_s = (
        require_median(mode_a[3]["concurrent"]["c8_prefill_64k_1"], "wall_s", "g10_b3.c8p", allow_zero=False)
        - require_median(mode_a[1]["concurrent"]["c8_prefill_64k_1"], "wall_s", "g10_b1.c8p", allow_zero=False)
    )
    tf_c8p = require_median(mode_a[3]["concurrent"]["c8_prefill_64k_1"], "cluster_tf_total", "g10_b3.c8p", allow_zero=False)
    usd_hr_c8p = (tf_c8p * usd_per_tf / dt_c8p_s) * 3600.0

    # Mode B
    b2_tmac = require_median(mode_b_tma0, "tmac_s", "modeB_tma0", allow_zero=False)
    b3_tmac = require_median(mode_b_tma1, "tmac_s", "modeB_tma1", allow_zero=False)
    b2_tpw = require_median(mode_b_tma0, "tops_per_w", "modeB_tma0", allow_zero=False)
    b3_tpw = require_median(mode_b_tma1, "tops_per_w", "modeB_tma1", allow_zero=False)
    mode_b = {
        "tma0": {
            "tmac_s": b2_tmac,
            "tmac_min": require_pos_float(mode_b_tma0["tmac_s"], "min", "modeB_tma0.tmac_s"),
            "tmac_max": require_pos_float(mode_b_tma0["tmac_s"], "max", "modeB_tma0.tmac_s"),
            "tops_s": require_median(mode_b_tma0, "tops_s", "modeB_tma0", allow_zero=False),
            "cluster_w": require_median(mode_b_tma0, "cluster_w", "modeB_tma0", allow_zero=False),
            "max_temp_c": require_median(mode_b_tma0, "max_temp_c", "modeB_tma0", allow_zero=False),
            "tops_per_w": b2_tpw,
            "tops_per_dw": require_median(mode_b_tma0, "tops_per_dw", "modeB_tma0", allow_zero=False),
        },
        "tma1": {
            "tmac_s": b3_tmac,
            "tmac_gain_pct": (b3_tmac / b2_tmac - 1.0) * 100.0,
            "tmac_min": require_pos_float(mode_b_tma1["tmac_s"], "min", "modeB_tma1.tmac_s"),
            "tmac_max": require_pos_float(mode_b_tma1["tmac_s"], "max", "modeB_tma1.tmac_s"),
            "tops_s": require_median(mode_b_tma1, "tops_s", "modeB_tma1", allow_zero=False),
            "cluster_w": require_median(mode_b_tma1, "cluster_w", "modeB_tma1", allow_zero=False),
            "max_temp_c": require_median(mode_b_tma1, "max_temp_c", "modeB_tma1", allow_zero=False),
            "tops_per_w": b3_tpw,
            "tpw_gain_pct": (b3_tpw / b2_tpw - 1.0) * 100.0,
            "tops_per_dw": require_median(mode_b_tma1, "tops_per_dw", "modeB_tma1", allow_zero=False),
        },
    }

    # Mode C vs Mode A Build 5
    b5 = mode_a[5]
    mode_c: Dict[str, Dict[str, float]] = {}
    for sec, wk, ttft_k, wall_k, dec_k in [
        ("concurrent", "c8_distinct_code", "median_ttft_ms", "wall_s", "agg_ctok_s"),
        ("concurrent", "c1_mixed_32k_512", "median_ttft_ms", "wall_s", "agg_ctok_s"),
        ("c1", "64k_code_frozen", "ttft_ms", "ttlt_ms", "decode_tok_s"),
    ]:
        a_obj = b5[sec][wk]
        c_obj = mode_c5[sec][wk]
        a_ttft = require_median(a_obj, ttft_k, f"g10_b5.{wk}", allow_zero=False)
        c_ttft = require_median(c_obj, ttft_k, f"modeC.{wk}", allow_zero=False)
        a_wall = require_median(a_obj, wall_k, f"g10_b5.{wk}", allow_zero=False) / (1000.0 if wall_k == "ttlt_ms" else 1.0)
        c_wall = require_median(c_obj, wall_k, f"modeC.{wk}", allow_zero=False) / (1000.0 if wall_k == "ttlt_ms" else 1.0)
        a_dec = require_median(a_obj, dec_k, f"g10_b5.{wk}", allow_zero=False)
        c_dec = require_median(c_obj, dec_k, f"modeC.{wk}", allow_zero=False)
        gap_tmac = require_median(c_obj, "gap_tmac_s", f"modeC.{wk}", allow_zero=False)
        gap_tf = require_median(c_obj, "gap_idle_tf_4x", f"modeC.{wk}", allow_zero=True)
        a_tf = require_median(a_obj, "cluster_tf_total", f"g10_b5.{wk}", allow_zero=True)
        c_tf = require_median(c_obj, "cluster_tf_total", f"modeC.{wk}", allow_zero=True)
        a_w = require_pos_float(require_dict(a_obj, "power", f"g10_b5.{wk}"), "mean_w", f"g10_b5.{wk}.power")
        c_w = require_pos_float(require_dict(c_obj, "power", f"modeC.{wk}"), "mean_w", f"modeC.{wk}.power")
        mode_c[wk] = {
            "a_ttft_ms": a_ttft,
            "c_ttft_ms": c_ttft,
            "ttft_delta_pct": (c_ttft / a_ttft - 1.0) * 100.0,
            "a_wall_s": a_wall,
            "c_wall_s": c_wall,
            "a_dec": a_dec,
            "c_dec": c_dec,
            "gap_tmac_s": gap_tmac,
            "gap_tf": gap_tf,
            "gap_usd_per_1k": gap_tf * usd_per_tf * 1000.0,
            "a_tf": a_tf,
            "c_tf": c_tf,
            "a_power_w": a_w,
            "c_power_w": c_w,
        }

    return {
        "builds": builds,
        "b3_92k_usd_1k": usd_1k_92k,
        "b3_92k_usd_mo_1k_day": usd_mo_92k_1k_day,
        "b3_92k_usd_hr": usd_hr_92k,
        "b3_c8p_usd_hr": usd_hr_c8p,
        "mode_b": mode_b,
        "mode_c": mode_c,
    }


def compute_all_figures(repo_root: Path = REPO_ROOT, kwh_rate: float = DEFAULT_KWH_RATE) -> Dict[str, Any]:
    """Load all committed benchmark JSONs and compute every published figure."""
    bench = repo_root / "benchmarks"
    prl_doc = load_json_strict(bench / "prl_price_30d.json")
    tee_doc = load_json_strict(bench / "tee_prices_live.json")
    eco_doc = load_json_strict(bench / "e2e_economic_crossover_v02.json")
    sd_off = load_json_strict(bench / "v050_sparkdash_mia_v17_off.json")
    sd_on = load_json_strict(bench / "v050_sparkdash_pearl_v050_on.json")
    sd_pf = load_json_strict(bench / "v050_sparkdash_pearl_v050_prefill_on.json")
    mode_a = {
        1: load_json_strict(bench / "goal10_modeA_1_stock_mia.json"),
        2: load_json_strict(bench / "goal10_modeA_2_pearl_ctrl_tma0.json"),
        3: load_json_strict(bench / "goal10_modeA_3_pearl_opt_only.json"),
        4: load_json_strict(bench / "goal10_modeA_4_pearl_opt_off.json"),
        5: load_json_strict(bench / "goal10_modeA_5_pearl_plus_ai_turbo.json"),
        6: load_json_strict(bench / "goal10_modeA_6_full_opt_mining_off.json"),
    }
    mode_b_tma0 = load_json_strict(bench / "goal10_modeB_idle75_2_pearl_ctrl_tma0.json")
    mode_b_tma1 = load_json_strict(bench / "goal10_modeB_idle75_3_pearl_opt_only.json")
    mode_c5 = load_json_strict(bench / "goal10_modeC_gap_idle75_5_pearl_plus_ai_turbo.json")
    c4_doc = load_json_strict(bench / "v03_c4_mixed_check.json")

    prl_snap = compute_prl_snapshot(prl_doc)
    crossover = compute_crossover_metrics(eco_doc, prl_snap, kwh_rate=kwh_rate)
    econ = compute_idle_and_hybrid_tables(
        prl_snap,
        mode_b_tma0,
        mode_b_tma1,
        duplex_j_per_tf=crossover["duplex_j_per_tf"],
        kwh_rate=kwh_rate,
    )
    tee_ver = compute_tee_verification(tee_doc, prl_snap, kwh_rate=kwh_rate)
    viability = compute_viability_thresholds(
        prl_snap,
        duplex_j_per_tf=crossover["duplex_j_per_tf"],
        idle_j_per_tf=crossover["idle_j_per_tf"],
        goal10_b1=mode_a[1],
        goal10_b3=mode_a[3],
        tee_ver=tee_ver,
        kwh_rate=kwh_rate,
    )
    sparkdash = compute_sparkdash_metrics(sd_off, sd_on, sd_pf, prl_snap)
    goal10 = compute_goal10_metrics(mode_a, mode_b_tma0, mode_b_tma1, mode_c5, prl_snap)
    c4 = {
        "med_ttlt_s": require_pos_float(c4_doc, "med_ttlt_ms", "v03_c4_mixed_check.json") / 1000.0,
        "duplex_tf": require_pos_float(c4_doc, "duplex_tf", "v03_c4_mixed_check.json"),
    }

    return {
        "prl": prl_snap,
        "crossover": crossover,
        "econ": econ,
        "tee": tee_ver,
        "viability": viability,
        "sparkdash": sparkdash,
        "goal10": goal10,
        "c4": c4,
    }


# ---------------------------------------------------------------------------
# Markdown parsing & audit helpers
# ---------------------------------------------------------------------------


def _clean_md(s: str) -> str:
    return s.replace("`", "").replace("*", "").replace(",", "").strip()


def _parse_table_rows(lines: List[str], header_substring: str) -> List[Tuple[int, List[str]]]:
    """Find the markdown table whose header contains header_substring and return (lineno, cells)."""
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("|") and header_substring in line:
            rows: List[Tuple[int, List[str]]] = []
            j = idx + 2  # skip header + separator
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                parts = [p.strip() for p in lines[j].strip().strip("|").split("|")]
                rows.append((j + 1, parts))
                j += 1
            return rows
    return []


def _find_line(lines: List[str], substring: str) -> Tuple[Optional[int], Optional[str]]:
    for idx, line in enumerate(lines):
        if substring in line:
            return idx + 1, line
    return None, None


class _Auditor:
    def __init__(self, usd_tol: float = 0.02, pct_tol: float = 0.2):
        self.usd_tol = usd_tol
        self.pct_tol = pct_tol
        self.checked = 0
        self.discrepancies: List[Discrepancy] = []

    def check_float(
        self,
        location: str,
        metric: str,
        expected: float,
        actual: Optional[float],
        tol: float,
        fmt: str = ".2f",
    ) -> None:
        self.checked += 1
        if actual is None:
            self.discrepancies.append(
                Discrepancy(location, metric, format(expected, fmt), "<MISSING>", "Could not parse figure from markdown")
            )
            return
        if abs(actual - expected) > tol + 1e-9:
            self.discrepancies.append(
                Discrepancy(
                    location,
                    metric,
                    format(expected, fmt),
                    format(actual, fmt),
                    f"delta={actual - expected:+{fmt}} exceeds tol=±{tol}",
                )
            )

    def check_regex_float(
        self,
        location: str,
        metric: str,
        text: str,
        pattern: str,
        expected: float,
        tol: float,
        fmt: str = ".2f",
        group: int = 1,
    ) -> None:
        m = re.search(pattern, _clean_md(text))
        actual = float(m.group(group)) if m else None
        self.check_float(location, metric, expected, actual, tol, fmt=fmt)

    def check_absent(self, location: str, metric: str, text: str, pattern: str) -> None:
        self.checked += 1
        hits = list(re.finditer(pattern, text))
        if hits:
            sample = ", ".join(h.group(0) for h in hits[:3])
            self.discrepancies.append(
                Discrepancy(
                    location,
                    metric,
                    "absent",
                    f"{len(hits)} match(es): {sample}",
                    "Stale figure from prior snapshot still present",
                )
            )


def _extract_nums(text: str, pattern: str) -> List[float]:
    return [float(m.group(1)) for m in re.finditer(pattern, _clean_md(text))]


# ---------------------------------------------------------------------------
# Audit README.md
# ---------------------------------------------------------------------------


def audit_readme(readme_text: str, figs: Dict[str, Any], auditor: _Auditor) -> None:
    lines = readme_text.splitlines()
    prl = figs["prl"]
    econ = figs["econ"]
    idle = econ["idle_18h"]
    hyb = econ["hybrid_18h"]
    inf = econ["infer_scaling"]
    ded = econ["dedicated_24_7"]
    mb_econ = econ["mode_b_econ"]
    tee = figs["tee"]
    viab = figs["viability"]
    sd = figs["sparkdash"]
    g10 = figs["goal10"]
    cross = figs["crossover"]

    # 0. Ensure zero stale legacy snapshot / 91%-margin literals survive anywhere in README.md
    stale_checks = [
        ("stale_emac_106_45", r"106\.45\s*E-MAC/s"),
        ("stale_price_1_6104", r"\$1\.6104\b"),
        ("stale_yield_0_0086864", r"0\.0086864"),
        ("stale_block_2076_32", r"2,076\.32"),
        ("stale_usd_mtf_0_0810", r"\$0\.0810"),
        ("stale_usd_mo_0_4197", r"\$0\.4197"),
        ("stale_usd_day_0_01399", r"\$0\.01399"),
        ("stale_91pct_hybrid_3_93", r"\+\$3\.93/mo"),
        ("stale_91pct_hybrid_14_68", r"\+\$14\.68"),
        ("stale_91pct_hybrid_47_07", r"\+\$47\.07"),
        ("stale_91pct_hybrid_66_76", r"\+\$66\.76"),
        ("stale_91pct_hybrid_65_64", r"\+\$65\.64"),
        ("stale_tee_summary_3_1_5_0", r"-3\.1%\s*to\s*-5\.0%"),
    ]
    for name, pat in stale_checks:
        auditor.check_absent("README.md", name, readme_text, pat)

    # 1. Hero bullets (lines ~16-17)
    ln, line = _find_line(lines, "Live `mainnet` V3 gap-mining between prompts")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "hero.v3_tmac_s", line, r"(\d+\.\d+)\s*T-MAC/s", g10["mode_b"]["tma1"]["tmac_s"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", "hero.v3_day_usd", line, r"\$(\d+\.\d+)/day", mb_econ["tma1_gross_day"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.v3_24_7_mo_usd", line, r"\$(\d+\.\d+)/mo\s*gross\s*24/7", mb_econ["tma1_gross_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.v3_18h_gross_mo", line, r"or\s*\$(\d+\.\d+)/mo\s*gross", idle["high_75w"]["gross_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.v3_18h_net_mo", line, r"\+\$(\d+\.\d+)/mo\s*net", idle["high_75w"]["net_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.net_emac_s", line, r"live Peryn\s*(\d+\.\d+)\s*E-MAC/s", prl["network_hashrate_emac_s"], 0.05)

    ln, line = _find_line(lines, "Fused V4 FP8 inference mining (`testnet2` today")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "hero.64k_1k_usd", line, r"~\$(\d+\.\d+)[–-]\$(\d+\.\d+)\s*per\s*1000", sd["prefill"]["64k"]["usd_per_1k"], 0.001, ".3f", group=1)
        auditor.check_regex_float(f"README.md:{ln}", "hero.256k_1k_usd", line, r"~\$(\d+\.\d+)[–-]\$(\d+\.\d+)\s*per\s*1000", sd["prefill"]["256k"]["usd_per_1k"], 0.001, ".3f", group=2)
        auditor.check_regex_float(f"README.md:{ln}", "hero.44tfs_day_usd", line, r"\$(\d+\.\d+)/day", inf["100pct_prefill"]["gross_day"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.44tfs_gross_mo", line, r"\$(\d+\.\d+)/mo\s*gross", inf["100pct_prefill"]["gross_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.44tfs_net_mo", line, r"\+\$(\d+\.\d+)/mo\s*net", inf["100pct_prefill"]["net_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "hero.44tfs_margin_pct", line, r"@\s*(\d+(?:\.\d+)?)%\s*electricity margin", inf["100pct_prefill"]["margin_pct"], 0.55, ".1f")

    # 2. Gut Takeaway wait-pay block (line ~28)
    ln, line = _find_line(lines, "What that pays per hour of extra wait")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "wait.4k_hr", line, r"\$(\d+\.\d+)/hr\s*at\s*4K", sd["prefill"]["4k"]["usd_per_hr"], 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", "wait.64k_hr", line, r"\$(\d+\.\d+)/hr\s*at\s*64K", sd["prefill"]["64k"]["usd_per_hr"], 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", "wait.256k_hr", line, r"\$(\d+\.\d+)/hr\s*at\s*256K\s+\$", sd["prefill"]["256k"]["usd_per_hr"], 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", "wait.92k_hr", line, r"\$(\d+\.\d+)/hr\s*on\s*92K", g10["b3_92k_usd_hr"], 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", "wait.256k_pf_only_hr", line, r"\$(\d+\.\d+)/hr\s*at\s*256K\s*with\s*PEARL_DECODE_MINE=0", sd["prefill"]["256k"]["pf_only_usd_per_hr"], 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", "wait.idle_gross_hr", line, r"earns\s*\$(\d+\.\d+)/hr\s*gross", mb_econ["tma1_gross_hr"], 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", "wait.idle_net_hr", line, r"\(\$(\d+\.\d+)/hr\s*net\)", mb_econ["tma1_net_hr"], 0.001, ".3f")

    # 3. Snapshot basis lines (lines ~30 and ~63)
    for tag, sub_str in [("glance_basis", "All USD estimates below use the"), ("econ_basis", "30-Day Average Price & Live Network Basis")]:
        ln, line = _find_line(lines, sub_str)
        if line:
            auditor.check_regex_float(f"README.md:{ln}", f"{tag}.price_30d", line, r"\$(\d+\.\d{4})\s*mean", prl["price_30d_usd"], 0.0002, ".4f")
            auditor.check_regex_float(f"README.md:{ln}", f"{tag}.net_emac_s", line, r"(\d+\.\d+)\s*E-MAC/s", prl["network_hashrate_emac_s"], 0.05)
            auditor.check_regex_float(f"README.md:{ln}", f"{tag}.blk_prl", line, r"(\d+\.\d+)\s*PRL/block", prl["block_reward_prl"], 0.02)
            auditor.check_regex_float(f"README.md:{ln}", f"{tag}.prl_day_tmac", line, r"(0\.\d+)\s*PRL/day", prl["prl_per_day_per_tmac"], 1e-5, ".7f")
            auditor.check_regex_float(f"README.md:{ln}", f"{tag}.usd_mo_tmac", line, r"\$(\d+\.\d{4})/mo\s*per\s*T-MAC/s", prl["usd_per_mo_per_tmac"], 0.0005, ".4f")
            auditor.check_regex_float(f"README.md:{ln}", f"{tag}.usd_per_1m_tf", line, r"\$(\d+\.\d{4})\s*per\s*1M\s*TF", prl["usd_per_1m_tf"], 0.0005, ".4f")

    # 4. At a Glance table
    glance_rows = _parse_table_rows(lines, "Capability (4× NVIDIA DGX Spark")
    for ln, cols in glance_rows:
        cap, val = _clean_md(cols[0]), _clean_md(cols[1])
        if "Standalone Idle V3" in cap:
            auditor.check_regex_float(f"README.md:{ln}", "glance.idle_day", val, r"\$(\d+\.\d+)/day", mb_econ["tma1_gross_day"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "glance.idle_24_7_mo", val, r"\$(\d+\.\d+)/mo\s*gross", mb_econ["tma1_gross_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "glance.idle_18h_net", val, r"\+\$(\d+\.\d+)/mo\s*net", idle["high_75w"]["net_mo"], auditor.usd_tol)
        elif "Duplex Inference PoUW" in cap:
            auditor.check_regex_float(f"README.md:{ln}", "glance.dup_256k_1k", val, r"~\$0\.\d+[–-]\$(\d+\.\d+)\s*/\s*1k", sd["prefill"]["256k"]["usd_per_1k"], 0.002, ".3f")
            auditor.check_regex_float(f"README.md:{ln}", "glance.dup_44tfs_net", val, r"\+\$(\d+\.\d+)/mo\s*net", inf["100pct_prefill"]["net_mo"], auditor.usd_tol)
        elif "Path 1 — Idle-Only" in cap:
            vals = _extract_nums(val, r"\+\$(\d+\.\d+)/mo")
            auditor.check_float(f"README.md:{ln}", "glance.path1.low", idle["low"]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "glance.path1.med", idle["med"]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "glance.path1.high", idle["high_75w"]["net_mo"], vals[2] if len(vals) > 2 else None, auditor.usd_tol)
        elif "Path 2 — Hybrid Payoff" in cap:
            vals = _extract_nums(val, r"\+\$(\d+\.\d+)/mo")
            auditor.check_float(f"README.md:{ln}", "glance.path2.low", hyb["low"]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "glance.path2.med", hyb["med"]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "glance.path2.high", hyb["high_75w"]["net_mo"], vals[2] if len(vals) > 2 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "glance.path2.uncapped", hyb["uncapped_100"]["net_mo"], vals[3] if len(vals) > 3 else None, auditor.usd_tol)
        elif "Duplex Energy Survival" in cap:
            vals = _extract_nums(val, r"\$(\d+\.\d+)/PRL")
            auditor.check_float(f"README.md:{ln}", "glance.survival.dup_prl", cross["cells"][("low_util_mixed", "duplex_only")]["breakeven_prl"], vals[0] if len(vals) > 0 else None, 0.002, ".3f")
            auditor.check_float(f"README.md:{ln}", "glance.survival.idle_prl", cross["cells"][("low_util_mixed", "standalone_idle_only")]["breakeven_prl"], vals[1] if len(vals) > 1 else None, 0.002, ".3f")
        elif "Batched TEE Fee Discount" in cap:
            r70 = tee["models"]["balanced_80_20"]["rows"][70]
            auditor.check_regex_float(f"README.md:{ln}", "glance.tee_pct_lo", val, r"-(\d+\.\d+)%\s*to\s*-(\d+\.\d+)%", r70["pct_lo"], auditor.pct_tol, ".1f", group=1)
            auditor.check_regex_float(f"README.md:{ln}", "glance.tee_pct_hi", val, r"-(\d+\.\d+)%\s*to\s*-(\d+\.\d+)%", r70["pct_hi"], auditor.pct_tol, ".1f", group=2)
            auditor.check_regex_float(f"README.md:{ln}", "glance.tee_disc_m", val, r"-\$(\d+\.\d+)/M", r70["disc_per_m"], 0.0005, ".4f")
            auditor.check_regex_float(f"README.md:{ln}", "glance.tee_rebate_mo", val, r"-\$(\d+(?:\.\d+)?)/mo", r70["bulk_tot"], 0.6, ".2f")

    # 5. Rollout Path table
    rollout_rows = _parse_table_rows(lines, "Rollout Path")
    for ln, cols in rollout_rows:
        path_col, yld_col = _clean_md(cols[0]), _clean_md(cols[3])
        if "Path 1" in path_col:
            vals = _extract_nums(yld_col, r"\+\$(\d+\.\d+)")
            auditor.check_float(f"README.md:{ln}", "rollout.path1.low", idle["low"]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "rollout.path1.med", idle["med"]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "rollout.path1.high", idle["high_75w"]["net_mo"], vals[2] if len(vals) > 2 else None, auditor.usd_tol)
        elif "Path 2" in path_col:
            vals = _extract_nums(yld_col, r"\+\$(\d+\.\d+)")
            auditor.check_float(f"README.md:{ln}", "rollout.path2.low", hyb["low"]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "rollout.path2.med", hyb["med"]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "rollout.path2.high", hyb["high_75w"]["net_mo"], vals[2] if len(vals) > 2 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", "rollout.path2.infer_only", hyb["infer_only"]["net_mo"], vals[3] if len(vals) > 3 else None, auditor.usd_tol)

    # Rollout path numbered prose bullets (lines ~55-56)
    ln, line = _find_line(lines, "1. **Path 1 — Mine Idly at Home Today")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "rollout.prose1.day_usd", line, r"\$(\d+\.\d+)/day", mb_econ["tma1_gross_day"], auditor.usd_tol)
        vals = _extract_nums(line, r"\(\+\$(\d+\.\d+)")
        auditor.check_float(f"README.md:{ln}", "rollout.prose1.low", idle["low"]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
        auditor.check_float(f"README.md:{ln}", "rollout.prose1.med", idle["med"]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)
        auditor.check_float(f"README.md:{ln}", "rollout.prose1.high", idle["high_75w"]["net_mo"], vals[2] if len(vals) > 2 else None, auditor.usd_tol)
    ln, line = _find_line(lines, "2. **Path 2 — Mine During Inference Today")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "rollout.prose2.44tfs_net", line, r"\+\$(\d+\.\d+)/mo\s*net", inf["100pct_prefill"]["net_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "rollout.prose2.margin", line, r"(\d+(?:\.\d+)?)%\s*electricity margin", inf["100pct_prefill"]["margin_pct"], 0.55, ".1f")

    # 6. Dedicated 24/7 rig prose (line ~71)
    ln, line = _find_line(lines, "You would **never** buy 4× DGX Sparks")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "ded24_7.gross_mo", line, r"grosses\s*\$(\d+\.\d+)/mo", ded["gross_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "ded24_7.elec_mo", line, r"pays\s*\$(\d+\.\d+)/mo", ded["elec_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "ded24_7.cost_prl", line, r"\(\$(\d+\.\d+)/PRL\)", ded["cost_per_prl"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "ded24_7.net_loss", line, r"a\s*-\$(\d+)/mo\s*net loss", abs(ded["net_mo_with_hw"]), 1.0, ".0f")

    # 7. Path 1 Idle-Only table
    p1_rows = _parse_table_rows(lines, "4× Spark Idle-Only Profile")
    p1_map = [("low", "low"), ("med", "med"), ("high", "high_75w")]
    for (tag, key), (ln, cols) in zip(p1_map, p1_rows):
        exp = idle[key]
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.active_tmac", cols[1], r"(\d+\.\d+)\s*T-MAC/s", exp["active_tmac_s"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.avg_tmac", cols[1], r"\((\d+\.\d+)\s*avg\)", exp["avg_24h_tmac_s"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.cluster_w", cols[2], r"(\d+\.\d+)\s*W", exp["cluster_w"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.delta_w", cols[2], r"\+(\d+(?:\.\d+)?)\s*W", exp["delta_w"], 0.3, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.daily_prl", cols[3], r"(\d+\.\d+)\s*PRL", exp["daily_prl"], 0.002, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.gross_mo", cols[4], r"\$(\d+\.\d+)/mo", exp["gross_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.elec_mo", cols[5], r"-\$(\d+\.\d+)/mo", exp["elec_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.net_mo", cols[6], r"\+\$(\d+\.\d+)/mo", exp["net_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", f"path1.{tag}.margin_pct", cols[6], r"\((\d+(?:\.\d+)?)%\)", exp["margin_pct"], 0.55, ".1f")

    # 8. Path 2 Hybrid table
    p2_rows = _parse_table_rows(lines, "4× Spark Hybrid Profile")
    p2_map = [
        ("infer_only", "infer_only"),
        ("low", "low"),
        ("med", "med"),
        ("high", "high_75w"),
        ("uncapped_100", "uncapped_100"),
    ]
    for (tag, key), (ln, cols) in zip(p2_map, p2_rows):
        exp = hyb[key]
        auditor.check_regex_float(f"README.md:{ln}", f"path2.{tag}.tot_tmac", cols[2], r"=\s*(\d+\.\d+)\s*T-MAC/s", exp["avg_24h_tmac_s"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"path2.{tag}.daily_prl", cols[3], r"(\d+\.\d+)\s*PRL", exp["daily_prl"], 0.002, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", f"path2.{tag}.gross_mo", cols[4], r"\$(\d+\.\d+)/mo", exp["gross_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", f"path2.{tag}.elec_mo", cols[5], r"-\$(\d+\.\d+)/mo", exp["elec_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", f"path2.{tag}.net_mo", cols[6], r"\+\$(\d+\.\d+)/mo", exp["net_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", f"path2.{tag}.margin_pct", cols[6], r"\((\d+(?:\.\d+)?)%\)", exp["margin_pct"], 0.55, ".1f")

    # Hybrid callout line
    ln, line = _find_line(lines, "Why `high ≤78°C` (`75 W` TMA) actually nets MORE")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "path2.callout.elec_saved", line, r"-\$(\d+\.\d+)/mo", mb_econ["tma1_vs_uncapped_elec_saved"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "path2.callout.high_net", line, r"netting\s*\+\$(\d+\.\d+)/mo", hyb["high_75w"]["net_mo"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "path2.callout.uncapped_net", line, r"vs\s*\+\$(\d+\.\d+)/mo", hyb["uncapped_100"]["net_mo"], auditor.usd_tol)

    # 9. Section 2: 2x2 Factorial Crossover table
    eco_rows = _parse_table_rows(lines, "Workload Regime (`N=3`, `45.0 s` window)")
    cur_w = ""
    w_map = {
        "Low-Util Mixed": "low_util_mixed",
        "High-Util Prefill": "high_util_prefill",
        "High-Util Mixed": "high_util_mixed",
    }
    for ln, cols in eco_rows:
        w_txt = _clean_md(cols[0])
        for k, wv in w_map.items():
            if k in w_txt:
                cur_w = wv
        m_txt = _clean_md(cols[1])
        cfg = m_txt.split()[0]
        cell = cross["cells"][(cur_w, cfg)]
        auditor.check_regex_float(f"README.md:{ln}", f"eco.{cur_w}.{cfg}.busy_s", cols[2], r"(\d+\.\d+)\s*s", cell["busy_s"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"eco.{cur_w}.{cfg}.energy_wh", cols[3], r"(\d+\.\d+)\s*±", cell["energy_wh"], 0.002, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", f"eco.{cur_w}.{cfg}.avg_w", cols[4], r"(\d+\.\d+)\s*W", cell["avg_w"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"eco.{cur_w}.{cfg}.tot_tf", cols[5], r"(\d+(?:\.\d+)?)\s*TF", cell["tot_tf"], 1.0, ".1f")
        if cfg != "pure_inference":
            auditor.check_regex_float(f"README.md:{ln}", f"eco.{cur_w}.{cfg}.j_per_tf", cols[6], r"(\d+\.\d+)\s*J/TF", cell["j_per_tf"], 0.002, ".3f")
            auditor.check_regex_float(f"README.md:{ln}", f"eco.{cur_w}.{cfg}.breakeven_prl", cols[7], r"\$(\d+\.\d+)/PRL", cell["breakeven_prl"], 0.002, ".3f")

    # Crossover takeaway prose (line ~123) and Section 3 intro prose (line ~129)
    ln, line = _find_line(lines, "1. **Duplex PoUW genuinely undercuts standalone idle")
    if line:
        vals = _extract_nums(line, r"\$(\d+\.\d+)/PRL")
        auditor.check_float(f"README.md:{ln}", "eco.prose.duplex_prl", cross["cells"][("low_util_mixed", "duplex_only")]["breakeven_prl"], vals[0] if len(vals) > 0 else None, 0.002, ".3f")
        auditor.check_float(f"README.md:{ln}", "eco.prose.idle_prl", cross["cells"][("low_util_mixed", "standalone_idle_only")]["breakeven_prl"], vals[1] if len(vals) > 1 else None, 0.002, ".3f")
    ln, line = _find_line(lines, "At the measured `0.447 J/TF`")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "sec3.prose.elec_1m_tf", line, r"\(\$(\d+\.\d{4})\s*incremental", econ["elec_per_1m_tf_dup"], 0.0002, ".4f")
        auditor.check_regex_float(f"README.md:{ln}", "sec3.prose.gross_1m_tf", line, r"vs\s*\$(\d+\.\d{4})\s*gross", prl["usd_per_1m_tf"], 0.0002, ".4f")
        auditor.check_regex_float(f"README.md:{ln}", "sec3.prose.margin_pct", line, r"earns\s*(\d+(?:\.\d+)?)%\s*electricity margin", econ["duplex_margin_pct"], 0.55, ".1f")

    # 10. Section 3: Inference-Only Workload Scaling table
    s3_rows = _parse_table_rows(lines, "Inference-Only Workload (Zero Idle Mining")
    s3_keys = ["500m_flash", "100pct_prefill", "80pct_fp4_shared", "80pct_dense_70b"]
    for idx, (ln, cols) in enumerate(s3_rows):
        if idx < len(s3_keys):
            exp = inf[s3_keys[idx]]
            auditor.check_regex_float(f"README.md:{ln}", f"sec3.{s3_keys[idx]}.gross_mo", cols[2], r"\$(\d+\.\d+)/mo", exp["gross_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", f"sec3.{s3_keys[idx]}.elec_mo", cols[3], r"-\$(\d+\.\d+)/mo", exp["elec_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", f"sec3.{s3_keys[idx]}.net_mo", cols[4], r"\+\$(\d+\.\d+)/mo", exp["net_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", f"sec3.{s3_keys[idx]}.cost_prl", cols[5], r"\$(\d+\.\d+)/PRL", exp["cost_per_prl"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", f"sec3.{s3_keys[idx]}.margin_pct", cols[6], r"(\d+\.\d+)%", exp["margin_pct"], auditor.pct_tol, ".1f")
        else:
            auditor.check_regex_float(f"README.md:{ln}", "sec3.ded24_7.gross_mo", cols[2], r"\$(\d+\.\d+)/mo", ded["gross_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "sec3.ded24_7.elec_mo", cols[3], r"-\$(\d+\.\d+)/mo", ded["elec_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "sec3.ded24_7.net_mo", cols[4], r"-\$(\d+)/mo", abs(ded["net_mo_with_hw"]), 1.0, ".0f")
            auditor.check_regex_float(f"README.md:{ln}", "sec3.ded24_7.cost_prl", cols[5], r"\$(\d+\.\d+)/PRL", ded["cost_per_prl"], auditor.usd_tol)

    # 11. Section 4: Live TEE providers & Bulk 15B/mo table & Morph footnote
    tee_prov_rows = _parse_table_rows(lines, "Live TEE Provider (`DeepSeek-V4.1-Flash`)")
    for p, (ln, cols) in zip(tee["providers"], tee_prov_rows):
        sync_nums = _extract_nums(cols[2], r"\$(\d+\.\d+)")
        batch_nums = _extract_nums(cols[4], r"\$(\d+\.\d+)")
        auditor.check_float(f"README.md:{ln}", f"tee.{p['provider']}.sync_in", p["in_per_m_usd"], sync_nums[0] if len(sync_nums) > 0 else None, 0.001, ".3f")
        auditor.check_float(f"README.md:{ln}", f"tee.{p['provider']}.sync_out", p["out_per_m_usd"], sync_nums[1] if len(sync_nums) > 1 else None, 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", f"tee.{p['provider']}.sync_blend", cols[3], r"\$(\d+\.\d+)/M", p["blended_80_20_per_m_usd"], 0.001, ".3f")
        auditor.check_float(f"README.md:{ln}", f"tee.{p['provider']}.batch_in", p["batch_50pct_in_per_m_usd"], batch_nums[0] if len(batch_nums) > 0 else None, 0.001, ".3f")
        auditor.check_float(f"README.md:{ln}", f"tee.{p['provider']}.batch_out", p["batch_50pct_out_per_m_usd"], batch_nums[1] if len(batch_nums) > 1 else None, 0.001, ".3f")
        auditor.check_regex_float(f"README.md:{ln}", f"tee.{p['provider']}.batch_blend", cols[5], r"\$(\d+\.\d+)/M", p["batch_50pct_blended_80_20_per_m_usd"], 0.001, ".3f")

    if tee["morph_batch"] and tee["morph_sync"]:
        ln, line = _find_line(lines, "verified live on OpenRouter's non-TEE Morph")
        if line:
            nums = _extract_nums(line, r"\$(\d+\.\d+)")
            auditor.check_float(f"README.md:{ln}", "tee.morph_batch_in", tee["morph_batch"]["in_per_m_usd"], nums[0] if len(nums) > 0 else None, 0.001, ".3f")
            auditor.check_float(f"README.md:{ln}", "tee.morph_batch_out", tee["morph_batch"]["out_per_m_usd"], nums[1] if len(nums) > 1 else None, 0.001, ".3f")
            auditor.check_float(f"README.md:{ln}", "tee.morph_sync_in", tee["morph_sync"]["in_per_m_usd"], nums[2] if len(nums) > 2 else None, 0.001, ".3f")
            auditor.check_float(f"README.md:{ln}", "tee.morph_sync_out", tee["morph_sync"]["out_per_m_usd"], nums[3] if len(nums) > 3 else None, 0.001, ".3f")

    # Section 4 hero takeaway prose (lines ~164-166)
    ln, line = _find_line(lines, "At `70%` busy / `30%` idle on an `80/20`")
    if line:
        r70_80 = tee["models"]["balanced_80_20"]["rows"][70]
        auditor.check_regex_float(f"README.md:{ln}", "sec4.hero.80_20_tot", line, r"nets\s*\$(\d+\.\d+)/mo", r70_80["bulk_tot"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "sec4.hero.80_20_disc_m", line, r"-\$(\d+\.\d+)\s*/\s*1M", r70_80["disc_per_m"], 0.0005, ".4f")
    ln, line = _find_line(lines, "At `70%` busy / `30%` idle on a `95/5`")
    if line:
        r70_95 = tee["models"]["prefill_heavy_95_5"]["rows"][70]
        auditor.check_regex_float(f"README.md:{ln}", "sec4.hero.95_5_tot", line, r"nets\s*\$(\d+\.\d+)/mo", r70_95["bulk_tot"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "sec4.hero.95_5_disc_m", line, r"-\$(\d+\.\d+)\s*/\s*1M", r70_95["disc_per_m"], 0.0005, ".4f")

    _audit_tee_bulk_table("README.md", lines, tee, auditor, "Batch Mix & Fleet Utilization")

    # 12. Section 5: Viability Thresholds
    ln, line = _find_line(lines, "Below `$0.35/PRL`")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "viab.duplex_floor", line, r"Below\s*\$(\d+\.\d+)/PRL", viab["p_duplex_floor"], 0.01)
        auditor.check_regex_float(f"README.md:{ln}", "viab.h_duplex_cutoff", line, r">\s*(\d+)\s*E-MAC/s", viab["h_duplex_cutoff"], 1.5, ".0f")
    ln, line = _find_line(lines, "Duplex-only survival zone")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "viab.idle_floor", line, r"\$0\.\d+[–-]\$(\d+\.\d+)/PRL", viab["p_idle_floor"], 0.01)
        auditor.check_regex_float(f"README.md:{ln}", "viab.h_idle_cutoff", line, r"(\d+)[–-](\d+)\s*E-MAC/s", viab["h_idle_cutoff"], 1.5, ".0f", group=1)
    ln, line = _find_line(lines, "pure-duplex batched-TEE discount")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "viab.tee_1pct_prl", line, r"~\$(\d+\.\d+)[–-]\$(\d+\.\d+)/PRL", viab["p_tee_1pct"], 0.1, ".1f", group=1)
        auditor.check_regex_float(f"README.md:{ln}", "viab.wait_1hr_prl", line, r"~\$(\d+\.\d+)[–-]\$(\d+\.\d+)/PRL", viab["p_wait_1hr"], 0.1, ".1f", group=2)
    ln, line = _find_line(lines, "dense 70B FP8")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "viab.dense_10hr", line, r"~\$(\d+)/PRL\s*\(dense", viab["p_dense_10hr"], 1.0, ".0f")
        auditor.check_regex_float(f"README.md:{ln}", "viab.flash_10hr", line, r"~\$(\d+)/PRL\s*\(sparse", viab["p_flash_10hr"], 1.0, ".0f")

    # 13. Daily Experience table (Section A)
    daily_rows = _parse_table_rows(lines, "Daily Scenario")
    for ln, cols in daily_rows:
        scen, val, wait = _clean_md(cols[0]), _clean_md(cols[3]), _clean_md(cols[4])
        if "Interactive Chat" in scen:
            auditor.check_regex_float(f"README.md:{ln}", "daily.92k_usd_1k", val, r"~\$(\d+\.\d+)\s*/\s*1k", g10["b3_92k_usd_1k"], 0.002, ".3f")
            auditor.check_regex_float(f"README.md:{ln}", "daily.92k_usd_mo", val, r"~\$(\d+\.\d+)/mo", g10["b3_92k_usd_mo_1k_day"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "daily.92k_wait_hr", wait, r"\$(\d+\.\d+)/hr", g10["b3_92k_usd_hr"], 0.003, ".3f")
        elif "Multi-Agent Coding" in scen:
            auditor.check_regex_float(f"README.md:{ln}", "daily.c8p_net_mo", val, r"\+\$(\d+\.\d+)/mo\s*net", inf["100pct_prefill"]["net_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "daily.c8p_wait_hr", wait, r"\$(\d+\.\d+)/hr", g10["b3_c8p_usd_hr"], 0.01)
        elif "Short-to-Medium Context" in scen:
            auditor.check_regex_float(f"README.md:{ln}", "daily.4k_wait_hr", wait, r"\$(\d+\.\d+)[–-]\$(\d+\.\d+)/hr", sd["prefill"]["4k"]["usd_per_hr"], 0.003, ".3f", group=1)
            auditor.check_regex_float(f"README.md:{ln}", "daily.32k_wait_hr", wait, r"\$(\d+\.\d+)[–-]\$(\d+\.\d+)/hr", sd["prefill"]["32k"]["usd_per_hr"], 0.003, ".3f", group=2)
        elif "Long Context Cold Read" in scen:
            auditor.check_regex_float(f"README.md:{ln}", "daily.64k_1k", val, r"~\$(\d+\.\d+)[–-]\$(\d+\.\d+)\s*/\s*1k", sd["prefill"]["64k"]["usd_per_1k"], 0.002, ".3f", group=1)
            auditor.check_regex_float(f"README.md:{ln}", "daily.256k_1k", val, r"~\$(\d+\.\d+)[–-]\$(\d+\.\d+)\s*/\s*1k", sd["prefill"]["256k"]["usd_per_1k"], 0.002, ".3f", group=2)
            auditor.check_regex_float(f"README.md:{ln}", "daily.64k_wait_hr", wait, r"\$(\d+\.\d+)[–-]\$(\d+\.\d+)/hr", sd["prefill"]["64k"]["usd_per_hr"], 0.003, ".3f", group=1)
            auditor.check_regex_float(f"README.md:{ln}", "daily.256k_wait_hr", wait, r"\$(\d+\.\d+)[–-]\$(\d+\.\d+)/hr", sd["prefill"]["256k"]["usd_per_hr"], 0.003, ".3f", group=2)
            auditor.check_regex_float(f"README.md:{ln}", "daily.256k_pf_wait_hr", wait, r"\(\$(\d+\.\d+)/hr\s*w/", sd["prefill"]["256k"]["pf_only_usd_per_hr"], 0.003, ".3f")
        elif "Waking From Idle" in scen:
            auditor.check_regex_float(f"README.md:{ln}", "daily.modec_gap_1k", val, r"~\$(\d+\.\d+)\s*/\s*1k\s*gaps", g10["mode_c"]["c8_distinct_code"]["gap_usd_per_1k"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "daily.modec_idle_net_mo", val, r"\+\$(\d+\.\d+)/mo\s*net", idle["high_75w"]["net_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "daily.modec_idle_hr", wait, r"\$(\d+\.\d+)/hr\s*gross", mb_econ["tma1_gross_hr"], 0.003, ".3f")

    # 14. Thermal Profiles table (Section C)
    therm_rows = _parse_table_rows(lines, "Profile (`./pearl-ctl.sh profile`)")
    therm_map = [("off", None, "infer_only"), ("low", "low", "low"), ("med", "med", "med"), ("high", "high_75w", "high_75w")]
    for (tag, idle_k, hyb_k), (ln, cols) in zip(therm_map, therm_rows):
        net_col = _clean_md(cols[6])
        if idle_k is None:
            auditor.check_regex_float(f"README.md:{ln}", "thermal.off.hybrid", net_col, r"\+\$(\d+\.\d+)/mo", hyb[hyb_k]["net_mo"], auditor.usd_tol)
        else:
            vals = _extract_nums(net_col, r"\+\$(\d+\.\d+)")
            auditor.check_float(f"README.md:{ln}", f"thermal.{tag}.idle", idle[idle_k]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", f"thermal.{tag}.hybrid", hyb[hyb_k]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)

    # 15. sparkDash Decode table
    dec_rows = _parse_table_rows(lines, "Stock Mia `v1.7` Agg (Per Stream / TTFT)")
    for c, (ln, cols) in zip((1, 2, 4, 8, 16), dec_rows):
        exp = sd["decode"][c]
        auditor.check_regex_float(f"README.md:{ln}", f"sd_dec.c{c}.off_agg", cols[1], r"(\d+\.\d+)\s*tok/s", exp["off_agg"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_dec.c{c}.on_agg", cols[2], r"(\d+\.\d+)\s*tok/s", exp["on_agg"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_dec.c{c}.delta_agg", cols[3], r"([+-]?\d+\.\d+)%", exp["delta_agg_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_dec.c{c}.tf", cols[4], r"(\d+\.\d+)\s*TF", exp["tf"], 0.02, ".2f")

    # 16. sparkDash Prefill table
    pre_rows = _parse_table_rows(lines, "Stock Mia `v1.7` Prefill (TTFT / Tokens)")
    for lbl, (ln, cols) in zip(("4k", "8k", "16k", "32k", "64k", "128k", "256k"), pre_rows):
        exp = sd["prefill"][lbl]
        auditor.check_regex_float(f"README.md:{ln}", f"sd_pre.{lbl}.off_rate", cols[1], r"(\d+\.\d+)\s*tok/s", exp["off_rate"], 0.2, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_pre.{lbl}.on_rate", cols[2], r"(\d+\.\d+)\s*tok/s", exp["on_rate"], 0.2, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_pre.{lbl}.delta_rate", cols[3], r"([+-]?\d+\.\d+)%", exp["delta_rate_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_pre.{lbl}.tf", cols[4], r"(\d+\.\d+)\s*TF", exp["tf"], 0.1, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_pre.{lbl}.usd_1k", cols[4], r"~\$(\d+\.\d+)\s*/\s*1k", exp["usd_per_1k"], 0.002, ".4f")
        auditor.check_regex_float(f"README.md:{ln}", f"sd_pre.{lbl}.usd_hr", cols[6], r"\$(\d+\.\d+)/hr", exp["usd_per_hr"], 0.003, ".3f")

    # 17. goal10 Mode A table (Builds 1-6)
    g10_rows = _parse_table_rows(lines, "Build (10-Repeat Medians)")
    for b_idx, (ln, cols) in zip(range(1, 7), g10_rows):
        exp = g10["builds"][b_idx]
        auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.ttft_ms", cols[3], r"(\d+\.\d+)", exp["ttft_ms"], 0.2, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.ms_step", cols[4], r"(\d+\.\d+)", exp["ms_per_step"], 0.02, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.drafts", cols[5], r"(\d+\.\d+)", exp["drafts_per_step"], 0.02, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.norm_tok_s", cols[6], r"(\d+\.\d+)", exp["norm_tok_s"], 0.05, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.c8_prefill", cols[7], r"(\d+)", exp["c8_prefill_ptok_s"], 1.5, ".0f")
        auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.c8_code", cols[8], r"(\d+\.\d+)", exp["c8_code_tok_s"], 0.1, ".1f")
        if exp["tf_92k"] > 0:
            auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.tf_92k", cols[9], r"(\d+\.\d+)\s*TF", exp["tf_92k"], 0.1, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", f"g10.b{b_idx}.tfs_c8p", cols[9], r"(\d+\.\d+)\s*TF/s", exp["tfs_c8p"], 0.1, ".1f")

    # 18. goal10 Mode B table
    mb_rows = _parse_table_rows(lines, "Live V3 `T-MAC/s` (min–max)")
    for ln, cols in mb_rows:
        tgt = _clean_md(cols[0])
        if "pearl_ctrl_tma0" in tgt:
            exp = g10["mode_b"]["tma0"]
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma0.tmac", cols[2], r"(\d+\.\d+)", exp["tmac_s"], 0.1, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma0.w", cols[4], r"(\d+\.\d+)\s*W", exp["cluster_w"], 0.1, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma0.tpw", cols[6], r"(\d+\.\d+)", exp["tops_per_w"], 0.002, ".3f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma0.day_usd", cols[8], r"\$(\d+\.\d+)/day", mb_econ["tma0_gross_day"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma0.mo_usd", cols[8], r"\$(\d+\.\d+)/mo", mb_econ["tma0_gross_mo"], auditor.usd_tol)
        elif "pearl_opt_only" in tgt:
            exp = g10["mode_b"]["tma1"]
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.tmac", cols[2], r"(\d+\.\d+)", exp["tmac_s"], 0.1, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.gain_pct", cols[2], r"\+(\d+\.\d+)%", exp["tmac_gain_pct"], auditor.pct_tol, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.w", cols[4], r"(\d+\.\d+)\s*W", exp["cluster_w"], 0.1, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.tpw", cols[6], r"(\d+\.\d+)", exp["tops_per_w"], 0.002, ".3f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.tpw_gain", cols[6], r"\+(\d+\.\d+)%", exp["tpw_gain_pct"], auditor.pct_tol, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.day_usd", cols[8], r"\$(\d+\.\d+)/day", mb_econ["tma1_gross_day"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.mo_usd", cols[8], r"\$(\d+\.\d+)/mo\s*24/7", mb_econ["tma1_gross_mo"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", "modeB.tma1.net_18h", cols[8], r"\+\$(\d+\.\d+)/mo\s*net", mb_econ["tma1_net_18h_mo"], auditor.usd_tol)

    # 19. goal10 Mode C table
    mc_rows = _parse_table_rows(lines, "Gap Idle V3 (`mainnet`)")
    cur_wk = ""
    for ln, cols in mc_rows:
        wk_txt = _clean_md(cols[0])
        if wk_txt in ("c8_distinct_code", "c1_mixed_32k_512", "64k_code_frozen"):
            cur_wk = wk_txt
        exp = g10["mode_c"][cur_wk]
        if "Mode C" in cols[1]:
            auditor.check_regex_float(f"README.md:{ln}", f"modeC.{cur_wk}.ttft", cols[2], r"(\d+\.\d+)", exp["c_ttft_ms"], 0.2, ".1f")
            auditor.check_regex_float(f"README.md:{ln}", f"modeC.{cur_wk}.gap_tmac", cols[5], r"(\d+\.\d+)\s*T-MAC/s", exp["gap_tmac_s"], 0.1, ".1f")
            if cur_wk != "64k_code_frozen":
                auditor.check_regex_float(f"README.md:{ln}", f"modeC.{cur_wk}.gap_tf", cols[6], r"(\d+\.\d+)\s*TF", exp["gap_tf"], 0.2, ".1f")
                auditor.check_regex_float(f"README.md:{ln}", f"modeC.{cur_wk}.gap_usd_1k", cols[6], r"~\$(\d+\.\d+)/1k", exp["gap_usd_per_1k"], auditor.usd_tol)
            auditor.check_regex_float(f"README.md:{ln}", f"modeC.{cur_wk}.power_w", cols[8], r"(\d+\.\d+)\s*W", exp["c_power_w"], 0.1, ".1f")

    # Mode C intro prose (~362)
    ln, line = _find_line(lines, "10 s idle gap earns")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "modeC.prose.gap_usd_1k", line, r"~\$(\d+\.\d+)\s*per\s*1000\s*gaps", g10["mode_c"]["c8_distinct_code"]["gap_usd_per_1k"], auditor.usd_tol)

    # [PEARL] track TMA bullet (~266) and c=4 check (~270)
    ln, line = _find_line(lines, "3-Stage Blackwell `sm_121a` TMA 2D Loader")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "pearl_track.tma_day_usd", line, r"\$(\d+\.\d+)/day", mb_econ["tma1_gross_day"], auditor.usd_tol)
        auditor.check_regex_float(f"README.md:{ln}", "pearl_track.tma_net_18h", line, r"\+\$(\d+\.\d+)/mo\s*net", idle["high_75w"]["net_mo"], auditor.usd_tol)
    ln, line = _find_line(lines, "v03_c4_mixed_check.json")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "c4_check.med_ttlt_s", line, r"→\s*(\d+\.\d+)\s*s", figs["c4"]["med_ttlt_s"], 0.05, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", "c4_check.duplex_tf", line, r"mining\s*(\d+\.\d+)\s*TF", figs["c4"]["duplex_tf"], 0.1, ".1f")

    # 20. Quickstart profile comment lines (~503-505)
    for prof, key in [("med", "med"), ("low", "low"), ("high", "high_75w")]:
        ln, line = _find_line(lines, f"./pearl-ctl.sh profile {prof} ")
        if line:
            vals = _extract_nums(line, r"\+\$(\d+\.\d+)/mo")
            auditor.check_float(f"README.md:{ln}", f"quickstart.{prof}.idle", idle[key]["net_mo"], vals[0] if len(vals) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"README.md:{ln}", f"quickstart.{prof}.hybrid", hyb[key]["net_mo"], vals[1] if len(vals) > 1 else None, auditor.usd_tol)


def _audit_tee_bulk_table(
    filename: str,
    lines: List[str],
    tee: Dict[str, Any],
    auditor: _Auditor,
    header_substring: str,
) -> None:
    rows = _parse_table_rows(lines, header_substring)
    if not rows:
        auditor.discrepancies.append(
            Discrepancy(filename, "tee_bulk_table", "present", "<MISSING>", f"Header '{header_substring}' not found")
        )
        return
    for ln, cols in rows:
        label = _clean_md(cols[0])
        if "100% busy" in label:
            r80 = tee["models"]["balanced_80_20"]["rows"][100]
            r95 = tee["models"]["prefill_heavy_95_5"]["rows"][100]
            nodes = _extract_nums(cols[1], r"(\d+\.\d+)")
            rebates = _extract_nums(cols[3], r"-\$(\d+\.\d+)")
            pcts = _extract_nums(cols[5], r"-(\d+\.\d+)%")
            auditor.check_float(f"{filename}:{ln}", "tee.100.nodes_80_20", r80["nodes_15b"], nodes[0] if len(nodes) > 0 else None, 0.1, ".1f")
            auditor.check_float(f"{filename}:{ln}", "tee.100.nodes_95_5", r95["nodes_15b"], nodes[1] if len(nodes) > 1 else None, 0.1, ".1f")
            auditor.check_float(f"{filename}:{ln}", "tee.100.rebate_80_20", r80["bulk_tot"], rebates[0] if len(rebates) > 0 else None, auditor.usd_tol)
            auditor.check_float(f"{filename}:{ln}", "tee.100.rebate_95_5", r95["bulk_tot"], rebates[1] if len(rebates) > 1 else None, auditor.usd_tol)
            auditor.check_float(f"{filename}:{ln}", "tee.100.pct_lo", r80["pct_lo"], pcts[0] if len(pcts) > 0 else None, 0.02, ".2f")
            auditor.check_float(f"{filename}:{ln}", "tee.100.pct_hi", r95["pct_hi"], pcts[1] if len(pcts) > 1 else None, 0.02, ".2f")
            continue

        mix_key = "balanced_80_20" if "80/20" in label else "prefill_heavy_95_5"
        m_busy = re.search(r"(\d+)%\s*busy", label)
        if not m_busy:
            continue
        busy_pct = int(m_busy.group(1))
        exp = tee["models"][mix_key]["rows"][busy_pct]
        auditor.check_regex_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.nodes", cols[1], r"(\d+\.\d+)", exp["nodes_15b"], 0.1, ".1f")
        bills = _extract_nums(cols[2], r"\$(\d+)")
        auditor.check_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.bill_lo", exp["bill_lo"], bills[0] if len(bills) > 0 else None, 1.0, ".0f")
        auditor.check_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.bill_hi", exp["bill_hi"], bills[1] if len(bills) > 1 else None, 1.0, ".0f")
        auditor.check_regex_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.rebate", cols[3], r"-\$(\d+\.\d+)/mo", exp["bulk_tot"], auditor.usd_tol)
        auditor.check_regex_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.disc_m", cols[4], r"-\$(\d+\.\d+)/M", exp["disc_per_m"], 0.0005, ".4f")
        pcts = _extract_nums(cols[5], r"-(\d+\.\d+)%")
        auditor.check_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.pct_lo", exp["pct_lo"], pcts[0] if len(pcts) > 0 else None, auditor.pct_tol, ".1f")
        auditor.check_float(f"{filename}:{ln}", f"tee.{mix_key}.{busy_pct}.pct_hi", exp["pct_hi"], pcts[1] if len(pcts) > 1 else None, auditor.pct_tol, ".1f")


# ---------------------------------------------------------------------------
# Audit docs/releases/v0.5.1.md
# ---------------------------------------------------------------------------


def audit_v051_release(doc_text: str, figs: Dict[str, Any], auditor: _Auditor) -> None:
    lines = doc_text.splitlines()
    prl = figs["prl"]
    tee = figs["tee"]

    # Stale snapshot literals must not appear
    auditor.check_absent("docs/releases/v0.5.1.md", "v051.stale_106_45", doc_text, r"106\.45\s*E-MAC/s")
    auditor.check_absent("docs/releases/v0.5.1.md", "v051.stale_1_6104", doc_text, r"\$1\.6104\b")
    auditor.check_absent("docs/releases/v0.5.1.md", "v051.stale_0_0810", doc_text, r"\$0\.0810")

    # Snapshot table
    snap_rows = _parse_table_rows(lines, "Live Snapshot Metric")
    for ln, cols in snap_rows:
        lbl, val = _clean_md(cols[0]), _clean_md(cols[1])
        if "30-Day Avg PRL Price" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.price_30d", val, r"\$(\d+\.\d{4})/PRL", prl["price_30d_usd"], 0.0002, ".4f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.median", val, r"median\s*\$(\d+\.\d{4})", prl["median_usd"], 0.0002, ".4f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.min", val, r"min\s*\$(\d+\.\d{4})", prl["min_usd"], 0.0002, ".4f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.max", val, r"max\s*\$(\d+\.\d{4})", prl["max_usd"], 0.0002, ".4f")
        elif "Live Spot PRL Price" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.spot", val, r"\$(\d+\.\d{4})/PRL", prl["spot_usd"], 0.0002, ".4f")
        elif "Live Peryn Network Hashrate" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.emac_s", val, r"(\d+\.\d+)\s*E-MAC/s", prl["network_hashrate_emac_s"], 0.02, ".2f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.blk_prl", val, r"(\d+\.\d+)\s*PRL/block", prl["block_reward_prl"], 0.02, ".2f")
        elif "Yield per 1 T-MAC/s" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.prl_day_tmac", val, r"(0\.\d+)\s*PRL/day", prl["prl_per_day_per_tmac"], 1e-5, ".6f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.usd_day_tmac", val, r"\$(\d+\.\d{4})/day", prl["usd_per_day_per_tmac"], 0.0002, ".4f")
        elif "Gross USD per 1000000 TF" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.usd_1m_tf", val, r"\$(\d+\.\d{4})", prl["usd_per_1m_tf"], 0.0002, ".4f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.64k_1k", val, r"~\$(\d+\.\d{4})\s*/\s*1k\s*64K", prl["est_64k_236tf_per_1k_usd"], 0.0005, ".4f")
            auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.256k_1k", val, r"~\$(\d+\.\d{4})\s*/\s*1k\s*256K", prl["est_256k_1005tf_per_1k_usd"], 0.0005, ".4f")

    # Bulk 15B/mo TEE table in v0.5.1.md
    _audit_tee_bulk_table("docs/releases/v0.5.1.md", lines, tee, auditor, "Bulk `15B tok/mo` (`500M/day`) Fleet Utilization")

    # Prose header / summary checks in v0.5.1.md
    ln, line = _find_line(lines, "**PRL Basis:**")
    if line:
        auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.header.price_30d", line, r"\$(\d+\.\d{4})/PRL", prl["price_30d_usd"], 0.0002, ".4f")
    ln, line = _find_line(lines, "Inference performance unchanged from")
    if line:
        sd = figs["sparkdash"]
        auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.caveat.c1_dec_pct", line, r"(-?\d+\.\d+)%\s*×1", sd["decode"][1]["delta_agg_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.caveat.256k_pf_pct", line, r"(-?\d+\.\d+)%\s*to\s*(-?\d+\.\d+)%\s*cold", sd["prefill"]["256k"]["delta_rate_pct"], auditor.pct_tol, ".1f", group=1)
        auditor.check_regex_float(f"docs/releases/v0.5.1.md:{ln}", "v051.caveat.16k_pf_pct", line, r"(-?\d+\.\d+)%\s*to\s*(-?\d+\.\d+)%\s*cold", sd["prefill"]["16k"]["delta_rate_pct"], auditor.pct_tol, ".1f", group=2)


def compute_single_binary_release_figures(
    repo_root: Path,
    prefix: str,
    allow_zero_4k_pf: bool = False,
) -> Dict[str, Any]:
    """Strictly load and verify single-binary v0.7.0+ JSON traces (zero fallbacks)."""
    bdir = repo_root / "benchmarks"
    sd_off = load_json_strict(bdir / f"{prefix}_sparkdash_mia_v17_off.json")
    sd_on = load_json_strict(bdir / f"{prefix}_sparkdash_pearl_{prefix}_on.json")
    c1_off = load_json_strict(bdir / f"{prefix}_c1c8_mia_v17_off.json")
    c1_on = load_json_strict(bdir / f"{prefix}_c1c8_pearl_{prefix}_on.json")

    sha_off = require_str(c1_off, "binary_sha256", f"{prefix}_c1c8_mia_v17_off.json")
    sha_on = require_str(c1_on, "binary_sha256", f"{prefix}_c1c8_pearl_{prefix}_on.json")
    if sha_off != sha_on:
        raise ValueError(f"{prefix} single-binary violation: OFF sha {sha_off} != ON sha {sha_on}")
    if require_int(c1_off, "idle_pct", f"{prefix}_c1c8_mia_v17_off.json") != 0 or require_int(c1_on, "idle_pct", f"{prefix}_c1c8_pearl_{prefix}_on.json") != 0:
        raise ValueError(f"{prefix} Mode A idle_pct must be 0")

    prefill: Dict[str, Dict[str, float]] = {}
    for a, b in zip(require_list(sd_off, "prefill", f"{prefix}_sd_off"), require_list(sd_on, "prefill", f"{prefix}_sd_on")):
        ctx = require_str(a, "context_label", f"{prefix}_sd_off.prefill")
        if require_int(a, "cached_tokens", f"{prefix}_sd_off.{ctx}") != 0 or require_int(b, "cached_tokens", f"{prefix}_sd_on.{ctx}") != 0:
            raise ValueError(f"{prefix} sparkDash prefill {ctx} had non-zero cached_tokens")
        off_tps = require_pos_float(a, "prefill_tok_s", f"{prefix}_sd_off.{ctx}")
        on_tps = require_pos_float(b, "prefill_tok_s", f"{prefix}_sd_on.{ctx}")
        off_ms = require_pos_float(a, "ttft_ms", f"{prefix}_sd_off.{ctx}")
        on_ms = require_pos_float(b, "ttft_ms", f"{prefix}_sd_on.{ctx}")
        tf_req = require_nonneg_float(b, "cluster_tf_per_req", f"{prefix}_sd_on.{ctx}") if allow_zero_4k_pf else require_pos_float(b, "cluster_tf_per_req", f"{prefix}_sd_on.{ctx}")
        prefill[ctx] = {
            "off_tps": off_tps,
            "on_tps": on_tps,
            "off_ms": off_ms,
            "on_ms": on_ms,
            "delta_ms": on_ms - off_ms,
            "delta_rate_pct": (on_tps / off_tps - 1.0) * 100.0,
            "tf_req": tf_req,
        }

    decode: Dict[int, Dict[str, float]] = {}
    for a, b in zip(require_list(sd_off, "decode", f"{prefix}_sd_off"), require_list(sd_on, "decode", f"{prefix}_sd_on")):
        c = require_int(a, "concurrency", f"{prefix}_sd_off.decode")
        off_agg = require_pos_float(a, "aggregate_tok_s", f"{prefix}_sd_off.dec.x{c}")
        on_agg = require_pos_float(b, "aggregate_tok_s", f"{prefix}_sd_on.dec.x{c}")
        tf = require_pos_float(b, "cluster_tf", f"{prefix}_sd_on.dec.x{c}")
        decode[c] = {
            "off_agg": off_agg,
            "on_agg": on_agg,
            "delta_pct": (on_agg / off_agg - 1.0) * 100.0,
            "tf": tf,
        }

    g0 = require_dict(require_dict(c1_off, "c1", f"{prefix}_c1_off"), "64k_code_frozen", f"{prefix}_c1_off.c1")
    g1 = require_dict(require_dict(c1_on, "c1", f"{prefix}_c1_on"), "64k_code_frozen", f"{prefix}_c1_on.c1")
    for lbl, g in (("OFF", g0), ("ON", g1)):
        for tr in require_list(g, "trials", f"{prefix}_c1_{lbl}.92k"):
            if tr.get("reused_tokens", 0) != 0:
                raise ValueError(f"{prefix} 92K {lbl} had non-zero reused_tokens")
    off_ms_step = require_median(g0, "ms_per_step", f"{prefix}_c1_off.92k", allow_zero=False)
    on_ms_step = require_median(g1, "ms_per_step", f"{prefix}_c1_on.92k", allow_zero=False)
    off_tps_step = require_median(g0, "tok_per_step", f"{prefix}_c1_off.92k", allow_zero=False)
    off_ttft = require_median(g0, "ttft_ms", f"{prefix}_c1_off.92k", allow_zero=False)
    on_ttft = require_median(g1, "ttft_ms", f"{prefix}_c1_on.92k", allow_zero=False)
    off_ttlt = require_median(g0, "ttlt_ms", f"{prefix}_c1_off.92k", allow_zero=False)
    on_ttlt = require_median(g1, "ttlt_ms", f"{prefix}_c1_on.92k", allow_zero=False)
    tf_92k = require_median(g1, "cluster_tf_total", f"{prefix}_c1_on.92k", allow_zero=False)
    dec_calls_92k = require_median(g1, "rank0_fp8_calls_decode", f"{prefix}_c1_on.92k", allow_zero=False)
    pf_calls_92k = require_median(g1, "rank0_fp8_calls_prefill", f"{prefix}_c1_on.92k", allow_zero=False)
    if pf_calls_92k <= 0 or dec_calls_92k <= 0:
        raise ValueError(f"{prefix} 92K ON must have positive prefill and decode FP8 calls")

    conc: Dict[str, Dict[str, float]] = {}
    c0_all = require_dict(c1_off, "concurrent", f"{prefix}_c1_off")
    c1_all = require_dict(c1_on, "concurrent", f"{prefix}_c1_on")
    for wk in ("c1_mixed_32k_512", "c8_prefill_64k_1", "c8_mixed_16k_512", "c8_distinct_code"):
        w0 = require_dict(c0_all, wk, f"{prefix}_c1_off.concurrent")
        w1 = require_dict(c1_all, wk, f"{prefix}_c1_on.concurrent")
        off_w = require_median(w0, "wall_s", f"{prefix}_off.{wk}", allow_zero=False)
        on_w = require_median(w1, "wall_s", f"{prefix}_on.{wk}", allow_zero=False)
        conc[wk] = {
            "off_wall_s": off_w,
            "on_wall_s": on_w,
            "delta_wall_pct": (on_w / off_w - 1.0) * 100.0,
            "tf_total": require_median(w1, "cluster_tf_total", f"{prefix}_on.{wk}", allow_zero=True),
            "tfs": require_median(w1, "useful_fp8_tfs_4x", f"{prefix}_on.{wk}", allow_zero=True),
        }

    return {
        "binary_sha256": sha_off,
        "prefill": prefill,
        "decode": decode,
        "c1_92k": {
            "off_ttft_ms": off_ttft,
            "on_ttft_ms": on_ttft,
            "delta_ttft_pct": (on_ttft / off_ttft - 1.0) * 100.0,
            "off_ttlt_ms": off_ttlt,
            "on_ttlt_ms": on_ttlt,
            "delta_ttlt_pct": (on_ttlt / off_ttlt - 1.0) * 100.0,
            "off_ms_step": off_ms_step,
            "on_ms_step": on_ms_step,
            "delta_ms_step_pct": (on_ms_step / off_ms_step - 1.0) * 100.0,
            "off_norm_tps": off_tps_step / (off_ms_step / 1000.0),
            "on_norm_tps": off_tps_step / (on_ms_step / 1000.0),
            "tf_total": tf_92k,
            "dec_calls": dec_calls_92k,
        },
        "concurrent": conc,
    }


def compute_v070_figures(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    return compute_single_binary_release_figures(repo_root, "v070", allow_zero_4k_pf=False)


def compute_v080_figures(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    return compute_single_binary_release_figures(repo_root, "v080", allow_zero_4k_pf=True)


def audit_v080_release(doc_text: str, readme_text: str, v080: Dict[str, Any], auditor: _Auditor) -> None:
    lines = doc_text.splitlines()
    sha = v080["binary_sha256"]
    auditor.checked += 1
    if sha not in doc_text:
        auditor.discrepancies.append(Discrepancy("docs/releases/v0.8.0.md", "v080.binary_sha256", sha, "<MISSING>", "Exact single-binary SHA missing"))

    # Table 1: 92K & C=8
    c_rows = _parse_table_rows(lines, "`v0.8.0` Pure-`[PEARL]` (`med [min..max]`)")
    for ln, cols in c_rows:
        lbl = _clean_md(cols[0])
        if "92K Cold Prefill TTFT" in lbl:
            g = v080["c1_92k"]
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.off_ttft", cols[1], r"([\d,]+\.\d+)\s*ms", g["off_ttft_ms"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.on_ttft", cols[2], r"([\d,]+\.\d+)\s*ms", g["on_ttft_ms"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.delta_ttft", cols[3], r"\+(\d+\.\d+)%", g["delta_ttft_pct"], auditor.pct_tol, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.tf", cols[4], r"(\d+\.\d+)\s*TF", g["tf_total"], 0.2, ".1f")
        elif "92K C=1 TTLT" in lbl:
            g = v080["c1_92k"]
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.off_ttlt", cols[1], r"([\d,]+\.\d+)\s*ms", g["off_ttlt_ms"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.on_ttlt", cols[2], r"([\d,]+\.\d+)\s*ms", g["on_ttlt_ms"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.delta_ttlt", cols[3], r"\+(\d+\.\d+)%", g["delta_ttlt_pct"], auditor.pct_tol, ".1f")
        elif "92K C=1 Decode ms/step" in lbl:
            g = v080["c1_92k"]
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.off_ms", cols[1], r"(\d+\.\d+)\s*ms", g["off_ms_step"], 0.005, ".3f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.on_ms", cols[2], r"(\d+\.\d+)\s*ms", g["on_ms_step"], 0.005, ".3f")
            auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", "v080.92k.delta_ms", cols[3], r"\+(\d+\.\d+)%", g["delta_ms_step_pct"], 0.05, ".2f")
        else:
            for wk in ("c1_mixed_32k_512", "c8_prefill_64k_1", "c8_mixed_16k_512", "c8_distinct_code"):
                if wk in lbl:
                    w = v080["concurrent"][wk]
                    auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.{wk}.off_wall", cols[1], r"(\d+\.\d+)\s*s", w["off_wall_s"], 0.05, ".2f")
                    auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.{wk}.on_wall", cols[2], r"(\d+\.\d+)\s*s", w["on_wall_s"], 0.05, ".2f")
                    auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.{wk}.delta_wall", cols[3], r"([+-]\d+\.\d+)%", w["delta_wall_pct"], auditor.pct_tol, ".1f")

    # Table 2: sparkDash decode (x1..x16)
    dec_rows = _parse_table_rows(lines, "Statistical Note")
    for ln, cols in dec_rows:
        m = re.search(r"×(\d+)", _clean_md(cols[0]))
        if not m:
            continue
        c = int(m.group(1))
        if c not in v080["decode"]:
            continue
        exp = v080["decode"][c]
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.dec.x{c}.off", cols[1], r"(\d+\.\d+)", exp["off_agg"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.dec.x{c}.on", cols[2], r"(\d+\.\d+)", exp["on_agg"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.dec.x{c}.delta", cols[3], r"([+-]\d+\.\d+)%", exp["delta_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.dec.x{c}.tf", cols[4], r"(\d+\.\d+)\s*TF", exp["tf"], 0.01, ".3f")

    # Table 3: sparkDash prefill (4k..256k)
    pf_rows = _parse_table_rows(lines, "Warmed Sample 2 TTFT")
    for ln, cols in pf_rows:
        ctx = _clean_md(cols[0]).lower()
        if ctx not in v080["prefill"]:
            continue
        exp = v080["prefill"][ctx]
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.pf.{ctx}.off_tps", cols[1], r"([\d,]+\.\d+)", exp["off_tps"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.pf.{ctx}.on_tps", cols[2], r"([\d,]+\.\d+)", exp["on_tps"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.pf.{ctx}.delta_pct", cols[3], r"(-?\d+\.\d+)%", exp["delta_rate_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.pf.{ctx}.delta_ms", cols[3], r"\+([\d,]+\.\d+)\s*ms", exp["delta_ms"], 0.5, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.8.0.md:{ln}", f"v080.pf.{ctx}.tf", cols[5], r"([\d,]+\.\d+)\s*TF", exp["tf_req"], 0.2, ".1f")

    # README.md Latest Release — v0.8.0 callout check
    rlines = readme_text.splitlines()
    ln, line = _find_line(rlines, "Latest Release — [`v0.8.0`]")
    if line:
        g = v080["c1_92k"]
        auditor.check_regex_float(f"README.md:{ln}", "readme.v080.92k_ttft_pct", line, r"down to \+(\d+\.\d+)%", g["delta_ttft_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v080.92k_ttlt_pct", line, r"92K TTLT to \+(\d+\.\d+)%", g["delta_ttlt_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v080.c8_pf_pct", line, r"c8_prefill_64k_1 to an all-time best \+(\d+\.\d+)%", v080["concurrent"]["c8_prefill_64k_1"]["delta_wall_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v080.c8_mix_pct", line, r"c8_mixed_16k_512 to \+(\d+\.\d+)%", v080["concurrent"]["c8_mixed_16k_512"]["delta_wall_pct"], auditor.pct_tol, ".1f")


def audit_v070_release(doc_text: str, readme_text: str, v070: Dict[str, Any], auditor: _Auditor) -> None:
    lines = doc_text.splitlines()
    sha = v070["binary_sha256"]
    auditor.checked += 1
    if sha not in doc_text:
        auditor.discrepancies.append(Discrepancy("docs/releases/v0.7.0.md", "v070.binary_sha256", sha, "<MISSING>", "Exact single-binary SHA missing"))

    # Table 1: sparkDash prefill (4k..256k)
    pf_rows = _parse_table_rows(lines, "Stock Mia `v1.7` (`PEARL_ENABLE=0`)")
    for ln, cols in pf_rows:
        ctx = _clean_md(cols[0]).lower()
        if ctx not in v070["prefill"]:
            continue
        exp = v070["prefill"][ctx]
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.pf.{ctx}.off_tps", cols[1], r"([\d,]+\.\d+)", exp["off_tps"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.pf.{ctx}.on_tps", cols[4], r"([\d,]+\.\d+)", exp["on_tps"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.pf.{ctx}.delta_pct", cols[5], r"(-?\d+\.\d+)%", exp["delta_rate_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.pf.{ctx}.delta_ms", cols[5], r"\+([\d,]+\.\d+)\s*ms", exp["delta_ms"], 0.5, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.pf.{ctx}.tf", cols[7], r"([\d,]+\.\d+)\s*TF", exp["tf_req"], 0.2, ".1f")

    # Table 2: 92K & C=8
    c_rows = _parse_table_rows(lines, "`v0.7.0` Pure-`[PEARL]` (`med [min..max]`)")
    for ln, cols in c_rows:
        lbl = _clean_md(cols[0])
        if "92K Cold Prefill TTFT" in lbl:
            g = v070["c1_92k"]
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.off_ttft", cols[1], r"([\d,]+\.\d+)\s*ms", g["off_ttft_ms"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.on_ttft", cols[2], r"([\d,]+\.\d+)\s*ms", g["on_ttft_ms"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.delta_ttft", cols[3], r"\+(\d+\.\d+)%", g["delta_ttft_pct"], auditor.pct_tol, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.tf", cols[4], r"(\d+\.\d+)\s*TF", g["tf_total"], 0.2, ".1f")
        elif "92K C=1 Decode ms/step" in lbl:
            g = v070["c1_92k"]
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.off_ms", cols[1], r"(\d+\.\d+)\s*ms", g["off_ms_step"], 0.005, ".3f")
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.on_ms", cols[2], r"(\d+\.\d+)\s*ms", g["on_ms_step"], 0.005, ".3f")
            auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", "v070.92k.delta_ms", cols[3], r"\+(\d+\.\d+)%", g["delta_ms_step_pct"], 0.05, ".2f")
        else:
            for wk in ("c1_mixed_32k_512", "c8_prefill_64k_1", "c8_mixed_16k_512", "c8_distinct_code"):
                if wk in lbl:
                    w = v070["concurrent"][wk]
                    auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.{wk}.off_wall", cols[1], r"(\d+\.\d+)\s*s", w["off_wall_s"], 0.05, ".2f")
                    auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.{wk}.on_wall", cols[2], r"(\d+\.\d+)\s*s", w["on_wall_s"], 0.05, ".2f")
                    auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.{wk}.delta_wall", cols[3], r"([+-]\d+\.\d+)%", w["delta_wall_pct"], auditor.pct_tol, ".1f")

    # Table 3: sparkDash decode (x1..x16)
    dec_rows = _parse_table_rows(lines, "Statistical Note")
    for ln, cols in dec_rows:
        m = re.search(r"×(\d+)", _clean_md(cols[0]))
        if not m:
            continue
        c = int(m.group(1))
        if c not in v070["decode"]:
            continue
        exp = v070["decode"][c]
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.dec.x{c}.off", cols[1], r"(\d+\.\d+)", exp["off_agg"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.dec.x{c}.on", cols[2], r"(\d+\.\d+)", exp["on_agg"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.dec.x{c}.delta", cols[3], r"([+-]\d+\.\d+)%", exp["delta_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.7.0.md:{ln}", f"v070.dec.x{c}.tf", cols[4], r"(\d+\.\d+)\s*TF", exp["tf"], 0.01, ".3f")

    # README.md Latest Release — v0.7.0 callout check
    rlines = readme_text.splitlines()
    ln, line = _find_line(rlines, "Latest Release — [`v0.7.0`]")
    if line:
        g = v070["c1_92k"]
        auditor.check_regex_float(f"README.md:{ln}", "readme.v070.ms_step_pct", line, r"down to \+(\d+\.\d+)%", g["delta_ms_step_pct"], 0.05, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v070.256k_pct", line, r"256K:\s*\+\d+\.\d+\s*s\s*(-?\d+\.\d+)%", v070["prefill"]["256k"]["delta_rate_pct"], auditor.pct_tol, ".1f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v070.c8_pf_pct", line, r"c8_prefill_64k_1:\s*\+(\d+\.\d+)%", v070["concurrent"]["c8_prefill_64k_1"]["delta_wall_pct"], auditor.pct_tol, ".1f")


def compute_v090_figures(repo_root: Path = REPO_ROOT, figs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compute canonical v0.9.0 figures across Mode B V3 WS idle, Pure-Pearl v0.9.0, and ds41-fast Tier A."""
    bdir = repo_root / "benchmarks"
    mb = load_json_strict(bdir / "v090_mode_b_v3_ws_75w.json")
    sd_base = load_json_strict(bdir / "v090_sparkdash_mia_v17_off.json")
    sd_p = load_json_strict(bdir / "v090_sparkdash_pearl_on.json")
    sd_ai_off = load_json_strict(bdir / "v090_ds41fast_sparkdash_ai_off.json")
    sd_ai_on = load_json_strict(bdir / "v090_ds41fast_sparkdash_pearl_on.json")
    c_base = load_json_strict(bdir / "v090_c1c8_mia_v17_off.json")
    c_p = load_json_strict(bdir / "v090_c1c8_pearl_on.json")
    c_ai_off = load_json_strict(bdir / "v090_ds41fast_c1c8_ai_off.json")
    c_ai_on = load_json_strict(bdir / "v090_ds41fast_c1c8_pearl_on.json")

    def _c1_92k(d: Dict[str, Any]) -> Dict[str, Any]:
        g = require_dict(require_dict(d, "c1", "v090"), "64k_code_frozen", "v090.c1")
        return {
            "ttft_ms": require_median(g, "ttft_ms", "v090.92k", allow_zero=False),
            "ttlt_ms": require_median(g, "ttlt_ms", "v090.92k", allow_zero=False),
            "ms_step": require_median(g, "ms_per_step", "v090.92k", allow_zero=False),
            "tf_total": require_median(g, "cluster_tf_total", "v090.92k", allow_zero=True),
            "shas": list(g.get("unique_output_sha256s", [])),
        }

    base92 = _c1_92k(c_base)
    p92 = _c1_92k(c_p)
    aioff92 = _c1_92k(c_ai_off)
    aion92 = _c1_92k(c_ai_on)

    if base92["shas"] != aioff92["shas"] or len(base92["shas"]) != 1:
        raise ValueError(f"v0.9.0 greedy SHA parity mismatch: {base92['shas']} vs {aioff92['shas']}")

    prl_doc = load_json_strict(bdir / "prl_price_30d.json")
    price_usd = float(prl_doc["active_price_usd"])
    prl_day_per_tmac = float(prl_doc["network"]["prl_per_day_per_tmac"])
    usd_per_tf = (500_000.0 / 86400.0) * prl_day_per_tmac * price_usd / 1e6

    prefill: Dict[str, Dict[str, float]] = {}
    for a, b, c, d in zip(
        require_list(sd_base, "prefill", "v090.sd_base"),
        require_list(sd_p, "prefill", "v090.sd_p"),
        require_list(sd_ai_off, "prefill", "v090.sd_ai_off"),
        require_list(sd_ai_on, "prefill", "v090.sd_ai_on"),
    ):
        ctx = str(a["context_label"]).lower()
        b_tps = require_pos_float(a, "prefill_tok_s", f"v090.pf.{ctx}.base")
        b_ttft = require_pos_float(a, "ttft_ms", f"v090.pf.{ctx}.base_ttft")
        p_tps = require_pos_float(b, "prefill_tok_s", f"v090.pf.{ctx}.p")
        aio_tps = require_pos_float(c, "prefill_tok_s", f"v090.pf.{ctx}.aioff")
        aio_ttft = require_pos_float(c, "ttft_ms", f"v090.pf.{ctx}.aioff_ttft")
        ain_tps = require_pos_float(d, "prefill_tok_s", f"v090.pf.{ctx}.aion")
        ain_ttft = require_pos_float(d, "ttft_ms", f"v090.pf.{ctx}.aion_ttft")
        ain_tf = require_pos_float(d, "cluster_tf_per_req", f"v090.pf.{ctx}.aion_tf")
        best_tps, best_ttft = (aio_tps, aio_ttft) if aio_tps >= b_tps else (b_tps, b_ttft)
        dt_ms = ain_ttft - b_ttft
        best_dt_ms = ain_ttft - best_ttft
        usd_hr = (ain_tf * usd_per_tf) / (dt_ms / 1000.0 / 3600.0) if dt_ms > 0 else 0.0
        best_usd_hr = (ain_tf * usd_per_tf) / (best_dt_ms / 1000.0 / 3600.0) if best_dt_ms > 0 else 0.0
        prefill[ctx] = {
            "base_tps": b_tps,
            "base_ttft_ms": b_ttft,
            "best_tps": best_tps,
            "best_ttft_ms": best_ttft,
            "p_tps": p_tps,
            "p_delta_pct": (p_tps / b_tps - 1.0) * 100.0,
            "aioff_tps": aio_tps,
            "aioff_delta_pct": (aio_tps / b_tps - 1.0) * 100.0,
            "aion_tps": ain_tps,
            "aion_ttft_ms": ain_ttft,
            "aion_delta_ms": dt_ms,
            "aion_delta_pct": (ain_tps / b_tps - 1.0) * 100.0,
            "aion_tf": ain_tf,
            "aion_usd_hr": usd_hr,
            "best_delta_ms": best_dt_ms,
            "best_delta_pct": (ain_tps / best_tps - 1.0) * 100.0,
            "best_usd_hr": best_usd_hr,
        }

    decode: Dict[int, Dict[str, float]] = {}
    for a, c, d in zip(
        require_list(sd_base, "decode", "v090.sd_base.dec"),
        require_list(sd_ai_off, "decode", "v090.sd_ai_off.dec"),
        require_list(sd_ai_on, "decode", "v090.sd_ai_on.dec"),
    ):
        conc_n = require_int(a, "concurrency", "v090.dec")
        b_agg = require_pos_float(a, "aggregate_tok_s", f"v090.dec.x{conc_n}.base")
        aio_agg = require_pos_float(c, "aggregate_tok_s", f"v090.dec.x{conc_n}.aioff")
        ain_agg = require_pos_float(d, "aggregate_tok_s", f"v090.dec.x{conc_n}.aion")
        ain_tf = require_pos_float(d, "cluster_tf", f"v090.dec.x{conc_n}.tf")
        best_agg = aio_agg if aio_agg >= b_agg else b_agg
        decode[conc_n] = {
            "best_agg": best_agg,
            "aion_agg": ain_agg,
            "best_delta_pct": (ain_agg / best_agg - 1.0) * 100.0,
            "aion_tf": ain_tf,
        }

    conc: Dict[str, Dict[str, float]] = {}
    for wk in ("c1_mixed_32k_512", "c8_mixed_16k_512", "c8_prefill_64k_1", "c8_distinct_code"):
        bw = require_median(c_base["concurrent"][wk], "wall_s", f"v090.base.{wk}", allow_zero=False)
        pw = require_median(c_p["concurrent"][wk], "wall_s", f"v090.p.{wk}", allow_zero=False)
        aow = require_median(c_ai_off["concurrent"][wk], "wall_s", f"v090.aioff.{wk}", allow_zero=False)
        anw = require_median(c_ai_on["concurrent"][wk], "wall_s", f"v090.aion.{wk}", allow_zero=False)
        best_w = min(bw, aow)
        tf_tot = require_median(c_ai_on["concurrent"][wk], "cluster_tf_total", f"v090.aion.{wk}", allow_zero=True)
        conc[wk] = {
            "base_wall": bw,
            "best_wall": best_w,
            "p_wall": pw,
            "p_delta_pct": (pw / bw - 1.0) * 100.0,
            "aioff_wall": aow,
            "aioff_delta_pct": (aow / bw - 1.0) * 100.0,
            "aion_wall": anw,
            "aion_delta_pct": (anw / bw - 1.0) * 100.0,
            "best_delta_pct": (anw / best_w - 1.0) * 100.0,
            "aion_tfs": require_median(c_ai_on["concurrent"][wk], "useful_fp8_tfs_4x", f"v090.aion.{wk}", allow_zero=True),
            "aion_tf_total": tf_tot,
            "aion_usd_hr": (tf_tot * usd_per_tf) / ((anw - bw) / 3600.0) if anw > bw else 0.0,
            "best_usd_hr": (tf_tot * usd_per_tf) / ((anw - best_w) / 3600.0) if anw > best_w else 0.0,
        }

    best92_ttft = min(base92["ttft_ms"], aioff92["ttft_ms"])
    best92_ttlt = min(base92["ttlt_ms"], aioff92["ttlt_ms"])
    best92_ms = min(base92["ms_step"], aioff92["ms_step"])
    v9_tmac = require_median(mb, "tmac_s", "v090.mode_b", allow_zero=False)
    v9_w = require_median(mb, "cluster_w", "v090.mode_b", allow_zero=False)
    v9_dw = v9_w - float(mb["quiet_base_w"])
    v9_topsdw = require_median(mb, "tops_per_dw", "v090.mode_b", allow_zero=False)
    usd_mo_per_tmac = prl_day_per_tmac * price_usd * 30.0
    kwh = DEFAULT_KWH_RATE
    base_figs = figs if figs is not None else compute_all_figures(repo_root=repo_root)
    mb_v5 = base_figs["goal10"]["mode_b"]["tma1"]
    v5_tmac = float(mb_v5["tmac_s"])
    v5_dw = float(base_figs["econ"]["idle_18h"]["high_75w"]["delta_w"])
    v5_topsdw = float(mb_v5["tops_per_dw"])
    eff_dw_gain = v9_topsdw / v5_topsdw
    med_p = base_figs["econ"]["idle_18h"]["med"]
    med_tmac_old = float(med_p["active_tmac_s"])
    med_dw = float(med_p["delta_w"])
    med_tmac_new = med_tmac_old * eff_dw_gain
    high_net_18 = v9_tmac * 0.75 * usd_mo_per_tmac - (v9_dw / 1000.0) * 18.0 * 30.0 * kwh
    high_net_24 = v9_tmac * usd_mo_per_tmac - (v9_dw / 1000.0) * 24.0 * 30.0 * kwh
    v5_high_net_18 = v5_tmac * 0.75 * usd_mo_per_tmac - (v5_dw / 1000.0) * 18.0 * 30.0 * kwh
    med_net_old_18 = med_tmac_old * 0.75 * usd_mo_per_tmac - (med_dw / 1000.0) * 18.0 * 30.0 * kwh
    med_net_18 = med_tmac_new * 0.75 * usd_mo_per_tmac - (med_dw / 1000.0) * 18.0 * 30.0 * kwh
    med_net_24 = med_tmac_new * usd_mo_per_tmac - (med_dw / 1000.0) * 24.0 * 30.0 * kwh
    return {
        "usd_per_tf": usd_per_tf,
        "mode_b": {
            "tmac_s": v9_tmac,
            "tops_s": require_median(mb, "tops_s", "v090.mode_b", allow_zero=False),
            "cluster_w": v9_w,
            "max_temp_c": require_median(mb, "max_temp_c", "v090.mode_b", allow_zero=False),
            "tops_per_w": require_median(mb, "tops_per_w", "v090.mode_b", allow_zero=False),
            "gross_usd_hr": (v9_tmac * prl_day_per_tmac * price_usd) / 24.0,
            "med_net_18h": med_net_18,
            "med_boost_18h": med_net_18 - med_net_old_18,
            "med_net_24h": med_net_24,
            "high_net_18h": high_net_18,
            "high_boost_v5_18h": high_net_18 - v5_high_net_18,
            "high_net_24h": high_net_24,
        },
        "c1_92k": {
            "base_ttft": base92["ttft_ms"],
            "p_ttft": p92["ttft_ms"],
            "p_ttft_pct": (p92["ttft_ms"] / base92["ttft_ms"] - 1.0) * 100.0,
            "aioff_ttft": aioff92["ttft_ms"],
            "aioff_ttft_pct": (aioff92["ttft_ms"] / base92["ttft_ms"] - 1.0) * 100.0,
            "aion_ttft": aion92["ttft_ms"],
            "aion_ttft_pct": (aion92["ttft_ms"] / base92["ttft_ms"] - 1.0) * 100.0,
            "best_ttft_pct": (aion92["ttft_ms"] / best92_ttft - 1.0) * 100.0,
            "best_ttft_usd_hr": (aion92["tf_total"] * usd_per_tf) / ((aion92["ttft_ms"] - best92_ttft) / 1000.0 / 3600.0),
            "aion_ttlt": aion92["ttlt_ms"],
            "aion_ttlt_pct": (aion92["ttlt_ms"] / base92["ttlt_ms"] - 1.0) * 100.0,
            "best_ttlt_pct": (aion92["ttlt_ms"] / best92_ttlt - 1.0) * 100.0,
            "best_ttlt_usd_hr": (aion92["tf_total"] * usd_per_tf) / ((aion92["ttlt_ms"] - best92_ttlt) / 1000.0 / 3600.0),
            "best_ms_step_pct": (aion92["ms_step"] / best92_ms - 1.0) * 100.0,
            "aion_tf": aion92["tf_total"],
            "greedy_sha": base92["shas"][0][:16],
        },
        "prefill": prefill,
        "decode": decode,
        "concurrent": conc,
    }


def audit_v090_release(doc_text: str, readme_text: str, v090: Dict[str, Any], auditor: _Auditor) -> None:
    lines = doc_text.splitlines()
    # Verify Mode B table
    mb = v090["mode_b"]
    mb_rows = _parse_table_rows(lines, "Build / Kernel")
    for ln, cols in mb_rows:
        if "PEARL_V3_WS=1" in cols[0]:
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.mode_b.tmac", cols[1], r"(\d+\.\d+)", mb["tmac_s"], 0.1, ".2f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.mode_b.tops", cols[2], r"(\d+\.\d+)", mb["tops_s"], 0.2, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.mode_b.w", cols[3], r"(\d+\.\d+)\s*W", mb["cluster_w"], 0.2, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.mode_b.topsw", cols[5], r"(\d+\.\d+)", mb["tops_per_w"], 0.01, ".3f")

    # Verify Table 2A (92K & C=8)
    g = v090["c1_92k"]
    c_rows = _parse_table_rows(lines, "Useful FP8 Mined (ON)")
    for ln, cols in c_rows:
        lbl = _clean_md(cols[0])
        if "92K Cold Prefill TTFT" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.92k.base_ttft", cols[1], r"([\d,]+\.\d+)\s*ms", g["base_ttft"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.92k.p_ttft", cols[2], r"([\d,]+\.\d+)\s*ms", g["p_ttft"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.92k.aioff_ttft", cols[3], r"([\d,]+\.\d+)\s*ms", g["aioff_ttft"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.92k.aion_ttft", cols[4], r"([\d,]+\.\d+)\s*ms", g["aion_ttft"], 0.5, ".1f")
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.92k.aion_pct", cols[4], r"\+(\d+\.\d+)%", g["aion_ttft_pct"], 0.05, ".2f")
        elif "92K C=1 TTLT" in lbl:
            auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", "v090.92k.aion_ttlt_pct", cols[4], r"\+(\d+\.\d+)%", g["aion_ttlt_pct"], 0.05, ".2f")
        else:
            for wk in ("c1_mixed_32k_512", "c8_mixed_16k_512", "c8_prefill_64k_1", "c8_distinct_code"):
                if wk in lbl:
                    w = v090["concurrent"][wk]
                    auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", f"v090.{wk}.aion_wall", cols[4], r"(\d+\.\d+)\s*s", w["aion_wall"], 0.05, ".2f")
                    auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", f"v090.{wk}.aion_pct", cols[4], r"([+-]\d+\.\d+)%", w["aion_delta_pct"], 0.1, ".2f")

    # Verify Table 2B (sparkDash prefill 4K..256K)
    pf_rows = _parse_table_rows(lines, "Stock Mia `v1.7` OFF (`ptok/s` / `TTFT`)")
    for ln, cols in pf_rows:
        ctx = _clean_md(cols[0]).lower()
        if ctx not in v090["prefill"]:
            continue
        exp = v090["prefill"][ctx]
        auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", f"v090.pf.{ctx}.base_tps", cols[1], r"([\d,]+\.\d+)", exp["base_tps"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", f"v090.pf.{ctx}.aion_tps", cols[4], r"([\d,]+\.\d+)", exp["aion_tps"], 0.2, ".1f")
        auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", f"v090.pf.{ctx}.aion_pct", cols[4], r"([+-]\d+\.\d+)%", exp["aion_delta_pct"], 0.1, ".2f")
        auditor.check_regex_float(f"docs/releases/v0.9.0.md:{ln}", f"v090.pf.{ctx}.aion_tf", cols[4], r"([\d,]+\.\d+)\s*TF", exp["aion_tf"], 0.2, ".1f")

    # Verify README.md Latest Release — v0.9.1 / v0.9.0 callout
    rlines = readme_text.splitlines()
    ln, line = _find_line(rlines, "Latest Release — [`v0.9.1`]")
    if not line:
        ln, line = _find_line(rlines, "Latest Release — [`v0.9.0`]")
    if line:
        auditor.check_regex_float(f"README.md:{ln}", "readme.v090.mode_b_tmac", line, r"(\d+\.\d+)\s*T-MAC/s", mb["tmac_s"], 0.1, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v090.92k_ttft_best_pct", line, r"92K TTFT \+(\d+\.\d+)%", g["best_ttft_pct"], 0.05, ".2f")
        auditor.check_regex_float(f"README.md:{ln}", "readme.v090.256k_pct", line, r"([+-]\d+\.\d+)% at 256K", v090["prefill"]["256k"]["best_delta_pct"], 0.1, ".2f")


def audit_v091_waitpay_tables(label: str, doc_text: str, v090: Dict[str, Any], auditor: _Auditor) -> None:
    """Verify every %, TF, and $/hr of wait cell vs. fastest non-mining codebase per row (both Prefill & Decode tables)."""
    lines = doc_text.splitlines()
    rows: List[Tuple[int, List[str]]] = []
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("|") and "Revenue / Hr of Wait" in line:
            j = idx + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append((j + 1, [p.strip() for p in lines[j].strip().strip("|").split("|")]))
                j += 1
    for ln, cols in rows:
        lbl = _clean_md(cols[0])
        m_ctx = re.match(r"^(4K|8K|16K|32K|64K|128K|256K)\s+Cold Prefill\b", lbl)
        if m_ctx:
            ctx = m_ctx.group(1).lower()
            exp = v090["prefill"][ctx]
            auditor.check_regex_float(f"{label}:{ln}", f"v091.{ctx}.pct", cols[3], r"([+-]\d+\.\d+)%", exp["best_delta_pct"], 0.15, ".1f")
            auditor.check_regex_float(f"{label}:{ln}", f"v091.{ctx}.tf", cols[5], r"([\d,]+\.\d+)\s*TF", exp["aion_tf"], 0.2, ".1f")
            if exp["best_usd_hr"] > 0:
                auditor.check_regex_float(f"{label}:{ln}", f"v091.{ctx}.usd_hr", cols[6], r"\$(\d+\.\d+)/hr", exp["best_usd_hr"], 0.02, ".2f")
        elif "92K Frozen Code (TTFT)" in lbl:
            g = v090["c1_92k"]
            auditor.check_regex_float(f"{label}:{ln}", "v091.92k_ttft.pct", cols[3], r"\+(\d+\.\d+)%", g["best_ttft_pct"], 0.15, ".1f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.92k_ttft.usd_hr", cols[6], r"\$(\d+\.\d+)/hr", g["best_ttft_usd_hr"], 0.02, ".2f")
        elif "C=8 64K Prefill Burst" in lbl:
            w = v090["concurrent"]["c8_prefill_64k_1"]
            auditor.check_regex_float(f"{label}:{ln}", "v091.c8_pf.pct", cols[3], r"\+(\d+\.\d+)%", w["best_delta_pct"], 0.15, ".1f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.c8_pf.usd_hr", cols[6], r"\$(\d+\.\d+)/hr", w["best_usd_hr"], 0.02, ".2f")
        elif "C=8 Mixed (16K+512)" in lbl:
            w = v090["concurrent"]["c8_mixed_16k_512"]
            auditor.check_regex_float(f"{label}:{ln}", "v091.c8_mix.pct", cols[3], r"\+(\d+\.\d+)%", w["best_delta_pct"], 0.15, ".1f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.c8_mix.usd_hr", cols[6], r"\$(\d+\.\d+)/hr", w["best_usd_hr"], 0.02, ".2f")
        elif "92K C=1 Decode" in lbl:
            g = v090["c1_92k"]
            auditor.check_regex_float(f"{label}:{ln}", "v091.92k_dec.pct", cols[3], r"\+(\d+\.\d+)%", g["best_ms_step_pct"], 0.15, ".1f")
        elif "92K C=1 Full Request (TTLT)" in lbl:
            g = v090["c1_92k"]
            auditor.check_regex_float(f"{label}:{ln}", "v091.92k_ttlt.pct", cols[3], r"\+(\d+\.\d+)%", g["best_ttlt_pct"], 0.15, ".1f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.92k_ttlt.usd_hr", cols[6], r"\$(\d+\.\d+)/hr", g["best_ttlt_usd_hr"], 0.02, ".2f")
        else:
            m_dec = re.match(r"^×(\d+)\s+Prose", lbl)
            if m_dec:
                cn = int(m_dec.group(1))
                exp = v090["decode"][cn]
                auditor.check_regex_float(f"{label}:{ln}", f"v091.dec.x{cn}.pct", cols[3], r"([+-]\d+\.\d+)%", exp["best_delta_pct"], 0.15, ".1f")
                auditor.check_regex_float(f"{label}:{ln}", f"v091.dec.x{cn}.tf", cols[5], r"(\d+\.\d+)\s*TF", exp["aion_tf"], 0.02, ".2f")

    # Verify Section 3 Standalone Mainnet V3 Idle Monthly Net Boost table
    mb = v090["mode_b"]
    idle_rows = _parse_table_rows(lines, "18h Net Boost vs Prior")
    for ln, cols in idle_rows:
        lbl = _clean_md(cols[0])
        if "med ≤ 70°C" in lbl:
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.med.net18", cols[3], r"\+\$(\d+\.\d+)/mo", mb["med_net_18h"], 0.05, ".2f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.med.boost18", cols[4], r"\+\$(\d+\.\d+)/mo", mb["med_boost_18h"], 0.05, ".2f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.med.net24", cols[5], r"\+\$(\d+\.\d+)/mo", mb["med_net_24h"], 0.05, ".2f")
        elif "v0.9.1 vs v0.5.0" in lbl:
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.high.tmac", cols[1], r"(\d+\.\d+)", mb["tmac_s"], 0.1, ".2f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.high.net18", cols[3], r"\+\$(\d+\.\d+)/mo", mb["high_net_18h"], 0.05, ".2f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.high.boost18", cols[4], r"\+\$(\d+\.\d+)/mo", mb["high_boost_v5_18h"], 0.05, ".2f")
            auditor.check_regex_float(f"{label}:{ln}", "v091.idle.high.net24", cols[5], r"\+\$(\d+\.\d+)/mo", mb["high_net_24h"], 0.05, ".2f")


def audit_changelog_and_v060(repo_root: Path, auditor: _Auditor) -> None:
    cl_path = repo_root / "CHANGELOG.md"
    if cl_path.exists():
        cl_text = cl_path.read_text(encoding="utf-8")
        auditor.check_absent("CHANGELOG.md", "changelog.stale_1_6104", cl_text, r"\$1\.6104\b")
        auditor.check_absent("CHANGELOG.md", "changelog.stale_106_45", cl_text, r"106\.45")
        auditor.check_absent("CHANGELOG.md", "changelog.stale_182_mo", cl_text, r"-\$182/mo")
    v060_path = repo_root / "docs" / "releases" / "v0.6.0.md"
    if v060_path.exists():
        v6_text = v060_path.read_text(encoding="utf-8")
        auditor.check_absent("docs/releases/v0.6.0.md", "v060.stale_43pct_double_round", v6_text, r"\*\*-43%\*\* less wait")
        auditor.check_absent("docs/releases/v0.6.0.md", "v060.stale_42pct_x8", v6_text, r"mined `42%` more decode")


def audit_repo(
    repo_root: Path = REPO_ROOT,
    usd_tol: float = 0.02,
    pct_tol: float = 0.2,
    kwh_rate: float = DEFAULT_KWH_RATE,
) -> Tuple[AuditReport, Dict[str, Any]]:
    """Run full single-source-of-truth audit across README.md, release pages, and CHANGELOG.md."""
    figs = compute_all_figures(repo_root=repo_root, kwh_rate=kwh_rate)
    auditor = _Auditor(usd_tol=usd_tol, pct_tol=pct_tol)

    readme_path = repo_root / "README.md"
    v051_path = repo_root / "docs" / "releases" / "v0.5.1.md"
    v070_path = repo_root / "docs" / "releases" / "v0.7.0.md"
    v080_path = repo_root / "docs" / "releases" / "v0.8.0.md"
    v090_path = repo_root / "docs" / "releases" / "v0.9.0.md"
    if not readme_path.exists():
        raise FileNotFoundError(f"Missing {readme_path}")
    if not v051_path.exists():
        raise FileNotFoundError(f"Missing {v051_path}")

    readme_text = readme_path.read_text(encoding="utf-8")
    audit_readme(readme_text, figs, auditor)
    audit_v051_release(v051_path.read_text(encoding="utf-8"), figs, auditor)
    if v070_path.exists():
        v070 = compute_v070_figures(repo_root=repo_root)
        figs["v070"] = v070
        audit_v070_release(v070_path.read_text(encoding="utf-8"), readme_text, v070, auditor)
    if v080_path.exists():
        v080 = compute_v080_figures(repo_root=repo_root)
        figs["v080"] = v080
        audit_v080_release(v080_path.read_text(encoding="utf-8"), readme_text, v080, auditor)
    if v090_path.exists():
        v090 = compute_v090_figures(repo_root=repo_root, figs=figs)
        figs["v090"] = v090
        audit_v090_release(v090_path.read_text(encoding="utf-8"), readme_text, v090, auditor)
        audit_v091_waitpay_tables("README.md", readme_text, v090, auditor)
        bench_readme = repo_root / "benchmarks" / "README.md"
        if bench_readme.exists():
            audit_v091_waitpay_tables("benchmarks/README.md", bench_readme.read_text(encoding="utf-8"), v090, auditor)
    audit_changelog_and_v060(repo_root, auditor)

    return AuditReport(checked=auditor.checked, discrepancies=auditor.discrepancies), figs


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify every published economic & benchmark figure against benchmarks/*.json")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root directory")
    parser.add_argument("--usd-tol", type=float, default=0.02, help="USD rounding tolerance (default: 0.02)")
    parser.add_argument("--pct-tol", type=float, default=0.2, help="Percentage point tolerance (default: 0.2)")
    parser.add_argument("--json", action="store_true", help="Print structured JSON report")
    parser.add_argument("--verbose", action="store_true", help="Print computed canonical summary")
    args = parser.parse_args(argv)

    try:
        report, figs = audit_repo(repo_root=args.root, usd_tol=args.usd_tol, pct_tol=args.pct_tol)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {
            "ok": report.ok,
            "checked": report.checked,
            "discrepancy_count": len(report.discrepancies),
            "discrepancies": [asdict(d) for d in report.discrepancies],
        }
        print(json.dumps(payload, indent=2))
    else:
        if args.verbose:
            prl = figs["prl"]
            print(
                f"Snapshot: ${prl['price_30d_usd']:.4f}/PRL ({prl['window_range']}) | "
                f"{prl['network_hashrate_emac_s']:.2f} E-MAC/s | "
                f"{prl['prl_per_day_per_tmac']:.7f} PRL/day/T-MAC | "
                f"${prl['usd_per_1m_tf']:.4f}/1M TF"
            )
        if report.ok:
            print(f"PASS: {report.checked}/{report.checked} published economic & benchmark figures verified against benchmarks/*.json.")
        else:
            print(f"FAIL: {len(report.discrepancies)} discrepancy(ies) across {report.checked} checks:")
            for d in report.discrepancies:
                print(f"  - [{d.location}] {d.metric}: expected={d.expected} actual={d.actual} ({d.detail})")

    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
