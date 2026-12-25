#!/usr/bin/env python3
"""v0.10.0 Blockbuster Overhead Projection Formula & Dense Open-Source Model Economics.

Part 1 — v0.10.0 Engineering Projection Formula (anchored to live v0.9.2 JSONs):
  Loads exact measured same-engine v0.9.2 OFF/ON benchmarks from `benchmarks/` and
  `benchmarks/dgx_6day_traffic_profile.json`, then applies an explicit, auditable
  component-level savings model (Pillar 1 systems/scheduling, Pillar 2 lossless
  sm_121a kernels, Pillar 3 free-TF shadow + Engram ewkv, and Idle L2/NOWRITE_A)
  to project v0.10.0 overhead, mined TF, $/hr of wait, real 6-day weighted overhead,
  and 4x exclusive V4/V3 idle throughput.

Part 2 — Dense Open-Source Model Economics at Current Live OpenRouter Prices:
  Imports exact hardware profiles, protocol emissions ($0.0819/1M TF today and
  $0.173/1M TF B200 Capex Ceiling), 0.768x duplex energy advantage, and duplex/hybrid
  formulas from the local `pearl_economics` repository (`/home/jeremiah/code/pearl_economics`),
  fetches CURRENT live OpenRouter `/endpoints` prices (median & cheapest active paid
  provider) for all major dense open-source models, and compares:
    - v0.9.2 measured Base overhead vs v0.10.0 projected lossless overhead
    - 100% Sold-Out Pure Duplex vs 70% Busy Hybrid (30% Idle)
    - Balanced 8k/1k, Disaggregated Prefill, and Coding Agent workloads
    - Live OpenRouter Median vs Cheapest Provider pricing
    - Today ($0.0819/1M TF) vs General-Equilibrium Capex Ceiling ($0.173/1M TF)

Usage:
  python3 scripts/project_v010_and_dense_economics.py
  python3 scripts/project_v010_and_dense_economics.py --gpu h200_sxm
  python3 scripts/project_v010_and_dense_economics.py --offline --json-out /tmp/v010_proj.json
  python3 scripts/project_v010_and_dense_economics.py --usd-per-1m-tf 0.173
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Optional
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
DEFAULT_ECON_REPO = Path("/home/jeremiah/code/pearl_economics")


# =============================================================================
# PART 1: v0.10.0 ENGINEERING PROJECTION FORMULA (ANCHORED TO v0.9.2)
# =============================================================================

@dataclass(frozen=True)
class V010ProjectionFormula:
    """Explicit, auditable component-level delta model for v0.10.0 vs v0.9.2.

    Every delta is grounded in measured microbenchmarks or forensic cycle/log audits
    documented in docs/plans/v0.10.0-blockbuster-roadmap.md (100% lossless baseline,
    with optional Tiled INT8 peel toggle).
    """
    # --- 92K Frozen Code TTFT (+318 ms in v0.9.2) ---
    # Pillar 1: 91.4% A-prep hiding (-48.5 ms), delete cudaMemcpyAsync + NOWRITE 10MiB (-4.5 ms), tail_bm64 (-5.0 ms)
    p1_92k_ms: tuple[float, float, float] = (48.0, 58.0, 68.0)         # (conservative, central, optimistic)
    # Pillar 2 lossless: J3 zero-sync 3-deep 2x2_tma (-25 ms) + J1 fold/BLAKE3-in-peel (-8 ms)
    #                    + Persistent 2x2_tma (-22 ms) + wo_b sum4 prefetch (-28 ms)
    #                    + 2.5x L2-resident K=1280/2048/5120 prep (-45 ms)
    p2_lossless_92k_ms: tuple[float, float, float] = (105.0, 128.0, 152.0)
    # Pillar 2 optional: Tiled INT8 peel (-12..-18 ms on 92K after Persistent unmasks it)
    p2_int8_peel_92k_ms: tuple[float, float, float] = (10.0, 14.0, 18.0)
    # Pillar 3: sh13(C1) shadow (+43.8 TF @ ~0 ms) + sh13(C0) (+43.8 TF @ ~0 ms) + Engram ewkv (+58.34 TF @ ~18 ms)
    p3_sh13_c0c1_tf: float = 87.54
    p3_sh13_overhead_ms: float = 4.0
    p3_engram_ewkv_tf: float = 58.34
    p3_engram_overhead_ms: float = 18.0

    # --- Short-prompt cold prefill (4K / 8K / 16K / 32K / 64K) retention factors (v0.10.0_dt / v0.9.2_dt) ---
    # 4K/8K benefit heavily from tail_bm64 fix + L2-resident prep + A-prep hiding
    # 32K/64K follow the 92K retention ratio
    cold_prefill_retention: dict[int, tuple[float, float, float]] = dataclasses.field(
        default_factory=lambda: {
            4096:  (0.42, 0.35, 0.30),  # (conservative, central, optimistic) fraction of v0.9.2 delta remaining
            8192:  (0.44, 0.37, 0.32),
            16384: (0.48, 0.40, 0.34),
            32768: (0.48, 0.38, 0.30),
            65536: (0.45, 0.36, 0.28),
        }
    )

    # --- C=8 64K Burst (+3.69 s in v0.9.2): Zero-Stall B-rotation (-1.15 s) + 8x per-req Pillar 1+2 savings ---
    c8_64k_b_rotation_saved_s: tuple[float, float, float] = (1.00, 1.15, 1.33)
    c8_64k_kernel_retention: tuple[float, float, float] = (0.48, 0.38, 0.30)  # applied to non-rotation residual

    # --- C=8 Mixed 16K+512 (+3.18 s in v0.9.2): M=512 woven fix + M=128 ksplit/BM16 prep (-0.75 s) + Pillar 1+2 ---
    c8_mixed_saved_s: tuple[float, float, float] = (1.65, 2.05, 2.40)

    # --- 4x Exclusive Idle Throughput ---
    # V4 idle: evict_first B' + L2_256B + GROUP_N=4 + NOWRITE_IDLE_A
    v4_idle_gain_mult: tuple[float, float, float] = (1.090, 1.110, 1.125)
    # V3 Mainnet 75W idle: evict_first B' + NOWRITE_IDLE_A (+ optional V/f tuning)
    v3_idle_75w_base_tmac_s: float = 289.59
    v3_idle_gain_mult: tuple[float, float, float] = (1.030, 1.055, 1.088)

    # --- Scaling factor from v0.9.2 Base Dense FP8 prefill overhead to v0.10.0 Lossless on Hopper/Blackwell ---
    # Conservative: dense FP8 has a smaller A-prep share than sparse MoE, so kernel+scheduling cuts
    # dense prefill overhead by ~55% central (0.45x remaining; 0.35x optimistic, 0.55x conservative).
    dense_dc_prefill_retention: tuple[float, float, float] = (0.55, 0.45, 0.35)


def load_v092_baselines() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    sd_off = json.loads((BENCH_DIR / "v092_ds41fast_sparkdash_ai_off.json").read_text())
    sd_on = json.loads((BENCH_DIR / "v092_ds41fast_sparkdash_pearl_on.json").read_text())
    c_off = json.loads((BENCH_DIR / "v092_ds41fast_c1c8_ai_off.json").read_text())
    c_on = json.loads((BENCH_DIR / "v092_ds41fast_c1c8_pearl_on.json").read_text())
    prof = json.loads((BENCH_DIR / "dgx_6day_traffic_profile.json").read_text())
    return sd_off, sd_on, c_off, c_on, prof


def fmt_wait_pay(tf: float, extra_s: float, usd_per_tf: float) -> str:
    if tf <= 0 or extra_s <= 0:
        return "—"
    return f"${(tf * usd_per_tf) / (extra_s / 3600.0):.2f}/hr"


def compute_v010_projection(
    formula: V010ProjectionFormula,
    include_int8_peel: bool = False,
    include_p3_extra_tf: bool = True,
    v4_idle_base_tfs: float = 702.3,
) -> dict[str, Any]:
    sd_off, sd_on, c_off, c_on, prof = load_v092_baselines()
    usd_per_1m_tf = float(prof["usd_per_1m_tf"])
    usd_per_tf = usd_per_1m_tf / 1e6

    # 6-day traffic profile totals
    days = prof["days"]
    pt = sum(d["input_tokens"] for d in days)
    ct = sum(d["cached_tokens"] for d in days)
    unc = pt - ct
    out = sum(d["output_tokens"] for d in days)
    t_dec = sum(d["output_tokens"] / d["avg_decode_tok_s"] for d in days)
    t_pf = unc / float(prof["assumed_mined_prefill_tok_s"])
    t_tot = t_pf + t_dec
    w_pf = t_pf / t_tot
    ge_share = float(prof["uncached_tokens_ge256_share"])

    # 92K Frozen Code baseline
    a92 = c_off["c1"]["64k_code_frozen"]
    b92 = c_on["c1"]["64k_code_frozen"]
    ttft_off_ms = float(a92["ttft_ms"]["median"])
    ttft_on_ms = float(b92["ttft_ms"]["median"])
    dt92_v092_ms = ttft_on_ms - ttft_off_ms
    tf92_v092 = float(b92["cluster_tf_prefill"]["median"])

    p3_tf_add = (formula.p3_sh13_c0c1_tf + formula.p3_engram_ewkv_tf) if include_p3_extra_tf else 0.0
    p3_ms_add = (formula.p3_sh13_overhead_ms + formula.p3_engram_overhead_ms) if include_p3_extra_tf else 0.0
    tf92_v010 = tf92_v092 + p3_tf_add
    tf_lift_mult = tf92_v010 / tf92_v092

    # Compute (conservative, central, optimistic) residual ms for 92K
    dt92_v010_band = []
    for idx in range(3):
        saved = formula.p1_92k_ms[idx] + formula.p2_lossless_92k_ms[idx]
        if include_int8_peel:
            saved += formula.p2_int8_peel_92k_ms[idx]
        # Floor residual at 1.0% of OFF TTFT (pure irreducible hardware tax)
        resid_core = max(dt92_v092_ms - saved, ttft_off_ms * 0.0085)
        dt92_v010_band.append(resid_core + p3_ms_add)
    # Note: idx 0 = conservative (highest remaining), idx 1 = central, idx 2 = optimistic (lowest remaining)
    dt92_hi, dt92_mid, dt92_lo = dt92_v010_band[0], dt92_v010_band[1], dt92_v010_band[2]

    rows: list[dict[str, Any]] = []
    pf_ov_v092_list: list[float] = []
    pf_ov_v010_lo_list: list[float] = []
    pf_ov_v010_mid_list: list[float] = []
    pf_ov_v010_hi_list: list[float] = []

    for sz in (4096, 8192, 16384, 32768, 65536):
        a = next(x for x in sd_off["prefill"] if x["target_tokens"] == sz)
        b = next(x for x in sd_on["prefill"] if x["target_tokens"] == sz)
        off_ms = float(a["ttft_ms"])
        on_ms = float(b["ttft_ms"])
        dt_old = on_ms - off_ms
        tf_old = float(b["cluster_tf_per_req"])
        ret_hi, ret_mid, ret_lo = formula.cold_prefill_retention[sz]
        # Add proportional Engram/sh13 latency if enabled
        p3_scale = (sz / 92736.0) * p3_ms_add
        dt_lo = max(dt_old * ret_lo, off_ms * 0.010) + p3_scale
        dt_mid = max(dt_old * ret_mid, off_ms * 0.012) + p3_scale
        dt_hi = max(dt_old * ret_hi, off_ms * 0.015) + p3_scale
        tf_new = tf_old * tf_lift_mult

        if sz >= 16384:
            pf_ov_v092_list.append(dt_old / off_ms)
            pf_ov_v010_lo_list.append(dt_lo / off_ms)
            pf_ov_v010_mid_list.append(dt_mid / off_ms)
            pf_ov_v010_hi_list.append(dt_hi / off_ms)

        rows.append({
            "workload": f"{sz // 1024}K Cold Prefill",
            "off_s": off_ms / 1000.0,
            "v092_ov_pct": dt_old / off_ms * 100.0,
            "v092_dt_s": dt_old / 1000.0,
            "v092_tf": tf_old,
            "v010_ov_lo_pct": dt_lo / off_ms * 100.0,
            "v010_ov_mid_pct": dt_mid / off_ms * 100.0,
            "v010_ov_hi_pct": dt_hi / off_ms * 100.0,
            "v010_dt_mid_s": dt_mid / 1000.0,
            "v010_tf": tf_new,
            "v092_wait_pay": fmt_wait_pay(tf_old, dt_old / 1000.0, usd_per_tf),
            "v010_wait_pay_mid": fmt_wait_pay(tf_new, dt_mid / 1000.0, usd_per_tf),
        })

    # Add 92K Frozen Code TTFT
    pf_ov_v092_list.append(dt92_v092_ms / ttft_off_ms)
    pf_ov_v010_lo_list.append(dt92_lo / ttft_off_ms)
    pf_ov_v010_mid_list.append(dt92_mid / ttft_off_ms)
    pf_ov_v010_hi_list.append(dt92_hi / ttft_off_ms)
    rows.append({
        "workload": "92K Frozen Code TTFT",
        "off_s": ttft_off_ms / 1000.0,
        "v092_ov_pct": dt92_v092_ms / ttft_off_ms * 100.0,
        "v092_dt_s": dt92_v092_ms / 1000.0,
        "v092_tf": tf92_v092,
        "v010_ov_lo_pct": dt92_lo / ttft_off_ms * 100.0,
        "v010_ov_mid_pct": dt92_mid / ttft_off_ms * 100.0,
        "v010_ov_hi_pct": dt92_hi / ttft_off_ms * 100.0,
        "v010_dt_mid_s": dt92_mid / 1000.0,
        "v010_tf": tf92_v010,
        "v092_wait_pay": fmt_wait_pay(tf92_v092, dt92_v092_ms / 1000.0, usd_per_tf),
        "v010_wait_pay_mid": fmt_wait_pay(tf92_v010, dt92_mid / 1000.0, usd_per_tf),
    })

    # C=8 64K Burst
    a64 = c_off["concurrent"]["c8_prefill_64k_1"]
    b64 = c_on["concurrent"]["c8_prefill_64k_1"]
    wa64, wb64 = float(a64["wall_s"]["median"]), float(b64["wall_s"]["median"])
    dt64_old = wb64 - wa64
    tf64_old = float(b64["cluster_tf_total"]["median"])
    tf64_new = tf64_old * tf_lift_mult
    dt64_band = []
    for idx in range(3):
        non_rot = max(dt64_old - formula.c8_64k_b_rotation_saved_s[idx], 0.0)
        resid = non_rot * formula.c8_64k_kernel_retention[idx] + 8.0 * (p3_ms_add / 1000.0)
        dt64_band.append(max(resid, wa64 * 0.012))
    rows.append({
        "workload": "C=8 64K Burst (8x92K)",
        "off_s": wa64,
        "v092_ov_pct": dt64_old / wa64 * 100.0,
        "v092_dt_s": dt64_old,
        "v092_tf": tf64_old,
        "v010_ov_lo_pct": dt64_band[2] / wa64 * 100.0,
        "v010_ov_mid_pct": dt64_band[1] / wa64 * 100.0,
        "v010_ov_hi_pct": dt64_band[0] / wa64 * 100.0,
        "v010_dt_mid_s": dt64_band[1],
        "v010_tf": tf64_new,
        "v092_wait_pay": fmt_wait_pay(tf64_old, dt64_old, usd_per_tf),
        "v010_wait_pay_mid": fmt_wait_pay(tf64_new, dt64_band[1], usd_per_tf),
    })

    # C=8 Mixed (16K+512)
    am = c_off["concurrent"]["c8_mixed_16k_512"]
    bm = c_on["concurrent"]["c8_mixed_16k_512"]
    wam, wbm = float(am["wall_s"]["median"]), float(bm["wall_s"]["median"])
    dtm_old = wbm - wam
    tfm_old = float(bm["cluster_tf_total"]["median"])
    tfm_new = tfm_old * tf_lift_mult
    dtm_hi = max(dtm_old - formula.c8_mixed_saved_s[0], wam * 0.009)
    dtm_mid = max(dtm_old - formula.c8_mixed_saved_s[1], wam * 0.009)
    dtm_lo = max(dtm_old - formula.c8_mixed_saved_s[2], wam * 0.009)
    rows.append({
        "workload": "C=8 Mixed (16K+512)",
        "off_s": wam,
        "v092_ov_pct": dtm_old / wam * 100.0,
        "v092_dt_s": dtm_old,
        "v092_tf": tfm_old,
        "v010_ov_lo_pct": dtm_lo / wam * 100.0,
        "v010_ov_mid_pct": dtm_mid / wam * 100.0,
        "v010_ov_hi_pct": dtm_hi / wam * 100.0,
        "v010_dt_mid_s": dtm_mid,
        "v010_tf": tfm_new,
        "v092_wait_pay": fmt_wait_pay(tfm_old, dtm_old, usd_per_tf),
        "v010_wait_pay_mid": fmt_wait_pay(tfm_new, dtm_mid, usd_per_tf),
    })

    # Real 6-Day Production Weighted (Prefill-Only, PEARL_DECODE_MINE=0)
    avg_pf_old = sum(pf_ov_v092_list) / len(pf_ov_v092_list)
    avg_pf_lo = sum(pf_ov_v010_lo_list) / len(pf_ov_v010_lo_list)
    avg_pf_mid = sum(pf_ov_v010_mid_list) / len(pf_ov_v010_mid_list)
    avg_pf_hi = sum(pf_ov_v010_hi_list) / len(pf_ov_v010_hi_list)

    wait6_old_s = t_pf * avg_pf_old * ge_share
    wait6_lo_s = t_pf * avg_pf_lo * ge_share
    wait6_mid_s = t_pf * avg_pf_mid * ge_share
    wait6_hi_s = t_pf * avg_pf_hi * ge_share

    tf6_old = unc * (tf92_v092 / 92736.0) * ge_share
    tf6_new = unc * (tf92_v010 / 92736.0) * ge_share

    six_day = {
        "active_gpu_hrs": t_tot / 3600.0,
        "w_pf_pct": w_pf * 100.0,
        "v092_total_ov_pct": wait6_old_s / t_tot * 100.0,
        "v092_extra_min": wait6_old_s / 60.0,
        "v092_tf": tf6_old,
        "v092_wait_pay": fmt_wait_pay(tf6_old, wait6_old_s, usd_per_tf),
        "v010_total_ov_lo_pct": wait6_lo_s / t_tot * 100.0,
        "v010_total_ov_mid_pct": wait6_mid_s / t_tot * 100.0,
        "v010_total_ov_hi_pct": wait6_hi_s / t_tot * 100.0,
        "v010_extra_min_mid": wait6_mid_s / 60.0,
        "v010_tf": tf6_new,
        "v010_wait_pay_mid": fmt_wait_pay(tf6_new, wait6_mid_s, usd_per_tf),
    }

    idle = {
        "v4_v092_tfs": v4_idle_base_tfs,
        "v4_v010_lo_tfs": v4_idle_base_tfs * formula.v4_idle_gain_mult[0],
        "v4_v010_mid_tfs": v4_idle_base_tfs * formula.v4_idle_gain_mult[1],
        "v4_v010_hi_tfs": v4_idle_base_tfs * formula.v4_idle_gain_mult[2],
        "v3_v092_tmac_s": formula.v3_idle_75w_base_tmac_s,
        "v3_v010_lo_tmac_s": formula.v3_idle_75w_base_tmac_s * formula.v3_idle_gain_mult[0],
        "v3_v010_mid_tmac_s": formula.v3_idle_75w_base_tmac_s * formula.v3_idle_gain_mult[1],
        "v3_v010_hi_tmac_s": formula.v3_idle_75w_base_tmac_s * formula.v3_idle_gain_mult[2],
    }

    return {
        "usd_per_1m_tf": usd_per_1m_tf,
        "prl_price_usd": float(prof["prl_30d_avg_usd"]),
        "include_int8_peel": include_int8_peel,
        "include_p3_extra_tf": include_p3_extra_tf,
        "tf_lift_pct": (tf_lift_mult - 1.0) * 100.0,
        "rows": rows,
        "six_day": six_day,
        "idle": idle,
    }


# =============================================================================
# PART 2: PEARL_ECONOMICS ENGINE + LIVE OPENROUTER DENSE MODEL ECONOMICS
# =============================================================================

@dataclass
class GpuSpec:
    id: str
    name: str
    arch: str          # "Blackwell" | "Hopper"
    gpu_class: str     # "datacenter" | "desktop_cluster"
    dense_fp8_tflops_peak: float
    tdp_w: float
    quiet_idle_w: float
    standalone_v4_fp8_tmac_s: float
    typical_pue: float
    host_power_overhead: float
    typical_kwh_usd: float

    @property
    def standalone_v4_fp8_tfs(self) -> float:
        return self.standalone_v4_fp8_tmac_s * 2.0

    def idle_j_per_tf_facility(self) -> float:
        delta_w = max(self.tdp_w - self.quiet_idle_w, 0.0)
        inc_kw = delta_w * self.typical_pue * (1.0 + 0.35 * self.host_power_overhead) / 1000.0
        return (inc_kw * 1000.0) / self.standalone_v4_fp8_tfs

    def duplex_j_per_tf_facility(self, duplex_energy_ratio: float) -> float:
        return self.idle_j_per_tf_facility() * duplex_energy_ratio


@dataclass
class DenseModelSpec:
    id: str
    name: str
    openrouter_slug: Optional[str]
    params_b: float
    fp8_mineable_frac: float
    h200_tok_s_8k1k: float
    h200_code_out_tok_s: float
    b200_speedup_vs_h200: float
    mfu_h200: float
    mfu_b200: float
    throughput_source: str
    # Fallback OpenRouter pricing ($/1M tok) if --offline or delisted
    fallback_med_in: float
    fallback_med_out: float
    fallback_cache: float
    fallback_min_in: float
    fallback_min_out: float
    fallback_min_provider: str


# Anchored to pearl_economics/src/duplex_economics.rs (Llama 3.3 70B & Qwen3.8-27B measured H200
# throughput satisfy tok_s_8k1k * params_b ≈ 135,714 tok/s*B; coding output scales identically).
DENSE_MODEL_CATALOG: list[DenseModelSpec] = [
    DenseModelSpec(
        id="llama-3.3-70b",
        name="Llama 3.3 70B Instruct",
        openrouter_slug="meta-llama/llama-3.3-70b-instruct",
        params_b=70.6,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=1922.3,
        h200_code_out_tok_s=93.7,
        b200_speedup_vs_h200=2.05,
        mfu_h200=0.56,
        mfu_b200=0.52,
        throughput_source="InferenceX measured (pearl_economics)",
        fallback_med_in=0.293,
        fallback_med_out=0.710,
        fallback_cache=0.2025,
        fallback_min_in=0.100,
        fallback_min_out=0.320,
        fallback_min_provider="DeepInfra",
    ),
    DenseModelSpec(
        id="qwen3.8-27b",
        name="Qwen3.8-27B",
        openrouter_slug="qwen/qwen3.8-27b",
        params_b=27.8,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=4882.0,
        h200_code_out_tok_s=336.8,
        b200_speedup_vs_h200=2.00,
        mfu_h200=0.55,
        mfu_b200=0.50,
        throughput_source="pearl_economics anchor",
        fallback_med_in=0.200,
        fallback_med_out=1.950,
        fallback_cache=0.0475,
        fallback_min_in=0.040,
        fallback_min_out=1.350,
        fallback_min_provider="Near AI",
    ),
    DenseModelSpec(
        id="gemma-4-31b-it",
        name="Gemma 4 31B IT",
        openrouter_slug="google/gemma-4-31b-it",
        params_b=31.0,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=round(135714.0 / 31.0, 1),
        h200_code_out_tok_s=round(7900.0 / 31.0, 1),
        b200_speedup_vs_h200=2.00,
        mfu_h200=0.55,
        mfu_b200=0.50,
        throughput_source="param-scaled from Llama-70B/Qwen-27B",
        fallback_med_in=0.140,
        fallback_med_out=0.355,
        fallback_cache=0.0925,
        fallback_min_in=0.069,
        fallback_min_out=0.115,
        fallback_min_provider="PrimeIntellect",
    ),
    DenseModelSpec(
        id="qwen3-32b",
        name="Qwen3-32B",
        openrouter_slug="qwen/qwen3-32b",
        params_b=32.8,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=round(135714.0 / 32.8, 1),
        h200_code_out_tok_s=round(7900.0 / 32.8, 1),
        b200_speedup_vs_h200=2.00,
        mfu_h200=0.55,
        mfu_b200=0.50,
        throughput_source="param-scaled from Llama-70B/Qwen-27B",
        fallback_med_in=0.120,
        fallback_med_out=0.400,
        fallback_cache=0.0900,
        fallback_min_in=0.064,
        fallback_min_out=0.224,
        fallback_min_provider="DeepInfra",
    ),
    DenseModelSpec(
        id="gemma-3-27b-it",
        name="Gemma 3 27B IT",
        openrouter_slug="google/gemma-3-27b-it",
        params_b=27.4,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=round(135714.0 / 27.4, 1),
        h200_code_out_tok_s=round(7900.0 / 27.4, 1),
        b200_speedup_vs_h200=2.00,
        mfu_h200=0.55,
        mfu_b200=0.50,
        throughput_source="param-scaled from Llama-70B/Qwen-27B",
        fallback_med_in=0.080,
        fallback_med_out=0.200,
        fallback_cache=0.0400,
        fallback_min_in=0.064,
        fallback_min_out=0.128,
        fallback_min_provider="DeepInfra",
    ),
    DenseModelSpec(
        id="qwen3.5-27b",
        name="Qwen3.5-27B",
        openrouter_slug="qwen/qwen3.5-27b",
        params_b=27.0,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=round(135714.0 / 27.0, 1),
        h200_code_out_tok_s=round(7900.0 / 27.0, 1),
        b200_speedup_vs_h200=2.00,
        mfu_h200=0.55,
        mfu_b200=0.50,
        throughput_source="param-scaled from Llama-70B/Qwen-27B",
        fallback_med_in=0.237,
        fallback_med_out=2.040,
        fallback_cache=0.0475,
        fallback_min_in=0.195,
        fallback_min_out=1.560,
        fallback_min_provider="Alibaba",
    ),
    DenseModelSpec(
        id="mistral-small-3.2-24b",
        name="Mistral Small 3.2 24B",
        openrouter_slug="mistralai/mistral-small-3.2-24b-instruct",
        params_b=24.0,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=round(135714.0 / 24.0, 1),
        h200_code_out_tok_s=round(7900.0 / 24.0, 1),
        b200_speedup_vs_h200=2.00,
        mfu_h200=0.54,
        mfu_b200=0.49,
        throughput_source="param-scaled from Llama-70B/Qwen-27B",
        fallback_med_in=0.082,
        fallback_med_out=0.250,
        fallback_cache=0.041,
        fallback_min_in=0.060,
        fallback_min_out=0.160,
        fallback_min_provider="DeepInfra",
    ),
    DenseModelSpec(
        id="qwen-2.5-72b",
        name="Qwen 2.5 72B Instruct",
        openrouter_slug="qwen/qwen-2.5-72b-instruct",
        params_b=72.7,
        fp8_mineable_frac=0.90,
        h200_tok_s_8k1k=round(135714.0 / 72.7, 1),
        h200_code_out_tok_s=round(6615.0 / 72.7, 1),
        b200_speedup_vs_h200=2.05,
        mfu_h200=0.56,
        mfu_b200=0.52,
        throughput_source="param-scaled from Llama-70B",
        fallback_med_in=0.324,
        fallback_med_out=0.360,
        fallback_cache=0.162,
        fallback_min_in=0.288,
        fallback_min_out=0.320,
        fallback_min_provider="DeepInfra",
    ),
    DenseModelSpec(
        id="llama-3.1-8b",
        name="Llama 3.1 8B Instruct",
        openrouter_slug="meta-llama/llama-3.1-8b-instruct",
        params_b=8.0,
        fp8_mineable_frac=0.88,
        h200_tok_s_8k1k=round(135714.0 / 8.0, 1),
        h200_code_out_tok_s=round(7600.0 / 8.0, 1),
        b200_speedup_vs_h200=1.85,
        mfu_h200=0.48,
        mfu_b200=0.44,
        throughput_source="param-scaled (batch-saturated 8B)",
        fallback_med_in=0.135,
        fallback_med_out=0.150,
        fallback_cache=0.1225,
        fallback_min_in=0.020,
        fallback_min_out=0.040,
        fallback_min_provider="DeepInfra",
    ),
    DenseModelSpec(
        id="llama-3.1-405b",
        name="Llama 3.1 405B Instruct",
        openrouter_slug=None,  # Not currently listed on live OpenRouter /endpoints; use pearl_economics snapshot
        params_b=405.0,
        fp8_mineable_frac=0.91,
        h200_tok_s_8k1k=335.0,
        h200_code_out_tok_s=16.5,
        b200_speedup_vs_h200=2.10,
        mfu_h200=0.58,
        mfu_b200=0.54,
        throughput_source="pearl_economics ultra-dense ref",
        fallback_med_in=2.500,
        fallback_med_out=10.000,
        fallback_cache=0.600,
        fallback_min_in=1.200,
        fallback_min_out=3.500,
        fallback_min_provider="pearl_economics ref",
    ),
]


def load_pearl_economics_context(econ_repo: Path) -> dict[str, Any]:
    """Load exact anchor numbers & GPU specs directly from local pearl_economics repo."""
    emissions = json.loads((econ_repo / "data/research/pearl_protocol_emissions.json").read_text())
    fp8 = json.loads((econ_repo / "data/research/fp8dgx4_overhead_benchmarks.json").read_text())
    out_models = json.loads((econ_repo / "outputs/open_model_benchmarks.json").read_text())

    snap = emissions["live_network_anchor_2026_12_23"]
    dup_ratio = round(float(fp8["energy_crossover_2x2_factorial"]["duplex_vs_idle_ratio"]), 3)

    # Exact GPU profiles matching pearl_economics/src/hardware.rs
    gpus = {
        "b200_sxm": GpuSpec(
            id="b200_sxm",
            name="NVIDIA B200 SXM (192GB HBM3e)",
            arch="Blackwell",
            gpu_class="datacenter",
            dense_fp8_tflops_peak=4500.0,
            tdp_w=1000.0,
            quiet_idle_w=120.0,
            standalone_v4_fp8_tmac_s=1650.0,
            typical_pue=1.15,
            host_power_overhead=0.15,
            typical_kwh_usd=0.06,
        ),
        "h200_sxm": GpuSpec(
            id="h200_sxm",
            name="NVIDIA H200 SXM (141GB HBM3e)",
            arch="Hopper",
            gpu_class="datacenter",
            dense_fp8_tflops_peak=1979.0,
            tdp_w=700.0,
            quiet_idle_w=85.0,
            standalone_v4_fp8_tmac_s=780.0,
            typical_pue=1.20,
            host_power_overhead=0.15,
            typical_kwh_usd=0.06,
        ),
    }
    return {
        "usd_per_1m_tf_today": float(snap["usd_per_1m_tf"]),
        "capex_ceiling_usd_per_1m_tf": float(out_models["capex_ceiling_usd_per_1m_tf"]),
        "prl_price_30d_usd": float(snap["prl_price_30d_avg_usd"]),
        "network_hashrate_emac_s": float(snap["network_hashrate_emac_s"]),
        "duplex_energy_ratio": dup_ratio,
        "gpus": gpus,
    }


def fetch_live_openrouter_pricing(model: DenseModelSpec, offline: bool) -> dict[str, Any]:
    """Fetch live OpenRouter endpoint prices (median & cheapest paid provider)."""
    fallback = {
        "source": "fallback/snapshot",
        "n_providers": 0,
        "med_in": model.fallback_med_in,
        "med_out": model.fallback_med_out,
        "med_cache": model.fallback_cache,
        "min_in": model.fallback_min_in,
        "min_out": model.fallback_min_out,
        "min_cache": min(model.fallback_cache, model.fallback_min_in * 0.5),
        "min_provider": model.fallback_min_provider,
    }
    if offline or not model.openrouter_slug:
        return fallback

    url = f"https://openrouter.ai/api/v1/models/{model.openrouter_slug}/endpoints"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "pearl-dgx-econ/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            obj = json.loads(r.read().decode())
        eps = obj.get("data", {}).get("endpoints", [])
        paid = []
        for e in eps:
            # Skip explicitly down endpoints (status < 0)
            if e.get("status", 0) is not None and int(e.get("status", 0)) < 0:
                continue
            p = e.get("pricing", {})
            pin = float(p.get("prompt", 0) or 0) * 1e6
            pout = float(p.get("completion", 0) or 0) * 1e6
            pc_raw = p.get("input_cache_read")
            pc = float(pc_raw) * 1e6 if pc_raw is not None else None
            if pin > 0 or pout > 0:
                paid.append((e.get("provider_name", "?"), pin, pout, pc))
        if not paid:
            return fallback
        ins = [x[1] for x in paid]
        outs = [x[2] for x in paid]
        caches = [x[3] for x in paid if x[3] is not None]
        cheapest = min(paid, key=lambda x: (8.0 * x[1] + x[2]) / 9.0)
        med_in = statistics.median(ins)
        med_out = statistics.median(outs)
        med_cache = statistics.median(caches) if caches else min(model.fallback_cache, 0.5 * med_in)
        min_cache = cheapest[3] if cheapest[3] is not None else min(med_cache, 0.5 * cheapest[1])
        return {
            "source": "live_openrouter",
            "n_providers": len(paid),
            "med_in": med_in,
            "med_out": med_out,
            "med_cache": med_cache,
            "min_in": cheapest[1],
            "min_out": cheapest[2],
            "min_cache": min_cache,
            "min_provider": cheapest[0],
        }
    except Exception:
        return fallback


def scale_prefill_overhead(
    fp8_mineable_share: float,
    gpu: GpuSpec,
    regime: str,
    formula: V010ProjectionFormula,
) -> float:
    """Exact pearl_economics hardware.rs overhead law + v0.10.0 projected lossless regime."""
    cov_norm = max(0.0, min(1.0, fp8_mineable_share / 0.90))
    if gpu.id == "dgx_spark_4x":
        hw_factor = 1.00
    elif gpu.arch == "Hopper":
        hw_factor = 0.78
    elif gpu.arch == "Blackwell" and gpu.gpu_class == "datacenter":
        hw_factor = 0.68
    else:
        hw_factor = 0.95

    if regime == "v092_base":
        dense_base, sparse_floor = 0.070 * hw_factor, 0.030 * hw_factor
    elif regime == "v092_optimistic":
        dense_base, sparse_floor = 0.045 * hw_factor, 0.018 * hw_factor
    elif regime == "v010_lossless":
        # Central v0.10.0 lossless retention (0.45x of v0.9.2 Base on dense FP8)
        ret = formula.dense_dc_prefill_retention[1]
        dense_base, sparse_floor = (0.070 * ret) * hw_factor, (0.030 * 0.36) * hw_factor
    elif regime == "v010_optimistic":
        ret = formula.dense_dc_prefill_retention[2]
        dense_base, sparse_floor = (0.070 * ret) * hw_factor, (0.030 * 0.28) * hw_factor
    else:
        raise ValueError(f"Unknown overhead regime: {regime}")

    return sparse_floor + (dense_base - sparse_floor) * cov_norm


def evaluate_dense_model(
    model: DenseModelSpec,
    gpu: GpuSpec,
    p_in: float,
    p_out: float,
    p_cache: float,
    usd_per_1m_tf: float,
    workload: str,
    regime: str,
    formula: V010ProjectionFormula,
    duplex_energy_ratio: float,
    busy_fraction: float = 0.70,
) -> dict[str, float]:
    """Exact Python mirror of pearl_economics/src/duplex_economics.rs::evaluate_model_on_gpu."""
    prefill_gflops_per_tok = round(2.0 * model.params_b, 2)
    mine_frac = model.fp8_mineable_frac
    tf_per_1m_in = prefill_gflops_per_tok * mine_frac * 1000.0

    gpu_mult = model.b200_speedup_vs_h200 if gpu.id == "b200_sxm" else 1.0
    mfu = model.mfu_b200 if gpu.arch == "Blackwell" else model.mfu_h200

    if workload == "balanced_8k1k":
        tot_tok_s = model.h200_tok_s_8k1k * gpu_mult
        in_tok_s = tot_tok_s * (8.0 / 9.0)
        out_tok_s = tot_tok_s * (1.0 / 9.0)
        rev_hr = (in_tok_s * p_in + out_tok_s * p_out) * 3600.0 / 1e6
        mtf_hr_raw = (in_tok_s * 3600.0 / 1e6) * (tf_per_1m_in / 1e6)
        decode_share = 0.72
    elif workload == "coding_agent":
        out_tok_s = model.h200_code_out_tok_s * gpu_mult
        in_tok_s = out_tok_s * 7.0
        cached_tok_s = out_tok_s * 125.0
        rev_hr = (in_tok_s * p_in + cached_tok_s * p_cache + out_tok_s * p_out) * 3600.0 / 1e6
        mtf_hr_raw = (in_tok_s * 3600.0 / 1e6) * (tf_per_1m_in / 1e6)
        decode_share = 0.60
    elif workload == "disagg_prefill":
        active_tfs = gpu.dense_fp8_tflops_peak * mfu
        in_tok_s = (active_tfs * 1000.0) / prefill_gflops_per_tok
        rev_hr = (in_tok_s * p_in) * 3600.0 / 1e6
        mtf_hr_raw = (active_tfs * mine_frac) * 3600.0 / 1e6
        decode_share = 0.0
    else:
        raise ValueError(f"Unknown workload: {workload}")

    prefill_share = 1.0 - decode_share
    max_phys_mtf_hr = (gpu.standalone_v4_fp8_tfs * max(prefill_share, 0.25)) * 3600.0 / 1e6
    mtf_hr = min(mtf_hr_raw, max_phys_mtf_hr)
    sustained_tmac_s = (mtf_hr * 1e6 / 3600.0) / 2.0
    retained_pct = (sustained_tmac_s / gpu.standalone_v4_fp8_tmac_s) * 100.0

    x_prefill = scale_prefill_overhead(mine_frac, gpu, regime, formula)
    x_e2e = prefill_share * x_prefill

    dup_j_fac = gpu.duplex_j_per_tf_facility(duplex_energy_ratio)
    idle_j_fac = gpu.idle_j_per_tf_facility()
    dup_elec_per_mtf = (dup_j_fac * 1e6 / 3.6e6) * gpu.typical_kwh_usd
    idle_elec_per_mtf = (idle_j_fac * 1e6 / 3.6e6) * gpu.typical_kwh_usd

    duplex_gross_hr = mtf_hr * usd_per_1m_tf
    duplex_elec_hr = mtf_hr * dup_elec_per_mtf
    duplex_net_no_opp_hr = duplex_gross_hr - duplex_elec_hr

    opp_cost_hr = x_e2e * rev_hr
    soldout_net_hr = duplex_gross_hr - duplex_elec_hr - opp_cost_hr
    soldout_discount_pct = (soldout_net_hr / ((1.0 - x_e2e) * rev_hr) * 100.0) if (rev_hr > 0 and x_e2e < 1.0) else 0.0
    breakeven_e2e_ov_pct = (duplex_net_no_opp_hr / rev_hr * 100.0) if rev_hr > 0 else 0.0

    idle_mtf_hr = gpu.standalone_v4_fp8_tfs * 3600.0 / 1e6
    idle_net_hr = max(idle_mtf_hr * (usd_per_1m_tf - idle_elec_per_mtf), 0.0)
    eff_idle_frac = max((1.0 - busy_fraction) - busy_fraction * x_e2e, 0.0)
    hybrid_total_net_hr = eff_idle_frac * idle_net_hr + busy_fraction * max(duplex_net_no_opp_hr, 0.0)
    hybrid_rev_hr = busy_fraction * rev_hr
    hybrid_discount_pct = (hybrid_total_net_hr / hybrid_rev_hr * 100.0) if hybrid_rev_hr > 0 else 0.0

    req_be = (opp_cost_hr + duplex_elec_hr) / mtf_hr if mtf_hr > 0 else math.inf
    req_10pct = (0.10 * (1.0 - x_e2e) * rev_hr + opp_cost_hr + duplex_elec_hr) / mtf_hr if mtf_hr > 0 else math.inf

    return {
        "tf_per_1m_in": tf_per_1m_in,
        "rev_hr": rev_hr,
        "mtf_hr": mtf_hr,
        "sustained_tmac_s": sustained_tmac_s,
        "retained_pct": retained_pct,
        "prefill_ov_pct": x_prefill * 100.0,
        "e2e_ov_pct": x_e2e * 100.0,
        "duplex_gross_hr": duplex_gross_hr,
        "duplex_elec_hr": duplex_elec_hr,
        "opp_cost_hr": opp_cost_hr,
        "soldout_net_hr": soldout_net_hr,
        "soldout_discount_pct": soldout_discount_pct,
        "breakeven_e2e_ov_pct": breakeven_e2e_ov_pct,
        "hybrid_discount_pct": hybrid_discount_pct,
        "req_usd_mtf_be": req_be,
        "req_usd_mtf_10pct": req_10pct,
    }


def render_report(
    proj: dict[str, Any],
    econ_ctx: dict[str, Any],
    gpu: GpuSpec,
    usd_per_1m_tf: float,
    formula: V010ProjectionFormula,
    dense_results: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    capex_ceil = econ_ctx["capex_ceiling_usd_per_1m_tf"]
    dup_ratio = econ_ctx["duplex_energy_ratio"]

    # --- SECTION 1: v0.10.0 PROJECTION ---
    lines.append("# 1. `v0.10.0` Blockbuster Projection Formula (Anchored to Same-Engine `v0.9.2`)\n")
    lines.append(
        f"- **Anchor:** Same-engine `v0.9.2` JSONs (`PEARL_DECODE_MINE=0`, `$1.61/PRL`, `${proj['usd_per_1m_tf']:.4f}/1M TF`) "
        f"· **Pillar 3 Extra TF (`sh13 + ewkv`):** `{'ON (+%.1f%% TF)' % proj['tf_lift_pct'] if proj['include_p3_extra_tf'] else 'OFF'}` "
        f"· **Tiled INT8 Peel:** `{'ON' if proj['include_int8_peel'] else 'OFF (100% lossless BF16 peel)'}`\n"
    )
    lines.append("| Workload (4x DGX Spark) | `v0.9.2` Overhead | `v0.10.0` Projected Band (Central) | Mined TF (`v0.9.2` → `v0.10.0`) | Paid / Hr of Wait (`v0.9.2` → `v0.10.0`) |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in proj["rows"]:
        band = f"{r['v010_ov_lo_pct']:+.2f}%..{r['v010_ov_hi_pct']:+.2f}% (**{r['v010_ov_mid_pct']:+.2f}%**)"
        lines.append(
            f"| {r['workload']} | {r['v092_ov_pct']:+.2f}% ({r['v092_dt_s']*1000:+.0f} ms) "
            f"| {band} | {r['v092_tf']:,.1f} → **{r['v010_tf']:,.1f} TF** "
            f"| {r['v092_wait_pay']} → **{r['v010_wait_pay_mid']}** |"
        )
    s6 = proj["six_day"]
    lines.append(
        f"| **Real 6-Day History ({s6['active_gpu_hrs']:.1f}h active)** | {s6['v092_total_ov_pct']:+.2f}% (+{s6['v092_extra_min']:.1f} m) "
        f"| {s6['v010_total_ov_lo_pct']:+.2f}%..{s6['v010_total_ov_hi_pct']:+.2f}% (**{s6['v010_total_ov_mid_pct']:+.2f}%**, +{s6['v010_extra_min_mid']:.1f} m) "
        f"| {s6['v092_tf']:,.0f} → **{s6['v010_tf']:,.0f} TF** "
        f"| {s6['v092_wait_pay']} → **{s6['v010_wait_pay_mid']}** |"
    )
    idl = proj["idle"]
    lines.append(
        f"| **4x Exclusive V4 Idle** | {idl['v4_v092_tfs']:.1f} TF/s | **{idl['v4_v010_lo_tfs']:.0f}–{idl['v4_v010_hi_tfs']:.0f} TF/s** (central {idl['v4_v010_mid_tfs']:.0f}) "
        f"| +{idl['v4_v010_mid_tfs']/idl['v4_v092_tfs']*100-100:.1f}% idle | ${idl['v4_v010_mid_tfs']*3600*proj['usd_per_1m_tf']/1e6:.2f}/hr gross |"
    )
    lines.append(
        f"| **4x Mainnet V3 Idle (75W)** | {idl['v3_v092_tmac_s']:.1f} T-MAC/s | **{idl['v3_v010_lo_tmac_s']:.0f}–{idl['v3_v010_hi_tmac_s']:.0f} T-MAC/s** (central {idl['v3_v010_mid_tmac_s']:.0f}) "
        f"| +{idl['v3_v010_mid_tmac_s']/idl['v3_v092_tmac_s']*100-100:.1f}% idle | ~2.06–2.15 TOP/s/W |\n"
    )

    # --- SECTION 2: DENSE OPEN-SOURCE MODEL ECONOMICS AT LIVE OPENROUTER PRICES ---
    v092_pf = scale_prefill_overhead(0.90, gpu, "v092_base", formula) * 100.0
    v010_pf = scale_prefill_overhead(0.90, gpu, "v010_lossless", formula) * 100.0
    lines.append(f"# 2. Dense Open-Source Model Economics at Live OpenRouter Prices ({gpu.name})\n")
    lines.append(
        f"- **Pearl Anchor (`pearl_economics`):** `${usd_per_1m_tf:.4f}/1M TF` (`$1.61/PRL`, `105.1 E-MAC/s`, `Capex Ceiling = ${capex_ceil:.3f}/1M TF`), "
        f"`{dup_ratio:.3f}x` duplex J/TF ratio, `$0.06/kWh`, PUE `{gpu.typical_pue:.2f}`."
    )
    lines.append(
        f"- **Dense FP8 Overhead Scaling (`90%` mineable):** `v0.9.2 Base` = **`{v092_pf:.2f}%` prefill** (`{v092_pf*0.28:.2f}%` E2E on `8k/1k`) "
        f"→ **`v0.10.0` Lossless** = **`{v010_pf:.2f}%` prefill** (`{v010_pf*0.28:.2f}%` E2E on `8k/1k`, `{v010_pf*0.40:.2f}%` E2E on Coding).\n"
    )

    # Table 2A: Balanced 8k/1k — Live OpenRouter Median vs Cheapest Provider
    lines.append("## 2A. Balanced `8k/1k` Serving — Live OpenRouter Median & Cheapest Provider (`100%` Sold-Out Pure Duplex vs `70%` Busy Hybrid)\n")
    lines.append(
        "| Dense Model (Params) | OpenRouter Providers | Live In / Out (`$/Mtok`, Med · Min) | `8k/1k` Rev (`$/GPU-hr`, Med · Min) "
        "| Pure Duplex Net Cut `v0.9.2` (Med) | **Pure Duplex Net Cut `v0.10.0` (Med · Min)** | **70% Busy Hybrid Cut `v0.10.0` (Med · Min)** | `v0.10.0` BE `$/1M TF` (Med · Min) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in dense_results:
        m: DenseModelSpec = item["model"]
        pr = item["pricing"]
        e92_med = item["bal_v092_med"]
        e10_med = item["bal_v010_med"]
        e10_min = item["bal_v010_min"]
        prov_str = f"{pr['n_providers']} live" if pr["source"] == "live_openrouter" else "ref"
        lines.append(
            f"| **{m.name}** ({m.params_b:.0f}B) | {prov_str} "
            f"| ${pr['med_in']:.3f}/${pr['med_out']:.3f} · ${pr['min_in']:.3f}/${pr['min_out']:.3f} "
            f"| ${e10_med['rev_hr']:.2f} · ${e10_min['rev_hr']:.2f} "
            f"| {e92_med['soldout_discount_pct']:+.2f}% "
            f"| **{e10_med['soldout_discount_pct']:+.2f}% · {e10_min['soldout_discount_pct']:+.2f}%** "
            f"| **-{e10_med['hybrid_discount_pct']:.1f}% · -{e10_min['hybrid_discount_pct']:.1f}%** "
            f"| ${e10_med['req_usd_mtf_be']:.3f} · ${e10_min['req_usd_mtf_be']:.3f} |"
        )

    # Table 2B: Disaggregated Prefill (100% Prefill GPU) — Today vs Capex Ceiling
    lines.append("\n## 2B. Disaggregated Prefill GPU (`100%` Prefill) — `v0.9.2` vs `v0.10.0` Today (`$0.0819/1M TF`) & at Capex Ceiling (`$0.173/1M TF`)\n")
    lines.append(
        "| Dense Model | Live Input Price (`$/M`, Med · Min) | Prefill Rev (`$/GPU-hr`, Med · Min) | Duplex Gross (`$/hr` Today) "
        "| Pure Duplex `v0.9.2` Today (Med · Min) | **Pure Duplex `v0.10.0` Today (Med · Min)** | **Pure Duplex `v0.10.0` @ `$0.173` Capex Ceil (Med · Min)** | `v0.10.0` `$/1M TF` for 10% Cut (Med · Min) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for item in dense_results:
        m = item["model"]
        pr = item["pricing"]
        d92_m, d92_l = item["dis_v092_med"], item["dis_v092_min"]
        d10_m, d10_l = item["dis_v010_med"], item["dis_v010_min"]
        dc_m, dc_l = item["dis_v010_capex_med"], item["dis_v010_capex_min"]
        lines.append(
            f"| **{m.name}** | ${pr['med_in']:.3f} · ${pr['min_in']:.3f} "
            f"| ${d10_m['rev_hr']:.2f} · ${d10_l['rev_hr']:.2f} "
            f"| ${d10_m['duplex_gross_hr']:.3f}/hr "
            f"| {d92_m['soldout_discount_pct']:+.2f}% · {d92_l['soldout_discount_pct']:+.2f}% "
            f"| **{d10_m['soldout_discount_pct']:+.2f}% · {d10_l['soldout_discount_pct']:+.2f}%** "
            f"| **{dc_m['soldout_discount_pct']:+.2f}% · {dc_l['soldout_discount_pct']:+.2f}%** "
            f"| ${d10_m['req_usd_mtf_10pct']:.3f} · ${d10_l['req_usd_mtf_10pct']:.3f} |"
        )

    # Table 2C: Coding Agent Workload (7 uncached in : 125 cached : 1 out, 60% decode)
    lines.append("\n## 2C. Coding Agent Workload (`7 in : 125 cached : 1 out`, `40%` prefill GPU time) — `v0.10.0` Lossless\n")
    lines.append(
        "| Dense Model | Coding Rev (`$/GPU-hr`, Med · Min) | Retained Hashrate | `v0.10.0` E2E Ov. "
        "| **Pure Duplex `v0.10.0` Today (Med · Min)** | **70% Busy Hybrid `v0.10.0` (Med · Min)** | **Pure Duplex @ `$0.173` Ceil (Med · Min)** |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for item in dense_results:
        m = item["model"]
        c10_m, c10_l = item["cod_v010_med"], item["cod_v010_min"]
        cc_m, cc_l = item["cod_v010_capex_med"], item["cod_v010_capex_min"]
        lines.append(
            f"| **{m.name}** | ${c10_m['rev_hr']:.2f} · ${c10_l['rev_hr']:.2f} "
            f"| {c10_m['sustained_tmac_s']:.0f} T ({c10_m['retained_pct']:.1f}%) | {c10_m['e2e_ov_pct']:.2f}% "
            f"| **{c10_m['soldout_discount_pct']:+.2f}% · {c10_l['soldout_discount_pct']:+.2f}%** "
            f"| **-{c10_m['hybrid_discount_pct']:.1f}% · -{c10_l['hybrid_discount_pct']:.1f}%** "
            f"| **{cc_m['soldout_discount_pct']:+.2f}% · {cc_l['soldout_discount_pct']:+.2f}%** |"
        )

    lines.append(
        "\n*Notes: Live prices fetched from `openrouter.ai/api/v1/models/<slug>/endpoints` across all active paid endpoints "
        "(median = provider median; min = cheapest active 8:1 blended provider). Positive Pure Duplex `%` = net profit/API discount "
        "at 100% GPU saturation AFTER subtracting both incremental duplex electricity and lost-throughput opportunity cost.*"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="v0.10.0 projection formula + dense open-source model OpenRouter economics")
    ap.add_argument("--econ-repo", type=Path, default=DEFAULT_ECON_REPO, help="Path to local pearl_economics repo")
    ap.add_argument("--gpu", choices=["b200_sxm", "h200_sxm"], default="b200_sxm", help="Datacenter GPU for Section 2")
    ap.add_argument("--usd-per-1m-tf", type=float, default=0.0, help="Override $/1M TF (default: pearl_economics anchor)")
    ap.add_argument("--busy-fraction", type=float, default=0.70, help="Fleet busy fraction for Hybrid column (default 0.70)")
    ap.add_argument("--include-int8-peel", action="store_true", help="Include optional Tiled INT8 peel in v0.10.0 projection")
    ap.add_argument("--no-p3-extra-tf", action="store_true", help="Exclude Pillar 3 sh13+ewkv extra TF from v0.10.0 projection")
    ap.add_argument("--offline", action="store_true", help="Skip live OpenRouter HTTP fetch and use cached fallback prices")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to dump full structured JSON results")
    args = ap.parse_args()

    formula = V010ProjectionFormula()
    proj = compute_v010_projection(
        formula=formula,
        include_int8_peel=args.include_int8_peel,
        include_p3_extra_tf=not args.no_p3_extra_tf,
    )
    econ_ctx = load_pearl_economics_context(args.econ_repo)
    gpu = econ_ctx["gpus"][args.gpu]
    usd_mtf = args.usd_per_1m_tf if args.usd_per_1m_tf > 0 else econ_ctx["usd_per_1m_tf_today"]
    capex_ceil = econ_ctx["capex_ceiling_usd_per_1m_tf"]
    dup_ratio = econ_ctx["duplex_energy_ratio"]

    dense_results: list[dict[str, Any]] = []
    for m in DENSE_MODEL_CATALOG:
        pr = fetch_live_openrouter_pricing(m, offline=args.offline)
        def ev(tier_in: float, tier_out: float, tier_cache: float, wl: str, reg: str, price_mtf: float) -> dict[str, float]:
            return evaluate_dense_model(
                model=m,
                gpu=gpu,
                p_in=tier_in,
                p_out=tier_out,
                p_cache=tier_cache,
                usd_per_1m_tf=price_mtf,
                workload=wl,
                regime=reg,
                formula=formula,
                duplex_energy_ratio=dup_ratio,
                busy_fraction=args.busy_fraction,
            )

        dense_results.append({
            "model": m,
            "pricing": pr,
            "bal_v092_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "balanced_8k1k", "v092_base", usd_mtf),
            "bal_v092_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "balanced_8k1k", "v092_base", usd_mtf),
            "bal_v010_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "balanced_8k1k", "v010_lossless", usd_mtf),
            "bal_v010_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "balanced_8k1k", "v010_lossless", usd_mtf),
            "bal_v010_capex_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "balanced_8k1k", "v010_lossless", capex_ceil),
            "bal_v010_capex_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "balanced_8k1k", "v010_lossless", capex_ceil),
            "dis_v092_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "disagg_prefill", "v092_base", usd_mtf),
            "dis_v092_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "disagg_prefill", "v092_base", usd_mtf),
            "dis_v010_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "disagg_prefill", "v010_lossless", usd_mtf),
            "dis_v010_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "disagg_prefill", "v010_lossless", usd_mtf),
            "dis_v010_capex_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "disagg_prefill", "v010_lossless", capex_ceil),
            "dis_v010_capex_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "disagg_prefill", "v010_lossless", capex_ceil),
            "cod_v010_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "coding_agent", "v010_lossless", usd_mtf),
            "cod_v010_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "coding_agent", "v010_lossless", usd_mtf),
            "cod_v010_capex_med": ev(pr["med_in"], pr["med_out"], pr["med_cache"], "coding_agent", "v010_lossless", capex_ceil),
            "cod_v010_capex_min": ev(pr["min_in"], pr["min_out"], pr["min_cache"], "coding_agent", "v010_lossless", capex_ceil),
        })

    md = render_report(proj, econ_ctx, gpu, usd_mtf, formula, dense_results)
    sys.stdout.write(md)

    if args.json_out:
        out_obj = {
            "v010_projection": proj,
            "gpu": dataclasses.asdict(gpu),
            "usd_per_1m_tf": usd_mtf,
            "capex_ceiling_usd_per_1m_tf": capex_ceil,
            "dense_models": [
                {k: (dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v) for k, v in item.items()}
                for item in dense_results
            ],
        }
        Path(args.json_out).write_text(json.dumps(out_obj, indent=2) + "\n")


if __name__ == "__main__":
    main()
