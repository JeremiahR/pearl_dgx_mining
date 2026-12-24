#!/usr/bin/env python3
"""Standard Same-Engine Actively-Mining Benchmark & Historical Overhead Progression Report.

Rules enforced automatically:
  1. Same-engine baseline: compares each release strictly vs its own same-session non-mining OFF JSON.
  2. Zero `0 TF` padding: pure decode/unmined rows with `TF <= 0` are omitted from the main table.
  3. Real 6-day production weighting: weights measured prefill & decode overheads across
     `benchmarks/dgx_6day_traffic_profile.json` (1.53B input @ 94.83% cache hit / 9.52M output).

Usage:
  python3 scripts/report_release_overhead.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH = REPO_ROOT / "benchmarks"


def med(d: Any, *keys: str) -> Optional[float]:
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if isinstance(cur, dict) and "median" in cur:
        return cur["median"]
    return cur


def fmt_wait_pay(tf: float, extra_s: float, usd_per_tf: float) -> str:
    if tf <= 0:
        return "0 ms"
    if extra_s <= 0:
        return "<0 ms"
    return f"${(tf * usd_per_tf) / (extra_s / 3600.0):.2f}/hr"


def load_traffic_profile() -> dict[str, Any]:
    prof = json.loads((BENCH / "dgx_6day_traffic_profile.json").read_text())
    days = prof["days"]
    pt = sum(d["input_tokens"] for d in days)
    ct = sum(d["cached_tokens"] for d in days)
    unc = pt - ct
    out = sum(d["output_tokens"] for d in days)
    t_dec = sum(d["output_tokens"] / d["avg_decode_tok_s"] for d in days)
    t_pf = unc / float(prof["assumed_mined_prefill_tok_s"])
    t_tot = t_pf + t_dec
    return {
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "uncached_tokens": unc,
        "output_tokens": out,
        "cache_hit_pct": ct / pt * 100.0,
        "t_pf_s": t_pf,
        "t_dec_s": t_dec,
        "t_tot_s": t_tot,
        "w_pf": t_pf / t_tot,
        "w_dec": t_dec / t_tot,
        "ge256_share": float(prof["uncached_tokens_ge256_share"]),
        "usd_per_tf": float(prof["usd_per_1m_tf"]) / 1e6,
    }


def main() -> None:
    tp = load_traffic_profile()
    usd_per_tf = tp["usd_per_tf"]

    sd_off = json.loads((BENCH / "v092_ds41fast_sparkdash_ai_off.json").read_text())
    sd_on = json.loads((BENCH / "v092_ds41fast_sparkdash_pearl_on.json").read_text())
    c_off = json.loads((BENCH / "v092_ds41fast_c1c8_ai_off.json").read_text())
    c_on = json.loads((BENCH / "v092_ds41fast_c1c8_pearl_on.json").read_text())

    print("## 1. v0.9.2 Same-Engine Actively-Mining Benchmarks (Pearl ON vs OFF, 0-TF Rows Omitted)\n")
    print("| Actively Mining Benchmark (4x DGX Spark) | Best Non-Mining (OFF) | v0.9.2 Pearl ON | Overhead & Wait | Mined (TF) | Paid / Hr of Wait |")
    print("|---|---:|---:|---:|---:|---:|")

    pf_overheads = []
    for sz in (4096, 8192, 16384, 32768, 65536):
        a = next(x for x in sd_off["prefill"] if x["target_tokens"] == sz)
        b = next(x for x in sd_on["prefill"] if x["target_tokens"] == sz)
        tf = float(b["cluster_tf_per_req"])
        if tf <= 0:
            continue
        dt_ms = b["ttft_ms"] - a["ttft_ms"]
        pct = dt_ms / a["ttft_ms"] * 100.0
        if sz >= 16384:
            pf_overheads.append(pct / 100.0)
        off_s = f"{a['prefill_tok_s']:,.0f} ptok/s ({a['ttft_ms']/1000:.2f} s)" if a["ttft_ms"] >= 1000 else f"{a['prefill_tok_s']:,.0f} ptok/s ({a['ttft_ms']:.0f} ms)"
        on_s = f"{b['prefill_tok_s']:,.0f} ptok/s ({b['ttft_ms']/1000:.2f} s)" if b["ttft_ms"] >= 1000 else f"{b['prefill_tok_s']:,.0f} ptok/s ({b['ttft_ms']:.0f} ms)"
        print(f"| {sz//1024}K Cold Input Prefill | {off_s} | {on_s} | {pct:+.1f}% ({dt_ms:+.0f} ms) | {tf:.1f} TF | {fmt_wait_pay(tf, dt_ms/1000.0, usd_per_tf)} |")

    a92, b92 = c_off["c1"]["64k_code_frozen"], c_on["c1"]["64k_code_frozen"]
    tf92 = float(b92["cluster_tf_prefill"]["median"])
    ttft_a, ttft_b = a92["ttft_ms"]["median"], b92["ttft_ms"]["median"]
    ttlt_a, ttlt_b = a92["ttlt_ms"]["median"], b92["ttlt_ms"]["median"]
    pf_overheads.append((ttft_b - ttft_a) / ttft_a)
    print(f"| 92K Frozen Code TTFT | {ttft_a/1000:.2f} s | {ttft_b/1000:.2f} s | {(ttft_b-ttft_a)/ttft_a*100:+.2f}% ({ttft_b-ttft_a:+.0f} ms) | {tf92:.1f} TF | {fmt_wait_pay(tf92, (ttft_b-ttft_a)/1000.0, usd_per_tf)} |")
    print(f"| 92K Full Turn (+1k out, DECODE=0) | {ttlt_a/1000:.2f} s | {ttlt_b/1000:.2f} s | {(ttlt_b-ttlt_a)/ttlt_a*100:+.2f}% ({ttlt_b-ttlt_a:+.0f} ms) | {tf92:.1f} TF | {fmt_wait_pay(tf92, (ttlt_b-ttlt_a)/1000.0, usd_per_tf)} |")

    for key, label in [
        ("c1_mixed_32k_512", "32K Mixed (C=1, +512 out)"),
        ("c8_mixed_16k_512", "8x Concurrent Mixed (16K+512)"),
        ("c8_prefill_64k_1", "8x 64K Input Burst (8x92K)"),
    ]:
        a, b = c_off["concurrent"][key], c_on["concurrent"][key]
        tf = float(b["cluster_tf_total"]["median"])
        if tf <= 0:
            continue
        wa, wb = a["wall_s"]["median"], b["wall_s"]["median"]
        print(f"| {label} | {wa:.2f} s | {wb:.2f} s | {(wb-wa)/wa*100:+.2f}% ({wb-wa:+.2f} s) | {tf:,.1f} TF ({tf/wb:.1f} TF/s) | {fmt_wait_pay(tf, wb-wa, usd_per_tf)} |")

    # Real 6-day weighted row
    avg_pf_ov = sum(pf_overheads) / len(pf_overheads)  # ~0.0454
    eff_pf_ov = avg_pf_ov * tp["ge256_share"]
    wait_6d_s = tp["t_pf_s"] * eff_pf_ov
    tf_6d = tp["uncached_tokens"] * (tf92 / 92736.0) * tp["ge256_share"]
    print(
        f"| Real 6-Day History ({tp['prompt_tokens']/1e9:.2f}B in / {tp['output_tokens']/1e6:.1f}M out) "
        f"| {tp['t_tot_s']/3600:.2f} hrs | {(tp['t_tot_s']+wait_6d_s)/3600:.2f} hrs "
        f"| +{eff_pf_ov*100:.1f}% PF / +{wait_6d_s/tp['t_tot_s']*100:.2f}% total (+{wait_6d_s/60:.1f} m) "
        f"| {tf_6d:,.0f} TF | {fmt_wait_pay(tf_6d, wait_6d_s, usd_per_tf)} |"
    )

    print("\n## 2. Historical Release Progression (v0.3.4 -> v0.9.2, Each vs Its Own Same-Session OFF)\n")
    print("| Release | 92K TTFT | 64K Prefill | C=8 64K Burst | C=8 Mixed | Output Decode | 6-Day Weighted (As Shipped) | 6-Day Weighted (Prefill-Only) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")

    releases = [
        ("v0.3.4",   "goal10_modeA_1_stock_mia.json",   "goal10_modeA_3_pearl_opt_only.json", None, None, True),
        ("v0.5.0",   None, None, "v050_sparkdash_mia_v17_off.json", "v050_sparkdash_pearl_v050_on.json", True),
        ("v0.6.0",   "v060_c1c8_mia_v17_off.json",      "v060_c1c8_pearl_v060_on.json",       "v060_sparkdash_mia_v17_off.json", "v060_sparkdash_pearl_v060_on.json", True),
        ("v0.7.0",   "v070_c1c8_mia_v17_off.json",      "v070_c1c8_pearl_v070_on.json",       "v070_sparkdash_mia_v17_off.json", "v070_sparkdash_pearl_v070_on.json", True),
        ("v0.8.0",   "v080_c1c8_mia_v17_off.json",      "v080_c1c8_pearl_v080_on.json",       "v080_sparkdash_mia_v17_off.json", "v080_sparkdash_pearl_v080_on.json", True),
        ("v0.9.0/1", "v090_ds41fast_c1c8_ai_off.json",  "v090_ds41fast_c1c8_pearl_on.json",   "v090_ds41fast_sparkdash_ai_off.json", "v090_ds41fast_sparkdash_pearl_on.json", True),
        ("v0.9.2",   "v092_ds41fast_c1c8_ai_off.json",  "v092_ds41fast_c1c8_pearl_on.json",   "v092_ds41fast_sparkdash_ai_off.json", "v092_ds41fast_sparkdash_pearl_on.json", False),
    ]
    ms60_a = json.loads((BENCH / "v060_msstep_mia_v17_off.json").read_text())
    ms60_b = json.loads((BENCH / "v060_msstep_pearl_v060_on.json").read_text())

    for ver, ca, cb, sa, sb, dec_mined in releases:
        t_pct = p_pct = m_pct = pf64_pct = d_pct = None
        if ca and cb:
            a = json.loads((BENCH / ca).read_text())
            b = json.loads((BENCH / cb).read_text())
            ta, tb = med(a, "c1", "64k_code_frozen", "ttft_ms"), med(b, "c1", "64k_code_frozen", "ttft_ms")
            sa_, sb_ = med(a, "c1", "64k_code_frozen", "ms_per_step"), med(b, "c1", "64k_code_frozen", "ms_per_step")
            if ver == "v0.6.0" and sa_ is None:
                sa_, sb_ = med(ms60_a, "c1", "64k_code_frozen", "ms_per_step"), med(ms60_b, "c1", "64k_code_frozen", "ms_per_step")
            pa, pb = med(a, "concurrent", "c8_prefill_64k_1", "wall_s"), med(b, "concurrent", "c8_prefill_64k_1", "wall_s")
            ma, mb = med(a, "concurrent", "c8_mixed_16k_512", "wall_s"), med(b, "concurrent", "c8_mixed_16k_512", "wall_s")
            if ta and tb: t_pct = (tb - ta) / ta * 100.0
            if pa and pb: p_pct = (pb - pa) / pa * 100.0
            if ma and mb: m_pct = (mb - ma) / ma * 100.0
            if sa_ and sb_ and dec_mined: d_pct = (sb_ - sa_) / sa_ * 100.0
        if sa and sb:
            a = json.loads((BENCH / sa).read_text())
            b = json.loads((BENCH / sb).read_text())
            p64a = next((x["ttft_ms"] for x in a["prefill"] if x["target_tokens"] == 65536), None)
            p64b = next((x["ttft_ms"] for x in b["prefill"] if x["target_tokens"] == 65536), None)
            if p64a and p64b: pf64_pct = (p64b - p64a) / p64a * 100.0
            if dec_mined:
                dovs = []
                for c in (2, 4):
                    da = next((x["aggregate_tok_s"] for x in a["decode"] if x["concurrency"] == c), None)
                    db = next((x["aggregate_tok_s"] for x in b["decode"] if x["concurrency"] == c), None)
                    if da and db: dovs.append((da / db - 1.0) * 100.0)
                if dovs: d_pct = sum(dovs) / len(dovs)

        pf_eff = (t_pct if t_pct is not None else pf64_pct)
        # Prefill-only 6-day weighted: applies each release's measured prefill overhead to 7.8% prefill GPU share
        # (for v0.9.2, MIN_M=64 skips <256 uncached tokens -> 91% of uncached tokens; earlier releases mined >=32 -> ~99%)
        ge_share = tp["ge256_share"] if not dec_mined else 0.99
        w_pf_only = tp["w_pf"] * (pf_eff * ge_share)
        if not dec_mined:
            w_shipped = w_pf_only
            d_str = "off (0 TF)"
        else:
            w_shipped = tp["w_pf"] * (pf_eff * ge_share) + tp["w_dec"] * d_pct
            d_str = f"{d_pct:+.2f}%"
        f = lambda x: f"{x:+.2f}%" if x is not None else "—"
        print(f"| {ver} | {f(t_pct)} | {f(pf64_pct)} | {f(p_pct)} | {f(m_pct)} | {d_str} | {w_shipped:+.2f}% | {w_pf_only:+.2f}% |")


if __name__ == "__main__":
    main()
