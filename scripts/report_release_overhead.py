#!/usr/bin/env python3
"""Default Same-Engine Actively-Mining Benchmark & Historical Overhead Report.

This script is the canonical default benchmark formatter for pearl_dgx_mining
(see benchmarks/DEFAULT_BENCHMARK.md).

Rules enforced automatically:
  1. Same-engine baseline: compares each release strictly vs its own same-session
     non-mining OFF JSON (never cross-engine).
  2. Zero `0 TF` padding: pure decode/unmined rows with `TF <= 0` are omitted
     from Table 1.
  3. TF coverage audit: flags (or fails under --strict-tf) if 92K Frozen Code
     drops below 330 TF or C=8 Mixed drops below 600 TF (guards against silent
     workspace or MIN_M regressions).
  4. Real 6-day production weighting: weights measured prefill & decode overheads
     against benchmarks/dgx_6day_traffic_profile.json (1.53B input @ 94.83%
     prefix cache hit / 9.52M output) and reports BOTH:
       - 6-Day Weighted (As Shipped)
       - 6-Day Weighted (Prefill-Only)

Usage:
  # Reproduce the latest default benchmark report (v0.9.2):
  python3 scripts/report_release_overhead.py

  # Generate the same default report for a future release (e.g. v0.9.3):
  python3 scripts/report_release_overhead.py \\
      --release v0.9.3 \\
      --sparkdash-off benchmarks/v093_sparkdash_off.json \\
      --sparkdash-on  benchmarks/v093_sparkdash_on.json \\
      --c1c8-off      benchmarks/v093_c1c8_off.json \\
      --c1c8-on       benchmarks/v093_c1c8_on.json \\
      --idle-tfs      702.3 \\
      --strict-tf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH = REPO_ROOT / "benchmarks"

# Historical release progression table:
# (label, c1c8_off, c1c8_on, sparkdash_off, sparkdash_on, decode_mined)
HISTORICAL_RELEASES: list[tuple[str, Optional[str], Optional[str], Optional[str], Optional[str], bool]] = [
    ("v0.3.4",   "goal10_modeA_1_stock_mia.json",   "goal10_modeA_3_pearl_opt_only.json", None, None, True),
    ("v0.5.0",   None, None, "v050_sparkdash_mia_v17_off.json", "v050_sparkdash_pearl_v050_on.json", True),
    ("v0.6.0",   "v060_c1c8_mia_v17_off.json",      "v060_c1c8_pearl_v060_on.json",       "v060_sparkdash_mia_v17_off.json", "v060_sparkdash_pearl_v060_on.json", True),
    ("v0.7.0",   "v070_c1c8_mia_v17_off.json",      "v070_c1c8_pearl_v070_on.json",       "v070_sparkdash_mia_v17_off.json", "v070_sparkdash_pearl_v070_on.json", True),
    ("v0.8.0",   "v080_c1c8_mia_v17_off.json",      "v080_c1c8_pearl_v080_on.json",       "v080_sparkdash_mia_v17_off.json", "v080_sparkdash_pearl_v080_on.json", True),
    ("v0.9.0/1", "v090_ds41fast_c1c8_ai_off.json",  "v090_ds41fast_c1c8_pearl_on.json",   "v090_ds41fast_sparkdash_ai_off.json", "v090_ds41fast_sparkdash_pearl_on.json", True),
    ("v0.9.2",   "v092_ds41fast_c1c8_ai_off.json",  "v092_ds41fast_c1c8_pearl_on.json",   "v092_ds41fast_sparkdash_ai_off.json", "v092_ds41fast_sparkdash_pearl_on.json", False),
    ("v0.10.0",  "v0100_ds41fast_c1c8_ai_off.json", "v0100_ds41fast_c1c8_pearl_on.json",  "v0100_ds41fast_sparkdash_ai_off.json", "v0100_ds41fast_sparkdash_pearl_on.json", False),
    ("v0.11.0",  "v0110_ds41fast_c1c8_ai_off.json", "v0110_ds41fast_c1c8_pearl_on.json",  "v0110_ds41fast_sparkdash_ai_off.json", "v0110_ds41fast_sparkdash_pearl_on.json", False),
]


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


def resolve_path(p: str) -> Path:
    path = Path(p)
    if path.exists():
        return path
    if (BENCH / p).exists():
        return BENCH / p
    return REPO_ROOT / p


def load_traffic_profile(profile_path: Path) -> dict[str, Any]:
    prof = json.loads(profile_path.read_text())
    days = prof["days"]
    pt = sum(d["input_tokens"] for d in days)
    ct = sum(d["cached_tokens"] for d in days)
    unc = pt - ct
    out = sum(d["output_tokens"] for d in days)
    t_dec = sum(d["output_tokens"] / d["avg_decode_tok_s"] for d in days)
    t_pf = unc / float(prof["assumed_mined_prefill_tok_s"])
    t_tot = t_pf + t_dec
    return {
        "window": prof.get("window", "2026-12-19..2026-12-24"),
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "uncached_tokens": unc,
        "output_tokens": out,
        "avg_decode_tok_s": out / t_dec,
        "cache_hit_pct": ct / pt * 100.0,
        "t_pf_s": t_pf,
        "t_dec_s": t_dec,
        "t_tot_s": t_tot,
        "w_pf": t_pf / t_tot,
        "w_dec": t_dec / t_tot,
        "ge256_share": float(prof["uncached_tokens_ge256_share"]),
        "prl_30d_avg_usd": float(prof["prl_30d_avg_usd"]),
        "usd_per_1m_tf": float(prof["usd_per_1m_tf"]),
        "usd_per_tf": float(prof["usd_per_1m_tf"]) / 1e6,
    }


def build_report(args: argparse.Namespace) -> tuple[str, list[str]]:
    tp = load_traffic_profile(resolve_path(args.profile))
    usd_per_tf = tp["usd_per_tf"]

    sd_off_p = resolve_path(args.sparkdash_off)
    sd_on_p = resolve_path(args.sparkdash_on)
    c_off_p = resolve_path(args.c1c8_off)
    c_on_p = resolve_path(args.c1c8_on)

    sd_off = json.loads(sd_off_p.read_text())
    sd_on = json.loads(sd_on_p.read_text())
    c_off = json.loads(c_off_p.read_text())
    c_on = json.loads(c_on_p.read_text())

    warnings: list[str] = []
    lines: list[str] = []
    rel = args.release

    lines.append(f"## 1. {rel} Benchmarks by Prompt Type ({rel} Pearl ON vs Same-Engine {rel} Best Non-Mining OFF)\n")
    lines.append(f"| Prompt Type / Benchmark (4x DGX Spark) | Best Non-Mining ({rel} OFF) | {rel} Pearl ON | Overhead & Extra Wait | Mined (TF) | Paid / Hr of Wait |")
    lines.append("|---|---:|---:|---:|---:|---:|")

    pf_overheads: list[float] = []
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
        lines.append(f"| {sz//1024}K Cold Input Prefill | {off_s} | {on_s} | {pct:+.1f}% ({dt_ms:+.0f} ms) | {tf:.1f} TF | {fmt_wait_pay(tf, dt_ms/1000.0, usd_per_tf)} |")

    # 32K Mixed (C=1, +512 out)
    turn_tag = "‡" if not args.decode_mined else ""
    a32m, b32m = c_off["concurrent"]["c1_mixed_32k_512"], c_on["concurrent"]["c1_mixed_32k_512"]
    tf32m = float(b32m["cluster_tf_total"]["median"])
    if tf32m > 0:
        wa, wb = a32m["wall_s"]["median"], b32m["wall_s"]["median"]
        lines.append(f"| 32K Mixed (C=1, +512 out){turn_tag} | {wa:.2f} s | {wb:.2f} s | {(wb-wa)/wa*100:+.2f}% wall ({wb-wa:+.2f} s) | {tf32m:,.1f} TF ({tf32m/wb:.1f} TF/s) | {fmt_wait_pay(tf32m, wb-wa, usd_per_tf)} |")

    # 92K Frozen Code TTFT & Full Turn
    a92, b92 = c_off["c1"]["64k_code_frozen"], c_on["c1"]["64k_code_frozen"]
    tf92 = float(b92["cluster_tf_prefill"]["median"])
    if tf92 < 330.0:
        warnings.append(f"TF coverage audit warning: 92K Frozen Code mined only {tf92:.1f} TF (expected >= 330 TF)")
    ttft_a, ttft_b = a92["ttft_ms"]["median"], b92["ttft_ms"]["median"]
    ttlt_a, ttlt_b = a92["ttlt_ms"]["median"], b92["ttlt_ms"]["median"]
    pf_overheads.append((ttft_b - ttft_a) / ttft_a)
    lines.append(f"| 92K Frozen Code TTFT | {ttft_a/1000:.2f} s | {ttft_b/1000:.2f} s | {(ttft_b-ttft_a)/ttft_a*100:+.2f}% ({ttft_b-ttft_a:+.0f} ms) | {tf92:.1f} TF | {fmt_wait_pay(tf92, (ttft_b-ttft_a)/1000.0, usd_per_tf)} |")
    lines.append(f"| 92K Full Turn (+1k out){turn_tag} | {ttlt_a/1000:.2f} s | {ttlt_b/1000:.2f} s | {(ttlt_b-ttlt_a)/ttlt_a*100:+.2f}% ({ttlt_b-ttlt_a:+.0f} ms) | {tf92:.1f} TF | {fmt_wait_pay(tf92, (ttlt_b-ttlt_a)/1000.0, usd_per_tf)} |")

    # C=8 Mixed & C=8 64K Burst
    for key, label, min_tf in [
        ("c8_mixed_16k_512", f"8x Concurrent Mixed (16K+512){turn_tag}", 600.0),
        ("c8_prefill_64k_1", "8x 64K Input Burst (8x92K)", 2600.0),
    ]:
        a, b = c_off["concurrent"][key], c_on["concurrent"][key]
        tf = float(b["cluster_tf_total"]["median"])
        if tf < min_tf:
            warnings.append(f"TF coverage audit warning: {key} mined only {tf:.1f} TF (expected >= {min_tf:.0f} TF)")
        if tf <= 0:
            continue
        wa, wb = a["wall_s"]["median"], b["wall_s"]["median"]
        lines.append(f"| {label} | {wa:.2f} s | {wb:.2f} s | {(wb-wa)/wa*100:+.2f}% ({wb-wa:+.2f} s) | {tf:,.1f} TF ({tf/wb:.1f} TF/s) | {fmt_wait_pay(tf, wb-wa, usd_per_tf)} |")

    # Exclusive 4x V4 Idle reference row
    if args.idle_tfs and args.idle_tfs > 0:
        idle_hr = args.idle_tfs * 3600.0 * usd_per_tf
        lines.append(f"| 4x Exclusive V4 Idle | — | {args.idle_tfs:.1f} TF/s | 0 ms (idle only) | {args.idle_tfs:.1f} TF/s | ${idle_hr:.2f}/hr gross |")

    # Real 6-day weighted row
    avg_pf_ov = sum(pf_overheads) / len(pf_overheads)
    ge_share = tp["ge256_share"] if not args.decode_mined else 0.99
    eff_pf_ov = avg_pf_ov * ge_share
    wait_6d_s = tp["t_pf_s"] * eff_pf_ov
    if args.decode_mined:
        sa_, sb_ = med(c_off, "c1", "64k_code_frozen", "ms_per_step"), med(c_on, "c1", "64k_code_frozen", "ms_per_step")
        if sa_ and sb_:
            wait_6d_s += tp["t_dec_s"] * ((sb_ - sa_) / sa_)
    tf_6d = tp["uncached_tokens"] * (tf92 / 92736.0) * ge_share
    lines.append(
        f"| Real 6-Day History ({tp['prompt_tokens']/1e9:.2f}B in / {tp['output_tokens']/1e6:.1f}M out)†{turn_tag} "
        f"| {tp['t_tot_s']/3600:.2f} hrs ({tp['t_pf_s']/3600:.1f}h PF / {tp['t_dec_s']/3600:.1f}h out) "
        f"| {(tp['t_tot_s']+wait_6d_s)/3600:.2f} hrs "
        f"| +{eff_pf_ov*100:.1f}% PF / +{wait_6d_s/tp['t_tot_s']*100:.2f}% total (+{wait_6d_s/60:.1f} m) "
        f"| {tf_6d:,.0f} TF (98.1%) | {fmt_wait_pay(tf_6d, wait_6d_s, usd_per_tf)} |"
    )

    # Section 2: Historical release progression
    releases = list(HISTORICAL_RELEASES)
    known = {r[0] for r in releases}
    if rel not in known:
        releases.append((rel, str(c_off_p), str(c_on_p), str(sd_off_p), str(sd_on_p), bool(args.decode_mined)))

    lines.append(f"\n## 2. Historical Release Progression (v0.3.4 -> {releases[-1][0]}, Each vs Its Own Same-Session OFF)\n")
    lines.append("| Release | 92K TTFT | 64K Prefill | C=8 64K Burst | C=8 Mixed | Output Decode | 6-Day Weighted (As Shipped) | 6-Day Weighted (Prefill-Only) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    ms60_a = json.loads((BENCH / "v060_msstep_mia_v17_off.json").read_text())
    ms60_b = json.loads((BENCH / "v060_msstep_pearl_v060_on.json").read_text())

    for ver, ca, cb, sa, sb, dec_mined in releases:
        t_pct = p_pct = m_pct = pf64_pct = d_pct = None
        if ca and cb:
            a = json.loads(resolve_path(ca).read_text())
            b = json.loads(resolve_path(cb).read_text())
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
            a = json.loads(resolve_path(sa).read_text())
            b = json.loads(resolve_path(sb).read_text())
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

        pf_eff = t_pct if t_pct is not None else pf64_pct
        ge = tp["ge256_share"] if not dec_mined else 0.99
        w_pf_only = tp["w_pf"] * (pf_eff * ge)
        if not dec_mined:
            w_shipped = w_pf_only
            d_str = "off (0 TF)‡"
        else:
            w_shipped = tp["w_pf"] * (pf_eff * ge) + tp["w_dec"] * d_pct
            d_str = f"{d_pct:+.2f}%"
        f = lambda x: f"{x:+.2f}%" if x is not None else "—"
        lines.append(f"| {ver} | {f(t_pct)} | {f(pf64_pct)} | {f(p_pct)} | {f(m_pct)} | {d_str} | {w_shipped:+.2f}% | {w_pf_only:+.2f}% |")

    lines.append("\n*Notes:*")
    lines.append("- *Zero-mining (`0 TF`) decode-only rows are intentionally omitted from Table 1.*")
    lines.append("- *‡ Decode/output mining is OFF (`PEARL_DECODE_MINE=0`, live default): `0 TF` mined and `0.00 ms` tax during output generation, retaining `98.1%` of real-world inference PoUW FLOPs from input prefill.*")
    lines.append(
        f"- *† Real 6-Day History (`benchmarks/dgx_6day_traffic_profile.json`, `{tp['window']}`): "
        f"`{tp['prompt_tokens']/1e6:,.1f}M` input tokens @ `{tp['cache_hit_pct']:.2f}%` prefix cache hit = "
        f"`{tp['uncached_tokens']/1e6:,.1f}M` uncached input + `{tp['output_tokens']/1e6:.2f}M` output tokens @ "
        f"`{tp['avg_decode_tok_s']:.1f} tok/s` avg (`{tp['w_pf']*100:.1f}%` prefill / `{tp['w_dec']*100:.1f}%` output GPU time; "
        f"prefill-only mines `{tp['ge256_share']*100:.0f}%` of uncached input via `MIN_M=64`, earlier releases `~99%`). "
        f"Priced at `${tp['prl_30d_avg_usd']:.2f}/PRL` 30d avg (`${tp['usd_per_1m_tf']:.4f} / 1M TF`, mainnet-equiv. V4).*"
    )

    return "\n".join(lines) + "\n", warnings


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Default pearl_dgx_mining benchmark & historical progression report")
    ap.add_argument("--release", default="v0.11.0", help="Release label for Table 1 (default: v0.11.0)")
    ap.add_argument("--sparkdash-off", default="v0110_ds41fast_sparkdash_ai_off.json")
    ap.add_argument("--sparkdash-on", default="v0110_ds41fast_sparkdash_pearl_on.json")
    ap.add_argument("--c1c8-off", default="v0110_ds41fast_c1c8_ai_off.json")
    ap.add_argument("--c1c8-on", default="v0110_ds41fast_c1c8_pearl_on.json")
    ap.add_argument("--idle-tfs", type=float, default=744.2, help="4x exclusive V4 idle TF/s (0 to omit)")
    ap.add_argument("--decode-mined", action="store_true", help="Set if decode mining was enabled in the tested release")
    ap.add_argument("--profile", default="dgx_6day_traffic_profile.json", help="Real traffic profile JSON")
    ap.add_argument("--strict-tf", action="store_true", help="Exit non-zero if TF coverage audit flags a regression")
    ap.add_argument("--out", default="", help="Optional output markdown file path")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    md, warnings = build_report(args)
    if args.out:
        Path(args.out).write_text(md)
    sys.stdout.write(md)
    for w in warnings:
        sys.stderr.write(f"[WARN] {w}\n")
    if args.strict_tf and warnings:
        sys.exit(2)


if __name__ == "__main__":
    main()
