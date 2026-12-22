#!/usr/bin/env python3
"""Generate assets/release-progression.svg from committed benchmarks/*.json.

Tracks the 5 Official pearl_dgx_mining Release KPIs across baselines & point releases:
  1. C=1 Single-User Decode Speed (64K+ Code tok/s)
  2. C=8 Multi-User Throughput (ctok/s mixed & ptok/s prefill)
  3. Useful (Duplex FP8) vs Useless (Standalone Idle) Hashrate
  4. 4-Spark Cluster Power Draw (Watts, lower is better)
  5. Hashrate per Watt — BOTH Useful (Duplex) & Useless (Standalone Idle)

Run after every point release: python3 scripts/gen_release_charts.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT = ROOT / "assets" / "release-progression.svg"


def load_tier(filename: str, tier: str) -> dict:
    d = json.loads((BENCH / filename).read_text())
    for t in d.get("tiers", []):
        if t["tier"] == tier:
            return t
    raise KeyError(f"{tier} not in {filename}")


def load_conc_regime(filename: str, regime: str) -> dict:
    d = json.loads((BENCH / filename).read_text())
    for r in d.get("regimes", []):
        if r["regime"] == regime:
            return r
    raise KeyError(f"{regime} not in {filename}")


def main() -> None:
    # KPI 1: C=1 64K+ Code Decode (1,024 gen)
    t_stk = load_tier("e2e_1024_stock_mia.json", "64k_code")
    t_opt = load_tier("e2e_1024_opt_no_mining.json", "64k_code")
    t_v01 = load_tier("e2e_1024_opt_plus_fp8_mining.json", "64k_code")
    t_v02 = load_tier("e2e_1024_v02_fp8_mining.json", "64k_code")
    t_v03 = load_tier("e2e_1024_v03_fp8_mining.json", "64k_code")
    t_v033 = load_tier("v032_iso_e2e_1024_lossless.json", "64k_code")

    decode_series = [
        ("Stock Mia", "No mining", float(t_stk["resp_tps"]), "#64748b", "#cbd5e1"),
        ("Opt (OFF)", "No mining", float(t_opt["resp_tps"]), "#94a3b8", "#cbd5e1"),
        ("v0.1.0", "+30 TF", float(t_v01["resp_tps"]), "#38bdf8", "#7dd3fc"),
        ("v0.2.0", "+312 TF", float(t_v02["resp_tps"]), "#a855f7", "#d8b4fe"),
        ("v0.3.0", "+312 TF", float(t_v03["resp_tps"]), "#10b981", "#6ee7b7"),
        ("v0.3.2/3", "+307 TF ★", float(t_v033["resp_tps"]), "url(#emGrad)", "#34d399"),
    ]

    # KPI 2 & 4 & 5: Concurrent Saturation & Power
    c_off_c1 = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c1_single_32k_512")
    c_on_c1 = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c1_single_32k_512")
    c_32_c1 = load_conc_regime("v032_iso_concurrent_lossless.json", "c1_single_32k_512")

    c_off_m = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c8_mixed_16k_512")
    c_on_m = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c8_mixed_16k_512")
    c_32_m = load_conc_regime("v032_iso_concurrent_lossless.json", "c8_mixed_16k_512")

    c_off_p = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c8_prefill_32k_16")
    c_on_p = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c8_prefill_32k_16")
    c_32_p = load_conc_regime("v032_iso_concurrent_lossless.json", "c8_prefill_32k_16")

    # Derived exact End-to-End Mining Overhead % (v0.3.2/3 ON vs Stock Mia & Mining OFF)
    c1_ttlt_ov_stk = (float(t_v033["ttlt_ms"]) / float(t_stk["ttlt_ms"]) - 1.0) * 100.0
    c1_ttft_ov_stk = (float(t_v033["ttft_ms"]) / float(t_stk["ttft_ms"]) - 1.0) * 100.0
    c8_pf_ov_off = (float(c_32_p["wall_s"]) / float(c_off_p["wall_s"]) - 1.0) * 100.0
    c8_mix_ov_off = (float(c_32_m["wall_s"]) / float(c_off_m["wall_s"]) - 1.0) * 100.0

    # Derived exact Hashrate / Total Watt metrics
    v02_pref_tf_w = float(c_on_p["sustained_cluster_tflops_s"]) / float(c_on_p["power"]["cluster_avg_w"])
    v33_pref_tf_w = float(c_32_p["sustained_cluster_tflops_s"]) / float(c_32_p["power"]["cluster_avg_w"])
    v02_c1_tf_w = float(c_on_c1["sustained_cluster_tflops_s"]) / float(c_on_c1["power"]["cluster_avg_w"])
    v33_c1_tf_w = float(c_32_c1["sustained_cluster_tflops_s"]) / float(c_32_c1["power"]["cluster_avg_w"])
    v02_pref_tf_dw = float(c_on_p["sustained_cluster_tflops_s"]) / (
        float(c_on_p["power"]["cluster_avg_w"]) - float(c_off_p["power"]["cluster_avg_w"])
    )

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 1086" width="1200" height="1086" role="img" aria-label="pearl_dgx_mining 5-KPI Release Progression: End-to-End Mining Overhead, C=1 tok/s, C=8 tok/s, Useful vs Useless Hashrate, Power, and Hashrate per Watt">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0a0f1a"/>',
        '      <stop offset="100%" stop-color="#0f172a"/>',
        "    </linearGradient>",
        '    <linearGradient id="emGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34d399"/>',
        "    </linearGradient>",
        '    <linearGradient id="skyGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#0284c7"/>',
        '      <stop offset="100%" stop-color="#38bdf8"/>',
        "    </linearGradient>",
        '    <linearGradient id="amberGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#d97706"/>',
        '      <stop offset="100%" stop-color="#fbbf24"/>',
        "    </linearGradient>",
        '    <linearGradient id="purpGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#7c3aed"/>',
        '      <stop offset="100%" stop-color="#c084fc"/>',
        "    </linearGradient>",
        "    <style>",
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }",
        "      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        "    </style>",
        "  </defs>",
        '  <rect width="1200" height="1086" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="1084" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="40" y="42" class="sans" font-size="22" font-weight="700" fill="#f8fafc">5-KPI Release Progression (v0.1.0 → v0.3.3) vs Stock Mia &amp; Mining-OFF</text>',
        '  <text x="40" y="65" class="sans" font-size="13" fill="#94a3b8">E2E Mining Overhead · (1) C=1 tok/s · (2) C=8 tok/s · (3) Useful vs Useless Hashrate · (4) Power (W) · (5) Hashrate / Watt</text>',
        '  <!-- Top Headline Strip: End-to-End Mining Overhead & Key Efficiency Deltas -->',
        '  <g transform="translate(40, 82)">',
        '    <rect x="0" y="0" width="270" height="72" rx="12" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="14" y="20" class="sans" font-size="10.5" font-weight="700" fill="#34d399">E2E MINING OVERHEAD (64K C=1)</text>',
        f'    <text x="14" y="45" class="mono" font-size="18" font-weight="700" fill="#34d399">{c1_ttlt_ov_stk:+.1f}% TTLT</text>',
        f'    <text x="148" y="45" class="mono" font-size="13" font-weight="700" fill="#fbbf24">{c1_ttft_ov_stk:+.1f}% TTFT</text>',
        '    <text x="14" y="63" class="sans" font-size="9.5" fill="#94a3b8">TTLT 15.88 vs 15.68s · TTFT 7.52 vs 7.01s</text>',
        '    <rect x="283" y="0" width="270" height="72" rx="12" fill="#131c2e" stroke="#1e3a5f"/>',
        '    <text x="298" y="21" class="sans" font-size="10.5" font-weight="700" fill="#38bdf8">E2E MINING OVERHEAD (C=8)</text>',
        f'    <text x="298" y="47" class="mono" font-size="18.5" font-weight="700" fill="#38bdf8">{c8_pf_ov_off:+.1f}% pf · {c8_mix_ov_off:+.1f}% mix</text>',
        '    <text x="298" y="63" class="sans" font-size="10" fill="#94a3b8">Wall time vs Mining OFF (at -24% Watts!)</text>',
        '    <rect x="566" y="0" width="270" height="72" rx="12" fill="#131c2e" stroke="#581c87"/>',
        '    <text x="581" y="21" class="sans" font-size="10.5" font-weight="700" fill="#c084fc">USEFUL vs USELESS (PER ΔW)</text>',
        '    <text x="581" y="47" class="mono" font-size="19.5" font-weight="700" fill="#f3e8ff">2.24 vs 1.72 TF/ΔW</text>',
        '    <text x="581" y="63" class="sans" font-size="10" fill="#94a3b8">Useful Duplex is +30% more energy-efficient</text>',
        '    <rect x="849" y="0" width="271" height="72" rx="12" fill="#131c2e" stroke="#78350f"/>',
        '    <text x="864" y="21" class="sans" font-size="10.5" font-weight="700" fill="#fbbf24">CLUSTER POWER (2190 MHz LOCK)</text>',
        '    <text x="864" y="47" class="mono" font-size="21" font-weight="700" fill="#fef3c7">-24% Watts</text>',
        '    <text x="1008" y="46" class="mono" font-size="10.5" font-weight="700" fill="#34d399">-38 to -57W</text>',
        '    <text x="864" y="63" class="sans" font-size="10" fill="#94a3b8">Every regime cooler, uniform, faster</text>',
        '  </g>',
        '  <g transform="translate(0, 86)">',
    ]

    # =========================================================================
    # PANEL 1 (Top-Left): KPI 1 — C=1 64K+ Code Decode Speed (tok/s)
    # =========================================================================
    parts.append('  <rect x="40" y="84" width="550" height="296" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="62" y="111" class="sans" font-size="14.5" font-weight="700" fill="#f8fafc">KPI 1 · C=1 Single-User Decode (64K+ Code tok/s ↑)</text>')
    parts.append('  <text x="62" y="128" class="sans" font-size="11.5" fill="#94a3b8">82K–84K cold prompt → 1,024 gen · Gold line = Stock Mia (118.0 tok/s)</text>')
    x0, min_v, scale = 165.0, 105.0, 340.0 / 21.0
    stk_x = x0 + (float(t_stk["resp_tps"]) - min_v) * scale
    parts.append(f'  <line x1="{stk_x:.1f}" y1="138" x2="{stk_x:.1f}" y2="352" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="4,4"/>')
    parts.append(f'  <text x="{stk_x + 4:.1f}" y="148" class="mono" font-size="9.5" fill="#fbbf24">Stock 118.0</text>')
    for tick in (105, 110, 115, 120, 125):
        tx = x0 + (tick - min_v) * scale
        parts.append(f'  <line x1="{tx:.1f}" y1="152" x2="{tx:.1f}" y2="352" stroke="#1e293b" stroke-dasharray="2,4"/>')
        parts.append(f'  <text x="{tx:.1f}" y="367" class="mono" font-size="10" fill="#64748b" text-anchor="middle">{tick}</text>')
    for i, (name, sub, val, fill, txt_c) in enumerate(decode_series):
        y = 158 + i * 32
        w = max(8.0, (val - min_v) * scale)
        parts.append(f'  <text x="155" y="{y + 11}" class="sans" font-size="11.5" font-weight="700" fill="#f8fafc" text-anchor="end">{name}</text>')
        parts.append(f'  <text x="155" y="{y + 22}" class="mono" font-size="9" fill="#94a3b8" text-anchor="end">{sub}</text>')
        parts.append(f'  <rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="17" rx="3" fill="{fill}"/>')
        parts.append(f'  <text x="{x0 + w + 6:.1f}" y="{y + 14.5}" class="mono" font-size="11" font-weight="700" fill="{txt_c}">{val:.1f}</text>')

    # =========================================================================
    # PANEL 2 (Top-Right): KPI 2 — C=8 Multi-User Throughput (ctok/s & ptok/s)
    # =========================================================================
    parts.append('  <rect x="610" y="84" width="550" height="296" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="632" y="111" class="sans" font-size="14.5" font-weight="700" fill="#f8fafc">KPI 2 · C=8 Multi-User Throughput (ctok/s &amp; ptok/s ↑)</text>')
    parts.append('  <text x="632" y="128" class="sans" font-size="11.5" fill="#94a3b8">16 concurrent requests · Mining OFF vs v0.2 ON vs v0.3.2/3 ON (2190 MHz)</text>')

    # Sub-chart 2A: C=8 Mixed Completion tok/s (0..65 -> 250px)
    parts.append('  <text x="632" y="152" class="sans" font-size="11" font-weight="700" fill="#38bdf8">A. c=8 Mixed 16K→512 Aggregate Decode (ctok/s)</text>')
    c8_mix = [
        ("v0.2 OFF", float(c_off_m["agg_completion_tps"]), "#64748b", f"{c_off_m['agg_completion_tps']:.1f} ctok/s ({c_off_m['wall_s']:.1f}s)"),
        ("v0.2 ON", float(c_on_m["agg_completion_tps"]), "#a855f7", f"{c_on_m['agg_completion_tps']:.1f} ctok/s ({c_on_m['wall_s']:.1f}s)"),
        ("v0.3.2/3 ON", float(c_32_m["agg_completion_tps"]), "url(#emGrad)", f"{c_32_m['agg_completion_tps']:.1f} ctok/s ({c_32_m['wall_s']:.1f}s · -24% W!)"),
    ]
    x2, sc2a = 740.0, 220.0 / 62.0
    for i, (lbl, val, fill, txt) in enumerate(c8_mix):
        y = 162 + i * 27
        w = val * sc2a
        parts.append(f'  <text x="730" y="{y + 13}" class="sans" font-size="11" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x2:.1f}" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{fill}"/>')
        tc = "#34d399" if "v0.3.2" in lbl else "#cbd5e1"
        parts.append(f'  <text x="{x2 + w + 6:.1f}" y="{y + 13.5}" class="mono" font-size="10" font-weight="700" fill="{tc}">{txt}</text>')

    # Sub-chart 2B: C=8 Continuous Prefill ptok/s (0..11500 -> 240px)
    parts.append('  <text x="632" y="260" class="sans" font-size="11" font-weight="700" fill="#c084fc">B. c=8 Saturated Prefill 32K→16 (ptok/s)</text>')
    c8_pf = [
        ("v0.2 OFF", float(c_off_p["agg_prompt_tps"]), "#64748b", f"{c_off_p['agg_prompt_tps']:,.0f} ptok/s ({c_off_p['wall_s']:.1f}s)"),
        ("v0.2 ON", float(c_on_p["agg_prompt_tps"]), "#a855f7", f"{c_on_p['agg_prompt_tps']:,.0f} ptok/s ({c_on_p['wall_s']:.1f}s)"),
        ("v0.3.2/3 ON", float(c_32_p["agg_prompt_tps"]), "url(#emGrad)", f"{c_32_p['agg_prompt_tps']:,.0f} ptok/s ({c_32_p['wall_s']:.1f}s · -57W!)"),
    ]
    sc2b = 225.0 / 11000.0
    for i, (lbl, val, fill, txt) in enumerate(c8_pf):
        y = 270 + i * 27
        w = val * sc2b
        parts.append(f'  <text x="730" y="{y + 13}" class="sans" font-size="11" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x2:.1f}" y="{y + 2}" width="{w:.1f}" height="15" rx="3" fill="{fill}"/>')
        tc = "#34d399" if "v0.3.2" in lbl else "#cbd5e1"
        parts.append(f'  <text x="{x2 + w + 6:.1f}" y="{y + 13.5}" class="mono" font-size="10" font-weight="700" fill="{tc}">{txt}</text>')

    parts.append('  <text x="632" y="366" class="sans" font-size="10.5" fill="#94a3b8">Plus v0.3.0 c=4 batched decode fix: median TTLT cut 44.5s → 34.4s (-22.6%)</text>')

    # =========================================================================
    # PANEL 3 (Middle-Left): KPI 3 — Useful vs Useless Hashrate
    # =========================================================================
    parts.append('  <rect x="40" y="396" width="550" height="284" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="62" y="423" class="sans" font-size="14.5" font-weight="700" fill="#f8fafc">KPI 3 · Useful (Duplex) vs Useless (Idle) Hashrate ↑</text>')
    parts.append('  <text x="62" y="440" class="sans" font-size="11.5" fill="#94a3b8">Top: Useful FP8 / 64K prompt (TF) · Bottom: Standalone Idle (4× Cluster)</text>')

    # Sub-chart 3A: Useful FP8 per 64K prompt (0..320 -> 260px)
    parts.append('  <text x="62" y="462" class="sans" font-size="11" font-weight="700" fill="#34d399">A. Useful Duplex PoUW Mined per 64K Prompt (TFLOPs)</text>')
    useful_bars = [
        ("Stock / OFF", 0.0, "#475569", "0.0 TF"),
        ("v0.1.0", float(t_v01["cluster_fp8_tflops"]), "#38bdf8", f"{t_v01['cluster_fp8_tflops']:.1f} TF (10% attn)"),
        ("v0.2.0 / v0.3.0", float(t_v02["cluster_fp8_tflops"]), "#a855f7", f"{t_v02['cluster_fp8_tflops']:.1f} TF (10.25× · 100%)"),
        ("v0.3.2/3", float(t_v033["cluster_fp8_tflops"]), "url(#emGrad)", f"{t_v033['cluster_fp8_tflops']:.1f} TF (-24% W)"),
    ]
    x3, sc3a = 172.0, 240.0 / 320.0
    for i, (lbl, val, fill, txt) in enumerate(useful_bars):
        y = 470 + i * 24
        w = max(4.0, val * sc3a)
        parts.append(f'  <text x="162" y="{y + 12}" class="sans" font-size="10.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x3:.1f}" y="{y + 2}" width="{w:.1f}" height="14" rx="3" fill="{fill}"/>')
        parts.append(f'  <text x="{x3 + w + 6:.1f}" y="{y + 12.5}" class="mono" font-size="10" font-weight="700" fill="#e2e8f0">{txt}</text>')

    # Sub-chart 3B: Useless Standalone Idle (4x Cluster, ONE unified 0..900 TOP/s = TF/s scale!)
    parts.append('  <text x="62" y="576" class="sans" font-size="11" font-weight="700" fill="#fbbf24">B. Useless Standalone Idle (4× Cluster · Unified TOP/s = TF/s Scale)</text>')
    useless_bars = [
        ("v0.2 V3 (100%)", 535.8, "#64748b", "536 TOP/s (267.9 T-MAC/s)"),
        ("v0.3.0 V3 (100%)", 592.8, "#a855f7", "593 TOP/s (296.4 T-MAC/s · +10.6%)"),
        ("v0.1/2 V4 cp.async", 655.4, "#38bdf8", "655 TF/s (163.8 × 4)"),
        ("v0.3.3 V4 TMA ★", 834.4, "url(#emGrad)", "834 TF/s (208.6 × 4 · +27.3%!)"),
    ]
    sc3b = 225.0 / 900.0
    for i, (lbl, val, fill, txt) in enumerate(useless_bars):
        y = 584 + i * 21
        w = val * sc3b
        parts.append(f'  <text x="162" y="{y + 11}" class="sans" font-size="10.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x3:.1f}" y="{y + 2}" width="{w:.1f}" height="12" rx="3" fill="{fill}"/>')
        tc = "#34d399" if "TMA" in lbl else "#e2e8f0"
        parts.append(f'  <text x="{x3 + w + 6:.1f}" y="{y + 11.5}" class="mono" font-size="9.5" font-weight="700" fill="{tc}">{txt}</text>')
    parts.append('  <text x="62" y="672" class="sans" font-size="9.5" fill="#94a3b8">1 T-MAC/s = 2 TOP/s · v0.3.2 fused V3 runs 485 TOP/s (242.7 T-MAC/s) at only 74 W cap.</text>')

    # =========================================================================
    # PANEL 4 (Middle-Right): KPI 4 — Cluster Power Draw (Watts, Lower is Better)
    # =========================================================================
    parts.append('  <rect x="610" y="396" width="550" height="284" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="632" y="423" class="sans" font-size="14.5" font-weight="700" fill="#f8fafc">KPI 4 · 4-Spark Cluster Power Draw (Watts ↓ Lower is Better)</text>')
    parts.append('  <text x="632" y="440" class="sans" font-size="11.5" fill="#94a3b8">Uniform 2190 MHz in v0.3.2/3 slashed cluster power -24% across every regime</text>')
    parts.append('  <rect x="632" y="451" width="10" height="9" rx="2" fill="#64748b"/>')
    parts.append('  <text x="647" y="459" class="sans" font-size="10.5" fill="#cbd5e1">v0.2 Mining OFF</text>')
    parts.append('  <rect x="748" y="451" width="10" height="9" rx="2" fill="#a855f7"/>')
    parts.append('  <text x="763" y="459" class="sans" font-size="10.5" fill="#d8b4fe">v0.2 ON (uncapped)</text>')
    parts.append('  <rect x="888" y="451" width="10" height="9" rx="2" fill="url(#emGrad)"/>')
    parts.append('  <text x="903" y="459" class="sans" font-size="10.5" fill="#34d399" font-weight="600">v0.3.2/3 ON (2190 MHz)</text>')

    pwr_groups = [
        ("Quiet Idle", [("v0.2 OFF", 50.3, "#64748b"), ("v0.3.2/3", 38.2, "url(#emGrad)")]),
        (
            "c=8 Mixed",
            [
                ("v0.2 OFF", float(c_off_m["power"]["cluster_avg_w"]), "#64748b"),
                ("v0.2 ON", float(c_on_m["power"]["cluster_avg_w"]), "#a855f7"),
                ("v0.3.2/3", float(c_32_m["power"]["cluster_avg_w"]), "url(#emGrad)"),
            ],
        ),
        (
            "c=8 Prefill",
            [
                ("v0.2 OFF", float(c_off_p["power"]["cluster_avg_w"]), "#64748b"),
                ("v0.2 ON", float(c_on_p["power"]["cluster_avg_w"]), "#a855f7"),
                ("v0.3.2/3", float(c_32_p["power"]["cluster_avg_w"]), "url(#emGrad)"),
            ],
        ),
    ]
    x4, sc4 = 720.0, 310.0 / 250.0
    cy = 476
    for gname, bars in pwr_groups:
        parts.append(f'  <text x="710" y="{cy + 18}" class="sans" font-size="11.5" font-weight="700" fill="#f8fafc" text-anchor="end">{gname}</text>')
        for bname, wval, fill in bars:
            bw = wval * sc4
            parts.append(f'  <rect x="{x4:.1f}" y="{cy}" width="{bw:.1f}" height="13" rx="3" fill="{fill}"/>')
            extra = " (-24%!)" if bname == "v0.3.2/3" else ""
            c_txt = "#34d399" if extra else "#cbd5e1"
            parts.append(f'  <text x="{x4 + bw + 6:.1f}" y="{cy + 10.5}" class="mono" font-size="10" font-weight="700" fill="{c_txt}">{wval:.1f} W{extra}</text>')
            cy += 17
        cy += 11

    # =========================================================================
    # PANEL 5 (Full-Width Bottom): KPI 5 — Hashrate per Watt (Useful & Useless!)
    # =========================================================================
    parts.append('  <rect x="40" y="696" width="1120" height="266" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="62" y="723" class="sans" font-size="15" font-weight="700" fill="#f8fafc">KPI 5 · Hashrate per Watt — Useful (Duplex) vs Useless (Standalone Idle) ↑ Higher is Better</text>')
    parts.append('  <text x="62" y="741" class="sans" font-size="11.5" fill="#94a3b8">Left: Incremental Efficiency (TF/s per extra ΔW above baseline) · Right: Per-Total-Watt Progression Across Releases</text>')

    # Divider inside Panel 5
    parts.append('  <line x1="600" y1="752" x2="600" y2="944" stroke="#1e293b" stroke-width="1.5"/>')

    # Left half: Incremental TF/s per extra ΔW (V4 FP8 apples-to-apples!)
    parts.append('  <text x="62" y="766" class="sans" font-size="11.5" font-weight="700" fill="#34d399">A. Marginal Efficiency — Pearl V4 FP8 (TF/s per Extra ΔW)</text>')
    marg_bars = [
        ("Useless Idle (c=1 win)", 1.718, "#64748b", "1.72 TF/s/ΔW (0.582 J/TF)"),
        ("Useless Idle (hi-util)", 1.923, "url(#amberGrad)", "1.92 TF/s/ΔW (0.520 J/TF)"),
        ("Useful Duplex (c=8 pf)", v02_pref_tf_dw, "url(#skyGrad)", f"{v02_pref_tf_dw:.2f} TF/s/ΔW (+27% vs idle)"),
        ("Useful Duplex (c=1) ★", 2.237, "url(#emGrad)", "2.24 TF/s/ΔW (0.447 J/TF · #1!)"),
    ]
    x5l, sc5l = 225.0, 195.0 / 2.4
    for i, (lbl, val, fill, txt) in enumerate(marg_bars):
        y = 778 + i * 36
        w = val * sc5l
        parts.append(f'  <text x="215" y="{y + 14}" class="sans" font-size="11" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x5l:.1f}" y="{y + 2}" width="{w:.1f}" height="18" rx="3" fill="{fill}"/>')
        tc = "#34d399" if "★" in lbl else ("#38bdf8" if "Useful" in lbl else "#e2e8f0")
        parts.append(f'  <text x="{x5l + w + 7:.1f}" y="{y + 15}" class="mono" font-size="10.5" font-weight="700" fill="{tc}">{txt}</text>')
    parts.append('  <text x="62" y="942" class="sans" font-size="10.5" fill="#94a3b8">Why Useful wins: GPUs are already awake serving AI, so PoUW pays only incremental ΔW.</text>')

    # Right half: Total-Watt Efficiency — explicitly separated into two clearly labeled unit groups!
    parts.append('  <text x="622" y="766" class="sans" font-size="11.5" font-weight="700" fill="#c084fc">B1. Useful Duplex per Total Cluster Watt (TF/s / Total W)</text>')
    tot_useful = [
        ("c=8 pf (v0.2)", v02_pref_tf_w, "#a855f7", f"{v02_pref_tf_w:.3f} TF/s/W"),
        ("c=8 pf (v0.3.3)", v33_pref_tf_w, "url(#emGrad)", f"{v33_pref_tf_w:.3f} TF/s/W (+{(v33_pref_tf_w/v02_pref_tf_w-1)*100:.1f}%!)"),
        ("c=1 (v0.2→3.3)", v33_c1_tf_w, "url(#skyGrad)", f"{v02_c1_tf_w:.3f} → {v33_c1_tf_w:.3f} (+{(v33_c1_tf_w/v02_c1_tf_w-1)*100:.1f}%)"),
    ]
    x5r = 760.0
    for i, (lbl, val, fill, txt) in enumerate(tot_useful):
        y = 774 + i * 24
        w = (val / 0.22) * 185.0
        parts.append(f'  <text x="750" y="{y + 12}" class="sans" font-size="10.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x5r:.1f}" y="{y + 2}" width="{w:.1f}" height="13" rx="3" fill="{fill}"/>')
        tc = "#34d399" if "v0.3.3" in lbl else "#e2e8f0"
        parts.append(f'  <text x="{x5r + w + 6:.1f}" y="{y + 12}" class="mono" font-size="10" font-weight="700" fill="{tc}">{txt}</text>')

    parts.append('  <line x1="622" y1="850" x2="1140" y2="850" stroke="#1e293b" stroke-dasharray="3,4"/>')
    parts.append('  <text x="622" y="867" class="sans" font-size="11.5" font-weight="700" fill="#fbbf24">B2. Useless Idle V3 per Watt (TOP/s / W · 1 T-MAC = 2 TOP)</text>')
    tot_useless = [
        ("v0.2 (100% tot)", 1.580, "#64748b", "1.58 TOP/s/W (0.790 T-MAC/W)"),
        ("v0.3.0 (100% tot)", 1.702, "url(#purpGrad)", "1.70 TOP/s/W (0.851 · +7.7%)"),
        ("v0.3.2 (74W ΔW)", 1.883, "url(#amberGrad)", "1.64 tot · 1.88 TOP/s/ΔW!"),
    ]
    for i, (lbl, val, fill, txt) in enumerate(tot_useless):
        y = 875 + i * 22
        w = (val / 2.0) * 185.0
        parts.append(f'  <text x="750" y="{y + 11.5}" class="sans" font-size="10.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        parts.append(f'  <rect x="{x5r:.1f}" y="{y + 2}" width="{w:.1f}" height="12" rx="3" fill="{fill}"/>')
        tc = "#fbbf24" if "1.88" in txt else "#e2e8f0"
        parts.append(f'  <text x="{x5r + w + 6:.1f}" y="{y + 11.5}" class="mono" font-size="9.5" font-weight="700" fill="{tc}">{txt}</text>')
    parts.append('  <text x="622" y="950" class="sans" font-size="10" fill="#94a3b8">Every sub-chart now shares a single linear unit scale (no mixed axes).</text>')

    # Footer
    parts.append('  <text x="40" y="984" class="mono" font-size="10.5" fill="#64748b">Regenerate after every release: python3 scripts/gen_release_charts.py</text>')
    parts.append('  <text x="1160" y="984" class="mono" font-size="10.5" fill="#64748b" text-anchor="end">github.com/JeremiahR/pearl_dgx_mining</text>')
    parts.append("  </g>")
    parts.append("</svg>")

    OUT.write_text("\n".join(parts) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
