#!/usr/bin/env python3
"""Generate two clean, airy, 3-second-readable SVG charts from benchmarks/*.json:
  1. assets/release-progression.svg     — AI Speed & End-to-End Mining Overhead (TTFT / TTLT)
  2. assets/efficiency-progression.svg  — Useful vs Useless Mining & Power / Hashrate-per-Watt

Run after every point release: python3 scripts/gen_release_charts.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_AI = ROOT / "assets" / "release-progression.svg"
OUT_EFF = ROOT / "assets" / "efficiency-progression.svg"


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


COMMON_DEFS = """  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0a0f1a"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
    <linearGradient id="emGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#059669"/>
      <stop offset="100%" stop-color="#34d399"/>
    </linearGradient>
    <linearGradient id="skyGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#0284c7"/>
      <stop offset="100%" stop-color="#38bdf8"/>
    </linearGradient>
    <linearGradient id="purpGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7c3aed"/>
      <stop offset="100%" stop-color="#c084fc"/>
    </linearGradient>
    <linearGradient id="amberGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#d97706"/>
      <stop offset="100%" stop-color="#fbbf24"/>
    </linearGradient>
    <style>
      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }
      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    </style>
  </defs>"""


def write_ai_chart() -> None:
    t_stk = load_tier("e2e_1024_stock_mia.json", "64k_code")
    t_opt = load_tier("e2e_1024_opt_no_mining.json", "64k_code")
    t_v02 = load_tier("e2e_1024_v02_fp8_mining.json", "64k_code")
    t_v03 = load_tier("e2e_1024_v03_fp8_mining.json", "64k_code")
    t_v33 = load_tier("v032_iso_e2e_1024_lossless.json", "64k_code")

    c_off_m = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c8_mixed_16k_512")
    c_33_m = load_conc_regime("v032_iso_concurrent_lossless.json", "c8_mixed_16k_512")
    c_off_p = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c8_prefill_32k_16")
    c_33_p = load_conc_regime("v032_iso_concurrent_lossless.json", "c8_prefill_32k_16")

    stk_ttft = float(t_stk["ttft_ms"]) / 1000.0
    stk_dec = (float(t_stk["ttlt_ms"]) - float(t_stk["ttft_ms"])) / 1000.0
    stk_ttlt = float(t_stk["ttlt_ms"]) / 1000.0

    our_ttft = float(t_v33["ttft_ms"]) / 1000.0
    our_dec = (float(t_v33["ttlt_ms"]) - float(t_v33["ttft_ms"])) / 1000.0
    our_ttlt = float(t_v33["ttlt_ms"]) / 1000.0

    ttlt_ov = (our_ttlt / stk_ttlt - 1.0) * 100.0
    dec_gain = (float(t_v33["resp_tps"]) / float(t_stk["resp_tps"]) - 1.0) * 100.0
    c8_pf_ov = (float(c_33_p["wall_s"]) / float(c_off_p["wall_s"]) - 1.0) * 100.0
    c8_mix_ov = (float(c_33_m["wall_s"]) / float(c_off_m["wall_s"]) - 1.0) * 100.0

    bars = [
        ("Stock Mia", float(t_stk["resp_tps"]), "#64748b", "#cbd5e1"),
        ("Mining OFF", float(t_opt["resp_tps"]), "#94a3b8", "#cbd5e1"),
        ("v0.2.0 ON", float(t_v02["resp_tps"]), "#a855f7", "#d8b4fe"),
        ("v0.3.0 ON", float(t_v03["resp_tps"]), "#38bdf8", "#7dd3fc"),
        ("v0.3.3 ON ★", float(t_v33["resp_tps"]), "url(#emGrad)", "#34d399"),
    ]

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" width="1200" height="500" role="img" aria-label="AI Speed and End-to-End Mining Overhead across releases">',
        COMMON_DEFS,
        '  <rect width="1200" height="500" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="498" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="44" y="48" class="sans" font-size="24" font-weight="700" fill="#f8fafc">1. AI Speed &amp; End-to-End Mining Overhead</text>',
        '  <text x="44" y="73" class="sans" font-size="14" fill="#94a3b8">Does mining slow down DeepSeek-V4.1-Flash on 4× DGX Sparks? Almost zero total delay — and faster decode.</text>',
        # Big 3-card hero strip
        '  <g transform="translate(44, 94)">',
        '    <rect x="0" y="0" width="356" height="82" rx="14" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="20" y="26" class="sans" font-size="12" font-weight="700" fill="#34d399">SINGLE-USER SPEED (64K CODE)</text>',
        f'    <text x="20" y="62" class="mono" font-size="28" font-weight="700" fill="#f8fafc">{float(t_v33["resp_tps"]):.1f} tok/s</text>',
        f'    <text x="220" y="60" class="mono" font-size="14" font-weight="700" fill="#34d399">{dec_gain:+.1f}% vs Stock</text>',
        '    <rect x="378" y="0" width="356" height="82" rx="14" fill="#131c2e" stroke="#1e3a5f"/>',
        '    <text x="398" y="26" class="sans" font-size="12" font-weight="700" fill="#38bdf8">TOTAL END-TO-END OVERHEAD (C=1)</text>',
        f'    <text x="398" y="62" class="mono" font-size="28" font-weight="700" fill="#38bdf8">{ttlt_ov:+.1f}%</text>',
        f'    <text x="515" y="60" class="sans" font-size="13.5" fill="#cbd5e1">({our_ttlt:.2f}s vs {stk_ttlt:.2f}s Stock)</text>',
        '    <rect x="756" y="0" width="356" height="82" rx="14" fill="#131c2e" stroke="#581c87"/>',
        '    <text x="776" y="26" class="sans" font-size="12" font-weight="700" fill="#c084fc">8-USER FLEET OVERHEAD (C=8)</text>',
        f'    <text x="776" y="60" class="mono" font-size="21" font-weight="700" fill="#f3e8ff">{c8_pf_ov:+.1f}% prefill · {c8_mix_ov:+.1f}% chat</text>',
        '    <text x="776" y="75" class="sans" font-size="11.5" fill="#94a3b8">vs Mining OFF — while running 24% cooler</text>',
        '  </g>',
        # Left card: Decode speed progression
        '  <rect x="44" y="198" width="540" height="264" rx="14" fill="#111827" stroke="#1e293b"/>',
        '  <text x="68" y="230" class="sans" font-size="16" font-weight="700" fill="#f8fafc">64K Code Decode Speed Across Releases (tok/s ↑)</text>',
    ]

    x0, min_v, sc = 178.0, 110.0, 310.0 / 15.0
    stk_x = x0 + (float(t_stk["resp_tps"]) - min_v) * sc
    p.append(f'  <line x1="{stk_x:.1f}" y1="246" x2="{stk_x:.1f}" y2="438" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="4,4"/>')
    for i, (lbl, val, fill, tc) in enumerate(bars):
        y = 252 + i * 38
        w = max(10.0, (val - min_v) * sc)
        p.append(f'  <text x="166" y="{y + 17}" class="sans" font-size="13" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="22" rx="5" fill="{fill}"/>')
        p.append(f'  <text x="{x0 + w + 10:.1f}" y="{y + 18}" class="mono" font-size="13.5" font-weight="700" fill="{tc}">{val:.1f}</text>')

    # Right card: Stacked TTFT + Decode = TTLT visual comparison
    p.append('  <rect x="616" y="198" width="540" height="264" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append('  <text x="640" y="230" class="sans" font-size="16" font-weight="700" fill="#f8fafc">Where Time Goes: First Token (TTFT) + Decode = Total</text>')
    # Legend
    p.append('  <rect x="640" y="246" width="14" height="12" rx="3" fill="url(#skyGrad)"/>')
    p.append('  <text x="660" y="256" class="sans" font-size="12.5" fill="#cbd5e1">Time to First Token (Prefill)</text>')
    p.append('  <rect x="850" y="246" width="14" height="12" rx="3" fill="url(#emGrad)"/>')
    p.append('  <text x="870" y="256" class="sans" font-size="12.5" fill="#cbd5e1">Generating 1,024 Tokens</text>')

    xr, scr = 640.0, 420.0 / 17.5
    # Bar 1: Stock Mia
    y1 = 290
    w1_a, w1_b = stk_ttft * scr, stk_dec * scr
    p.append(f'  <text x="640" y="{y1 - 8}" class="sans" font-size="13.5" font-weight="700" fill="#cbd5e1">Stock Mia (0 TF mined)</text>')
    p.append(f'  <rect x="{xr:.1f}" y="{y1}" width="{w1_a:.1f}" height="32" rx="5" fill="#475569"/>')
    p.append(f'  <text x="{xr + w1_a/2:.1f}" y="{y1 + 21}" class="mono" font-size="12.5" font-weight="700" fill="#f8fafc" text-anchor="middle">{stk_ttft:.2f}s TTFT</text>')
    p.append(f'  <rect x="{xr + w1_a + 3:.1f}" y="{y1}" width="{w1_b:.1f}" height="32" rx="5" fill="#64748b"/>')
    p.append(f'  <text x="{xr + w1_a + 3 + w1_b/2:.1f}" y="{y1 + 21}" class="mono" font-size="12.5" font-weight="700" fill="#f8fafc" text-anchor="middle">{stk_dec:.2f}s decode</text>')
    p.append(f'  <text x="{xr + w1_a + w1_b + 12:.1f}" y="{y1 + 21}" class="mono" font-size="14" font-weight="700" fill="#cbd5e1">{stk_ttlt:.2f}s</text>')

    # Bar 2: v0.3.3 Mining ON
    y2 = 360
    w2_a, w2_b = our_ttft * scr, our_dec * scr
    p.append(f'  <text x="640" y="{y2 - 8}" class="sans" font-size="13.5" font-weight="700" fill="#34d399">v0.3.3 + Mining ON (307 TF mined)</text>')
    p.append(f'  <rect x="{xr:.1f}" y="{y2}" width="{w2_a:.1f}" height="32" rx="5" fill="url(#skyGrad)"/>')
    p.append(f'  <text x="{xr + w2_a/2:.1f}" y="{y2 + 21}" class="mono" font-size="12.5" font-weight="700" fill="#0a0f1a" text-anchor="middle">{our_ttft:.2f}s TTFT</text>')
    p.append(f'  <rect x="{xr + w2_a + 3:.1f}" y="{y2}" width="{w2_b:.1f}" height="32" rx="5" fill="url(#emGrad)"/>')
    p.append(f'  <text x="{xr + w2_a + 3 + w2_b/2:.1f}" y="{y2 + 21}" class="mono" font-size="12.5" font-weight="700" fill="#0a0f1a" text-anchor="middle">{our_dec:.2f}s decode</text>')
    p.append(f'  <text x="{xr + w2_a + w2_b + 12:.1f}" y="{y2 + 21}" class="mono" font-size="14" font-weight="700" fill="#34d399">{our_ttlt:.2f}s</text>')

    p.append('  <text x="640" y="424" class="sans" font-size="12.5" fill="#cbd5e1">Mining adds +0.51s to first token — faster decode wins back -0.32s.</text>')
    p.append('  <text x="640" y="443" class="sans" font-size="12.5" font-weight="700" fill="#34d399">Net end-to-end difference: +0.19 seconds (+1.2%).</text>')
    p.append("</svg>")
    OUT_AI.write_text("\n".join(p) + "\n")
    print(f"Wrote {OUT_AI} ({OUT_AI.stat().st_size} bytes)")


def write_efficiency_chart() -> None:
    t_v01 = load_tier("e2e_1024_opt_plus_fp8_mining.json", "64k_code")
    t_v35 = load_tier("v035_shared_e2e.json", "64k_code")
    c_on_p = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c8_prefill_32k_16")
    c_35_p = load_conc_regime("v035_shared_conc.json", "c8_prefill_32k_16")
    c_on_m = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c8_mixed_16k_512")
    c_35_m = load_conc_regime("v035_shared_conc.json", "c8_mixed_16k_512")
    idle_v34 = json.loads((BENCH / "v034_tma1_idle75.json").read_text())

    v02_tf_w = float(c_on_p["sustained_cluster_tflops_s"]) / float(c_on_p["power"]["cluster_avg_w"])
    v35_tf_w = float(c_35_p["sustained_cluster_tflops_s"]) / float(c_35_p["power"]["cluster_avg_w"])
    tf_w_gain = (v35_tf_w / v02_tf_w - 1.0) * 100.0

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500" width="1200" height="500" role="img" aria-label="Mining Output, Power Savings, and Hashrate per Watt across releases through v0.3.5">',
        COMMON_DEFS,
        '  <rect width="1200" height="500" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="498" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="44" y="48" class="sans" font-size="24" font-weight="700" fill="#f8fafc">2. Mining Output, Power Savings &amp; Hashrate per Watt</text>',
        '  <text x="44" y="73" class="sans" font-size="14" fill="#94a3b8">12.7× more useful PoUW (387 TF), +18.7% live V3 TMA idle (1.829 TOP/s/W), 24% less power — Useful beats Idle by +30% per ΔW.</text>',
        # Big 3-card hero strip
        '  <g transform="translate(44, 94)">',
        '    <rect x="0" y="0" width="356" height="82" rx="14" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="20" y="26" class="sans" font-size="12" font-weight="700" fill="#34d399">USEFUL PoUW PER 64K PROMPT</text>',
        f'    <text x="20" y="62" class="mono" font-size="28" font-weight="700" fill="#34d399">{float(t_v35["cluster_fp8_tflops"]):.0f} TF</text>',
        f'    <text x="152" y="60" class="sans" font-size="13.5" fill="#cbd5e1">up from {float(t_v01["cluster_fp8_tflops"]):.0f} TF (12.7×)</text>',
        '    <rect x="378" y="0" width="356" height="82" rx="14" fill="#131c2e" stroke="#581c87"/>',
        '    <text x="398" y="26" class="sans" font-size="12" font-weight="700" fill="#c084fc">USEFUL HASHRATE / TOTAL WATT</text>',
        f'    <text x="398" y="62" class="mono" font-size="26" font-weight="700" fill="#f3e8ff">{v35_tf_w:.3f} TF/W</text>',
        f'    <text x="580" y="60" class="mono" font-size="14" font-weight="700" fill="#34d399">{tf_w_gain:+.0f}% vs v0.2</text>',
        '    <rect x="756" y="0" width="356" height="82" rx="14" fill="#131c2e" stroke="#78350f"/>',
        '    <text x="776" y="26" class="sans" font-size="12" font-weight="700" fill="#fbbf24">LIVE V3 TMA IDLE EFFICIENCY (75W)</text>',
        f'    <text x="776" y="62" class="mono" font-size="25" font-weight="700" fill="#fef3c7">{idle_v34["tops_per_w"]:.3f} TOP/W</text>',
        f'    <text x="978" y="60" class="mono" font-size="13" font-weight="700" fill="#34d399">{idle_v34["cluster_tmac_s"]:.0f} T-MAC/s</text>',
        '  </g>',
        # Left card: Hashrate per Extra Watt
        '  <rect x="44" y="198" width="540" height="264" rx="14" fill="#111827" stroke="#1e293b"/>',
        '  <text x="68" y="230" class="sans" font-size="16" font-weight="700" fill="#f8fafc">Energy Efficiency: Useful vs Useless (TF/s per Extra Watt ↑)</text>',
    ]

    eff_bars = [
        ("Useless Idle (c=1)", 1.72, "#64748b", "1.72 TF/s per ΔW"),
        ("Useless V3 TMA ★", float(idle_v34["tops_per_dw"]), "url(#amberGrad)", f"{idle_v34['tops_per_dw']:.2f} TOP/s per ΔW (v0.3.4)"),
        ("Useful AI (c=8 pf)", 2.19, "url(#skyGrad)", "2.19 TF/s per ΔW"),
        ("Useful AI (c=1) ★", 2.24, "url(#emGrad)", "2.24 TF/s per ΔW (+30%!)"),
    ]
    xl, scl = 212.0, 200.0 / 2.4
    for i, (lbl, val, fill, txt) in enumerate(eff_bars):
        y = 254 + i * 44
        w = val * scl
        p.append(f'  <text x="200" y="{y + 18}" class="sans" font-size="13" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{xl:.1f}" y="{y + 2}" width="{w:.1f}" height="24" rx="5" fill="{fill}"/>')
        tc = "#34d399" if "Useful AI (c=1)" in lbl else ("#fbbf24" if "TMA" in lbl else "#e2e8f0")
        p.append(f'  <text x="{xl + w + 10:.1f}" y="{y + 19}" class="mono" font-size="12.5" font-weight="700" fill="{tc}">{txt}</text>')
    p.append(f'  <text x="68" y="446" class="sans" font-size="12" fill="#94a3b8">Per total Watt, c=8 prefill jumped +{tf_w_gain:.0f}% (0.165 → {v35_tf_w:.3f} TF/s/W with Shared FP8!).</text>')

    # Right card: Cluster Power Drop + Unified Idle Ceiling
    p.append('  <rect x="616" y="198" width="540" height="264" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append('  <text x="640" y="230" class="sans" font-size="16" font-weight="700" fill="#f8fafc">Cluster Power Drop (Watts ↓) &amp; Live Idle Jump (TOP/s ↑)</text>')

    p.append('  <text x="640" y="258" class="sans" font-size="12.5" font-weight="700" fill="#c084fc">4-Spark Cluster Power: v0.2 → v0.3.5 (Uniform 2190 MHz)</text>')
    pw_rows = [
        ("c=8 Chat", float(c_on_m["power"]["cluster_avg_w"]), float(c_35_m["power"]["cluster_avg_w"])),
        ("c=8 Prefill", float(c_on_p["power"]["cluster_avg_w"]), float(c_35_p["power"]["cluster_avg_w"])),
    ]
    xr2, scw = 735.0, 270.0 / 250.0
    for i, (lbl, w_old, w_new) in enumerate(pw_rows):
        y = 268 + i * 44
        p.append(f'  <text x="723" y="{y + 19}" class="sans" font-size="12.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{xr2:.1f}" y="{y}" width="{w_old*scw:.1f}" height="14" rx="3" fill="#64748b"/>')
        p.append(f'  <text x="{xr2 + w_old*scw + 8:.1f}" y="{y + 11.5}" class="mono" font-size="11.5" fill="#94a3b8">{w_old:.0f} W</text>')
        p.append(f'  <rect x="{xr2:.1f}" y="{y + 17}" width="{w_new*scw:.1f}" height="15" rx="3" fill="url(#purpGrad)"/>')
        pct_d = (w_new / w_old - 1.0) * 100.0
        p.append(f'  <text x="{xr2 + w_new*scw + 8:.1f}" y="{y + 29}" class="mono" font-size="12" font-weight="700" fill="#34d399">{w_new:.0f} W ({pct_d:.0f}%)</text>')

    p.append('  <line x1="640" y1="364" x2="1132" y2="364" stroke="#1e293b"/>')
    p.append('  <text x="640" y="387" class="sans" font-size="12.5" font-weight="700" fill="#fbbf24">Live 75W V3 Idle &amp; V4 TMA Ceiling (Unified TOP/s = TF/s)</text>')
    id_rows = [
        ("v0.3.3 V3 (75W)", 463, "#64748b", "463 TOP/s (232 T-MAC/s)"),
        ("v0.3.4 V3 TMA ★", float(idle_v34["cluster_tops_s"]), "url(#amberGrad)", f"{idle_v34['cluster_tops_s']:.0f} TOP/s (+18.7% live!)"),
        ("v0.3.4 V4 TMA ★", 834, "url(#emGrad)", "834 TF/s (4× peak)"),
    ]
    sci = 235.0 / 900.0
    for i, (lbl, val, fill, txt) in enumerate(id_rows):
        y = 396 + i * 22
        p.append(f'  <text x="750" y="{y + 12}" class="sans" font-size="11.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="762" y="{y + 1}" width="{val*sci:.1f}" height="13" rx="3" fill="{fill}"/>')
        tc = "#34d399" if "V4" in lbl else ("#fbbf24" if "V3 TMA" in lbl else "#cbd5e1")
        p.append(f'  <text x="{762 + val*sci + 8:.1f}" y="{y + 12}" class="mono" font-size="11" font-weight="700" fill="{tc}">{txt}</text>')

    p.append("</svg>")
    OUT_EFF.write_text("\n".join(p) + "\n")
    print(f"Wrote {OUT_EFF} ({OUT_EFF.stat().st_size} bytes)")


def main() -> None:
    write_ai_chart()
    write_efficiency_chart()


if __name__ == "__main__":
    main()
