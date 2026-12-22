#!/usr/bin/env python3
"""Generate assets/release-progression.svg from committed benchmarks/*.json.

Run after every point release to keep the multi-release progression chart
(Stock Mia baseline vs Optimized OFF vs every point release ON) up to date.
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
    # Panel 1 & 2: 64K+ Code E2E (1,024 gen) across baselines & releases
    t_stk = load_tier("e2e_1024_stock_mia.json", "64k_code")
    t_opt = load_tier("e2e_1024_opt_no_mining.json", "64k_code")
    t_v01 = load_tier("e2e_1024_opt_plus_fp8_mining.json", "64k_code")
    t_v02 = load_tier("e2e_1024_v02_fp8_mining.json", "64k_code")
    t_v03 = load_tier("e2e_1024_v03_fp8_mining.json", "64k_code")
    t_v033 = load_tier("v032_iso_e2e_1024_lossless.json", "64k_code")
    t_oea = load_tier("v032_iso_e2e_1024_oea.json", "64k_code")

    decode_series = [
        ("Stock Mia", "No mining", float(t_stk["resp_tps"]), "#64748b", "#cbd5e1"),
        ("Opt (OFF)", "No mining", float(t_opt["resp_tps"]), "#94a3b8", "#cbd5e1"),
        ("v0.1.0", "+30 TF", float(t_v01["resp_tps"]), "#38bdf8", "#7dd3fc"),
        ("v0.2.0", "+312 TF", float(t_v02["resp_tps"]), "#a855f7", "#d8b4fe"),
        ("v0.3.0", "+312 TF", float(t_v03["resp_tps"]), "#10b981", "#6ee7b7"),
        ("v0.3.2/3", "+307 TF ★", float(t_v033["resp_tps"]), "url(#emGrad)", "#34d399"),
        ("OEA test", "Lossy", float(t_oea["resp_tps"]), "#ef4444", "#fca5a5"),
    ]

    fp8_series = [
        ("Stock Mia", 0.0, "#475569", "0 TF"),
        ("Opt (OFF)", 0.0, "#475569", "0 TF"),
        ("v0.1.0", float(t_v01["cluster_fp8_tflops"]), "#38bdf8", f"{t_v01['cluster_fp8_tflops']:.1f} TF (10%)"),
        ("v0.2.0", float(t_v02["cluster_fp8_tflops"]), "#a855f7", f"{t_v02['cluster_fp8_tflops']:.1f} TF (10.25×)"),
        ("v0.3.0", float(t_v03["cluster_fp8_tflops"]), "#10b981", f"{t_v03['cluster_fp8_tflops']:.1f} TF (-0.8G RAM)"),
        ("v0.3.2/3", float(t_v033["cluster_fp8_tflops"]), "url(#emGrad)", f"{t_v033['cluster_fp8_tflops']:.1f} TF (-24% W!)"),
    ]

    # Panel 3: 4-Spark Power across regimes (OFF vs v0.2 ON vs v0.3.2/3 2190 MHz ON)
    c_off_m = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c8_mixed_16k_512")
    c_on_m = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c8_mixed_16k_512")
    c_32_m = load_conc_regime("v032_iso_concurrent_lossless.json", "c8_mixed_16k_512")

    c_off_p = load_conc_regime("e2e_concurrent_v02_mining_off.json", "c8_prefill_32k_16")
    c_on_p = load_conc_regime("e2e_concurrent_v02_mining_on.json", "c8_prefill_32k_16")
    c_32_p = load_conc_regime("v032_iso_concurrent_lossless.json", "c8_prefill_32k_16")

    pwr_groups = [
        (
            "Quiet Idle",
            [
                ("v0.2 OFF", 50.3, "#64748b"),
                ("v0.3.2/3 2190MHz", 38.2, "url(#emGrad)"),
            ],
        ),
        (
            "c=8 Mixed",
            [
                ("v0.2 OFF", float(c_off_m["power"]["cluster_avg_w"]), "#64748b"),
                ("v0.2 ON", float(c_on_m["power"]["cluster_avg_w"]), "#a855f7"),
                ("v0.3.2/3 ON", float(c_32_m["power"]["cluster_avg_w"]), "url(#emGrad)"),
            ],
        ),
        (
            "c=8 Prefill",
            [
                ("v0.2 OFF", float(c_off_p["power"]["cluster_avg_w"]), "#64748b"),
                ("v0.2 ON", float(c_on_p["power"]["cluster_avg_w"]), "#a855f7"),
                ("v0.3.2/3 ON", float(c_32_p["power"]["cluster_avg_w"]), "url(#emGrad)"),
            ],
        ),
    ]

    # Panel 4: Peak Kernel & Idle Mining Progression
    kernel_series = [
        ("v0.1.0/v0.2.0", "V4 GEMM (cp.async)", 163.8, "#64748b", "163.8 TF/s (655 4×)"),
        ("v0.3.2", "V4 GEMM (cp.async)", 187.0, "#38bdf8", "187.0 TF/s (+14.2%)"),
        ("v0.3.3 Track 2", "TMA 2D (3-stage) ★", 208.6, "url(#emGrad)", "208.6 TF/s (+27.3% · 834 4×!)"),
    ]
    idle_series = [
        ("v0.2.0", "1-stream 100%", 267.9, "#64748b", "267.9 T-MAC/s (82.4°C)"),
        ("v0.3.0", "2-stream 100%", 296.4, "#a855f7", "296.4 T-MAC/s (+10.6%)"),
        ("v0.3.2", "Fused @ 74W cap", 242.7, "url(#amberGrad)", "242.7 T-MAC/s (74W · +5.7% E2E)"),
    ]

    # Build SVG (1200x800, 2x2 grid)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 800" width="1200" height="800" role="img" aria-label="pearl_dgx_mining Multi-Release Progression: Stock Mia vs Optimized OFF vs v0.1.0 through v0.3.3">',
        "  <defs>",
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0a0f1a"/>',
        '      <stop offset="100%" stop-color="#0f172a"/>',
        "    </linearGradient>",
        '    <linearGradient id="emGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34d399"/>',
        "    </linearGradient>",
        '    <linearGradient id="amberGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#d97706"/>',
        '      <stop offset="100%" stop-color="#fbbf24"/>',
        "    </linearGradient>",
        "    <style>",
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }",
        "      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        "    </style>",
        "  </defs>",
        '  <rect width="1200" height="800" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="798" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="40" y="44" class="sans" font-size="22" font-weight="700" fill="#f8fafc">Release Progression (v0.1.0 → v0.3.3) vs Stock Mia &amp; Mining-OFF Baselines</text>',
        '  <text x="40" y="67" class="sans" font-size="13" fill="#94a3b8">4× NVIDIA DGX Spark (GB10 sm_121a) · DeepSeek-V4.1-Flash-1214 TP=4 · Auto-generated from benchmarks/*.json</text>',
    ]

    # --- Panel 1 (Top-Left): 64K+ Code Decode Speed (tok/s) ---
    parts.append('  <rect x="40" y="88" width="550" height="330" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="62" y="116" class="sans" font-size="15" font-weight="700" fill="#f8fafc">1. 64K+ Code Decode Speed (tok/s · Higher is Better)</text>')
    parts.append('  <text x="62" y="134" class="sans" font-size="11.5" fill="#94a3b8">82K–84K cold prompt → 1,024 gen · Dashed line = Stock Mia (118.0 tok/s)</text>')
    # Scale zoomed 105..126 tok/s -> x=165..515 (350px => 16.67 px per tok/s above 105)
    x0, min_v, scale = 165.0, 105.0, 340.0 / 21.0
    stk_x = x0 + (float(t_stk["resp_tps"]) - min_v) * scale
    parts.append(f'  <line x1="{stk_x:.1f}" y1="146" x2="{stk_x:.1f}" y2="386" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="4,4"/>')
    parts.append(f'  <text x="{stk_x + 4:.1f}" y="156" class="mono" font-size="9.5" fill="#fbbf24">Stock 118.0</text>')
    for tick in (105, 110, 115, 120, 125):
        tx = x0 + (tick - min_v) * scale
        parts.append(f'  <line x1="{tx:.1f}" y1="160" x2="{tx:.1f}" y2="386" stroke="#1e293b" stroke-dasharray="2,4"/>')
        parts.append(f'  <text x="{tx:.1f}" y="402" class="mono" font-size="10" fill="#64748b" text-anchor="middle">{tick}</text>')
    for i, (name, sub, val, fill, txt_c) in enumerate(decode_series):
        y = 168 + i * 31
        w = max(8.0, (val - min_v) * scale)
        parts.append(f'  <text x="155" y="{y + 11}" class="sans" font-size="11.5" font-weight="700" fill="#f8fafc" text-anchor="end">{name}</text>')
        parts.append(f'  <text x="155" y="{y + 22}" class="mono" font-size="9" fill="#94a3b8" text-anchor="end">{sub}</text>')
        parts.append(f'  <rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="17" rx="3" fill="{fill}"/>')
        parts.append(f'  <text x="{x0 + w + 6:.1f}" y="{y + 14.5}" class="mono" font-size="11" font-weight="700" fill="{txt_c}">{val:.1f}</text>')

    # --- Panel 2 (Top-Right): Useful FP8 PoUW Mined per 64K Prompt ---
    parts.append('  <rect x="610" y="88" width="550" height="330" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="632" y="116" class="sans" font-size="15" font-weight="700" fill="#f8fafc">2. Useful FP8 PoUW per 64K Prompt (TFLOPs · Higher is Better)</text>')
    parts.append('  <text x="632" y="134" class="sans" font-size="11.5" fill="#94a3b8">Verified Pearl V4 FP8 work fused inside live inference (0% → 100% dense attn)</text>')
    x2, sc2 = 720.0, 290.0 / 320.0
    for tick in (0, 100, 200, 300):
        tx = x2 + tick * sc2
        parts.append(f'  <line x1="{tx:.1f}" y1="154" x2="{tx:.1f}" y2="380" stroke="#1e293b" stroke-dasharray="2,4"/>')
        parts.append(f'  <text x="{tx:.1f}" y="398" class="mono" font-size="10" fill="#64748b" text-anchor="middle">{tick} TF</text>')
    for i, (name, val, fill, lbl) in enumerate(fp8_series):
        y = 166 + i * 35
        w = max(4.0, val * sc2)
        parts.append(f'  <text x="710" y="{y + 14}" class="sans" font-size="11.5" font-weight="700" fill="#f8fafc" text-anchor="end">{name}</text>')
        parts.append(f'  <rect x="{x2:.1f}" y="{y + 2}" width="{w:.1f}" height="18" rx="3" fill="{fill}"/>')
        parts.append(f'  <text x="{x2 + w + 7:.1f}" y="{y + 15}" class="mono" font-size="10.5" font-weight="700" fill="#e2e8f0">{lbl}</text>')

    # --- Panel 3 (Bottom-Left): Cluster Power Draw (Watts, Lower is Better) ---
    parts.append('  <rect x="40" y="436" width="550" height="324" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="62" y="464" class="sans" font-size="15" font-weight="700" fill="#f8fafc">3. 4-Spark Cluster Power Draw (Watts · Lower is Better)</text>')
    parts.append('  <text x="62" y="482" class="sans" font-size="11.5" fill="#94a3b8">Uniform 2190 MHz in v0.3.2/3 cut cluster power -24% across every regime</text>')
    # Legend
    parts.append('  <rect x="62" y="494" width="11" height="9" rx="2" fill="#64748b"/>')
    parts.append('  <text x="78" y="502" class="sans" font-size="10.5" fill="#cbd5e1">v0.2 Mining OFF</text>')
    parts.append('  <rect x="182" y="494" width="11" height="9" rx="2" fill="#a855f7"/>')
    parts.append('  <text x="198" y="502" class="sans" font-size="10.5" fill="#d8b4fe">v0.2 Mining ON (uncapped)</text>')
    parts.append('  <rect x="358" y="494" width="11" height="9" rx="2" fill="url(#emGrad)"/>')
    parts.append('  <text x="374" y="502" class="sans" font-size="10.5" fill="#34d399" font-weight="600">v0.3.2/3 ON (2190 MHz)</text>')
    x3, sc3 = 160.0, 325.0 / 250.0
    cy = 524
    for gname, bars in pwr_groups:
        parts.append(f'  <text x="150" y="{cy + 20}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{gname}</text>')
        for bname, wval, fill in bars:
            bw = wval * sc3
            parts.append(f'  <rect x="{x3:.1f}" y="{cy}" width="{bw:.1f}" height="14" rx="3" fill="{fill}"/>')
            extra = " (-24%!)" if "2190" in bname or "v0.3.2/3" in bname else ""
            c_txt = "#34d399" if extra else "#cbd5e1"
            parts.append(f'  <text x="{x3 + bw + 6:.1f}" y="{cy + 11}" class="mono" font-size="10.5" font-weight="700" fill="{c_txt}">{wval:.1f} W{extra}</text>')
            cy += 19
        cy += 14

    # --- Panel 4 (Bottom-Right): Peak SM121 FP8 Kernel & V3 Idle Mining ---
    parts.append('  <rect x="610" y="436" width="550" height="324" rx="14" fill="#111827" stroke="#1e293b"/>')
    parts.append('  <text x="632" y="464" class="sans" font-size="15" font-weight="700" fill="#f8fafc">4. Blackwell sm_121a Kernel Ceiling &amp; Live V3 Idle Mining</text>')
    parts.append('  <text x="632" y="482" class="sans" font-size="11.5" fill="#94a3b8">Top: 1× Spark FP8 GEMM (TF/s) · Bottom: 4× Cluster Live V3 Idle (T-MAC/s)</text>')

    # Sub-chart A: FP8 GEMM (0..220 TF/s -> 240px)
    x4, sc4a = 765.0, 220.0 / 220.0
    parts.append('  <text x="632" y="507" class="sans" font-size="11" font-weight="700" fill="#34d399">A. Peak FP8 GEMM (4096×16384×4096, 1× Spark)</text>')
    for i, (ver, desc, val, fill, lbl) in enumerate(kernel_series):
        y = 517 + i * 32
        w = val * sc4a
        parts.append(f'  <text x="755" y="{y + 10}" class="sans" font-size="11" font-weight="700" fill="#f8fafc" text-anchor="end">{ver}</text>')
        parts.append(f'  <text x="755" y="{y + 21}" class="mono" font-size="9" fill="#94a3b8" text-anchor="end">{desc}</text>')
        parts.append(f'  <rect x="{x4:.1f}" y="{y + 2}" width="{w:.1f}" height="16" rx="3" fill="{fill}"/>')
        parts.append(f'  <text x="{x4 + w + 6:.1f}" y="{y + 14}" class="mono" font-size="10" font-weight="700" fill="#e2e8f0">{lbl}</text>')

    # Sub-chart B: V3 Idle Mining (0..310 T-MAC/s -> 220px)
    sc4b = 210.0 / 310.0
    parts.append('  <text x="632" y="633" class="sans" font-size="11" font-weight="700" fill="#fbbf24">B. Live 4-Spark Mainnet V3 Idle Hashrate (T-MAC/s)</text>')
    for i, (ver, desc, val, fill, lbl) in enumerate(idle_series):
        y = 643 + i * 32
        w = val * sc4b
        parts.append(f'  <text x="755" y="{y + 10}" class="sans" font-size="11" font-weight="700" fill="#f8fafc" text-anchor="end">{ver}</text>')
        parts.append(f'  <text x="755" y="{y + 21}" class="mono" font-size="9" fill="#94a3b8" text-anchor="end">{desc}</text>')
        parts.append(f'  <rect x="{x4:.1f}" y="{y + 2}" width="{w:.1f}" height="16" rx="3" fill="{fill}"/>')
        parts.append(f'  <text x="{x4 + w + 6:.1f}" y="{y + 14}" class="mono" font-size="10" font-weight="700" fill="#e2e8f0">{lbl}</text>')

    # Footer
    parts.append('  <text x="40" y="784" class="mono" font-size="10.5" fill="#64748b">Regenerate after every release: python3 scripts/gen_release_charts.py</text>')
    parts.append('  <text x="1160" y="784" class="mono" font-size="10.5" fill="#64748b" text-anchor="end">github.com/JeremiahR/pearl_dgx_mining</text>')
    parts.append("</svg>")

    OUT.write_text("\n".join(parts) + "\n")
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
