#!/usr/bin/env python3
"""Generate two clean, airy, 3-second-readable SVG charts from the verified
10-repeat 6-build + Mode B + Mode C JSON traces in benchmarks/goal10_*.json:
  1. assets/release-progression.svg     — Honest AI Overhead & [PEARL] vs [AI] Attribution
  2. assets/efficiency-progression.svg  — Standalone 75W V3 Idle (Mainnet) & Useful V4 FP8 (Testnet2)

Run after updating goal10 benchmarks: python3 scripts/gen_release_charts.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_AI = ROOT / "assets" / "release-progression.svg"
OUT_EFF = ROOT / "assets" / "efficiency-progression.svg"


def load_json(name: str) -> dict:
    return json.loads((BENCH / name).read_text(encoding="utf-8"))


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
    <linearGradient id="roseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#be123c"/>
      <stop offset="100%" stop-color="#fb7185"/>
    </linearGradient>
    <style>
      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }
      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
    </style>
  </defs>"""


def pct(v: float, ref: float) -> float:
    return (v / ref - 1.0) * 100.0


def write_ai_chart() -> None:
    b1 = load_json("goal10_modeA_1_stock_mia.json")
    b2 = load_json("goal10_modeA_2_pearl_ctrl_tma0.json")
    b3 = load_json("goal10_modeA_3_pearl_opt_only.json")
    b4 = load_json("goal10_modeA_4_pearl_opt_off.json")
    b5 = load_json("goal10_modeA_5_pearl_plus_ai_turbo.json")
    b6 = load_json("goal10_modeA_6_full_opt_mining_off.json")

    builds = [
        ("1. Stock Mia", b1, "#64748b", "#cbd5e1"),
        ("4. Binary OFF", b4, "#94a3b8", "#e2e8f0"),
        ("3. Pearl Opts", b3, "url(#skyGrad)", "#38bdf8"),
        ("2. Pearl TMA=0", b2, "#475569", "#94a3b8"),
        ("6. [AI] Only†", b6, "url(#amberGrad)", "#fbbf24"),
        ("5. [PEARL]+[AI]†", b5, "url(#purpGrad)", "#c084fc"),
    ]

    stk_ttft = b1["c1"]["64k_code_frozen"]["ttft_ms"]["median"]
    stk_ms = b1["c1"]["64k_code_frozen"]["ms_per_step"]["median"]
    stk_tps_step = b1["c1"]["64k_code_frozen"]["tok_per_step"]["median"]
    stk_c8pf = b1["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"]
    stk_c8code = b1["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"]

    p3_ttft = b3["c1"]["64k_code_frozen"]["ttft_ms"]["median"]
    p4_ttft = b4["c1"]["64k_code_frozen"]["ttft_ms"]["median"]
    p3_ms = b3["c1"]["64k_code_frozen"]["ms_per_step"]["median"]
    p3_c8pf = b3["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"]
    p3_c8code = b3["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"]
    p5_c8code = b5["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"]

    ttft_vs_stk = pct(p3_ttft, stk_ttft)
    ttft_vs_off = pct(p3_ttft, p4_ttft)
    ms_vs_stk = pct(p3_ms, stk_ms)
    norm_vs_stk = pct(stk_tps_step / (p3_ms / 1000.0), stk_tps_step / (stk_ms / 1000.0))
    c8pf_vs_stk = pct(p3_c8pf, stk_c8pf)
    c8code_vs_stk = pct(p3_c8code, stk_c8code)
    c8code_ai_gain = pct(p5_c8code, stk_c8code)

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 520" width="1200" height="520" role="img" aria-label="Verified 10-Repeat 6-Build AI Overhead and Attribution">',
        COMMON_DEFS,
        '  <rect width="1200" height="520" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="518" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="44" y="46" class="sans" font-size="24" font-weight="700" fill="#f8fafc">1. Verified 10-Repeat AI Overhead &amp; [PEARL] vs [AI] Attribution</text>',
        '  <text x="44" y="70" class="sans" font-size="13.5" fill="#94a3b8">Frozen 92,732-tok prompt · zero cache (reused=0) · temp=0 · idle=0% · 10 repeats/build · normalized for speculative drafts/step</text>',
        # Big 3-card hero strip (Honest Build 3 Pearl-only overhead)
        '  <g transform="translate(44, 90)">',
        '    <rect x="0" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#1e3a5f"/>',
        '    <text x="20" y="25" class="sans" font-size="11.5" font-weight="700" fill="#38bdf8">64K PREFILL OVERHEAD (PEARL ONLY)</text>',
        f'    <text x="20" y="57" class="mono" font-size="26" font-weight="700" fill="#f8fafc">{ttft_vs_off:+.1f}% / {ttft_vs_stk:+.1f}%</text>',
        f'    <text x="20" y="75" class="sans" font-size="11.5" fill="#94a3b8">vs OFF / Stock ({p3_ttft/1000:.2f}s vs {stk_ttft/1000:.2f}s) · 346 TF testnet2</text>',
        '    <rect x="378" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#78350f"/>',
        '    <text x="398" y="25" class="sans" font-size="11.5" font-weight="700" fill="#fbbf24">C=1 DECODE HARDWARE COST (NORMALIZED)</text>',
        f'    <text x="398" y="57" class="mono" font-size="26" font-weight="700" fill="#fef3c7">{ms_vs_stk:+.1f}% ms/step</text>',
        f'    <text x="398" y="75" class="sans" font-size="11.5" fill="#94a3b8">Norm tok/s {norm_vs_stk:+.1f}% (101.2→97.9) · Binary OFF: -0.3% bit-exact</text>',
        '    <rect x="756" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="776" y="25" class="sans" font-size="11.5" font-weight="700" fill="#34d399">C=8 FLEET (PEARL ONLY / WITH [AI] WIDE-64)</text>',
        f'    <text x="776" y="57" class="mono" font-size="22" font-weight="700" fill="#34d399">{c8pf_vs_stk:+.1f}% pf · {c8code_vs_stk:+.1f}% code</text>',
        f'    <text x="776" y="75" class="sans" font-size="11.5" fill="#94a3b8">44.1 TF/s prefill · [AI] Wide-64 lifts C=8 code {c8code_ai_gain:+.1f}%</text>',
        '  </g>',
        # Left card: Normalized C=1 decode speed (strips draft luck!)
        '  <rect x="44" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>',
        '  <text x="68" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">64K C=1 Hardware Speed: Norm tok/s ↑ (Locked @ 1.82 dr/step)</text>',
    ]

    x0, min_v, max_v = 186.0, 90.0, 105.0
    sc = 225.0 / (max_v - min_v)
    stk_norm = stk_tps_step / (stk_ms / 1000.0)
    stk_x = x0 + (stk_norm - min_v) * sc
    p.append(f'  <line x1="{stk_x:.1f}" y1="238" x2="{stk_x:.1f}" y2="444" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="4,4"/>')
    for i, (lbl, doc, fill, tc) in enumerate(builds):
        y = 244 + i * 33
        ms = doc["c1"]["64k_code_frozen"]["ms_per_step"]["median"]
        norm = stk_tps_step / (ms / 1000.0)
        w = max(12.0, (norm - min_v) * sc)
        p.append(f'  <text x="174" y="{y + 16}" class="sans" font-size="12.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="20" rx="5" fill="{fill}"/>')
        p.append(f'  <text x="{x0 + w + 8:.1f}" y="{y + 16}" class="mono" font-size="12" font-weight="700" fill="{tc}">{norm:.1f} ({ms:.2f}ms)</text>')
    p.append('  <text x="68" y="466" class="sans" font-size="11.5" fill="#94a3b8">†Builds 5–6 include unreleased C=1 decode flags (-2.9% regression; disabled in prod).</text>')

    # Right card: 3-metric comparison across key builds (64K TTFT, C=8 Prefill, C=8 Distinct Code)
    p.append('  <rect x="616" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append('  <text x="640" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">Throughput Impact Across Workloads (% Δ vs Stock Mia)</text>')
    p.append('  <text x="640" y="242" class="sans" font-size="11.5" fill="#94a3b8">Positive = faster than Stock Mia · Negative = real Pearl mining cost</text>')

    rows = [
        ("4. Binary OFF (0 TF)",
         -pct(b4["c1"]["64k_code_frozen"]["ttft_ms"]["median"], stk_ttft),
         pct(b4["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"], stk_c8pf),
         pct(b4["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"], stk_c8code)),
        ("3. Pearl Opts Only",
         -pct(b3["c1"]["64k_code_frozen"]["ttft_ms"]["median"], stk_ttft),
         pct(b3["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"], stk_c8pf),
         pct(b3["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"], stk_c8code)),
        ("6. [AI] Only (0 TF)†",
         -pct(b6["c1"]["64k_code_frozen"]["ttft_ms"]["median"], stk_ttft),
         pct(b6["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"], stk_c8pf),
         pct(b6["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"], stk_c8code)),
        ("5. [PEARL]+[AI]†",
         -pct(b5["c1"]["64k_code_frozen"]["ttft_ms"]["median"], stk_ttft),
         pct(b5["concurrent"]["c8_prefill_64k_1"]["ptok_s"]["median"], stk_c8pf),
         pct(b5["concurrent"]["c8_distinct_code"]["agg_ctok_s"]["median"], stk_c8code)),
    ]

    p.append('  <rect x="640" y="254" width="12" height="10" rx="2" fill="url(#skyGrad)"/>')
    p.append('  <text x="657" y="263" class="sans" font-size="11.5" fill="#cbd5e1">64K Prefill Speed</text>')
    p.append('  <rect x="780" y="254" width="12" height="10" rx="2" fill="url(#amberGrad)"/>')
    p.append('  <text x="797" y="263" class="sans" font-size="11.5" fill="#cbd5e1">C=8 Prefill (ptok/s)</text>')
    p.append('  <rect x="935" y="254" width="12" height="10" rx="2" fill="url(#emGrad)"/>')
    p.append('  <text x="952" y="263" class="sans" font-size="11.5" fill="#cbd5e1">C=8 Coding (tok/s)</text>')

    x_zero = 868.0
    sc_p = 185.0 / 25.0  # 25% -> 185px
    p.append(f'  <line x1="{x_zero:.1f}" y1="274" x2="{x_zero:.1f}" y2="452" stroke="#475569" stroke-width="1.5"/>')
    for i, (lbl, v_pf, v_c8p, v_c8c) in enumerate(rows):
        y = 282 + i * 44
        p.append(f'  <text x="772" y="{y + 20}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        for j, (val, fill, tc) in enumerate([
            (v_pf, "url(#skyGrad)" if v_pf >= 0 else "url(#roseGrad)", "#38bdf8" if v_pf >= 0 else "#fda4af"),
            (v_c8p, "url(#amberGrad)" if v_c8p >= 0 else "#f97316", "#fbbf24" if v_c8p >= 0 else "#fdba74"),
            (v_c8c, "url(#emGrad)" if v_c8c >= 0 else "url(#roseGrad)", "#34d399" if v_c8c >= 0 else "#fda4af"),
        ]):
            by = y + j * 11
            bw = max(3.0, abs(val) * sc_p)
            bx = x_zero if val >= 0 else x_zero - bw
            p.append(f'  <rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="8.5" rx="2" fill="{fill}"/>')
            tx = bx + bw + 5 if val >= 0 else bx - 5
            anch = "start" if val >= 0 else "end"
            p.append(f'  <text x="{tx:.1f}" y="{by + 8}" class="mono" font-size="10" font-weight="700" fill="{tc}" text-anchor="{anch}">{val:+.1f}%</text>')

    p.append('  <text x="44" y="502" class="sans" font-size="11.5" fill="#64748b">Source: benchmarks/goal10_6way_report.md (300 audited cold requests) · Full explanation: docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md</text>')
    p.append("</svg>")
    OUT_AI.write_text("\n".join(p) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_AI} ({OUT_AI.stat().st_size} bytes)")


def write_efficiency_chart() -> None:
    b2 = load_json("goal10_modeA_2_pearl_ctrl_tma0.json")
    b3 = load_json("goal10_modeA_3_pearl_opt_only.json")
    b5 = load_json("goal10_modeA_5_pearl_plus_ai_turbo.json")
    ib2 = load_json("goal10_modeB_idle75_2_pearl_ctrl_tma0.json")
    ib3 = load_json("goal10_modeB_idle75_3_pearl_opt_only.json")
    mc = load_json("goal10_modeC_gap_idle75_5_pearl_plus_ai_turbo.json")

    tmac2, tmac3 = ib2["tmac_s"]["median"], ib3["tmac_s"]["median"]
    tmac_gain = pct(tmac3, tmac2)
    tpw2, tpw3 = ib2["tops_per_w"]["median"], ib3["tops_per_w"]["median"]
    tpw_gain = pct(tpw3, tpw2)
    tpdw2, tpdw3 = ib2["tops_per_dw"]["median"], ib3["tops_per_dw"]["median"]
    w2, w3 = ib2["cluster_w"]["median"], ib3["cluster_w"]["median"]
    temp3 = ib3["max_temp_c"]["median"]

    pf_tf3 = b3["c1"]["64k_code_frozen"]["cluster_tf_total"]["median"]
    c8_tfs2 = b2["concurrent"]["c8_prefill_64k_1"]["useful_fp8_tfs_4x"]["median"]
    c8_tfs3 = b3["concurrent"]["c8_prefill_64k_1"]["useful_fp8_tfs_4x"]["median"]
    c8_tfs5 = b5["concurrent"]["c8_prefill_64k_1"]["useful_fp8_tfs_4x"]["median"]
    c8_tfw3 = b3["concurrent"]["c8_prefill_64k_1"]["useful_tfs_per_w"]

    gap_c8_tmac = mc["concurrent"]["c8_distinct_code"]["gap_tmac_s"]["median"]
    gap_c8_ttft_d = pct(
        mc["concurrent"]["c8_distinct_code"]["median_ttft_ms"]["median"],
        b5["concurrent"]["c8_distinct_code"]["median_ttft_ms"]["median"],
    )

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 520" width="1200" height="520" role="img" aria-label="Verified 10-Repeat Mining Output and Power Efficiency">',
        COMMON_DEFS,
        '  <rect width="1200" height="520" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="518" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        '  <text x="44" y="46" class="sans" font-size="24" font-weight="700" fill="#f8fafc">2. Verified 10-Repeat Mining Output &amp; Power Efficiency</text>',
        '  <text x="44" y="70" class="sans" font-size="13.5" fill="#94a3b8">Separated modes &amp; units: Mode B Standalone Idle V3 (mainnet, 75 W cap) vs Mode A Duplex V4 FP8 (testnet2, idle=0%)</text>',
        # Big 3-card hero strip
        '  <g transform="translate(44, 90)">',
        '    <rect x="0" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#78350f"/>',
        '    <text x="20" y="25" class="sans" font-size="11.5" font-weight="700" fill="#fbbf24">MODE B: 75W IDLE V3 (MAINNET, 10 REPS)</text>',
        f'    <text x="20" y="57" class="mono" font-size="25" font-weight="700" fill="#fef3c7">{tmac3:.1f} T-MAC/s</text>',
        f'    <text x="224" y="56" class="mono" font-size="14" font-weight="700" fill="#34d399">{tmac_gain:+.1f}% vs TMA=0</text>',
        f'    <text x="20" y="75" class="sans" font-size="11.5" fill="#94a3b8">{tmac3*2:.1f} TOP/s @ {w3:.0f}W ({temp3:.0f}°C unthrottled peak)</text>',
        '    <rect x="378" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="398" y="25" class="sans" font-size="11.5" font-weight="700" fill="#34d399">V3 IDLE POWER EFFICIENCY (MAINNET)</text>',
        f'    <text x="398" y="57" class="mono" font-size="25" font-weight="700" fill="#34d399">{tpw3:.3f} TOP/W</text>',
        f'    <text x="588" y="56" class="mono" font-size="14" font-weight="700" fill="#34d399">{tpw_gain:+.1f}%</text>',
        f'    <text x="398" y="75" class="sans" font-size="11.5" fill="#94a3b8">{tpdw3:.3f} TOP/s per ΔW (vs {tpw2:.3f} / {tpdw2:.3f} TMA=0)</text>',
        '    <rect x="756" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#581c87"/>',
        '    <text x="776" y="25" class="sans" font-size="11.5" font-weight="700" fill="#c084fc">MODE A: USEFUL V4 FP8 (TESTNET2)</text>',
        f'    <text x="776" y="57" class="mono" font-size="25" font-weight="700" fill="#f3e8ff">{c8_tfs3:.1f} TF/s</text>',
        f'    <text x="920" y="56" class="mono" font-size="13.5" font-weight="700" fill="#38bdf8">{pf_tf3:.0f} TF / 64K</text>',
        f'    <text x="776" y="75" class="sans" font-size="11.5" fill="#94a3b8">c8_prefill ({c8_tfw3:.3f} TF/s/W) · V4 not yet on mainnet</text>',
        '  </g>',
        # Left card: Mode B Standalone V3 Idle (Mainnet) — TMA=0 vs TMA=1
        '  <rect x="44" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>',
        '  <text x="68" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">Mode B: Standalone Idle V3 @ 75 W Cap (Mainnet, 10 Repeats)</text>',
        '  <text x="68" y="242" class="sans" font-size="11.5" fill="#94a3b8">Zero inference traffic · 10×15s steady-state windows (no synthetic peak padding)</text>',
    ]

    xl = 200.0
    sc_t = 240.0 / 300.0
    p.append('  <text x="68" y="272" class="sans" font-size="12.5" font-weight="700" fill="#fbbf24">Sustained Cluster Hashrate (T-MAC/s ↑)</text>')
    for i, (lbl, val, fill, tc, sub) in enumerate([
        ("2. Pearl TMA=0", tmac2, "#64748b", "#cbd5e1", f"{tmac2:.1f} ({ib2['tmac_s']['min']:.0f}–{ib2['tmac_s']['max']:.0f})"),
        ("3. Pearl TMA=1 ★", tmac3, "url(#amberGrad)", "#fbbf24", f"{tmac3:.1f} ({tmac_gain:+.1f}%)"),
    ]):
        y = 282 + i * 32
        p.append(f'  <text x="188" y="{y + 15}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{xl:.1f}" y="{y + 2}" width="{val*sc_t:.1f}" height="18" rx="4" fill="{fill}"/>')
        p.append(f'  <text x="{xl + val*sc_t + 8:.1f}" y="{y + 15}" class="mono" font-size="12" font-weight="700" fill="{tc}">{sub}</text>')

    sc_e = 240.0 / 2.4
    p.append('  <text x="68" y="366" class="sans" font-size="12.5" font-weight="700" fill="#34d399">Cluster Power Efficiency (TOP/s per Watt ↑)</text>')
    for i, (lbl, val, fill, tc, sub) in enumerate([
        ("2. TMA=0 Total W", tpw2, "#64748b", "#cbd5e1", f"{tpw2:.3f} TOP/W @ {w2:.0f}W"),
        ("3. TMA=1 Total W ★", tpw3, "url(#emGrad)", "#34d399", f"{tpw3:.3f} TOP/W ({tpw_gain:+.1f}%)"),
        ("3. TMA=1 Extra ΔW", tpdw3, "url(#skyGrad)", "#38bdf8", f"{tpdw3:.3f} TOP/ΔW"),
    ]):
        y = 376 + i * 28
        p.append(f'  <text x="188" y="{y + 14}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{xl:.1f}" y="{y + 2}" width="{val*sc_e:.1f}" height="16" rx="4" fill="{fill}"/>')
        p.append(f'  <text x="{xl + val*sc_e + 8:.1f}" y="{y + 14}" class="mono" font-size="11.5" font-weight="700" fill="{tc}">{sub}</text>')

    # Right card: Mode A Useful V4 FP8 (Testnet2) + Mode C Live Gap Mining
    p.append('  <rect x="616" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append('  <text x="640" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">Mode A Useful V4 FP8 (Testnet2) &amp; Mode C Gap Mining</text>')
    p.append('  <text x="640" y="242" class="sans" font-size="11.5" fill="#94a3b8">Sustained cluster V4 FP8 on c8_prefill_64k_1 (10 repeats, idle=0%)</text>')

    xr = 782.0
    sc_u = 225.0 / 50.0
    for i, (lbl, val, fill, tc, sub) in enumerate([
        ("1/4/6. Mining OFF", 0.0, "#475569", "#94a3b8", "0.0 TF/s"),
        ("2. Pearl TMA=0", c8_tfs2, "#64748b", "#cbd5e1", f"{c8_tfs2:.1f} TF/s (0.205 TF/W)"),
        ("3. Pearl Opts ★", c8_tfs3, "url(#purpGrad)", "#c084fc", f"{c8_tfs3:.1f} TF/s (0.208 TF/W)"),
        ("5. [PEARL]+[AI]", c8_tfs5, "url(#skyGrad)", "#38bdf8", f"{c8_tfs5:.1f} TF/s (0.208 TF/W)"),
    ]):
        y = 256 + i * 28
        p.append(f'  <text x="770" y="{y + 14}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        bw = max(4.0, val * sc_u)
        p.append(f'  <rect x="{xr:.1f}" y="{y + 2}" width="{bw:.1f}" height="16" rx="4" fill="{fill}"/>')
        p.append(f'  <text x="{xr + bw + 8:.1f}" y="{y + 14}" class="mono" font-size="11.5" font-weight="700" fill="{tc}">{sub}</text>')

    p.append('  <line x1="640" y1="378" x2="1132" y2="378" stroke="#1e293b"/>')
    p.append('  <text x="640" y="402" class="sans" font-size="13" font-weight="700" fill="#34d399">Mode C: Live 75 W Gap Mining Between Requests (10 s Gaps)</text>')
    p.append(f'  <text x="640" y="424" class="sans" font-size="12" fill="#cbd5e1">• C=8 coding wake-up cost: <tspan class="mono" font-weight="700" fill="#34d399">{gap_c8_ttft_d:+.1f}% TTFT</tspan> (0.0% wall) while earning <tspan class="mono" font-weight="700" fill="#fbbf24">{gap_c8_tmac:.1f} T-MAC/s</tspan> in gaps.</text>')
    p.append('  <text x="640" y="445" class="sans" font-size="12" fill="#cbd5e1">• 64K / 32K C=1 ran -8.7% faster TTFT in Mode C (GB10 warm-SoC boost; verified via GPU events).</text>')
    p.append('  <text x="640" y="465" class="sans" font-size="11.5" fill="#94a3b8">• Run pearl-watchdog.py (med ≤70°C / high ≤78°C) to avoid 82–83°C sustained soak.</text>')

    p.append('  <text x="44" y="502" class="sans" font-size="11.5" fill="#64748b">Source: benchmarks/goal10_6way_report.md · Full plain-English audit: docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md</text>')
    p.append("</svg>")
    OUT_EFF.write_text("\n".join(p) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_EFF} ({OUT_EFF.stat().st_size} bytes)")


def main() -> None:
    write_ai_chart()
    write_efficiency_chart()


if __name__ == "__main__":
    main()
