#!/usr/bin/env python3
"""Generate two clean, airy, 3-second-readable SVG charts from the verified
10-repeat 6-build + Mode B + Mode C JSON traces in benchmarks/goal10_*.json:
  1. assets/release-progression.svg     — Honest AI Overhead & [PEARL] vs [AI] Attribution
  2. assets/efficiency-progression.svg  — Standalone 75W V3 Idle (Mainnet) & Useful V4 FP8 (Testnet2)

Every displayed metric is computed dynamically with strict schema validation
and zero silent fallbacks.

Run after updating goal10 benchmarks: python3 scripts/gen_release_charts.py
"""
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_AI = ROOT / "assets" / "release-progression.svg"
OUT_EFF = ROOT / "assets" / "efficiency-progression.svg"


def load_json(bench_dir: Path, name: str) -> dict[str, Any]:
    path = bench_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Required benchmark JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _require_dict(obj: dict[str, Any], key: str, ctx: str) -> dict[str, Any]:
    if key not in obj or not isinstance(obj[key], dict):
        raise ValueError(f"Missing required object {ctx}.{key}")
    return obj[key]


def _require_num(obj: dict[str, Any], key: str, ctx: str, positive: bool = False) -> float:
    if key not in obj:
        raise ValueError(f"Missing required key {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Key {ctx}.{key} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Key {ctx}.{key} must be finite, got {val!r}")
    if positive and fval <= 0.0:
        raise ValueError(f"Key {ctx}.{key} must be > 0, got {val!r}")
    return fval


def _require_pos_int(obj: dict[str, Any], key: str, ctx: str) -> int:
    if key not in obj:
        raise ValueError(f"Missing required key {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Key {ctx}.{key} must be positive int, got {val!r}")
    return val


def _median(parent: dict[str, Any], key: str, ctx: str, positive: bool = False) -> float:
    sub = _require_dict(parent, key, ctx)
    return _require_num(sub, "median", f"{ctx}.{key}", positive=positive)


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
    if ref <= 0.0:
        raise ValueError(f"Reference value for pct() must be > 0, got {ref}")
    return (v / ref - 1.0) * 100.0


def fmt_zero_pct(v: float) -> str:
    """Format a signed percentage, avoiding '-0.0%' when |v| < 0.05."""
    if abs(v) < 0.05:
        return "0.0%"
    return f"{v:+.1f}%"


def _extract_mode_a_build(doc: dict[str, Any], name: str) -> dict[str, Any]:
    c1 = _require_dict(doc, "c1", name)
    c64 = _require_dict(c1, "64k_code_frozen", f"{name}.c1")
    conc = _require_dict(doc, "concurrent", name)
    c8pf = _require_dict(conc, "c8_prefill_64k_1", f"{name}.concurrent")
    c8code = _require_dict(conc, "c8_distinct_code", f"{name}.concurrent")
    return {
        "prompt_tokens": _require_pos_int(c64, "prompt_tokens", f"{name}.c1.64k_code_frozen"),
        "reps": _require_pos_int(c64, "reps", f"{name}.c1.64k_code_frozen"),
        "ttft_ms": _median(c64, "ttft_ms", f"{name}.c1.64k_code_frozen", positive=True),
        "ms_per_step": _median(c64, "ms_per_step", f"{name}.c1.64k_code_frozen", positive=True),
        "tok_per_step": _median(c64, "tok_per_step", f"{name}.c1.64k_code_frozen", positive=True),
        "drafts_accepted": _median(c64, "drafts_accepted", f"{name}.c1.64k_code_frozen"),
        "cluster_tf_total": _median(c64, "cluster_tf_total", f"{name}.c1.64k_code_frozen"),
        "c8_pf_ptok_s": _median(c8pf, "ptok_s", f"{name}.concurrent.c8_prefill_64k_1", positive=True),
        "c8_pf_tfs": _median(c8pf, "useful_fp8_tfs_4x", f"{name}.concurrent.c8_prefill_64k_1"),
        "c8_pf_tfw": c8pf.get("useful_tfs_per_w"),
        "c8_code_ctok_s": _median(c8code, "agg_ctok_s", f"{name}.concurrent.c8_distinct_code", positive=True),
    }


def compute_ai_metrics(bench_dir: Path = BENCH) -> dict[str, Any]:
    b1 = _extract_mode_a_build(load_json(bench_dir, "goal10_modeA_1_stock_mia.json"), "b1")
    b2 = _extract_mode_a_build(load_json(bench_dir, "goal10_modeA_2_pearl_ctrl_tma0.json"), "b2")
    b3 = _extract_mode_a_build(load_json(bench_dir, "goal10_modeA_3_pearl_opt_only.json"), "b3")
    b4 = _extract_mode_a_build(load_json(bench_dir, "goal10_modeA_4_pearl_opt_off.json"), "b4")
    b5 = _extract_mode_a_build(load_json(bench_dir, "goal10_modeA_5_pearl_plus_ai_turbo.json"), "b5")
    b6 = _extract_mode_a_build(load_json(bench_dir, "goal10_modeA_6_full_opt_mining_off.json"), "b6")

    stk_ttft = b1["ttft_ms"]
    stk_ms = b1["ms_per_step"]
    stk_tps_step = b1["tok_per_step"]
    stk_drafts = b1["drafts_accepted"]
    stk_norm = stk_tps_step / (stk_ms / 1000.0)
    stk_c8pf = b1["c8_pf_ptok_s"]
    stk_c8code = b1["c8_code_ctok_s"]

    p3_ttft = b3["ttft_ms"]
    p4_ttft = b4["ttft_ms"]
    p3_ms = b3["ms_per_step"]
    p4_ms = b4["ms_per_step"]
    p6_ms = b6["ms_per_step"]
    p3_norm = stk_tps_step / (p3_ms / 1000.0)
    p6_norm = stk_tps_step / (p6_ms / 1000.0)

    ttft_vs_stk = pct(p3_ttft, stk_ttft)
    ttft_vs_off = pct(p3_ttft, p4_ttft)
    ms_vs_stk = pct(p3_ms, stk_ms)
    p4_ms_vs_stk = pct(p4_ms, stk_ms)
    norm_vs_stk = pct(p3_norm, stk_norm)
    p6_norm_vs_stk = pct(p6_norm, stk_norm)
    c8pf_vs_stk = pct(b3["c8_pf_ptok_s"], stk_c8pf)
    c8code_vs_stk = pct(b3["c8_code_ctok_s"], stk_c8code)
    c8code_ai_gain = pct(b5["c8_code_ctok_s"], stk_c8code)

    builds = [
        ("1. Stock Mia", b1, "#64748b", "#cbd5e1"),
        ("4. Binary OFF", b4, "#94a3b8", "#e2e8f0"),
        ("3. Pearl Opts", b3, "url(#skyGrad)", "#38bdf8"),
        ("2. Pearl TMA=0", b2, "#475569", "#94a3b8"),
        ("6. [AI] Only†", b6, "url(#amberGrad)", "#fbbf24"),
        ("5. [PEARL]+[AI]†", b5, "url(#purpGrad)", "#c084fc"),
    ]
    rows = [
        ("4. Binary OFF (0 TF)",
         -pct(b4["ttft_ms"], stk_ttft),
         pct(b4["c8_pf_ptok_s"], stk_c8pf),
         pct(b4["c8_code_ctok_s"], stk_c8code)),
        ("3. Pearl Opts Only",
         -pct(b3["ttft_ms"], stk_ttft),
         pct(b3["c8_pf_ptok_s"], stk_c8pf),
         pct(b3["c8_code_ctok_s"], stk_c8code)),
        ("6. [AI] Only (0 TF)†",
         -pct(b6["ttft_ms"], stk_ttft),
         pct(b6["c8_pf_ptok_s"], stk_c8pf),
         pct(b6["c8_code_ctok_s"], stk_c8code)),
        ("5. [PEARL]+[AI]†",
         -pct(b5["ttft_ms"], stk_ttft),
         pct(b5["c8_pf_ptok_s"], stk_c8pf),
         pct(b5["c8_code_ctok_s"], stk_c8code)),
    ]

    return {
        "prompt_tokens": b1["prompt_tokens"],
        "reps": b1["reps"],
        "stk_ttft": stk_ttft,
        "p3_ttft": p3_ttft,
        "p4_ttft": p4_ttft,
        "stk_ms": stk_ms,
        "p3_ms": p3_ms,
        "stk_tps_step": stk_tps_step,
        "stk_drafts": stk_drafts,
        "stk_norm": stk_norm,
        "p3_norm": p3_norm,
        "p6_norm": p6_norm,
        "pf_tf3": b3["cluster_tf_total"],
        "c8_tfs3": b3["c8_pf_tfs"],
        "ttft_vs_stk": ttft_vs_stk,
        "ttft_vs_off": ttft_vs_off,
        "ms_vs_stk": ms_vs_stk,
        "p4_ms_vs_stk": p4_ms_vs_stk,
        "norm_vs_stk": norm_vs_stk,
        "p6_norm_vs_stk": p6_norm_vs_stk,
        "c8pf_vs_stk": c8pf_vs_stk,
        "c8code_vs_stk": c8code_vs_stk,
        "c8code_ai_gain": c8code_ai_gain,
        "builds": builds,
        "rows": rows,
    }


def render_ai_svg(m: dict[str, Any]) -> str:
    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 520" width="1200" height="520" role="img" aria-label="Verified 10-Repeat 6-Build AI Overhead and Attribution">',
        COMMON_DEFS,
        '  <rect width="1200" height="520" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="518" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        f'  <text x="44" y="46" class="sans" font-size="24" font-weight="700" fill="#f8fafc">1. Verified {m["reps"]}-Repeat AI Overhead &amp; [PEARL] vs [AI] Attribution</text>',
        f'  <text x="44" y="70" class="sans" font-size="13.5" fill="#94a3b8">Frozen {m["prompt_tokens"]:,}-tok prompt · zero cache (reused=0) · temp=0 · idle=0% · {m["reps"]} repeats/build · normalized for speculative drafts/step</text>',
        # Big 3-card hero strip (Honest Build 3 Pearl-only overhead)
        '  <g transform="translate(44, 90)">',
        '    <rect x="0" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#1e3a5f"/>',
        '    <text x="20" y="25" class="sans" font-size="11.5" font-weight="700" fill="#38bdf8">64K PREFILL OVERHEAD (PEARL ONLY)</text>',
        f'    <text x="20" y="57" class="mono" font-size="26" font-weight="700" fill="#f8fafc">{m["ttft_vs_off"]:+.1f}% / {m["ttft_vs_stk"]:+.1f}%</text>',
        f'    <text x="20" y="75" class="sans" font-size="11.5" fill="#94a3b8">vs OFF / Stock ({m["p3_ttft"]/1000:.2f}s vs {m["stk_ttft"]/1000:.2f}s) · {m["pf_tf3"]:.0f} TF testnet2</text>',
        '    <rect x="378" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#78350f"/>',
        '    <text x="398" y="25" class="sans" font-size="11.5" font-weight="700" fill="#fbbf24">C=1 DECODE HARDWARE COST (NORMALIZED)</text>',
        f'    <text x="398" y="57" class="mono" font-size="26" font-weight="700" fill="#fef3c7">{m["ms_vs_stk"]:+.1f}% ms/step</text>',
        f'    <text x="398" y="75" class="sans" font-size="11.5" fill="#94a3b8">Norm tok/s {m["norm_vs_stk"]:+.1f}% ({m["stk_norm"]:.1f}→{m["p3_norm"]:.1f}) · Binary OFF: {m["p4_ms_vs_stk"]:+.1f}% bit-exact</text>',
        '    <rect x="756" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="776" y="25" class="sans" font-size="11.5" font-weight="700" fill="#34d399">C=8 FLEET (PEARL ONLY / WITH [AI] WIDE-64)</text>',
        f'    <text x="776" y="57" class="mono" font-size="22" font-weight="700" fill="#34d399">{m["c8pf_vs_stk"]:+.1f}% pf · {m["c8code_vs_stk"]:+.1f}% code</text>',
        f'    <text x="776" y="75" class="sans" font-size="11.5" fill="#94a3b8">{m["c8_tfs3"]:.1f} TF/s prefill · [AI] Wide-64 lifts C=8 code {m["c8code_ai_gain"]:+.1f}%</text>',
        '  </g>',
        # Left card: Normalized C=1 decode speed
        '  <rect x="44" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>',
        f'  <text x="68" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">64K C=1 Hardware Speed: Norm tok/s ↑ (Locked @ {m["stk_drafts"]:.2f} dr/step)</text>',
    ]

    stk_tps_step = m["stk_tps_step"]
    norms = [stk_tps_step / (doc["ms_per_step"] / 1000.0) for _, doc, _, _ in m["builds"]]
    min_v = min(90.0, math.floor(min(norms) - 2.0))
    max_v = max(105.0, math.ceil(max(norms) + 2.0))
    x0 = 186.0
    sc = 225.0 / (max_v - min_v)
    stk_x = x0 + (m["stk_norm"] - min_v) * sc
    p.append(f'  <line x1="{stk_x:.1f}" y1="238" x2="{stk_x:.1f}" y2="444" stroke="#fbbf24" stroke-width="1.5" stroke-dasharray="4,4"/>')
    for i, (lbl, doc, fill, tc) in enumerate(m["builds"]):
        y = 244 + i * 33
        ms = doc["ms_per_step"]
        norm = stk_tps_step / (ms / 1000.0)
        w = max(12.0, (norm - min_v) * sc)
        p.append(f'  <text x="174" y="{y + 16}" class="sans" font-size="12.5" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{x0:.1f}" y="{y + 2}" width="{w:.1f}" height="20" rx="5" fill="{fill}"/>')
        p.append(f'  <text x="{x0 + w + 8:.1f}" y="{y + 16}" class="mono" font-size="12" font-weight="700" fill="{tc}">{norm:.1f} ({ms:.2f}ms)</text>')
    p.append(f'  <text x="68" y="466" class="sans" font-size="11.5" fill="#94a3b8">†Builds 5–6 include unreleased C=1 decode flags ({m["p6_norm_vs_stk"]:+.1f}% regression; disabled in prod).</text>')

    # Right card: 3-metric comparison across key builds
    p.append('  <rect x="616" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append('  <text x="640" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">Throughput Impact Across Workloads (% Δ vs Stock Mia)</text>')
    p.append('  <text x="640" y="242" class="sans" font-size="11.5" fill="#94a3b8">Positive = faster than Stock Mia · Negative = real Pearl mining cost</text>')

    p.append('  <rect x="640" y="254" width="12" height="10" rx="2" fill="url(#skyGrad)"/>')
    p.append('  <text x="657" y="263" class="sans" font-size="11.5" fill="#cbd5e1">64K Prefill Speed</text>')
    p.append('  <rect x="780" y="254" width="12" height="10" rx="2" fill="url(#amberGrad)"/>')
    p.append('  <text x="797" y="263" class="sans" font-size="11.5" fill="#cbd5e1">C=8 Prefill (ptok/s)</text>')
    p.append('  <rect x="935" y="254" width="12" height="10" rx="2" fill="url(#emGrad)"/>')
    p.append('  <text x="952" y="263" class="sans" font-size="11.5" fill="#cbd5e1">C=8 Coding (tok/s)</text>')

    max_abs_pct = max(25.0, max(abs(v) for _, a, b, c in m["rows"] for v in (a, b, c)))
    x_zero = 868.0
    sc_p = 185.0 / max_abs_pct
    p.append(f'  <line x1="{x_zero:.1f}" y1="274" x2="{x_zero:.1f}" y2="452" stroke="#475569" stroke-width="1.5"/>')
    for i, (lbl, v_pf, v_c8p, v_c8c) in enumerate(m["rows"]):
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

    p.append('  <text x="44" y="502" class="sans" font-size="11.5" fill="#64748b">Source: benchmarks/goal10_modeA_*.json (scripts/gen_release_charts.py) · Audit: docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md</text>')
    p.append("</svg>")
    return "\n".join(p) + "\n"


def write_ai_chart(bench_dir: Path = BENCH, out_svg: Path = OUT_AI) -> dict[str, Any]:
    metrics = compute_ai_metrics(bench_dir)
    svg_text = render_ai_svg(metrics)
    out_svg.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {out_svg} ({out_svg.stat().st_size} bytes)")
    return metrics


def compute_efficiency_metrics(bench_dir: Path = BENCH) -> dict[str, Any]:
    b2 = load_json(bench_dir, "goal10_modeA_2_pearl_ctrl_tma0.json")
    b3 = load_json(bench_dir, "goal10_modeA_3_pearl_opt_only.json")
    b5 = load_json(bench_dir, "goal10_modeA_5_pearl_plus_ai_turbo.json")
    ib2 = load_json(bench_dir, "goal10_modeB_idle75_2_pearl_ctrl_tma0.json")
    ib3 = load_json(bench_dir, "goal10_modeB_idle75_3_pearl_opt_only.json")
    mc = load_json(bench_dir, "goal10_modeC_gap_idle75_5_pearl_plus_ai_turbo.json")

    ib_reps = _require_pos_int(ib3, "reps", "ib3")
    ib_window_s = _require_pos_int(ib3, "window_s", "ib3")
    ib_cap_w = _require_pos_int(ib3, "power_cap_w", "ib3")

    tmac2 = _median(ib2, "tmac_s", "ib2", positive=True)
    tmac3 = _median(ib3, "tmac_s", "ib3", positive=True)
    tmac2_min = _require_num(_require_dict(ib2, "tmac_s", "ib2"), "min", "ib2.tmac_s", positive=True)
    tmac2_max = _require_num(_require_dict(ib2, "tmac_s", "ib2"), "max", "ib2.tmac_s", positive=True)
    tmac_gain = pct(tmac3, tmac2)

    tpw2 = _median(ib2, "tops_per_w", "ib2", positive=True)
    tpw3 = _median(ib3, "tops_per_w", "ib3", positive=True)
    tpw_gain = pct(tpw3, tpw2)

    tpdw2 = _median(ib2, "tops_per_dw", "ib2", positive=True)
    tpdw3 = _median(ib3, "tops_per_dw", "ib3", positive=True)
    w2 = _median(ib2, "cluster_w", "ib2", positive=True)
    w3 = _median(ib3, "cluster_w", "ib3", positive=True)
    temp2 = _median(ib2, "max_temp_c", "ib2", positive=True)
    temp3 = _median(ib3, "max_temp_c", "ib3", positive=True)

    b2_c8pf = _require_dict(_require_dict(b2, "concurrent", "b2"), "c8_prefill_64k_1", "b2.concurrent")
    b3_c8pf = _require_dict(_require_dict(b3, "concurrent", "b3"), "c8_prefill_64k_1", "b3.concurrent")
    b5_c8pf = _require_dict(_require_dict(b5, "concurrent", "b5"), "c8_prefill_64k_1", "b5.concurrent")
    b3_64k = _require_dict(_require_dict(b3, "c1", "b3"), "64k_code_frozen", "b3.c1")

    pf_tf3 = _median(b3_64k, "cluster_tf_total", "b3.c1.64k", positive=True)
    c8_tfs2 = _median(b2_c8pf, "useful_fp8_tfs_4x", "b2.c8pf", positive=True)
    c8_tfs3 = _median(b3_c8pf, "useful_fp8_tfs_4x", "b3.c8pf", positive=True)
    c8_tfs5 = _median(b5_c8pf, "useful_fp8_tfs_4x", "b5.c8pf", positive=True)
    c8_tfw2 = _require_num(b2_c8pf, "useful_tfs_per_w", "b2.c8pf", positive=True)
    c8_tfw3 = _require_num(b3_c8pf, "useful_tfs_per_w", "b3.c8pf", positive=True)
    c8_tfw5 = _require_num(b5_c8pf, "useful_tfs_per_w", "b5.c8pf", positive=True)

    mc_c8 = _require_dict(_require_dict(mc, "concurrent", "mc"), "c8_distinct_code", "mc.concurrent")
    b5_c8 = _require_dict(_require_dict(b5, "concurrent", "b5"), "c8_distinct_code", "b5.concurrent")
    gap_c8_tmac = _median(mc_c8, "gap_tmac_s", "mc.c8", positive=True)
    gap_c8_ttft_d = pct(
        _median(mc_c8, "median_ttft_ms", "mc.c8", positive=True),
        _median(b5_c8, "median_ttft_ms", "b5.c8", positive=True),
    )
    gap_c8_wall_d = pct(
        _median(mc_c8, "wall_s", "mc.c8", positive=True),
        _median(b5_c8, "wall_s", "b5.c8", positive=True),
    )

    mc_64k = _require_dict(_require_dict(mc, "c1", "mc"), "64k_code_frozen", "mc.c1")
    b5_64k = _require_dict(_require_dict(b5, "c1", "b5"), "64k_code_frozen", "b5.c1")
    gap_64k_ttft_d = pct(
        _median(mc_64k, "ttft_ms", "mc.c1.64k", positive=True),
        _median(b5_64k, "ttft_ms", "b5.c1.64k", positive=True),
    )

    return {
        "ib_reps": ib_reps,
        "ib_window_s": ib_window_s,
        "ib_cap_w": ib_cap_w,
        "tmac2": tmac2,
        "tmac3": tmac3,
        "tmac2_min": tmac2_min,
        "tmac2_max": tmac2_max,
        "tmac_gain": tmac_gain,
        "tpw2": tpw2,
        "tpw3": tpw3,
        "tpw_gain": tpw_gain,
        "tpdw2": tpdw2,
        "tpdw3": tpdw3,
        "w2": w2,
        "w3": w3,
        "temp2": temp2,
        "temp3": temp3,
        "pf_tf3": pf_tf3,
        "c8_tfs2": c8_tfs2,
        "c8_tfs3": c8_tfs3,
        "c8_tfs5": c8_tfs5,
        "c8_tfw2": c8_tfw2,
        "c8_tfw3": c8_tfw3,
        "c8_tfw5": c8_tfw5,
        "gap_c8_tmac": gap_c8_tmac,
        "gap_c8_ttft_d": gap_c8_ttft_d,
        "gap_c8_wall_d": gap_c8_wall_d,
        "gap_64k_ttft_d": gap_64k_ttft_d,
    }


def render_efficiency_svg(m: dict[str, Any]) -> str:
    tmac2, tmac3, tmac_gain = m["tmac2"], m["tmac3"], m["tmac_gain"]
    tpw2, tpw3, tpw_gain = m["tpw2"], m["tpw3"], m["tpw_gain"]
    tpdw2, tpdw3 = m["tpdw2"], m["tpdw3"]
    w2, w3 = m["w2"], m["w3"]
    temp_lo = min(m["temp2"], m["temp3"])
    temp_hi = max(m["temp2"], m["temp3"])

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 520" width="1200" height="520" role="img" aria-label="Verified 10-Repeat Mining Output and Power Efficiency">',
        COMMON_DEFS,
        '  <rect width="1200" height="520" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="518" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',
        f'  <text x="44" y="46" class="sans" font-size="24" font-weight="700" fill="#f8fafc">2. Verified {m["ib_reps"]}-Repeat Mining Output &amp; Power Efficiency</text>',
        f'  <text x="44" y="70" class="sans" font-size="13.5" fill="#94a3b8">Separated modes &amp; units: Mode B Standalone Idle V3 (mainnet, {m["ib_cap_w"]} W cap) vs Mode A Duplex V4 FP8 (testnet2, idle=0%)</text>',
        # Big 3-card hero strip
        '  <g transform="translate(44, 90)">',
        '    <rect x="0" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#78350f"/>',
        f'    <text x="20" y="25" class="sans" font-size="11.5" font-weight="700" fill="#fbbf24">MODE B: {m["ib_cap_w"]}W IDLE V3 (MAINNET, {m["ib_reps"]} REPS)</text>',
        f'    <text x="20" y="57" class="mono" font-size="25" font-weight="700" fill="#fef3c7">{tmac3:.1f} T-MAC/s</text>',
        f'    <text x="224" y="56" class="mono" font-size="14" font-weight="700" fill="#34d399">{tmac_gain:+.1f}% vs TMA=0</text>',
        f'    <text x="20" y="75" class="sans" font-size="11.5" fill="#94a3b8">{tmac3*2:.1f} TOP/s @ {w3:.0f}W ({m["temp3"]:.0f}°C unthrottled peak)</text>',
        '    <rect x="378" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="398" y="25" class="sans" font-size="11.5" font-weight="700" fill="#34d399">V3 IDLE POWER EFFICIENCY (MAINNET)</text>',
        f'    <text x="398" y="57" class="mono" font-size="25" font-weight="700" fill="#34d399">{tpw3:.3f} TOP/W</text>',
        f'    <text x="588" y="56" class="mono" font-size="14" font-weight="700" fill="#34d399">{tpw_gain:+.1f}%</text>',
        f'    <text x="398" y="75" class="sans" font-size="11.5" fill="#94a3b8">{tpdw3:.3f} TOP/s per ΔW (vs {tpw2:.3f} / {tpdw2:.3f} TMA=0)</text>',
        '    <rect x="756" y="0" width="356" height="84" rx="14" fill="#131c2e" stroke="#581c87"/>',
        '    <text x="776" y="25" class="sans" font-size="11.5" font-weight="700" fill="#c084fc">MODE A: USEFUL V4 FP8 (TESTNET2)</text>',
        f'    <text x="776" y="57" class="mono" font-size="25" font-weight="700" fill="#f3e8ff">{m["c8_tfs3"]:.1f} TF/s</text>',
        f'    <text x="920" y="56" class="mono" font-size="13.5" font-weight="700" fill="#38bdf8">{m["pf_tf3"]:.0f} TF / 64K</text>',
        f'    <text x="776" y="75" class="sans" font-size="11.5" fill="#94a3b8">c8_prefill ({m["c8_tfw3"]:.3f} TF/s/W) · V4 not yet on mainnet</text>',
        '  </g>',
        # Left card: Mode B Standalone V3 Idle (Mainnet) — TMA=0 vs TMA=1
        '  <rect x="44" y="192" width="540" height="286" rx="14" fill="#111827" stroke="#1e293b"/>',
        f'  <text x="68" y="222" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">Mode B: Standalone Idle V3 @ {m["ib_cap_w"]} W Cap (Mainnet, {m["ib_reps"]} Repeats)</text>',
        f'  <text x="68" y="242" class="sans" font-size="11.5" fill="#94a3b8">Zero inference traffic · {m["ib_reps"]}×{m["ib_window_s"]}s steady-state windows (no synthetic peak padding)</text>',
    ]

    xl = 200.0
    max_tmac = max(300.0, tmac2, tmac3)
    sc_t = 240.0 / max_tmac
    p.append('  <text x="68" y="272" class="sans" font-size="12.5" font-weight="700" fill="#fbbf24">Sustained Cluster Hashrate (T-MAC/s ↑)</text>')
    for i, (lbl, val, fill, tc, sub) in enumerate([
        ("2. Pearl TMA=0", tmac2, "#64748b", "#cbd5e1", f"{tmac2:.1f} ({m['tmac2_min']:.0f}–{m['tmac2_max']:.0f})"),
        ("3. Pearl TMA=1 ★", tmac3, "url(#amberGrad)", "#fbbf24", f"{tmac3:.1f} ({tmac_gain:+.1f}%)"),
    ]):
        y = 282 + i * 32
        p.append(f'  <text x="188" y="{y + 15}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        p.append(f'  <rect x="{xl:.1f}" y="{y + 2}" width="{val*sc_t:.1f}" height="18" rx="4" fill="{fill}"/>')
        p.append(f'  <text x="{xl + val*sc_t + 8:.1f}" y="{y + 15}" class="mono" font-size="12" font-weight="700" fill="{tc}">{sub}</text>')

    max_eff = max(2.4, tpw2, tpw3, tpdw3)
    sc_e = 240.0 / max_eff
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
    p.append(f'  <text x="640" y="242" class="sans" font-size="11.5" fill="#94a3b8">Sustained cluster V4 FP8 on c8_prefill_64k_1 ({m["ib_reps"]} repeats, idle=0%)</text>')

    xr = 782.0
    max_tfs = max(50.0, m["c8_tfs2"], m["c8_tfs3"], m["c8_tfs5"])
    sc_u = 225.0 / max_tfs
    for i, (lbl, val, fill, tc, sub) in enumerate([
        ("1/4/6. Mining OFF", 0.0, "#475569", "#94a3b8", "0.0 TF/s"),
        ("2. Pearl TMA=0", m["c8_tfs2"], "#64748b", "#cbd5e1", f"{m['c8_tfs2']:.1f} TF/s ({m['c8_tfw2']:.3f} TF/W)"),
        ("3. Pearl Opts ★", m["c8_tfs3"], "url(#purpGrad)", "#c084fc", f"{m['c8_tfs3']:.1f} TF/s ({m['c8_tfw3']:.3f} TF/W)"),
        ("5. [PEARL]+[AI]", m["c8_tfs5"], "url(#skyGrad)", "#38bdf8", f"{m['c8_tfs5']:.1f} TF/s ({m['c8_tfw5']:.3f} TF/W)"),
    ]):
        y = 256 + i * 28
        p.append(f'  <text x="770" y="{y + 14}" class="sans" font-size="12" font-weight="700" fill="#f8fafc" text-anchor="end">{lbl}</text>')
        bw = max(4.0, val * sc_u)
        p.append(f'  <rect x="{xr:.1f}" y="{y + 2}" width="{bw:.1f}" height="16" rx="4" fill="{fill}"/>')
        p.append(f'  <text x="{xr + bw + 8:.1f}" y="{y + 14}" class="mono" font-size="11.5" font-weight="700" fill="{tc}">{sub}</text>')

    p.append('  <line x1="640" y1="378" x2="1132" y2="378" stroke="#1e293b"/>')
    p.append(f'  <text x="640" y="402" class="sans" font-size="13" font-weight="700" fill="#34d399">Mode C: Live {m["ib_cap_w"]} W Gap Mining Between Requests (10 s Gaps)</text>')
    p.append(f'  <text x="640" y="424" class="sans" font-size="12" fill="#cbd5e1">• C=8 coding wake-up cost: <tspan class="mono" font-weight="700" fill="#34d399">{m["gap_c8_ttft_d"]:+.1f}% TTFT</tspan> ({fmt_zero_pct(m["gap_c8_wall_d"])} wall) while earning <tspan class="mono" font-weight="700" fill="#fbbf24">{m["gap_c8_tmac"]:.1f} T-MAC/s</tspan> in gaps.</text>')
    p.append(f'  <text x="640" y="445" class="sans" font-size="11.5" fill="#cbd5e1">• 64K / 32K C=1 ran {m["gap_64k_ttft_d"]:+.1f}% faster TTFT in Mode C (GB10 warm-SoC boost; GPU events).</text>')
    p.append(f'  <text x="640" y="465" class="sans" font-size="11.5" fill="#94a3b8">• Run pearl-watchdog (med ≤70°C / high ≤78°C) to avoid {temp_lo:.0f}–{temp_hi:.0f}°C sustained soak.</text>')

    p.append('  <text x="44" y="502" class="sans" font-size="11.5" fill="#64748b">Source: benchmarks/goal10_mode{A,B,C}_*.json (scripts/gen_release_charts.py) · Audit: docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md</text>')
    p.append("</svg>")
    return "\n".join(p) + "\n"


def write_efficiency_chart(bench_dir: Path = BENCH, out_svg: Path = OUT_EFF) -> dict[str, Any]:
    metrics = compute_efficiency_metrics(bench_dir)
    svg_text = render_efficiency_svg(metrics)
    out_svg.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {out_svg} ({out_svg.stat().st_size} bytes)")
    return metrics


def main() -> None:
    write_ai_chart()
    write_efficiency_chart()


if __name__ == "__main__":
    main()
