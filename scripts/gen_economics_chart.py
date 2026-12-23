#!/usr/bin/env python3
"""Generate assets/daily-yield-economics-4x-spark.svg — PoUW Economics:
Marginal Cost per PRL, Workload Scaling, and 4x DGX Spark Hybrid Strategy.

Grounded 100% in committed benchmark JSONs (strict schema validation, zero
silent fallbacks, zero hardcoded stale prices/margins/hashrates):
  - benchmarks/prl_price_30d.json
  - benchmarks/tee_prices_live.json
  - benchmarks/e2e_economic_crossover_v02.json
  - benchmarks/goal10_modeA_3_pearl_opt_only.json
  - benchmarks/goal10_modeB_idle75_3_pearl_opt_only.json
  - benchmarks/v03_idle_profile_sweep.json

Run: python3 scripts/gen_economics_chart.py
"""
from collections import defaultdict
import html
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_SVG = ROOT / "assets" / "daily-yield-economics-4x-spark.svg"

# Fixed scenario assumptions (clearly documented hardware & model-class inputs)
CLUSTER_CAPEX_USD = 16000.0
DEPR_YEARS = 3.0
DAYS_PER_MONTH = 30.0
IDLE_HOURS_PER_DAY = 18.0
WORKLOAD_TOKENS_PER_DAY_M = 500.0
PROJ_FP4_TMAC_S = 56.0      # Projected 80% active DS-V4.1-Flash + future FP4/Shared PoUW
PROJ_DENSE_70B_TMAC_S = 106.0  # Projected 80% active Dense FP8 70B on same v0.2+ kernels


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


def _require_pos_float(obj: dict[str, Any], key: str, ctx: str) -> float:
    if key not in obj:
        raise ValueError(f"Missing required key {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Key {ctx}.{key} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Key {ctx}.{key} must be > 0, got {val!r}")
    return fval


def _require_nonneg_float(obj: dict[str, Any], key: str, ctx: str) -> float:
    if key not in obj:
        raise ValueError(f"Missing required key {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Key {ctx}.{key} must be numeric, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"Key {ctx}.{key} must be >= 0, got {val!r}")
    return fval


def _require_pos_int(obj: dict[str, Any], key: str, ctx: str) -> int:
    if key not in obj:
        raise ValueError(f"Missing required key {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Key {ctx}.{key} must be positive int, got {val!r}")
    return val


def _require_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    if key not in obj or not isinstance(obj[key], str) or not obj[key].strip():
        raise ValueError(f"Missing required non-empty string {ctx}.{key}")
    return obj[key]


def _extract_crossover_j_per_tf(eco: dict[str, Any]) -> tuple[float, float]:
    trials = eco.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("e2e_economic_crossover_v02.json missing non-empty 'trials' list")
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in trials:
        if not isinstance(t, dict) or "workload" not in t or "config" not in t:
            raise ValueError("Malformed trial entry in e2e_economic_crossover_v02.json")
        by_cell[(t["workload"], t["config"])].append(t)

    def cell_mean(cfg: str) -> tuple[float, float]:
        rows = by_cell.get(("low_util_mixed", cfg))
        if not rows:
            raise ValueError(f"Missing low_util_mixed/{cfg} trials in crossover JSON")
        e_whs = [
            _require_pos_float(_require_dict(r, "energy", f"{cfg}[{i}]"), "energy_wh", f"{cfg}[{i}].energy")
            for i, r in enumerate(rows)
        ]
        tfs = [_require_nonneg_float(r, "cluster_total_fp8_tflops", f"{cfg}[{i}]") for i, r in enumerate(rows)]
        return sum(e_whs) / len(e_whs) * 3600.0, sum(tfs) / len(tfs)

    e_pure, tf_pure = cell_mean("pure_inference")
    e_dup, tf_dup = cell_mean("duplex_only")
    e_idle, tf_idle = cell_mean("standalone_idle_only")
    if tf_dup <= tf_pure or e_dup <= e_pure:
        raise ValueError("Invalid duplex crossover energy/TFLOP delta")
    if tf_idle <= tf_pure or e_idle <= e_pure:
        raise ValueError("Invalid standalone idle crossover energy/TFLOP delta")
    return (e_dup - e_pure) / (tf_dup - tf_pure), (e_idle - e_pure) / (tf_idle - tf_pure)


def _extract_sweep_profiles(sweep_doc: dict[str, Any]) -> dict[str, dict[str, float]]:
    rows = sweep_doc.get("sweep")
    if not isinstance(rows, list) or not rows:
        raise ValueError("v03_idle_profile_sweep.json missing non-empty 'sweep' list")
    out: dict[str, dict[str, float]] = {}
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"sweep[{i}] must be object")
        name = _require_str(r, "profile", f"sweep[{i}]")
        out[name] = {
            "pct": _require_nonneg_float(r, "pct", f"sweep.{name}"),
            "tmac_s": _require_nonneg_float(r, "cluster_tmac_s", f"sweep.{name}"),
            "avg_w": _require_pos_float(r, "cluster_avg_w", f"sweep.{name}"),
            "max_temp_c": _require_pos_float(r, "max_temp_c", f"sweep.{name}"),
        }
    for req in ("off", "low", "med", "high"):
        if req not in out:
            raise ValueError(f"v03_idle_profile_sweep.json missing required profile '{req}'")
    return out


def compute_economics_metrics(bench_dir: Path = BENCH) -> dict[str, Any]:
    prl = load_json(bench_dir, "prl_price_30d.json")
    tee = load_json(bench_dir, "tee_prices_live.json")
    eco = load_json(bench_dir, "e2e_economic_crossover_v02.json")
    b3 = load_json(bench_dir, "goal10_modeA_3_pearl_opt_only.json")
    ib3 = load_json(bench_dir, "goal10_modeB_idle75_3_pearl_opt_only.json")
    sweep_doc = load_json(bench_dir, "v03_idle_profile_sweep.json")

    price_30d = _require_dict(prl, "price_30d", "prl_price_30d")
    net = _require_dict(prl, "network", "prl_price_30d")

    p_now = _require_pos_float(prl, "active_price_usd", "prl_price_30d")
    window = _require_str(price_30d, "window_range", "prl_price_30d.price_30d")
    n_samples = _require_pos_int(price_30d, "samples", "prl_price_30d.price_30d")
    h_now = _require_pos_float(net, "network_hashrate_emac_s", "prl_price_30d.network")
    daily_network_prl = _require_pos_float(net, "daily_network_prl", "prl_price_30d.network")

    kwh = _require_pos_float(tee, "kwh_rate_usd", "tee_prices_live")
    sub = _require_dict(tee, "subsidy_analysis", "tee_prices_live")
    direct = _require_dict(sub, "direct_per_token_v4_fp8_100pct_busy", "tee_prices_live.subsidy_analysis")
    flash_tf_per_1m = _require_pos_float(direct, "tf_per_1m_cold_input_tokens", "tee_prices_live.direct")

    dup_j, idle_v4_j = _extract_crossover_j_per_tf(eco)

    b3_c8pf = _require_dict(_require_dict(b3, "concurrent", "goal10_modeA_3"), "c8_prefill_64k_1", "goal10_modeA_3.concurrent")
    c8_tfs = _require_pos_float(_require_dict(b3_c8pf, "useful_fp8_tfs_4x", "b3.c8pf"), "median", "b3.c8pf.tfs")
    c8_tmac = c8_tfs / 2.0

    tma_tmac = _require_pos_float(_require_dict(ib3, "tmac_s", "ib3"), "median", "ib3.tmac_s")
    tma_w = _require_pos_float(_require_dict(ib3, "cluster_w", "ib3"), "median", "ib3.cluster_w")
    tma_base_w = _require_pos_float(ib3, "quiet_base_w", "ib3")
    tma_temp_c = _require_pos_float(_require_dict(ib3, "max_temp_c", "ib3"), "median", "ib3.max_temp_c")
    tma_dw = tma_w - tma_base_w
    if tma_dw <= 0.0:
        raise ValueError(f"Expected cluster_w > quiet_base_w in ib3, got {tma_w} <= {tma_base_w}")

    sweeps = _extract_sweep_profiles(sweep_doc)
    off_w = sweeps["off"]["avg_w"]
    high_tmac = sweeps["high"]["tmac_s"]
    high_w = sweeps["high"]["avg_w"]
    if high_tmac <= 0.0:
        raise ValueError("Expected positive cluster_tmac_s for 'high' profile in v03_idle_profile_sweep.json")

    # Core exact network yield identities
    prl_day_per_tmac = daily_network_prl / (h_now * 1e6)
    usd_day_per_tmac = prl_day_per_tmac * p_now
    usd_mo_per_tmac = usd_day_per_tmac * DAYS_PER_MONTH
    prl_per_mtf = (0.5 * daily_network_prl / 86400.0) / h_now
    usd_per_mtf = prl_per_mtf * p_now

    # Panel 1: Marginal electricity cost per PRL mined
    elec_dup_per_mtf = (dup_j * 1e6 / 3.6e6) * kwh
    elec_idle_v4_per_mtf = (idle_v4_j * 1e6 / 3.6e6) * kwh
    dup_cost_prl = elec_dup_per_mtf / prl_per_mtf
    idle_v4_cost_prl = elec_idle_v4_per_mtf / prl_per_mtf
    tma_dw_cost_prl = ((tma_dw / 1000.0) * 24.0 * kwh) / (tma_tmac * prl_day_per_tmac)
    high_wall_cost_prl = ((high_w / 1000.0) * 24.0 * kwh) / (high_tmac * prl_day_per_tmac)

    def margin_pct(cost_prl: float) -> float:
        return (1.0 - cost_prl / p_now) * 100.0

    dup_margin_pct = margin_pct(dup_cost_prl)
    tma_dw_margin_pct = margin_pct(tma_dw_cost_prl)
    idle_v4_margin_pct = margin_pct(idle_v4_cost_prl)
    dup_cliff_x = p_now / dup_cost_prl
    tma_dw_cliff_x = p_now / tma_dw_cost_prl
    idle_v4_cliff_x = p_now / idle_v4_cost_prl
    idle_v4_vs_dup_pct = (idle_v4_cost_prl / dup_cost_prl - 1.0) * 100.0

    # Dedicated 24/7 standalone rig ROI (including 3-year hardware depreciation)
    hw_depr_mo = CLUSTER_CAPEX_USD / (DEPR_YEARS * 365.0) * DAYS_PER_MONTH
    high_gross_24_mo = high_tmac * usd_mo_per_tmac
    high_elec_24_mo = (high_w / 1000.0) * 24.0 * DAYS_PER_MONTH * kwh
    dedicated_roi_mo = high_gross_24_mo - high_elec_24_mo - hw_depr_mo

    # Panel 2: Inference-only net profit scaling across workloads (using measured dup_j J/TF)
    inf_500m_tfs = WORKLOAD_TOKENS_PER_DAY_M * flash_tf_per_1m / 86400.0
    inf_500m_tmac = inf_500m_tfs / 2.0

    def infer_workload_row(label: str, sublabel: str, tmac_s: float, fill: str, color: str) -> dict[str, Any]:
        tfs = tmac_s * 2.0
        mtf_mo = tfs * 86400.0 * DAYS_PER_MONTH / 1e6
        gross_mo = tmac_s * usd_mo_per_tmac
        elec_mo = mtf_mo * elec_dup_per_mtf
        net_mo = gross_mo - elec_mo
        return {
            "label": label,
            "sublabel": sublabel,
            "tmac_s": tmac_s,
            "tfs": tfs,
            "gross_mo": gross_mo,
            "elec_mo": elec_mo,
            "net_mo": net_mo,
            "fill": fill,
            "color": color,
        }

    workloads = [
        infer_workload_row(
            "500M/d DS-V4.1F",
            f"Measured · {flash_tf_per_1m:,.0f} TF/1M",
            inf_500m_tmac,
            "url(#infGrad)",
            "#e9d5ff",
        ),
        infer_workload_row(
            "100% Prefill DS-V4.1F",
            f"Measured · {c8_tfs:.1f} TF/s",
            c8_tmac,
            "url(#infGrad)",
            "#e9d5ff",
        ),
        infer_workload_row(
            "80% DS-V4.1F + FP4",
            "Projected · ~85% FLOPs",
            PROJ_FP4_TMAC_S,
            "#f59e0b",
            "#fde68a",
        ),
        infer_workload_row(
            "80% Dense FP8 70B",
            "Projected · Same Kernels",
            PROJ_DENSE_70B_TMAC_S,
            "url(#netGrad)",
            "#34d399",
        ),
    ]
    workload_scale_x = PROJ_DENSE_70B_TMAC_S / inf_500m_tmac

    # Panel 3: Hybrid strategy cards (500M/d inference PoUW + 18h/day mainnet V3 idle)
    idle_duty = IDLE_HOURS_PER_DAY / 24.0
    inf_prl_day = inf_500m_tmac * prl_day_per_tmac
    inf_gross_mo = workloads[0]["gross_mo"]
    inf_elec_mo = workloads[0]["elec_mo"]

    def hybrid_card(
        title: str,
        stroke: str,
        title_color: str,
        margin_color: str,
        idle_tmac: float,
        idle_w: float,
        base_w: float,
        temp_c: float,
        foot_note: str,
    ) -> dict[str, Any]:
        dw = max(0.0, idle_w - base_w)
        idle_prl_day = idle_tmac * idle_duty * prl_day_per_tmac
        idle_gross_mo = idle_tmac * idle_duty * usd_mo_per_tmac
        idle_elec_mo = (dw / 1000.0) * IDLE_HOURS_PER_DAY * DAYS_PER_MONTH * kwh
        tot_prl_day = inf_prl_day + idle_prl_day
        tot_gross_mo = inf_gross_mo + idle_gross_mo
        tot_elec_mo = inf_elec_mo + idle_elec_mo
        tot_net_mo = tot_gross_mo - tot_elec_mo
        tot_margin = (tot_net_mo / tot_gross_mo) * 100.0 if tot_gross_mo > 0 else 0.0
        return {
            "title": title,
            "stroke": stroke,
            "title_color": title_color,
            "margin_color": margin_color,
            "idle_tmac": idle_tmac,
            "idle_w": idle_w,
            "dw": dw,
            "temp_c": temp_c,
            "prl_day": tot_prl_day,
            "gross_mo": tot_gross_mo,
            "elec_mo": tot_elec_mo,
            "net_mo": tot_net_mo,
            "margin_pct": tot_margin,
            "foot_note": foot_note,
        }

    low = sweeps["low"]
    med = sweeps["med"]
    cards = [
        hybrid_card(
            "0% Idle (Inference Only)",
            "#581c87",
            "#e9d5ff",
            "#c084fc",
            0.0,
            off_w,
            off_w,
            sweeps["off"]["max_temp_c"],
            f"Zero idle heat/noise · ${dup_cost_prl:.2f}/PRL",
        ),
        hybrid_card(
            f"Infer + Low Idle ({low['pct']:.0f}%)",
            "#1e293b",
            "#f8fafc",
            "#38bdf8",
            low["tmac_s"],
            low["avg_w"],
            off_w,
            low["max_temp_c"],
            f"Whisper-quiet · {low['tmac_s']:.1f} T-MAC/s idle",
        ),
        hybrid_card(
            f"Infer + Med Idle ({med['pct']:.0f}%)",
            "#1e3a5f",
            "#38bdf8",
            "#38bdf8",
            med["tmac_s"],
            med["avg_w"],
            off_w,
            med["max_temp_c"],
            f"Balanced desk · {med['tmac_s']:.1f} T-MAC/s idle",
        ),
        hybrid_card(
            "Infer + 75W TMA High ★",
            "#065f46",
            "#34d399",
            "#34d399",
            tma_tmac,
            tma_w,
            tma_base_w,
            tma_temp_c,
            f"{tma_tmac:.1f} T-MAC/s · profits &gt; ${tma_dw_cost_prl:.2f}",
        ),
    ]

    return {
        "p_now": p_now,
        "window": window,
        "n_samples": n_samples,
        "h_now": h_now,
        "kwh": kwh,
        "flash_tf_per_1m": flash_tf_per_1m,
        "prl_day_per_tmac": prl_day_per_tmac,
        "usd_day_per_tmac": usd_day_per_tmac,
        "usd_mo_per_tmac": usd_mo_per_tmac,
        "prl_per_mtf": prl_per_mtf,
        "usd_per_mtf": usd_per_mtf,
        "dup_j": dup_j,
        "idle_v4_j": idle_v4_j,
        "elec_dup_per_mtf": elec_dup_per_mtf,
        "elec_idle_v4_per_mtf": elec_idle_v4_per_mtf,
        "dup_cost_prl": dup_cost_prl,
        "tma_dw_cost_prl": tma_dw_cost_prl,
        "idle_v4_cost_prl": idle_v4_cost_prl,
        "high_wall_cost_prl": high_wall_cost_prl,
        "dup_margin_pct": dup_margin_pct,
        "tma_dw_margin_pct": tma_dw_margin_pct,
        "idle_v4_margin_pct": idle_v4_margin_pct,
        "dup_cliff_x": dup_cliff_x,
        "tma_dw_cliff_x": tma_dw_cliff_x,
        "idle_v4_cliff_x": idle_v4_cliff_x,
        "idle_v4_vs_dup_pct": idle_v4_vs_dup_pct,
        "hw_depr_mo": hw_depr_mo,
        "dedicated_roi_mo": dedicated_roi_mo,
        "tma_tmac": tma_tmac,
        "tma_w": tma_w,
        "tma_dw": tma_dw,
        "high_tmac": high_tmac,
        "high_w": high_w,
        "c8_tfs": c8_tfs,
        "inf_500m_tmac": inf_500m_tmac,
        "workload_scale_x": workload_scale_x,
        "workloads": workloads,
        "cards": cards,
    }


def render_svg(m: dict[str, Any]) -> str:
    e = html.escape
    p_now = m["p_now"]
    h_now = m["h_now"]
    kwh = m["kwh"]

    # Panel 1 dynamic scale (Marginal Power Cost per PRL)
    p1_bars = [
        (f"Duplex V4 ({m['dup_j']:.3f} J/TF)", m["dup_cost_prl"], "url(#netGrad)", "#34d399",
         f"${m['dup_cost_prl']:.3f} ({m['dup_margin_pct']:.0f}% · {m['dup_cliff_x']:.1f}×)"),
        (f"Idle 75W TMA (Δ{m['tma_dw']:.0f}W)", m["tma_dw_cost_prl"], "url(#infGrad)", "#e9d5ff",
         f"${m['tma_dw_cost_prl']:.3f} ({m['tma_dw_margin_pct']:.0f}% · {m['tma_dw_cliff_x']:.1f}×)"),
        (f"Idle V4 ({m['idle_v4_j']:.3f} J/TF)", m["idle_v4_cost_prl"], "url(#idleGrad)", "#38bdf8",
         f"${m['idle_v4_cost_prl']:.3f} ({m['idle_v4_margin_pct']:.0f}% · {m['idle_v4_cliff_x']:.1f}×)"),
        (f"Standalone ({m['high_w']:.0f}W wall)", m["high_wall_cost_prl"], "url(#warnGrad)", "#fca5a5",
         f"${m['high_wall_cost_prl']:.3f} + HW!"),
    ]
    p1_max_val = max(b[1] for b in p1_bars)
    p1_axis_max = max(0.60, math.ceil(p1_max_val * 1.15 / 0.15) * 0.15)
    p1_x0, p1_bar_span = 206.0, 198.0
    p1_sc = p1_bar_span / p1_axis_max

    # Panel 2 dynamic scale (Inference-Only Net Profit $/mo; clean multiples of $20 so 4 intervals are exact integers)
    p2_max_val = max(max(w["net_mo"] for w in m["workloads"]), 1.0)
    p2_axis_max = max(40.0, math.ceil(p2_max_val * 1.05 / 20.0) * 20.0)
    p2_x0, p2_bar_span = 790.0, 210.0
    p2_sc = p2_bar_span / p2_axis_max

    p = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 720" width="1200" height="720" role="img" aria-label="PoUW Economics: Marginal Cost per PRL, Workload Scaling, and 4x DGX Spark Hybrid Operating Strategy">',
        '  <defs>',
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0a0f1a"/>',
        '      <stop offset="100%" stop-color="#0f172a"/>',
        '    </linearGradient>',
        '    <linearGradient id="infGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#7c3aed"/>',
        '      <stop offset="100%" stop-color="#c084fc"/>',
        '    </linearGradient>',
        '    <linearGradient id="netGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#059669"/>',
        '      <stop offset="100%" stop-color="#34d399"/>',
        '    </linearGradient>',
        '    <linearGradient id="idleGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#0284c7"/>',
        '      <stop offset="100%" stop-color="#38bdf8"/>',
        '    </linearGradient>',
        '    <linearGradient id="warnGrad" x1="0%" y1="0%" x2="100%" y2="0%">',
        '      <stop offset="0%" stop-color="#dc2626"/>',
        '      <stop offset="100%" stop-color="#f87171"/>',
        '    </linearGradient>',
        '    <style>',
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }",
        "      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        '    </style>',
        '  </defs>',
        '  <rect width="1200" height="720" rx="18" fill="url(#bgGrad)"/>',
        '  <rect x="1" y="1" width="1198" height="718" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',

        # Header
        '  <text x="40" y="46" class="sans" font-size="22.5" font-weight="700" fill="#f8fafc">Pearl PoUW Economics: Why Inference Beats Standalone Useless Mining</text>',
        f'  <text x="40" y="71" class="sans" font-size="13" fill="#94a3b8">4× DGX Spark (~$16K Capex) · PRL = ${p_now:.2f} ({e(m["window"])} 30d avg, n={m["n_samples"]}) · ${kwh:.3f}/kWh · {h_now:.1f} E-MAC/s · Measured 2×2 &amp; goal10</text>',

        # KPI Strip
        '  <g transform="translate(40, 88)">',
        '    <rect x="0" y="0" width="265" height="72" rx="12" fill="#131c2e" stroke="#065f46"/>',
        f'    <text x="18" y="24" class="sans" font-size="11.5" font-weight="600" fill="#34d399">DUPLEX COST PER PRL ({m["dup_j"]:.3f} J/TF)</text>',
        f'    <text x="18" y="54" class="mono" font-size="24" font-weight="700" fill="#34d399">${m["dup_cost_prl"]:.2f}/PRL</text>',
        f'    <text x="166" y="53" class="mono" font-size="11.5" fill="#94a3b8">{m["dup_margin_pct"]:.0f}% margin</text>',

        '    <rect x="285" y="0" width="265" height="72" rx="12" fill="#131c2e" stroke="#7f1d1d"/>',
        f'    <text x="303" y="24" class="sans" font-size="11.5" font-weight="600" fill="#fca5a5">STANDALONE IDLE V4 ({m["idle_v4_j"]:.3f} J/TF)</text>',
        f'    <text x="303" y="54" class="mono" font-size="24" font-weight="700" fill="#f87171">${m["idle_v4_cost_prl"]:.2f}/PRL</text>',
        f'    <text x="454" y="53" class="mono" font-size="11.5" fill="#fca5a5">+{m["idle_v4_vs_dup_pct"]:.0f}% cost</text>',

        '    <rect x="570" y="0" width="265" height="72" rx="12" fill="#131c2e" stroke="#7f1d1d"/>',
        '    <text x="588" y="24" class="sans" font-size="11.5" font-weight="600" fill="#fca5a5">DEDICATED 24/7 RIG ROI</text>',
        f'    <text x="588" y="54" class="mono" font-size="24" font-weight="700" fill="#ef4444">{m["dedicated_roi_mo"]:+.0f}$/mo</text>',
        f'    <text x="720" y="53" class="mono" font-size="11.5" fill="#94a3b8">incl. ${m["hw_depr_mo"]:.0f} HW</text>',

        '    <rect x="855" y="0" width="265" height="72" rx="12" fill="#131c2e" stroke="#581c87"/>',
        '    <text x="873" y="24" class="sans" font-size="11.5" font-weight="600" fill="#c084fc">DIFFICULTY SURVIVAL CLIFF</text>',
        f'    <text x="873" y="54" class="mono" font-size="24" font-weight="700" fill="#f3e8ff">{m["dup_cliff_x"]:.1f}× dup</text>',
        f'    <text x="996" y="53" class="mono" font-size="11.5" fill="#c084fc">vs {m["idle_v4_cliff_x"]:.1f}× idle</text>',
        '  </g>',

        # Left Panel: Marginal Power Cost per PRL
        '  <rect x="40" y="178" width="550" height="292" rx="14" fill="#111827" stroke="#1e293b"/>',
        '  <text x="64" y="208" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">1. Marginal Power Cost per PRL Mined (Lower Wins)</text>',
        '  <text x="64" y="227" class="sans" font-size="11.5" fill="#94a3b8">Duplex rides on already-paid AI inference · Standalone pays full Watts + Capex</text>',
    ]

    # Fix dedicated ROI formatting to -$349/mo rather than -349$/mo
    roi_str = f"-${abs(m['dedicated_roi_mo']):.0f}/mo" if m["dedicated_roi_mo"] < 0 else f"+${m['dedicated_roi_mo']:.0f}/mo"
    p = [line.replace(f'{m["dedicated_roi_mo"]:+.0f}$/mo', roi_str) for line in p]

    # Panel 1 gridlines & axis ticks
    p.append('  <g stroke="#1e293b" stroke-dasharray="3,4">')
    for i in range(4):
        gx = p1_x0 + p1_bar_span * (i / 3.0)
        p.append(f'    <line x1="{gx:.1f}" y1="248" x2="{gx:.1f}" y2="416"/>')
    p.append('  </g>')
    p.append('  <g class="mono" font-size="10.5" fill="#64748b" text-anchor="middle">')
    for i in range(4):
        gx = p1_x0 + p1_bar_span * (i / 3.0)
        gv = p1_axis_max * (i / 3.0)
        lbl = f"${gv:.2f}/PRL" if i == 3 else f"${gv:.2f}"
        p.append(f'    <text x="{gx:.1f}" y="432">{lbl}</text>')
    p.append('  </g>')

    # Panel 1 bars
    for idx, (lbl, val, fill, tc, annot) in enumerate(p1_bars):
        y = 256 + idx * 38
        bw = max(4.0, min(p1_bar_span, val * p1_sc))
        p.append(f'  <g transform="translate(0, {y})">')
        p.append(f'    <text x="{p1_x0 - 10:.1f}" y="14" class="sans" font-size="11" font-weight="600" fill="{tc}" text-anchor="end">{e(lbl)}</text>')
        p.append(f'    <rect x="{p1_x0:.1f}" y="2" width="{bw:.1f}" height="18" rx="3" fill="{fill}"/>')
        p.append(f'    <text x="{p1_x0 + bw + 8:.1f}" y="15" class="mono" font-size="10.5" font-weight="700" fill="{tc}">{e(annot)}</text>')
        p.append('  </g>')

    p.append(f'  <text x="64" y="456" class="sans" font-size="11" fill="#cbd5e1">Takeaway: Below ${m["idle_v4_cost_prl"]:.2f}/PRL, <tspan fill="#f87171" font-weight="700">uncapped idle V4 loses money</tspan> — <tspan fill="#34d399" font-weight="700">duplex profits to ${m["dup_cost_prl"]:.2f}/PRL</tspan>.</text>')

    # Right Panel: Inference-Only Net Profit Scaling
    p.append('  <rect x="610" y="178" width="550" height="292" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append(f'  <text x="634" y="208" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">2. Inference-Only Net Profit Scales {m["workload_scale_x"]:.0f}× Across Workloads</text>')
    p.append(f'  <text x="634" y="227" class="sans" font-size="11.5" fill="#94a3b8">Zero idle mining · {m["dup_j"]:.3f} J/TF (${m["dup_cost_prl"]:.2f}/PRL, {m["dup_margin_pct"]:.0f}% margin) · V4 mainnet-equiv. proj.</text>')

    p.append('  <g stroke="#1e293b" stroke-dasharray="3,4">')
    for i in range(5):
        gx = p2_x0 + p2_bar_span * (i / 4.0)
        p.append(f'    <line x1="{gx:.1f}" y1="248" x2="{gx:.1f}" y2="416"/>')
    p.append('  </g>')
    p.append('  <g class="mono" font-size="10.5" fill="#64748b" text-anchor="middle">')
    for i in range(5):
        gx = p2_x0 + p2_bar_span * (i / 4.0)
        gv = p2_axis_max * (i / 4.0)
        lbl = f"${gv:.0f}/mo" if i == 4 else f"${gv:.0f}"
        p.append(f'    <text x="{gx:.1f}" y="432">{lbl}</text>')
    p.append('  </g>')

    for idx, w in enumerate(m["workloads"]):
        y = 256 + idx * 38
        bw = max(4.0, min(p2_bar_span, max(0.0, w["net_mo"]) * p2_sc))
        net_lbl = f"+${w['net_mo']:.2f}/mo" if w["net_mo"] >= 0 else f"-${abs(w['net_mo']):.2f}/mo"
        p.append(f'  <g transform="translate(0, {y})">')
        p.append(f'    <text x="{p2_x0 - 10:.1f}" y="11" class="sans" font-size="11.5" font-weight="600" fill="#f8fafc" text-anchor="end">{e(w["label"])}</text>')
        p.append(f'    <text x="{p2_x0 - 10:.1f}" y="24" class="mono" font-size="9.5" fill="#94a3b8" text-anchor="end">{e(w["sublabel"])}</text>')
        p.append(f'    <rect x="{p2_x0:.1f}" y="3" width="{bw:.1f}" height="18" rx="3" fill="{w["fill"]}"/>')
        p.append(f'    <text x="{p2_x0 + bw + 8:.1f}" y="16" class="mono" font-size="10.5" font-weight="700" fill="{w["color"]}">{net_lbl} ({w["tmac_s"]:.1f}T)</text>')
        p.append('  </g>')

    fp4_mult = PROJ_FP4_TMAC_S / m["inf_500m_tmac"]
    dense_mult = PROJ_DENSE_70B_TMAC_S / m["inf_500m_tmac"]
    p.append(f'  <text x="634" y="456" class="sans" font-size="11" fill="#cbd5e1">Note: DeepSeek-V4.1-Flash exposes 23% FP8 FLOPs; <tspan fill="#34d399" font-weight="700">dense FP8 or FP4 unlocks {fp4_mult:.0f}×–{dense_mult:.0f}×</tspan>.</text>')

    # Bottom Panel: Hybrid Strategy
    p.append('  <rect x="40" y="488" width="1120" height="194" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append('  <text x="64" y="518" class="sans" font-size="15.5" font-weight="700" fill="#f8fafc">3. Practical 4× DGX Spark Hybrid Strategy (500M tok/d Active + 18h/day Mainnet V3 Idle)</text>')
    p.append(f'  <text x="64" y="537" class="sans" font-size="11.5" fill="#94a3b8">Run {m["dup_margin_pct"]:.0f}%-margin V4 duplex PoUW during AI work (testnet2 today), then monetize 18 unused hours with live mainnet V3 idle</text>')

    p.append('  <g transform="translate(64, 552)">')
    for idx, c in enumerate(m["cards"]):
        cx = idx * 272
        net_str = f"+${c['net_mo']:.2f}/mo" if c["net_mo"] >= 0 else f"-${abs(c['net_mo']):.2f}/mo"
        net_color = "#34d399" if c["net_mo"] >= 0 else "#f87171"
        if c["idle_tmac"] == 0.0:
            power_sub = f"{c['idle_w']:.1f}W idle · {m['dup_j']:.3f} J/TF duplex"
        else:
            power_sub = f"{c['idle_w']:.1f}W ({c['temp_c']:.0f}°C) · +{c['dw']:.0f}W × 18h"
        p.append(f'    <rect x="{cx}" y="0" width="256" height="114" rx="10" fill="#0d1526" stroke="{c["stroke"]}"/>')
        p.append(f'    <text x="{cx + 14}" y="22" class="sans" font-size="12.5" font-weight="700" fill="{c["title_color"]}">{e(c["title"])}</text>')
        p.append(f'    <text x="{cx + 14}" y="40" class="mono" font-size="10.5" fill="#94a3b8">{e(power_sub)}</text>')
        p.append(f'    <text x="{cx + 14}" y="68" class="mono" font-size="19.5" font-weight="700" fill="{net_color}">{net_str}</text>')
        p.append(f'    <text x="{cx + 146}" y="67" class="mono" font-size="10.5" fill="{c["margin_color"]}">{c["margin_pct"]:.0f}% margin</text>')
        p.append(f'    <text x="{cx + 14}" y="88" class="mono" font-size="10" fill="#cbd5e1">{c["prl_day"]:.3f} PRL/d · -${c["elec_mo"]:.2f} Δelec</text>')
        p.append(f'    <text x="{cx + 14}" y="103" class="sans" font-size="10" fill="#94a3b8">{c["foot_note"]}</text>')
    p.append('  </g>')

    # Footer
    p.append(f'  <text x="40" y="704" class="mono" font-size="10" fill="#64748b">Economics: {m["prl_day_per_tmac"]:.7f} PRL/day/T-MAC/s (${m["usd_per_mtf"]:.4f}/1M TF) · HW depr. = ${m["hw_depr_mo"]:.0f}/mo ($16K / 3yr) · V4 FP8 = mainnet-parity proj.</text>')
    p.append('  <text x="1160" y="704" class="mono" font-size="10" fill="#64748b" text-anchor="end">scripts/gen_economics_chart.py</text>')
    p.append('</svg>')
    return "\n".join(p) + "\n"


def generate(bench_dir: Path = BENCH, out_svg: Path = OUT_SVG) -> dict[str, Any]:
    metrics = compute_economics_metrics(bench_dir)
    svg_text = render_svg(metrics)
    out_svg.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {out_svg} ({out_svg.stat().st_size} bytes)")
    print(f"  Anchor: ${metrics['p_now']:.4f}/PRL ({metrics['window']}) @ {metrics['h_now']:.2f} E-MAC/s")
    print(f"  Duplex ({metrics['dup_j']:.3f} J/TF): ${metrics['dup_cost_prl']:.3f}/PRL ({metrics['dup_margin_pct']:.1f}% margin, {metrics['dup_cliff_x']:.2f}x cliff)")
    print(f"  Idle V4 ({metrics['idle_v4_j']:.3f} J/TF): ${metrics['idle_v4_cost_prl']:.3f}/PRL ({metrics['idle_v4_margin_pct']:.1f}% margin, {metrics['idle_v4_cliff_x']:.2f}x cliff)")
    print(f"  Dedicated 24/7 ROI (incl. ${metrics['hw_depr_mo']:.0f}/mo HW): ${metrics['dedicated_roi_mo']:+.2f}/mo")
    return metrics


if __name__ == "__main__":
    generate()
