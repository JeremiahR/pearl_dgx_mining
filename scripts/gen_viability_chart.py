#!/usr/bin/env python3
"""Generate assets/inference-mining-viability.svg — a log-log regime map showing
when Pearl V4 FP8 inference mining makes economic sense as a function of:
  - Pearl (PRL) price (USD)
  - Network hashrate (E-MAC/s) and synchronized Network Difficulty (M)

Grounded 100% in committed benchmark JSONs (with strict schema validation and
zero silent fallbacks):
  - benchmarks/prl_price_30d.json
  - benchmarks/tee_prices_live.json
  - benchmarks/e2e_economic_crossover_v02.json
  - benchmarks/goal10_modeA_1_stock_mia.json
  - benchmarks/goal10_modeA_3_pearl_opt_only.json

Run: python3 scripts/gen_viability_chart.py
"""
from collections import defaultdict
import html
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_SVG = ROOT / "assets" / "inference-mining-viability.svg"

# Architectural scaling constant: Dense FP8 70B captures ~4.5x more FP8 FLOPs/tok than sparse MoE
DENSE_70B_MULT = 4.5


def load_json(bench_dir: Path, name: str) -> dict[str, Any]:
    path = bench_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"Required benchmark JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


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


def _require_dict(obj: dict[str, Any], key: str, ctx: str) -> dict[str, Any]:
    if key not in obj or not isinstance(obj[key], dict):
        raise ValueError(f"Missing required object {ctx}.{key}")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    if key not in obj or not isinstance(obj[key], str) or not obj[key].strip():
        raise ValueError(f"Missing required non-empty string {ctx}.{key}")
    return obj[key]


def _require_pos_int(obj: dict[str, Any], key: str, ctx: str) -> int:
    if key not in obj:
        raise ValueError(f"Missing required key {ctx}.{key}")
    val = obj[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"Key {ctx}.{key} must be positive int, got {val!r}")
    return val


def extract_crossover_j_per_tf(eco: dict[str, Any]) -> tuple[float, float]:
    """Derive measured marginal J/TF for duplex_only and standalone_idle_only
    in low_util_mixed directly from benchmarks/e2e_economic_crossover_v02.json."""
    trials = eco.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("e2e_economic_crossover_v02.json missing non-empty 'trials' list")

    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in trials:
        if not isinstance(t, dict) or "workload" not in t or "config" not in t:
            raise ValueError("Malformed trial entry in e2e_economic_crossover_v02.json")
        by_cell[(t["workload"], t["config"])].append(t)

    def cell_mean_e_j_and_tf(cfg: str) -> tuple[float, float]:
        rows = by_cell.get(("low_util_mixed", cfg))
        if not rows:
            raise ValueError(f"Missing low_util_mixed/{cfg} trials in crossover JSON")
        e_wh_vals = []
        tf_vals = []
        for idx, r in enumerate(rows):
            energy = _require_dict(r, "energy", f"low_util_mixed.{cfg}[{idx}]")
            e_wh_vals.append(_require_pos_float(energy, "energy_wh", f"low_util_mixed.{cfg}[{idx}].energy"))
            tf_raw = r.get("cluster_total_fp8_tflops")
            if isinstance(tf_raw, bool) or not isinstance(tf_raw, (int, float)) or float(tf_raw) < 0.0:
                raise ValueError(f"Invalid cluster_total_fp8_tflops in low_util_mixed.{cfg}[{idx}]")
            tf_vals.append(float(tf_raw))
        return (sum(e_wh_vals) / len(e_wh_vals) * 3600.0, sum(tf_vals) / len(tf_vals))

    e_pure, tf_pure = cell_mean_e_j_and_tf("pure_inference")
    e_dup, tf_dup = cell_mean_e_j_and_tf("duplex_only")
    e_idle, tf_idle = cell_mean_e_j_and_tf("standalone_idle_only")

    d_tf_dup = tf_dup - tf_pure
    d_tf_idle = tf_idle - tf_pure
    d_e_dup = e_dup - e_pure
    d_e_idle = e_idle - e_pure
    if d_tf_dup <= 0.0 or d_e_dup <= 0.0:
        raise ValueError(f"Invalid duplex delta in crossover JSON: dE={d_e_dup}, dTF={d_tf_dup}")
    if d_tf_idle <= 0.0 or d_e_idle <= 0.0:
        raise ValueError(f"Invalid idle delta in crossover JSON: dE={d_e_idle}, dTF={d_tf_idle}")

    return d_e_dup / d_tf_dup, d_e_idle / d_tf_idle


def compute_viability_metrics(bench_dir: Path = BENCH) -> dict[str, Any]:
    """Load all required JSONs, validate schema strictly, and compute every metric."""
    prl = load_json(bench_dir, "prl_price_30d.json")
    tee = load_json(bench_dir, "tee_prices_live.json")
    eco = load_json(bench_dir, "e2e_economic_crossover_v02.json")
    b1 = load_json(bench_dir, "goal10_modeA_1_stock_mia.json")
    b3 = load_json(bench_dir, "goal10_modeA_3_pearl_opt_only.json")

    price_30d = _require_dict(prl, "price_30d", "prl_price_30d")
    net = _require_dict(prl, "network", "prl_price_30d")

    p_now = _require_pos_float(prl, "active_price_usd", "prl_price_30d")
    window = _require_str(price_30d, "window_range", "prl_price_30d.price_30d")
    n_samples = _require_pos_int(price_30d, "samples", "prl_price_30d.price_30d")
    h_now = _require_pos_float(net, "network_hashrate_emac_s", "prl_price_30d.network")
    d_now_m = _require_pos_float(net, "network_difficulty", "prl_price_30d.network") / 1e6
    daily_network_prl = _require_pos_float(net, "daily_network_prl", "prl_price_30d.network")

    elec_usd_per_kwh = _require_pos_float(tee, "kwh_rate_usd", "tee_prices_live")
    sub = _require_dict(tee, "subsidy_analysis", "tee_prices_live")
    direct = _require_dict(sub, "direct_per_token_v4_fp8_100pct_busy", "tee_prices_live.subsidy_analysis")
    flash_tf_per_1m_in = _require_pos_float(
        direct, "tf_per_1m_cold_input_tokens", "tee_prices_live.subsidy_analysis.direct_per_token_v4_fp8_100pct_busy"
    )
    catalog = _require_dict(tee, "catalog", "tee_prices_live")
    tee_providers = catalog.get("tee_providers")
    if not isinstance(tee_providers, list) or not tee_providers:
        raise ValueError("tee_prices_live.catalog.tee_providers must be a non-empty list")
    batch_tee_in_usd_per_m = min(
        _require_pos_float(prov, "batch_50pct_in_per_m_usd", f"tee_prices_live.catalog.tee_providers[{i}]")
        for i, prov in enumerate(tee_providers)
    )

    duplex_j_per_tf, idle_j_per_tf = extract_crossover_j_per_tf(eco)
    energy_savings_pct = (1.0 - duplex_j_per_tf / idle_j_per_tf) * 100.0

    b1_64k = _require_dict(_require_dict(b1, "c1", "goal10_modeA_1"), "64k_code_frozen", "goal10_modeA_1.c1")
    b3_64k = _require_dict(_require_dict(b3, "c1", "goal10_modeA_3"), "64k_code_frozen", "goal10_modeA_3.c1")
    b1_ttft_ms = _require_pos_float(_require_dict(b1_64k, "ttft_ms", "goal10_modeA_1.c1.64k"), "median", "b1.ttft_ms")
    b3_ttft_ms = _require_pos_float(_require_dict(b3_64k, "ttft_ms", "goal10_modeA_3.c1.64k"), "median", "b3.ttft_ms")
    b3_tf_92k = _require_pos_float(
        _require_dict(b3_64k, "cluster_tf_total", "goal10_modeA_3.c1.64k"), "median", "b3.cluster_tf_total"
    )
    extra_wait_s = (b3_ttft_ms - b1_ttft_ms) / 1000.0
    if extra_wait_s <= 0.0:
        raise ValueError(f"Expected positive TTFT delta between Build 3 and Build 1, got {extra_wait_s:.4f} s")
    wait_mtf_per_hr = b3_tf_92k / extra_wait_s * 3600.0 / 1e6

    prl_per_s = daily_network_prl / 86400.0
    # 1M TF = 0.5e18 MAC; divided by (H * 1e18 MAC/s) => 0.5 / H seconds of network emission
    k_coeff = 0.5 * prl_per_s
    d_per_emac = d_now_m / h_now

    # Marginal electricity cost per 1M TF ($/1M TF)
    elec_duplex_per_mtf = (duplex_j_per_tf * 1e6 / 3.6e6) * elec_usd_per_kwh
    elec_idle_per_mtf = (idle_j_per_tf * 1e6 / 3.6e6) * elec_usd_per_kwh

    # Constant P/H ratios ($ per E-MAC/s) for each regime boundary:
    # 1. Duplex electricity breakeven: k * (P/H) = elec_duplex_per_mtf
    r_duplex_be = elec_duplex_per_mtf / k_coeff
    # 2. Idle electricity breakeven:   k * (P/H) = elec_idle_per_mtf
    r_idle_be = elec_idle_per_mtf / k_coeff
    # 3. 1% pure-duplex TEE discount on batched TEE input floor
    gross_for_1pct_tee = (0.01 * batch_tee_in_usd_per_m) / (flash_tf_per_1m_in / 1e6) + elec_duplex_per_mtf
    r_tee_1pct = gross_for_1pct_tee / k_coeff
    # 4. $1.00/hr extra wait pay on 92K coding (gross)
    gross_for_wait_1hr = 1.00 / wait_mtf_per_hr
    r_wait_1hr = gross_for_wait_1hr / k_coeff
    # 5. $10.00/hr extra wait pay on 92K coding (or ~10% pure-duplex TEE cut)
    gross_for_wait_10hr = 10.00 / wait_mtf_per_hr
    r_wait_10hr = gross_for_wait_10hr / k_coeff
    # 6. Dense 70B FP8 $10/hr wait pay (~4.5x more FP8 FLOPs/tok)
    gross_for_dense_10hr = gross_for_wait_10hr / DENSE_70B_MULT
    r_dense_10hr = r_wait_10hr / DENSE_70B_MULT

    # Today's values at H = h_now
    r_now = p_now / h_now
    p_duplex_be_now = r_duplex_be * h_now
    p_idle_be_now = r_idle_be * h_now
    p_tee_1pct_now = r_tee_1pct * h_now
    p_wait_1hr_now = r_wait_1hr * h_now
    p_wait_10hr_now = r_wait_10hr * h_now
    p_dense_10hr_now = r_dense_10hr * h_now
    wait_now_hr = wait_mtf_per_hr * k_coeff * r_now
    usd_per_mtf_now = k_coeff * r_now
    duplex_margin_pct = max(0.0, (1.0 - elec_duplex_per_mtf / usd_per_mtf_now) * 100.0)
    mult_to_1pct = r_tee_1pct / r_now

    return {
        "p_now": p_now,
        "h_now": h_now,
        "d_now_m": d_now_m,
        "window": window,
        "n_samples": n_samples,
        "daily_network_prl": daily_network_prl,
        "k_coeff": k_coeff,
        "d_per_emac": d_per_emac,
        "elec_usd_per_kwh": elec_usd_per_kwh,
        "duplex_j_per_tf": duplex_j_per_tf,
        "idle_j_per_tf": idle_j_per_tf,
        "energy_savings_pct": energy_savings_pct,
        "extra_wait_s": extra_wait_s,
        "b3_tf_92k": b3_tf_92k,
        "wait_mtf_per_hr": wait_mtf_per_hr,
        "flash_tf_per_1m_in": flash_tf_per_1m_in,
        "batch_tee_in_usd_per_m": batch_tee_in_usd_per_m,
        "dense_70b_mult": DENSE_70B_MULT,
        "elec_duplex_per_mtf": elec_duplex_per_mtf,
        "elec_idle_per_mtf": elec_idle_per_mtf,
        "gross_for_1pct_tee": gross_for_1pct_tee,
        "gross_for_wait_1hr": gross_for_wait_1hr,
        "gross_for_dense_10hr": gross_for_dense_10hr,
        "gross_for_wait_10hr": gross_for_wait_10hr,
        "r_duplex_be": r_duplex_be,
        "r_idle_be": r_idle_be,
        "r_tee_1pct": r_tee_1pct,
        "r_wait_1hr": r_wait_1hr,
        "r_wait_10hr": r_wait_10hr,
        "r_dense_10hr": r_dense_10hr,
        "r_now": r_now,
        "p_duplex_be_now": p_duplex_be_now,
        "p_idle_be_now": p_idle_be_now,
        "p_tee_1pct_now": p_tee_1pct_now,
        "p_wait_1hr_now": p_wait_1hr_now,
        "p_wait_10hr_now": p_wait_10hr_now,
        "p_dense_10hr_now": p_dense_10hr_now,
        "wait_now_hr": wait_now_hr,
        "usd_per_mtf_now": usd_per_mtf_now,
        "duplex_margin_pct": duplex_margin_pct,
        "mult_to_1pct": mult_to_1pct,
    }


def clip_line_to_box(x0: float, y0: float, x1: float, y1: float,
                     xmin: float, xmax: float, ymin: float, ymax: float):
    """Liang-Barsky line clipping in log10 coordinate space."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0:
            if q < 0:
                return None
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def poly_for_band(ratio_lo: float, ratio_hi: float,
                  lx_min: float, lx_max: float, ly_min: float, ly_max: float,
                  sx, sy) -> str:
    """Build an SVG polygon string for the band ratio_lo <= P/H <= ratio_hi
    inside [lx_min, lx_max] x [ly_min, ly_max] (base-10 logs)."""
    n = 120
    xs = [lx_min + (lx_max - lx_min) * i / n for i in range(n + 1)]
    top_pts = []
    bot_pts = []
    l_lo = math.log10(ratio_lo) if ratio_lo > 0 else -99.0
    l_hi = math.log10(ratio_hi) if ratio_hi < 1e9 else 99.0
    for lx in xs:
        y_lo = max(ly_min, min(ly_max, lx + l_lo))
        y_hi = max(ly_min, min(ly_max, lx + l_hi))
        top_pts.append((sx(lx), sy(y_hi)))
        bot_pts.append((sx(lx), sy(y_lo)))
    pts = top_pts + list(reversed(bot_pts))
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def render_svg(m: dict[str, Any]) -> str:
    p_now = m["p_now"]
    h_now = m["h_now"]
    d_now_m = m["d_now_m"]
    window = m["window"]
    n_samples = m["n_samples"]
    k_coeff = m["k_coeff"]
    d_per_emac = m["d_per_emac"]
    elec_usd_per_kwh = m["elec_usd_per_kwh"]
    duplex_j_per_tf = m["duplex_j_per_tf"]
    idle_j_per_tf = m["idle_j_per_tf"]
    energy_savings_pct = m["energy_savings_pct"]
    wait_mtf_per_hr = m["wait_mtf_per_hr"]
    flash_tf_per_1m_in = m["flash_tf_per_1m_in"]
    dense_70b_mult = m["dense_70b_mult"]
    elec_duplex_per_mtf = m["elec_duplex_per_mtf"]
    elec_idle_per_mtf = m["elec_idle_per_mtf"]
    gross_for_1pct_tee = m["gross_for_1pct_tee"]
    gross_for_wait_1hr = m["gross_for_wait_1hr"]
    gross_for_dense_10hr = m["gross_for_dense_10hr"]
    gross_for_wait_10hr = m["gross_for_wait_10hr"]
    r_duplex_be = m["r_duplex_be"]
    r_idle_be = m["r_idle_be"]
    r_tee_1pct = m["r_tee_1pct"]
    r_wait_10hr = m["r_wait_10hr"]
    r_dense_10hr = m["r_dense_10hr"]
    p_duplex_be_now = m["p_duplex_be_now"]
    p_idle_be_now = m["p_idle_be_now"]
    p_tee_1pct_now = m["p_tee_1pct_now"]
    p_wait_1hr_now = m["p_wait_1hr_now"]
    p_wait_10hr_now = m["p_wait_10hr_now"]
    p_dense_10hr_now = m["p_dense_10hr_now"]
    wait_now_hr = m["wait_now_hr"]
    usd_per_mtf_now = m["usd_per_mtf_now"]
    duplex_margin_pct = m["duplex_margin_pct"]
    mult_to_1pct = m["mult_to_1pct"]

    # Chart geometry
    W, H_SVG = 1220, 680
    px0, py0 = 96, 248
    pw, ph = 668, 340
    px1, py1 = px0 + pw, py0 + ph

    h_min, h_max = 10.0, 1000.0
    p_min, p_max = 0.10, 100.0
    lx_min, lx_max = math.log10(h_min), math.log10(h_max)
    ly_min, ly_max = math.log10(p_min), math.log10(p_max)

    def sx(lx: float) -> float:
        return px0 + (lx - lx_min) / (lx_max - lx_min) * pw

    def sy(ly: float) -> float:
        return py1 - (ly - ly_min) / (ly_max - ly_min) * ph

    def line_svg(ratio: float, color: str, width: float = 2.0, dash: str = "") -> str:
        lr = math.log10(ratio)
        seg = clip_line_to_box(lx_min, lx_min + lr, lx_max, lx_max + lr,
                               lx_min, lx_max, ly_min, ly_max)
        if not seg:
            return ""
        x0, y0, x1, y1 = seg
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'  <line x1="{sx(x0):.1f}" y1="{sy(y0):.1f}" '
                f'x2="{sx(x1):.1f}" y2="{sy(y1):.1f}" '
                f'stroke="{color}" stroke-width="{width}"{dash_attr}/>')

    def angled_label(ratio: float, h_anchor: float, text: str, color: str,
                     dy_px: float = -7.0, size: float = 11.0, weight: str = "700") -> str:
        lx = math.log10(h_anchor)
        ly = lx + math.log10(ratio)
        if not (lx_min <= lx <= lx_max and ly_min <= ly <= ly_max):
            return ""
        cx, cy = sx(lx), sy(ly)
        dx_dec = pw / (lx_max - lx_min)
        dy_dec = -ph / (ly_max - ly_min)
        angle = math.degrees(math.atan2(dy_dec, dx_dec))
        return (f'  <g transform="translate({cx:.1f},{cy:.1f}) rotate({angle:.2f})">'
                f'<text x="0" y="{dy_px:.1f}" class="sans" font-size="{size}" '
                f'font-weight="{weight}" fill="{color}" text-anchor="middle">{text}</text></g>')

    # Build polygons for the 5 decision zones
    poly_off = poly_for_band(0.0, r_duplex_be, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_surv = poly_for_band(r_duplex_be, r_idle_be, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_batch = poly_for_band(r_idle_be, r_tee_1pct, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_tee = poly_for_band(r_tee_1pct, r_wait_10hr, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_inter = poly_for_band(r_wait_10hr, 1e12, lx_min, lx_max, ly_min, ly_max, sx, sy)

    # Today's star coordinates (clamped for display if synthetic extreme input)
    now_lx = max(lx_min, min(lx_max, math.log10(h_now)))
    now_ly = max(ly_min, min(ly_max, math.log10(p_now)))
    now_x = sx(now_lx)
    now_y = sy(now_ly)

    # Right-side scenario table rows (100% computed at current H = h_now)
    scenarios = [
        ("Below Power Floor", f"< ${p_duplex_be_now:.2f}", f"> {p_now/r_duplex_be:.0f} E",
         f"< ${elec_duplex_per_mtf:.3f}", f"< ${wait_mtf_per_hr*elec_duplex_per_mtf:.2f}/hr",
         "Turn ALL Mining OFF", "#fb7185", "#2a121b"),
        ("Duplex Survival", f"${p_duplex_be_now:.2f}–${p_idle_be_now:.2f}", f"{p_now/r_idle_be:.0f}–{p_now/r_duplex_be:.0f} E",
         f"${elec_duplex_per_mtf:.3f}–${elec_idle_per_mtf:.3f}",
         f"${wait_mtf_per_hr*elec_duplex_per_mtf:.2f}–${wait_mtf_per_hr*elec_idle_per_mtf:.2f}/hr",
         "Duplex ON · Idle OFF", "#fbbf24", "#271d0c"),
        ("TODAY (30d Avg)", f"${p_now:.2f} (1×)", f"{h_now:.0f} E (D={d_now_m:.0f}M)",
         f"${usd_per_mtf_now:.3f}", f"${wait_now_hr:.2f}/hr",
         "Path 1 Idle · Batch Only", "#38bdf8", "#0d2236"),
        ("1% TEE / $1/hr Wait", f"${p_tee_1pct_now:.1f}–${p_wait_1hr_now:.1f}",
         f"~{p_now/r_tee_1pct:.0f} E (D={p_now/r_tee_1pct*d_per_emac:.0f}M)",
         f"${gross_for_1pct_tee:.2f}–${gross_for_wait_1hr:.2f}", "$1.00/hr",
         "Always-ON Batch Fleet", "#34d399", "#0b241d"),
        ("Dense 70B ($10/hr)", f"~${p_dense_10hr_now:.0f} (70B)", f"~{p_now/r_dense_10hr:.1f} E (Flash)",
         f"${gross_for_dense_10hr:.2f} (×{dense_70b_mult:g})", "$10/hr (70B)",
         "Dense FP8 Always-ON", "#a78bfa", "#1e1633"),
        ("Sparse Flash $10/hr", f"≥ ${p_wait_10hr_now:.0f}", f"≤ {p_now/r_wait_10hr:.1f} E",
         f"≥ ${gross_for_wait_10hr:.2f}", "≥ $10/hr",
         "Interactive Always-ON", "#c084fc", "#231438"),
    ]

    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H_SVG}" width="{W}" height="{H_SVG}" role="img" aria-label="When Pearl V4 FP8 Inference Mining Makes Sense: PRL Price vs Network Hashrate and Difficulty">',
        '  <defs>',
        '    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0a0f1a"/>',
        '      <stop offset="100%" stop-color="#0f172a"/>',
        '    </linearGradient>',
        f'    <clipPath id="plotClip"><rect x="{px0}" y="{py0}" width="{pw}" height="{ph}"/></clipPath>',
        '    <style>',
        "      .sans { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif; }",
        "      .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        '    </style>',
        '  </defs>',
        f'  <rect width="{W}" height="{H_SVG}" rx="18" fill="url(#bgGrad)"/>',
        f'  <rect x="1" y="1" width="{W-2}" height="{H_SVG-2}" rx="17" fill="none" stroke="#1e293b" stroke-width="2"/>',

        # Title & Subtitle
        '  <text x="40" y="42" class="sans" font-size="23" font-weight="700" fill="#f8fafc">When Does Inference Mining Make Sense? (Price vs. Hashrate &amp; Difficulty)</text>',
        f'  <text x="40" y="64" class="sans" font-size="13" fill="#94a3b8">4× DGX Spark · DeepSeek-V4.1-Flash ({flash_tf_per_1m_in:,.0f} TF/1M input · {duplex_j_per_tf:.3f} J/TF duplex vs {idle_j_per_tf:.3f} J/TF idle · ${elec_usd_per_kwh:.3f}/kWh) · Live anchor: ${p_now:.2f}/PRL ({html.escape(window)} 30d avg, n={n_samples}) @ {h_now:.1f} E-MAC/s</text>',

        # 3-card Hero Strip
        '  <g transform="translate(40, 82)">',
        '    <rect x="0" y="0" width="368" height="78" rx="12" fill="#131c2e" stroke="#1e3a5f"/>',
        f'    <text x="16" y="22" class="sans" font-size="11" font-weight="700" fill="#38bdf8">TODAY (LIVE 30D AVG · {h_now:.1f} E-MAC/s · D={d_now_m:.1f}M)</text>',
        f'    <text x="16" y="49" class="mono" font-size="19" font-weight="700" fill="#f8fafc">Batch &amp; Idle (${wait_now_hr:.2f}/hr)</text>',
        f'    <text x="16" y="68" class="sans" font-size="11" fill="#94a3b8">{duplex_margin_pct:.0f}% electricity margin (${usd_per_mtf_now:.3f} vs ${elec_duplex_per_mtf:.3f}/1M TF) · Path 1 for chat</text>',

        '    <rect x="386" y="0" width="368" height="78" rx="12" fill="#131c2e" stroke="#78350f"/>',
        f'    <text x="402" y="22" class="sans" font-size="11" font-weight="700" fill="#fbbf24">DUPLEX-ONLY SURVIVAL FLOOR ({energy_savings_pct:.0f}% CHEAPER J/TF)</text>',
        f'    <text x="402" y="49" class="mono" font-size="19" font-weight="700" fill="#fef3c7">${p_duplex_be_now:.2f}–${p_idle_be_now:.2f}/PRL @ {h_now:.0f}E</text>',
        f'    <text x="402" y="68" class="sans" font-size="11" fill="#94a3b8">Idle turns off at ${p_idle_be_now:.2f}/PRL · duplex keeps profiting down to ${p_duplex_be_now:.2f}</text>',

        '    <rect x="772" y="0" width="368" height="78" rx="12" fill="#131c2e" stroke="#065f46"/>',
        '    <text x="788" y="22" class="sans" font-size="11" font-weight="700" fill="#34d399">1% PURE-TEE CUT / $1–$10/HR WAIT BREAKOUT</text>',
        f'    <text x="788" y="49" class="mono" font-size="19" font-weight="700" fill="#34d399">${p_tee_1pct_now:.1f}/PRL ({mult_to_1pct:.1f}×) · ${p_dense_10hr_now:.0f} 70B</text>',
        f'    <text x="788" y="68" class="sans" font-size="11" fill="#94a3b8">$1/hr &amp; 1% TEE at ~${p_tee_1pct_now:.1f} · $10/hr at ~${p_dense_10hr_now:.0f} (70B) / ~${p_wait_10hr_now:.0f} (Flash)</text>',
        '  </g>',

        # Main plot container
        f'  <rect x="40" y="176" width="746" height="456" rx="14" fill="#111827" stroke="#1e293b"/>',
        '  <text x="60" y="198" class="sans" font-size="13.5" font-weight="700" fill="#e2e8f0">Decision Regimes in Log–Log Space (Diagonal Lines = Constant Price / Hashrate Ratio)</text>',

        # Top axis caption (Difficulty)
        f'  <text x="{(px0+px1)/2:.1f}" y="{py0-26}" class="sans" font-size="11" font-weight="700" fill="#94a3b8" text-anchor="middle">Network Difficulty (Millions, D ≈ {d_per_emac:.3f}M × E-MAC/s)</text>',

        # Shaded regime polygons inside plotClip
        '  <g clip-path="url(#plotClip)">',
        f'    <polygon points="{poly_off}" fill="#fb7185" fill-opacity="0.16"/>',
        f'    <polygon points="{poly_surv}" fill="#fbbf24" fill-opacity="0.22"/>',
        f'    <polygon points="{poly_batch}" fill="#38bdf8" fill-opacity="0.12"/>',
        f'    <polygon points="{poly_tee}" fill="#34d399" fill-opacity="0.14"/>',
        f'    <polygon points="{poly_inter}" fill="#c084fc" fill-opacity="0.16"/>',
    ]

    # Grid lines (inside clip)
    h_ticks = [10, 25, 50, 100, 250, 500, 1000]
    p_ticks = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
    for ht in h_ticks:
        x = sx(math.log10(ht))
        p.append(f'    <line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py1}" stroke="#334155" stroke-opacity="0.45" stroke-dasharray="3,4"/>')
    for pt in p_ticks:
        y = sy(math.log10(pt))
        p.append(f'    <line x1="{px0}" y1="{y:.1f}" x2="{px1}" y2="{y:.1f}" stroke="#334155" stroke-opacity="0.45" stroke-dasharray="3,4"/>')

    # Boundary lines inside clip
    p.append(line_svg(r_duplex_be, "#fb7185", 2.2))
    p.append(line_svg(r_idle_be, "#fbbf24", 1.8, "6,4"))
    p.append(line_svg(r_tee_1pct, "#34d399", 2.2))
    p.append(line_svg(r_dense_10hr, "#a78bfa", 1.7, "5,4"))
    p.append(line_svg(r_wait_10hr, "#c084fc", 2.2))

    # Diagonal zone / threshold labels inside clip (100% dynamic from computed thresholds)
    p.append(angled_label(r_duplex_be, 280, f"Duplex Power Floor (${p_duplex_be_now:.2f} @ {h_now:.0f}E)", "#fda4af", dy_px=13.0, size=10.2))
    p.append(angled_label(r_idle_be, 280, f"Idle Power Floor (${p_idle_be_now:.2f} @ {h_now:.0f}E)", "#fde68a", dy_px=-6.5, size=10.2))
    p.append(angled_label(r_tee_1pct, 160, f"1% Pure-TEE Cut &amp; ~$1/hr Wait (${p_tee_1pct_now:.1f} @ {h_now:.0f}E)", "#6ee7b7", dy_px=-7.0, size=10.5))
    p.append(angled_label(r_dense_10hr, 75, f"Dense 70B FP8: $10/hr Wait (~${p_dense_10hr_now:.0f} @ {h_now:.0f}E)", "#ddd6fe", dy_px=-6.5, size=10.0))
    p.append(angled_label(r_wait_10hr, 32, f"Sparse Flash: $10/hr Wait / 10% TEE (${p_wait_10hr_now:.0f} @ {h_now:.0f}E)", "#e9d5ff", dy_px=-7.0, size=10.2))

    # Quiet zone corner tags (positioned in wide open spaces, zero overlap)
    p.append(f'    <text x="{px1-14}" y="{py1-14}" class="sans" font-size="11.5" font-weight="700" fill="#fb7185" text-anchor="end">UNPROFITABLE (OFF)</text>')
    p.append(f'    <text x="{px0+14}" y="{py0+22}" class="sans" font-size="11.5" font-weight="700" fill="#e9d5ff">INTERACTIVE ALWAYS-ON</text>')
    p.append(f'    <text x="{px1-14}" y="{sy(math.log10(13.5)):.1f}" class="sans" font-size="11" font-weight="700" fill="#7dd3fc" text-anchor="end">UNATTENDED / BATCH + IDLE</text>')

    # Crosshair guides to Today's point
    p.append(f'    <line x1="{now_x:.1f}" y1="{now_y:.1f}" x2="{now_x:.1f}" y2="{py1}" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="3,3" stroke-opacity="0.8"/>')
    p.append(f'    <line x1="{px0}" y1="{now_y:.1f}" x2="{now_x:.1f}" y2="{now_y:.1f}" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="3,3" stroke-opacity="0.8"/>')

    # Today's glowing marker
    p.append(f'    <circle cx="{now_x:.1f}" cy="{now_y:.1f}" r="11" fill="#38bdf8" fill-opacity="0.22"/>')
    p.append(f'    <circle cx="{now_x:.1f}" cy="{now_y:.1f}" r="5.5" fill="#38bdf8" stroke="#f8fafc" stroke-width="2"/>')
    # Callout box placed in wide open blue space to upper-right of Today's dot (clamped within plot)
    bx = max(px0 + 8.0, min(px1 - 188.0, now_x + 18.0))
    by = max(py0 + 8.0, min(py1 - 52.0, now_y - 74.0))
    p.append(f'    <line x1="{bx+6:.1f}" y1="{by+44:.1f}" x2="{now_x+5:.1f}" y2="{now_y-5:.1f}" stroke="#38bdf8" stroke-width="1.3"/>')
    p.append(f'    <rect x="{bx:.1f}" y="{by:.1f}" width="180" height="44" rx="7" fill="#0b1526" stroke="#38bdf8" stroke-width="1.3"/>')
    p.append(f'    <text x="{bx+10:.1f}" y="{by+17:.1f}" class="sans" font-size="11" font-weight="700" fill="#f8fafc">TODAY: ${p_now:.2f} @ {h_now:.1f}E</text>')
    p.append(f'    <text x="{bx+10:.1f}" y="{by+33:.1f}" class="mono" font-size="10" fill="#7dd3fc">D={d_now_m:.1f}M · ${usd_per_mtf_now:.3f}/1M TF</text>')

    p.append('  </g>')  # close plotClip

    # Plot frame border
    p.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="none" stroke="#475569" stroke-width="1.2"/>')

    # Bottom X-axis ticks (Hashrate) + Top X-axis ticks (Difficulty)
    for ht in h_ticks:
        x = sx(math.log10(ht))
        diff_m = ht * d_per_emac
        diff_lbl = f"{diff_m:.1f}M" if diff_m < 10 else f"{diff_m:.0f}M"
        p.append(f'  <line x1="{x:.1f}" y1="{py1}" x2="{x:.1f}" y2="{py1+5}" stroke="#64748b"/>')
        p.append(f'  <text x="{x:.1f}" y="{py1+18}" class="mono" font-size="11" fill="#cbd5e1" text-anchor="middle">{ht}E</text>')
        p.append(f'  <line x1="{x:.1f}" y1="{py0-5}" x2="{x:.1f}" y2="{py0}" stroke="#64748b"/>')
        p.append(f'  <text x="{x:.1f}" y="{py0-8}" class="mono" font-size="10.5" fill="#94a3b8" text-anchor="middle">{diff_lbl}</text>')

    p.append(f'  <text x="{(px0+px1)/2:.1f}" y="{py1+35}" class="sans" font-size="11.5" font-weight="700" fill="#cbd5e1" text-anchor="middle">Pearl Network Hashrate (E-MAC/s, log scale)</text>')

    # Y-axis ticks (PRL Price)
    for pt in p_ticks:
        y = sy(math.log10(pt))
        lbl = f"${pt:.2f}" if pt < 1 else f"${pt:.0f}"
        p.append(f'  <line x1="{px0-5}" y1="{y:.1f}" x2="{px0}" y2="{y:.1f}" stroke="#64748b"/>')
        p.append(f'  <text x="{px0-9}" y="{y+4:.1f}" class="mono" font-size="11" fill="#cbd5e1" text-anchor="end">{lbl}</text>')

    p.append(f'  <text x="58" y="{(py0+py1)/2:.1f}" class="sans" font-size="11.5" font-weight="700" fill="#cbd5e1" text-anchor="middle" transform="rotate(-90 58 {(py0+py1)/2:.1f})">PRL Price (USD, log scale)</text>')

    # Right Side Panel: Regime Cheat Sheet Table
    rx, ry, rw, rh = 800, 176, 380, 456
    p.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="14" fill="#111827" stroke="#1e293b"/>')
    p.append(f'  <text x="{rx+18}" y="{ry+26}" class="sans" font-size="14" font-weight="700" fill="#f8fafc">Operator Decision Guide</text>')
    p.append(f'  <text x="{rx+18}" y="{ry+44}" class="sans" font-size="11" fill="#94a3b8">Thresholds shown at current {h_now:.0f}E (or equiv. H @ ${p_now:.2f})</text>')

    card_y = ry + 58
    card_h = 58
    card_gap = 7
    for title, price_rng, hash_rng, usd_mtf, wait_pay, action, accent, bg in scenarios:
        e = html.escape
        p.append(f'  <rect x="{rx+14}" y="{card_y}" width="{rw-28}" height="{card_h}" rx="9" fill="{bg}" stroke="{accent}" stroke-opacity="0.55"/>')
        p.append(f'  <rect x="{rx+14}" y="{card_y}" width="4" height="{card_h}" rx="2" fill="{accent}"/>')
        p.append(f'  <text x="{rx+26}" y="{card_y+18}" class="sans" font-size="11.5" font-weight="700" fill="{accent}">{e(title)}</text>')
        p.append(f'  <text x="{rx+rw-24}" y="{card_y+18}" class="mono" font-size="11" font-weight="700" fill="#f8fafc" text-anchor="end">{e(price_rng)}</text>')
        p.append(f'  <text x="{rx+26}" y="{card_y+35}" class="mono" font-size="10" fill="#cbd5e1">Equiv @ ${p_now:.2f}: {e(hash_rng)} · {e(usd_mtf)}/1M TF</text>')
        p.append(f'  <text x="{rx+26}" y="{card_y+50}" class="sans" font-size="10.5" font-weight="600" fill="#e2e8f0">→ {e(action)}</text>')
        p.append(f'  <text x="{rx+rw-24}" y="{card_y+50}" class="mono" font-size="10" fill="#94a3b8" text-anchor="end">{e(wait_pay)}</text>')
        card_y += card_h + card_gap

    # Footer formula & provenance
    p.append(f'  <text x="40" y="{H_SVG-24}" class="mono" font-size="10" fill="#64748b">Formula: USD/1M TF = {k_coeff:.3f} × Price / Hashrate(E-MAC/s) · D ≈ {d_per_emac:.3f}M × H · V4 FP8 USD = mainnet-parity est. (testnet2 today)</text>')
    p.append(f'  <text x="{W-40}" y="{H_SVG-24}" class="mono" font-size="10" fill="#64748b" text-anchor="end">scripts/gen_viability_chart.py</text>')
    p.append('</svg>')
    return "\n".join(p) + "\n"


def generate(bench_dir: Path = BENCH, out_svg: Path = OUT_SVG) -> dict[str, Any]:
    metrics = compute_viability_metrics(bench_dir)
    svg_text = render_svg(metrics)
    out_svg.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {out_svg} ({svg_text.count(chr(10))} lines)")
    print(f"  Anchor: ${metrics['p_now']:.4f}/PRL ({metrics['window']}) @ {metrics['h_now']:.2f} E-MAC/s (D={metrics['d_now_m']:.2f}M)")
    print(f"  Duplex gross/elec:  ${metrics['usd_per_mtf_now']:.4f} / ${metrics['elec_duplex_per_mtf']:.4f} per 1M TF -> {metrics['duplex_margin_pct']:.1f}% electricity margin")
    print(f"  Duplex power floor: ${metrics['p_duplex_be_now']:.3f}/PRL | Idle power floor: ${metrics['p_idle_be_now']:.3f}/PRL")
    print(f"  1% Pure-TEE cut:    ${metrics['p_tee_1pct_now']:.2f}/PRL ({metrics['mult_to_1pct']:.2f}x) | $1/hr wait: ${metrics['p_wait_1hr_now']:.2f}/PRL")
    print(f"  Dense 70B $10/hr:   ${metrics['p_dense_10hr_now']:.2f}/PRL | Sparse Flash $10/hr: ${metrics['p_wait_10hr_now']:.2f}/PRL")
    return metrics


if __name__ == "__main__":
    generate()
