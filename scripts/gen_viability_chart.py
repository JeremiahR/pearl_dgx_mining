#!/usr/bin/env python3
"""Generate assets/inference-mining-viability.svg — a log-log regime map showing
when Pearl V4 FP8 inference mining makes economic sense as a function of:
  - Pearl (PRL) price (USD)
  - Network hashrate (E-MAC/s) and synchronized Network Difficulty (M)

Grounded in live benchmarks/prl_price_30d.json, benchmarks/tee_prices_live.json,
and verified 4x DGX Spark measurements (0.447 J/TF duplex, 0.582 J/TF idle,
3,723 TF per 1M cold DeepSeek-V4.1-Flash input tokens, 345.8 TF in +0.56 s wait
on 92K coding = 2.223M TF per hour of extra wait).

Run: python3 scripts/gen_viability_chart.py
"""
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarks"
OUT_SVG = ROOT / "assets" / "inference-mining-viability.svg"

ELEC_USD_PER_KWH = 0.145
DUPLEX_J_PER_TF = 0.447          # Measured 2x2 factorial crossover (c=1 mixed)
IDLE_J_PER_TF = 0.582            # Measured 2x2 factorial crossover (standalone idle)
WAIT_MTF_PER_HR = 345.8 / 0.56 * 3600.0 / 1e6  # 2.2230M TF per hour of extra 92K wait
FLASH_TF_PER_1M_IN = 3723.0      # Measured DeepSeek-V4.1-Flash dense FP8 attention
BATCH_TEE_IN_USD_PER_M = 0.150   # Phala / Near AI 50%-batched TEE input floor ($0.15/M)
DENSE_70B_MULT = 4.5             # Dense FP8 70B captures ~4.5x more FP8 FLOPs/tok than sparse MoE


def load_json(name: str) -> dict:
    return json.loads((BENCH / name).read_text(encoding="utf-8"))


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
    # Sample densely along log-x so clipped corners are exact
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


def generate() -> None:
    prl = load_json("prl_price_30d.json")
    net = prl["network"]

    p_now = float(prl["active_price_usd"])
    h_now = float(net["network_hashrate_emac_s"])
    d_now_m = float(net["network_difficulty"]) / 1e6
    window = prl["price_30d"]["window_range"]
    n_samples = prl["price_30d"]["samples"]
    prl_per_s = float(net["daily_network_prl"]) / 86400.0
    # 1M TF = 0.5e18 MAC; divided by (H * 1e18 MAC/s) => 0.5 / H seconds of network emission
    k_coeff = 0.5 * prl_per_s  # ~5.351045 PRL * E-MAC/s per 1M TF
    d_per_emac = d_now_m / h_now  # ~0.6448 M difficulty per E-MAC/s

    # Marginal electricity cost per 1M TF ($/1M TF)
    elec_duplex_per_mtf = (DUPLEX_J_PER_TF * 1e6 / 3.6e6) * ELEC_USD_PER_KWH
    elec_idle_per_mtf = (IDLE_J_PER_TF * 1e6 / 3.6e6) * ELEC_USD_PER_KWH

    # Exact constant P/H ratios ($ per E-MAC/s) for each regime boundary:
    # 1. Duplex electricity breakeven: k * (P/H) = elec_duplex_per_mtf
    r_duplex_be = elec_duplex_per_mtf / k_coeff
    # 2. Idle electricity breakeven:   k * (P/H) = elec_idle_per_mtf
    r_idle_be = elec_idle_per_mtf / k_coeff
    # 3. 1% pure-duplex TEE discount (on $0.15/M batched input => $0.0015/M net)
    #    net/1M_in = (FLASH_TF_PER_1M_IN / 1e6) * (k * P/H - elec_duplex_per_mtf) = 0.0015
    gross_for_1pct_tee = (0.01 * BATCH_TEE_IN_USD_PER_M) / (FLASH_TF_PER_1M_IN / 1e6) + elec_duplex_per_mtf
    r_tee_1pct = gross_for_1pct_tee / k_coeff
    # 4. $1.00/hr extra wait pay on 92K coding (gross): WAIT_MTF_PER_HR * k * (P/H) = 1.00
    r_wait_1hr = 1.00 / (WAIT_MTF_PER_HR * k_coeff)
    # 5. $10.00/hr extra wait pay on 92K coding (or ~10% pure-duplex TEE cut)
    r_wait_10hr = 10.00 / (WAIT_MTF_PER_HR * k_coeff)
    # 6. Dense 70B FP8 $10/hr wait pay (~4.5x more FP8 FLOPs/tok)
    r_dense_10hr = r_wait_10hr / DENSE_70B_MULT

    # Today's values at H = h_now
    r_now = p_now / h_now
    p_duplex_be_now = r_duplex_be * h_now
    p_idle_be_now = r_idle_be * h_now
    p_tee_1pct_now = r_tee_1pct * h_now
    p_wait_1hr_now = r_wait_1hr * h_now
    p_wait_10hr_now = r_wait_10hr * h_now
    p_dense_10hr_now = r_dense_10hr * h_now
    wait_now_hr = WAIT_MTF_PER_HR * k_coeff * r_now
    usd_per_mtf_now = k_coeff * r_now
    duplex_margin_pct = max(0.0, (1.0 - elec_duplex_per_mtf / usd_per_mtf_now) * 100.0)
    mult_to_1pct = r_tee_1pct / r_now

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
        # Slope in screen coordinates: dy_screen / dx_screen
        # 1 decade in x = pw / (lx_max - lx_min); 1 decade in y = -ph / (ly_max - ly_min)
        dx_dec = pw / (lx_max - lx_min)
        dy_dec = -ph / (ly_max - ly_min)
        angle = math.degrees(math.atan2(dy_dec, dx_dec))
        return (f'  <g transform="translate({cx:.1f},{cy:.1f}) rotate({angle:.2f})">'
                f'<text x="0" y="{dy_px:.1f}" class="sans" font-size="{size}" '
                f'font-weight="{weight}" fill="{color}" text-anchor="middle">{text}</text></g>')

    # Build polygons for the 5 clean decision zones
    poly_off = poly_for_band(0.0, r_duplex_be, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_surv = poly_for_band(r_duplex_be, r_idle_be, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_batch = poly_for_band(r_idle_be, r_tee_1pct, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_tee = poly_for_band(r_tee_1pct, r_wait_10hr, lx_min, lx_max, ly_min, ly_max, sx, sy)
    poly_inter = poly_for_band(r_wait_10hr, 1e12, lx_min, lx_max, ly_min, ly_max, sx, sy)

    # Today's star coordinates
    now_x = sx(math.log10(h_now))
    now_y = sy(math.log10(p_now))

    # Right-side scenario table rows (at current H = h_now)
    scenarios = [
        ("Below Power Floor", f"< ${p_duplex_be_now:.2f}", f"> {p_now/r_duplex_be:.0f} E",
         f"< ${elec_duplex_per_mtf:.3f}", f"< ${WAIT_MTF_PER_HR*elec_duplex_per_mtf:.2f}/hr",
         "Turn ALL Mining OFF", "#fb7185", "#2a121b"),
        ("Duplex Survival", f"${p_duplex_be_now:.2f}–${p_idle_be_now:.2f}", f"{p_now/r_idle_be:.0f}–{p_now/r_duplex_be:.0f} E",
         f"${elec_duplex_per_mtf:.3f}–${elec_idle_per_mtf:.3f}",
         f"${WAIT_MTF_PER_HR*elec_duplex_per_mtf:.2f}–${WAIT_MTF_PER_HR*elec_idle_per_mtf:.2f}/hr",
         "Duplex ON · Idle OFF", "#fbbf24", "#271d0c"),
        ("TODAY (30d Avg)", f"${p_now:.2f} (1×)", f"{h_now:.0f} E (D={d_now_m:.0f}M)",
         f"${usd_per_mtf_now:.3f}", f"${wait_now_hr:.2f}/hr",
         "Path 1 Idle · Batch Only", "#38bdf8", "#0d2236"),
        ("1% TEE / $1/hr Wait", f"${p_tee_1pct_now:.1f}–${p_wait_1hr_now:.1f}", f"~{p_now/r_tee_1pct:.0f} E (D={p_now/r_tee_1pct*d_per_emac:.0f}M)",
         "$0.42–$0.45", "$1.00/hr",
         "Always-ON Batch Fleet", "#34d399", "#0b241d"),
        ("Dense 70B ($10/hr)", f"~${p_dense_10hr_now:.0f} (70B)", f"~{p_now/r_dense_10hr:.1f} E (Flash)",
         "$0.98 (×4.5)", "$10/hr (70B)",
         "Dense FP8 Always-ON", "#a78bfa", "#1e1633"),
        ("Sparse Flash $10/hr", f"≥ ${p_wait_10hr_now:.0f}", f"≤ {p_now/r_wait_10hr:.1f} E",
         "≥ $4.50", "≥ $10/hr",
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
        f'  <text x="40" y="64" class="sans" font-size="13" fill="#94a3b8">4× DGX Spark · DeepSeek-V4.1-Flash (3,723 TF/1M input · 0.447 J/TF duplex vs 0.582 J/TF idle · $0.145/kWh) · Live anchor: ${p_now:.2f}/PRL ({window} 30d avg, n={n_samples}) @ {h_now:.1f} E-MAC/s</text>',

        # 3-card Hero Strip
        '  <g transform="translate(40, 82)">',
        '    <rect x="0" y="0" width="368" height="78" rx="12" fill="#131c2e" stroke="#1e3a5f"/>',
        f'    <text x="16" y="22" class="sans" font-size="11" font-weight="700" fill="#38bdf8">TODAY (LIVE 30D AVG · {h_now:.1f} E-MAC/s · D={d_now_m:.1f}M)</text>',
        f'    <text x="16" y="49" class="mono" font-size="19" font-weight="700" fill="#f8fafc">Batch &amp; Idle (${wait_now_hr:.2f}/hr)</text>',
        f'    <text x="16" y="68" class="sans" font-size="11" fill="#94a3b8">{duplex_margin_pct:.0f}% electricity margin (${usd_per_mtf_now:.3f} vs ${elec_duplex_per_mtf:.3f}/1M TF) · Path 1 for chat</text>',

        '    <rect x="386" y="0" width="368" height="78" rx="12" fill="#131c2e" stroke="#78350f"/>',
        '    <text x="402" y="22" class="sans" font-size="11" font-weight="700" fill="#fbbf24">DUPLEX-ONLY SURVIVAL FLOOR (23% CHEAPER J/TF)</text>',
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
        f'  <text x="{(px0+px1)/2:.1f}" y="{py0-26}" class="sans" font-size="11" font-weight="700" fill="#94a3b8" text-anchor="middle">Network Difficulty (Millions, D ≈ 0.645M × E-MAC/s)</text>',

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

    # Diagonal zone / threshold labels inside clip
    p.append(angled_label(r_duplex_be, 280, "Duplex Power Floor ($0.35 @ 105E)", "#fda4af", dy_px=13.0, size=10.2))
    p.append(angled_label(r_idle_be, 280, "Idle Power Floor ($0.46 @ 105E)", "#fde68a", dy_px=-6.5, size=10.2))
    p.append(angled_label(r_tee_1pct, 160, "1% Pure-TEE Cut &amp; ~$1/hr Wait ($8.3 @ 105E)", "#6ee7b7", dy_px=-7.0, size=10.5))
    p.append(angled_label(r_dense_10hr, 75, "Dense 70B FP8: $10/hr Wait (~$20 @ 105E)", "#ddd6fe", dy_px=-6.5, size=10.0))
    p.append(angled_label(r_wait_10hr, 32, "Sparse Flash: $10/hr Wait / 10% TEE ($88 @ 105E)", "#e9d5ff", dy_px=-7.0, size=10.2))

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
    # Callout box placed in wide open blue space to upper-right of Today's dot
    bx, by = now_x + 18, now_y - 74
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

    OUT_SVG.write_text("\n".join(p) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_SVG} ({len(p)} lines)")
    print(f"  Anchor: ${p_now:.4f}/PRL ({window}) @ {h_now:.2f} E-MAC/s (D={d_now_m:.2f}M)")
    print(f"  Duplex gross/elec:  ${usd_per_mtf_now:.4f} / ${elec_duplex_per_mtf:.4f} per 1M TF -> {duplex_margin_pct:.1f}% electricity margin")
    print(f"  Duplex power floor: ${p_duplex_be_now:.3f}/PRL | Idle power floor: ${p_idle_be_now:.3f}/PRL")
    print(f"  1% Pure-TEE cut:    ${p_tee_1pct_now:.2f}/PRL ({mult_to_1pct:.2f}x) | $1/hr wait: ${p_wait_1hr_now:.2f}/PRL")
    print(f"  Dense 70B $10/hr:   ${p_dense_10hr_now:.2f}/PRL | Sparse Flash $10/hr: ${p_wait_10hr_now:.2f}/PRL")


if __name__ == "__main__":
    generate()
