#!/usr/bin/env python3
"""Render an X-ready high-DPI PNG card of v0.10.0 Dense Open-Source Model Economics.

Reads the live JSON emitted by scripts/project_v010_and_dense_economics.py (or runs it
directly), renders a crisp light-theme card with green-highlighted profitable cells/rows,
and screenshots it at 2x DPI via headless Chromium + ImageMagick trim.

Usage:
  python3 scripts/render_dense_econ_card.py
  python3 scripts/render_dense_econ_card.py --out benchmarks/v010_dense_openrouter_economics.png
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent


def pct_chip(val: float, invert_neg_good: bool = False) -> str:
    """Format a signed percentage with green background when profitable (>0)."""
    s = f"{val:+.2f}%"
    if val > 0.0:
        cls = "pos-strong" if val >= 3.0 else "pos"
    else:
        cls = "neg"
    return f'<span class="chip {cls}">{s}</span>'


def pair_cell(med_v: float, min_v: float) -> str:
    return f'{pct_chip(med_v)} <span class="sep">·</span> {pct_chip(min_v)}'


def hybrid_cell(med_v: float, min_v: float) -> str:
    c1 = "pos-strong" if med_v >= 10.0 else "pos"
    c2 = "pos-strong" if min_v >= 15.0 else "pos"
    return f'<span class="chip {c1}">-{med_v:.1f}%</span> <span class="sep">·</span> <span class="chip {c2}">-{min_v:.1f}%</span>'


def build_html(data: dict) -> str:
    models = data["dense_models"]
    usd_mtf = data["usd_per_1m_tf"]
    capex_ceil = data["capex_ceiling_usd_per_1m_tf"]
    gpu_name = data["gpu"]["name"]
    m0 = models[0]
    pf_ov = m0["bal_v010_med"]["prefill_ov_pct"]
    e2e_ov = m0["bal_v010_med"]["e2e_ov_pct"]
    pf_ov_92 = m0["bal_v092_med"]["prefill_ov_pct"]
    e2e_ov_92 = m0["bal_v092_med"]["e2e_ov_pct"]
    n_tot = len(models)
    n_bal_med = sum(1 for x in models if x["bal_v010_med"]["soldout_discount_pct"] > 0)
    n_bal_min = sum(1 for x in models if x["bal_v010_min"]["soldout_discount_pct"] > 0)
    n_dis_med = sum(1 for x in models if x["dis_v010_med"]["soldout_discount_pct"] > 0)
    n_dis_min = sum(1 for x in models if x["dis_v010_min"]["soldout_discount_pct"] > 0)
    max_cap_dis = max(x["dis_v010_capex_min"]["soldout_discount_pct"] for x in models)
    rc1 = data.get("rc1_measured")
    spark_strip = ""
    if rc1:
        spark_strip = (
            f'<div class="spark-strip">'
            f'<span><strong>Measured v0.10.0 on 4× DGX Spark (Same-Engine OFF vs ON):</strong></span>'
            f'<span>64K Prefill <strong>+1.57%</strong> (-60%)</span>'
            f'<span>92K TTFT <strong>+3.56%</strong> (-25%)</span>'
            f'<span>C=8 Mixed <strong>+1.87%</strong> (-53%)</span>'
            f'<span>C=8 64K Burst <strong>+4.26%</strong> (-35%)</span>'
            f'<span>6-Day Weighted <strong>+0.25%</strong></span>'
            f'<span>Idle <strong>744.2 TF/s</strong> (+6%)</span>'
            f'</div>'
        )

    bal_rows = []
    for item in models:
        m = item["model"]
        pr = item["pricing"]
        e92_m = item["bal_v092_med"]
        e10_m = item["bal_v010_med"]
        e10_l = item["bal_v010_min"]
        prov = f"{pr['n_providers']} live" if pr["source"] == "live_openrouter" else "ref"
        row_cls = "row-prof" if (e10_m["soldout_discount_pct"] > 0 and e10_l["soldout_discount_pct"] > 0) else ""
        bal_rows.append(f"""
        <tr class="{row_cls}">
          <td class="model-col">
            <div class="m-name">{html.escape(m['name'])}</div>
            <div class="m-sub">{m['params_b']:.0f}B dense FP8 · {prov} (min: {html.escape(pr['min_provider'])})</div>
          </td>
          <td class="num">${pr['med_in']:.3f}/${pr['med_out']:.3f} <span class="sep">·</span> <strong>${pr['min_in']:.3f}/${pr['min_out']:.3f}</strong></td>
          <td class="num">${e10_m['rev_hr']:.2f} <span class="sep">·</span> ${e10_l['rev_hr']:.2f}</td>
          <td class="num">{pct_chip(e92_m['soldout_discount_pct'])}</td>
          <td class="num">{pair_cell(e10_m['soldout_discount_pct'], e10_l['soldout_discount_pct'])}</td>
          <td class="num">{hybrid_cell(e10_m['hybrid_discount_pct'], e10_l['hybrid_discount_pct'])}</td>
          <td class="num muted">${e10_m['req_usd_mtf_be']:.3f} · ${e10_l['req_usd_mtf_be']:.3f}</td>
        </tr>""")

    dis_rows = []
    for item in models:
        m = item["model"]
        pr = item["pricing"]
        d92_m = item["dis_v092_med"]
        d10_m = item["dis_v010_med"]
        d10_l = item["dis_v010_min"]
        dc_m = item["dis_v010_capex_med"]
        dc_l = item["dis_v010_capex_min"]
        row_cls = "row-prof" if d10_m["soldout_discount_pct"] > 0 else ("row-partial" if d10_l["soldout_discount_pct"] > 0 else "")
        dis_rows.append(f"""
        <tr class="{row_cls}">
          <td class="model-col"><span class="m-name">{html.escape(m['name'])}</span></td>
          <td class="num">${pr['med_in']:.3f} <span class="sep">·</span> <strong>${pr['min_in']:.3f}</strong></td>
          <td class="num">{pct_chip(d92_m['soldout_discount_pct'])}</td>
          <td class="num">{pair_cell(d10_m['soldout_discount_pct'], d10_l['soldout_discount_pct'])}</td>
          <td class="num">{pair_cell(dc_m['soldout_discount_pct'], dc_l['soldout_discount_pct'])}</td>
        </tr>""")

    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #ffffff;
    color: #0f172a;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    padding: 28px 32px;
    width: 1460px;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 14px;
    margin-bottom: 16px;
  }}
  h1 {{
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -0.4px;
    color: #0f172a;
    margin-bottom: 5px;
  }}
  .subtitle {{
    font-size: 14px;
    color: #475569;
    line-height: 1.45;
  }}
  .subtitle strong {{ color: #0f172a; }}
  .badge-box {{
    text-align: right;
    background: #ecfdf5;
    border: 1.5px solid #34d399;
    border-radius: 10px;
    padding: 10px 16px;
    min-width: 280px;
  }}
  .badge-big {{
    font-size: 21px;
    font-weight: 800;
    color: #065f46;
  }}
  .badge-sub {{
    font-size: 12.5px;
    color: #047857;
    margin-top: 2px;
    font-weight: 600;
  }}
  .legend {{
    display: flex;
    gap: 18px;
    align-items: center;
    flex-wrap: wrap;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 9px 14px;
    font-size: 12.5px;
    color: #334155;
    margin-bottom: 12px;
  }}
  .spark-strip {{
    display: flex;
    gap: 14px;
    align-items: center;
    flex-wrap: wrap;
    background: #ecfdf5;
    border: 1px solid #86efac;
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 12.3px;
    color: #065f46;
    margin-bottom: 12px;
  }}
  .spark-strip strong {{ color: #052e16; }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{
    width: 12px; height: 12px; border-radius: 3px; display: inline-block;
  }}
  .sw-green {{ background: #bbf7d0; border: 1px solid #16a34a; }}
  .sw-red {{ background: #fee2e2; border: 1px solid #dc2626; }}
  .section-title {{
    font-size: 15.5px;
    font-weight: 750;
    color: #0f172a;
    margin: 14px 0 8px 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
  }}
  .section-note {{
    font-size: 12px;
    font-weight: 500;
    color: #64748b;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    overflow: hidden;
  }}
  thead th {{
    background: #0f172a;
    color: #f8fafc;
    font-weight: 650;
    padding: 9px 10px;
    text-align: right;
    font-size: 12px;
    letter-spacing: 0.1px;
  }}
  thead th:first-child {{ text-align: left; }}
  tbody td {{
    padding: 7px 10px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tr.row-prof {{
    background: #f0fdf4;
  }}
  tr.row-partial {{
    background: #fafdf7;
  }}
  td.model-col {{ text-align: left; }}
  .m-name {{ font-weight: 700; color: #0f172a; font-size: 13.2px; }}
  .m-sub {{ font-size: 11px; color: #64748b; margin-top: 1px; }}
  td.num {{
    text-align: right;
    font-family: "JetBrains Mono", "SFMono-Regular", ui-monospace, monospace;
    font-size: 12.2px;
    white-space: nowrap;
  }}
  td.muted {{ color: #475569; font-size: 11.8px; }}
  .sep {{ color: #94a3b8; margin: 0 2px; }}
  .chip {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 5px;
    font-weight: 700;
    font-size: 12px;
    min-width: 60px;
    text-align: center;
  }}
  .chip.pos {{
    background: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
  }}
  .chip.pos-strong {{
    background: #86efac;
    color: #052e16;
    border: 1px solid #22c55e;
  }}
  .chip.neg {{
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
  }}
  .footer {{
    margin-top: 14px;
    padding-top: 10px;
    border-top: 1px solid #e2e8f0;
    font-size: 11.8px;
    color: #475569;
    line-height: 1.5;
    display: flex;
    justify-content: space-between;
    gap: 20px;
  }}
  .footer strong {{ color: #0f172a; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Pearl v0.10.0 — Dense Open-Source Model Economics (Live OpenRouter)</h1>
      <div class="subtitle">
        <strong>{html.escape(gpu_name)}</strong> · Measured 100% Lossless FP8 PoUW (<strong>{pf_ov:.2f}%</strong> prefill / <strong>{e2e_ov:.2f}%</strong> E2E vs v0.9.2's {pf_ov_92:.2f}% / {e2e_ov_92:.2f}%)<br>
        Anchored to <strong>$1.61/PRL</strong>, <strong>105.1 E-MAC/s</strong> (<strong>${usd_mtf:.4f} / 1M TF</strong> today) &amp; <strong>$0.06/kWh</strong> · Live OpenRouter API Dec 25, 2026
      </div>
    </div>
    <div class="badge-box">
      <div class="badge-big">{n_bal_med} / {n_tot} Dense Models Profitable</div>
      <div class="badge-sub">Pure-Duplex Positive at 100% Saturation TODAY ({n_bal_min}/{n_tot} Cheapest)</div>
    </div>
  </div>

  {spark_strip}

  <div class="legend">
    <span class="legend-item"><span class="swatch sw-green"></span><strong>Green = Profitable</strong> (net API discount / extra margin AFTER electricity &amp; slowdown cost)</span>
    <span class="legend-item"><span class="swatch sw-red"></span><strong>Red = Below Breakeven</strong></span>
    <span class="legend-item"><strong>Med · Min</strong> = Median vs Cheapest active OpenRouter provider</span>
    <span class="legend-item"><strong>${capex_ceil:.3f} Capex Ceiling</strong> = Max long-run $/1M TF before bought-to-mine B200s enter (~2.1× today)</span>
  </div>

  <div class="section-title">
    <span>1. Balanced 8k/1k Serving — Pure Duplex (100% Sold-Out GPU) vs Hybrid (70% Busy / 30% Idle)</span>
    <span class="section-note">Breakeven drops to $0.011–$0.024 / 1M TF on 6 flagships — stays profitable even after global idle GPUs flood in</span>
  </div>
  <table>
    <thead>
      <tr>
        <th>Dense Model</th>
        <th>Live In / Out ($/Mtok, Med · Min)</th>
        <th>API Rev ($/B200-hr)</th>
        <th>v0.9.2 Pure Duplex (Med)</th>
        <th>v0.10.0 Pure Duplex (Med · Min)</th>
        <th>v0.10.0 70% Hybrid Cut (Med · Min)</th>
        <th>v0.10.0 BE $/1M TF</th>
      </tr>
    </thead>
    <tbody>
      {"".join(bal_rows)}
    </tbody>
  </table>

  <div class="section-title">
    <span>2. Disaggregated Prefill GPU (100% Prefill) — Today (${usd_mtf:.4f}/1M TF) vs ${capex_ceil:.3f} Capex Ceiling</span>
    <span class="section-note">Flips {n_dis_med}/{n_tot} median &amp; {n_dis_min}/{n_tot} cheapest providers positive TODAY · up to +{max_cap_dis:.1f}% pure-duplex cut at Capex Ceiling</span>
  </div>
  <table>
    <thead>
      <tr>
        <th>Dense Model</th>
        <th>Live Input Price ($/M, Med · Min)</th>
        <th>v0.9.2 Today (Med)</th>
        <th>v0.10.0 Today (Med · Min)</th>
        <th>v0.10.0 @ ${capex_ceil:.3f} Capex Ceiling (Med · Min)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(dis_rows)}
    </tbody>
  </table>

  <div class="footer">
    <div>
      <strong>Med · Min:</strong> Median vs lowest-priced active OpenRouter provider per model (e.g., DeepInfra / PrimeIntellect / Near AI). Cheaper providers benefit most because mining pays a fixed $/GPU-hr while overhead scales with API price.
      <strong>${capex_ceil:.3f}/1M TF Capex Ceiling:</strong> Above ~$2.06/B200-hr, datacenters buy new B200s purely to mine, capping equal-weight PoW payout regardless of PRL price.
    </div>
    <div style="text-align:right; white-space:nowrap;">
      <strong>github.com/JeremiahR/pearl_dgx_mining</strong><br>
      + pearl_economics · live OpenRouter API
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Render X-ready PNG card for dense OpenRouter model economics")
    ap.add_argument("--json-in", type=Path, default=None, help="Existing JSON from project_v010_and_dense_economics.py")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks/v010_dense_openrouter_economics.png")
    ap.add_argument("--gpu", choices=["b200_sxm", "h200_sxm"], default="b200_sxm")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        if args.json_in and args.json_in.exists():
            data = json.loads(args.json_in.read_text())
        else:
            jpath = td_p / "econ.json"
            cmd = [
                "python3",
                str(REPO_ROOT / "scripts/project_v010_and_dense_economics.py"),
                "--gpu", args.gpu,
                "--json-out", str(jpath),
            ]
            if args.offline:
                cmd.append("--offline")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            data = json.loads(jpath.read_text())

        html_path = td_p / "card.html"
        raw_png = td_p / "raw.png"
        html_path.write_text(build_html(data))

        subprocess.run(
            [
                "chromium",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--window-size=1460,1350",
                f"--screenshot={raw_png}",
                f"file://{html_path}",
            ],
            check=True,
            stderr=subprocess.DEVNULL,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["magick", str(raw_png), "-trim", "+repage", "-bordercolor", "#ffffff", "-border", "24x24", str(args.out)],
            check=True,
        )
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
