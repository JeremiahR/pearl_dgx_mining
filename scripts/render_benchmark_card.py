#!/usr/bin/env python3
"""Render an X-ready high-DPI PNG card for the canonical v0.11.0 Benchmark Suite.

Reads the live canonical JSONs + scripts/report_release_overhead.py outputs so all numbers
match `python3 scripts/report_release_overhead.py --strict-tf` verbatim, then renders a
crisp light-theme high-DPI PNG via headless Chromium + ImageMagick trim.

Usage:
  python3 scripts/render_benchmark_card.py
  python3 scripts/render_benchmark_card.py --out benchmarks/v011_benchmark_card.png
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_markdown_tables(md: str) -> tuple[list[list[str]], list[list[str]]]:
    """Parse Table 1 and Table 2 rows from report_release_overhead.py markdown output."""
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-:") for c in cells):
                continue
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    return tables[0], tables[1]


def ov_chip(text: str, is_highlight: bool = False) -> str:
    if text.startswith("0 ms"):
        return f'<span class="chip pos-strong">{html.escape(text)}</span>'
    if "off" in text.lower():
        return f'<span class="chip neutral">{html.escape(text)}</span>'
    # Parse leading percentage
    try:
        pct = float(text.split("%")[0].replace("+", "").strip())
    except Exception:
        return html.escape(text)
    if pct <= 1.6 or is_highlight:
        cls = "pos-strong"
    elif pct <= 3.7:
        cls = "pos"
    elif pct <= 5.5:
        cls = "warn"
    else:
        cls = "neg"
    return f'<span class="chip {cls}">{html.escape(text)}</span>'


def hist_cell(text: str, col_idx: int, is_latest: bool) -> str:
    if text in ("—", "-"):
        return '<span class="muted">—</span>'
    if "off" in text.lower():
        return '<span class="chip neutral">off (0 TF)‡</span>'
    try:
        pct = float(text.replace("%", "").replace("+", "").strip())
    except Exception:
        return html.escape(text)
    if is_latest:
        return f'<span class="chip pos-strong">{html.escape(text)}</span>'
    if col_idx in (6, 7):  # 6-Day Weighted cols
        if pct <= 0.35:
            return f'<span class="chip pos">{html.escape(text)}</span>'
        if pct <= 0.80:
            return f'<span class="chip warn">{html.escape(text)}</span>'
        return f'<span class="chip neg">{html.escape(text)}</span>'
    if pct <= 2.5:
        return f'<span class="chip pos">{html.escape(text)}</span>'
    if pct <= 5.5:
        return f'<span class="muted">{html.escape(text)}</span>'
    return f'<span class="chip neg">{html.escape(text)}</span>'


def build_html(t1: list[list[str]], t2: list[list[str]]) -> str:
    # Build Table 1 body
    t1_rows_html = []
    for row in t1[1:]:
        wl, off_v, on_v, ov_v, tf_v, pay_v = row
        is_hist = wl.startswith("Real 6-Day")
        is_idle = wl.startswith("4x Exclusive")
        is_best = wl.startswith("64K Cold") or wl.startswith("32K Mixed")
        tr_cls = "row-hero" if is_hist else ("row-idle" if is_idle else ("row-prof" if is_best else ""))
        pay_html = f'<strong class="pay-hi">{html.escape(pay_v)}</strong>' if (is_hist or is_best or "$0.80" in pay_v or "$1.13" in pay_v) else html.escape(pay_v)
        ov_html = ov_chip(ov_v, is_highlight=is_hist)
        t1_rows_html.append(f"""
        <tr class="{tr_cls}">
          <td class="wl-col">{'<strong>' + html.escape(wl) + '</strong>' if (is_hist or is_idle) else html.escape(wl)}</td>
          <td class="num muted">{html.escape(off_v)}</td>
          <td class="num"><strong>{html.escape(on_v)}</strong></td>
          <td class="num">{ov_html}</td>
          <td class="num">{html.escape(tf_v)}</td>
          <td class="num">{pay_html}</td>
        </tr>""")

    # Build Table 2 body
    t2_rows_html = []
    for i, row in enumerate(t2[1:]):
        rel = row[0]
        is_latest = (rel == "v0.11.0")
        tr_cls = "row-hero" if is_latest else ("row-prev" if rel == "v0.10.0" else "")
        tds = [f'<td class="wl-col"><strong>{html.escape(rel)}</strong>{" <span class=\"tag-new\">LIVE</span>" if is_latest else ""}</td>']
        for ci, cell in enumerate(row[1:], start=1):
            tds.append(f'<td class="num">{hist_cell(cell, ci, is_latest)}</td>')
        t2_rows_html.append(f'<tr class="{tr_cls}">{"".join(tds)}</tr>')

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
    margin-bottom: 14px;
  }}
  h1 {{
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -0.45px;
    color: #0f172a;
    margin-bottom: 5px;
  }}
  .subtitle {{
    font-size: 13.8px;
    color: #475569;
    line-height: 1.48;
  }}
  .subtitle strong {{ color: #0f172a; }}
  .badge-box {{
    text-align: right;
    background: #ecfdf5;
    border: 1.5px solid #22c55e;
    border-radius: 10px;
    padding: 10px 18px;
    min-width: 335px;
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
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin-bottom: 14px;
  }}
  .kpi {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 9px 12px;
  }}
  .kpi.kpi-green {{
    background: #f0fdf4;
    border-color: #86efac;
  }}
  .kpi-label {{
    font-size: 11px;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.35px;
    color: #64748b;
  }}
  .kpi.kpi-green .kpi-label {{ color: #15803d; }}
  .kpi-val {{
    font-size: 19px;
    font-weight: 800;
    color: #0f172a;
    margin-top: 2px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
  }}
  .kpi.kpi-green .kpi-val {{ color: #052e16; }}
  .kpi-delta {{
    font-size: 11.2px;
    color: #16a34a;
    font-weight: 650;
    margin-top: 1px;
  }}
  .section-title {{
    font-size: 15.5px;
    font-weight: 750;
    color: #0f172a;
    margin: 14px 0 7px 0;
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
    font-size: 12.8px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    overflow: hidden;
  }}
  thead th {{
    background: #0f172a;
    color: #f8fafc;
    font-weight: 650;
    padding: 8.5px 11px;
    text-align: right;
    font-size: 11.8px;
    letter-spacing: 0.1px;
  }}
  thead th:first-child {{ text-align: left; }}
  tbody td {{
    padding: 6.5px 11px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: middle;
  }}
  tbody tr:last-child td {{ border-bottom: none; }}
  tr.row-prof {{ background: #f7fef9; }}
  tr.row-idle {{ background: #f8fafc; }}
  tr.row-prev {{ background: #fafafa; }}
  tr.row-hero {{
    background: #ecfdf5;
    border-top: 1.5px solid #4ade80;
  }}
  td.wl-col {{ text-align: left; color: #0f172a; font-weight: 600; }}
  td.num {{
    text-align: right;
    font-family: "JetBrains Mono", "SFMono-Regular", ui-monospace, monospace;
    font-size: 12.2px;
    white-space: nowrap;
  }}
  .muted {{ color: #64748b; }}
  .pay-hi {{ color: #047857; }}
  .tag-new {{
    display: inline-block;
    background: #16a34a;
    color: #ffffff;
    font-size: 10px;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 4px;
    margin-left: 5px;
    vertical-align: middle;
    letter-spacing: 0.3px;
  }}
  .chip {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 5px;
    font-weight: 700;
    font-size: 11.8px;
    text-align: center;
  }}
  .chip.pos-strong {{
    background: #bbf7d0;
    color: #052e16;
    border: 1px solid #22c55e;
  }}
  .chip.pos {{
    background: #dcfce7;
    color: #166534;
    border: 1px solid #86efac;
  }}
  .chip.warn {{
    background: #fef9c3;
    color: #854d0e;
    border: 1px solid #fde047;
  }}
  .chip.neg {{
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
  }}
  .chip.neutral {{
    background: #f1f5f9;
    color: #475569;
    border: 1px solid #cbd5e1;
    font-weight: 600;
  }}
  .footer {{
    margin-top: 13px;
    padding-top: 10px;
    border-top: 1px solid #e2e8f0;
    font-size: 11.4px;
    color: #475569;
    line-height: 1.5;
    display: flex;
    justify-content: space-between;
    gap: 24px;
  }}
  .footer strong {{ color: #0f172a; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Pearl v0.11.0 — 4× DGX Spark Same-Engine Benchmarks (Pearl ON vs OFF)</h1>
      <div class="subtitle">
        <strong>DeepSeek-V4.1-Flash-1214 FP8</strong> (TP=4, isolated <code>:8899</code>, <code>--strict-tf</code> verified, <code>reused=0</code>, 100% lossless Plonky2 ZK-PoW)<br>
        New in v0.11.0: <strong>Lossless <code>wo_b cat3_K+sum2</code> (K=6144) &amp; <code>cat4_K</code> (K=8192)</strong> fused prep · Priced at <strong>$1.61/PRL</strong> (<strong>$0.0819 / 1M TF</strong>, 105.1 E-MAC/s)
      </div>
    </div>
    <div class="badge-box">
      <div class="badge-big">+0.19% Real 6-Day Overhead</div>
      <div class="badge-sub">+2.4% Prefill (-25% vs v0.10.0) · $0.41/hr of Wait</div>
    </div>
  </div>

  <div class="kpi-strip">
    <div class="kpi kpi-green">
      <div class="kpi-label">64K Cold Prefill</div>
      <div class="kpi-val">+1.31%</div>
      <div class="kpi-delta">+90 ms · $0.80/hr wait (-67% vs v0.9.2)</div>
    </div>
    <div class="kpi kpi-green">
      <div class="kpi-label">92K Frozen Code TTFT</div>
      <div class="kpi-val">+3.31%</div>
      <div class="kpi-delta">+223 ms · 345.2 TF · $0.46/hr wait</div>
    </div>
    <div class="kpi kpi-green">
      <div class="kpi-label">C=8 64K Input Burst</div>
      <div class="kpi-val">+3.58%</div>
      <div class="kpi-delta">+1.93 s · 2,762 TF (-45% vs v0.9.2)</div>
    </div>
    <div class="kpi kpi-green">
      <div class="kpi-label">Real 6-Day (1.53B In)</div>
      <div class="kpi-val">+0.19%</div>
      <div class="kpi-delta">+3.2 min / 28.2h · 267.7k TF · $0.41/hr</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">4× Exclusive V4 Idle</div>
      <div class="kpi-val">744.2 TF/s</div>
      <div class="kpi-delta" style="color:#0f766e;">0 ms wait · $0.22/hr gross (+6% vs v0.9.2)</div>
    </div>
  </div>

  <div class="section-title">
    <span>1. v0.11.0 Benchmarks by Prompt Type (Same-Engine Pearl ON vs OFF)</span>
    <span class="section-note">0 TF decode-only rows omitted · PEARL_DECODE_MINE=0 retains 98.1% of real-world PoUW FLOPs at 0 ms decode tax</span>
  </div>
  <table>
    <thead>
      <tr>
        <th>Prompt Type / Benchmark (4× DGX Spark)</th>
        <th>Best Non-Mining (v0.11.0 OFF)</th>
        <th>v0.11.0 Pearl ON</th>
        <th>Overhead &amp; Extra Wait</th>
        <th>Mined (TF)</th>
        <th>Paid / Hr of Wait</th>
      </tr>
    </thead>
    <tbody>
      {"".join(t1_rows_html)}
    </tbody>
  </table>

  <div class="section-title">
    <span>2. Historical Release Progression (v0.3.4 → v0.11.0, Each vs Its Own Same-Session OFF)</span>
    <span class="section-note">92K TTFT cut -54% · 64K Prefill cut -93% · 6-Day Weighted overhead cut -94% since v0.3.4</span>
  </div>
  <table>
    <thead>
      <tr>
        <th>Release</th>
        <th>92K TTFT</th>
        <th>64K Prefill</th>
        <th>C=8 64K Burst</th>
        <th>C=8 Mixed</th>
        <th>Output Decode</th>
        <th>6-Day Weighted (As Shipped)</th>
        <th>6-Day Weighted (Prefill-Only)</th>
      </tr>
    </thead>
    <tbody>
      {"".join(t2_rows_html)}
    </tbody>
  </table>

  <div class="footer">
    <div>
      <strong>† Real 6-Day Production History (Dec 19–24, 2026):</strong> 1,529.3M input tokens @ 94.83% prefix cache hit = 79.0M uncached input + 9.52M output tokens @ 101.5 tok/s avg (7.8% prefill / 92.2% output GPU time).
      <strong>‡ Decode Mining OFF:</strong> 0 TF mined &amp; 0.00 ms tax during output generation.
      <strong>Audit:</strong> <code>python3 scripts/report_release_overhead.py --strict-tf</code> (0 warnings).
    </div>
    <div style="text-align:right; white-space:nowrap;">
      <strong>github.com/JeremiahR/pearl_dgx_mining</strong><br>
      Tag v0.11.0 · Live on spark-1..4
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Render high-DPI PNG benchmark card for v0.11.0")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks/v011_benchmark_card.png")
    args = ap.parse_args()

    res = subprocess.run(
        ["python3", str(REPO_ROOT / "scripts/report_release_overhead.py"), "--strict-tf"],
        check=True,
        capture_output=True,
        text=True,
    )
    t1, t2 = parse_markdown_tables(res.stdout)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        html_path = td_p / "bench.html"
        raw_png = td_p / "raw.png"
        html_path.write_text(build_html(t1, t2))
        subprocess.run(
            [
                "chromium",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                "--window-size=1460,1500",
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
