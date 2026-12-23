#!/usr/bin/env python3
"""Live benchmark progress, ETA & rolling-metrics viewer for `pearl_dgx_mining`.

Reads the atomic JSON written by `bench_mia_vs_latest.py` and `bench_sparkdash_table.mjs`
(default `/tmp/pearl_bench_progress.json`), locally or over SSH (`--host spark-1`),
and renders a clean progress bar, wall-clock ETA, current phase, and recent completed steps.

Usage:
  python3 scripts/bench_status.py                      # local one-shot card
  python3 scripts/bench_status.py --host spark-1       # cluster one-shot card
  python3 scripts/bench_status.py --host spark-1 -w 5  # live refreshing dashboard (5s)
  python3 scripts/bench_status.py --self-test          # run unit self-test
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional


def fmt_dur(sec: Optional[float]) -> str:
    if sec is None or sec < 0:
        return "--"
    s = int(round(sec))
    m, rem = divmod(s, 60)
    if m >= 60:
        h, mm = divmod(m, 60)
        return f"{h}h{mm:02d}m"
    return f"{m}m{rem:02d}s" if m > 0 else f"{rem}s"


def render_bar(pct: float, width: int = 28) -> str:
    clamped = max(0.0, min(100.0, float(pct)))
    filled = int(round((clamped / 100.0) * width))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {clamped:5.1f}%"


def fetch_progress(path: str, host: Optional[str]) -> Optional[Dict[str, Any]]:
    try:
        if host:
            r = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=5", host, f"cat {path} 2>/dev/null || true"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            raw = r.stdout.strip()
        else:
            p = Path(path)
            raw = p.read_text(encoding="utf-8").strip() if p.exists() else ""
        if not raw:
            return None
        return json.loads(raw)
    except Exception:
        return None


def format_card(doc: Dict[str, Any]) -> str:
    status = str(doc.get("status", "unknown")).upper()
    suite = doc.get("suite", "bench")
    label = doc.get("label", "?")
    p_idx = doc.get("pass_index", 1)
    p_tot = doc.get("pass_total", 1)
    pass_str = f" (Pass {p_idx}/{p_tot})" if p_tot and p_tot > 1 else ""
    step = doc.get("current_step", 0)
    total = doc.get("total_steps", 0)
    pct = float(doc.get("pct_complete", 0.0))
    elapsed = fmt_dur(doc.get("elapsed_s"))
    eta = fmt_dur(doc.get("eta_s"))
    eta_local = doc.get("eta_local") or "--"
    phase = doc.get("phase", "-")
    cur = doc.get("current_item", "-")
    updated = doc.get("updated_at", "-")

    lines = [
        f"=== Pearl Benchmark Status [{status}] ===",
        f"Run:      {suite} :: {label}{pass_str}",
        f"Progress: {render_bar(pct)}  ({step}/{total} steps)",
        f"Timing:   elapsed {elapsed}  |  ETA {eta} (est. finish {eta_local})",
        f"Active:   [{phase}] {cur}",
        f"Updated:  {updated}",
    ]
    if doc.get("last_summary"):
        lines.append(f"Latest:   {doc['last_summary']}")
    recent = doc.get("recent") or []
    if recent:
        lines.append("Recent steps:")
        for item in recent[-6:]:
            lines.append(f"  {item.get('ts', '--')}  {item.get('item', '-'):24s}  {item.get('summary', '')}")
    return "\n".join(lines)


def run_self_test() -> None:
    sample = {
        "schema": 1,
        "suite": "sparkdash_table",
        "label": "pearl_v050_mining_on",
        "status": "running",
        "phase": "prefill",
        "pass_index": 2,
        "pass_total": 2,
        "current_step": 18,
        "total_steps": 22,
        "pct_complete": 81.8,
        "elapsed_s": 215.4,
        "eta_s": 47.9,
        "eta_local": "11:15:22",
        "current_item": "Prefill 128K",
        "last_summary": "rate=11464.5 tok/s TTFT=5.80 s TF/req=245.1",
        "updated_at": "2026-12-23T11:14:34+0700",
        "recent": [
            {"ts": "11:14:20", "phase": "prefill", "item": "Prefill 64K", "summary": "rate=11464.5 tok/s"},
        ],
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "prog.json"
        p.write_text(json.dumps(sample), encoding="utf-8")
        loaded = fetch_progress(str(p), host=None)
        assert loaded is not None and loaded["current_step"] == 18
        card = format_card(loaded)
        assert "Pass 2/2" in card and "81.8%" in card and "Prefill 128K" in card and "ETA 48s" in card
    print("bench_status.py --self-test PASS")


def main() -> None:
    ap = argparse.ArgumentParser(description="Live benchmark progress & ETA viewer.")
    ap.add_argument("--file", default="/tmp/pearl_bench_progress.json", help="Progress JSON path")
    ap.add_argument("--host", default=None, help="Optional SSH host (e.g. spark-1)")
    ap.add_argument("-w", "--watch", type=int, default=0, help="Refresh interval in seconds (0 = one-shot)")
    ap.add_argument("--json", action="store_true", help="Print raw JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    while True:
        doc = fetch_progress(args.file, args.host)
        if args.watch > 0:
            sys.stdout.write("\033[2J\033[H")
        if doc is None:
            print(f"No active benchmark progress file at {args.host + ':' if args.host else ''}{args.file}")
        elif args.json:
            print(json.dumps(doc, indent=2))
        else:
            print(format_card(doc))
        sys.stdout.flush()
        if args.watch <= 0 or (doc and doc.get("status") in ("done", "failed")):
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
