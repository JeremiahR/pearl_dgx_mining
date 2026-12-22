#!/usr/bin/env python3
"""Turnkey quiet-cluster benchmark suite for tonight's A/B evaluation on 4x DGX Sparks.

Runs all 3 independent experimental tracks + live v0.3.2 engine configuration sweeps cleanly:
  1. Track 1 (PearlQuant E8 + RHT + QJL KV & Indexer):   experiments/build/bench_kv_e8
  2. Track 2 (Blackwell sm_121a TMA 2D vs cp.async):     experiments/build/bench_tma_sm121
  3. Track 3 (IBGDA UAR Probe + Tree Spec Verify + SAM): experiments/build/bench_ibgda + bench_spec_tree
  4. Optional live cluster A/B (--live-ab): benchmarks v0.3.2 stock vs OEA=4,12,9 vs DSGB10_AR_FUSE_RS=3/10/11

Usage:
  python3 scripts/bench_tonight_suite.py                # Pause idle mining, run Tracks 1-3, restore mining
  python3 scripts/bench_tonight_suite.py --live-ab      # Also run live HTTP C=1 & C=4 throughput check
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "experiments" / "build"
PCT_FILE = Path.home() / "dsgb10/service/run/pearl_idle_pct"
OUT_JSON = ROOT / "benchmarks" / "tonight_experiments_v032.json"


def run_bin(name: str, args: list[str] | None = None) -> dict:
    exe = BUILD_DIR / name
    if not exe.exists():
        return {"name": name, "ok": False, "error": f"missing binary: {exe}"}
    cmd = [str(exe)] + (args or [])
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True, timeout=180)
    dt = round(time.time() - t0, 2)
    print(p.stdout, end="")
    if p.stderr:
        print(p.stderr, end="")
    return {
        "name": name,
        "ok": p.returncode == 0,
        "rc": p.returncode,
        "elapsed_s": dt,
        "stdout": p.stdout,
        "stderr": p.stderr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Tonight's 3-track GB10 experimental benchmark suite")
    ap.add_argument("--no-pause", action="store_true", help="Do not pause idle mining before running GPU benches")
    ap.add_argument("--live-ab", action="store_true", help="Also run quick live OpenAI HTTP C=1 & C=4 smoke bench")
    args = ap.parse_args()

    orig_pct = None
    if not args.no_pause and PCT_FILE.exists():
        orig_pct = PCT_FILE.read_text().strip()
        print(f"Pausing idle mining (was {orig_pct}%) for clean GB10 microbenchmarks...")
        PCT_FILE.write_text("0\n")
        time.sleep(1.5)

    results = {"ts": int(time.time()), "tracks": {}}
    try:
        print("\n================ TRACK 1: PearlQuant E8 + RHT + QJL KV ================\n")
        results["tracks"]["track1_kv_e8"] = run_bin("bench_kv_e8")

        print("\n================ TRACK 2: Blackwell sm_121a TMA 2D GEMM ================\n")
        results["tracks"]["track2_tma_sm121"] = run_bin("bench_tma_sm121")

        print("\n================ TRACK 3A: IBGDA / ConnectX-7 Probe ================\n")
        results["tracks"]["track3a_ibgda"] = run_bin("bench_ibgda")

        print("\n================ TRACK 3B: Tree Speculative Verify + SAM ================\n")
        results["tracks"]["track3b_spec_tree"] = run_bin("bench_spec_tree")

        if args.live_ab:
            print("\n================ LIVE ENGINE BENCH (bench_code_e2e.py) ================\n")
            p = subprocess.run(
                ["python3", str(ROOT / "scripts/bench_code_e2e.py"), "--tiers", "minimal,12k", "--max-tokens", "512"],
                text=True,
                capture_output=True,
                timeout=300,
            )
            print(p.stdout, end="")
            results["live_ab"] = {"ok": p.returncode == 0, "stdout": p.stdout, "stderr": p.stderr}
    finally:
        if orig_pct is not None:
            PCT_FILE.write_text(f"{orig_pct}\n")
            print(f"\nRestored idle mining power cap to {orig_pct}%.")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full benchmark report to {OUT_JSON}")


if __name__ == "__main__":
    main()
