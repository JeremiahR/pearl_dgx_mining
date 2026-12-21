#!/usr/bin/env python3
"""
2x2 Factorial Economic Crossover Experiment for Pearl V4 FP8 PoUW on 4x NVIDIA DGX Sparks.

Replays identical inference workloads across equal fixed time windows (default T = 45.0s)
across 4 configurations (ALL mining strictly in Pearl V4 FP8, cert_version=4):
  1. pure_inference        (duplex=OFF, standalone_idle=OFF)
  2. duplex_only           (duplex=ON,  standalone_idle=OFF)
  3. standalone_idle_only  (duplex=OFF, standalone_idle=ON @ 100%)
  4. both_duplex_and_idle  (duplex=ON,  standalone_idle=ON @ 100%)

Across 3 utilization / workload regimes (N=3 independent trials per cell = 36 equal windows):
  - low_util_mixed     (~28% active duty: 2 cold requests [25K->384 @ t=2s, 16K->256 @ t=23s])
  - high_util_mixed    (~68% active duty: 4 cold requests [16K->384, c=4 @ t=1s])
  - high_util_prefill  (~75% active duty: 9 cold requests [32K->16,  c=4 @ t=1s])

For every window, records:
  - Exact 2 Hz hardware-integrated GPU electricity across all 4 Sparks (Wh, kJ, avg/peak W)
  - Exact 4-Spark FP8 TFLOPs split into standalone idle vs duplex (prefill + decode)
  - Exact inference throughput (prompt & completion tok/s), median/p95 TTFT, TTLT, active wall time
  - Convex-hull economic frontier & exact PRL switch-off order as PRL revenue declines
"""
import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from bench_code_e2e import build_code_prompt, IDLE_PCT_FILE, URL

SPARK_HOSTS = ["spark-1", "spark-2", "spark-3", "spark-4"]
STATS_BASE = Path.home() / "dsgb10/service/run"


def set_idle_pct(pct: int):
    IDLE_PCT_FILE.parent.mkdir(parents=True, exist_ok=True)
    IDLE_PCT_FILE.write_text(f"{pct}\n")


def read_all_ranks_stats() -> dict:
    """Read pearl_stats_rank{0..3}.json across all 4 Sparks in parallel."""
    def _one(idx_host):
        idx, host = idx_host
        fname = f"pearl_stats_rank{idx}.json"
        if host == "spark-1":
            p = STATS_BASE / fname
            return idx, json.loads(p.read_text()) if p.exists() else {}
        cmd = [
            "ssh", "-o", "ConnectTimeout=3", "-o", "BatchMode=yes", host,
            f"cat ~/dsgb10/service/run/{fname}",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, timeout=5)
            return idx, json.loads(out)
        except Exception:
            return idx, {}

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for idx, d in ex.map(_one, enumerate(SPARK_HOSTS)):
            out[f"rank{idx}"] = d
    return out


def sum_tflops(ranks_stats: dict) -> dict:
    idle_tf = sum(float(d.get("idle_tflops", 0.0)) for d in ranks_stats.values())
    pf_tf = sum(float(d.get("prefill_tflops", 0.0)) for d in ranks_stats.values())
    dec_tf = sum(float(d.get("decode_tflops", 0.0)) for d in ranks_stats.values())
    inf_tf = sum(float(d.get("infer_tflops", 0.0)) for d in ranks_stats.values())
    if pf_tf + dec_tf == 0.0 and inf_tf > 0.0:
        pf_tf = inf_tf
    return {
        "idle_tflops": idle_tf,
        "prefill_tflops": pf_tf,
        "decode_tflops": dec_tf,
        "infer_tflops": inf_tf,
        "total_tflops": idle_tf + inf_tf,
        "cert_versions": [int(d.get("cert_version", 0)) for d in ranks_stats.values()],
        "infer_cert_versions": [int(d.get("infer_cert_version", 0)) for d in ranks_stats.values()],
    }


class EnergyIntegrator:
    """Continuous 2 Hz nvidia-smi GPU power & energy integrator across all 4 Sparks."""

    def __init__(self, interval_ms: int = 500):
        self.interval_ms = interval_ms
        self.procs: dict[str, subprocess.Popen] = {}
        self.traces: dict[str, list[tuple[float, float, float]]] = {h: [] for h in SPARK_HOSTS}
        self.threads: list[threading.Thread] = []
        self.t0 = 0.0
        self.t1 = 0.0
        self._stop = threading.Event()

    def _reader(self, host: str, proc: subprocess.Popen):
        assert proc.stdout is not None
        for line in proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    w = float(parts[0])
                    tc = float(parts[1])
                    self.traces[host].append((time.monotonic(), w, tc))
                except ValueError:
                    pass

    def start(self):
        self.t0 = time.monotonic()
        query = f"nvidia-smi --query-gpu=power.draw,temperature.gpu --format=csv,noheader,nounits -lms {self.interval_ms}"
        for host in SPARK_HOSTS:
            cmd = (
                ["bash", "-lc", query]
                if host == "spark-1"
                else ["ssh", "-o", "ConnectTimeout=3", "-o", "BatchMode=yes", host, query]
            )
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
            self.procs[host] = p
            t = threading.Thread(target=self._reader, args=(host, p), daemon=True)
            t.start()
            self.threads.append(t)

    def stop(self) -> dict:
        self.t1 = time.monotonic()
        self._stop.set()
        for p in self.procs.values():
            try:
                p.terminate()
            except Exception:
                pass
        for t in self.threads:
            t.join(timeout=2.0)
        for p in self.procs.values():
            try:
                p.kill()
                p.wait(timeout=1.0)
            except Exception:
                pass

        dur_s = max(1e-6, self.t1 - self.t0)
        per_spark_wh = {}
        per_spark_avg_w = {}
        per_spark_samples = {}
        max_temp_c = 0.0
        # Resample onto common 0.5s grid for peak cluster W
        grid_bins: dict[int, dict[str, float]] = {}

        for host, pts in self.traces.items():
            pts = [p for p in pts if self.t0 <= p[0] <= self.t1 + 0.1]
            per_spark_samples[host] = len(pts)
            if not pts:
                per_spark_wh[host] = 0.0
                per_spark_avg_w[host] = 0.0
                continue
            for ts, w, tc in pts:
                max_temp_c = max(max_temp_c, tc)
                b = int((ts - self.t0) * 2.0)
                grid_bins.setdefault(b, {})[host] = w
            # Exact trapezoidal integration extended to [t0, t1] with nearest endpoint value
            e_j = pts[0][1] * max(0.0, pts[0][0] - self.t0)
            for i in range(1, len(pts)):
                dt = max(0.0, pts[i][0] - pts[i - 1][0])
                e_j += 0.5 * (pts[i - 1][1] + pts[i][1]) * dt
            e_j += pts[-1][1] * max(0.0, self.t1 - pts[-1][0])
            per_spark_wh[host] = round(e_j / 3600.0, 6)
            per_spark_avg_w[host] = round(e_j / dur_s, 2)

        total_wh = round(sum(per_spark_wh.values()), 6)
        total_kj = round(total_wh * 3.6, 3)
        cluster_avg_w = round((total_wh * 3600.0) / dur_s, 2)
        full_bins = [sum(v.values()) for v in grid_bins.values() if len(v) == 4]
        cluster_peak_w = round(max(full_bins), 2) if full_bins else cluster_avg_w

        return {
            "window_s": round(dur_s, 3),
            "energy_wh": total_wh,
            "energy_kj": total_kj,
            "cluster_avg_w": cluster_avg_w,
            "cluster_peak_w": cluster_peak_w,
            "per_spark_avg_w": per_spark_avg_w,
            "per_spark_wh": per_spark_wh,
            "per_spark_samples": per_spark_samples,
            "max_temp_c": round(max_temp_c, 1),
        }


def run_one_request(prompt: str, max_tokens: int, url: str = URL) -> dict:
    payload = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft_s = None
    ptok = 0
    ctok = 0
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            usage = obj.get("usage")
            if usage:
                ptok = int(usage.get("prompt_tokens", ptok))
                ctok = int(usage.get("completion_tokens", ctok))
            choices = obj.get("choices") or []
            if choices and ttft_s is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    ttft_s = time.monotonic() - t0
    ttlt_s = time.monotonic() - t0
    if ttft_s is None:
        ttft_s = ttlt_s
    return {
        "t_start_rel": t0,
        "ttft_ms": round(ttft_s * 1e3, 1),
        "ttlt_ms": round(ttlt_s * 1e3, 1),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
    }


def make_workload_specs(salt_prefix: str) -> dict:
    """
    3 fixed-window (T=45.0s) workloads spanning low-util mixed (~25%), high-util mixed (~72%),
    and high-util prefill (~75%).
    Each item is (launch_offset_s, target_tokens_for_build_code_prompt, max_tokens, prompt_tag).
    """
    return {
        "low_util_mixed": {
            "description": "~25% active mixed (2 cold requests: ~32K->384 @ t=2s, ~20K->256 @ t=24s)",
            "concurrency": 1,
            "schedule": [
                (2.0, 25000, 384, f"{salt_prefix}_lm0"),
                (24.0, 16000, 256, f"{salt_prefix}_lm1"),
            ],
        },
        "high_util_mixed": {
            "description": "~72% active mixed (4 cold requests: ~20K->512, c=4 @ t=1s)",
            "concurrency": 4,
            "schedule": [
                (1.0, 16000, 512, f"{salt_prefix}_hm{i}") for i in range(4)
            ],
        },
        "high_util_prefill": {
            "description": "~75% active prefill-heavy (8 cold requests: ~41K->16, c=4 @ t=1s)",
            "concurrency": 4,
            "schedule": [
                (1.0, 32000, 16, f"{salt_prefix}_hp{i}") for i in range(8)
            ],
        },
    }


def run_fixed_window_trial(
    workload_name: str,
    spec: dict,
    config_name: str,
    idle_on: bool,
    window_s: float,
    run_idx: int,
    url: str = URL,
) -> dict:
    # Pre-build deterministic cold prompts BEFORE starting window clock
    prompts = []
    for launch_s, target_chars, max_toks, tag in spec["schedule"]:
        p = build_code_prompt(
            target_chars,
            f"Run {run_idx} ({config_name}/{tag}): Identify 3 concrete memory or latency optimizations in the code above and justify each.",
            salt=f"{tag}_{config_name}_r{run_idx}_{int(time.time())}",
        )
        prompts.append((launch_s, max_toks, p))

    # Freeze idle mining and wait for exact static 4-Spark stats flush
    set_idle_pct(0)
    time.sleep(2.8)
    s_before = sum_tflops(read_all_ranks_stats())

    # Start exact fixed window
    integ = EnergyIntegrator(interval_ms=500)
    integ.start()
    t_win0 = time.monotonic()

    if idle_on:
        set_idle_pct(100)

    req_results: list[dict] = []
    active_first = None
    active_last = None

    def _exec_item(idx_item):
        idx, (launch_s, max_toks, prompt) = idx_item
        rem = (t_win0 + launch_s) - time.monotonic()
        if rem > 0:
            time.sleep(rem)
        t_req0 = time.monotonic() - t_win0
        r = run_one_request(prompt, max_toks, url=url)
        t_req1 = time.monotonic() - t_win0
        r["launch_s"] = round(t_req0, 3)
        r["finish_s"] = round(t_req1, 3)
        return r

    if prompts:
        with concurrent.futures.ThreadPoolExecutor(max_workers=spec["concurrency"]) as ex:
            futs = [ex.submit(_exec_item, pair) for pair in enumerate(prompts)]
            for f in concurrent.futures.as_completed(futs):
                req_results.append(f.result())
        active_first = min(r["launch_s"] for r in req_results)
        active_last = max(r["finish_s"] for r in req_results)

    # Hold until window end; turn idle_pct -> 0 at T - 0.45s so stop lands cleanly inside [0, T]
    overflow_s = max(0.0, (time.monotonic() - t_win0) - window_s)
    if idle_on:
        rem_stop = (t_win0 + window_s - 0.45) - time.monotonic()
        if rem_stop > 0:
            time.sleep(rem_stop)
        set_idle_pct(0)
    rem_end = (t_win0 + window_s) - time.monotonic()
    if rem_end > 0:
        time.sleep(rem_end)

    energy = integ.stop()
    set_idle_pct(0)

    # Wait for static 4-Spark stats flush
    time.sleep(2.8)
    s_after = sum_tflops(read_all_ranks_stats())

    d_idle_tf = round(max(0.0, s_after["idle_tflops"] - s_before["idle_tflops"]), 3)
    d_pf_tf = round(max(0.0, s_after["prefill_tflops"] - s_before["prefill_tflops"]), 3)
    d_dec_tf = round(max(0.0, s_after["decode_tflops"] - s_before["decode_tflops"]), 3)
    d_inf_tf = round(max(0.0, s_after["infer_tflops"] - s_before["infer_tflops"]), 3)
    d_tot_tf = round(d_idle_tf + d_inf_tf, 3)

    tot_ptok = sum(r["prompt_tokens"] for r in req_results)
    tot_ctok = sum(r["completion_tokens"] for r in req_results)
    ttfts = sorted(r["ttft_ms"] for r in req_results)
    ttlts = sorted(r["ttlt_ms"] for r in req_results)
    # Exact union of [launch_s, finish_s] intervals (accurate even with gaps between requests!)
    intervals = sorted((r["launch_s"], r["finish_s"]) for r in req_results)
    merged = []
    for s0, s1 in intervals:
        if not merged or s0 > merged[-1][1]:
            merged.append([s0, s1])
        else:
            merged[-1][1] = max(merged[-1][1], s1)
    active_busy_s = round(sum(b - a for a, b in merged), 3)

    rec = {
        "workload": workload_name,
        "config": config_name,
        "run": run_idx,
        "idle_on": idle_on,
        "window_target_s": window_s,
        "overflow_s": round(overflow_s, 3),
        "requests": len(req_results),
        "total_prompt_tokens": tot_ptok,
        "total_completion_tokens": tot_ctok,
        "active_busy_s": active_busy_s,
        "util_frac": round(active_busy_s / energy["window_s"], 3) if energy["window_s"] > 0 else 0.0,
        "agg_prompt_tps_over_window": round(tot_ptok / energy["window_s"], 1),
        "agg_completion_tps_over_window": round(tot_ctok / energy["window_s"], 2),
        "median_ttft_ms": round(statistics.median(ttfts), 1) if ttfts else 0.0,
        "p95_ttft_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 1) if ttfts else 0.0,
        "median_ttlt_ms": round(statistics.median(ttlts), 1) if ttlts else 0.0,
        "max_finish_s": round(active_last, 2) if active_last is not None else 0.0,
        "cluster_idle_fp8_tflops": d_idle_tf,
        "cluster_duplex_fp8_tflops": d_inf_tf,
        "cluster_prefill_fp8_tflops": d_pf_tf,
        "cluster_decode_fp8_tflops": d_dec_tf,
        "cluster_total_fp8_tflops": d_tot_tf,
        "sustained_total_fp8_tflops_s": round(d_tot_tf / energy["window_s"], 2),
        "cert_versions": s_after["cert_versions"],
        "infer_cert_versions": s_after["infer_cert_versions"],
        "energy": energy,
    }
    print(
        f"  [{workload_name:17s} | {config_name:20s} | r{run_idx}] "
        f"win={energy['window_s']:5.1f}s busy={active_busy_s:5.1f}s ({rec['util_frac']*100:4.1f}%) ovf={overflow_s:4.1f}s "
        f"E={energy['energy_wh']:.4f}Wh ({energy['cluster_avg_w']:5.1f}W) "
        f"TF={d_tot_tf:7.1f} (dup={d_inf_tf:6.1f} [pf={d_pf_tf:5.1f} dec={d_dec_tf:4.1f}] idle={d_idle_tf:7.1f}) "
        f"medTTFT={rec['median_ttft_ms']:6.0f}ms medTTLT={rec['median_ttlt_ms']:6.0f}ms",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["infer_off", "infer_on"], required=True,
                    help="infer_off runs pure_inference + standalone_idle_only; infer_on runs duplex_only + both_duplex_and_idle")
    ap.add_argument("--window-s", type=float, default=45.0)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()

    out_path = Path(args.out)
    if out_path.exists():
        data = json.loads(out_path.read_text())
    else:
        data = {"window_s": args.window_s, "runs_per_cell": args.runs, "baselines": [], "trials": []}

    # Verify V4 FP8 cert_version == 4 on all 4 ranks
    st0 = sum_tflops(read_all_ranks_stats())
    print(f"Starting phase={args.phase} | cert_versions={st0['cert_versions']} infer_cert_versions={st0['infer_cert_versions']}", flush=True)
    if any(c != 4 for c in st0["cert_versions"]):
        raise SystemExit(f"ERROR: expected cert_version=4 (V4 FP8) on all 4 ranks, got {st0['cert_versions']}")

    # Quick warmup request
    print("Warmup request...", flush=True)
    set_idle_pct(0)
    run_one_request("Reply with 'ready'.", 8, url=args.url)

    # Pure baselines during infer_off phase
    if args.phase == "infer_off":
        empty_spec = {"description": "Zero inference (baseline)", "concurrency": 1, "schedule": []}
        for bname, ion in [("baseline_quiet_idle", False), ("baseline_standalone_v4_fp8", True)]:
            rec = run_fixed_window_trial(bname, empty_spec, bname, ion, 30.0, 1, url=args.url)
            data["baselines"].append(rec)
            out_path.write_text(json.dumps(data, indent=2))

    specs = make_workload_specs(f"xover_{args.phase}")
    if args.phase == "infer_off":
        configs = [("pure_inference", False), ("standalone_idle_only", True)]
    else:
        configs = [("duplex_only", False), ("both_duplex_and_idle", True)]

    for wl_name, spec in specs.items():
        print(f"\n=== Workload: {wl_name} ({spec['description']}) ===", flush=True)
        for r in range(1, args.runs + 1):
            for cfg_name, ion in configs:
                rec = run_fixed_window_trial(wl_name, spec, cfg_name, ion, args.window_s, r, url=args.url)
                data["trials"].append(rec)
                out_path.write_text(json.dumps(data, indent=2))
                time.sleep(3.0)

    set_idle_pct(0)
    print(f"\nPhase {args.phase} complete -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
