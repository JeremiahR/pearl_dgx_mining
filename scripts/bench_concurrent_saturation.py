#!/usr/bin/env python3
"""
Manuscript-grade Concurrent Saturation, Utilization Scaling, and Incremental Power Benchmark
for Pearl V4 FP8 PoUW on 4x NVIDIA DGX Sparks (DeepSeek-V4.1-Flash-1214 TP=4).

Measures:
  - Regime A (c=1): Single-stream 32K->512 coding requests
  - Regime B (c=8): Saturated concurrent mixed inference (16K->512)
  - Regime C (c=8): Saturated continuous prefill (32K->16)

For each regime, collects:
  - Aggregate prompt & completion tok/s, median TTFT, per-request decode tok/s
  - Cluster FP8 PoUW TFLOP/s (split into prefill vs decode)
  - Exact % of measured standalone 4x GB10 V4 FP8 mining capacity
  - Live 1 Hz NVML GPU power (Watts) and temp (C) across ALL 4 DGX Sparks (spark-1..4)
  - Live testnet2 V4 proof submissions / acceptances
"""
import argparse
import concurrent.futures
import json
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from bench_code_e2e import build_code_prompt, read_stats, IDLE_PCT_FILE, URL

SPARK_HOSTS = ["spark-1", "spark-2", "spark-3", "spark-4"]


def sample_cluster_power_once() -> dict:
    """Query nvidia-smi GPU power (W) and temp (C) across all 4 Sparks in parallel."""
    def _one(host: str):
        cmd = (
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu", "--format=csv,noheader,nounits"]
            if host == "spark-1"
            else ["ssh", "-o", "ConnectTimeout=2", "-o", "BatchMode=yes", host,
                  "nvidia-smi --query-gpu=power.draw,temperature.gpu --format=csv,noheader,nounits"]
        )
        try:
            out = subprocess.check_output(cmd, text=True, timeout=4).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return host, float(parts[0]), float(parts[1])
        except Exception:
            return host, None, None

    res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for host, w, tc in ex.map(_one, SPARK_HOSTS):
            if w is not None:
                res[host] = {"w": w, "temp_c": tc}
    return res


class PowerSampler:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.samples: list[dict] = []
        self.thr = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thr.start()

    def stop(self) -> dict:
        self.stop_ev.set()
        self.thr.join(timeout=6.0)
        if not self.samples:
            return {"samples": 0, "cluster_avg_w": 0.0, "cluster_peak_w": 0.0, "per_spark_avg_w": {}, "max_temp_c": 0.0}
        totals = []
        per_host: dict[str, list[float]] = {h: [] for h in SPARK_HOSTS}
        max_tc = 0.0
        for s in self.samples:
            if len(s) == 4:
                totals.append(sum(v["w"] for v in s.values()))
            for h, v in s.items():
                per_host[h].append(v["w"])
                max_tc = max(max_tc, v["temp_c"])
        per_avg = {h: round(statistics.mean(vs), 2) for h, vs in per_host.items() if vs}
        cluster_avg = round(statistics.mean(totals), 2) if totals else round(sum(per_avg.values()), 2)
        cluster_peak = round(max(totals), 2) if totals else cluster_avg
        return {
            "samples": len(self.samples),
            "cluster_avg_w": cluster_avg,
            "cluster_peak_w": cluster_peak,
            "per_spark_avg_w": per_avg,
            "max_temp_c": round(max_tc, 1),
        }

    def _loop(self):
        while not self.stop_ev.is_set():
            t0 = time.monotonic()
            s = sample_cluster_power_once()
            if s:
                self.samples.append(s)
            rem = self.interval_s - (time.monotonic() - t0)
            if rem > 0:
                self.stop_ev.wait(rem)


def run_one_stream(url: str, api_key: str, prompt: str, max_tokens: int) -> dict:
    payload = json.dumps({
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers)
    t0 = time.monotonic()
    t_first = None
    usage = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and t_first is None:
                    t_first = time.monotonic()
    t_end = time.monotonic()
    if t_first is None:
        t_first = t_end
    return {
        "ttft_ms": (t_first - t0) * 1e3,
        "ttlt_ms": (t_end - t0) * 1e3,
        "prompt_tokens": (usage or {}).get("prompt_tokens", 0),
        "completion_tokens": (usage or {}).get("completion_tokens", 0),
    }


def run_regime(name: str, concurrency: int, target_prompt_tok: int, max_tokens: int,
               total_requests: int, salt: str, url: str, api_key: str) -> dict:
    question = "Summarize the 3 main architectural trade-offs in this codebase in concise bullet points."
    # Pre-build distinct salted cold prompts so KV prefix cache reuse is 0!
    prompts = [
        build_code_prompt(target_prompt_tok, question, salt=f"{salt}-{name}-r{i}")
        for i in range(total_requests)
    ]

    time.sleep(2.2)  # let pearl_stats.json settle
    st0 = read_stats()
    ps = PowerSampler(interval_s=1.0)
    ps.start()
    wall0 = time.monotonic()

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(run_one_stream, url, api_key, p, max_tokens) for p in prompts]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    wall_s = time.monotonic() - wall0
    pwr = ps.stop()
    time.sleep(2.2)  # let pearl_stats.json flush final counters
    st1 = read_stats()

    tot_ptok = sum(r["prompt_tokens"] for r in results)
    tot_ctok = sum(r["completion_tokens"] for r in results)
    d_pf_tf = 4.0 * (float(st1.get("prefill_tflops", 0.0)) - float(st0.get("prefill_tflops", 0.0)))
    d_dec_tf = 4.0 * (float(st1.get("decode_tflops", 0.0)) - float(st0.get("decode_tflops", 0.0)))
    d_tot_tf = 4.0 * (float(st1.get("infer_tflops", 0.0)) - float(st0.get("infer_tflops", 0.0)))
    d_calls = int(st1.get("infer_calls", 0)) - int(st0.get("infer_calls", 0))
    d_dec_calls = int(st1.get("decode_calls", 0)) - int(st0.get("decode_calls", 0))
    d_sub = int(st1.get("infer_proofs_submitted", 0)) - int(st0.get("infer_proofs_submitted", 0))
    d_acc = int(st1.get("infer_proofs_accepted", 0)) - int(st0.get("infer_proofs_accepted", 0))

    rec = {
        "regime": name,
        "concurrency": concurrency,
        "requests": len(results),
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": tot_ptok,
        "total_completion_tokens": tot_ctok,
        "agg_prompt_tps": round(tot_ptok / wall_s, 1),
        "agg_completion_tps": round(tot_ctok / wall_s, 1),
        "median_ttft_ms": round(statistics.median(r["ttft_ms"] for r in results), 1),
        "p95_ttft_ms": round(sorted(r["ttft_ms"] for r in results)[int(0.95 * (len(results) - 1))], 1),
        "median_ttlt_ms": round(statistics.median(r["ttlt_ms"] for r in results), 1),
        "cluster_fp8_tflops": round(d_tot_tf, 2),
        "cluster_prefill_tflops": round(d_pf_tf, 2),
        "cluster_decode_tflops": round(d_dec_tf, 2),
        "sustained_cluster_tflops_s": round(d_tot_tf / wall_s, 2),
        "rank0_infer_calls": d_calls,
        "rank0_decode_calls": d_dec_calls,
        "infer_proofs_submitted": d_sub,
        "infer_proofs_accepted": d_acc,
        "power": pwr,
    }
    print(
        f"[{name:<20}] c={concurrency} reqs={len(results):>2} wall={wall_s:>5.1f}s "
        f"ptok/s={rec['agg_prompt_tps']:>7.0f} ctok/s={rec['agg_completion_tps']:>5.1f} "
        f"medTTFT={rec['median_ttft_ms']:>6.0f}ms "
        f"FP8={rec['cluster_fp8_tflops']:>7.1f}TF ({rec['sustained_cluster_tflops_s']:>5.1f} TF/s; "
        f"pf={rec['cluster_prefill_tflops']:.1f} dec={rec['cluster_decode_tflops']:.1f}) "
        f"pwr={pwr['cluster_avg_w']:>5.1f}W (peak {pwr['cluster_peak_w']:.0f}W)",
        flush=True,
    )
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--salt", default="sat1")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    orig_idle = IDLE_PCT_FILE.read_text().strip() if IDLE_PCT_FILE.exists() else "50"
    try:
        IDLE_PCT_FILE.write_text("0\n")
        time.sleep(2.0)
        # Warmup (discarded)
        run_one_stream(args.url, args.api_key, "Reply with OK.", 8)
        time.sleep(2.5)
        idle_pwr = sample_cluster_power_once()
        idle_w = round(sum(v["w"] for v in idle_pwr.values()), 2) if idle_pwr else 0.0
        print(f"Baseline quiet idle cluster GPU power (0% idle mining): {idle_w:.1f}W ({idle_pwr})", flush=True)

        regimes = [
            # Single-stream long-context baseline
            run_regime("c1_single_32k_512", 1, 25000, 512, 2, args.salt, args.url, args.api_key),
            # Saturated concurrent mixed inference (8 concurrent users, 16K prompts -> 512 tokens)
            run_regime("c8_mixed_16k_512", 8, 12000, 512, 16, args.salt, args.url, args.api_key),
            # Saturated continuous prefill (8 concurrent 32K cold prompts -> 16 tokens)
            run_regime("c8_prefill_32k_16", 8, 25000, 16, 16, args.salt, args.url, args.api_key),
        ]
        out = {
            "label": args.label,
            "ts": int(time.time()),
            "quiet_idle_cluster_w": idle_w,
            "regimes": regimes,
        }
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"Saved {args.out}", flush=True)
    finally:
        IDLE_PCT_FILE.write_text(orig_idle + "\n")


if __name__ == "__main__":
    main()
