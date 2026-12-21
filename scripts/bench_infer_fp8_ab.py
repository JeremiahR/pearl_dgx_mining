#!/usr/bin/env python3
"""End-to-end A/B inference benchmark for DeepSeek-V4.1-Flash-1214 with/without Pearl FP8 mining."""
import argparse
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8888/v1/chat/completions"
RANK0_LOG = Path.home() / "dsgb10/service/logs/rank.0.log"
STATS_JSON = Path.home() / "dsgb10/service/run/pearl_stats.json"
IDLE_PCT_FILE = Path.home() / "dsgb10/service/run/pearl_idle_pct"

# Deterministic prose paragraphs (~36 tokens each) so prompt lengths are identical across A/B runs
PARAGRAPHS = [
    "In distributed tensor-parallel transformer inference across four interconnected DGX Spark GPUs, each rank holds a sharded slice of attention and feed-forward weights while synchronizing activations over low-latency 200GbE RoCE rings.",
    "Modern sparse attention mechanisms combine sliding-window local tokens with compressed long-range memory entries selected by an index head, preserving long-context recall while keeping KV-cache bandwidth bounded during decode.",
    "FP8 quantization with micro-block scaling packs weights and activations into compact eight-bit floating-point tiles that execute directly on Blackwell tensor cores while maintaining high numerical fidelity across deep residual stacks.",
    "Speculative decoding accelerates autoregressive generation by proposing multi-token drafts from a lightweight head and verifying them in a single forward pass, raising output throughput whenever model predictions remain confident.",
    "Zero-synchronization background streams allow auxiliary cryptographic work and weight-commitment preparation to run asynchronously without stalling collective communication rings or inflating time-to-first-token.",
]

TIERS = [
    ("128_tok", 2, "Compute 37 * 29 step by step and end with the final integer."),
    ("512_tok", 13, "Write a concise Python function to compute the nth Fibonacci number iteratively, then give F(12)."),
    ("2048_tok", 56, "Summarize the five systems themes above in 4 concise bullet points."),
    ("4096_tok", 114, "List 4 concrete latency bottlenecks in distributed LLM serving and one mitigation for each, concisely."),
    ("7800_tok", 212, "Explain in 3 concise bullet points how micro-block FP8 quantization interacts with speculative decoding."),
]

RE_SESSION = re.compile(
    r"serve: req (\d+) session \S+: prompt (\d+), reused (\d+) \([^)]+\), "
    r"prefill ([\d.]+) ms \(([\d.]+) tok/s\), (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)(.*)"
)
RE_DRAFTS = re.compile(
    r"serve: req (\d+) drafts: (\d+) verify steps, ([\d.]+) drafts verified and ([\d.]+) accepted per step"
)
RE_TURN = re.compile(
    r"serve: req (\d+) turn: .*?(\d+) chunks: layers 0-19 ([\d.]+) ms, replay ([\d.]+) ms"
)


def read_stats() -> dict:
    try:
        return json.loads(STATS_JSON.read_text())
    except Exception:
        return {}


def parse_new_log_records(log_offset: int) -> tuple[int, dict]:
    with RANK0_LOG.open("rb") as f:
        f.seek(log_offset)
        chunk = f.read().decode("utf-8", errors="replace")
        new_offset = f.tell()
    recs: dict[int, dict] = {}
    for line in chunk.splitlines():
        if m := RE_SESSION.search(line):
            rid = int(m.group(1))
            tail = m.group(9) or ""
            recs.setdefault(rid, {}).update(
                req_id=rid,
                prompt_tokens=int(m.group(2)),
                reused_tokens=int(m.group(3)),
                prefill_ms=float(m.group(4)),
                prefill_tps=float(m.group(5)),
                gen_tokens=int(m.group(6)),
                decode_ms=float(m.group(7)),
                decode_tps=float(m.group(8)),
                batched=("in batches" in tail or "paused" in tail),
            )
        elif m := RE_DRAFTS.search(line):
            rid = int(m.group(1))
            recs.setdefault(rid, {}).update(
                verify_steps=int(m.group(2)),
                drafts_verified=float(m.group(3)),
                drafts_accepted=float(m.group(4)),
            )
        elif m := RE_TURN.search(line):
            rid = int(m.group(1))
            recs.setdefault(rid, {}).update(
                chunks=int(m.group(2)),
                layers_0_19_ms=float(m.group(3)),
                replay_ms=float(m.group(4)),
            )
    return new_offset, recs


def build_prompt(nonce: str, n_paras: int, question: str) -> str:
    body = " ".join(PARAGRAPHS[i % len(PARAGRAPHS)] for i in range(n_paras))
    return f"[bench-run-{nonce}] {body}\n\nQuestion: {question}"


def run_streaming_request(url: str, prompt: str, max_tokens: int, api_key: str = "") -> dict:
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
    t0 = time.perf_counter()
    ttft_s = None
    chunks = 0
    usage = {}
    out_parts = []
    with urllib.request.urlopen(req, timeout=90) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    chunks += 1
                    if len(out_parts) < 40:
                        out_parts.append(txt)
    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    comp_tok = int(usage.get("completion_tokens") or chunks)
    decode_s = max(1e-6, total_s - ttft_s)
    client_decode_tps = (comp_tok - 1) / decode_s if comp_tok > 1 else 0.0
    return {
        "client_ttft_ms": round(ttft_s * 1000.0, 2),
        "client_total_ms": round(total_s * 1000.0, 2),
        "client_decode_tps": round(client_decode_tps, 2),
        "prompt_tokens_api": int(usage.get("prompt_tokens") or 0),
        "completion_tokens_api": comp_tok,
        "sample_out": "".join(out_parts).replace("\n", " ")[:100],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", default=URL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    orig_idle_pct = IDLE_PCT_FILE.read_text().strip() if IDLE_PCT_FILE.exists() else "50"
    try:
        # Pause idle mining during benchmark so A/B has zero idle-slice preemption jitter
        IDLE_PCT_FILE.write_text("0\n")
        time.sleep(1.2)

        # Warm-up request (discarded)
        run_streaming_request(args.url, build_prompt(f"warm-{args.label}-{int(time.time())}", 4, "Reply OK."), 16, args.api_key)
        time.sleep(2.2)

        results = []
        run_tag = f"{args.label}-{int(time.time())}"
        for tier_name, n_paras, question in TIERS:
            tier_runs = []
            attempt = 0
            while len(tier_runs) < args.repeats and attempt < args.repeats + 4:
                rep = attempt
                attempt += 1
                nonce = f"{run_tag}-{tier_name}-r{rep}"
                prompt = build_prompt(nonce, n_paras, question)
                log_off = RANK0_LOG.stat().st_size if RANK0_LOG.exists() else 0
                st_before = read_stats()

                client_m = run_streaming_request(args.url, prompt, args.max_tokens, args.api_key)
                time.sleep(0.15)
                _, log_recs = parse_new_log_records(log_off)

                # Wait briefly for rank0 pearl_stats.json refresh (written every 2s)
                time.sleep(2.1)
                st_after = read_stats()

                # Pick the matching cold session record (closest prompt_tokens_api)
                srv = {}
                if log_recs:
                    candidates = [r for r in log_recs.values() if "prefill_ms" in r]
                    if candidates:
                        srv = min(candidates, key=lambda r: abs(r["prompt_tokens"] - client_m["prompt_tokens_api"]))

                solo = (srv.get("chunks", 1) == 1) and (not srv.get("batched", False)) and (srv.get("reused_tokens", 0) == 0)
                d_calls = int(st_after.get("infer_calls", 0)) - int(st_before.get("infer_calls", 0))
                d_tflops = float(st_after.get("infer_tflops", 0.0)) - float(st_before.get("infer_tflops", 0.0))
                prefill_s = (srv.get("prefill_ms", client_m["client_ttft_ms"])) / 1000.0
                eff_cluster_tflops_s = (4.0 * d_tflops / prefill_s) if prefill_s > 0 else 0.0

                rec = {
                    **client_m,
                    **srv,
                    "solo": solo,
                    "rank0_infer_calls": d_calls,
                    "rank0_infer_tflops": round(d_tflops, 5),
                    "cluster_infer_tflops": round(4.0 * d_tflops, 4),
                    "cluster_prefill_mine_tflops_s": round(eff_cluster_tflops_s, 2),
                }
                tag = "SOLO" if solo else "CONC-SKIP"
                print(
                    f"[{args.label}][{tier_name} a{rep} {tag}] "
                    f"prompt={rec.get('prompt_tokens', rec['prompt_tokens_api'])} (reused={rec.get('reused_tokens', '?')}, chunks={rec.get('chunks', '?')}) "
                    f"prefill={rec.get('prefill_ms', 0):.1f}ms [L0-19={rec.get('layers_0_19_ms', 0):.1f} rep={rec.get('replay_ms', 0):.1f}] ({rec.get('prefill_tps', 0):.0f} tok/s) "
                    f"TTFT={rec['client_ttft_ms']:.1f}ms E2E={rec['client_total_ms']:.1f}ms "
                    f"decode={rec.get('decode_tps', rec['client_decode_tps']):.1f} tok/s "
                    f"drafts_acc={rec.get('drafts_accepted', 0):.2f} "
                    f"fp8_calls={d_calls} cluster_fp8={4*d_tflops:.3f}TF ({eff_cluster_tflops_s:.2f} TF/s)",
                    flush=True,
                )
                if solo or (attempt >= args.repeats + 4 and len(tier_runs) == 0):
                    tier_runs.append(rec)
                else:
                    time.sleep(2.5)

            def med(key: str, default: float = 0.0) -> float:
                vals = [r[key] for r in tier_runs if key in r and r[key] is not None]
                return round(statistics.median(vals), 3) if vals else default

            results.append({
                "tier": tier_name,
                "prompt_tokens_med": int(med("prompt_tokens", med("prompt_tokens_api"))),
                "prefill_ms_med": med("prefill_ms"),
                "prefill_tps_med": med("prefill_tps"),
                "client_ttft_ms_med": med("client_ttft_ms"),
                "client_total_ms_med": med("client_total_ms"),
                "decode_tps_med": med("decode_tps"),
                "drafts_accepted_med": med("drafts_accepted"),
                "rank0_infer_calls_med": int(med("rank0_infer_calls")),
                "cluster_infer_tflops_med": med("cluster_infer_tflops"),
                "cluster_prefill_mine_tflops_s_med": med("cluster_prefill_mine_tflops_s"),
                "runs": tier_runs,
            })

        out_obj = {
            "label": args.label,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "repeats": args.repeats,
            "max_tokens": args.max_tokens,
            "tiers": results,
        }
        Path(args.out).write_text(json.dumps(out_obj, indent=2))
        print(f"Saved results to {args.out}")
    finally:
        IDLE_PCT_FILE.write_text(orig_idle_pct + "\n")


if __name__ == "__main__":
    main()
