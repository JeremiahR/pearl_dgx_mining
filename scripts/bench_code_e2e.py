#!/usr/bin/env python3
"""End-to-end TTFT, TTLT, response tok/s, and exact-response A/B benchmark
for Minimal, 12K, 25K, and 64K code prompts on 4x DGX Sparks."""
import argparse
import difflib
import json
import re
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8888/v1/chat/completions"
RANK0_LOG = Path.home() / "dsgb10/service/logs/rank.0.log"
STATS_JSON = Path.home() / "dsgb10/service/run/pearl_stats.json"
IDLE_PCT_FILE = Path.home() / "dsgb10/service/run/pearl_idle_pct"

REPO = Path.home() / "code/fp8dgx4"
CODE_SOURCES = [
    REPO / "pearl/src/pearl_ops.cu",
    REPO / "pearl/src/pearl_runtime.cpp",
    REPO / "scripts/peryn-gateway.py",
]

RE_SESSION = re.compile(
    r"serve: req (\d+) session \S+: prompt (\d+), reused (\d+) \([^)]+\), "
    r"prefill ([\d.]+) ms \(([\d.]+) tok/s\), (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)"
)
RE_DRAFTS = re.compile(
    r"serve: req (\d+) drafts: (\d+) verify steps, ([\d.]+) drafts verified and ([\d.]+) accepted per step"
)


def load_code_corpus() -> list[str]:
    chunks = []
    for p in CODE_SOURCES:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="replace")
            # Split into ~300-line realistic modules
            lines = txt.splitlines()
            for i in range(0, len(lines), 120):
                block = "\n".join(lines[i : i + 120])
                if len(block) > 400:
                    chunks.append((p.name, i + 1, block))
    return chunks


def build_code_prompt(target_tokens: int, question: str, salt: str) -> str:
    if target_tokens == 0:
        return question
    chunks = load_code_corpus()
    # ~3.6 chars/token empirically for C++/CUDA/Python code
    target_chars = int(target_tokens * 3.55)
    parts = [f"// Codebase context snapshot {salt}\n"]
    cur_chars = len(parts[0])
    idx = 0
    while cur_chars < target_chars:
        fname, start_ln, block = chunks[idx % len(chunks)]
        sec = f"\n// === File: shard_{idx:03d}_{fname} (lines {start_ln}+) ===\n{block}\n"
        parts.append(sec)
        cur_chars += len(sec)
        idx += 1
    parts.append(
        f"\n// === End of codebase snapshot ===\n"
        f"Based on the CUDA/C++/Python codebase above, answer concisely:\n{question}\n"
    )
    return "".join(parts)


TIERS = [
    (
        "minimal",
        0,
        "Write a clean, production-ready Python implementation of an O(1) LRU cache using a doubly linked list and hash map (no OrderedDict), including type hints, edge-case handling, and a short complexity summary.",
    ),
    (
        "12k_code",
        12000,
        "Analyze the CUDA and Python codebase above in detail: (1) explain how k_noisy_quant_sm121 avoids warp divergence on Blackwell sm_121a and computes the peel with Tensor Cores, (2) explain how k_merkle_leaves_pair_1024 fuses codes and scales hashing, and (3) explain how peryn-gateway handles pool failover and primary failback.",
    ),
    (
        "25k_code",
        25000,
        "Write a thorough architectural design review of how PearlRuntime keeps try_infer_gemm_impl zero-sync and zero-alloc alongside RDMA collectives, covering exact buffer sizes, prep_st background preparation, ancestor rotation safety, and asynchronous hit snapshotting.",
    ),
    (
        "64k_code",
        64000,
        "Identify the 4 highest-impact performance optimizations across pearl_ops.cu, pearl_runtime.cpp, and peryn-gateway.py, quoting exact kernel/function names, explaining the bottleneck each eliminated, and suggesting 2 concrete next optimizations.",
    ),
]


def read_stats() -> dict:
    try:
        return json.loads(STATS_JSON.read_text())
    except Exception:
        return {}


def parse_log_since(offset: int) -> dict:
    if not RANK0_LOG.exists():
        return {}
    with RANK0_LOG.open("rb") as f:
        f.seek(offset)
        chunk = f.read().decode("utf-8", errors="replace")
    recs = {}
    for line in chunk.splitlines():
        if m := RE_SESSION.search(line):
            rid = int(m.group(1))
            recs.setdefault(rid, {}).update(
                prompt_tokens=int(m.group(2)),
                reused_tokens=int(m.group(3)),
                prefill_ms=float(m.group(4)),
                prefill_tps=float(m.group(5)),
                gen_tokens=int(m.group(6)),
                decode_ms=float(m.group(7)),
                decode_tps=float(m.group(8)),
            )
        elif m := RE_DRAFTS.search(line):
            rid = int(m.group(1))
            recs.setdefault(rid, {}).update(drafts_accepted=float(m.group(4)))
    if not recs:
        return {}
    return recs[max(recs.keys())]


def run_req(url: str, api_key: str, prompt: str, max_tokens: int) -> dict:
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
    content_parts = []
    reasoning_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            ds = line[6:]
            if ds == "[DONE]":
                break
            evt = json.loads(ds)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
    ttlt_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = ttlt_s
    comp_tok = int(usage.get("completion_tokens") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    gen_s = max(1e-6, ttlt_s - ttft_s)
    resp_tps = ((comp_tok - 1) / gen_s) if comp_tok > 1 else 0.0
    return {
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "ttlt_ms": round(ttlt_s * 1000.0, 1),
        "resp_tps": round(resp_tps, 1),
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def compare_files(path_on: str, path_off: str) -> None:
    on = json.loads(Path(path_on).read_text())
    off = json.loads(Path(path_off).read_text())
    print("\n=== END-TO-END COMPARISON: WITHOUT FP8 (STOCK) vs WITH FP8 (OPTIMIZED) ===")
    hdr = (
        f"{'Tier':<10} | {'Prompt':>7} | {'TTFT OFF':>9} | {'TTFT ON':>9} | {'dTTFT':>12} | "
        f"{'TTLT OFF':>9} | {'TTLT ON':>9} | {'dTTLT':>12} | {'Resp tok/s OFF/ON':>17} | "
        f"{'Drafts OFF/ON':>13} | {'Exact':>5} | {'Sim%':>5} | {'Cluster FP8':>11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for ta, tb in zip(on["tiers"], off["tiers"]):
        t = ta["tier"]
        tok = ta["prompt_tokens"]
        ttft_off, ttft_on = tb["ttft_ms"], ta["ttft_ms"]
        ttlt_off, ttlt_on = tb["ttlt_ms"], ta["ttlt_ms"]
        tps_off, tps_on = tb["resp_tps"], ta["resp_tps"]
        dr_off, dr_on = tb.get("drafts_accepted", 0.0), ta.get("drafts_accepted", 0.0)
        dttft = ttft_on - ttft_off
        dttft_p = 100.0 * dttft / ttft_off if ttft_off else 0.0
        dttlt = ttlt_on - ttlt_off
        dttlt_p = 100.0 * dttlt / ttlt_off if ttlt_off else 0.0

        txt_a = (ta["content"] or ta["reasoning"]).strip()
        txt_b = (tb["content"] or tb["reasoning"]).strip()
        exact = "YES" if txt_a == txt_b else "NO"
        sim = 100.0 * difflib.SequenceMatcher(None, txt_b, txt_a).ratio()
        fp8_str = f"{ta['cluster_fp8_tflops']:.2f}TF"
        print(
            f"{t:<10} | {tok:>7} | {ttft_off:>6.0f} ms | {ttft_on:>6.0f} ms | {dttft:+6.0f}({dttft_p:+4.0f}%) | "
            f"{ttlt_off:>6.0f} ms | {ttlt_on:>6.0f} ms | {dttlt:+6.0f}({dttlt_p:+4.0f}%) | "
            f"{tps_off:>6.1f} / {tps_on:<8.1f} | {dr_off:>5.2f} / {dr_on:<5.2f} | {exact:>5} | {sim:>4.0f}% | {fp8_str:>11}"
        )

    print("\n=== RESPONSE COMPARISON (content / reasoning) ===")
    for ta, tb in zip(on["tiers"], off["tiers"]):
        txt_a = (ta["content"] or ta["reasoning"]).strip().replace("\n", " ")
        txt_b = (tb["content"] or tb["reasoning"]).strip().replace("\n", " ")
        print(f"\n[{ta['tier']}] ({ta['prompt_tokens']} prompt tok, reused OFF={tb.get('reused_tokens')} ON={ta.get('reused_tokens')})")
        print(f"  OFF ({tb['completion_tokens']} tok): {txt_b[:220]}")
        print(f"  ON  ({ta['completion_tokens']} tok): {txt_a[:220]}")


def compare_three(path_stock: str, path_off: str, path_on: str) -> None:
    st = json.loads(Path(path_stock).read_text())
    off = json.loads(Path(path_off).read_text())
    on = json.loads(Path(path_on).read_text())
    print("\n=== 3-WAY END-TO-END COMPARISON (max_tokens=1024): STOCK MIA vs OPT (MINING OFF) vs OPT + FP8 PoUW ===")
    hdr = (
        f"{'Tier':<10} | {'Prompt':>6} | {'Out(S/O/M)':>13} | "
        f"{'TTFT Stock/Opt/FP8 (ms)':>25} | {'dTTFT vs Stk':>13} | "
        f"{'TTLT Stock/Opt/FP8 (ms)':>25} | {'dTTLT vs Stk':>13} | "
        f"{'tok/s S/O/M':>19} | {'Drafts S/O/M':>14} | {'FP8 Mined':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for ts, to, tm in zip(st["tiers"], off["tiers"], on["tiers"]):
        t = tm["tier"]
        tok = tm["prompt_tokens"]
        outs = f"{ts['completion_tokens']}/{to['completion_tokens']}/{tm['completion_tokens']}"
        ttft_s, ttft_o, ttft_m = ts["ttft_ms"], to["ttft_ms"], tm["ttft_ms"]
        ttlt_s, ttlt_o, ttlt_m = ts["ttlt_ms"], to["ttlt_ms"], tm["ttlt_ms"]
        dttft = ttft_m - ttft_s
        dttft_p = 100.0 * dttft / ttft_s if ttft_s else 0.0
        dttlt = ttlt_m - ttlt_s
        dttlt_p = 100.0 * dttlt / ttlt_s if ttlt_s else 0.0
        tps_str = f"{ts['resp_tps']:.0f}/{to['resp_tps']:.0f}/{tm['resp_tps']:.0f}"
        dr_str = f"{ts.get('drafts_accepted',0):.2f}/{to.get('drafts_accepted',0):.2f}/{tm.get('drafts_accepted',0):.2f}"
        print(
            f"{t:<10} | {tok:>6} | {outs:>13} | "
            f"{ttft_s:>7.0f} / {ttft_o:>7.0f} / {ttft_m:>7.0f} | {dttft:+6.0f}({dttft_p:+4.1f}%) | "
            f"{ttlt_s:>7.0f} / {ttlt_o:>7.0f} / {ttlt_m:>7.0f} | {dttlt:+6.0f}({dttlt_p:+4.1f}%) | "
            f"{tps_str:>19} | {dr_str:>14} | {tm['cluster_fp8_tflops']:>7.2f}TF"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--salt", default="v2")
    ap.add_argument("--out", default="")
    ap.add_argument("--compare", nargs=2, metavar=("ON_JSON", "OFF_JSON"))
    ap.add_argument("--compare3", nargs=3, metavar=("STOCK_JSON", "OPT_OFF_JSON", "OPT_ON_JSON"))
    args = ap.parse_args()

    if args.compare3:
        compare_three(args.compare3[0], args.compare3[1], args.compare3[2])
        return
    if args.compare:
        compare_files(args.compare[0], args.compare[1])
        return

    orig_idle = IDLE_PCT_FILE.read_text().strip() if IDLE_PCT_FILE.exists() else "50"
    try:
        IDLE_PCT_FILE.write_text("0\n")
        time.sleep(1.0)
        # Tiny warmup (discarded)
        run_req(args.url, args.api_key, "Say OK.", 8)
        time.sleep(1.5)

        tiers_out = []
        for tier_name, target_tok, question in TIERS:
            prompt = build_code_prompt(target_tok, question, salt=f"{args.salt}-{tier_name}")
            log_off = RANK0_LOG.stat().st_size if RANK0_LOG.exists() else 0
            st0 = read_stats()
            m = run_req(args.url, args.api_key, prompt, args.max_tokens)
            time.sleep(0.15)
            srv = parse_log_since(log_off)
            time.sleep(2.1)
            st1 = read_stats()
            d_calls = int(st1.get("infer_calls", 0)) - int(st0.get("infer_calls", 0))
            d_dec_calls = int(st1.get("decode_calls", 0)) - int(st0.get("decode_calls", 0))
            d_tf = float(st1.get("infer_tflops", 0.0)) - float(st0.get("infer_tflops", 0.0))
            d_pf_tf = float(st1.get("prefill_tflops", 0.0)) - float(st0.get("prefill_tflops", 0.0))
            d_dec_tf = float(st1.get("decode_tflops", 0.0)) - float(st0.get("decode_tflops", 0.0))
            rec = {
                "tier": tier_name,
                **m,
                **{k: v for k, v in srv.items() if k != "prompt_tokens"},
                "rank0_fp8_calls": d_calls,
                "rank0_decode_calls": d_dec_calls,
                "cluster_fp8_tflops": round(4.0 * d_tf, 3),
                "cluster_prefill_tflops": round(4.0 * d_pf_tf, 3),
                "cluster_decode_tflops": round(4.0 * d_dec_tf, 3),
            }
            tiers_out.append(rec)
            print(
                f"[{args.label}][{tier_name:<8}] prompt={rec['prompt_tokens']:>5} (reused={rec.get('reused_tokens', 0)}) "
                f"TTFT={rec['ttft_ms']:>7.1f}ms TTLT={rec['ttlt_ms']:>7.1f}ms "
                f"resp={rec['resp_tps']:>5.1f} tok/s (srv_dec={rec.get('decode_tps', 0):>5.1f}, drafts={rec.get('drafts_accepted', 0):.2f}) "
                f"fp8_calls={d_calls} (dec={d_dec_calls}) cluster_fp8={4*d_tf:.2f}TF (pf={4*d_pf_tf:.2f} dec={4*d_dec_tf:.2f})",
                flush=True,
            )

        Path(args.out).write_text(json.dumps({"label": args.label, "tiers": tiers_out}, indent=2))
        print(f"Saved {args.out}", flush=True)
    finally:
        IDLE_PCT_FILE.write_text(orig_idle + "\n")


if __name__ == "__main__":
    main()
