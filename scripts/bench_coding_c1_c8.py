#!/usr/bin/env python3
"""Deterministic Multi-Turn & Concurrent C=1 / C=8 Agentic Coding Benchmark for DeepSeek-V4.1-Flash-1214.

Exercises every speculative coding path in ds41f-engine:
  - C=1 multi-turn repo refactor + follow-up edit + JSON tool-call patch + prose contrast
  - C=8 concurrent agents sharing a repo snapshot (Wave 1 cold-salt + Wave 2 cross-session follow-up)
  - Fresh --salt support to avoid cross-run KV/prefix contamination
  - Exact SHA-256 text parity comparison (--compare-baseline) to prove 100% lossless A/B runs
  - Optional rank.0.log telemetry parsing (drafts accepted/step, copy steps/acc, SAM steps/acc)

Usage:
  python3 scripts/bench_coding_c1_c8.py --self-test
  python3 scripts/bench_coding_c1_c8.py --url http://127.0.0.1:8899/v1/chat/completions --mode both --salt run_a --out /tmp/coding_a.json
  python3 scripts/bench_coding_c1_c8.py --url http://127.0.0.1:8899/v1/chat/completions --mode both --salt run_b --out /tmp/coding_b.json --compare-baseline /tmp/coding_a.json
"""
import argparse
import concurrent.futures
import hashlib
import http.server
import json
import re
import socketserver
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CODE_FILES = [
    REPO_ROOT / "experiments" / "c1_tree_ibgda" / "sam_cross_session.h",
    REPO_ROOT / "scripts" / "patch_ds41f_sam.py",
    REPO_ROOT / "scripts" / "bench_code_e2e.py",
]

EMBEDDED_FALLBACK_CODE = """\
// Fallback deterministic CUDA/C++20 repo snippet for portable benchmarking
#pragma once
#include <cstdint>
#include <vector>

namespace dsgb10 {
struct RingSlot {
  int32_t token = -1;
  int32_t pos = 0;
  uint32_t epoch = 0;
  uint32_t freq = 1;
};

class SpecWindowBuffer {
 public:
  explicit SpecWindowBuffer(size_t cap) : buf_(cap) {}
  bool push(int32_t tok, int32_t pos, uint32_t epoch) {
    if (buf_.empty()) return false;
    buf_[head_ % buf_.size()] = RingSlot{tok, pos, epoch, 1};
    ++head_;
    return true;
  }
  size_t size() const { return head_; }
 private:
  std::vector<RingSlot> buf_;
  size_t head_ = 0;
};
}  // namespace dsgb10
"""

RE_SESSION = re.compile(
    r"serve: req (\d+) session \S+: prompt (\d+), reused (\d+) \([^)]+\), "
    r"prefill ([\d.]+) ms \(([\d.]+) tok/s\), (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)"
)
RE_DRAFTS = re.compile(
    r"serve: req (\d+) drafts: (\d+) verify steps, ([\d.]+) drafts verified and ([\d.]+) accepted per step"
)
RE_COPY_SOLO = re.compile(
    r"copy: one request: (\d+) tokens, (\d+) copy steps \((\d+) whole\), (\d+) drafts, (\d+) accepted"
    r"(?:.*?; sam: (\d+) steps, (\d+) acc)?"
)
RE_COPY_BATCH = re.compile(
    r"copy: entry \d+ of \d+ \(slot \d+\): (\d+) tokens, (\d+) copy steps \((\d+) whole\), (\d+) drafts, (\d+) accepted"
    r"(?:; sam: (\d+) steps, (\d+) acc)?"
)


def load_repo_snapshot(max_chars: int = 18000) -> str:
    """Deterministically assemble a realistic multi-file codebase snapshot from repo sources."""
    parts: list[str] = []
    total = 0
    for path in DEFAULT_CODE_FILES:
        if path.is_file():
            txt = path.read_text(encoding="utf-8", errors="replace")
            header = f"\n// === FILE: {path.relative_to(REPO_ROOT)} ===\n"
            remain = max_chars - total - len(header)
            if remain <= 256:
                break
            chunk = txt[:remain]
            parts.append(header + chunk + "\n")
            total += len(header) + len(chunk) + 1
    if not parts:
        parts.append(EMBEDDED_FALLBACK_CODE)
    return "".join(parts)


def build_c1_tasks(salt: str, repo_snapshot: str) -> list[dict[str, Any]]:
    """Build deterministic C=1 multi-turn coding + tool-call + prose contrast suite."""
    short_snap = repo_snapshot[:11000]
    return [
        {
            "id": "c1_turn1_refactor",
            "category": "code_refactor",
            "turns": [
                (
                    f"// Benchmark session salt: {salt} (C1-refactor)\n"
                    f"{short_snap}\n"
                    "Task: Rewrite the `MatchResult`, `Stats`, and `read_window` sections from `sam_cross_session.h` "
                    "above verbatim, adding a `uint32_t streak_hits = 0;` field to `MatchResult` and a brief "
                    "bounds-check comment in `read_window`. Output clean C++20 code only."
                ),
                (
                    "Now emit a concise follow-up C++20 unit test function `test_match_result_streak()` that "
                    "constructs `CrossSessionSAM`, appends a 32-token coding sequence twice, calls `match(...)` "
                    "and `read_window(...)`, and verifies all fields verbatim."
                ),
            ],
        },
        {
            "id": "c1_toolcall_json",
            "category": "code_json_tool",
            "turns": [
                (
                    f"// Benchmark session salt: {salt} (C1-toolcall)\n"
                    f"{short_snap[:7500]}\n"
                    "Generate a strictly formatted JSON array of 4 structured code-edit tool calls "
                    "(`{\"tool\":\"edit_file\",\"path\":...,\"symbol\":...,\"old_snippet\":...,\"new_snippet\":...,\"rationale\":...}`) "
                    "referencing exact function names and verbatim code snippets from the header above."
                ),
            ],
        },
        {
            "id": "c1_prose_contrast",
            "category": "prose",
            "turns": [
                (
                    f"[Session {salt}] Without writing any code blocks, explain in clear prose how bounded-memory "
                    "two-bank suffix automata trade off ring rollover latency, hash table load factor, and cross-session "
                    "recency on tensor-parallel inference clusters."
                ),
            ],
        },
    ]


def build_c8_waves(salt: str, repo_snapshot: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build two waves of 8 concurrent coding agents sharing a repo snapshot (Wave 1 + Wave 2 cross-session)."""
    shared_snap = repo_snapshot[:14000]
    wave1_prompts = [
        (
            "agent0_rewrite_match",
            "Emit a verbatim refactored version of `CrossSessionSAM::match` and `read_window` adding an inline "
            "`int min_avail = 1` parameter while keeping all existing logic and comments intact.",
        ),
        (
            "agent1_rewrite_extend",
            "Emit a verbatim refactored version of `CrossSessionSAM::Bank::extend` and `clone_state` with "
            "explicit overflow counters and identical GSAM transition semantics.",
        ),
        (
            "agent2_json_edits",
            "Emit a structured JSON object with 5 edit patches (`file`, `function`, `before`, `after`) quoting "
            "exact snippets from `sam_cross_session.h` and `patch_ds41f_sam.py`.",
        ),
        (
            "agent3_cpp_tests",
            "Write a deterministic C++20 test harness verifying `CrossSessionSAM::append_stream_tokens`, "
            "`append_prompt_dedup`, `match_qualified`, and 4-rank `state_hash()` lockstep agreement.",
        ),
        (
            "agent4_py_patcher",
            "Rewrite `patch_file` and `main` from `patch_ds41f_sam.py` verbatim, adding a `--json-report` flag "
            "that prints per-file anchor counts as JSON.",
        ),
        (
            "agent5_bench_parser",
            "Write a Python module reusing the exact `RE_SESSION` and `RE_DRAFTS` regexes from `bench_code_e2e.py` "
            "plus a streaming SSE parser that computes TTFT, decode tok/s, and SHA-256 digest.",
        ),
        (
            "agent6_cuda_wrapper",
            "Write a clean CUDA/C++20 header defining `CopyWin`, `SpecState`, and a device inline helper "
            "`copy_covers_next(...)` that checks bonus token agreement and remaining continuation length.",
        ),
        (
            "agent7_spec_review",
            "Quote the exact `Stats`, `MatchResult`, and `Bank::State` structs from `sam_cross_session.h` verbatim "
            "and write a concise memory-layout table showing bytes per state and per edge at 256K capacity.",
        ),
    ]

    wave1: list[dict[str, Any]] = []
    for idx, (aid, task) in enumerate(wave1_prompts):
        # Unique salt line per agent at top prevents trivial prefix-KV sharing while keeping the 14KB repo
        # body verbatim — directly testing SAM v2 prompt dedup + cross-session live reuse!
        prompt = (
            f"// Agent={aid} idx={idx} wave=1 salt={salt}\n"
            f"{shared_snap}\n"
            f"// === TASK ({aid}) ===\n{task}\n"
        )
        wave1.append({"id": f"w1_{aid}", "agent_idx": idx, "category": "c8_wave1", "prompt": prompt})

    wave2: list[dict[str, Any]] = []
    for idx, (aid, task) in enumerate(wave1_prompts):
        # Wave 2 rotates tasks across agents with a fresh wave2 salt to test cross-session SAM v2 hit rate!
        peer_aid, peer_task = wave1_prompts[(idx + 3) % len(wave1_prompts)]
        prompt = (
            f"// Agent={aid} idx={idx} wave=2 peer={peer_aid} salt={salt}_w2\n"
            f"{shared_snap}\n"
            f"// === FOLLOW-UP CROSS-SESSION TASK ===\n"
            f"Produce a clean, verified implementation addressing this peer review item:\n{peer_task}\n"
        )
        wave2.append({"id": f"w2_{aid}", "agent_idx": idx, "category": "c8_wave2", "prompt": prompt})

    return wave1, wave2


def stream_chat_request(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    api_key: str = "",
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Execute one streaming chat completion request and collect exact timing, tokens, and SHA-256."""
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers)

    t0 = time.perf_counter()
    ttft_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    stream_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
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
                if (c or r) and ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                    stream_chunks += 1
                if r:
                    reasoning_parts.append(r)
                    stream_chunks += 1

    total_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = total_s
    decode_s = max(1e-6, total_s - ttft_s)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    full_text = reasoning + "\n<<<CONTENT>>>\n" + content if reasoning else content
    comp_toks = int(usage.get("completion_tokens") or max(1, stream_chunks))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    decode_tps = (max(0, comp_toks - 1) / decode_s) if comp_toks > 1 else (comp_toks / max(1e-6, total_s))
    e2e_tps = comp_toks / max(1e-6, total_s)

    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": round(ttft_s * 1e3, 2),
        "decode_ms": round(decode_s * 1e3, 2),
        "total_ms": round(total_s * 1e3, 2),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "assistant_content": content,
    }


def parse_rank0_log_slice(log_path: Path | None, byte_offset: int) -> dict[str, Any]:
    """Parse rank.0.log lines written since byte_offset for draft/copy/SAM telemetry."""
    if not log_path or not log_path.is_file():
        return {}
    with log_path.open("rb") as f:
        f.seek(byte_offset)
        chunk = f.read().decode("utf-8", errors="replace")

    draft_acc: list[float] = []
    draft_ver: list[float] = []
    copy_steps = 0
    copy_whole = 0
    copy_drafts = 0
    copy_acc = 0
    sam_steps = 0
    sam_acc = 0
    sessions = 0

    for line in chunk.splitlines():
        if RE_SESSION.search(line):
            sessions += 1
        elif m := RE_DRAFTS.search(line):
            draft_ver.append(float(m.group(3)))
            draft_acc.append(float(m.group(4)))
        elif m := RE_COPY_SOLO.search(line):
            copy_steps += int(m.group(2))
            copy_whole += int(m.group(3))
            copy_drafts += int(m.group(4))
            copy_acc += int(m.group(5))
            if m.group(6) is not None:
                sam_steps += int(m.group(6))
                sam_acc += int(m.group(7))
        elif m := RE_COPY_BATCH.search(line):
            copy_steps += int(m.group(2))
            copy_whole += int(m.group(3))
            copy_drafts += int(m.group(4))
            copy_acc += int(m.group(5))
            if m.group(6) is not None:
                sam_steps += int(m.group(6))
                sam_acc += int(m.group(7))

    return {
        "sessions_logged": sessions,
        "mean_drafts_verified": round(statistics.mean(draft_ver), 3) if draft_ver else None,
        "mean_drafts_accepted": round(statistics.mean(draft_acc), 3) if draft_acc else None,
        "copy_steps": copy_steps,
        "copy_whole": copy_whole,
        "copy_drafts": copy_drafts,
        "copy_acc": copy_acc,
        "sam_steps": sam_steps,
        "sam_acc": sam_acc,
    }


def run_c1_suite(
    url: str,
    model: str,
    salt: str,
    repo_snapshot: str,
    max_tokens: int,
    api_key: str,
    rank0_log: Path | None,
) -> dict[str, Any]:
    tasks = build_c1_tasks(salt, repo_snapshot)
    log_off = rank0_log.stat().st_size if (rank0_log and rank0_log.is_file()) else 0
    records: list[dict[str, Any]] = []

    for task in tasks:
        messages: list[dict[str, str]] = []
        for t_idx, user_prompt in enumerate(task["turns"]):
            messages.append({"role": "user", "content": user_prompt})
            res = stream_chat_request(url, model, messages, max_tokens=max_tokens, api_key=api_key)
            assistant_reply = res.pop("assistant_content")
            messages.append({"role": "assistant", "content": assistant_reply})
            rec = {
                "id": f"{task['id']}_t{t_idx + 1}",
                "category": task["category"],
                **res,
            }
            records.append(rec)
            print(
                f"  [C=1] {rec['id']:26s} | {rec['completion_tokens']:4d} tok | "
                f"TTFT {rec['ttft_ms']:7.1f} ms | dec {rec['decode_tps']:6.2f} tok/s | sha={rec['sha256']}"
            )

    code_tps = [r["decode_tps"] for r in records if r["category"] != "prose"]
    prose_tps = [r["decode_tps"] for r in records if r["category"] == "prose"]
    all_tps = [r["decode_tps"] for r in records]
    return {
        "records": records,
        "summary": {
            "mean_decode_tps": round(statistics.mean(all_tps), 2) if all_tps else 0.0,
            "code_mean_decode_tps": round(statistics.mean(code_tps), 2) if code_tps else 0.0,
            "prose_mean_decode_tps": round(statistics.mean(prose_tps), 2) if prose_tps else 0.0,
            "mean_ttft_ms": round(statistics.mean([r["ttft_ms"] for r in records]), 2) if records else 0.0,
            "total_completion_tokens": sum(r["completion_tokens"] for r in records),
        },
        "engine_log": parse_rank0_log_slice(rank0_log, log_off),
    }


def run_c8_wave(
    wave_name: str,
    wave_items: list[dict[str, Any]],
    url: str,
    model: str,
    max_tokens: int,
    api_key: str,
    rank0_log: Path | None,
) -> dict[str, Any]:
    log_off = rank0_log.stat().st_size if (rank0_log and rank0_log.is_file()) else 0
    t_wall0 = time.perf_counter()

    def worker(item: dict[str, Any]) -> dict[str, Any]:
        res = stream_chat_request(
            url,
            model,
            [{"role": "user", "content": item["prompt"]}],
            max_tokens=max_tokens,
            api_key=api_key,
        )
        res.pop("assistant_content", None)
        return {"id": item["id"], "category": item["category"], **res}

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave_items)) as ex:
        futs = [ex.submit(worker, it) for it in wave_items]
        records = [f.result() for f in futs]

    wall_s = max(1e-6, time.perf_counter() - t_wall0)
    tot_toks = sum(r["completion_tokens"] for r in records)
    ttfts = sorted(r["ttft_ms"] for r in records)
    dec_tps_list = [r["decode_tps"] for r in records]
    agg_tps = tot_toks / wall_s
    p95_idx = min(len(ttfts) - 1, int(len(ttfts) * 0.95))

    summary = {
        "concurrency": len(wave_items),
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_toks,
        "agg_e2e_tps": round(agg_tps, 2),
        "mean_stream_decode_tps": round(statistics.mean(dec_tps_list), 2) if dec_tps_list else 0.0,
        "p50_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "p95_ttft_ms": round(ttfts[p95_idx], 2) if ttfts else 0.0,
    }
    print(
        f"  [C=8 {wave_name}] wall={summary['wall_s']:.2f}s | tot={tot_toks} tok | "
        f"agg={summary['agg_e2e_tps']:.2f} tok/s | stream_dec={summary['mean_stream_decode_tps']:.2f} tok/s | "
        f"p50_TTFT={summary['p50_ttft_ms']:.1f}ms"
    )
    return {
        "records": records,
        "summary": summary,
        "engine_log": parse_rank0_log_slice(rank0_log, log_off),
    }


def compare_results(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    """Compare candidate benchmark JSON against baseline JSON (speedup + exact SHA-256 parity)."""
    report: dict[str, Any] = {"sections": {}, "parity": {"checked": 0, "matched": 0, "mismatches": []}}

    def index_records(d: dict[str, Any]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if "c1" in d:
            for r in d["c1"].get("records", []):
                out[r["id"]] = r
        if "c8" in d:
            for wk in ("wave1", "wave2"):
                for r in d["c8"].get(wk, {}).get("records", []):
                    out[r["id"]] = r
        return out

    b_recs = index_records(base)
    c_recs = index_records(cand)
    for rid, br in b_recs.items():
        if rid in c_recs:
            report["parity"]["checked"] += 1
            if br["sha256"] == c_recs[rid]["sha256"]:
                report["parity"]["matched"] += 1
            else:
                report["parity"]["mismatches"].append(
                    {"id": rid, "base_sha": br["sha256"], "cand_sha": c_recs[rid]["sha256"]}
                )

    if "c1" in base and "c1" in cand:
        b_c1 = base["c1"]["summary"]
        c_c1 = cand["c1"]["summary"]
        report["sections"]["c1_code_decode_tps"] = {
            "base": b_c1["code_mean_decode_tps"],
            "cand": c_c1["code_mean_decode_tps"],
            "delta_pct": round(100.0 * (c_c1["code_mean_decode_tps"] / max(1e-6, b_c1["code_mean_decode_tps"]) - 1.0), 2),
        }
        report["sections"]["c1_prose_decode_tps"] = {
            "base": b_c1["prose_mean_decode_tps"],
            "cand": c_c1["prose_mean_decode_tps"],
            "delta_pct": round(100.0 * (c_c1["prose_mean_decode_tps"] / max(1e-6, b_c1["prose_mean_decode_tps"]) - 1.0), 2),
        }

    if "c8" in base and "c8" in cand:
        for wk in ("wave1", "wave2"):
            if wk in base["c8"] and wk in cand["c8"]:
                bw = base["c8"][wk]["summary"]
                cw = cand["c8"][wk]["summary"]
                report["sections"][f"c8_{wk}_agg_e2e_tps"] = {
                    "base": bw["agg_e2e_tps"],
                    "cand": cw["agg_e2e_tps"],
                    "delta_pct": round(100.0 * (cw["agg_e2e_tps"] / max(1e-6, bw["agg_e2e_tps"]) - 1.0), 2),
                }
                report["sections"][f"c8_{wk}_stream_decode_tps"] = {
                    "base": bw["mean_stream_decode_tps"],
                    "cand": cw["mean_stream_decode_tps"],
                    "delta_pct": round(100.0 * (cw["mean_stream_decode_tps"] / max(1e-6, bw["mean_stream_decode_tps"]) - 1.0), 2),
                }
    return report


def run_self_test() -> None:
    """Offline unit tests: prompt determinism, salt isolation, mock SSE server for C=1 & C=8, log parser & A/B compare."""
    print("[SELF-TEST] Verifying bench_coding_c1_c8.py ...")
    snap = load_repo_snapshot()
    assert len(snap) >= 500, f"snapshot too short: {len(snap)}"

    c1_a = build_c1_tasks("salt_alpha", snap)
    c1_b = build_c1_tasks("salt_beta", snap)
    assert len(c1_a) == 3 and len(c1_a[0]["turns"]) == 2
    assert c1_a[0]["turns"][0] != c1_b[0]["turns"][0], "salt must isolate C=1 prompts"

    w1_a, w2_a = build_c8_waves("salt_alpha", snap)
    assert len(w1_a) == 8 and len(w2_a) == 8
    assert len({x["prompt"] for x in w1_a}) == 8, "all 8 Wave 1 prompts must be distinct"
    assert len({x["prompt"] for x in w2_a}) == 8, "all 8 Wave 2 prompts must be distinct"

    # Test rank.0.log parser with synthetic SAM v2 + copy + draft lines
    import tempfile

    with tempfile.NamedTemporaryFile("w+", delete=False) as tf:
        tf.write(
            "serve: req 101 session s0: prompt 4096, reused 0 (0%), prefill 120.5 ms (33991.7 tok/s), 256 tokens in 1400.0 ms (182.9 tok/s)\n"
            "serve: req 101 drafts: 52 verify steps, 5.80 drafts verified and 4.10 accepted per step\n"
            "copy: one request: 256 tokens, 6 copy steps (4 whole), 120 drafts, 98 accepted, 1 switches, 8 batch steps; "
            "first copy mode at token 32 (source 2, 16 matched), prompt 4096; sam: 6 steps, 98 acc, tot 12000 tok, rot 0, hash 0123456789abcdef\n"
            "copy: entry 0 of 8 (slot 0): 192 tokens, 4 copy steps (3 whole), 80 drafts, 72 accepted; sam: 4 steps, 72 acc, hash 0123456789abcdef\n"
        )
        tf_path = Path(tf.name)
    parsed = parse_rank0_log_slice(tf_path, 0)
    tf_path.unlink(missing_ok=True)
    assert parsed["sessions_logged"] == 1
    assert parsed["mean_drafts_accepted"] == 4.1
    assert parsed["copy_steps"] == 10 and parsed["copy_acc"] == 170
    assert parsed["sam_steps"] == 10 and parsed["sam_acc"] == 170

    # Spin up local threaded mock OpenAI SSE server and execute FULL C=1 + C=8 benchmark end-to-end!
    class MockSSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = body.get("messages") or []
            digest = hashlib.sha256(msgs[-1]["content"].encode("utf-8")).hexdigest()[:8]
            tokens = [f"tok_{digest}_{i} " for i in range(12)]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for idx, tok in enumerate(tokens):
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if idx == 0:
                    time.sleep(0.002)
            usage_chunk = {
                "choices": [],
                "usage": {"prompt_tokens": 256, "completion_tokens": len(tokens)},
            }
            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ThreadedTCPServer(("127.0.0.1", 0), MockSSEHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        mock_url = f"http://127.0.0.1:{port}/v1/chat/completions"
        res_a = {
            "c1": run_c1_suite(mock_url, "mock", "unit_salt", snap, 32, "", None),
            "c8": {
                "wave1": run_c8_wave("wave1", w1_a, mock_url, "mock", 32, "", None),
                "wave2": run_c8_wave("wave2", w2_a, mock_url, "mock", 32, "", None),
            },
        }
        res_b = {
            "c1": run_c1_suite(mock_url, "mock", "unit_salt", snap, 32, "", None),
            "c8": {
                "wave1": run_c8_wave("wave1", w1_a, mock_url, "mock", 32, "", None),
                "wave2": run_c8_wave("wave2", w2_a, mock_url, "mock", 32, "", None),
            },
        }
        cmp_rep = compare_results(res_a, res_b)
        assert cmp_rep["parity"]["checked"] == 20, f"expected 20 parity checks, got {cmp_rep['parity']}"
        assert cmp_rep["parity"]["matched"] == 20, f"expected 20/20 exact SHA matches, got {cmp_rep['parity']}"
        assert not cmp_rep["parity"]["mismatches"]
    finally:
        srv.shutdown()
        srv.server_close()

    print("[SELF-TEST] PASS (prompts, salt isolation, rank0 log parser, C=1 multi-turn, C=8 2-wave SSE, 20/20 SHA parity)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8899/v1/chat/completions", help="Chat completions endpoint URL")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1214", help="Model name")
    ap.add_argument("--api-key", default="", help="Optional Bearer API key")
    ap.add_argument("--mode", choices=("c1", "c8", "both"), default="both", help="Benchmark mode")
    ap.add_argument("--salt", default="", help="Deterministic salt (auto-generated if empty)")
    ap.add_argument("--max-tokens", type=int, default=384, help="Max completion tokens per turn")
    ap.add_argument("--rank0-log", default="", help="Optional path to rank.0.log for draft/copy/SAM parsing")
    ap.add_argument("--out", default="", help="Write JSON results to this file")
    ap.add_argument("--compare-baseline", default="", help="Optional baseline JSON to compare A/B delta & SHA parity")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    salt = args.salt or f"coding_{int(time.time())}"
    rank0_log = Path(args.rank0_log) if args.rank0_log else None
    repo_snapshot = load_repo_snapshot()
    result: dict[str, Any] = {
        "meta": {
            "url": args.url,
            "model": args.model,
            "mode": args.mode,
            "salt": salt,
            "max_tokens": args.max_tokens,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    }

    print(f"=== Multi-Session Coding Bench (mode={args.mode}, salt={salt}, max_tokens={args.max_tokens}) ===")
    if args.mode in ("c1", "both"):
        result["c1"] = run_c1_suite(args.url, args.model, salt, repo_snapshot, args.max_tokens, args.api_key, rank0_log)
    if args.mode in ("c8", "both"):
        w1, w2 = build_c8_waves(salt, repo_snapshot)
        result["c8"] = {
            "wave1": run_c8_wave("wave1", w1, args.url, args.model, args.max_tokens, args.api_key, rank0_log),
            "wave2": run_c8_wave("wave2", w2, args.url, args.model, args.max_tokens, args.api_key, rank0_log),
        }

    if args.compare_baseline:
        base = json.loads(Path(args.compare_baseline).read_text())
        cmp_rep = compare_results(base, result)
        result["ab_comparison"] = cmp_rep
        print("\n=== A/B Comparison vs Baseline ===")
        for k, v in cmp_rep["sections"].items():
            print(f"  {k:28s}: {v['base']:7.2f} -> {v['cand']:7.2f} ({v['delta_pct']:+.2f}%)")
        p = cmp_rep["parity"]
        print(f"  Exact SHA-256 parity: {p['matched']}/{p['checked']} matched (mismatches={len(p['mismatches'])})")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2))
        print(f"\nSaved results -> {out_p}")


if __name__ == "__main__":
    main()
