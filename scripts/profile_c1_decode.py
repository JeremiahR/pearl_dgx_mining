#!/usr/bin/env python3
"""C=1 (& C=N) Decode Step Micro-Profiler for dsgb10 / DeepSeek-V4.1-Flash-1214.

Parses rank.0.log (from `dsgb10_rank` / `service.sh` / `run4.sh`) to break down:
  1. C=1 decode step latency: wall ms/step vs GPU ms/step, host/launch gap (us), tok/step, tok/s.
  2. `GPU ms by rows`: per-row-count GPU ms, average ms/row, marginal d(ms)/dR, linear fit T(R) = T0 + slope*(R-1).
  3. Draft verification & acceptance histogram (`steps verifying 0..5` + `6..7`), acceptance rate, gate range.
  4. Turn / TTFT-to-decode-1 breakdown: `state ops` (host & GPU), `layers 0-19`, `replay`, `head`,
     `draft windows`, `rows`, `first token to decode`, `first decode step`.
  5. Copy / Cross-Session SAM summary (`DSGB10_COPY_LOG=1`, `DSGB10_COPY_SAM=1`): copy steps, whole-accept %,
     source breakdown (`prompt`, `pred`, `sam`), switches, and accepted tokens.
  6. Optional `GAP_TRACE` host/Engram-wait microsecond breakdown and `serve: batch of N` summary.
  7. Optional `--nvtx-cmd` / `--bench-cmd` generator (and explicit `--exec` runner) for short NVTX / bench_step runs.

Usage:
  python3 scripts/profile_c1_decode.py /path/to/rank.0.log [--c1-only] [--last N] [--req ID] [--json out.json]
  python3 scripts/profile_c1_decode.py --nvtx-cmd [--ds41f-dir ~/code/fp8dgx4/ds41f-engine]
  python3 scripts/profile_c1_decode.py --bench-cmd [--ds41f-dir ~/code/fp8dgx4/ds41f-engine]
  python3 scripts/profile_c1_decode.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# ---- Exact regexes matching engine/server/serve.cpp, cmd.cpp, main.cpp ----

RE_DRAFTS = re.compile(
    r"serve: req (\d+) drafts: (\d+) verify steps, ([\d.]+) drafts verified and ([\d.]+) accepted per step, "
    r"steps verifying 0\.\.5: (\d+) (\d+) (\d+) (\d+) (\d+) (\d+);(?:\s*6\.\.7: (\d+) (\d+);)?\s*"
    r"gate ([\d.]+) \(([\d.]+)-([\d.]+)\);\s*GPU ms by rows:(.*)$"
)

RE_SESSION = re.compile(
    r"serve: req (\d+) session ([0-9a-fA-F]+): prompt (\d+), reused (\d+) \((\w+)\), "
    r"prefill ([\d.]+) ms \(([\d.]+) tok/s\), (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\), (\w+);"
    r"(?:.*?; (\d+) slices, paused ([\d.]+) s, resumes ([\d.]+) ms, (\d+) tokens in batches)?"
)

RE_TURN = re.compile(
    r"serve: req (\d+) turn: state ops ([\d.]+) ms \(GPU ([\d.]+)\), (\d+) chunks: "
    r"layers 0-19 ([\d.]+) ms, replay ([\d.]+) ms, head ([\d.]+) ms, draft windows ([\d.]+) ms, "
    r"rows ([\d.]+) ms; first token to decode ([\d.]+) ms, first decode step ([-\d.]+) ms"
)

RE_BATCH = re.compile(
    r"serve: batch of (\d+): (\d+) steps in ([\d.]+) ms, ([\d.]+) ms a step \(median\); "
    r"req, tokens, end: ([^;]+?)"
    r"(?:; drafts: ([\d.]+) tokens and ([\d.]+) rows per step, (\d+) of (\d+) drafts accepted; GPU ms by rows:(.*))?$"
)

RE_COPY_SOLO = re.compile(
    r"copy: one request: (\d+) tokens, (\d+) copy steps \((\d+) whole\), (\d+) drafts, (\d+) accepted, "
    r"(\d+) switches, (\d+) batch steps; first copy mode at token (-?\d+) \(source (-?\d+), (\d+) matched\), "
    r"prompt (\d+)(?:; sam: (\d+) steps, (\d+) acc, tot (\d+) tok, rot (\d+), hash ([0-9a-fA-F]+))?"
)

RE_COPY_ENTRY = re.compile(
    r"copy: entry (\d+) of (\d+) \(slot (\d+)\): (\d+) tokens, (\d+) copy steps \((\d+) whole\), "
    r"(\d+) drafts, (\d+) accepted(?:; sam: (\d+) steps, (\d+) acc, hash ([0-9a-fA-F]+))?"
)

RE_GAP = re.compile(
    r"GAP_TRACE sid=(\d+) psid=(\d+) mid=(\d+) pmid=(\d+) t=([\d.]+) i=(\d+) S=(\d+) n=(\d+) "
    r"R=(\d+) prevR=(\d+) prevGpu=([-\d.]+) dt=([-\d.]+) late=([-\d.]+) host=([-\d.]+) emit=(\d+) sing=(\d+)"
)

RE_STANDALONE_GPU = re.compile(r"spec step GPU ms by rows:(.*)$")
RE_GPU_PAIR = re.compile(r"(\d+):\s*([\d.]+)\s*\((\d+)\)")


def parse_gpu_rows(s: str | None) -> dict[int, tuple[float, int]]:
    out: dict[int, tuple[float, int]] = {}
    if not s:
        return out
    for m in RE_GPU_PAIR.finditer(s):
        r = int(m.group(1))
        avg_ms = float(m.group(2))
        cnt = int(m.group(3))
        if cnt > 0:
            prev_ms, prev_n = out.get(r, (0.0, 0))
            tot_n = prev_n + cnt
            out[r] = ((prev_ms * prev_n + avg_ms * cnt) / tot_n, tot_n)
    return out


@dataclass
class ReqRecord:
    req_id: int
    session: str = ""
    prompt: int = 0
    reused: int = 0
    how: str = ""
    prefill_ms: float = 0.0
    prefill_tps: float = 0.0
    out_tok: int = 0
    dec_ms: float = 0.0
    dec_tps: float = 0.0
    why: str = ""
    slices: int = 1
    paused_s: float = 0.0
    resumes_ms: float = 0.0
    batched_tok: int = 0
    has_session: bool = False

    # Drafts
    vsteps: int = 0
    ver_per_step: float = 0.0
    acc_per_step: float = 0.0
    hist: list[int] = field(default_factory=lambda: [0] * 8)
    gate_mean: float = 0.0
    gate_min: float = 0.0
    gate_max: float = 0.0
    gpu_by_rows: dict[int, tuple[float, int]] = field(default_factory=dict)
    has_drafts: bool = False

    # Turn breakdown
    state_ops_ms: float = 0.0
    state_ops_gpu_ms: float = 0.0
    chunks: int = 0
    layers_0_19_ms: float = 0.0
    replay_ms: float = 0.0
    head_ms: float = 0.0
    draft_windows_ms: float = 0.0
    rows_ms: float = 0.0
    first_tok_to_decode_ms: float = 0.0
    first_decode_step_ms: float = -1.0
    has_turn: bool = False


@dataclass
class BatchRecord:
    batch_size: int
    steps: int
    dt_ms: float
    med_step_ms: float
    tok_per_step: float = 0.0
    rows_per_step: float = 0.0
    acc: int = 0
    ver: int = 0
    gpu_by_rows: dict[int, tuple[float, int]] = field(default_factory=dict)


@dataclass
class CopyRecord:
    kind: str  # "solo" or "entry"
    tokens: int
    copy_steps: int
    whole: int
    drafts: int
    accepted: int
    switches: int = 0
    batch_steps: int = 0
    at0: int = -1
    src0: int = -1  # 0=prompt, 1=pred, 2=sam
    mlen0: int = 0
    prompt: int = 0
    sam_steps: int = 0
    sam_acc: int = 0
    sam_hash: str = ""


@dataclass
class GapRecord:
    S: int
    R: int
    prev_R: int
    prev_gpu_ms: float
    dt_ms: float
    late_ms: float
    host_ms: float
    emit: int


@dataclass
class ParsedLog:
    reqs: dict[int, ReqRecord] = field(default_factory=dict)
    req_order: list[int] = field(default_factory=list)
    batches: list[BatchRecord] = field(default_factory=list)
    copies: list[CopyRecord] = field(default_factory=list)
    gaps: list[GapRecord] = field(default_factory=list)
    standalone_gpu: dict[int, tuple[float, int]] = field(default_factory=dict)


def parse_lines(lines: list[str]) -> ParsedLog:
    p = ParsedLog()

    def get_req(rid: int) -> ReqRecord:
        if rid not in p.reqs:
            p.reqs[rid] = ReqRecord(req_id=rid)
            p.req_order.append(rid)
        return p.reqs[rid]

    for raw in lines:
        line = raw.rstrip("\r\n")
        if "serve: req " in line:
            m = RE_DRAFTS.search(line)
            if m:
                r = get_req(int(m.group(1)))
                r.has_drafts = True
                r.vsteps = int(m.group(2))
                r.ver_per_step = float(m.group(3))
                r.acc_per_step = float(m.group(4))
                for k in range(6):
                    r.hist[k] = int(m.group(5 + k))
                if m.group(11) is not None:
                    r.hist[6] = int(m.group(11))
                    r.hist[7] = int(m.group(12))
                r.gate_mean = float(m.group(13))
                r.gate_min = float(m.group(14))
                r.gate_max = float(m.group(15))
                r.gpu_by_rows = parse_gpu_rows(m.group(16))
                continue

            m = RE_SESSION.search(line)
            if m:
                r = get_req(int(m.group(1)))
                r.has_session = True
                r.session = m.group(2)
                r.prompt = int(m.group(3))
                r.reused = int(m.group(4))
                r.how = m.group(5)
                r.prefill_ms = float(m.group(6))
                r.prefill_tps = float(m.group(7))
                r.out_tok = int(m.group(8))
                r.dec_ms = float(m.group(9))
                r.dec_tps = float(m.group(10))
                r.why = m.group(11)
                if m.group(12) is not None:
                    r.slices = int(m.group(12))
                    r.paused_s = float(m.group(13))
                    r.resumes_ms = float(m.group(14))
                    r.batched_tok = int(m.group(15))
                continue

            m = RE_TURN.search(line)
            if m:
                r = get_req(int(m.group(1)))
                r.has_turn = True
                r.state_ops_ms = float(m.group(2))
                r.state_ops_gpu_ms = float(m.group(3))
                r.chunks = int(m.group(4))
                r.layers_0_19_ms = float(m.group(5))
                r.replay_ms = float(m.group(6))
                r.head_ms = float(m.group(7))
                r.draft_windows_ms = float(m.group(8))
                r.rows_ms = float(m.group(9))
                r.first_tok_to_decode_ms = float(m.group(10))
                r.first_decode_step_ms = float(m.group(11))
                continue

        if "serve: batch of " in line:
            m = RE_BATCH.search(line)
            if m:
                b = BatchRecord(
                    batch_size=int(m.group(1)),
                    steps=int(m.group(2)),
                    dt_ms=float(m.group(3)),
                    med_step_ms=float(m.group(4)),
                )
                if m.group(6) is not None:
                    b.tok_per_step = float(m.group(6))
                    b.rows_per_step = float(m.group(7))
                    b.acc = int(m.group(8))
                    b.ver = int(m.group(9))
                    b.gpu_by_rows = parse_gpu_rows(m.group(10))
                p.batches.append(b)
                continue

        if "copy: " in line:
            m = RE_COPY_SOLO.search(line)
            if m:
                p.copies.append(
                    CopyRecord(
                        kind="solo",
                        tokens=int(m.group(1)),
                        copy_steps=int(m.group(2)),
                        whole=int(m.group(3)),
                        drafts=int(m.group(4)),
                        accepted=int(m.group(5)),
                        switches=int(m.group(6)),
                        batch_steps=int(m.group(7)),
                        at0=int(m.group(8)),
                        src0=int(m.group(9)),
                        mlen0=int(m.group(10)),
                        prompt=int(m.group(11)),
                        sam_steps=int(m.group(12)) if m.group(12) else 0,
                        sam_acc=int(m.group(13)) if m.group(13) else 0,
                        sam_hash=m.group(16) or "",
                    )
                )
                continue
            m = RE_COPY_ENTRY.search(line)
            if m:
                p.copies.append(
                    CopyRecord(
                        kind="entry",
                        tokens=int(m.group(4)),
                        copy_steps=int(m.group(5)),
                        whole=int(m.group(6)),
                        drafts=int(m.group(7)),
                        accepted=int(m.group(8)),
                        sam_steps=int(m.group(9)) if m.group(9) else 0,
                        sam_acc=int(m.group(10)) if m.group(10) else 0,
                        sam_hash=m.group(11) or "",
                    )
                )
                continue

        if "GAP_TRACE " in line:
            m = RE_GAP.search(line)
            if m:
                p.gaps.append(
                    GapRecord(
                        S=int(m.group(7)),
                        R=int(m.group(9)),
                        prev_R=int(m.group(10)),
                        prev_gpu_ms=float(m.group(11)),
                        dt_ms=float(m.group(12)),
                        late_ms=float(m.group(13)),
                        host_ms=float(m.group(14)),
                        emit=int(m.group(15)),
                    )
                )
                continue

        if "spec step GPU ms by rows:" in line:
            m = RE_STANDALONE_GPU.search(line)
            if m:
                for r, (ms, cnt) in parse_gpu_rows(m.group(1)).items():
                    pm, pn = p.standalone_gpu.get(r, (0.0, 0))
                    p.standalone_gpu[r] = ((pm * pn + ms * cnt) / (pn + cnt), pn + cnt)

    return p


def percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(pct * len(s))) - 1))
    return s[idx]


def linear_fit_ms_per_row(gpu_rows: dict[int, tuple[float, int]], max_r: int = 8) -> tuple[float, float] | None:
    """Weighted OLS fit T(R) = T1 + slope * (R - 1) over decode rows 1..max_r."""
    pts = [(float(r - 1), ms, float(cnt)) for r, (ms, cnt) in sorted(gpu_rows.items()) if 1 <= r <= max_r and cnt > 0]
    if len(pts) < 2:
        return None
    wsum = sum(w for _, _, w in pts)
    mx = sum(x * w for x, _, w in pts) / wsum
    my = sum(y * w for _, y, w in pts) / wsum
    num = sum(w * (x - mx) * (y - my) for x, y, w in pts)
    den = sum(w * (x - mx) ** 2 for x, _, w in pts)
    if den <= 1e-12:
        return None
    slope = num / den
    t1 = my - slope * mx
    return (t1, slope)


def build_summary(p: ParsedLog, c1_only: bool, last_n: int | None, req_id: int | None) -> dict[str, Any]:
    rids = list(p.req_order)
    if req_id is not None:
        rids = [rid for rid in rids if rid == req_id]
    reqs = [p.reqs[rid] for rid in rids]
    if c1_only:
        reqs = [r for r in reqs if (not r.has_session) or r.batched_tok == 0]
    if last_n is not None and last_n > 0:
        reqs = reqs[-last_n:]

    # Aggregate GPU ms by rows
    gpu_sum: dict[int, float] = defaultdict(float)
    gpu_cnt: dict[int, int] = defaultdict(int)
    for r in reqs:
        for rows, (ms, cnt) in r.gpu_by_rows.items():
            gpu_sum[rows] += ms * cnt
            gpu_cnt[rows] += cnt
    if not gpu_cnt and p.standalone_gpu:
        for rows, (ms, cnt) in p.standalone_gpu.items():
            gpu_sum[rows] += ms * cnt
            gpu_cnt[rows] += cnt

    gpu_rows: dict[int, tuple[float, int]] = {
        rows: (gpu_sum[rows] / gpu_cnt[rows], gpu_cnt[rows]) for rows in sorted(gpu_cnt)
    }

    # Aggregate draft histogram & verification stats
    hist = [0] * 8
    tot_vsteps = 0
    tot_ver = 0.0
    tot_acc = 0.0
    gate_means, gate_mins, gate_maxs = [], [], []
    for r in reqs:
        if r.has_drafts and r.vsteps > 0:
            tot_vsteps += r.vsteps
            tot_ver += r.ver_per_step * r.vsteps
            tot_acc += r.acc_per_step * r.vsteps
            for k in range(8):
                hist[k] += r.hist[k]
            gate_means.append(r.gate_mean)
            gate_mins.append(r.gate_min)
            gate_maxs.append(r.gate_max)

    # Session decode wall-clock vs GPU step time
    sess_reqs = [r for r in reqs if r.has_session and r.out_tok > 0 and r.dec_ms > 0]
    tot_out = sum(r.out_tok for r in sess_reqs)
    tot_dec_ms = sum(r.dec_ms for r in sess_reqs)
    weighted_gpu_ms = sum(gpu_sum.values())
    weighted_gpu_steps = sum(gpu_cnt.values())
    mean_gpu_step_ms = (weighted_gpu_ms / weighted_gpu_steps) if weighted_gpu_steps else 0.0
    # Estimate wall ms/step using vsteps (plus 1 initial step per request if vsteps present)
    solo_both = [r for r in sess_reqs if r.has_drafts and r.vsteps > 0 and r.batched_tok == 0]
    wall_ms_per_step_list = [r.dec_ms / max(1, r.vsteps) for r in solo_both]
    med_wall_step_ms = statistics.median(wall_ms_per_step_list) if wall_ms_per_step_list else 0.0
    host_gap_ms = max(0.0, med_wall_step_ms - mean_gpu_step_ms) if (med_wall_step_ms > 0 and mean_gpu_step_ms > 0) else 0.0

    # Turn / TTFT breakdown
    turn_reqs = [r for r in reqs if r.has_turn]
    turn_fields = [
        ("state_ops_ms", "state ops (host)"),
        ("state_ops_gpu_ms", "state ops (GPU)"),
        ("layers_0_19_ms", "layers 0-19"),
        ("replay_ms", "replay"),
        ("head_ms", "head"),
        ("draft_windows_ms", "draft windows"),
        ("rows_ms", "rows"),
        ("first_tok_to_decode_ms", "first tok -> dec"),
        ("first_decode_step_ms", "first decode step"),
    ]
    turn_summary = {}
    for attr, label in turn_fields:
        vals = [getattr(r, attr) for r in turn_reqs if getattr(r, attr) >= 0.0]
        if vals:
            turn_summary[attr] = {
                "label": label,
                "n": len(vals),
                "median": statistics.median(vals),
                "p90": percentile(vals, 0.90),
                "mean": statistics.mean(vals),
                "max": max(vals),
            }

    fit = linear_fit_ms_per_row(gpu_rows, max_r=8)
    return {
        "n_reqs": len(reqs),
        "n_sess_reqs": len(sess_reqs),
        "n_turn_reqs": len(turn_reqs),
        "c1_only": c1_only,
        "tot_out_tok": tot_out,
        "tot_dec_ms": tot_dec_ms,
        "agg_dec_tps": (tot_out / (tot_dec_ms / 1e3)) if tot_dec_ms > 0 else 0.0,
        "med_dec_tps": statistics.median([r.dec_tps for r in sess_reqs]) if sess_reqs else 0.0,
        "p90_dec_tps": percentile([r.dec_tps for r in sess_reqs], 0.90) if sess_reqs else 0.0,
        "tot_vsteps": tot_vsteps,
        "mean_ver_per_step": (tot_ver / tot_vsteps) if tot_vsteps else 0.0,
        "mean_acc_per_step": (tot_acc / tot_vsteps) if tot_vsteps else 0.0,
        "mean_tok_per_step": (1.0 + tot_acc / tot_vsteps) if tot_vsteps else 0.0,
        "draft_accept_rate": (tot_acc / tot_ver) if tot_ver > 0 else 0.0,
        "hist": hist,
        "gate_mean": statistics.mean(gate_means) if gate_means else 0.0,
        "gate_min": min(gate_mins) if gate_mins else 0.0,
        "gate_max": max(gate_maxs) if gate_maxs else 0.0,
        "gpu_rows": {str(k): {"ms": v[0], "steps": v[1]} for k, v in gpu_rows.items()},
        "mean_gpu_step_ms": mean_gpu_step_ms,
        "med_wall_step_ms": med_wall_step_ms,
        "est_host_gap_us": host_gap_ms * 1000.0,
        "linear_fit": {"t1_ms": fit[0], "slope_ms_per_row": fit[1]} if fit else None,
        "turn": turn_summary,
        "batches": [asdict(b) for b in p.batches],
        "copies": [asdict(c) for c in p.copies],
        "gaps_n": len(p.gaps),
    }


def print_report(summary: dict[str, Any], parsed: ParsedLog, source_label: str) -> None:
    print("=" * 88)
    print(f"dsgb10 C=1 Decode Step Micro-Profiler | Source: {source_label}")
    print("=" * 88)

    # 1. Executive summary
    scope = "C=1 solo requests only" if summary["c1_only"] else "all parsed requests"
    print(f"\n[1] Decode Throughput & Step Summary ({summary['n_reqs']} reqs, {scope})")
    print("-" * 88)
    if summary["n_sess_reqs"]:
        print(
            f"  Output tokens     : {summary['tot_out_tok']:,} tok in {summary['tot_dec_ms']:.1f} ms "
            f"(agg {summary['agg_dec_tps']:.1f} tok/s | median {summary['med_dec_tps']:.1f} | p90 {summary['p90_dec_tps']:.1f})"
        )
    if summary["tot_vsteps"]:
        print(
            f"  Verify steps      : {summary['tot_vsteps']:,} steps | "
            f"{summary['mean_tok_per_step']:.2f} tok/step (1 + {summary['mean_acc_per_step']:.2f} acc / "
            f"{summary['mean_ver_per_step']:.2f} ver = {100.0 * summary['draft_accept_rate']:.1f}% accept)"
        )
        print(
            f"  Draft gate        : mean {summary['gate_mean']:.3f} "
            f"(range {summary['gate_min']:.3f} .. {summary['gate_max']:.3f})"
        )
    if summary["mean_gpu_step_ms"] > 0:
        ms_per_tok = (
            summary["mean_gpu_step_ms"] / summary["mean_tok_per_step"]
            if summary["mean_tok_per_step"] > 0
            else 0.0
        )
        gap_str = ""
        if summary["med_wall_step_ms"] > 0:
            gap_pct = 100.0 * (summary["est_host_gap_us"] / 1000.0) / summary["med_wall_step_ms"]
            gap_str = (
                f" | wall {summary['med_wall_step_ms']:.2f} ms/step "
                f"-> host/sync gap ~{summary['est_host_gap_us']:.0f} us ({gap_pct:.1f}%)"
            )
        print(
            f"  Step latency      : GPU {summary['mean_gpu_step_ms']:.2f} ms/step "
            f"({ms_per_tok:.2f} ms/tok){gap_str}"
        )
    if summary["linear_fit"]:
        lf = summary["linear_fit"]
        print(
            f"  Linear step model : T(R) ~= {lf['t1_ms']:.2f} ms + {lf['slope_ms_per_row']:.2f} ms * (R - 1)  "
            f"[fixed floor={lf['t1_ms']:.2f} ms, marginal={lf['slope_ms_per_row']:.2f} ms/row]"
        )

    # 2. GPU ms by rows
    gpu_rows = {int(k): (v["ms"], v["steps"]) for k, v in summary["gpu_rows"].items()}
    if gpu_rows:
        print("\n[2] GPU ms by Rows & Marginal ms/row Breakdown")
        print("-" * 88)
        tot_steps = sum(cnt for _, cnt in gpu_rows.values())
        tot_gpu_ms = sum(ms * cnt for ms, cnt in gpu_rows.values())
        print(
            f"  {'Rows':>4} | {'Steps':>7} | {'Step%':>6} | {'GPU ms':>7} | {'ms/row':>7} | "
            f"{'d(ms)/dR':>9} | {'Time%':>6} | {'Steps/s':>7}"
        )
        print("  -----+---------+--------+---------+---------+-----------+--------+--------")
        prev_r: int | None = None
        prev_ms: float = 0.0
        for r in sorted(gpu_rows):
            ms, cnt = gpu_rows[r]
            step_pct = 100.0 * cnt / max(1, tot_steps)
            time_pct = 100.0 * (ms * cnt) / max(1e-9, tot_gpu_ms)
            ms_per_row = ms / r
            if prev_r is not None and r > prev_r:
                marg = f"{(ms - prev_ms) / (r - prev_r):+8.2f}"
            else:
                marg = "      --"
            sps = 1000.0 / ms if ms > 0 else 0.0
            print(
                f"  {r:4d} | {cnt:7d} | {step_pct:5.1f}% | {ms:7.2f} | {ms_per_row:7.2f} | "
                f"{marg:>9} | {time_pct:5.1f}% | {sps:7.1f}"
            )
            prev_r, prev_ms = r, ms

    # 3. Draft verification histogram
    hist = summary["hist"]
    tot_h = sum(hist)
    if tot_h > 0:
        print("\n[3] Draft Verification Histogram (Drafts Verified per Step)")
        print("-" * 88)
        max_k = 7 if (hist[6] or hist[7]) else 5
        print(f"  {'Drafts(k)':>9} | {'Rows(R)':>7} | {'Steps':>7} | {'Share%':>7} | Distribution")
        print("  ----------+---------+---------+---------+--------------------------------------")
        for k in range(max_k + 1):
            cnt = hist[k]
            pct = 100.0 * cnt / tot_h
            bar = "#" * int(round(pct / 2.5))
            print(f"  {k:9d} | {k + 1:7d} | {cnt:7d} | {pct:6.1f}% | {bar}")

    # 4. Turn / TTFT breakdown
    if summary["turn"]:
        print(f"\n[4] Turn Latency Breakdown ({summary['n_turn_reqs']} reqs: state ops, layers, replay, head, draft windows)")
        print("-" * 88)
        prefills = [r.prefill_ms for r in parsed.reqs.values() if r.has_session and r.has_turn and r.prefill_ms > 0]
        med_pf = statistics.median(prefills) if prefills else 0.0
        print(f"  {'Component':<20} | {'Med ms':>8} | {'p90 ms':>8} | {'Mean ms':>8} | {'Max ms':>8} | {'%Prefill':>8}")
        print("  ---------------------+----------+----------+----------+----------+---------")
        for key in (
            "state_ops_ms",
            "state_ops_gpu_ms",
            "layers_0_19_ms",
            "replay_ms",
            "head_ms",
            "draft_windows_ms",
            "rows_ms",
            "first_tok_to_decode_ms",
            "first_decode_step_ms",
        ):
            item = summary["turn"].get(key)
            if not item:
                continue
            pct_str = f"{100.0 * item['median'] / med_pf:7.1f}%" if med_pf > 0 else "      --"
            print(
                f"  {item['label']:<20} | {item['median']:8.2f} | {item['p90']:8.2f} | "
                f"{item['mean']:8.2f} | {item['max']:8.2f} | {pct_str:>8}"
            )

    # 5. Copy / Cross-Session SAM summary
    if parsed.copies:
        print(f"\n[5] Copy Drafts & Cross-Session SAM Breakdown ({len(parsed.copies)} events)")
        print("-" * 88)
        tot_csteps = sum(c.copy_steps for c in parsed.copies)
        tot_whole = sum(c.whole for c in parsed.copies)
        tot_cdrafts = sum(c.drafts for c in parsed.copies)
        tot_cacc = sum(c.accepted for c in parsed.copies)
        tot_sw = sum(c.switches for c in parsed.copies)
        tot_sam_steps = sum(c.sam_steps for c in parsed.copies)
        tot_sam_acc = sum(c.sam_acc for c in parsed.copies)
        src_counts: dict[str, int] = defaultdict(int)
        src_map = {-1: "none", 0: "prompt", 1: "pred", 2: "sam"}
        for c in parsed.copies:
            if c.kind == "solo":
                src_counts[src_map.get(c.src0, f"src{c.src0}")] += 1
        whole_pct = 100.0 * tot_whole / max(1, tot_csteps)
        cacc_pct = 100.0 * tot_cacc / max(1, tot_cdrafts)
        print(
            f"  Copy steps        : {tot_csteps:,} ({tot_whole:,} whole = {whole_pct:.1f}%) | "
            f"drafts {tot_cacc:,}/{tot_cdrafts:,} accepted ({cacc_pct:.1f}%) | switches={tot_sw}"
        )
        if src_counts:
            sc_str = ", ".join(f"{k}={v}" for k, v in sorted(src_counts.items()))
            print(f"  First-entry src   : {sc_str}")
        if tot_sam_steps or tot_sam_acc:
            print(
                f"  Cross-Session SAM : {tot_sam_steps:,} copy steps, {tot_sam_acc:,} accepted tokens "
                f"({100.0 * tot_sam_acc / max(1, tot_cacc):.1f}% of all copy accepts)"
            )

    # 6. Batch runs summary (grouped by batch size)
    if parsed.batches:
        print(f"\n[6] Batch Spec Step Summary ({len(parsed.batches)} batch runs)")
        print("-" * 88)
        by_bs: dict[int, list[BatchRecord]] = defaultdict(list)
        for b in parsed.batches:
            by_bs[b.batch_size].append(b)
        print(f"  {'S':>3} | {'Runs':>5} | {'Steps':>7} | {'MedStep':>8} | {'Tok/Step':>8} | {'Rows/St':>8} | {'Acc%':>6}")
        print("  ----+-------+---------+----------+----------+----------+-------")
        for bs in sorted(by_bs):
            grp = by_bs[bs]
            st = sum(x.steps for x in grp)
            med_ms = statistics.median([x.med_step_ms for x in grp])
            tps = statistics.mean([x.tok_per_step for x in grp if x.tok_per_step > 0] or [0.0])
            rps = statistics.mean([x.rows_per_step for x in grp if x.rows_per_step > 0] or [0.0])
            acc = sum(x.acc for x in grp)
            ver = sum(x.ver for x in grp)
            apct = 100.0 * acc / max(1, ver)
            print(f"  {bs:3d} | {len(grp):5d} | {st:7d} | {med_ms:7.2f}ms | {tps:8.2f} | {rps:8.2f} | {apct:5.1f}%")

    # 7. GAP_TRACE host/Engram microsecond breakdown
    if parsed.gaps:
        g_valid = [g for g in parsed.gaps if g.dt_ms > 0 and g.prev_gpu_ms > 0]
        if g_valid:
            print(f"\n[7] GAP_TRACE Host & Engram-Wait Microsecond Breakdown ({len(g_valid)} steps)")
            print("-" * 88)
            dts = [g.dt_ms for g in g_valid]
            gpus = [g.prev_gpu_ms for g in g_valid]
            lates = [g.late_ms * 1000.0 for g in g_valid]
            hosts = [g.host_ms * 1000.0 for g in g_valid]
            gaps = [(g.dt_ms - g.prev_gpu_ms) * 1000.0 for g in g_valid]
            print(
                f"  Step dt (med/p90) : {statistics.median(dts):.2f} / {percentile(dts, 0.90):.2f} ms | "
                f"GPU (med): {statistics.median(gpus):.2f} ms"
            )
            print(
                f"  Non-GPU gap       : med {statistics.median(gaps):.0f} us (p90 {percentile(gaps, 0.90):.0f} us) | "
                f"Engram late: med {statistics.median(lates):.0f} us | host launch: med {statistics.median(hosts):.0f} us"
            )

    # 8. Remaining-microsecond diagnostic callouts
    print("\n[8] Diagnostic Callouts (Where Every Remaining Microsecond Goes)")
    print("-" * 88)
    notes: list[str] = []
    if summary["linear_fit"]:
        lf = summary["linear_fit"]
        notes.append(
            f"Fixed decode step floor is {lf['t1_ms']:.2f} ms vs marginal {lf['slope_ms_per_row']:.2f} ms/row "
            f"(amortizing {lf['t1_ms'] / max(0.01, lf['slope_ms_per_row']):.1f} rows worth of weight reads per step)."
        )
    if summary["est_host_gap_us"] > 500.0:
        notes.append(
            f"Host/sync gap is ~{summary['est_host_gap_us']:.0f} us/step — run `--nvtx-cmd` + `idleprof.py` "
            "to separate Engram k_wait_seq stalls from late step launches."
        )
    if tot_h > 0 and (hist[0] + hist[1]) / tot_h > 0.25:
        notes.append(
            f"{100.0 * (hist[0] + hist[1]) / tot_h:.1f}% of verify steps ran with 0..1 drafts — "
            "DSGB10_COPY=1 + DSGB10_COPY_SAM=1 can convert coding/boilerplate misses into 16..64-row copy steps."
        )
    t_replay = summary["turn"].get("replay_ms", {}).get("median", 0.0)
    t_ops = summary["turn"].get("state_ops_ms", {}).get("median", 0.0)
    t_dw = summary["turn"].get("draft_windows_ms", {}).get("median", 0.0)
    if t_replay > 50.0:
        notes.append(f"Median CED replay is {t_replay:.1f} ms — dominant TTFT phase on long cold/snapshot turns.")
    if t_ops > 15.0:
        notes.append(f"Median state ops is {t_ops:.1f} ms (GPU {summary['turn'].get('state_ops_gpu_ms', {}).get('median', 0.0):.1f} ms).")
    if t_dw > 10.0:
        notes.append(f"Median draft windows prefill is {t_dw:.1f} ms.")
    if not notes:
        notes.append("No anomalies detected; run with DSGB10_GAP_TRACE=1 or --nvtx-cmd for sub-millisecond GPU kernel spans.")
    for idx, n in enumerate(notes, 1):
        print(f"  {idx}. {n}")
    print("=" * 88)


def nvtx_profile_command(ds41f_dir: str, out_prefix: str = "/tmp/c1_decode_nvtx") -> str:
    return (
        f"cd {ds41f_dir}/engine/server && "
        f"WRAP=\"nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi "
        f"-f true -o {out_prefix}\" "
        f"./run4.sh --mode decode --big --spec --profile --steps 64 && "
        f"nsys export -t sqlite -f true -o {out_prefix}.sqlite {out_prefix}.nsys-rep && "
        f"python3 tools/idleprof.py {out_prefix}.sqlite 3"
    )


def bench_step_command(ds41f_dir: str) -> str:
    return (
        f"cd {ds41f_dir}/engine/server && "
        f"./run4.sh --mode decode --big --spec --steps 128 "
        f"--setenv DSGB10_GAP_TRACE=1 --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_SAM=1 "
        f"--setenv DSGB10_COPY_LOG=1"
    )


def run_self_test() -> None:
    sample_log = """\
serve: req 42 drafts: 80 verify steps, 4.10 drafts verified and 3.05 accepted per step, steps verifying 0..5: 2 5 8 14 21 30; gate 0.412 (0.310-0.520); GPU ms by rows: 1: 19.10 (2) 2: 22.00 (5) 3: 24.90 (8) 4: 27.80 (14) 5: 30.50 (21) 6: 33.40 (30)
serve: req 42 session 000000000000002a: prompt 4096, reused 3072 (snap), prefill 182.4 ms (5614 tok/s), 324 tokens in 2480.0 ms (130.6 tok/s), stop; store 512.0 MiB; session 4420 positions, 64.0 MiB, 4 window snapshots
serve: req 42 turn: state ops 8.4 ms (GPU 6.1), 2 chunks: layers 0-19 74.2 ms, replay 62.5 ms, head 4.8 ms, draft windows 7.1 ms, rows 3.2 ms; first token to decode 1.4 ms, first decode step 19.3 ms
copy: one request: 324 tokens, 6 copy steps (5 whole), 90 drafts, 82 accepted, 2 switches, 8 batch steps; first copy mode at token 48 (source 2, 16 matched), prompt 4096; sam: 5 steps, 74 acc, tot 128400 tok, rot 1, hash ae15acb206b2def9
serve: batch of 4: 24 steps in 912.0 ms, 37.80 ms a step (median); req, tokens, end: 43 60 paused, 44 58 paused, 45 64 paused, 46 62 paused; drafts: 10.17 tokens and 14.50 rows per step, 148 of 252 drafts accepted; GPU ms by rows: 12: 35.10 (6) 14: 37.20 (8) 16: 39.40 (10)
GAP_TRACE sid=10 psid=9 mid=100 pmid=99 t=1000.0 i=5 S=1 n=1 R=6 prevR=6 prevGpu=33.40 dt=33.95 late=0.18 host=0.41 emit=4 sing=0
GAP_TRACE sid=11 psid=10 mid=101 pmid=100 t=1033.9 i=6 S=1 n=1 R=5 prevR=6 prevGpu=33.42 dt=33.90 late=0.16 host=0.39 emit=5 sing=0
"""
    parsed = parse_lines(sample_log.splitlines())
    assert 42 in parsed.reqs
    r = parsed.reqs[42]
    assert r.vsteps == 80 and abs(r.acc_per_step - 3.05) < 1e-6
    assert r.hist[:6] == [2, 5, 8, 14, 21, 30]
    assert abs(r.replay_ms - 62.5) < 1e-6 and abs(r.head_ms - 4.8) < 1e-6
    assert abs(r.draft_windows_ms - 7.1) < 1e-6 and abs(r.state_ops_ms - 8.4) < 1e-6
    assert len(parsed.copies) == 1 and parsed.copies[0].src0 == 2 and parsed.copies[0].sam_acc == 74
    assert len(parsed.batches) == 1 and parsed.batches[0].batch_size == 4
    assert len(parsed.gaps) == 2

    summary = build_summary(parsed, c1_only=True, last_n=None, req_id=None)
    assert summary["n_reqs"] == 1
    assert summary["linear_fit"] is not None
    assert 2.75 <= summary["linear_fit"]["slope_ms_per_row"] <= 2.95
    assert 18.9 <= summary["linear_fit"]["t1_ms"] <= 19.3
    print_report(summary, parsed, source_label="<self-test synthetic rank.0.log>")
    print("\nSELF-TEST PASS!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_file", nargs="?", help="Path to rank.0.log (or '-' for stdin)")
    ap.add_argument("--c1-only", action="store_true", help="Filter request summary to solo C=1 requests (batched_tok == 0)")
    ap.add_argument("--last", type=int, default=None, help="Only analyze the last N matching requests")
    ap.add_argument("--req", type=int, default=None, help="Only analyze a specific request ID")
    ap.add_argument("--json", dest="json_out", default=None, help="Write structured diagnostic JSON to file")
    ap.add_argument("--ds41f-dir", default="~/code/fp8dgx4/ds41f-engine", help="Engine directory for --nvtx-cmd / --bench-cmd")
    ap.add_argument("--nvtx-cmd", action="store_true", help="Print (or with --exec, run) short NVTX + idleprof capture command")
    ap.add_argument("--bench-cmd", action="store_true", help="Print (or with --exec, run) short decode step benchmark command")
    ap.add_argument("--exec", dest="do_exec", action="store_true", help="Execute the --nvtx-cmd or --bench-cmd command locally")
    ap.add_argument("--self-test", action="store_true", help="Run built-in parser & formatter self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.nvtx_cmd or args.bench_cmd:
        cmd = nvtx_profile_command(args.ds41f_dir) if args.nvtx_cmd else bench_step_command(args.ds41f_dir)
        print(cmd)
        if args.do_exec:
            subprocess.run(cmd, shell=True, check=True)
        return

    if not args.log_file:
        ap.error("Provide a rank.0.log path (or use --self-test / --nvtx-cmd / --bench-cmd)")

    if args.log_file == "-":
        lines = sys.stdin.read().splitlines()
        label = "<stdin>"
    else:
        p = Path(args.log_file)
        if not p.is_file():
            raise SystemExit(f"ERROR: Log file not found: {p}")
        lines = p.read_text(errors="replace").splitlines()
        label = str(p)

    parsed = parse_lines(lines)
    summary = build_summary(parsed, c1_only=args.c1_only, last_n=args.last, req_id=args.req)
    print_report(summary, parsed, source_label=label)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote JSON report -> {args.json_out}")


if __name__ == "__main__":
    main()
