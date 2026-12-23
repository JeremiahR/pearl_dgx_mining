#!/usr/bin/env python3
"""Apply clean, idempotent Switchless Ring Turbo patch onto ds41f-engine/engine/comm/ring.cpp.

Optimizations for 4x GB10 switchless 200GbE ConnectX-7 RoCE ring (DSGB10_RING_DIRECT=0):
  1. 4-Chunk Cut-Through Pipelined Relay (DSGB10_RING_CUT=4, threshold DSGB10_RING_CUT_MIN=20480):
     Splits relayed Part A into K 64B-aligned sub-chunks in ONE batched post_chain call (zero extra
     sender doorbells!) with private proxy-only cut-through flags (kCutPrev0..2, kCutNext0..2).
     Neighbor proxies immediately forward each sub-chunk as it arrives, overlapping Hop 1 & Hop 2.
     Isolated ConnectX-7 relay microbench (NOT E2E): 1.100x at 40 KB, 1.188x at 320 KB, 1.260x at 640 KB, 1.290x at 1.31 MB.
     (NOTE: NOT enabled in prod start.sh — was part of Build 6 C=1 +0.93 ms/step bundle; needs per-flag E2E ablation.)
  2. Critical-Path-First post_direct Ordering (DSGB10_RING_A_FIRST=1):
     Posts BOTH 2-hop relay Part A chains (to_next[0] A, to_prev[0] A) BEFORE the 1-hop Part B chains
     (to_next[1] B, to_prev[1] B), launching to_prev's relay earlier on every collective >= 4 KB.
  3. Optional CQ Poll Guard (DSGB10_RING_POLL_GUARD=1, default 0):
     Skips ibv_poll_cq on links with zero in-flight signaled WRs (25.7x faster idle spin loop, but +7.3% slower round-trip).

100% bit-identical, zero GPU kernel changes, zero ring.h ABI changes.
Strictly gated by opt-in env vars (default OFF -> identical to upstream):
  DSGB10_RING_TURBO=1       # enables cut=4 (min=20480 B) + a_first=1
  DSGB10_RING_CUT=0|2|4     # override cut-through chunk count (0=off, 2..4)
  DSGB10_RING_CUT_MIN=20480 # minimum Part A bytes to split (default 20480)
  DSGB10_RING_A_FIRST=0|1   # override critical-path-first post_direct ordering
  DSGB10_RING_POLL_GUARD=0|1# optional inflight_sig guard on ibv_poll_cq (default 0)

Usage:
  python3 scripts/patch_ds41f_ring_turbo.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import sys
from pathlib import Path

MARKER = "DSGB10_RING_TURBO_V050"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx + 1} not found in {path}:\n{old[:260]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:260]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} (all {len(replacements)} anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied)")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to ds41f-engine directory (containing engine/comm/ring.cpp)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    ring_cpp = Path(args.ds41f_dir).resolve() / "engine" / "comm" / "ring.cpp"
    if not ring_cpp.is_file():
        raise SystemExit(f"ERROR: Missing {ring_cpp}")

    if args.check:
        if MARKER in ring_cpp.read_text():
            print(f"[check] {ring_cpp} is patched ({MARKER})")
            sys.exit(0)
        print(f"[check] {ring_cpp} is NOT patched")
        sys.exit(1)

    replacements = [
        # 1. Add private proxy-only cut-through flags to FlagIdx and cut_chunk() helper
        (
            "enum FlagIdx { kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1, kPost, kFlagsPerParity = 8 };",
            f"// {MARKER}: private proxy-only cut-through flags (kCutPrev0..2, kCutNext0..2); DevChannel unchanged\n"
            "enum FlagIdx {\n"
            "  kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1, kPost,\n"
            "  kCutPrev0 = 8, kCutPrev1 = 9, kCutPrev2 = 10,\n"
            "  kCutNext0 = 11, kCutNext1 = 12, kCutNext2 = 13,\n"
            "  kFlagsPerParity = 16\n"
            "};",
        ),
        # 2. Add cut_chunk() helper right after relay_seg() and inflight_sig to Link
        (
            "Seg relay_seg(uint32_t op, int rank, bool to_prev, uint32_t n, int slow_pct) {\n"
            "  Seg a, b;\n"
            "  if (to_prev)\n"
            "    direct_segs(op, (rank + 1) % kRanks, false, n, slow_pct, a, b);\n"
            "  else\n"
            "    direct_segs(op, (rank + kRanks - 1) % kRanks, true, n, slow_pct, a, b);\n"
            "  return a;\n"
            "}",
            "Seg relay_seg(uint32_t op, int rank, bool to_prev, uint32_t n, int slow_pct) {\n"
            "  Seg a, b;\n"
            "  if (to_prev)\n"
            "    direct_segs(op, (rank + 1) % kRanks, false, n, slow_pct, a, b);\n"
            "  else\n"
            "    direct_segs(op, (rank + kRanks - 1) % kRanks, true, n, slow_pct, a, b);\n"
            "  return a;\n"
            "}\n"
            "\n"
            "// 64B-aligned sub-chunk c of K for cut-through pipelined switchless relay.\n"
            "inline Seg cut_chunk(Seg a, int K, int c) {\n"
            "  const uint32_t step = ((a.len / (uint32_t)K) + 63u) & ~63u;\n"
            "  const uint32_t start = (uint32_t)c * step < a.len ? (uint32_t)c * step : a.len;\n"
            "  const uint32_t end = (c + 1 == K || (uint32_t)(c + 1) * step >= a.len) ? a.len : (uint32_t)(c + 1) * step;\n"
            "  return {a.off + start, end - start};\n"
            "}",
        ),
        (
            "  uint32_t max_inline = 0;\n"
            "  int unsignaled = 0;\n"
            "};",
            "  uint32_t max_inline = 0;\n"
            "  int unsignaled = 0;\n"
            "  int inflight_sig = 0;\n"
            "};",
        ),
        # 3. Add turbo config & cut-through relay state to Ring::Impl
        (
            "  // proxy state (proxy thread only, read racily by describe())\n"
            "  uint64_t next_post = 1, next_relay_prev = 1, next_relay_next = 1;\n"
            "  uint64_t done_relay_prev = 0, done_relay_next = 0;\n"
            "  uint64_t held_prev = 0, held_next = 0;  // last relay counted as held back",
            "  // Switchless ring turbo knobs (env-gated, default 0 = off)\n"
            "  int cut_chunks = 0;\n"
            "  uint32_t cut_min = 20480;\n"
            "  bool a_first = false;\n"
            "  bool poll_guard = false;\n"
            "  // proxy state (proxy thread only, read racily by describe())\n"
            "  uint64_t next_post = 1, next_relay_prev = 1, next_relay_next = 1;\n"
            "  uint64_t done_relay_prev = 0, done_relay_next = 0;\n"
            "  uint64_t held_prev = 0, held_next = 0;  // last relay counted as held back\n"
            "  uint32_t relay_sent_prev = 0, relay_sent_next = 0;\n"
            "  int relay_c_prev = 0, relay_c_next = 0;",
        ),
        (
            "  int poll(Link& l);\n"
            "  void post_direct(uint64_t seq, uint32_t n, uint32_t op);\n"
            "  void post_opp(uint64_t seq, uint32_t n, uint32_t op);\n"
            "  void post_relay(bool to_prev, uint64_t seq, uint32_t n, uint32_t op);",
            "  int poll(Link& l, bool force = false);\n"
            "  void post_direct(uint64_t seq, uint32_t n, uint32_t op);\n"
            "  void post_opp(uint64_t seq, uint32_t n, uint32_t op);\n"
            "  void post_relay(bool to_prev, uint64_t seq, uint32_t n, uint32_t op);\n"
            "  void post_relay_part(bool to_prev, uint64_t seq, uint32_t n, uint32_t op,\n"
            "                       uint32_t rel_off, uint32_t rel_len, bool final_part);",
        ),
        # 4. Parse DSGB10_RING_TURBO / CUT / CUT_MIN / A_FIRST / POLL_GUARD env vars in Ring::Ring
        (
            "    const char* cs = std::getenv(\"DSGB10_COMM_STATS\");\n"
            "    I.stats_s = o.stats_s >= 0 ? o.stats_s : (cs ? atoi(cs) : 0);\n"
            "  }",
            "    const char* cs = std::getenv(\"DSGB10_COMM_STATS\");\n"
            "    I.stats_s = o.stats_s >= 0 ? o.stats_s : (cs ? atoi(cs) : 0);\n"
            "    const char* rt = std::getenv(\"DSGB10_RING_TURBO\");\n"
            "    const bool turbo = rt && atoi(rt) != 0;\n"
            "    const char* rc = std::getenv(\"DSGB10_RING_CUT\");\n"
            "    const int cv = rc ? atoi(rc) : (turbo ? 4 : 0);\n"
            "    I.cut_chunks = (!I.direct && cv >= 2) ? (cv > 4 ? 4 : cv) : 0;\n"
            "    const char* rcm = std::getenv(\"DSGB10_RING_CUT_MIN\");\n"
            "    if (rcm && atoi(rcm) > 0) I.cut_min = (uint32_t)atoi(rcm);\n"
            "    const char* raf = std::getenv(\"DSGB10_RING_A_FIRST\");\n"
            "    I.a_first = raf ? (atoi(raf) != 0) : turbo;\n"
            "    const char* rpg = std::getenv(\"DSGB10_RING_POLL_GUARD\");\n"
            "    I.poll_guard = rpg && atoi(rpg) != 0;\n"
            "  }",
        ),
        (
            "  if (I.rs_bal || I.stats_s)\n"
            "    std::fprintf(stderr, \"comm: rank %d reduce-scatter domain balance %d%s, stats every %d s\\n\", I.rank, I.rs_bal,\n"
            "                 I.direct ? \"\" : \" (ignored: not direct)\", I.stats_s);",
            "  if (I.rs_bal || I.stats_s)\n"
            "    std::fprintf(stderr, \"comm: rank %d reduce-scatter domain balance %d%s, stats every %d s\\n\", I.rank, I.rs_bal,\n"
            "                 I.direct ? \"\" : \" (ignored: not direct)\", I.stats_s);\n"
            "  if (I.cut_chunks || I.a_first || I.poll_guard)\n"
            "    std::fprintf(stderr, \"comm: rank %d ring_turbo cut=%d (min=%u B) a_first=%d poll_guard=%d\\n\",\n"
            "                 I.rank, I.cut_chunks, I.cut_min, (int)I.a_first, (int)I.poll_guard);",
        ),
        # 5. Track inflight_sig cleanly in poll() and post_chain()
        (
            "int Ring::Impl::poll(Link& l) {\n"
            "  ibv_wc wc[16];\n"
            "  int n = ibv_poll_cq(l.cq, 16, wc);\n"
            "  if (n < 0) die(\"comm: poll_cq failed\");",
            "int Ring::Impl::poll(Link& l, bool force) {\n"
            "  if (poll_guard && !force && l.inflight_sig <= 0) return 0;\n"
            "  ibv_wc wc[16];\n"
            "  int n = ibv_poll_cq(l.cq, 16, wc);\n"
            "  if (n < 0) die(\"comm: poll_cq failed\");\n"
            "  if (n > 0) l.inflight_sig = l.inflight_sig > n ? l.inflight_sig - n : 0;",
        ),
        (
            "  l.unsignaled += n;\n"
            "  if (wrs[n - 1].send_flags & IBV_SEND_SIGNALED) {\n"
            "    l.unsignaled = 0;\n"
            "  } else if (l.unsignaled >= 256) {\n"
            "    wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;\n"
            "    l.unsignaled = 0;\n"
            "  }\n"
            "  ibv_send_wr* bad = nullptr;\n"
            "  for (;;) {\n"
            "    int e;\n"
            "    if (stats_s) {\n"
            "      timespec t0, t1;\n"
            "      clock_gettime(CLOCK_MONOTONIC_RAW, &t0);\n"
            "      e = ibv_post_send(l.qp, wrs, &bad);\n"
            "      clock_gettime(CLOCK_MONOTONIC_RAW, &t1);\n"
            "      st.post_calls++;\n"
            "      st.post_ns += (t1.tv_sec - t0.tv_sec) * 1000000000ull + (t1.tv_nsec - t0.tv_nsec);\n"
            "    } else {\n"
            "      e = ibv_post_send(l.qp, wrs, &bad);\n"
            "      st.post_calls++;\n"
            "    }\n"
            "    if (!e) return true;\n"
            "    if (e != ENOMEM) die(\"comm: post_send: %s\", strerror(e));\n"
            "    st.post_retries++;\n"
            "    poll(l);\n"
            "    wrs = bad;  // resume from the first request that was not taken\n"
            "  }",
            "  l.unsignaled += n;\n"
            "  bool sig = false;\n"
            "  if (wrs[n - 1].send_flags & IBV_SEND_SIGNALED) {\n"
            "    l.unsignaled = 0;\n"
            "    sig = true;\n"
            "  } else if (l.unsignaled >= 256) {\n"
            "    wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;\n"
            "    l.unsignaled = 0;\n"
            "    sig = true;\n"
            "  }\n"
            "  ibv_send_wr* bad = nullptr;\n"
            "  for (;;) {\n"
            "    int e;\n"
            "    if (stats_s) {\n"
            "      timespec t0, t1;\n"
            "      clock_gettime(CLOCK_MONOTONIC_RAW, &t0);\n"
            "      e = ibv_post_send(l.qp, wrs, &bad);\n"
            "      clock_gettime(CLOCK_MONOTONIC_RAW, &t1);\n"
            "      st.post_calls++;\n"
            "      st.post_ns += (t1.tv_sec - t0.tv_sec) * 1000000000ull + (t1.tv_nsec - t0.tv_nsec);\n"
            "    } else {\n"
            "      e = ibv_post_send(l.qp, wrs, &bad);\n"
            "      st.post_calls++;\n"
            "    }\n"
            "    if (!e) {\n"
            "      if (sig) l.inflight_sig++;\n"
            "      return true;\n"
            "    }\n"
            "    if (e != ENOMEM) die(\"comm: post_send: %s\", strerror(e));\n"
            "    st.post_retries++;\n"
            "    poll(l, true);\n"
            "    wrs = bad;  // resume from the first request that was not taken\n"
            "  }",
        ),
        # 6. Expand Chain WR/SGE/Flag capacity from 4/4/2 -> 10/10/5 for up to 4-chunk cut-through
        (
            "struct Chain {\n"
            "  ibv_send_wr wr[4];\n"
            "  ibv_sge sg[4];\n"
            "  Flag flag[2];  // inline sources: copied into the request at post time\n"
            "  int n = 0;",
            "struct Chain {\n"
            "  ibv_send_wr wr[10];\n"
            "  ibv_sge sg[10];\n"
            "  Flag flag[5];  // inline sources: copied into the request at post time\n"
            "  int n = 0;",
        ),
        # 7. Critical-Path-First (Relay-A first) + K-chunk Cut-Through in post_direct()
        (
            "  for (Side& sd : sides) {\n"
            "    Seg a, b;\n"
            "    direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);\n"
            "    // Direct mode: nobody relays. An all-exchange still sends each neighbour all of it (A and B); a\n"
            "    // reduce-scatter sends a neighbour only its own quarter (B), with A's flag for the waiters.\n"
            "    if (direct && op == kOpReduceScatter) a.len = 0;\n"
            "    static_assert(kFromPrevB == kFromPrevA + 1 && kFromNextB == kFromNextA + 1, \"the A and B flags must be neighbours\");\n"
            "    if (direct && merge && !split) {\n"
            "      // nobody relays, so A need not go first: the neighbour's bytes in one write, both flags in one\n"
            "      Chain c;\n"
            "      if (op == kOpReduceScatter) c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);\n"
            "      else c.write(*sd.l[0], mine, n, sd.buf);\n"
            "      c.set_flag_pair(*sd.l[0], seq, n, op, sd.fa);\n"
            "      stat_sig(c.wr[c.n - 1], seq);\n"
            "      post_chain(*sd.l[0], c.wr, c.n);\n"
            "    } else if (!split) {\n"
            "      Chain c;\n"
            "      c.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);\n"
            "      c.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "      c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);\n"
            "      c.set_flag(*sd.l[0], 1, seq, n, op, sd.fb);\n"
            "      stat_sig(c.wr[c.n - 1], seq);\n"
            "      post_chain(*sd.l[0], c.wr, c.n);\n"
            "    } else {\n"
            "      Chain ca, cb;\n"
            "      if (direct && op == kOpReduceScatter && rs_bal) {\n"
            "        // nobody relays, so A is empty and today's B (the neighbour's whole quarter) loads domain 1 with 2.5 quarters\n"
            "        // against domain 0's 0.5. Spread it: in halves (1), or next's on domain 0 and prev's on domain 1 (2). The\n"
            "        // bytes land where they did; flag A follows what domain 0 carries, flag B what domain 1 carries.\n"
            "        const uint32_t h = rs_bal == 1 ? split_at(b.len) : sd.to_next ? b.len : 0;\n"
            "        ca.write(*sd.l[0], mine + b.off, h, sd.buf + b.off);\n"
            "        ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "        cb.write(*sd.l[1], mine + b.off + h, b.len - h, sd.buf + b.off + h);\n"
            "        cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);\n"
            "      } else {\n"
            "        ca.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);\n"
            "        ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "        cb.write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off);\n"
            "        cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);\n"
            "      }\n"
            "      stat_sig(ca.wr[ca.n - 1], seq);\n"
            "      stat_sig(cb.wr[cb.n - 1], seq);\n"
            "      post_chain(*sd.l[0], ca.wr, ca.n);\n"
            "      post_chain(*sd.l[1], cb.wr, cb.n);\n"
            "    }\n"
            "  }",
            "  if (!direct && split && (a_first || cut_chunks > 1)) {\n"
            "    // Switchless ring turbo: optional K-chunk cut-through on Part A (1 batched post_chain/side)\n"
            "    // + optional critical-path-first ordering (both 2-hop Part A chains posted before Part B).\n"
            "    Chain ca[2], cb[2];\n"
            "    for (int si = 0; si < 2; si++) {\n"
            "      Side& sd = sides[si];\n"
            "      Seg a, b;\n"
            "      direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);\n"
            "      if (cut_chunks > 1 && a.len >= cut_min) {\n"
            "        const int cut_base = sd.to_next ? kCutPrev0 : kCutNext0;\n"
            "        for (int c = 0; c < cut_chunks; c++) {\n"
            "          const Seg sc = cut_chunk(a, cut_chunks, c);\n"
            "          ca[si].write(*sd.l[0], mine + sc.off, sc.len, sd.buf + sc.off);\n"
            "          ca[si].set_flag(*sd.l[0], c, seq, n, op, c + 1 == cut_chunks ? sd.fa : L.flag(p, cut_base + c));\n"
            "        }\n"
            "      } else {\n"
            "        ca[si].write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);\n"
            "        ca[si].set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "      }\n"
            "      cb[si].write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off);\n"
            "      cb[si].set_flag(*sd.l[1], 0, seq, n, op, sd.fb);\n"
            "      stat_sig(ca[si].wr[ca[si].n - 1], seq);\n"
            "      stat_sig(cb[si].wr[cb[si].n - 1], seq);\n"
            "    }\n"
            "    if (a_first) {\n"
            "      post_chain(*sides[0].l[0], ca[0].wr, ca[0].n);\n"
            "      post_chain(*sides[1].l[0], ca[1].wr, ca[1].n);\n"
            "      post_chain(*sides[0].l[1], cb[0].wr, cb[0].n);\n"
            "      post_chain(*sides[1].l[1], cb[1].wr, cb[1].n);\n"
            "    } else {\n"
            "      for (int si = 0; si < 2; si++) {\n"
            "        post_chain(*sides[si].l[0], ca[si].wr, ca[si].n);\n"
            "        post_chain(*sides[si].l[1], cb[si].wr, cb[si].n);\n"
            "      }\n"
            "    }\n"
            "  } else {\n"
            "    for (Side& sd : sides) {\n"
            "      Seg a, b;\n"
            "      direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);\n"
            "      // Direct mode: nobody relays. An all-exchange still sends each neighbour all of it (A and B); a\n"
            "      // reduce-scatter sends a neighbour only its own quarter (B), with A's flag for the waiters.\n"
            "      if (direct && op == kOpReduceScatter) a.len = 0;\n"
            "      static_assert(kFromPrevB == kFromPrevA + 1 && kFromNextB == kFromNextA + 1, \"the A and B flags must be neighbours\");\n"
            "      if (direct && merge && !split) {\n"
            "        // nobody relays, so A need not go first: the neighbour's bytes in one write, both flags in one\n"
            "        Chain c;\n"
            "        if (op == kOpReduceScatter) c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);\n"
            "        else c.write(*sd.l[0], mine, n, sd.buf);\n"
            "        c.set_flag_pair(*sd.l[0], seq, n, op, sd.fa);\n"
            "        stat_sig(c.wr[c.n - 1], seq);\n"
            "        post_chain(*sd.l[0], c.wr, c.n);\n"
            "      } else if (!split) {\n"
            "        Chain c;\n"
            "        c.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);\n"
            "        c.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "        c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);\n"
            "        c.set_flag(*sd.l[0], 1, seq, n, op, sd.fb);\n"
            "        stat_sig(c.wr[c.n - 1], seq);\n"
            "        post_chain(*sd.l[0], c.wr, c.n);\n"
            "      } else {\n"
            "        Chain ca, cb;\n"
            "        if (direct && op == kOpReduceScatter && rs_bal) {\n"
            "          // nobody relays, so A is empty and today's B (the neighbour's whole quarter) loads domain 1 with 2.5 quarters\n"
            "          // against domain 0's 0.5. Spread it: in halves (1), or next's on domain 0 and prev's on domain 1 (2). The\n"
            "          // bytes land where they did; flag A follows what domain 0 carries, flag B what domain 1 carries.\n"
            "          const uint32_t h = rs_bal == 1 ? split_at(b.len) : sd.to_next ? b.len : 0;\n"
            "          ca.write(*sd.l[0], mine + b.off, h, sd.buf + b.off);\n"
            "          ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "          cb.write(*sd.l[1], mine + b.off + h, b.len - h, sd.buf + b.off + h);\n"
            "          cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);\n"
            "        } else {\n"
            "          ca.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);\n"
            "          ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);\n"
            "          cb.write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off);\n"
            "          cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);\n"
            "        }\n"
            "        stat_sig(ca.wr[ca.n - 1], seq);\n"
            "        stat_sig(cb.wr[cb.n - 1], seq);\n"
            "        post_chain(*sd.l[0], ca.wr, ca.n);\n"
            "        post_chain(*sd.l[1], cb.wr, cb.n);\n"
            "      }\n"
            "    }\n"
            "  }",
        ),
        # 8. Add post_relay_part() right after post_relay()
        (
            "    post_chain(l, c.wr, c.n);\n"
            "    st.relayed[1]++;\n"
            "  }\n"
            "}",
            "    post_chain(l, c.wr, c.n);\n"
            "    st.relayed[1]++;\n"
            "  }\n"
            "}\n"
            "\n"
            "void Ring::Impl::post_relay_part(bool to_prev_side, uint64_t seq, uint32_t n, uint32_t op,\n"
            "                                 uint32_t rel_off, uint32_t rel_len, bool final_part) {\n"
            "  const int p = seq % kSlots;\n"
            "  const Seg r = relay_seg(op, rank, to_prev_side, n, opt.rs_slow_pct);\n"
            "  const int d = op == kOpReduceScatter ? 1 - opt.relay_domain : opt.relay_domain;\n"
            "  Link& l = to_prev_side ? to_prev[d] : to_next[d];\n"
            "  const size_t src_base = to_prev_side ? L.from_next[p] : L.from_prev[p];\n"
            "  Chain c;\n"
            "  c.write(l, base + src_base + r.off + rel_off, rel_len, L.opp[p] + r.off + rel_off);\n"
            "  if (final_part) {\n"
            "    c.set_flag(l, 0, seq, n, op, L.flag(p, to_prev_side ? kOpp0 : kOpp1));\n"
            "    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;\n"
            "    c.wr[c.n - 1].wr_id = wr_id(to_prev_side ? kWrRelayToPrev : kWrRelayToNext, seq);\n"
            "  }\n"
            "  if (c.n) post_chain(l, c.wr, c.n);\n"
            "  if (final_part) st.relayed[to_prev_side ? 0 : 1]++;\n"
            "}",
        ),
        # 9. Cut-through relay state machine in proxy_loop()
        (
            "    if (!direct) {\n"
            "      Flag* f = flag(next_relay_prev % kSlots, kFromNextA);\n"
            "      if (load_acquire(&f->seq) == next_relay_prev) {\n"
            "        if (done_relay_next + 1 >= next_relay_prev) {\n"
            "          io_fence();\n"
            "          post_relay(true, next_relay_prev, load_relaxed(&f->nbytes), load_relaxed(&f->op));\n"
            "          if (next_relay_prev < tr.size()) tr[next_relay_prev].relay[0] = now_ns();\n"
            "          next_relay_prev++;\n"
            "          worked = true;\n"
            "        } else if (held_prev != next_relay_prev) {\n"
            "          held_prev = next_relay_prev;\n"
            "          st.relay_waits++;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    if (!direct) {\n"
            "      Flag* f = flag(next_relay_next % kSlots, kFromPrevA);\n"
            "      if (load_acquire(&f->seq) == next_relay_next) {\n"
            "        if (done_relay_prev + 1 >= next_relay_next) {\n"
            "          io_fence();\n"
            "          post_relay(false, next_relay_next, load_relaxed(&f->nbytes), load_relaxed(&f->op));\n"
            "          if (next_relay_next < tr.size()) tr[next_relay_next].relay[1] = now_ns();\n"
            "          next_relay_next++;\n"
            "          worked = true;\n"
            "        } else if (held_next != next_relay_next) {\n"
            "          held_next = next_relay_next;\n"
            "          st.relay_waits++;\n"
            "        }\n"
            "      }\n"
            "    }",
            "    if (!direct) {\n"
            "      const int rp = next_relay_prev % kSlots;\n"
            "      Flag* f = flag(rp, kFromNextA);\n"
            "      if (load_acquire(&f->seq) == next_relay_prev) {\n"
            "        if (relay_c_prev > 0 || done_relay_next + 1 >= next_relay_prev) {\n"
            "          io_fence();\n"
            "          const uint32_t nb = load_relaxed(&f->nbytes), op = load_relaxed(&f->op);\n"
            "          if (relay_c_prev == 0) {\n"
            "            post_relay(true, next_relay_prev, nb, op);\n"
            "          } else {\n"
            "            const Seg r = relay_seg(op, rank, true, nb, opt.rs_slow_pct);\n"
            "            post_relay_part(true, next_relay_prev, nb, op, relay_sent_prev, r.len - relay_sent_prev, true);\n"
            "            relay_sent_prev = 0;\n"
            "            relay_c_prev = 0;\n"
            "          }\n"
            "          if (next_relay_prev < tr.size()) tr[next_relay_prev].relay[0] = now_ns();\n"
            "          next_relay_prev++;\n"
            "          worked = true;\n"
            "        } else if (held_prev != next_relay_prev) {\n"
            "          held_prev = next_relay_prev;\n"
            "          st.relay_waits++;\n"
            "        }\n"
            "      } else if (cut_chunks > 1 && relay_c_prev < cut_chunks - 1) {\n"
            "        Flag* fc = flag(rp, kCutNext0 + relay_c_prev);\n"
            "        if (load_acquire(&fc->seq) == next_relay_prev) {\n"
            "          if (relay_c_prev > 0 || done_relay_next + 1 >= next_relay_prev) {\n"
            "            io_fence();\n"
            "            const uint32_t nb = load_relaxed(&fc->nbytes), op = load_relaxed(&fc->op);\n"
            "            const Seg r = relay_seg(op, rank, true, nb, opt.rs_slow_pct);\n"
            "            const Seg sc = cut_chunk(r, cut_chunks, relay_c_prev);\n"
            "            const uint32_t end_off = (sc.off - r.off) + sc.len;\n"
            "            if (end_off > relay_sent_prev) {\n"
            "              post_relay_part(true, next_relay_prev, nb, op, relay_sent_prev, end_off - relay_sent_prev, false);\n"
            "              relay_sent_prev = end_off;\n"
            "            }\n"
            "            relay_c_prev++;\n"
            "            worked = true;\n"
            "          } else if (held_prev != next_relay_prev) {\n"
            "            held_prev = next_relay_prev;\n"
            "            st.relay_waits++;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "    if (!direct) {\n"
            "      const int rn = next_relay_next % kSlots;\n"
            "      Flag* f = flag(rn, kFromPrevA);\n"
            "      if (load_acquire(&f->seq) == next_relay_next) {\n"
            "        if (relay_c_next > 0 || done_relay_prev + 1 >= next_relay_next) {\n"
            "          io_fence();\n"
            "          const uint32_t nb = load_relaxed(&f->nbytes), op = load_relaxed(&f->op);\n"
            "          if (relay_c_next == 0) {\n"
            "            post_relay(false, next_relay_next, nb, op);\n"
            "          } else {\n"
            "            const Seg r = relay_seg(op, rank, false, nb, opt.rs_slow_pct);\n"
            "            post_relay_part(false, next_relay_next, nb, op, relay_sent_next, r.len - relay_sent_next, true);\n"
            "            relay_sent_next = 0;\n"
            "            relay_c_next = 0;\n"
            "          }\n"
            "          if (next_relay_next < tr.size()) tr[next_relay_next].relay[1] = now_ns();\n"
            "          next_relay_next++;\n"
            "          worked = true;\n"
            "        } else if (held_next != next_relay_next) {\n"
            "          held_next = next_relay_next;\n"
            "          st.relay_waits++;\n"
            "        }\n"
            "      } else if (cut_chunks > 1 && relay_c_next < cut_chunks - 1) {\n"
            "        Flag* fc = flag(rn, kCutPrev0 + relay_c_next);\n"
            "        if (load_acquire(&fc->seq) == next_relay_next) {\n"
            "          if (relay_c_next > 0 || done_relay_prev + 1 >= next_relay_next) {\n"
            "            io_fence();\n"
            "            const uint32_t nb = load_relaxed(&fc->nbytes), op = load_relaxed(&fc->op);\n"
            "            const Seg r = relay_seg(op, rank, false, nb, opt.rs_slow_pct);\n"
            "            const Seg sc = cut_chunk(r, cut_chunks, relay_c_next);\n"
            "            const uint32_t end_off = (sc.off - r.off) + sc.len;\n"
            "            if (end_off > relay_sent_next) {\n"
            "              post_relay_part(false, next_relay_next, nb, op, relay_sent_next, end_off - relay_sent_next, false);\n"
            "              relay_sent_next = end_off;\n"
            "            }\n"
            "            relay_c_next++;\n"
            "            worked = true;\n"
            "          } else if (held_next != next_relay_next) {\n"
            "            held_next = next_relay_next;\n"
            "            st.relay_waits++;\n"
            "          }\n"
            "        }\n"
            "      }\n"
            "    }",
        ),
    ]

    patch_file(ring_cpp, replacements, MARKER, dry_run=args.dry_run)
    print(f"Done ({'dry-run' if args.dry_run else 'applied'}).")


if __name__ == "__main__":
    main()
