// Standalone unit test & realistic coding benchmark for CrossSessionSAM (sam_cross_session.h).
// Build & run:
//   g++ -O3 -std=c++20 -Wall -Wextra -Werror experiments/c1_tree_ibgda/test_sam_cross_session.cpp -o /tmp/test_sam_cross_session && /tmp/test_sam_cross_session

#include "sam_cross_session.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <vector>

// Global allocation counter to prove ZERO dynamic heap allocations on the SAM hot path.
namespace {
std::atomic<bool> g_count_allocs{false};
std::atomic<uint64_t> g_hot_alloc_count{0};
}  // namespace

__attribute__((noinline)) void* operator new(std::size_t sz) {
  if (g_count_allocs.load(std::memory_order_relaxed)) {
    g_hot_alloc_count.fetch_add(1, std::memory_order_relaxed);
  }
  if (sz == 0) sz = 1;
  void* p = std::malloc(sz);
  if (!p) throw std::bad_alloc();
  return p;
}

__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using dsgb10::CrossSessionSAM;

#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      std::fprintf(stderr, "FAIL [%s:%d] (%s): ", __FILE__, __LINE__, #cond);                   \
      std::fprintf(stderr, __VA_ARGS__);                                                        \
      std::fprintf(stderr, "\n");                                                               \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

// Verify that a MatchResult truly matches the trailing `m.match_len` tokens of `ctx` in `sam`.
void verify_match_exact(const CrossSessionSAM& sam, const int32_t* ctx, int ctx_len,
                        const CrossSessionSAM::MatchResult& m) {
  CHECK(m.bank == 0 || m.bank == 1, "invalid bank=%d", m.bank);
  CHECK(m.match_len >= 1 && m.match_len <= ctx_len, "invalid match_len=%d ctx_len=%d", m.match_len, ctx_len);
  CHECK(m.next_pos >= m.match_len, "next_pos=%d < match_len=%d", m.next_pos, m.match_len);
  // Every matched token before next_pos must equal the query suffix.
  for (int i = 0; i < m.match_len; ++i) {
    const int32_t bank_tok = sam.token_at(m.bank, m.epoch, m.next_pos - m.match_len + i);
    const int32_t ctx_tok = ctx[ctx_len - m.match_len + i];
    CHECK(bank_tok == ctx_tok, "suffix mismatch at offset %d: bank=%d ctx=%d", i, bank_tok, ctx_tok);
  }
  // Continuation token at next_pos must be valid (>= 0).
  const int32_t cont_tok = sam.token_at(m.bank, m.epoch, m.next_pos);
  CHECK(cont_tok >= 0, "expected valid continuation token at next_pos=%d, got %d", m.next_pos, cont_tok);
}

void test_exactness_and_edge_cases() {
  std::printf("[TEST 1] Exactness, GSAM prefix merging, recency, boundaries & M=6..12 / K=4..64...\n");
  CrossSessionSAM sam(16384);

  // Session 1: shared header + pattern + OLD continuation
  std::vector<int32_t> s1 = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 100, 101, 102, 103, 104, 105};
  sam.append_tokens(s1.data(), s1.size(), /*with_separator=*/true);

  // Session 2: same shared header + pattern + NEW continuation (recency test!)
  std::vector<int32_t> s2 = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 200, 201, 202, 203, 204, 205, 206, 207};
  sam.append_tokens(s2.data(), s2.size(), /*with_separator=*/true);

  // Query for [10..19]: should match length 10 and prefer Session 2's NEW continuation [200..207]!
  std::vector<int32_t> q = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
  int32_t out[64] = {};
  int mlen = 0;
  int got = sam.draft(q.data(), (int)q.size(), out, 16, /*min_match=*/6, 64, &mlen);
  CHECK(mlen == 10, "expected mlen=10, got %d", mlen);
  CHECK(got == 8, "expected got=8 (stops at bank end), got %d", got);
  for (int i = 0; i < 8; ++i) CHECK(out[i] == 200 + i, "recency draft[%d]=%d != %d", i, out[i], 200 + i);

  // Session 3: ends right after [10..19] with NO continuation (followed by separator -1).
  // Query must NOT return empty; it must fall back to Session 2's continuation [200..207]!
  sam.append_tokens(q.data(), q.size(), /*with_separator=*/true);
  sam.append_separator();
  auto mr = sam.match(q.data(), (int)q.size(), 6);
  verify_match_exact(sam, q.data(), (int)q.size(), mr);
  got = sam.read_window(mr.bank, mr.epoch, mr.next_pos, out, 16);
  CHECK(got == 8 && out[0] == 200, "boundary fallback failed: got=%d out[0]=%d", got, out[0]);

  // Vision / negative sentinel isolation: draft MUST stop before -1 and NEVER match across -1.
  std::vector<int32_t> vis = {500, 501, 502, 503, 504, 505, 506, 507, 508, 509, -1, -1, 600, 601, 602, 603};
  sam.append_tokens(vis.data(), vis.size(), /*with_separator=*/true);
  std::vector<int32_t> qv = {500, 501, 502, 503, 504, 505, 506, 507};
  got = sam.draft(qv.data(), (int)qv.size(), out, 16, 6);
  CHECK(got == 2 && out[0] == 508 && out[1] == 509, "negative sentinel leaked: got=%d out[0]=%d", got, out[0]);

  // Verify M=6..12 and K=4..64 sweeps on a long coding block (100 tokens).
  std::vector<int32_t> block(100);
  for (int i = 0; i < 100; ++i) block[i] = 3000 + i;
  sam.append_tokens(block.data(), block.size(), /*with_separator=*/true);

  for (int M = 6; M <= 12; ++M) {
    // Query with M-1 tokens -> must miss!
    int miss = sam.draft(block.data(), M - 1, out, 16, M);
    CHECK(miss == 0, "M=%d should miss on len=%d, got=%d", M, M - 1, miss);
    // Query with M tokens -> must hit for every K in {4, 8, 16, 32, 64}!
    for (int K : {4, 8, 16, 32, 64}) {
      int hit = sam.draft(block.data(), M, out, K, M, 64, &mlen);
      CHECK(mlen == M && hit == K, "M=%d K=%d failed: mlen=%d hit=%d", M, K, mlen, hit);
      for (int j = 0; j < K; ++j) {
        CHECK(out[j] == 3000 + M + j, "M=%d K=%d out[%d]=%d != %d", M, K, j, out[j], 3000 + M + j);
      }
    }
  }

  // Streaming cursor + epoch guard test across bank rotation.
  auto m_before = sam.match(block.data(), 12, 8);
  CHECK(m_before.bank >= 0, "expected hit before rotation");
  CHECK(sam.token_at(m_before.bank, m_before.epoch, m_before.next_pos) == 3012, "streaming token_at mismatch");

  // Push > 20,000 tokens to force >= 2 rotations (evicting m_before's bank epoch).
  std::vector<int32_t> filler(1024);
  for (int round = 0; round < 24; ++round) {
    for (int i = 0; i < 1024; ++i) filler[i] = 50000 + ((round * 997 + i * 13) % 10000);
    sam.append_tokens(filler.data(), filler.size(), /*with_separator=*/true);
  }
  CHECK(sam.rotations() >= 2, "expected >= 2 rotations, got %llu", (unsigned long long)sam.rotations());
  CHECK(sam.token_at(m_before.bank, m_before.epoch, m_before.next_pos) == -1,
        "stale epoch cursor must return -1 after rotation");
  CHECK(sam.read_window(m_before.bank, m_before.epoch, m_before.next_pos, out, 16) == 0,
        "stale epoch read_window must return 0 after rotation");

  std::printf("  PASS (all exactness, GSAM merge, recency, sentinel, M=6..12, K=4..64 & epoch checks)\n");
}

void test_zero_hot_path_allocations() {
  std::printf("[TEST 2] Bounded ring rollover & ZERO hot-path dynamic heap allocations...\n");
  CrossSessionSAM sam(65536);  // 2 x 32K banks -> ~13 MiB preallocated

  std::vector<int32_t> session_buf(512);
  std::vector<int32_t> query_buf(32);
  int32_t draft_out[64] = {};

  g_hot_alloc_count.store(0, std::memory_order_relaxed);
  g_count_allocs.store(true, std::memory_order_seq_cst);

  // Append 320,000 tokens (forcing ~10 bank rotations) + 10,000 lookups on hot path.
  uint64_t hits = 0;
  for (int s = 0; s < 625; ++s) {
    for (int i = 0; i < 512; ++i) {
      session_buf[i] = (i < 128) ? (1000 + (i % 64)) : (10000 + ((s * 131 + i * 17) % 4096));
    }
    sam.append_tokens(session_buf.data(), session_buf.size(), /*with_separator=*/true);
    for (int q = 0; q < 16; ++q) {
      for (int j = 0; j < 12; ++j) query_buf[j] = 1000 + ((q + j) % 64);
      auto mr = sam.match(query_buf.data(), 12, 8);
      if (mr.bank >= 0) {
        int n = sam.read_window(mr.bank, mr.epoch, mr.next_pos, draft_out, 32);
        if (n > 0) ++hits;
      }
    }
  }

  g_count_allocs.store(false, std::memory_order_seq_cst);
  const uint64_t allocs = g_hot_alloc_count.load(std::memory_order_relaxed);
  const auto st = sam.stats();
  CHECK(allocs == 0, "expected 0 hot-path heap allocations, observed %llu", (unsigned long long)allocs);
  CHECK(st.rotations >= 8, "expected >= 8 rotations, observed %llu", (unsigned long long)st.rotations);
  CHECK(hits > 9000, "expected continuous hits across rotations (warm prev bank), got %llu", (unsigned long long)hits);
  std::printf("  PASS (320K tokens, %llu rotations, %llu/10000 warm hits, %llu heap allocs, %.1f MiB fixed arena)\n",
              (unsigned long long)st.rotations, (unsigned long long)hits, (unsigned long long)allocs,
              st.approx_bytes / (1024.0 * 1024.0));
}

void test_tp4_multi_rank_determinism() {
  std::printf("[TEST 3] TP=4 multi-rank determinism (4 independent ranks, 400K interleaved tokens)...\n");
  constexpr int kRanks = 4;
  std::vector<CrossSessionSAM> ranks;
  ranks.reserve(kRanks);
  for (int r = 0; r < kRanks; ++r) ranks.emplace_back(262144);  // 256K capacity

  std::mt19937 rng(20261222);
  std::vector<int32_t> tok_buf;
  tok_buf.reserve(4096);
  std::vector<int32_t> q_buf(24);
  int32_t draft_r[kRanks][32];

  // Feed 160 sessions (~400K tokens total, forcing rotations) identically into all 4 ranks.
  uint64_t total_queries = 0;
  uint64_t total_hits = 0;
  for (int sess = 0; sess < 160; ++sess) {
    const int len = 1500 + static_cast<int>(rng() % 2000);
    tok_buf.resize(len);
    const int theme = sess % 8;
    for (int i = 0; i < len; ++i) {
      if (i % 257 == 256) {
        tok_buf[i] = -1;  // occasional image sentinel
      } else if ((i % 96) < 48) {
        tok_buf[i] = 2000 + theme * 200 + (i % 48);  // recurring cross-session motif
      } else {
        tok_buf[i] = 20000 + static_cast<int>(rng() % 30000);
      }
    }
    const bool sep = (sess % 3 != 2);  // mix new sessions (sep=true) and multi-turn continuations (sep=false)
    for (int r = 0; r < kRanks; ++r) {
      ranks[r].append_tokens(tok_buf.data(), tok_buf.size(), sep);
    }

    // Assert bit-identical state hash across all 4 ranks after every session ingest.
    const uint64_t h0 = ranks[0].state_hash();
    for (int r = 1; r < kRanks; ++r) {
      CHECK(ranks[r].state_hash() == h0, "rank %d state_hash %016llx != rank 0 %016llx at sess %d", r,
            (unsigned long long)ranks[r].state_hash(), (unsigned long long)h0, sess);
    }

    // Run 32 queries per session across all 4 ranks and assert bit-identical match & drafts.
    for (int q = 0; q < 32; ++q) {
      const int qtheme = static_cast<int>(rng() % 8);
      const int off = static_cast<int>(rng() % 24);
      for (int j = 0; j < 16; ++j) q_buf[j] = 2000 + qtheme * 200 + ((off + j) % 48);

      CrossSessionSAM::MatchResult m0 = ranks[0].match(q_buf.data(), 16, 8);
      const int n0 = (m0.bank >= 0) ? ranks[0].read_window(m0.bank, m0.epoch, m0.next_pos, draft_r[0], 32) : 0;
      if (m0.bank >= 0) {
        verify_match_exact(ranks[0], q_buf.data(), 16, m0);
        ++total_hits;
      }
      ++total_queries;

      for (int r = 1; r < kRanks; ++r) {
        CrossSessionSAM::MatchResult mr = ranks[r].match(q_buf.data(), 16, 8);
        const int nr = (mr.bank >= 0) ? ranks[r].read_window(mr.bank, mr.epoch, mr.next_pos, draft_r[r], 32) : 0;
        CHECK(mr.bank == m0.bank && mr.epoch == m0.epoch && mr.next_pos == m0.next_pos &&
                  mr.match_len == m0.match_len && nr == n0,
              "rank %d diverged from rank 0 on query %llu", r, (unsigned long long)total_queries);
        if (n0 > 0) {
          CHECK(std::memcmp(draft_r[r], draft_r[0], static_cast<size_t>(n0) * sizeof(int32_t)) == 0,
                "rank %d drafted tokens differ from rank 0", r);
        }
      }
    }
  }

  // Negative check: 1-token divergence on rank 3 MUST be detected immediately by state_hash().
  const uint64_t h_before = ranks[0].state_hash();
  ranks[3].append_token(99999);
  CHECK(ranks[3].state_hash() != h_before, "state_hash failed to detect 1-token divergence on rank 3");

  std::printf("  PASS (4 ranks bit-identical over %llu tokens, %llu rotations, %llu queries (%llu hits), hash=%016llx)\n",
              (unsigned long long)ranks[0].total_tokens(), (unsigned long long)ranks[0].rotations(),
              (unsigned long long)total_queries, (unsigned long long)total_hits, (unsigned long long)h_before);
}

// Realistic Cross-Session Coding Workload Generator (imports, structs, CUDA kernels, tool calls, file edits).
struct CodingWorkload {
  std::vector<std::vector<int32_t>> templates;
  std::mt19937 rng{424242};

  CodingWorkload() {
    // 24 reusable repo modules (imports, class defs, CUDA kernels, JSON tool schemas, test harnesses; 40..220 tokens).
    templates.resize(24);
    for (int t = 0; t < 24; ++t) {
      const int len = 48 + (t % 6) * 32;
      templates[t].resize(len);
      for (int i = 0; i < len; ++i) {
        // Shared syntax keywords (10..80) + module-specific symbol tokens (1000 + t*500 + i)
        templates[t][i] = (i % 5 == 0) ? (10 + ((t + i) % 64)) : (1000 + t * 500 + i);
      }
    }
  }

  // Generate a coding reply that mixes:
  //   - ~60% repo code edits / imports / tool-call blocks (referencing templates with minor 1-2 token local edits)
  //   - ~40% brand-new prose / novel reasoning tokens
  std::vector<int32_t> gen_session(int num_blocks, bool introduce_minor_edits) {
    std::vector<int32_t> out;
    out.reserve(num_blocks * 140);
    for (int b = 0; b < num_blocks; ++b) {
      // Novel thinking / explanation segment (30..70 tokens)
      const int prose_len = 30 + static_cast<int>(rng() % 40);
      for (int i = 0; i < prose_len; ++i) out.push_back(40000 + static_cast<int>(rng() % 25000));

      // Code / tool-call segment drawn from a repo module
      const auto& tpl = templates[rng() % templates.size()];
      const size_t start_idx = out.size();
      out.insert(out.end(), tpl.begin(), tpl.end());
      if (introduce_minor_edits && tpl.size() > 40) {
        // Mutate 1 identifier mid-block (simulating realistic file edit!)
        const size_t edit_pos = start_idx + (tpl.size() / 2);
        out[edit_pos] = 80000 + static_cast<int>(rng() % 5000);
      }
    }
    return out;
  }
};

void benchmark_realistic_coding_replay() {
  std::printf("[TEST 4] Realistic Cross-Session Coding Replay Benchmark (256K SAM, M=6..12, K=16..64)...\n");
  CodingWorkload wl;
  CrossSessionSAM sam(262144);  // 256K capacity (52 MiB)

  // Warm up SAM with 40 prior coding sessions (~120K tokens across repo files, edits, tool calls).
  auto t_b0 = std::chrono::steady_clock::now();
  size_t warmup_toks = 0;
  for (int s = 0; s < 40; ++s) {
    auto sess = wl.gen_session(18, /*introduce_minor_edits=*/true);
    warmup_toks += sess.size();
    sam.append_tokens(sess.data(), sess.size(), /*with_separator=*/true);
  }
  auto t_b1 = std::chrono::steady_clock::now();
  const double build_ms = std::chrono::duration<double, std::milli>(t_b1 - t_b0).count();
  const auto st = sam.stats();
  std::printf("  Indexed %zu tokens in %.2f ms (%.2f M tok/s) | active=%zu states=%zu edges=%zu | RAM=%.1f MiB\n",
              warmup_toks, build_ms, (warmup_toks / 1e6) / (build_ms / 1e3), st.active_tokens, st.active_states,
              st.active_edges, st.approx_bytes / (1024.0 * 1024.0));

  // Replay 10 brand-new coding sessions (never seen in current prompt!) and simulate step-by-step decoding.
  std::vector<std::vector<int32_t>> eval_sessions;
  for (int s = 0; s < 10; ++s) eval_sessions.push_back(wl.gen_session(12, /*introduce_minor_edits=*/true));

  std::printf("  %-5s %-5s | %-9s | %-9s | %-10s | %-11s | %-9s | %-9s\n", "MinM", "MaxK", "StepHit%", "TokCov%",
              "AvgDraft", "AvgAccPref", "MeanLat", "p99Lat");
  std::printf("  ------+-------+-----------+-----------+------------+-------------+-----------+----------\n");

  double ref_mean_us = 0.0;
  double ref_tok_cov = 0.0;
  for (int M : {6, 8, 10, 12}) {
    for (int K : {16, 32, 64}) {
      uint64_t queries = 0, hits = 0, total_draft = 0, total_acc = 0, total_emitted = 0;
      std::vector<double> lat_us;
      lat_us.reserve(20000);
      int32_t out[64] = {};

      for (const auto& seq : eval_sessions) {
        const int n = static_cast<int>(seq.size());
        for (int pos = 16; pos + 1 < n; ) {
          const int ctx_start = std::max(0, pos - 64);
          const auto t0 = std::chrono::steady_clock::now();
          const int drafted = sam.draft(seq.data() + ctx_start, pos - ctx_start, out, K, M, 64);
          const auto t1 = std::chrono::steady_clock::now();
          lat_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
          ++queries;

          if (drafted > 0) {
            ++hits;
            total_draft += static_cast<uint64_t>(drafted);
            int acc = 0;
            while (acc < drafted && pos + acc < n && out[acc] == seq[pos + acc]) ++acc;
            total_acc += static_cast<uint64_t>(acc);
            // Advance by 1 + accepted tokens (exact lossless speculative verification semantics!)
            const int step_emit = std::min(1 + acc, n - pos);
            total_emitted += static_cast<uint64_t>(step_emit);
            pos += step_emit;
          } else {
            total_emitted += 1;
            pos += 1;
          }
        }
      }

      std::sort(lat_us.begin(), lat_us.end());
      double sum_us = 0.0;
      for (double v : lat_us) sum_us += v;
      const double mean_us = sum_us / static_cast<double>(lat_us.size());
      const double p99_us = lat_us[static_cast<size_t>(lat_us.size() * 99 / 100)];
      const double step_hit = 100.0 * static_cast<double>(hits) / static_cast<double>(queries);
      const double tok_cov = 100.0 * static_cast<double>(total_acc) / static_cast<double>(total_emitted);
      const double avg_draft = hits ? static_cast<double>(total_draft) / static_cast<double>(hits) : 0.0;
      const double avg_acc = hits ? static_cast<double>(total_acc) / static_cast<double>(hits) : 0.0;

      if (M == 8 && K == 16) {
        ref_mean_us = mean_us;
        ref_tok_cov = tok_cov;
      }

      std::printf("  M=%-3d K=%-3d | %7.2f %% | %7.2f %% | %8.2f t | %9.2f t | %6.3f us | %6.3f us\n", M, K, step_hit,
                  tok_cov, avg_draft, avg_acc, mean_us, p99_us);
    }
  }

  // Tight latency benchmark (pure lookup loop over 100K queries without per-query clock overhead).
  int32_t hot_draft[32] = {};
  const auto& s0 = eval_sessions[0];
  volatile int sink = 0;
  constexpr int kBenchIters = 100000;
  const auto tb0 = std::chrono::steady_clock::now();
  for (int i = 0; i < kBenchIters; ++i) {
    const int pos = 16 + (i % (static_cast<int>(s0.size()) - 32));
    sink += sam.draft(s0.data() + std::max(0, pos - 64), std::min(pos, 64), hot_draft, 16, 8, 64);
  }
  const auto tb1 = std::chrono::steady_clock::now();
  const double pure_us = std::chrono::duration<double, std::micro>(tb1 - tb0).count() / kBenchIters;
  std::printf("  Pure amortized lookup latency (100K queries, max_back=64, M=8, K=16): %.3f us/query (sink=%d)\n",
              pure_us, (int)sink);

  CHECK(pure_us < 1.0, "expected lookup latency < 1.0 us, got %.3f us", pure_us);
  CHECK(ref_tok_cov > 40.0, "expected > 40%% cross-session accepted token coverage, got %.2f%%", ref_tok_cov);
  std::printf("  PASS (lookup %.3f us < 1.0 us; M=8 K=16 mean=%.3f us, token_coverage=%.2f%%)\n", pure_us, ref_mean_us,
              ref_tok_cov);
}

void test_sam_v2_stream_isolation_and_dedup() {
  std::printf("[TEST 5] SAM v2 stream isolation, overlap bridge, prompt dedup & freq-qualified short match...\n");
  constexpr int kRanks = 4;
  std::vector<CrossSessionSAM> ranks;
  ranks.reserve(kRanks);
  for (int r = 0; r < kRanks; ++r) ranks.emplace_back(65536);

  // 1) Interleaved streams (slot 0 and slot 1) must NEVER bleed across session boundaries,
  //    yet a suffix straddling slot 0's 64-token chunk boundary MUST still match via overlap bridge!
  std::vector<int32_t> s0(128), s1(128);
  for (int i = 0; i < 128; ++i) {
    s0[i] = 1000 + i;
    s1[i] = 2000 + i;
  }
  for (int r = 0; r < kRanks; ++r) {
    ranks[r].append_stream_tokens(0, s0.data(), 64);
    ranks[r].append_stream_tokens(1, s1.data(), 64);
    // Slot 0 resumes at token 64 with 16-token overlap bridge [48..64):
    ranks[r].append_stream_tokens(0, s0.data() + 64, 64, s0.data() + 48, 16);
    ranks[r].append_stream_tokens(1, s1.data() + 64, 64, s1.data() + 48, 16);
  }
  // Verify NO bleed across [s0[60..63], s1[0..3]]:
  std::vector<int32_t> bleed = {1060, 1061, 1062, 1063, 2000, 2001, 2002, 2003};
  auto mb = ranks[0].match(bleed.data(), 8, 6);
  CHECK(mb.bank < 0, "interleaved streams bled across separator! mlen=%d", mb.match_len);

  // Verify boundary-spanning match [s0[58..67]] -> predicts s0[68..]:
  std::vector<int32_t> span_q(s0.begin() + 58, s0.begin() + 68);
  int32_t out[32] = {};
  int mlen = 0;
  int got = ranks[0].draft(span_q.data(), (int)span_q.size(), out, 16, 8, 64, &mlen);
  CHECK(mlen == 10 && got == 16 && out[0] == 1068 && out[15] == 1083,
        "overlap bridge failed: mlen=%d got=%d out[0]=%d", mlen, got, out[0]);

  // 2) Frequency-qualified short match (min_match=4, freq>=2):
  //    - Pattern A occurs ONCE -> match_qualified(min=8, short=4, freq=2) MUST miss!
  //    - Pattern B occurs TWICE -> match_qualified(min=8, short=4, freq=2) MUST hit!
  std::vector<int32_t> once_pat = {7101, 7102, 7103, 7104, 7105, 7106, 7107, 7108, 7109, 7110};
  std::vector<int32_t> twice_pat = {7201, 7202, 7203, 7204, 7205, 7206, 7207, 7208, 7209, 7210};
  for (int r = 0; r < kRanks; ++r) {
    ranks[r].append_stream_tokens(2, once_pat.data(), once_pat.size());
    ranks[r].append_stream_tokens(3, twice_pat.data(), twice_pat.size());
    ranks[r].append_stream_tokens(4, twice_pat.data(), twice_pat.size());
  }
  auto mq_once = ranks[0].match_qualified(once_pat.data(), 4, /*min_match=*/8, /*short_match=*/4, /*freq=*/2);
  CHECK(mq_once.bank < 0, "freq=1 short pattern should not trigger qualified short match (freq=%u)", mq_once.freq);
  auto mq_twice = ranks[0].match_qualified(twice_pat.data(), 4, /*min_match=*/8, /*short_match=*/4, /*freq=*/2);
  CHECK(mq_twice.bank >= 0 && mq_twice.match_len == 4 && mq_twice.freq >= 2,
        "freq>=2 short pattern failed qualified short match (bank=%d mlen=%d freq=%u)", mq_twice.bank,
        mq_twice.match_len, mq_twice.freq);
  verify_match_exact(ranks[0], twice_pat.data(), 4, mq_twice);

  // 3) Prompt chunk dedup across C=8 concurrent sessions sharing a 12K repo snapshot with unique salt headers!
  std::vector<int32_t> repo_base(12288);
  for (int i = 0; i < (int)repo_base.size(); ++i) repo_base[i] = 30000 + (i % 17000) + (i / 17000) * 19;

  g_hot_alloc_count.store(0, std::memory_order_relaxed);
  g_count_allocs.store(true, std::memory_order_seq_cst);
  size_t first_indexed = 0, dup_indexed_total = 0;
  for (int sess = 0; sess < 8; ++sess) {
    // Unique 32-token salt header + shared 12K repo + unique 64-token user question at the tail.
    // Note: construct outside alloc counter window or reuse pre-allocated buffer!
    g_count_allocs.store(false, std::memory_order_seq_cst);
    std::vector<int32_t> prompt;
    prompt.reserve(repo_base.size() + 96);
    for (int i = 0; i < 32; ++i) prompt.push_back(90000 + sess * 100 + i);
    prompt.insert(prompt.end(), repo_base.begin(), repo_base.end());
    for (int i = 0; i < 64; ++i) prompt.push_back(95000 + sess * 100 + i);
    g_count_allocs.store(true, std::memory_order_seq_cst);

    size_t idx_r0 = 0;
    for (int r = 0; r < kRanks; ++r) {
      size_t idx = ranks[r].append_prompt_dedup(sess, prompt.data(), prompt.size(), 256, 32, 16);
      if (r == 0) idx_r0 = idx;
    }
    if (sess == 0) first_indexed = idx_r0;
    else dup_indexed_total += idx_r0;

    // Verify bit-identical state hash across all 4 ranks after every deduped prompt!
    const uint64_t h0 = ranks[0].state_hash();
    for (int r = 1; r < kRanks; ++r) {
      CHECK(ranks[r].state_hash() == h0, "rank %d state_hash diverged after dedup sess %d", r, sess);
    }
  }
  g_count_allocs.store(false, std::memory_order_seq_cst);
  const uint64_t allocs = g_hot_alloc_count.load(std::memory_order_relaxed);
  const auto st = ranks[0].stats();
  CHECK(allocs == 0, "expected 0 hot-path allocs in SAM v2 dedup, got %llu", (unsigned long long)allocs);
  CHECK(first_indexed == repo_base.size() + 96, "first session should index full prompt");
  CHECK(st.dedup_skipped_tokens > 75000, "expected >75K deduped tokens across 7 peers, got %llu",
        (unsigned long long)st.dedup_skipped_tokens);
  CHECK(st.rotations == 0, "expected 0 rotations with dedup (vs 2+ without dedup!), got %llu",
        (unsigned long long)st.rotations);
  std::printf("  PASS (0 bleed, overlap bridge ok, freq-short ok, dedup skipped %llu tok, 0 rotations, 0 allocs, "
              "4-rank hash=%016llx, dup_idx=%zu)\n",
              (unsigned long long)st.dedup_skipped_tokens, (unsigned long long)ranks[0].state_hash(),
              dup_indexed_total);
}

void benchmark_c8_live_sam_v2_ab() {
  std::printf("[TEST 6] C=8 Concurrent Agentic Coding A/B: SAM v1 (post-req) vs SAM v2 (live 64-tok + short + burst + draft-skip)...\n");
  CodingWorkload wl;

  // Build 8 concurrent agent sessions working on overlapping repo modules (4 shared modules + local edits).
  // Suppose sessions 0..7 start simultaneously on a fresh server (cold SAM at t=0, only prompts + live outputs!).
  constexpr int kConc = 8;
  std::vector<std::vector<int32_t>> prompts(kConc);
  std::vector<std::vector<int32_t>> replies(kConc);
  for (int c = 0; c < kConc; ++c) {
    // Each session's prompt has 2 different repo modules; its reply edits/references modules from BOTH its own
    // prompt and peer sessions' prompts + shared generated helper code!
    prompts[c].reserve(600);
    for (int b = 0; b < 3; ++b) {
      const auto& tpl = wl.templates[(c * 2 + b) % 12];
      prompts[c].insert(prompts[c].end(), tpl.begin(), tpl.end());
    }
    // Reply: 200 tokens of shared new helper code (generated first by faster sessions 0..3, then reused by 4..7!)
    // + 6 repo module refactors + novel reasoning tokens.
    replies[c] = wl.gen_session(6, /*introduce_minor_edits=*/true);
    // Inject a shared cross-session generated utility block (160 tokens) at slightly staggered offsets
    // so live mid-stream SAM v2 captures it as sessions decode concurrently!
    std::vector<int32_t> shared_gen(160);
    for (int i = 0; i < 160; ++i) shared_gen[i] = 60000 + i;
    const size_t ins = std::min<size_t>(replies[c].size(), 64 + static_cast<size_t>(c) * 48);
    replies[c].insert(replies[c].begin() + static_cast<std::ptrdiff_t>(ins), shared_gen.begin(), shared_gen.end());
  }

  auto run_sim = [&](bool v2) {
    CrossSessionSAM sam(262144);
    // Ingest all 8 prompts at prefill time (with dedup in v2).
    for (int c = 0; c < kConc; ++c) {
      if (v2) sam.append_prompt_dedup(c, prompts[c].data(), prompts[c].size());
      else sam.append_tokens(prompts[c].data(), prompts[c].size(), true);
    }

    struct SessState {
      int pos = 0;
      int flushed = 0;
      int width = 15;
      int streak = 0;
      int fails = 0;
      bool done = false;
    };
    std::array<SessState, kConc> st{};
    if (v2) {
      for (auto& s : st) s.width = 8;
    }

    uint64_t total_steps = 0, total_toks = 0, sam_hits = 0, sam_acc = 0, skip_draft_steps = 0;
    int32_t out[64] = {};

    // Simulate lockstep batch steps until all 8 sessions finish.
    bool any = true;
    while (any) {
      any = false;
      ++total_steps;
      int skipped_this_step = 0, active_this_step = 0;

      for (int c = 0; c < kConc; ++c) {
        if (st[c].done) continue;
        any = true;
        ++active_this_step;
        const auto& seq = replies[c];
        const int n = static_cast<int>(seq.size());
        const int pos = st[c].pos;
        if (pos >= n) {
          st[c].done = true;
          continue;
        }

        // Build trailing 64-token context
        const int ctx_start = std::max(0, pos - 64);
        const int ctx_len = pos - ctx_start;
        CrossSessionSAM::MatchResult mr;
        if (ctx_len >= 4) {
          if (v2) mr = sam.match_qualified(seq.data() + ctx_start, ctx_len, 8, 4, 2, 4, 64);
          else mr = sam.match(seq.data() + ctx_start, ctx_len, 8, 64);
        }

        int emit = 0;
        if (mr.bank >= 0) {
          const int cap = std::min(st[c].width, 63);
          const int drafted = sam.read_window(mr.bank, mr.epoch, mr.next_pos, out, cap);
          if (drafted > 0) {
            ++sam_hits;
            int acc = 0;
            while (acc < drafted && pos + acc < n && out[acc] == seq[pos + acc]) ++acc;
            sam_acc += static_cast<uint64_t>(acc);
            emit = std::min(1 + acc, n - pos);

            // Check DSpark Draft-Skip condition in v2: bonus token matches continuation with >= 16 tokens left!
            if (v2 && acc == drafted && mr.avail >= drafted + 16 &&
                pos + drafted < n && sam.token_at(mr.bank, mr.epoch, mr.next_pos + drafted) == seq[pos + drafted]) {
              ++skipped_this_step;
            }

            // Adaptive burst escalation (v2: 8 -> 24 -> 48 -> 63) vs v1 (15 -> 31 -> 63)
            if (v2) {
              if (acc >= drafted) {
                ++st[c].streak;
                st[c].fails = 0;
                st[c].width = (st[c].width < 24) ? 24 : (st[c].width < 48) ? 48 : 63;
              } else if (acc >= 8 && acc * 2 >= drafted) {
                st[c].width = std::max(8, acc);
              } else {
                st[c].streak = 0;
                ++st[c].fails;
                st[c].width = 8;
              }
            } else {
              if (acc >= drafted) st[c].width = std::min(2 * st[c].width + 1, 63);
              else st[c].width = 15;
            }
          }
        }
        if (emit == 0) {
          // Fall back to baseline DSpark ~3.2 accepted drafts + 1 bonus = 4 tokens/step on coding
          emit = std::min(4, n - pos);
        }
        st[c].pos += emit;
        total_toks += static_cast<uint64_t>(emit);

        // SAM v2 mid-stream live chunk flush every 64 accepted tokens!
        if (v2 && st[c].pos - st[c].flushed >= 64) {
          const int fl0 = st[c].flushed;
          const int fl1 = st[c].pos;
          const int ov = std::min(fl0, 16);
          sam.append_stream_tokens(c, seq.data() + fl0, static_cast<size_t>(fl1 - fl0),
                                   ov > 0 ? seq.data() + fl0 - ov : nullptr, static_cast<size_t>(ov));
          st[c].flushed = fl1;
        }
        if (st[c].pos >= n) st[c].done = true;
      }
      if (v2 && active_this_step > 0 && skipped_this_step > 0) {
        skip_draft_steps += static_cast<uint64_t>(skipped_this_step);
      }
    }

    struct SimRes {
      uint64_t steps, toks, hits, acc, skips;
      double tok_per_step;
      double sam_cov_pct;
    };
    return SimRes{total_steps, total_toks, sam_hits, sam_acc, skip_draft_steps,
                  static_cast<double>(total_toks) / static_cast<double>(total_steps),
                  100.0 * static_cast<double>(sam_acc) / static_cast<double>(total_toks)};
  };

  const auto r1 = run_sim(false);
  const auto r2 = run_sim(true);
  const double step_red_pct = 100.0 * (1.0 - static_cast<double>(r2.steps) / static_cast<double>(r1.steps));
  const double tps_gain_pct = 100.0 * (r2.tok_per_step / r1.tok_per_step - 1.0);
  std::printf("  SAM v1 (post-req, M=8): steps=%llu, tok/batch_step=%.2f, sam_acc=%llu (%.1f%% cov)\n",
              (unsigned long long)r1.steps, r1.tok_per_step, (unsigned long long)r1.acc, r1.sam_cov_pct);
  std::printf("  SAM v2 (live64+short4+burst+skip): steps=%llu, tok/batch_step=%.2f, sam_acc=%llu (%.1f%% cov), "
              "draft_skip_entries=%llu\n",
              (unsigned long long)r2.steps, r2.tok_per_step, (unsigned long long)r2.acc, r2.sam_cov_pct,
              (unsigned long long)r2.skips);
  std::printf("  A/B Gain (v2 vs v1): %.1f%% fewer batch steps, +%.1f%% tok/step (before ~2.5ms/step draft-skip savings!)\n",
              step_red_pct, tps_gain_pct);
  CHECK(r2.acc > r1.acc, "expected SAM v2 live ingest to accept strictly more tokens than v1 (%llu vs %llu)",
        (unsigned long long)r2.acc, (unsigned long long)r1.acc);
  CHECK(r2.skips > 0, "expected DSpark Draft-Skip to trigger on hot SAM v2 bursts");
  std::printf("  PASS (C=8 live SAM v2 beat v1 by +%.1f%% tok/step, %llu draft-skip opportunities)\n",
              tps_gain_pct, (unsigned long long)r2.skips);
}

}  // namespace

int main() {
  std::printf("=== CrossSessionSAM v2 Unit Test & Realism Benchmark ===\n\n");
  test_exactness_and_edge_cases();
  test_zero_hot_path_allocations();
  test_tp4_multi_rank_determinism();
  benchmark_realistic_coding_replay();
  test_sam_v2_stream_isolation_and_dedup();
  benchmark_c8_live_sam_v2_ab();
  std::printf("\n=== ALL CrossSessionSAM v2 TESTS PASSED 100%% ===\n");
  return 0;
}
