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

}  // namespace

int main() {
  std::printf("=== CrossSessionSAM Unit Test & Realism Benchmark ===\n\n");
  test_exactness_and_edge_cases();
  test_zero_hot_path_allocations();
  test_tp4_multi_rank_determinism();
  benchmark_realistic_coding_replay();
  std::printf("\n=== ALL CrossSessionSAM TESTS PASSED 100%% ===\n");
  return 0;
}
