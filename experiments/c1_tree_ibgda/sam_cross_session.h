// Deterministic Bounded-Memory Cross-Session Suffix Automaton (SAM v2) for Lossless Speculative Drafting.
//
// Designed for TP=4 multi-rank lockstep execution (dsgb10 / DeepSeek-V4.1-Flash-1214 on 4x DGX Spark GB10):
//   - Two-bank fixed-arena Generalized Suffix Automaton (GSAM) with bounded ring capacity (e.g., 256K-512K tokens).
//   - Zero dynamic heap allocations after construction (O(1) generation-stamped bank reset on rollover).
//   - O(1) amortized token append; O(match_len) linear-time longest-suffix lookup (< 1 us typical).
//   - Session-boundary and negative-token (vision placeholder) safe: drafts never cross session boundaries.
//   - Recency + frequency aware (tracks last_pos, prev_pos, first_pos, freq per state + prefers active bank).
//   - SAM v2 upgrades (backward-compatible with v0.4.0):
//       * Stream-ID-aware live chunk ingestion (append_stream_tokens) with boundary overlap preservation so
//         concurrent C=8 sessions never bleed tokens across session boundaries while sharing live outputs!
//       * Exact verbatim prompt chunk deduplication (append_prompt_dedup): prevents concurrent shared-repo
//         sessions from thrashing the 2-bank ring with duplicate 12K-64K codebases.
//       * Frequency-qualified short suffix matching (match_qualified, min_match=4..7 for code idioms/syntax).
//   - 100% deterministic across independent ranks: no randomness, no wall-clock dependence, no pointer hashing;
//     exposes O(1) rolling 64-bit state_hash() so all TP ranks can verify lockstep agreement.
//
// Header-only C++20.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsgb10 {

class CrossSessionSAM {
 public:
  static constexpr size_t kDefaultCapacity = 262144;  // 256K tokens total (2 x 128K banks)
  static constexpr size_t kMinCapacity = 2048;        // 2 x 1024 banks minimum
  static constexpr int kDefaultMaxBack = 64;          // suffix search window (matches CopyIndex::kBack)
  static constexpr int kDefaultMinMatch = 8;          // default minimum suffix match length
  static constexpr int kMinShortMatch = 4;            // minimum qualified short suffix match (code syntax/idents)
  static constexpr int kMaxRecencyWalk = 8;           // bounded O(1) suffix-link recency/freq propagation

  struct MatchResult {
    int bank = -1;       // 0 or 1, -1 on miss
    uint32_t epoch = 0;  // bank epoch at match time (guards streaming cursors against rollover)
    int next_pos = -1;   // index in bank's token buffer of the first predicted next token
    int match_len = 0;   // number of trailing context tokens matched
    int avail = 0;       // consecutive valid (>= 0) continuation tokens available from next_pos (up to 64)
    uint32_t freq = 0;   // SAM v2: observed occurrence count of the matched state in this bank
  };

  struct Stats {
    size_t capacity_tokens = 0;
    size_t bank_capacity = 0;
    size_t active_tokens = 0;
    size_t prev_tokens = 0;
    size_t active_states = 0;
    size_t prev_states = 0;
    size_t active_edges = 0;
    size_t prev_edges = 0;
    uint64_t total_tokens = 0;
    uint64_t total_separators = 0;
    uint64_t rotations = 0;
    uint64_t dedup_skipped_tokens = 0;
    size_t approx_bytes = 0;
  };

  explicit CrossSessionSAM(size_t capacity_tokens = kDefaultCapacity) {
    if (capacity_tokens < kMinCapacity) capacity_tokens = kMinCapacity;
    // Split into 2 equal banks; keep bank_cap even and >= 1024.
    const size_t bank_cap = std::max<size_t>(1024, (capacity_tokens + 1) / 2);
    capacity_tokens_ = bank_cap * 2;
    banks_[0].init(bank_cap);
    banks_[1].init(bank_cap);
    active_ = 0;
    last_stream_id_ = -1;
    total_tokens_ = 0;
    total_separators_ = 0;
    rotations_ = 0;
    dedup_skipped_tokens_ = 0;
    state_hash_ = kHashInit ^ static_cast<uint64_t>(capacity_tokens_);
  }

  // Non-copyable by default (large fixed arenas), movable.
  CrossSessionSAM(const CrossSessionSAM&) = delete;
  CrossSessionSAM& operator=(const CrossSessionSAM&) = delete;
  CrossSessionSAM(CrossSessionSAM&&) noexcept = default;
  CrossSessionSAM& operator=(CrossSessionSAM&&) noexcept = default;

  // Reset both banks in O(1) without freeing/reallocating arena memory.
  void clear() noexcept {
    banks_[0].reset();
    banks_[1].reset();
    active_ = 0;
    last_stream_id_ = -1;
    total_tokens_ = 0;
    total_separators_ = 0;
    rotations_ = 0;
    dedup_skipped_tokens_ = 0;
    state_hash_ = kHashInit ^ static_cast<uint64_t>(capacity_tokens_);
  }

  // Insert a session boundary sentinel (-1) and reset GSAM cursor to root.
  // Never allocates on heap.
  void append_separator() noexcept {
    last_stream_id_ = -1;
    Bank& b = banks_[active_];
    if (b.needs_rotate()) rotate();
    Bank& cur = banks_[active_];
    // Avoid emitting duplicate consecutive separators at the very start or back-to-back.
    if (cur.len() > 0 && cur.token_at(cur.len() - 1) >= 0) {
      cur.append_sep();
      ++total_separators_;
      mix_state_hash(0xFFFFFFFFULL, 1);
    } else {
      cur.reset_cursor();
    }
  }

  // Append a single token. Negative tokens (e.g. vision image placeholders) act as separators.
  // O(1) amortized, zero heap allocations.
  void append_token(int32_t tok) noexcept {
    if (tok < 0) {
      append_separator();
      return;
    }
    if (banks_[active_].needs_rotate()) rotate();
    if (!banks_[active_].extend(tok)) {
      // Defensive fallback if an extreme state clone approached the edge arena ceiling.
      rotate();
      banks_[active_].extend(tok);
    }
    ++total_tokens_;
    mix_state_hash(static_cast<uint32_t>(tok), 0);
  }

  // Append a span of tokens. If `with_separator` is true, inserts a session boundary first.
  void append_tokens(const int32_t* tokens, size_t count, bool with_separator = false) noexcept {
    if (with_separator) append_separator();
    if (!tokens || count == 0) return;
    for (size_t i = 0; i < count; ++i) append_token(tokens[i]);
  }

  // SAM v2: Stream-ID-aware live chunk ingestion for concurrent C=1..16 decoding.
  // - If `stream_id == last_stream_id_`, appends contiguously (zero boundary overhead).
  // - If `stream_id != last_stream_id_`, inserts a session separator so concurrent slots never bleed
  //   into each other, optionally prepending `overlap_ctx[0..overlap_len)` (e.g. 16 trailing tokens from
  //   the same session) so suffix matches crossing chunk boundaries are preserved.
  // Zero heap allocations, 100% deterministic across TP=4 ranks.
  void append_stream_tokens(int32_t stream_id, const int32_t* tokens, size_t count,
                            const int32_t* overlap_ctx = nullptr, size_t overlap_len = 0) noexcept {
    if (!tokens || count == 0) return;
    if (stream_id < 0 || stream_id != last_stream_id_) {
      append_separator();
      if (overlap_ctx && overlap_len > 0) {
        for (size_t i = 0; i < overlap_len; ++i) append_token(overlap_ctx[i]);
      }
      last_stream_id_ = stream_id;
    }
    for (size_t i = 0; i < count; ++i) append_token(tokens[i]);
  }

  // SAM v2: Exact verbatim chunk deduplication for long shared-codebase prompts (e.g. C=8 agents reading
  // the same 12K-64K repo snapshot with different system headers/salts).
  // Checks each `chunk_len`-token slice via exact length-`probe_len` SAM lookup + full token-by-token
  // verification (zero false positives, 100% deterministic across TP=4 ranks, zero heap allocations).
  // Returns the number of newly indexed tokens (excluding overlap bridge tokens).
  size_t append_prompt_dedup(int32_t stream_id, const int32_t* tokens, size_t count, int chunk_len = 256,
                             int probe_len = 32, int bridge_overlap = 16) noexcept {
    if (!tokens || count == 0) return 0;
    if (chunk_len < 64) chunk_len = 64;
    if (probe_len < 16) probe_len = 16;
    if (probe_len > chunk_len) probe_len = chunk_len;
    if (bridge_overlap < 0) bridge_overlap = 0;
    if (bridge_overlap > probe_len) bridge_overlap = probe_len;

    // Short prompts or empty SAM: direct contiguous stream ingest.
    if (count < static_cast<size_t>(chunk_len) || total_tokens_ < static_cast<uint64_t>(chunk_len)) {
      append_stream_tokens(stream_id, tokens, count);
      return count;
    }

    size_t indexed = 0;
    bool contiguous = false;
    size_t pos = 0;
    while (pos < count) {
      const size_t rem = count - pos;
      const int blen = static_cast<int>(std::min<size_t>(rem, static_cast<size_t>(chunk_len)));
      bool is_dup = false;

      if (blen >= probe_len && has_no_negative(tokens + pos, probe_len)) {
        // Check if the block's leading `probe_len` tokens exist in either bank with an exact verbatim
        // `blen`-token match (guarantees zero false positives and preserves every sub-string in the block).
        const MatchResult mr = match(tokens + pos, probe_len, probe_len, probe_len);
        if (mr.bank >= 0 && mr.match_len == probe_len) {
          const int start_pos = mr.next_pos - probe_len;
          if (start_pos >= 0 && banks_[mr.bank].exact_equal(start_pos, tokens + pos, blen)) {
            is_dup = true;
          }
        }
      }

      if (is_dup) {
        dedup_skipped_tokens_ += static_cast<uint64_t>(blen);
        contiguous = false;
        last_stream_id_ = -1;
      } else {
        if (!contiguous) {
          const size_t ov = std::min<size_t>(pos, static_cast<size_t>(bridge_overlap));
          append_separator();
          if (ov > 0) {
            for (size_t i = pos - ov; i < pos; ++i) append_token(tokens[i]);
          }
          last_stream_id_ = stream_id;
          contiguous = true;
        }
        for (int i = 0; i < blen; ++i) append_token(tokens[pos + static_cast<size_t>(i)]);
        indexed += static_cast<size_t>(blen);
      }
      pos += static_cast<size_t>(blen);
    }
    return indexed;
  }

  // Find the longest matching suffix of `ctx[0 .. ctx_len)` across both banks (active preferred on ties).
  // Guarantees at least 1 valid (>= 0) continuation token exists at `res.next_pos`.
  // O(min(ctx_len, max_back)) time, zero heap allocations.
  MatchResult match(const int32_t* ctx, int ctx_len, int min_match = kDefaultMinMatch,
                    int max_back = kDefaultMaxBack) const noexcept {
    MatchResult best;
    if (!ctx || ctx_len <= 0 || min_match < 1) return best;
    if (max_back < min_match) max_back = min_match;
    const int start = std::max(0, ctx_len - max_back);
    const int32_t* sub = ctx + start;
    const int sub_len = ctx_len - start;
    if (sub_len < min_match) return best;

    const int b0 = active_;
    const int b1 = active_ ^ 1;

    // Query active bank first (most recent sessions).
    int pos0 = -1, len0 = 0;
    uint32_t freq0 = 0;
    if (banks_[b0].len() > min_match) {
      len0 = banks_[b0].find_longest_suffix(sub, sub_len, min_match, &pos0, &freq0);
    }
    if (len0 >= min_match && pos0 >= 0) {
      best.bank = b0;
      best.epoch = banks_[b0].epoch();
      best.next_pos = pos0 + 1;
      best.match_len = len0;
      best.freq = freq0;
      best.avail = banks_[b0].count_continuation(best.next_pos, 64);
      // Early-exit if active bank achieved maximal possible suffix length with solid continuation.
      if (len0 == sub_len && best.avail >= 8) {
        return best;
      }
    }

    // Query previous bank if it can beat len0, OR on exact max-length ties when active bank has very
    // short continuation (< 8 tokens) and previous bank holds a longer continuation.
    const bool allow_tie_upgrade = (best.bank >= 0 && best.avail < 8);
    const int need = allow_tie_upgrade ? len0 : std::max(min_match, len0 + 1);
    if (banks_[b1].len() > need) {
      int pos1 = -1;
      uint32_t freq1 = 0;
      const int len1 = banks_[b1].find_longest_suffix(sub, sub_len, need, &pos1, &freq1);
      if (len1 >= need && pos1 >= 0) {
        const int avail1 = banks_[b1].count_continuation(pos1 + 1, 64);
        const bool strictly_longer = (len1 > best.match_len);
        const bool better_tie =
            (len1 == best.match_len && allow_tie_upgrade && (avail1 > best.avail || (avail1 == best.avail && freq1 > best.freq)));
        if (strictly_longer || better_tie) {
          best.bank = b1;
          best.epoch = banks_[b1].epoch();
          best.next_pos = pos1 + 1;
          best.match_len = len1;
          best.freq = freq1;
          best.avail = avail1;
        }
      }
    }
    return best;
  }

  // SAM v2: Confidence-qualified short-match query for coding identifiers / syntax / tool schemas.
  // - Any match with match_len >= min_match is always accepted (backward-compatible with v0.4.0).
  // - Shorter matches in [short_match, min_match) are accepted ONLY when the matched state occurred
  //   at least `short_min_freq` times (e.g. >= 2) AND has at least `short_min_avail` continuation tokens.
  MatchResult match_qualified(const int32_t* ctx, int ctx_len, int min_match = kDefaultMinMatch,
                              int short_match = kMinShortMatch, uint32_t short_min_freq = 2,
                              int short_min_avail = 4, int max_back = kDefaultMaxBack) const noexcept {
    if (short_match >= min_match || short_match < kMinShortMatch) {
      return match(ctx, ctx_len, min_match, max_back);
    }
    MatchResult mr = match(ctx, ctx_len, short_match, max_back);
    if (mr.bank < 0) return mr;
    if (mr.match_len >= min_match) return mr;
    if (mr.match_len >= short_match && mr.freq >= short_min_freq && mr.avail >= short_min_avail) return mr;
    return MatchResult{};
  }

  // Convenience one-shot draft API: match longest suffix of `ctx` and write up to `max_draft` tokens.
  // Optionally writes the matched suffix length into `*out_match_len`.
  int draft(const int32_t* ctx, int ctx_len, int32_t* out_draft, int max_draft, int min_match = kDefaultMinMatch,
            int max_back = kDefaultMaxBack, int* out_match_len = nullptr) const noexcept {
    if (out_match_len) *out_match_len = 0;
    if (!out_draft || max_draft <= 0) return 0;
    const MatchResult m = match(ctx, ctx_len, min_match, max_back);
    if (m.bank < 0) return 0;
    if (out_match_len) *out_match_len = m.match_len;
    return read_window(m.bank, m.epoch, m.next_pos, out_draft, max_draft);
  }

  // O(1) streaming cursor check for CopySrc::feed(): returns token at `pos` in `bank` if epoch still matches
  // and `pos` is in bounds, else -1.
  int32_t token_at(int bank, uint32_t epoch, int pos) const noexcept {
    if (bank < 0 || bank > 1 || pos < 0) return -1;
    const Bank& b = banks_[bank];
    if (b.epoch() != epoch || pos >= b.len()) return -1;
    return b.token_at(pos);
  }

  // Copy up to `cap` valid (>= 0) continuation tokens starting at `pos` in `bank` (guarded by `epoch`).
  int read_window(int bank, uint32_t epoch, int pos, int32_t* out, int cap) const noexcept {
    if (bank < 0 || bank > 1 || pos < 0 || !out || cap <= 0) return 0;
    const Bank& b = banks_[bank];
    if (b.epoch() != epoch || pos >= b.len()) return 0;
    const int lim = b.len();
    const int32_t* toks = b.tokens();
    int n = 0;
    while (n < cap && pos + n < lim && toks[pos + n] >= 0) {
      out[n] = toks[pos + n];
      ++n;
    }
    return n;
  }

  // Deterministic 64-bit state hash across all appended tokens, separators, and bank rotations.
  uint64_t state_hash() const noexcept { return state_hash_; }

  uint64_t total_tokens() const noexcept { return total_tokens_; }
  uint64_t rotations() const noexcept { return rotations_; }
  uint64_t dedup_skipped_tokens() const noexcept { return dedup_skipped_tokens_; }
  size_t capacity_tokens() const noexcept { return capacity_tokens_; }
  int32_t last_stream_id() const noexcept { return last_stream_id_; }

  Stats stats() const noexcept {
    const Bank& a = banks_[active_];
    const Bank& p = banks_[active_ ^ 1];
    Stats s;
    s.capacity_tokens = capacity_tokens_;
    s.bank_capacity = a.capacity();
    s.active_tokens = static_cast<size_t>(a.len());
    s.prev_tokens = static_cast<size_t>(p.len());
    s.active_states = static_cast<size_t>(a.num_states());
    s.prev_states = static_cast<size_t>(p.num_states());
    s.active_edges = static_cast<size_t>(a.num_edges());
    s.prev_edges = static_cast<size_t>(p.num_edges());
    s.total_tokens = total_tokens_;
    s.total_separators = total_separators_;
    s.rotations = rotations_;
    s.dedup_skipped_tokens = dedup_skipped_tokens_;
    s.approx_bytes = a.approx_bytes() + p.approx_bytes();
    return s;
  }

 private:
  static constexpr uint64_t kHashInit = 0x9E3779B97F4A7C15ULL;

  static inline uint64_t splitmix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
  }

  static inline size_t next_pow2(size_t v) noexcept {
    size_t p = 1;
    while (p < v) p <<= 1;
    return p;
  }

  static inline bool has_no_negative(const int32_t* p, int n) noexcept {
    for (int i = 0; i < n; ++i) {
      if (p[i] < 0) return false;
    }
    return true;
  }

  void mix_state_hash(uint64_t val, uint64_t tag) noexcept {
    const uint64_t w = (tag << 56) ^ (static_cast<uint64_t>(active_) << 48) ^ val;
    state_hash_ = splitmix64(state_hash_ ^ w);
  }

  void rotate() noexcept {
    active_ ^= 1;
    banks_[active_].reset();
    ++rotations_;
    mix_state_hash(rotations_, 2);
  }

  // One fixed-arena Generalized Suffix Automaton bank.
  class Bank {
   public:
    struct State {
      int32_t len = 0;
      int32_t link = -1;
      int32_t first_pos = -1;
      int32_t prev_pos = -1;
      int32_t last_pos = -1;
      int32_t head_edge = -1;
      uint32_t freq = 1;  // SAM v2: bounded occurrence count for confidence-qualified short matches
    };

    struct Edge {
      int32_t tok = -1;
      int32_t to = -1;
      int32_t next_edge = -1;
    };

    struct HtEntry {
      uint64_t key = 0;
      int32_t edge_idx = -1;
      uint32_t gen = 0;
    };

    void init(size_t cap_tokens) {
      cap_ = static_cast<int>(cap_tokens);
      // Blumer/GSAM upper bounds: |V| <= 2n, |E| <= 3n; add slack for safe rotation thresholds.
      max_states_ = 2 * cap_ + 32;
      max_edges_ = 4 * cap_ + 64;
      const size_t ht_size = next_pow2(static_cast<size_t>(cap_) * 6);
      ht_mask_ = static_cast<uint32_t>(ht_size - 1);

      tokens_.assign(static_cast<size_t>(cap_), -1);
      states_.resize(static_cast<size_t>(max_states_));
      edges_.resize(static_cast<size_t>(max_edges_));
      ht_.assign(ht_size, HtEntry{});
      ht_gen_ = 0;
      epoch_ = 0;
      reset();
    }

    // O(1) reset using generation stamping (zero dynamic allocations).
    void reset() noexcept {
      ++ht_gen_;
      if (ht_gen_ == 0) {
        ht_gen_ = 1;
        std::fill(ht_.begin(), ht_.end(), HtEntry{});
      }
      ++epoch_;
      len_ = 0;
      num_states_ = 1;
      num_edges_ = 0;
      last_ = 0;
      states_[0] = State{0, -1, -1, -1, -1, -1, 0};
    }

    bool needs_rotate() const noexcept {
      // Leave proportional headroom so a single extend() + clone never hits arena limits (even at small capacities).
      const int edge_guard = std::min(1024, std::max(64, cap_ / 4));
      return len_ >= cap_ || num_states_ + 4 >= max_states_ || num_edges_ + edge_guard >= max_edges_;
    }

    void reset_cursor() noexcept { last_ = 0; }

    void append_sep() noexcept {
      if (len_ < cap_) tokens_[len_++] = -1;
      last_ = 0;
    }

    // Online Generalized Suffix Automaton extension for a non-negative token `tok`.
    // Returns false only if an extreme clone would exceed the fixed edge arena.
    bool extend(int32_t tok) noexcept {
      if (len_ >= cap_ || num_states_ + 2 >= max_states_) return false;
      const int pos = len_;

      // GSAM check: if `last_` already has a transition on `tok`, reuse or split it without duplicating states.
      const int existing_edge = find_edge(last_, tok);
      if (existing_edge >= 0) {
        const int q = edges_[existing_edge].to;
        if (states_[last_].len + 1 == states_[q].len) {
          tokens_[len_++] = tok;
          last_ = q;
          update_recency(last_, pos);
          return true;
        }
        const int clone = clone_state(q, states_[last_].len + 1, pos);
        if (clone < 0) return false;
        tokens_[len_++] = tok;
        int p = last_;
        while (p != -1) {
          const int e = find_edge(p, tok);
          if (e < 0 || edges_[e].to != q) break;
          edges_[e].to = clone;
          p = states_[p].link;
        }
        states_[q].link = clone;
        last_ = clone;
        update_recency(states_[last_].link, pos);
        return true;
      }

      const int cur = num_states_++;
      states_[cur] = State{states_[last_].len + 1, 0, pos, -1, pos, -1, 1};
      int p = last_;
      while (p != -1) {
        const int e = find_edge(p, tok);
        if (e >= 0) break;
        if (!add_edge(p, tok, cur)) {
          // Roll back state count (caller will rotate and retry cleanly).
          --num_states_;
          return false;
        }
        p = states_[p].link;
      }

      if (p == -1) {
        states_[cur].link = 0;
      } else {
        const int pe = find_edge(p, tok);
        const int q = edges_[pe].to;
        if (states_[p].len + 1 == states_[q].len) {
          states_[cur].link = q;
        } else {
          const int clone = clone_state(q, states_[p].len + 1, pos);
          if (clone < 0) {
            // Arena full during extreme clone; caller will rotate and retry.
            return false;
          }
          while (p != -1) {
            const int e = find_edge(p, tok);
            if (e < 0 || edges_[e].to != q) break;
            edges_[e].to = clone;
            p = states_[p].link;
          }
          states_[q].link = clone;
          states_[cur].link = clone;
        }
      }

      tokens_[len_++] = tok;
      last_ = cur;
      update_recency(states_[cur].link, pos);
      return true;
    }

    // Linear-time O(sub_len) longest-suffix match returning matched length (>= min_match), end position `*out_pos`
    // such that `tokens_[*out_pos + 1] >= 0` (guaranteed continuation), and state frequency `*out_freq`.
    // Returns 0 on miss.
    int find_longest_suffix(const int32_t* sub, int sub_len, int min_match, int* out_pos,
                            uint32_t* out_freq = nullptr) const noexcept {
      int v = 0;
      int l = 0;
      for (int i = 0; i < sub_len; ++i) {
        const int32_t tok = sub[i];
        if (tok < 0) {
          v = 0;
          l = 0;
          continue;
        }
        int e = find_edge(v, tok);
        while (v != 0 && e < 0) {
          v = states_[v].link;
          l = states_[v].len;
          e = find_edge(v, tok);
        }
        if (e >= 0) {
          v = edges_[e].to;
          ++l;
        } else {
          v = 0;
          l = 0;
        }
      }

      // Walk suffix links if the longest match sits at a session boundary / end-of-bank with no continuation.
      while (v > 0 && l >= min_match) {
        const int pos = pick_valid_pos(states_[v]);
        if (pos >= 0) {
          *out_pos = pos;
          if (out_freq) *out_freq = states_[v].freq;
          return l;
        }
        v = states_[v].link;
        l = (v >= 0) ? states_[v].len : 0;
      }
      return 0;
    }

    int count_continuation(int next_pos, int cap) const noexcept {
      int n = 0;
      while (n < cap && next_pos + n < len_ && tokens_[next_pos + n] >= 0) ++n;
      return n;
    }

    bool exact_equal(int start_pos, const int32_t* seq, int n) const noexcept {
      if (start_pos < 0 || n <= 0 || start_pos + n > len_) return false;
      return std::memcmp(tokens_.data() + start_pos, seq, static_cast<size_t>(n) * sizeof(int32_t)) == 0;
    }

    int len() const noexcept { return len_; }
    size_t capacity() const noexcept { return static_cast<size_t>(cap_); }
    int num_states() const noexcept { return num_states_; }
    int num_edges() const noexcept { return num_edges_; }
    uint32_t epoch() const noexcept { return epoch_; }
    int32_t token_at(int pos) const noexcept { return tokens_[pos]; }
    const int32_t* tokens() const noexcept { return tokens_.data(); }

    size_t approx_bytes() const noexcept {
      return tokens_.size() * sizeof(int32_t) + states_.size() * sizeof(State) + edges_.size() * sizeof(Edge) +
             ht_.size() * sizeof(HtEntry);
    }

   private:
    static inline uint64_t make_key(int32_t state, int32_t tok) noexcept {
      return (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) | static_cast<uint32_t>(tok);
    }

    inline int find_edge(int32_t state, int32_t tok) const noexcept {
      const uint64_t key = make_key(state, tok);
      uint32_t idx = static_cast<uint32_t>(splitmix64(key)) & ht_mask_;
      for (;;) {
        const HtEntry& e = ht_[idx];
        if (e.gen != ht_gen_) return -1;
        if (e.key == key) return e.edge_idx;
        idx = (idx + 1u) & ht_mask_;
      }
    }

    inline bool add_edge(int32_t state, int32_t tok, int32_t to) noexcept {
      if (num_edges_ >= max_edges_) return false;
      const int eidx = num_edges_++;
      edges_[eidx] = Edge{tok, to, states_[state].head_edge};
      states_[state].head_edge = eidx;

      const uint64_t key = make_key(state, tok);
      uint32_t idx = static_cast<uint32_t>(splitmix64(key)) & ht_mask_;
      for (;;) {
        HtEntry& slot = ht_[idx];
        if (slot.gen != ht_gen_) {
          slot.key = key;
          slot.edge_idx = eidx;
          slot.gen = ht_gen_;
          return true;
        }
        idx = (idx + 1u) & ht_mask_;
      }
    }

    int clone_state(int q, int new_len, int pos) noexcept {
      if (num_states_ >= max_states_) return -1;
      // Count q's edges to ensure clone fits before mutating ht_.
      int deg = 0;
      for (int e = states_[q].head_edge; e >= 0; e = edges_[e].next_edge) ++deg;
      if (num_edges_ + deg >= max_edges_) return -1;

      const int clone = num_states_++;
      const State& sq = states_[q];
      const uint32_t next_freq = sq.freq < 0xFFFFFFFEu ? sq.freq + 1u : sq.freq;
      states_[clone] = State{new_len, sq.link, sq.first_pos, sq.last_pos, pos, -1, next_freq};
      for (int e = sq.head_edge; e >= 0; e = edges_[e].next_edge) {
        if (!add_edge(clone, edges_[e].tok, edges_[e].to)) return -1;
      }
      return clone;
    }

    void update_recency(int v, int pos) noexcept {
      for (int steps = 0; v > 0 && steps < kMaxRecencyWalk; ++steps) {
        State& s = states_[v];
        if (s.last_pos != pos) {
          if (s.last_pos >= 0) s.prev_pos = s.last_pos;
          s.last_pos = pos;
          if (s.freq < 0xFFFFFFFEu) ++s.freq;
        }
        v = s.link;
      }
    }

    inline bool has_continuation(int pos) const noexcept {
      return pos >= 0 && pos + 1 < len_ && tokens_[pos + 1] >= 0;
    }

    inline int pick_valid_pos(const State& s) const noexcept {
      if (has_continuation(s.last_pos)) return s.last_pos;
      if (has_continuation(s.prev_pos)) return s.prev_pos;
      if (has_continuation(s.first_pos)) return s.first_pos;
      return -1;
    }

    int cap_ = 0;
    int max_states_ = 0;
    int max_edges_ = 0;
    uint32_t ht_mask_ = 0;
    uint32_t ht_gen_ = 0;
    uint32_t epoch_ = 0;
    int len_ = 0;
    int num_states_ = 0;
    int num_edges_ = 0;
    int last_ = 0;

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<HtEntry> ht_;
  };

  size_t capacity_tokens_ = 0;
  std::array<Bank, 2> banks_;
  int active_ = 0;
  int32_t last_stream_id_ = -1;
  uint64_t total_tokens_ = 0;
  uint64_t total_separators_ = 0;
  uint64_t rotations_ = 0;
  uint64_t dedup_skipped_tokens_ = 0;
  uint64_t state_hash_ = kHashInit;
};

}  // namespace dsgb10
