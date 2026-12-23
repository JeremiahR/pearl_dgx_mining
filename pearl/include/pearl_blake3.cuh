#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace pearl {

// BLAKE3 IV and domain separation flags (matching pearl-blake3/src/hasher.rs)
static constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

constexpr uint32_t B3F_CHUNK_START = 1u;
constexpr uint32_t B3F_CHUNK_END = 2u;
constexpr uint32_t B3F_PARENT = 4u;
constexpr uint32_t B3F_ROOT = 8u;
constexpr uint32_t B3F_KEYED_HASH = 16u;
constexpr uint32_t B3F_SINGLE_BLOCK_KEYED = B3F_CHUNK_START | B3F_CHUNK_END | B3F_ROOT | B3F_KEYED_HASH;  // 27

template <uint32_t N>
__device__ __host__ __forceinline__ constexpr uint32_t rotr32_const(uint32_t x) {
  if (std::is_constant_evaluated()) {
    return (x >> N) | (x << (32u - N));
  }
#ifdef __CUDA_ARCH__
#ifdef PEARL_BLAKE3_PRMT_ROTR
  if constexpr (N == 16u) return __byte_perm(x, x, 0x1032u);
  if constexpr (N == 8u) return __byte_perm(x, x, 0x0321u);
#endif
  return __funnelshift_r(x, x, N);
#else
  return (x >> N) | (x << (32u - N));
#endif
}

__device__ __host__ __forceinline__ constexpr uint32_t rotr32(uint32_t x, uint32_t n) {
  if (std::is_constant_evaluated()) {
    return (x >> n) | (x << (32u - n));
  }
#ifdef __CUDA_ARCH__
  return __funnelshift_r(x, x, n);
#else
  return (x >> n) | (x << (32u - n));
#endif
}

// Quarter-round G: compiles on Blackwell sm_121a to the hardware minimum of 12 SASS insns:
//   2x IADD3 + 2x IADD + 4x LOP3.LUT + 4x SHF.L.W.U32.HI (or 2x PRMT + 2x SHF).
__device__ __host__ __forceinline__ constexpr void b3_g(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t mx, uint32_t my) {
  a = a + b + mx;
  d = rotr32_const<16u>(d ^ a);
  c = c + d;
  b = rotr32_const<12u>(b ^ c);
  a = a + b + my;
  d = rotr32_const<8u>(d ^ a);
  c = c + d;
  b = rotr32_const<7u>(b ^ c);
}

// Compile-time message-schedule round template: indexes block_words[16] directly without
// copying block_words into a second m[16] array or materializing b3_permute's t[16] temp array.
template <int I0, int I1, int I2, int I3, int I4, int I5, int I6, int I7,
          int I8, int I9, int I10, int I11, int I12, int I13, int I14, int I15>
__device__ __host__ __forceinline__ constexpr void b3_round_sched(
    uint32_t v[16], const uint32_t m[16]) {
  b3_g(v[0], v[4], v[8],  v[12], m[I0],  m[I1]);
  b3_g(v[1], v[5], v[9],  v[13], m[I2],  m[I3]);
  b3_g(v[2], v[6], v[10], v[14], m[I4],  m[I5]);
  b3_g(v[3], v[7], v[11], v[15], m[I6],  m[I7]);
  b3_g(v[0], v[5], v[10], v[15], m[I8],  m[I9]);
  b3_g(v[1], v[6], v[11], v[12], m[I10], m[I11]);
  b3_g(v[2], v[7], v[8],  v[13], m[I12], m[I13]);
  b3_g(v[3], v[4], v[9],  v[14], m[I14], m[I15]);
}

// Full 7-round BLAKE3 compression (alias-safe for cv == out and block_words == out).
// Constexpr-capable on host + device; zero message-schedule copies.
__device__ __host__ __forceinline__ constexpr void blake3_compress(
    const uint32_t cv[8], const uint32_t block_words[16],
    uint64_t counter, uint32_t block_len, uint32_t flags, uint32_t out[8]) {
  uint32_t v[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      static_cast<uint32_t>(counter & 0xFFFFFFFFull), static_cast<uint32_t>(counter >> 32),
      block_len, flags};

  // Static 7-round BLAKE3 MSG_SCHEDULE (equivalent to 6x b3_permute([2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8]))
  b3_round_sched< 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15>(v, block_words);
  b3_round_sched< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(v, block_words);
  b3_round_sched< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(v, block_words);
  b3_round_sched<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(v, block_words);
  b3_round_sched<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(v, block_words);
  b3_round_sched< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(v, block_words);
  b3_round_sched<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(v, block_words);

#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

// Hash a short message (<= 64 bytes) with BLAKE3 (unkeyed if key == nullptr, else keyed).
__device__ __host__ __forceinline__ constexpr void blake3_hash_short(
    const uint8_t* data, uint32_t len, const uint32_t* key_words, uint32_t out[8]) {
  uint32_t m[16] = {};
  for (uint32_t i = 0; i < len; ++i) {
    m[i >> 2] |= uint32_t(data[i]) << ((i & 3u) * 8u);
  }
  uint32_t iv[8] = {
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      kBlake3IV[4], kBlake3IV[5], kBlake3IV[6], kBlake3IV[7]};
  const uint32_t* cv = key_words ? key_words : iv;
  const uint32_t flags = B3F_CHUNK_START | B3F_CHUNK_END | B3F_ROOT | (key_words ? B3F_KEYED_HASH : 0u);
  blake3_compress(cv, m, 0ull, len, flags, out);
}

// Hash a 2-block (65..128 byte) keyed message directly from pre-packed 32-bit words (zero byte-pack loop).
__device__ __host__ __forceinline__ constexpr void blake3_hash_2blocks_keyed_words(
    const uint32_t m0[16], const uint32_t m1[16], uint32_t block1_len,
    const uint32_t key_words[8], uint32_t out[8]) {
  uint32_t cv[8] = {};
  blake3_compress(key_words, m0, 0ull, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, cv);
  blake3_compress(cv, m1, 0ull, block1_len, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, out);
}

// Hash a message of 65..128 bytes (2 blocks, single chunk) with keyed BLAKE3.
__device__ __host__ __forceinline__ constexpr void blake3_hash_2blocks_keyed(
    const uint8_t* data, uint32_t len, const uint32_t key_words[8], uint32_t out[8]) {
  uint32_t m0[16] = {}, m1[16] = {};
#pragma unroll
  for (uint32_t w = 0; w < 16u; ++w) {
    m0[w] = uint32_t(data[4u * w + 0u]) |
            (uint32_t(data[4u * w + 1u]) << 8u) |
            (uint32_t(data[4u * w + 2u]) << 16u) |
            (uint32_t(data[4u * w + 3u]) << 24u);
  }
  for (uint32_t i = 64u; i < len; ++i) {
    uint32_t j = i - 64u;
    m1[j >> 2] |= uint32_t(data[i]) << ((j & 3u) * 8u);
  }
  blake3_hash_2blocks_keyed_words(m0, m1, len - 64u, key_words, out);
}

// Subkey derivation matching zk-pow/src/v4/api/transcript.rs:
//   subkey(label, parent) = blake3_digest(label, parent)
__device__ __host__ __forceinline__ constexpr void pearl_subkey(
    const char* label, uint32_t label_len, const uint32_t* parent_key, uint32_t out[8]) {
  uint32_t m[16] = {};
  for (uint32_t i = 0; i < label_len; ++i) {
    m[i >> 2] |= uint32_t(static_cast<uint8_t>(label[i])) << ((i & 3u) * 8u);
  }
  uint32_t iv[8] = {
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      kBlake3IV[4], kBlake3IV[5], kBlake3IV[6], kBlake3IV[7]};
  const uint32_t* cv = parent_key ? parent_key : iv;
  const uint32_t flags = B3F_CHUNK_START | B3F_CHUNK_END | B3F_ROOT | (parent_key ? B3F_KEYED_HASH : 0u);
  blake3_compress(cv, m, 0ull, label_len, flags, out);
}

namespace detail {

struct Digest8 {
  uint32_t w[8];
};

static constexpr Digest8 compute_unkeyed_subkey(const char* label, uint32_t len) {
  Digest8 d{};
  pearl_subkey(label, len, nullptr, d.w);
  return d;
}

static constexpr Digest8 kSeedASubkeyDigest = compute_unkeyed_subkey("pearl/v4/FP8/seed-A", 19u);

}  // namespace detail

// Compile-time constant subkey: pearl_subkey("pearl/v4/FP8/seed-A", 19, nullptr).
// Self-verified at compile time against Rust pearl-blake3 / zk-pow transcript digest.
static constexpr uint32_t kSeedASubkey[8] = {
    detail::kSeedASubkeyDigest.w[0], detail::kSeedASubkeyDigest.w[1],
    detail::kSeedASubkeyDigest.w[2], detail::kSeedASubkeyDigest.w[3],
    detail::kSeedASubkeyDigest.w[4], detail::kSeedASubkeyDigest.w[5],
    detail::kSeedASubkeyDigest.w[6], detail::kSeedASubkeyDigest.w[7],
};

static_assert(kSeedASubkey[0] == 0xEAE10F06u && kSeedASubkey[1] == 0x3BEB8204u &&
                  kSeedASubkey[2] == 0x7F92FB2Cu && kSeedASubkey[3] == 0xDDE5F7BCu &&
                  kSeedASubkey[4] == 0x92811148u && kSeedASubkey[5] == 0xCA5DB4FCu &&
                  kSeedASubkey[6] == 0xAE8FA534u && kSeedASubkey[7] == 0x999246C0u,
              "kSeedASubkey mismatch vs pearl-blake3 reference");

// Zero-hash copy of compile-time constant subkey("pearl/v4/FP8/seed-A", nullptr).
// Uses scalar immediates directly so nvcc accepts it in __device__ code without host-array ODR use.
__device__ __host__ __forceinline__ constexpr void pearl_subkey_seed_a(uint32_t out[8]) {
  out[0] = 0xEAE10F06u; out[1] = 0x3BEB8204u;
  out[2] = 0x7F92FB2Cu; out[3] = 0xDDE5F7BCu;
  out[4] = 0x92811148u; out[5] = 0xCA5DB4FCu;
  out[6] = 0xAE8FA534u; out[7] = 0x999246C0u;
}

// Zero-loop keyed subkey("pearl/v4/FP8/noise-line", seed_a) (23 bytes pre-packed as 6 LE words).
__device__ __host__ __forceinline__ constexpr void pearl_subkey_noise_line(
    const uint32_t seed_a[8], uint32_t out[8]) {
  constexpr uint32_t m[16] = {
      0x72616570u, 0x34762F6Cu, 0x3850462Fu, 0x696F6E2Fu,
      0x6C2D6573u, 0x00656E69u, 0u, 0u,
      0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  blake3_compress(seed_a, m, 0ull, 23u, B3F_SINGLE_BLOCK_KEYED, out);
}

// Zero-loop keyed subkey("pearl/v4/FP8/jackpot", seed_a) (20 bytes pre-packed as 5 LE words).
__device__ __host__ __forceinline__ constexpr void pearl_subkey_jackpot(
    const uint32_t seed_a[8], uint32_t out[8]) {
  constexpr uint32_t m[16] = {
      0x72616570u, 0x34762F6Cu, 0x3850462Fu, 0x63616A2Fu,
      0x746F706Bu, 0u, 0u, 0u,
      0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  blake3_compress(seed_a, m, 0ull, 20u, B3F_SINGLE_BLOCK_KEYED, out);
}

namespace detail {

static constexpr bool verify_prepacked_subkeys() {
  uint32_t a[8] = {}, b[8] = {};
  pearl_subkey("pearl/v4/FP8/noise-line", 23u, kSeedASubkey, a);
  pearl_subkey_noise_line(kSeedASubkey, b);
  for (int i = 0; i < 8; ++i) {
    if (a[i] != b[i]) return false;
  }
  pearl_subkey("pearl/v4/FP8/jackpot", 20u, kSeedASubkey, a);
  pearl_subkey_jackpot(kSeedASubkey, b);
  for (int i = 0; i < 8; ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

static_assert(verify_prepacked_subkeys(),
              "Pre-packed noise-line/jackpot subkey message words mismatch pearl_subkey");

}  // namespace detail

}  // namespace pearl
