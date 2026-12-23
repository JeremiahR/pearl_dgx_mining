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

#if defined(__CUDACC__)

// Blackwell sm_121a PTX/SASS-optimized BLAKE3 primitives (ported from Pearl _blake3_lanes.py):
//   - PRMT for 16-bit and 8-bit rotates (runs on PRMT without preventing LEA.HI fusion on adds)
//   - Opaque rot12 = min(%ntid.z, 1) + 11 prevents ptxas from CSE'ing rotr12(u) between
//     a = ax + rotr12(u) (which lowers to a single LEA.HI) and b = shf.r.wrap(u, rot12).
__device__ __forceinline__ uint32_t b3_prmt_rotr16(uint32_t x) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %1, 0x1032;" : "=r"(r) : "r"(x));
  return r;
}

__device__ __forceinline__ uint32_t b3_prmt_rotr8(uint32_t x) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %1, 0x0321;" : "=r"(r) : "r"(x));
  return r;
}

__device__ __forceinline__ uint32_t b3_opaque_rot12() {
  uint32_t r;
  asm("mov.u32 %0, %%ntid.z;\n\t"
      "min.u32 %0, %0, 1;\n\t"
      "add.u32 %0, %0, 11;"
      : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t b3_reg_rotr32(uint32_t x, uint32_t amount) {
  uint32_t r;
  asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "r"(amount));
  return r;
}

// Core Blackwell quarter-round G returning pre-rotr8 `t = d ^ a` so callers can apply
// `d = b3_prmt_rotr8(t)` directly (or after warp shuffle in quad-lane BLAKE3).
// Cuts critical-path serial dependency chain from 12 -> 9 instructions via LEA.HI fusion.
__device__ __forceinline__ uint32_t b3_g_core_dev(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t d,
    uint32_t mx, uint32_t my, uint32_t rot12) {
  a = a + (b + mx);
  uint32_t ax = a + my;
  uint32_t t = d ^ a;
  c = c + __funnelshift_r(t, t, 16u);
  d = b3_prmt_rotr16(t);
  uint32_t u = b ^ c;
  a = ax + __funnelshift_r(u, u, 12u);
  b = b3_reg_rotr32(u, rot12);
  t = d ^ a;
  c = c + __funnelshift_r(t, t, 8u);
  uint32_t bc = b ^ c;
  b = __funnelshift_r(bc, bc, 7u);
  return t;
}

template <int I0, int I1, int I2, int I3, int I4, int I5, int I6, int I7,
          int I8, int I9, int I10, int I11, int I12, int I13, int I14, int I15>
__device__ __forceinline__ void b3_round_sched_dev(
    uint32_t v[16], const uint32_t m[16], uint32_t rot12) {
  v[12] = b3_prmt_rotr8(b3_g_core_dev(v[0], v[4], v[8],  v[12], m[I0],  m[I1],  rot12));
  v[13] = b3_prmt_rotr8(b3_g_core_dev(v[1], v[5], v[9],  v[13], m[I2],  m[I3],  rot12));
  v[14] = b3_prmt_rotr8(b3_g_core_dev(v[2], v[6], v[10], v[14], m[I4],  m[I5],  rot12));
  v[15] = b3_prmt_rotr8(b3_g_core_dev(v[3], v[7], v[11], v[15], m[I6],  m[I7],  rot12));
  v[15] = b3_prmt_rotr8(b3_g_core_dev(v[0], v[5], v[10], v[15], m[I8],  m[I9],  rot12));
  v[12] = b3_prmt_rotr8(b3_g_core_dev(v[1], v[6], v[11], v[12], m[I10], m[I11], rot12));
  v[13] = b3_prmt_rotr8(b3_g_core_dev(v[2], v[7], v[8],  v[13], m[I12], m[I13], rot12));
  v[14] = b3_prmt_rotr8(b3_g_core_dev(v[3], v[4], v[9],  v[14], m[I14], m[I15], rot12));
}

#endif  // defined(__CUDACC__)

// Quarter-round G: Blackwell sm_121a uses LEA.HI + PRMT + opaque-rot12 SHF; host/constexpr uses scalar rotr.
__device__ __host__ __forceinline__ constexpr void b3_g(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t mx, uint32_t my) {
  if (std::is_constant_evaluated()) {
    a = a + b + mx;
    d = rotr32_const<16u>(d ^ a);
    c = c + d;
    b = rotr32_const<12u>(b ^ c);
    a = a + b + my;
    d = rotr32_const<8u>(d ^ a);
    c = c + d;
    b = rotr32_const<7u>(b ^ c);
  } else {
#ifdef __CUDA_ARCH__
    d = b3_prmt_rotr8(b3_g_core_dev(a, b, c, d, mx, my, b3_opaque_rot12()));
#else
    a = a + b + mx;
    d = rotr32_const<16u>(d ^ a);
    c = c + d;
    b = rotr32_const<12u>(b ^ c);
    a = a + b + my;
    d = rotr32_const<8u>(d ^ a);
    c = c + d;
    b = rotr32_const<7u>(b ^ c);
#endif
  }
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
// Constexpr-capable on host + device; zero message-schedule copies; hoists opaque rot12 once on device.
__device__ __host__ __forceinline__ constexpr void blake3_compress(
    const uint32_t cv[8], const uint32_t block_words[16],
    uint64_t counter, uint32_t block_len, uint32_t flags, uint32_t out[8]) {
  uint32_t v[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      static_cast<uint32_t>(counter & 0xFFFFFFFFull), static_cast<uint32_t>(counter >> 32),
      block_len, flags};

  if (std::is_constant_evaluated()) {
    // Static 7-round BLAKE3 MSG_SCHEDULE (equivalent to 6x b3_permute([2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8]))
    b3_round_sched< 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15>(v, block_words);
    b3_round_sched< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(v, block_words);
    b3_round_sched< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(v, block_words);
    b3_round_sched<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(v, block_words);
    b3_round_sched<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(v, block_words);
    b3_round_sched< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(v, block_words);
    b3_round_sched<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(v, block_words);
  } else {
#ifdef __CUDA_ARCH__
    const uint32_t rot12 = b3_opaque_rot12();
    b3_round_sched_dev< 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15>(v, block_words, rot12);
    b3_round_sched_dev< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(v, block_words, rot12);
    b3_round_sched_dev< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(v, block_words, rot12);
    b3_round_sched_dev<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(v, block_words, rot12);
    b3_round_sched_dev<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(v, block_words, rot12);
    b3_round_sched_dev< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(v, block_words, rot12);
    b3_round_sched_dev<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(v, block_words, rot12);
#else
    b3_round_sched< 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15>(v, block_words);
    b3_round_sched< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(v, block_words);
    b3_round_sched< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(v, block_words);
    b3_round_sched<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(v, block_words);
    b3_round_sched<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(v, block_words);
    b3_round_sched< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(v, block_words);
    b3_round_sched<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(v, block_words);
#endif
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

// ============================================================================
// Quad-Lane Cooperative BLAKE3 (4 converged warp lanes per compression)
// Ported from Pearl `origin/simplify-miner` (`_blake3_lanes.py`) for sm_121a:
//   - lane4 = threadIdx.x & 3 holds state words (v[lane4], v[lane4+4], v[lane4+8], v[lane4+12])
//   - 4 state regs/lane (a, b, c, d), 2 G-calls/round instead of 8 (4x fewer G calls/lane!)
//   - 3-input XOR mux `b3_quad_pick` lowers to 3x LOP3.LUT with zero branches/predicates
//   - `b` stays in place across column <-> diagonal shuffles (`width = 4`, `0xFFFFFFFFu` mask)
// ============================================================================
__device__ __host__ __forceinline__ constexpr uint32_t b3_quad_pick(
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t m0, uint32_t m1) {
  uint32_t lo = x0 ^ ((x0 ^ x1) & m0);
  uint32_t hi = x2 ^ ((x2 ^ x3) & m0);
  return lo ^ ((lo ^ hi) & m1);
}

#if defined(__CUDACC__)

template <int I0, int I1, int I2, int I3, int I4, int I5, int I6, int I7,
          int I8, int I9, int I10, int I11, int I12, int I13, int I14, int I15>
__device__ __forceinline__ void b3_quad_round(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
    const uint32_t w[16],
    uint32_t m0, uint32_t m1, uint32_t src_m1, uint32_t src_p1, uint32_t rot12) {
  // Column step: lanes 0..3 hold (v0..3, v4..7, v8..11, v12..15)
  uint32_t cx = b3_quad_pick(w[I0], w[I2], w[I4], w[I6], m0, m1);
  uint32_t cy = b3_quad_pick(w[I1], w[I3], w[I5], w[I7], m0, m1);
  uint32_t t = b3_g_core_dev(a, b, c, d, cx, cy, rot12);

  // Rotate to diagonals (b stays in place):
  //   lane 0 -> Diag 3 (v3, v4, v9,  v14), lane 1 -> Diag 0 (v0, v5, v10, v15)
  //   lane 2 -> Diag 1 (v1, v6, v11, v12), lane 3 -> Diag 2 (v2, v7, v8,  v13)
  a = __shfl_sync(0xFFFFFFFFu, a, src_m1, 4);
  c = __shfl_sync(0xFFFFFFFFu, c, src_p1, 4);
  d = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));

  // Diagonal step
  uint32_t dx = b3_quad_pick(w[I14], w[I8], w[I10], w[I12], m0, m1);
  uint32_t dy = b3_quad_pick(w[I15], w[I9], w[I11], w[I13], m0, m1);
  t = b3_g_core_dev(a, b, c, d, dx, dy, rot12);

  // Rotate back to columns (b stays in place)
  a = __shfl_sync(0xFFFFFFFFu, a, src_p1, 4);
  c = __shfl_sync(0xFFFFFFFFu, c, src_m1, 4);
  d = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));
}

// Quad-lane cooperative 7-round BLAKE3 compression with caller-hoisted opaque `rot12`.
// Caller MUST ensure all 32 lanes of the warp enter converged (0xFFFFFFFFu mask).
// Inputs:  cv_lo = cv[lane4], cv_hi = cv[lane4 + 4]; w[0..15] identical across the 4 lanes of the quad.
// Outputs: out_lo = out[lane4], out_hi = out[lane4 + 4] (alias-safe with cv_lo/cv_hi).
__device__ __forceinline__ void blake3_compress_quad_r12(
    uint32_t cv_lo, uint32_t cv_hi, const uint32_t w[16],
    uint64_t counter, uint32_t block_len, uint32_t flags, uint32_t rot12,
    uint32_t& out_lo, uint32_t& out_hi) {
  const uint32_t lane4 = threadIdx.x & 3u;
  const uint32_t m0 = 0u - (lane4 & 1u);
  const uint32_t m1 = 0u - (lane4 >> 1);
  const uint32_t src_m1 = (lane4 + 3u) & 3u;
  const uint32_t src_p1 = (lane4 + 1u) & 3u;

  uint32_t a = cv_lo;
  uint32_t b = cv_hi;
  uint32_t c = b3_quad_pick(kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3], m0, m1);
  uint32_t d = b3_quad_pick(static_cast<uint32_t>(counter & 0xFFFFFFFFull),
                            static_cast<uint32_t>(counter >> 32),
                            block_len, flags, m0, m1);

  b3_quad_round< 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  b3_quad_round< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  b3_quad_round< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  b3_quad_round<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  b3_quad_round<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  b3_quad_round< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  b3_quad_round<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);

  out_lo = a ^ c;
  out_hi = b ^ d;
}

__device__ __forceinline__ void blake3_compress_quad(
    uint32_t cv_lo, uint32_t cv_hi, const uint32_t w[16],
    uint64_t counter, uint32_t block_len, uint32_t flags,
    uint32_t& out_lo, uint32_t& out_hi) {
  blake3_compress_quad_r12(cv_lo, cv_hi, w, counter, block_len, flags, b3_opaque_rot12(), out_lo, out_hi);
}

// Hash a 1024-byte (16 x 64B) keyed BLAKE3 leaf on a quad of 4 converged warp lanes.
// Reads 16B-aligned words directly from SMEM or global `const uint32_t*` (256 u32s).
// Returns distributed chaining value: out_lo = cv[lane4], out_hi = cv[lane4 + 4].
__device__ __forceinline__ void blake3_hash_1024_leaf_quad(
    uint32_t key_lo, uint32_t key_hi, const uint32_t* __restrict__ leaf_words,
    uint64_t leaf_idx, bool single_leaf,
    uint32_t& out_lo, uint32_t& out_hi) {
  uint32_t cv_lo = key_lo;
  uint32_t cv_hi = key_hi;
  const uint32_t rot12 = b3_opaque_rot12();
  const uint4* p4 = reinterpret_cast<const uint4*>(leaf_words);
#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    uint4 v0 = p4[blk * 4 + 0];
    uint4 v1 = p4[blk * 4 + 1];
    uint4 v2 = p4[blk * 4 + 2];
    uint4 v3 = p4[blk * 4 + 3];
    uint32_t w[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                      v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == 15) {
      flags |= B3F_CHUNK_END;
      if (single_leaf) flags |= B3F_ROOT;
    }
    blake3_compress_quad_r12(cv_lo, cv_hi, w, leaf_idx, 64u, flags, rot12, cv_lo, cv_hi);
  }
  out_lo = cv_lo;
  out_hi = cv_hi;
}

// ============================================================================
// v0.9.0 Compact & Cooperative BLAKE3 Primitives (Blackwell sm_121a)
//   - blake3_compress_rolled: 7-round rolled loop (~1.5 KB SASS vs ~11 KB unrolled)
//   - blake3_compress_quad_rolled: 4-lane cooperative rolled 7-round compression
//   - blake3_compress_quad_zero15: 4-lane cooperative specialized for m[1..15] == 0
//   - blake3_compress_duo_r12: 2-lane cooperative Duo BLAKE3 (4 words/lane)
// ============================================================================

// Rolled 7-round single-thread BLAKE3 compression (alias-safe for cv == out and m == out).
__device__ __forceinline__ void blake3_compress_rolled(
    const uint32_t cv[8], const uint32_t m[16],
    uint32_t counter_lo, uint32_t counter_hi,
    uint32_t block_len, uint32_t flags, uint32_t out[8]) {
  uint32_t v[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      counter_lo, counter_hi, block_len, flags};
  uint32_t pm[16] = {
      m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
      m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]};
  const uint32_t rot12 = b3_opaque_rot12();

#pragma unroll 1
  for (int r = 0; r < 7; ++r) {
    v[12] = b3_prmt_rotr8(b3_g_core_dev(v[0], v[4], v[8],  v[12], pm[0],  pm[1],  rot12));
    v[13] = b3_prmt_rotr8(b3_g_core_dev(v[1], v[5], v[9],  v[13], pm[2],  pm[3],  rot12));
    v[14] = b3_prmt_rotr8(b3_g_core_dev(v[2], v[6], v[10], v[14], pm[4],  pm[5],  rot12));
    v[15] = b3_prmt_rotr8(b3_g_core_dev(v[3], v[7], v[11], v[15], pm[6],  pm[7],  rot12));
    v[15] = b3_prmt_rotr8(b3_g_core_dev(v[0], v[5], v[10], v[15], pm[8],  pm[9],  rot12));
    v[12] = b3_prmt_rotr8(b3_g_core_dev(v[1], v[6], v[11], v[12], pm[10], pm[11], rot12));
    v[13] = b3_prmt_rotr8(b3_g_core_dev(v[2], v[7], v[8],  v[13], pm[12], pm[13], rot12));
    v[14] = b3_prmt_rotr8(b3_g_core_dev(v[3], v[4], v[9],  v[14], pm[14], pm[15], rot12));
    if (r == 6) break;
    uint32_t n0  = pm[2],  n1  = pm[6],  n2  = pm[3],  n3  = pm[10];
    uint32_t n4  = pm[7],  n5  = pm[0],  n6  = pm[4],  n7  = pm[13];
    uint32_t n8  = pm[1],  n9  = pm[11], n10 = pm[12], n11 = pm[5];
    uint32_t n12 = pm[9],  n13 = pm[14], n14 = pm[15], n15 = pm[8];
    pm[0]  = n0;  pm[1]  = n1;  pm[2]  = n2;  pm[3]  = n3;
    pm[4]  = n4;  pm[5]  = n5;  pm[6]  = n6;  pm[7]  = n7;
    pm[8]  = n8;  pm[9]  = n9;  pm[10] = n10; pm[11] = n11;
    pm[12] = n12; pm[13] = n13; pm[14] = n14; pm[15] = n15;
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

// Rolled 4-lane cooperative 7-round BLAKE3 compression.
// Caller MUST ensure all 32 lanes of the warp enter converged (0xFFFFFFFFu mask).
// Inputs:  cv0 = cv[lane4], cv1 = cv[lane4 + 4]; m[0..15] identical across the 4 lanes.
// Outputs: out0 = out[lane4], out1 = out[lane4 + 4] (alias-safe with cv0/cv1).
__device__ __forceinline__ void blake3_compress_quad_rolled(
    uint32_t cv0, uint32_t cv1, const uint32_t m[16],
    uint32_t counter_lo, uint32_t counter_hi,
    uint32_t block_len, uint32_t flags,
    uint32_t& out0, uint32_t& out1) {
  const uint32_t lane4 = uint32_t(threadIdx.x) & 3u;
  const uint32_t k0 = 0u - (lane4 & 1u);
  const uint32_t k1 = 0u - (lane4 >> 1);
  const uint32_t src_m1 = (lane4 + 3u) & 3u;
  const uint32_t src_p1 = (lane4 + 1u) & 3u;
  const uint32_t rot12 = b3_opaque_rot12();

  uint32_t a = cv0;
  uint32_t b = cv1;
  uint32_t c = b3_quad_pick(kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3], k0, k1);
  uint32_t d = b3_quad_pick(counter_lo, counter_hi, block_len, flags, k0, k1);

  uint32_t pm[16] = {
      m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
      m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]};

#pragma unroll 1
  for (int r = 0; r < 7; ++r) {
    b3_quad_round<0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15>(
        a, b, c, d, pm, k0, k1, src_m1, src_p1, rot12);
    if (r == 6) break;
    uint32_t n0  = pm[2],  n1  = pm[6],  n2  = pm[3],  n3  = pm[10];
    uint32_t n4  = pm[7],  n5  = pm[0],  n6  = pm[4],  n7  = pm[13];
    uint32_t n8  = pm[1],  n9  = pm[11], n10 = pm[12], n11 = pm[5];
    uint32_t n12 = pm[9],  n13 = pm[14], n14 = pm[15], n15 = pm[8];
    pm[0]  = n0;  pm[1]  = n1;  pm[2]  = n2;  pm[3]  = n3;
    pm[4]  = n4;  pm[5]  = n5;  pm[6]  = n6;  pm[7]  = n7;
    pm[8]  = n8;  pm[9]  = n9;  pm[10] = n10; pm[11] = n11;
    pm[12] = n12; pm[13] = n13; pm[14] = n14; pm[15] = n15;
  }

  out0 = a ^ c;
  out1 = b ^ d;
}

__device__ __forceinline__ void b3_quad_round_direct(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
    uint32_t cx, uint32_t cy, uint32_t dx, uint32_t dy,
    uint32_t src_m1, uint32_t src_p1, uint32_t rot12) {
  uint32_t t = b3_g_core_dev(a, b, c, d, cx, cy, rot12);
  a = __shfl_sync(0xFFFFFFFFu, a, src_m1, 4);
  c = __shfl_sync(0xFFFFFFFFu, c, src_p1, 4);
  d = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));

  t = b3_g_core_dev(a, b, c, d, dx, dy, rot12);
  a = __shfl_sync(0xFFFFFFFFu, a, src_p1, 4);
  c = __shfl_sync(0xFFFFFFFFu, c, src_m1, 4);
  d = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));
}

// Specialized 4-lane cooperative BLAKE3 when m[1..15] == 0 (e.g. Stage 4a E_A noise lines).
// Exact MSG_SCHEDULE[r] positions of word 0 across rounds 0..6:
//   r0: pos 0  (cx, lane 0)   r1: pos 5  (cy, lane 2)   r2: pos 11 (dy, lane 2)
//   r3: pos 9  (dy, lane 1)   r4: pos 12 (dx, lane 3)   r5: pos 10 (dx, lane 2)
//   r6: pos 3  (cy, lane 1)
// All 15 zero message words fold away at compile time; zero SMEM staging needed.
__device__ __forceinline__ void blake3_compress_quad_zero15(
    uint32_t cv0, uint32_t cv1, uint32_t m0,
    uint32_t counter_lo, uint32_t counter_hi,
    uint32_t block_len, uint32_t flags,
    uint32_t& out0, uint32_t& out1) {
  const uint32_t lane4 = uint32_t(threadIdx.x) & 3u;
  const uint32_t k0 = 0u - (lane4 & 1u);
  const uint32_t k1 = 0u - (lane4 >> 1);
  const uint32_t src_m1 = (lane4 + 3u) & 3u;
  const uint32_t src_p1 = (lane4 + 1u) & 3u;
  const uint32_t rot12 = b3_opaque_rot12();

  uint32_t a = cv0;
  uint32_t b = cv1;
  uint32_t c = b3_quad_pick(kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3], k0, k1);
  uint32_t d = b3_quad_pick(counter_lo, counter_hi, block_len, flags, k0, k1);

  const uint32_t m0_l0 = m0 & (~k0 & ~k1);
  const uint32_t m0_l1 = m0 & ( k0 & ~k1);
  const uint32_t m0_l2 = m0 & (~k0 &  k1);
  const uint32_t m0_l3 = m0 & ( k0 &  k1);

  b3_quad_round_direct(a, b, c, d, m0_l0, 0u,    0u,    0u,    src_m1, src_p1, rot12);  // r0: pos 0
  b3_quad_round_direct(a, b, c, d, 0u,    m0_l2, 0u,    0u,    src_m1, src_p1, rot12);  // r1: pos 5
  b3_quad_round_direct(a, b, c, d, 0u,    0u,    0u,    m0_l2, src_m1, src_p1, rot12);  // r2: pos 11
  b3_quad_round_direct(a, b, c, d, 0u,    0u,    0u,    m0_l1, src_m1, src_p1, rot12);  // r3: pos 9
  b3_quad_round_direct(a, b, c, d, 0u,    0u,    m0_l3, 0u,    src_m1, src_p1, rot12);  // r4: pos 12
  b3_quad_round_direct(a, b, c, d, 0u,    0u,    m0_l2, 0u,    src_m1, src_p1, rot12);  // r5: pos 10
  b3_quad_round_direct(a, b, c, d, 0u,    m0_l1, 0u,    0u,    src_m1, src_p1, rot12);  // r6: pos 3

  out0 = a ^ c;
  out1 = b ^ d;
}

// 2-lane cooperative Duo BLAKE3 (ported from Pearl _blake3_lanes.py:148-190):
//   - k0 = 0u - (threadIdx.x & 1u): lane 0 selects v0, lane 1 selects v1 (1 LOP3.LUT)
//   - Lane 0 (even) holds columns 0, 1: cv0..3 = words {0, 1, 4, 5}, out0..3 = words {0, 1, 4, 5}
//   - Lane 1 (odd)  holds columns 2, 3: cv0..3 = words {2, 3, 6, 7}, out0..3 = words {2, 3, 6, 7}
//   - 2 independent G calls per half-round; 4 __shfl_xor_sync(..., 1) per half-round
__device__ __forceinline__ uint32_t b3_duo_pick(uint32_t v0, uint32_t v1, uint32_t k0) {
  return v0 ^ ((v0 ^ v1) & k0);
}

template <int I0, int I1, int I2, int I3, int I4, int I5, int I6, int I7,
          int I8, int I9, int I10, int I11, int I12, int I13, int I14, int I15>
__device__ __forceinline__ void b3_duo_round(
    uint32_t& a0, uint32_t& a1, uint32_t& b0, uint32_t& b1,
    uint32_t& c0, uint32_t& c1, uint32_t& d0, uint32_t& d1,
    const uint32_t w[16], uint32_t k0, uint32_t rot12) {
  const uint32_t cx0 = b3_duo_pick(w[I0],  w[I4],  k0);
  const uint32_t cy0 = b3_duo_pick(w[I1],  w[I5],  k0);
  const uint32_t cx1 = b3_duo_pick(w[I2],  w[I6],  k0);
  const uint32_t cy1 = b3_duo_pick(w[I3],  w[I7],  k0);

  uint32_t t0 = b3_g_core_dev(a0, b0, c0, d0, cx0, cy0, rot12);
  uint32_t t1 = b3_g_core_dev(a1, b1, c1, d1, cx1, cy1, rot12);

  // Column -> Diagonal (b0, b1 stay in place):
  //   Lane 0 -> Diag 3 (v3, v4, v9, v14) and Diag 0 (v0, v5, v10, v15)
  //   Lane 1 -> Diag 1 (v1, v6, v11, v12) and Diag 2 (v2, v7, v8, v13)
  uint32_t a_lo = __shfl_xor_sync(0xFFFFFFFFu, a1, 1);
  a1 = a0;
  a0 = a_lo;
  uint32_t c_hi = __shfl_xor_sync(0xFFFFFFFFu, c0, 1);
  c0 = c1;
  c1 = c_hi;
  d0 = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t0, 1));
  d1 = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t1, 1));

  const uint32_t dx0 = b3_duo_pick(w[I14], w[I10], k0);
  const uint32_t dy0 = b3_duo_pick(w[I15], w[I11], k0);
  const uint32_t dx1 = b3_duo_pick(w[I8],  w[I12], k0);
  const uint32_t dy1 = b3_duo_pick(w[I9],  w[I13], k0);

  t0 = b3_g_core_dev(a0, b0, c0, d0, dx0, dy0, rot12);
  t1 = b3_g_core_dev(a1, b1, c1, d1, dx1, dy1, rot12);

  // Diagonal -> Column (b0, b1 stay in place)
  uint32_t a_hi = __shfl_xor_sync(0xFFFFFFFFu, a0, 1);
  a0 = a1;
  a1 = a_hi;
  uint32_t c_lo = __shfl_xor_sync(0xFFFFFFFFu, c1, 1);
  c1 = c0;
  c0 = c_lo;
  d0 = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t0, 1));
  d1 = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t1, 1));
}

// 2-lane cooperative 7-round BLAKE3 compression with caller-hoisted opaque `rot12`.
// Caller MUST ensure all 32 lanes of the warp enter converged (0xFFFFFFFFu mask).
__device__ __forceinline__ void blake3_compress_duo_r12(
    uint32_t cv0, uint32_t cv1, uint32_t cv2, uint32_t cv3,
    const uint32_t m[16],
    uint32_t counter_lo, uint32_t counter_hi,
    uint32_t block_len, uint32_t flags, uint32_t rot12,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3) {
  const uint32_t k0 = 0u - (uint32_t(threadIdx.x) & 1u);
  uint32_t a0 = cv0, a1 = cv1, b0 = cv2, b1 = cv3;
  uint32_t c0 = b3_duo_pick(kBlake3IV[0], kBlake3IV[2], k0);
  uint32_t c1 = b3_duo_pick(kBlake3IV[1], kBlake3IV[3], k0);
  uint32_t d0 = b3_duo_pick(counter_lo, block_len, k0);
  uint32_t d1 = b3_duo_pick(counter_hi, flags, k0);

  b3_duo_round< 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);
  b3_duo_round< 2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);
  b3_duo_round< 3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);
  b3_duo_round<10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);
  b3_duo_round<12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);
  b3_duo_round< 9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);
  b3_duo_round<11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13>(a0, a1, b0, b1, c0, c1, d0, d1, m, k0, rot12);

  out0 = a0 ^ c0;
  out1 = a1 ^ c1;
  out2 = b0 ^ d0;
  out3 = b1 ^ d1;
}

__device__ __forceinline__ void blake3_compress_duo_r12(
    uint32_t cv0, uint32_t cv1, uint32_t cv2, uint32_t cv3,
    const uint32_t m[16],
    uint32_t counter_lo, uint32_t counter_hi,
    uint32_t block_len, uint32_t flags,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3) {
  blake3_compress_duo_r12(cv0, cv1, cv2, cv3, m, counter_lo, counter_hi,
                          block_len, flags, b3_opaque_rot12(),
                          out0, out1, out2, out3);
}

#endif  // defined(__CUDACC__)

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
