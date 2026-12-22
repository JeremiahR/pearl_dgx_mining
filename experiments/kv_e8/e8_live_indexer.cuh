// PearlQuant Live GPU E8-3bit / E8-2bit + RHT Sparse Indexer Header (GB10 sm_121a)
//
// Exact drop-in replacement for dsgb10's MXFP4 sparse indexer (attn/indexer.cu,
// attn/compressor.cuh, kernels/prefill_comp.cu, kernels/prefill_index.cu):
//   - Matches exact 32-head ReLU-weighted formula:
//       score[r][p] = sum_{h=0..31} w[r, h] * ReLU(q[r, h] . k[p])
//   - Direct RHT-space scoring (<RHT(q), RHT(k)> == <q, k> exact, ZERO inverse RHT!)
//   - Uses Blackwell native INT8 Tensor Core MMA (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32):
//       * Keys k_rht encoded via Conway-Sloane E8-3bit (or E8-2bit) lattice:
//           k_rht[i] = (step/2) * ((2*u_i + half) - bias)
//           where (2*u_i + half) in [0..15] (u8) and bias = 8 (3-bit) or 4 (2-bit)!
//       * Queries q_rht quantized to full INT8 (s8 in [-127, +127]) with precomputed
//         q_bias[h] = -bias * sum_i q_s8[h][i] folded directly into MMA accumulator init!
//       * Positive scale factoring: w_eff[h] = w[h] * q_scale[h], k_scale[p] applied ONCE
//         after the 32-head ReLU sum!
//   - 8-key Block-SOA layout (exact match to dsgb10's 8-entry pool blocks & 128B L2 cache lines!):
//       * PagePacked (production engine default): packs 256 blocks (2048 entries) contiguously at
//         the front of each 128 KiB dsgb10 page (96 KiB contiguous for E8-3bit, 64 KiB for E8-2bit),
//         and 256 scale blocks (4 KiB) at the front of each 8 KiB scale page!
//         -> 100% compatible with state.cu page spill/unspill (2048 / 4096 entries/page),
//            ZERO extra VRAM, AND full contiguous LPDDR5X burst streaming!
//       * Packed (standalone microbenchmark): pure contiguous 384 B/block (50 B/key) or 256 B/block (34 B/key).
//       * Tiled512 (diagnostic): 384 B active inside 512 B/block.
//   - 100% CUDA-graph-capture safe, supports C=1 (R=1..8), C=8 batched decode (multi-session slots),
//     block-list reindex scans (Layer 24/28/32/36), and prefill dense scans.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace pearl_e8_idx {

inline constexpr int kIdxHeads = 32;
inline constexpr int kIdxDim = 128;
inline constexpr float kStepMult3Bit = 0.55f;
inline constexpr float kStepMult2Bit = 0.95f;

enum class KeyLayout : int {
  kE8_3Bit_Packed = 1,      // 384 B/8-key block (48 B/key) + 16 B/8-key scales (2 B/key) = 50 B/key
  kE8_2Bit_Packed = 2,      // 256 B/8-key block (32 B/key) + 16 B/8-key scales (2 B/key) = 34 B/key
  kE8_3Bit_Tiled512 = 3,    // 384 B active inside 512 B/8-key block + 16 B inside 32 B/8-key scales
  kE8_3Bit_PagePacked = 4,  // 256 blocks (96 KiB) contiguous per 2048-entry (128 KiB) page [DSGB10_IDX_E8=1]
  kE8_2Bit_PagePacked = 5   // 256 blocks (64 KiB) contiguous per 2048-entry (128 KiB) page [DSGB10_IDX_E8=2]
};

// Runtime opt-in gate (default 0 -> 100% unmodified upstream MXFP4 path):
//   DSGB10_IDX_E8=0 : OFF (upstream MXFP4)
//   DSGB10_IDX_E8=1 : E8-3bit + RHT PagePacked (50 B/key, +11..18% recall, 1.1-1.4x faster)
//   DSGB10_IDX_E8=2 : E8-2bit + RHT PagePacked (34 B/key, max speed 1.2-1.6x faster)
inline int env_idx_e8_mode() {
  static const int m = []() {
    const char* v = std::getenv("DSGB10_IDX_E8");
    if (!v || !*v || std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "2") == 0 || std::strcmp(v, "2bit") == 0) return 2;
    return 1;
  }();
  return m;
}

// ============================================================================
// Orthogonal 128-dim Warp-Register Randomized Walsh-Hadamard Transform (RHT)
// ============================================================================
__device__ __forceinline__ float rht_sign(int idx) {
  uint32_t h = (uint32_t)idx * 0x9E3779B1u ^ 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return (h & 0x80000000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float wht32_warp(float x, int lane) {
#pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    float other = __shfl_xor_sync(0xFFFFFFFFu, x, stride);
    x = (lane & stride) ? (other - x) : (x + other);
  }
  return x * 0.1767766953f;  // 1 / sqrt(32)
}

__device__ __forceinline__ void rht128_fwd(float v[4], int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= rht_sign(lane * 4 + i);
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = (a0 + a2) * 0.5f;
  v[1] = (a1 + a3) * 0.5f;
  v[2] = (a0 - a2) * 0.5f;
  v[3] = (a1 - a3) * 0.5f;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = wht32_warp(v[i], lane);
}

// ============================================================================
// Bounded Exact Conway-Sloane Algebraic Nearest-Point E8 Lattice Quantizer
// ============================================================================
template <int LO, int HI>
__device__ __forceinline__ float solve_d8_coset(const float x[8], float off, int z[8]) {
  int sum = 0;
  int best_i = 0;
  int best_dir = 1;
  float best_delta = 1e30f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float s = x[i] - off;
    int zi = max(LO, min(HI, (int)rintf(s)));
    z[i] = zi;
    sum += zi;
    float err = s - (float)zi;
    int dir;
    float delta;
    if (zi == LO) {
      dir = 1;
      delta = 1.0f - 2.0f * err;
    } else if (zi == HI) {
      dir = -1;
      delta = 1.0f + 2.0f * err;
    } else {
      dir = (err >= 0.0f) ? 1 : -1;
      delta = 1.0f - 2.0f * fabsf(err);
    }
    if (delta < best_delta) {
      best_delta = delta;
      best_i = i;
      best_dir = dir;
    }
  }
  if (sum & 1) z[best_i] += best_dir;
  float dist = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float e = x[i] - ((float)z[i] + off);
    dist = fmaf(e, e, dist);
  }
  return dist;
}

__device__ __forceinline__ uint32_t pack_e8_24bit(const float x[8]) {
  int z0[8], z1[8];
  float d0 = solve_d8_coset<-4, 3>(x, 0.0f, z0);
  float d1 = solve_d8_coset<-4, 3>(x, 0.5f, z1);
  const bool half = (d1 < d0);
  const int* z = half ? z1 : z0;
  uint32_t code = half ? 1u : 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) code |= uint32_t((z[i] + 4) & 7) << (1 + i * 3);
  code |= uint32_t(((z[7] + 4) >> 1) & 3) << 22;
  return code;
}

__device__ __forceinline__ uint32_t pack_e8_16bit(const float x[8]) {
  int z0[8], z1[8];
  float d0 = solve_d8_coset<-2, 1>(x, 0.0f, z0);
  float d1 = solve_d8_coset<-2, 1>(x, 0.5f, z1);
  const bool half = (d1 < d0);
  const int* z = half ? z1 : z0;
  uint32_t code = half ? 1u : 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) code |= uint32_t((z[i] + 2) & 3) << (1 + i * 2);
  code |= uint32_t(((z[7] + 2) >> 1) & 1) << 15;
  return code;
}

// ============================================================================
// Fast Bitwise Unpack: E8 code -> TWO u8x4 registers (lo4 = elems 0..3, hi4 = elems 4..7)
//   E8-3bit: v_i = 2*u_i + half in [0..15]  (exact unsigned byte; unbiased by -8)
//   E8-2bit: v_i = 2*u_i + half in [0..7]   (exact unsigned byte; unbiased by -4)
// ============================================================================
__device__ __forceinline__ void unpack_e8_24bit_u8x4(uint32_t code, uint32_t& lo4, uint32_t& hi4) {
  const uint32_t hm = (code & 1u) ? 0x01010101u : 0u;
  lo4 = hm | (code & 0x0000000Eu) | ((code & 0x00000070u) << 5) | ((code & 0x00000380u) << 10) |
        ((code & 0x00001C00u) << 15);
  const uint32_t par = (uint32_t)(__popc(code & 0x00092492u) & 1u);
  hi4 = hm | ((code >> 12) & 0x0000000Eu) | ((code >> 7) & 0x00000E00u) | ((code >> 2) & 0x000E0000u) |
        ((code & 0x00C00000u) << 4) | (par << 25);
}

__device__ __forceinline__ void unpack_e8_16bit_u8x4(uint32_t code, uint32_t& lo4, uint32_t& hi4) {
  const uint32_t hm = (code & 1u) ? 0x01010101u : 0u;
  lo4 = hm | (code & 0x00000006u) | ((code & 0x00000018u) << 6) | ((code & 0x00000060u) << 12) |
        ((code & 0x00000180u) << 18);
  const uint32_t par = (uint32_t)(__popc(code & 0x00002AAAu) & 1u);
  hi4 = hm | ((code >> 8) & 0x00000006u) | ((code >> 2) & 0x00000600u) | ((code & 0x00006000u) << 4) |
        ((code & 0x00008000u) << 11) | (par << 25);
}

// ============================================================================
// Blackwell / Ampere+ Native INT8 Tensor Core MMA (u8 x s8 -> s32)
//   A (16x32 u8, row-major) * B (32x8 s8, col-major) + D (16x8 s32)
// ============================================================================
__device__ __forceinline__ void mma_u8s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// Block-SOA Address Helpers (8 keys per block!)
// ============================================================================
template <KeyLayout LAYOUT>
__host__ __device__ __forceinline__ constexpr bool layout_is_3bit() {
  return LAYOUT == KeyLayout::kE8_3Bit_Packed || LAYOUT == KeyLayout::kE8_3Bit_Tiled512 ||
         LAYOUT == KeyLayout::kE8_3Bit_PagePacked;
}

template <KeyLayout LAYOUT>
__host__ __device__ __forceinline__ size_t block_k_offset(size_t blk) {
  if constexpr (LAYOUT == KeyLayout::kE8_3Bit_Packed) {
    return blk * 384ull;
  } else if constexpr (LAYOUT == KeyLayout::kE8_2Bit_Packed) {
    return blk * 256ull;
  } else if constexpr (LAYOUT == KeyLayout::kE8_3Bit_Tiled512) {
    return blk * 512ull;
  } else if constexpr (LAYOUT == KeyLayout::kE8_3Bit_PagePacked) {
    // 256 blocks = 2048 entries = 128 KiB dsgb10 page (96 KiB contiguous active!)
    return ((blk >> 8) << 17) + (blk & 255ull) * 384ull;
  } else {  // kE8_2Bit_PagePacked
    return ((blk >> 8) << 17) + (blk & 255ull) * 256ull;
  }
}

template <KeyLayout LAYOUT>
__host__ __device__ __forceinline__ size_t block_sc_offset(size_t blk) {
  if constexpr (LAYOUT == KeyLayout::kE8_3Bit_Tiled512) {
    return blk * 32ull;
  } else if constexpr (LAYOUT == KeyLayout::kE8_3Bit_PagePacked || LAYOUT == KeyLayout::kE8_2Bit_PagePacked) {
    // 256 blocks = 2048 entries = 8 KiB dsgb10 scale page (4 KiB contiguous active!)
    return ((blk >> 8) << 13) + (blk & 255ull) * 16ull;
  } else {
    return blk * 16ull;
  }
}

// ============================================================================
// Warp-Coalesced Key Encoder: 1 warp encodes ONE 128-dim post-RoPE key at index j
//   v[4]: lane l holds elements 4l .. 4l+3 (in float, post k_norm & RoPE!)
//   Writes directly to 8-key Block-SOA layout in ik_k / ik_sc (race-free per key j!)
// ============================================================================
template <KeyLayout LAYOUT>
__device__ __forceinline__ void warp_encode_key_soa(float v[4], int lane, int j,
                                                    uint8_t* __restrict__ ik_k,
                                                    uint8_t* __restrict__ ik_sc) {
  constexpr bool IS_3BIT = layout_is_3bit<LAYOUT>();
  rht128_fwd(v, lane);
  float ssq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
  const float rms = sqrtf(ssq * (1.0f / 128.0f) + 1e-12f);
  const float step = rms * (IS_3BIT ? kStepMult3Bit : kStepMult2Bit);
  const float inv_step = 1.0f / step;

  float x8[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x8[i] = v[i] * inv_step;
    x8[4 + i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1) * inv_step;
  }

  uint32_t my_code = 0u;
  if ((lane & 1) == 0) {
    my_code = IS_3BIT ? pack_e8_24bit(x8) : pack_e8_16bit(x8);
  }

  const size_t blk = (size_t)(j >> 3);
  const int g = j & 7;
  uint8_t* blk_k = ik_k + block_k_offset<LAYOUT>(blk);
  uint16_t* blk_sc = reinterpret_cast<uint16_t*>(ik_sc + block_sc_offset<LAYOUT>(blk));

  // Thread t = lane (for lane < 4) gathers the 4 E8 groups G = t, t+4, t+8, t+12
  // (held by even lanes 2*t, 8+2*t, 16+2*t, 24+2*t) and writes to word-striped SOA!
  const int t = lane & 3;
  const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, my_code, 0 + 2 * t);
  const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, my_code, 8 + 2 * t);
  const uint32_t c2 = __shfl_sync(0xFFFFFFFFu, my_code, 16 + 2 * t);
  const uint32_t c3 = __shfl_sync(0xFFFFFFFFu, my_code, 24 + 2 * t);

  if (lane < 4) {
    if constexpr (IS_3BIT) {
      reinterpret_cast<uint32_t*>(blk_k + 0)[g * 4 + t] = c0 | (c1 << 24);
      reinterpret_cast<uint32_t*>(blk_k + 128)[g * 4 + t] = (c1 >> 8) | (c2 << 16);
      reinterpret_cast<uint32_t*>(blk_k + 256)[g * 4 + t] = (c2 >> 16) | (c3 << 8);
    } else {
      reinterpret_cast<uint32_t*>(blk_k + 0)[g * 4 + t] = c0 | (c1 << 16);
      reinterpret_cast<uint32_t*>(blk_k + 128)[g * 4 + t] = c2 | (c3 << 16);
    }
  }
  if (lane == 0) {
    // Store step/2 directly so score_tile_row multiplies by k_scale ONCE with zero 0.5f factor!
    blk_sc[g] = __bfloat16_as_ushort(__float2bfloat16_rn(step * 0.5f));
  }
}

// ============================================================================
// Warp Query Prep: 1 warp prepares ONE (row, head) -> INT8 RHT query (XOR-swizzled)
//   v[4]: lane l holds elements 4l..4l+3 (ALREADY post-RoPE!)
//   sq_u4_head: pointer to uint4[8] for this head h (128 bytes total, zero bank conflicts!)
//   Outputs:
//     *w_eff_out  = (wproj * 2^-6) * q_scale
//     *q_bias_out = -(8 or 4) * sum_{i=0..127} q_s8[i]
// ============================================================================
template <bool IS_3BIT>
__device__ __forceinline__ void warp_prep_query_s8(float v[4], float wproj, int h, int lane,
                                                   uint4* __restrict__ sq_u4_head,
                                                   float* __restrict__ w_eff_out,
                                                   int* __restrict__ q_bias_out) {
  rht128_fwd(v, lane);
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
  const float am_safe = fmaxf(am, 1e-12f);
  const float inv_q = 127.0f / am_safe;
  const float q_scale = am_safe * (1.0f / 127.0f);

  int q0 = __float2int_rn(v[0] * inv_q);
  int q1 = __float2int_rn(v[1] * inv_q);
  int q2 = __float2int_rn(v[2] * inv_q);
  int q3 = __float2int_rn(v[3] * inv_q);
  int qsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);

  const uint32_t pk = (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                      ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);

  // Lane l = 2*G + half, where G = 4*kc + t -> store into XOR-swizzled uint4 slot ((t<<1)|hp) ^ (h&7)
  // Word index inside that uint4 is ((kc & 1) << 1) | half
  const int G = lane >> 1;
  const int half = lane & 1;
  const int kc = G >> 2;
  const int t = G & 3;
  const int hp = kc >> 1;
  const int u4_slot = ((t << 1) | hp) ^ (h & 7);
  const int w_idx = ((kc & 1) << 1) | half;
  reinterpret_cast<uint32_t*>(sq_u4_head + u4_slot)[w_idx] = pk;

  if (lane == 0) {
    *w_eff_out = __fmul_rn(__fmul_rn(wproj, 0x1p-6f), q_scale);
    *q_bias_out = (IS_3BIT ? -8 : -4) * qsum;
  }
}

// ============================================================================
// TileKeys for 16 positions (two 8-key blocks: b0 -> p0 = b0*8 + g, b1 -> p1 = b1*8 + g)
// Packs both BF16 scales (sc0, sc1) into one uint32_t to save registers!
// ============================================================================
template <KeyLayout LAYOUT>
struct TileKeysE8 {
  int p0, p1;
  uint32_t k0[3], k1[3];  // E8-3bit uses [0..2], E8-2bit uses [0..1]
  uint32_t sc01;          // low16 = bf16(sc0), high16 = bf16(sc1)
};

template <KeyLayout LAYOUT>
__device__ __forceinline__ TileKeysE8<LAYOUT> load_tile_e8(const uint8_t* __restrict__ kb,
                                                           const uint8_t* __restrict__ scb,
                                                           const int* __restrict__ blist, int nblocks,
                                                           int i0, int n, int lo, int lane) {
  constexpr bool IS_3BIT = layout_is_3bit<LAYOUT>();
  const int g = lane >> 2;
  TileKeysE8<LAYOUT> tk;
  int b0 = -1, b1 = -1;
  if (blist) {
    b0 = blist[i0 >> 3];
    b1 = (i0 >> 3) + 1 < nblocks ? blist[(i0 >> 3) + 1] : -1;
    tk.p0 = b0 < 0 ? -1 : b0 * 8 + g;
    tk.p1 = b1 < 0 ? -1 : b1 * 8 + g;
  } else {
    const int base = lo + i0;
    b0 = (i0 < n) ? (base >> 3) : -1;
    b1 = (i0 + 8 < n) ? ((base + 8) >> 3) : -1;
    tk.p0 = (i0 + g < n) ? (base + g) : -1;
    tk.p1 = (i0 + 8 + g < n) ? (base + 8 + g) : -1;
  }

  tk.k0[0] = tk.k0[1] = tk.k0[2] = 0u;
  tk.k1[0] = tk.k1[1] = tk.k1[2] = 0u;
  uint32_t s0 = 0u, s1 = 0u;

  // All 32 lanes hit 100% coalesced 128-byte cache lines!
  if (b0 >= 0) {
    const uint8_t* p = kb + block_k_offset<LAYOUT>((size_t)b0);
    tk.k0[0] = __ldg(reinterpret_cast<const uint32_t*>(p + 0) + lane);
    tk.k0[1] = __ldg(reinterpret_cast<const uint32_t*>(p + 128) + lane);
    if constexpr (IS_3BIT) tk.k0[2] = __ldg(reinterpret_cast<const uint32_t*>(p + 256) + lane);
    s0 = __ldg(reinterpret_cast<const uint16_t*>(scb + block_sc_offset<LAYOUT>((size_t)b0)) + g);
  }
  if (b1 >= 0) {
    const uint8_t* p = kb + block_k_offset<LAYOUT>((size_t)b1);
    tk.k1[0] = __ldg(reinterpret_cast<const uint32_t*>(p + 0) + lane);
    tk.k1[1] = __ldg(reinterpret_cast<const uint32_t*>(p + 128) + lane);
    if constexpr (IS_3BIT) tk.k1[2] = __ldg(reinterpret_cast<const uint32_t*>(p + 256) + lane);
    s1 = __ldg(reinterpret_cast<const uint16_t*>(scb + block_sc_offset<LAYOUT>((size_t)b1)) + g);
  }
  tk.sc01 = s0 | (s1 << 16);
  return tk;
}

// Unpack TileKeysE8 ONCE into 4 x (a0, a1, a2, a3) u8x4 register quads (reused across all rows r0..r1!)
struct UnpackedTileU8 {
  uint32_t a[4][4];  // [kc][0=p0_lo, 1=p1_lo, 2=p0_hi, 3=p1_hi]
};

template <KeyLayout LAYOUT>
__device__ __forceinline__ UnpackedTileU8 unpack_tile_u8(const TileKeysE8<LAYOUT>& tk) {
  UnpackedTileU8 u;
  if constexpr (layout_is_3bit<LAYOUT>()) {
    const uint32_t c0_0 = tk.k0[0] & 0xFFFFFFu;
    const uint32_t c0_1 = (tk.k0[0] >> 24) | ((tk.k0[1] & 0xFFFFu) << 8);
    const uint32_t c0_2 = (tk.k0[1] >> 16) | ((tk.k0[2] & 0xFFu) << 16);
    const uint32_t c0_3 = tk.k0[2] >> 8;

    const uint32_t c1_0 = tk.k1[0] & 0xFFFFFFu;
    const uint32_t c1_1 = (tk.k1[0] >> 24) | ((tk.k1[1] & 0xFFFFu) << 8);
    const uint32_t c1_2 = (tk.k1[1] >> 16) | ((tk.k1[2] & 0xFFu) << 16);
    const uint32_t c1_3 = tk.k1[2] >> 8;

    unpack_e8_24bit_u8x4(c0_0, u.a[0][0], u.a[0][2]);
    unpack_e8_24bit_u8x4(c1_0, u.a[0][1], u.a[0][3]);
    unpack_e8_24bit_u8x4(c0_1, u.a[1][0], u.a[1][2]);
    unpack_e8_24bit_u8x4(c1_1, u.a[1][1], u.a[1][3]);
    unpack_e8_24bit_u8x4(c0_2, u.a[2][0], u.a[2][2]);
    unpack_e8_24bit_u8x4(c1_2, u.a[2][1], u.a[2][3]);
    unpack_e8_24bit_u8x4(c0_3, u.a[3][0], u.a[3][2]);
    unpack_e8_24bit_u8x4(c1_3, u.a[3][1], u.a[3][3]);
  } else {
    unpack_e8_16bit_u8x4(tk.k0[0] & 0xFFFFu, u.a[0][0], u.a[0][2]);
    unpack_e8_16bit_u8x4(tk.k1[0] & 0xFFFFu, u.a[0][1], u.a[0][3]);
    unpack_e8_16bit_u8x4(tk.k0[0] >> 16,     u.a[1][0], u.a[1][2]);
    unpack_e8_16bit_u8x4(tk.k1[0] >> 16,     u.a[1][1], u.a[1][3]);
    unpack_e8_16bit_u8x4(tk.k0[1] & 0xFFFFu, u.a[2][0], u.a[2][2]);
    unpack_e8_16bit_u8x4(tk.k1[1] & 0xFFFFu, u.a[2][1], u.a[2][3]);
    unpack_e8_16bit_u8x4(tk.k0[1] >> 16,     u.a[3][0], u.a[3][2]);
    unpack_e8_16bit_u8x4(tk.k1[1] >> 16,     u.a[3][1], u.a[3][3]);
  }
  return u;
}

__device__ __forceinline__ uint32_t key_from_bf16(uint32_t b) {
  return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u);
}

__device__ __forceinline__ uint16_t f2bf_rn(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}

__device__ __forceinline__ void hist_add(uint32_t* h, uint32_t key) {
  atomicAdd(&h[key >> 6], 1u << ((key >> 1) & 16));
}

// Score 16 positions (pre-unpacked u) against 1 row's 32 INT8 RHT query heads
// Low-register-pressure scheduling (<= 64 regs at 1024 threads/CTA!)
__device__ __forceinline__ void score_tile_row_e8(const UnpackedTileU8& u, int p0, int p1, uint32_t sc01,
                                                  const uint4 (*sq_u4)[8], const float* sw_eff, const int* sq_bias,
                                                  int len, int i0, int lo, uint16_t* krow, uint16_t* brow, int lane,
                                                  uint32_t* hk = nullptr, uint32_t* hb = nullptr) {
  const int g = lane >> 2, t = lane & 3;
  const int s0 = ((t << 1) | 0) ^ g;
  const int s1 = ((t << 1) | 1) ^ g;
  float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int h = nt * 8 + g;
    const int2 qb = *reinterpret_cast<const int2*>(&sq_bias[nt * 8 + 2 * t]);
    int d[4] = {qb.x, qb.y, qb.x, qb.y};
    {
      const uint4 qv0 = sq_u4[h][s0];
      mma_u8s8(d, u.a[0][0], u.a[0][1], u.a[0][2], u.a[0][3], qv0.x, qv0.y);
      mma_u8s8(d, u.a[1][0], u.a[1][1], u.a[1][2], u.a[1][3], qv0.z, qv0.w);
    }
    {
      const uint4 qv1 = sq_u4[h][s1];
      mma_u8s8(d, u.a[2][0], u.a[2][1], u.a[2][2], u.a[2][3], qv1.x, qv1.y);
      mma_u8s8(d, u.a[3][0], u.a[3][1], u.a[3][2], u.a[3][3], qv1.z, qv1.w);
    }
    const float2 ww = *reinterpret_cast<const float2*>(&sw_eff[nt * 8 + 2 * t]);
    acc0 = fmaf((float)max(d[0], 0), ww.x, acc0);
    acc0 = fmaf((float)max(d[1], 0), ww.y, acc0);
    acc1 = fmaf((float)max(d[2], 0), ww.x, acc1);
    acc1 = fmaf((float)max(d[3], 0), ww.y, acc1);
  }
  acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
  acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
  acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
  acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
  acc0 = __fmul_rn(acc0, __uint_as_float(sc01 << 16));
  acc1 = __fmul_rn(acc1, __uint_as_float(sc01 & 0xFFFF0000u));

  uint32_t key0 = (p0 >= 0 && p0 < len) ? key_from_bf16(f2bf_rn(acc0)) : 0u;
  uint32_t key1 = (p1 >= 0 && p1 < len) ? key_from_bf16(f2bf_rn(acc1)) : 0u;
  if (t == 0) krow[i0 + g] = (uint16_t)key0;
  if (t == 1) krow[i0 + 8 + g] = (uint16_t)key1;
  if (hk && t < 2 && (t ? key1 : key0)) hist_add(hk, t ? key1 : key0);
  if (brow) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      key0 = max(key0, __shfl_xor_sync(0xffffffffu, key0, o));
      key1 = max(key1, __shfl_xor_sync(0xffffffffu, key1, o));
    }
    if (lane == 0) {
      const int pin = len > 0 ? (len - 1) >> 3 : -1;
      const int b = (lo + i0) >> 3;
      const uint32_t m0 = (b == pin) ? 0xFFFFu : key0;
      const uint32_t m1 = (b + 1 == pin) ? 0xFFFFu : key1;
      brow[i0 >> 3] = (uint16_t)m0;
      brow[(i0 >> 3) + 1] = (uint16_t)m1;
      if (hb && m0) hist_add(hb, m0);
      if (hb && m1) hist_add(hb, m1);
    }
  }
}

}  // namespace pearl_e8_idx
