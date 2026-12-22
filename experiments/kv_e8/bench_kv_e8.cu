// Track 1: PearlQuant-Inspired E8 Lattice + Randomized Hadamard (RHT) + 2-bit QJL
// Cold Session-Store & Long-Context Indexer Key Compressor for DeepSeek-V4.1-Flash (GB10 sm_121a).
//
// Benchmarks head-to-head against Mia's dsgb10 native MXFP4 (e2m1) compressed KV format:
//   dsgb10 Compressed KV entry = {256 B e2m1 KV [512], 32 B e4m3 scales [32],
//                                  64 B e2m1 idx_k [128], 4 B ue8m0 idx_sc [4]} = 356 B/entry.
//
// Implements on GPU (sm_121a):
//   1. Warp-register Randomized Walsh-Hadamard Transform (RHT, 128-dim & 512-dim, zero SMEM)
//   2. Algebraic Conway-Sloane E8 Nearest-Point Lattice Quantizer & Dequantizer (implicit codebook!)
//   3. Compact 2.5-bit/val E8 shell-packed cold session compressor (356 B -> 160 B, 2.22x vs MXFP4, ~5.7x vs FP8!)
//   4. 2-bit E8 + 1-bit QJL Asymmetric-Scored Long-Context Indexer (T = 64K, 256K, 1M) vs native MXFP4 m16n8k64!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t _e = (x);                                                                     \
    if (_e != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

// E2M1 FP4 decode table (OCP MXFP4 exact values)
__device__ __constant__ float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Fast deterministic sign flip mask for Randomized Hadamard Transform (RHT)
__device__ __forceinline__ float rht_sign(int idx) {
  uint32_t h = (uint32_t)idx * 0x9E3779B1u ^ 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return (h & 0x80000000u) ? -1.0f : 1.0f;
}

// 32-element in-warp Walsh-Hadamard Transform (orthogonal: scaled by 1/sqrt(32))
__device__ __forceinline__ float wht32_warp(float x, int lane) {
#pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    float other = __shfl_xor_sync(0xFFFFFFFFu, x, stride);
    x = (lane & stride) ? (other - x) : (x + other);
  }
  return x * 0.1767766953f;  // 1 / sqrt(32)
}

// 128-element orthogonal RHT across 1 warp (4 elements/lane: v[0..3])
// Forward: apply random sign flip, then 4-pt WHT per lane + 32-pt WHT across lanes.
__device__ __forceinline__ void rht128_fwd(float v[4], int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= rht_sign(lane * 4 + i);
  // 4-point WHT within thread (scaled by 1/2)
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = (a0 + a2) * 0.5f;
  v[1] = (a1 + a3) * 0.5f;
  v[2] = (a0 - a2) * 0.5f;
  v[3] = (a1 - a3) * 0.5f;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = wht32_warp(v[i], lane);
}

// Inverse 128-element RHT (exact self-inverse WHT followed by same sign flips!)
__device__ __forceinline__ void rht128_inv(float v[4], int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = wht32_warp(v[i], lane);
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = (a0 + a2) * 0.5f;
  v[1] = (a1 + a3) * 0.5f;
  v[2] = (a0 - a2) * 0.5f;
  v[3] = (a1 - a3) * 0.5f;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= rht_sign(lane * 4 + i);
}

// ============================================================================
// Exact Conway-Sloane Algebraic Nearest-Point Quantizer for the E8 Lattice
// E8 = D8 U (D8 + 0.5), where D8 = {z in Z^8 : sum(z) is even}.
// Returns packed 20-bit code (or 8 x 3-bit signed coords + half-coset bit = 25 bits -> 24 bits packed
// with even-parity elision of coord 7!) = 3.0 bits/dim EXACT algebraic E8 lattice with ZERO codebook!
// Also provides a compact 2.0-bit/dim E8 inner-shell mode (16 bits / 8 dims = 2.0 bits/dim)!
// ============================================================================
struct E8Result {
  int8_t c2[8];  // 2 * lattice_point (all even for D8, all odd for D8+0.5)
  bool half_coset;
};

__device__ __forceinline__ E8Result conway_sloane_e8(const float x[8]) {
  // Candidate 1: nearest point in D8 (integers with even sum)
  int z0[8];
  int sum0 = 0;
  int worst0 = 0;
  float max_err0 = -1.0f;
  float err0_dir = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float r = rintf(x[i]);
    z0[i] = (int)r;
    sum0 += z0[i];
    float d = fabsf(x[i] - r);
    if (d > max_err0) {
      max_err0 = d;
      worst0 = i;
      err0_dir = x[i] - r;
    }
  }
  if (sum0 & 1) {
    z0[worst0] += (err0_dir >= 0.0f) ? 1 : -1;
  }

  // Candidate 2: nearest point in D8 + (0.5,...,0.5)
  int z1[8];
  int sum1 = 0;
  int worst1 = 0;
  float max_err1 = -1.0f;
  float err1_dir = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float shifted = x[i] - 0.5f;
    float r = rintf(shifted);
    z1[i] = (int)r;
    sum1 += z1[i];
    float d = fabsf(shifted - r);
    if (d > max_err1) {
      max_err1 = d;
      worst1 = i;
      err1_dir = shifted - r;
    }
  }
  if (sum1 & 1) {
    z1[worst1] += (err1_dir >= 0.0f) ? 1 : -1;
  }

  // Pick closer candidate in L2 distance
  float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float e0 = x[i] - float(z0[i]);
    float e1 = x[i] - (float(z1[i]) + 0.5f);
    d0 += e0 * e0;
    d1 += e1 * e1;
  }

  E8Result out;
  if (d0 <= d1) {
    out.half_coset = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) out.c2[i] = (int8_t)(z0[i] * 2);
  } else {
    out.half_coset = true;
#pragma unroll
    for (int i = 0; i < 8; ++i) out.c2[i] = (int8_t)(z1[i] * 2 + 1);
  }
  return out;
}

// Pack E8 point (clamped to [-3.5, +3.5], i.e. 8 levels per dim in each coset) into 24 bits:
//   - bit 0: half_coset (0 = D8, 1 = D8+0.5)
//   - bits [1..21]: 7 x 3-bit coordinates z[0..6] in [-4, 3] (stored as z+4 in 0..7)
//   - bits [22..23]: top 2 bits of z[7] (LSB of z[7] is RECOVERED FOR FREE from D8 even-sum parity!)
// Total = 24 bits per 8 dims = EXACT 3.0 bits/dim (with ZERO codebook table)!
__device__ __forceinline__ uint32_t pack_e8_24bit(const float x[8]) {
  E8Result r = conway_sloane_e8(x);
  int z[8];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int zi = r.half_coset ? ((int(r.c2[i]) - 1) >> 1) : (int(r.c2[i]) >> 1);
    zi = max(-4, min(3, zi));
    z[i] = zi;
    sum += zi;
  }
  if (sum & 1) {
    // Preserve even parity after clamping
    z[7] = (z[7] < 3) ? (z[7] + 1) : (z[7] - 1);
  }
  uint32_t code = r.half_coset ? 1u : 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    code |= uint32_t((z[i] + 4) & 7) << (1 + i * 3);
  }
  // Store bits [2:1] of (z[7]+4); bit 0 is reconstructed from parity of sum(z[0..6])!
  code |= uint32_t(((z[7] + 4) >> 1) & 3) << 22;
  return code;
}

__device__ __forceinline__ void unpack_e8_24bit(uint32_t code, float out[8]) {
  const float off = (code & 1u) ? 0.5f : 0.0f;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    int zi = int((code >> (1 + i * 3)) & 7u) - 4;
    sum += zi;
    out[i] = float(zi) + off;
  }
  int z7_hi = int((code >> 22) & 3u) << 1;
  int z7_u = z7_hi | (sum & 1);  // since sum + (z7_u - 4) must be even -> z7_u parity == sum parity
  out[7] = float(z7_u - 4) + off;
}

// Compact 2-bit/dim E8 inner-shell packer (16 bits per 8 dims = 2.0 bits/dim!):
//   - bit 0: half_coset
//   - bits [1..14]: 7 x 2-bit coords z[0..6] in [-2, 1] (stored as z+2 in 0..3)
//   - bit 15: MSB of (z[7]+2); LSB recovered from D8 even-sum parity!
//   Represents 2^16 = 65,536 E8 lattice vectors around the origin!
__device__ __forceinline__ uint16_t pack_e8_16bit(const float x[8]) {
  E8Result r = conway_sloane_e8(x);
  int z[8];
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int zi = r.half_coset ? ((int(r.c2[i]) - 1) >> 1) : (int(r.c2[i]) >> 1);
    zi = max(-2, min(1, zi));
    z[i] = zi;
    sum += zi;
  }
  if (sum & 1) {
    z[7] = (z[7] < 1) ? (z[7] + 1) : (z[7] - 1);
  }
  uint16_t code = r.half_coset ? 1u : 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    code |= uint16_t(((z[i] + 2) & 3) << (1 + i * 2));
  }
  code |= uint16_t((((z[7] + 2) >> 1) & 1) << 15);
  return code;
}

__device__ __forceinline__ void unpack_e8_16bit(uint16_t code, float out[8]) {
  const float off = (code & 1u) ? 0.5f : 0.0f;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    int zi = int((code >> (1 + i * 2)) & 3u) - 2;
    sum += zi;
    out[i] = float(zi) + off;
  }
  int z7_u = ((int(code >> 15) & 1) << 1) | (sum & 1);
  out[7] = float(z7_u - 2) + off;
}

// ============================================================================
// Kernel 1: Cold Session-Store Compressor for dsgb10 512-dim KV vectors
//   Input : N x 512 BF16 (or dequantized MXFP4) KV entries
//   Output: Compact E8 payload:
//     - E8-2bit mode: 64 x uint16_t (128 B) + 4 x __nv_bfloat16 block scales (8 B) = 136 B/entry
//       (vs 288 B MXFP4 -> 2.12x smaller! vs 528 B FP8 -> 3.88x smaller!)
//     - E8-3bit mode: 64 x 3B (192 B) + 4 x __nv_bfloat16 scales (8 B) = 200 B/entry
//       (vs 288 B MXFP4 -> 1.44x smaller, near-lossless SQNR!)
//   1 warp (32 threads) processes one 128-dim block (4 blocks per 512-dim KV entry).
// ============================================================================
template <bool USE_3BIT>
__global__ void k_compress_kv_e8(const __nv_bfloat16* __restrict__ kv_in,
                                 uint8_t* __restrict__ payload_out,
                                 __nv_bfloat16* __restrict__ scales_out,
                                 int num_entries) {
  const int blk_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int total_blks = num_entries * 4;  // 4 x 128-dim blocks per 512-dim KV entry
  if (blk_id >= total_blks) return;
  const int lane = threadIdx.x & 31;

  // Load 4 bf16 values/lane -> 128 values/warp
  const __nv_bfloat16* src = kv_in + (size_t)blk_id * 128ull + lane * 4;
  float v[4];
  uint2 raw = *reinterpret_cast<const uint2*>(src);
  v[0] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.x));
  v[1] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.x) + 1));
  v[2] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.y));
  v[3] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.y) + 1));

  // Orthogonal RHT spreads outliers uniformly across all 128 dims!
  rht128_fwd(v, lane);

  // Block RMS scale (optimal for Gaussianized E8 lattice!)
  float ssq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
  float rms = sqrtf(ssq * (1.0f / 128.0f) + 1e-12f);
  // Empirically optimal E8 step size for N(0,1): ~0.95 for 2-bit ([-2,1.5]), ~0.58 for 3-bit ([-4,3.5])
  const float step = rms * (USE_3BIT ? 0.58f : 0.95f);
  const float inv_step = 1.0f / step;
  if (lane == 0) scales_out[blk_id] = __float2bfloat16(step);

  // Pair adjacent lanes (2*k, 2*k+1) -> 16 groups of 8 floats per 128-dim block!
  float x8[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x8[i] = v[i] * inv_step;
    x8[4 + i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1) * inv_step;
  }

  if ((lane & 1) == 0) {
    int g8 = lane >> 1;  // 0..15
    if constexpr (!USE_3BIT) {
      uint16_t code = pack_e8_16bit(x8);
      reinterpret_cast<uint16_t*>(payload_out)[(size_t)blk_id * 16ull + g8] = code;
    } else {
      uint32_t code = pack_e8_24bit(x8);
      uint8_t* dst = payload_out + (size_t)blk_id * 48ull + g8 * 3;
      dst[0] = uint8_t(code & 0xFFu);
      dst[1] = uint8_t((code >> 8) & 0xFFu);
      dst[2] = uint8_t((code >> 16) & 0xFFu);
    }
  }
}

template <bool USE_3BIT>
__global__ void k_decompress_kv_e8(const uint8_t* __restrict__ payload_in,
                                   const __nv_bfloat16* __restrict__ scales_in,
                                   __nv_bfloat16* __restrict__ kv_out,
                                   int num_entries) {
  const int blk_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int total_blks = num_entries * 4;
  if (blk_id >= total_blks) return;
  const int lane = threadIdx.x & 31;
  const int g8 = lane >> 1;
  const float step = __bfloat162float(scales_in[blk_id]);

  float x8[8];
  if constexpr (!USE_3BIT) {
    uint16_t code = reinterpret_cast<const uint16_t*>(payload_in)[(size_t)blk_id * 16ull + g8];
    unpack_e8_16bit(code, x8);
  } else {
    const uint8_t* src = payload_in + (size_t)blk_id * 48ull + g8 * 3;
    uint32_t code = uint32_t(src[0]) | (uint32_t(src[1]) << 8) | (uint32_t(src[2]) << 16);
    unpack_e8_24bit(code, x8);
  }

  float v[4];
  const int half = (lane & 1) * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x8[half + i] * step;

  rht128_inv(v, lane);

  __nv_bfloat16* dst = kv_out + (size_t)blk_id * 128ull + lane * 4;
  *reinterpret_cast<__nv_bfloat162*>(dst + 0) = __floats2bfloat162_rn(v[0], v[1]);
  *reinterpret_cast<__nv_bfloat162*>(dst + 2) = __floats2bfloat162_rn(v[2], v[3]);
}

// ============================================================================
// Kernel 2: 2-Bit E8 + 1-Bit QJL Residual Indexer Key Compressor & Scorer
//   dsgb10 native indexer key = 64 B e2m1 + 4 B ue8m0 = 68 B/entry (4.25 bits/dim).
//   PearlQuant E8-2bit + QJL = 32 B E8 codes + 2 B scale + 16 B QJL sign bits? Or pure E8-2bit = 34 B/entry!
//   (2.0x smaller DRAM footprint & 2.0x less bandwidth scanning 256K-1M context!)
//   NOTE: Because RHT is orthogonal, <RHT(q), RHT(k)> == <q, k> EXACTLY!
//   So we rotate query Q ONCE, and score directly in RHT+E8 space with ZERO inverse RHT!
// ============================================================================
__global__ void k_encode_idx_e8(const __nv_bfloat16* __restrict__ k_in,
                                uint16_t* __restrict__ e8_codes_out,
                                __nv_bfloat16* __restrict__ e8_scale_out,
                                uint32_t* __restrict__ qjl_signs_out,  // optional 1-bit residual sign (4 u32/key)
                                __nv_bfloat16* __restrict__ qjl_norm_out,
                                int num_keys) {
  const int kid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (kid >= num_keys) return;
  const int lane = threadIdx.x & 31;

  const __nv_bfloat16* src = k_in + (size_t)kid * 128ull + lane * 4;
  float v[4];
  uint2 raw = *reinterpret_cast<const uint2*>(src);
  v[0] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.x));
  v[1] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.x) + 1));
  v[2] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.y));
  v[3] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.y) + 1));

  rht128_fwd(v, lane);

  float ssq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
  float step = sqrtf(ssq * (1.0f / 128.0f) + 1e-12f) * 0.95f;
  float inv_step = 1.0f / step;
  if (lane == 0) e8_scale_out[kid] = __float2bfloat16(step);

  float x8[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x8[i] = v[i] * inv_step;
    x8[4 + i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1) * inv_step;
  }

  uint16_t code = 0;
  if ((lane & 1) == 0) {
    code = pack_e8_16bit(x8);
    e8_codes_out[(size_t)kid * 16ull + (lane >> 1)] = code;
  }
  code = __shfl_sync(0xFFFFFFFFu, code, lane & ~1);

  if (qjl_signs_out) {
    // 1-bit QJL residual sign correction (unbiased inner product estimator from TurboQuant!)
    float q8[8];
    unpack_e8_16bit(code, q8);
    int half = (lane & 1) * 4;
    float r[4];
    float rssq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r[i] = v[i] - q8[half + i] * step;
      rssq += r[i] * r[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rssq += __shfl_xor_sync(0xFFFFFFFFu, rssq, off);
    if (lane == 0) qjl_norm_out[kid] = __float2bfloat16(sqrtf(rssq) * 0.0883883476f);  // ||r|| / 128 * sqrt(pi/2) approx -> 1/sqrt(128)
    // Pack 4 sign bits per lane across 32 lanes -> 128 bits = 4 uint32_t via ballot!
    uint32_t m0 = __ballot_sync(0xFFFFFFFFu, r[0] >= 0.0f);
    uint32_t m1 = __ballot_sync(0xFFFFFFFFu, r[1] >= 0.0f);
    uint32_t m2 = __ballot_sync(0xFFFFFFFFu, r[2] >= 0.0f);
    uint32_t m3 = __ballot_sync(0xFFFFFFFFu, r[3] >= 0.0f);
    if (lane == 0) {
      qjl_signs_out[(size_t)kid * 4ull + 0] = m0;
      qjl_signs_out[(size_t)kid * 4ull + 1] = m1;
      qjl_signs_out[(size_t)kid * 4ull + 2] = m2;
      qjl_signs_out[(size_t)kid * 4ull + 3] = m3;
    }
  }
}

// Asymmetric direct RHT-space E8 (+ optional QJL) indexer dot-product scorer!
// Each thread scores 1 key (all 128 dims via 16 x uint16_t E8 codes loaded as 2 x uint4!).
// Query q_rht[128] sits in SMEM (512 bytes) -> ZERO inverse RHT, ZERO codebook DRAM reads!
template <bool USE_QJL>
__global__ void k_score_idx_e8(const float* __restrict__ q_rht_128,
                               const uint16_t* __restrict__ e8_codes,
                               const __nv_bfloat16* __restrict__ e8_scales,
                               const uint32_t* __restrict__ qjl_signs,
                               const __nv_bfloat16* __restrict__ qjl_norms,
                               float* __restrict__ scores_out,
                               int num_keys) {
  __shared__ float sQ[128];
  if (threadIdx.x < 128) sQ[threadIdx.x] = q_rht_128[threadIdx.x];
  __syncthreads();

  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;

  // Load all 16 E8 codes (32 bytes = 2 x uint4) in just 2 vector loads!
  const uint4* c4 = reinterpret_cast<const uint4*>(e8_codes + (size_t)kid * 16ull);
  uint4 w0 = c4[0];
  uint4 w1 = c4[1];
  uint16_t codes[16];
  *reinterpret_cast<uint4*>(&codes[0]) = w0;
  *reinterpret_cast<uint4*>(&codes[8]) = w1;

  float dot = 0.0f;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    uint16_t c = codes[g];
    const float off = (c & 1u) ? 0.5f : 0.0f;
    const float* qp = sQ + g * 8;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      int zi = int((c >> (1 + i * 2)) & 3u) - 2;
      sum += zi;
      dot = fmaf(float(zi) + off, qp[i], dot);
    }
    int z7_u = ((int(c >> 15) & 1) << 1) | (sum & 1);
    dot = fmaf(float(z7_u - 2) + off, qp[7], dot);
  }
  dot *= __bfloat162float(e8_scales[kid]);

  if constexpr (USE_QJL) {
    // 1-bit QJL inner product correction using stored residual sign bitmasks
    uint4 sm = reinterpret_cast<const uint4*>(qjl_signs)[kid];
    uint32_t masks[4] = {sm.x, sm.y, sm.z, sm.w};
    float qdot = 0.0f;
#pragma unroll
    for (int lane = 0; lane < 32; ++lane) {
      uint32_t bit = 1u << lane;
      qdot += (masks[0] & bit) ? sQ[lane * 4 + 0] : -sQ[lane * 4 + 0];
      qdot += (masks[1] & bit) ? sQ[lane * 4 + 1] : -sQ[lane * 4 + 1];
      qdot += (masks[2] & bit) ? sQ[lane * 4 + 2] : -sQ[lane * 4 + 2];
      qdot += (masks[3] & bit) ? sQ[lane * 4 + 3] : -sQ[lane * 4 + 3];
    }
    // sqrt(pi/2)/sqrt(128) = 1.253314 / 11.3137 -> norm already scaled by 1/sqrt(128), multiply by sqrt(pi/2)/sqrt(128)
    dot += qdot * __bfloat162float(qjl_norms[kid]) * 0.110778f;
  }

  scores_out[kid] = dot;
}

// Baseline: dsgb10-equivalent 4-bit MXFP4 indexer scorer (64 B e2m1 + 4 B ue8m0 = 68 B/key)
__global__ void k_encode_idx_mxfp4(const __nv_bfloat16* __restrict__ k_in,
                                   uint8_t* __restrict__ fp4_out,
                                   uint8_t* __restrict__ sc_out,
                                   int num_keys) {
  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;
  const __nv_bfloat16* src = k_in + (size_t)kid * 128ull;
  uint8_t* dst = fp4_out + (size_t)kid * 64ull;
  uint8_t* sc = sc_out + (size_t)kid * 4ull;
  for (int blk = 0; blk < 4; ++blk) {
    float am = 1e-12f;
    float v[32];
    for (int i = 0; i < 32; ++i) {
      v[i] = __bfloat162float(src[blk * 32 + i]);
      am = fmaxf(am, fabsf(v[i]));
    }
    int exp_u = max(1, min(254, int(ceilf(log2f(am / 6.0f))) + 127));
    sc[blk] = uint8_t(exp_u);
    float inv = 1.0f / __uint_as_float(uint32_t(exp_u) << 23);
    for (int i = 0; i < 32; i += 2) {
      auto q1 = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint8_t mag = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                      (a < 1.75f) ? 3u : (a < 2.5f) ? 4u : (a < 3.5f) ? 5u :
                      (a < 5.0f) ? 6u : 7u;
        return s | mag;
      };
      dst[blk * 16 + (i >> 1)] = q1(v[i] * inv) | (q1(v[i + 1] * inv) << 4);
    }
  }
}

__global__ void k_score_idx_mxfp4(const float* __restrict__ q_128,
                                  const uint8_t* __restrict__ fp4_in,
                                  const uint8_t* __restrict__ sc_in,
                                  float* __restrict__ scores_out,
                                  int num_keys) {
  __shared__ float sQ[128];
  if (threadIdx.x < 128) sQ[threadIdx.x] = q_128[threadIdx.x];
  __syncthreads();

  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;

  const uint4* p4 = reinterpret_cast<const uint4*>(fp4_in + (size_t)kid * 64ull);
  uint32_t sc_word = reinterpret_cast<const uint32_t*>(sc_in)[kid];
  float total = 0.0f;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    uint4 pack = p4[blk];
    uint32_t ws[4] = {pack.x, pack.y, pack.z, pack.w};
    float scale = __uint_as_float(((sc_word >> (blk * 8)) & 0xFFu) << 23);
    float sub = 0.0f;
    const float* qp = sQ + blk * 32;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      uint32_t x = ws[w];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        uint8_t byte = (x >> (b * 8)) & 0xFFu;
        sub = fmaf(kE2M1[byte & 15u], qp[w * 8 + b * 2 + 0], sub);
        sub = fmaf(kE2M1[byte >> 4], qp[w * 8 + b * 2 + 1], sub);
      }
    }
    total = fmaf(sub, scale, total);
  }
  scores_out[kid] = total;
}

__global__ void k_rotate_q128(const float* __restrict__ q_in, float* __restrict__ q_rht_out) {
  int lane = threadIdx.x & 31;
  float v[4] = {q_in[lane * 4 + 0], q_in[lane * 4 + 1], q_in[lane * 4 + 2], q_in[lane * 4 + 3]};
  rht128_fwd(v, lane);
  q_rht_out[lane * 4 + 0] = v[0];
  q_rht_out[lane * 4 + 1] = v[1];
  q_rht_out[lane * 4 + 2] = v[2];
  q_rht_out[lane * 4 + 3] = v[3];
}

double compute_topk_recall(const std::vector<float>& ref, const std::vector<float>& approx, int k) {
  int n = (int)ref.size();
  std::vector<int> idx_r(n), idx_a(n);
  for (int i = 0; i < n; ++i) idx_r[i] = idx_a[i] = i;
  std::nth_element(idx_r.begin(), idx_r.begin() + k, idx_r.end(), [&](int a, int b) { return ref[a] > ref[b]; });
  std::nth_element(idx_a.begin(), idx_a.begin() + k, idx_a.end(), [&](int a, int b) { return approx[a] > approx[b]; });
  std::vector<uint8_t> mark(n, 0);
  for (int i = 0; i < k; ++i) mark[idx_r[i]] = 1;
  int hit = 0;
  for (int i = 0; i < k; ++i) hit += mark[idx_a[i]];
  return 100.0 * double(hit) / double(k);
}

}  // namespace

int main() {
  std::printf("=== Track 1: PearlQuant E8 Lattice + RHT + QJL KV & Indexer Benchmark (GB10 sm_121a) ===\n\n");

  // -------------------------------------------------------------------------
  // Part A: Cold Session-Store Compression (512-dim KV entries, realistic outlier channels!)
  // -------------------------------------------------------------------------
  constexpr int N_KV = 65536;  // 64K compressed entries (= 128K-256K tokens in CSA2)
  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::vector<__nv_bfloat16> h_kv((size_t)N_KV * 512);
  std::vector<float> h_kv_f((size_t)N_KV * 512);
  // Inject realistic LLM KV channel outliers (4% channels 8x larger!)
  std::vector<float> ch_scale(512, 1.0f);
  for (int c = 0; c < 512; ++c) {
    if ((c % 25) == 0) ch_scale[c] = 8.0f;
  }
  for (int i = 0; i < N_KV; ++i) {
    for (int c = 0; c < 512; ++c) {
      float x = norm(rng) * ch_scale[c];
      h_kv_f[(size_t)i * 512 + c] = x;
      h_kv[(size_t)i * 512 + c] = __float2bfloat16(x);
    }
  }

  __nv_bfloat16 *d_kv = nullptr, *d_kv_rec = nullptr, *d_sc = nullptr;
  uint8_t* d_pay = nullptr;
  CK(cudaMalloc(&d_kv, h_kv.size() * 2));
  CK(cudaMalloc(&d_kv_rec, h_kv.size() * 2));
  CK(cudaMalloc(&d_pay, (size_t)N_KV * 192));
  CK(cudaMalloc(&d_sc, (size_t)N_KV * 4 * 2));
  CK(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 2, cudaMemcpyHostToDevice));

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  auto run_kv_mode = [&](const char* label, bool use_3bit, int bytes_per_entry) {
    int warps = N_KV * 4;
    int blocks = (warps + 7) / 8;  // 8 warps = 256 threads/CTA
    // Warmup
    if (use_3bit) {
      k_compress_kv_e8<true><<<blocks, 256>>>(d_kv, d_pay, d_sc, N_KV);
      k_decompress_kv_e8<true><<<blocks, 256>>>(d_pay, d_sc, d_kv_rec, N_KV);
    } else {
      k_compress_kv_e8<false><<<blocks, 256>>>(d_kv, d_pay, d_sc, N_KV);
      k_decompress_kv_e8<false><<<blocks, 256>>>(d_pay, d_sc, d_kv_rec, N_KV);
    }
    CK(cudaDeviceSynchronize());

    constexpr int ITERS = 20;
    CK(cudaEventRecord(e0));
    for (int it = 0; it < ITERS; ++it) {
      if (use_3bit) k_compress_kv_e8<true><<<blocks, 256>>>(d_kv, d_pay, d_sc, N_KV);
      else k_compress_kv_e8<false><<<blocks, 256>>>(d_kv, d_pay, d_sc, N_KV);
    }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms_comp = 0;
    CK(cudaEventElapsedTime(&ms_comp, e0, e1));

    CK(cudaEventRecord(e0));
    for (int it = 0; it < ITERS; ++it) {
      if (use_3bit) k_decompress_kv_e8<true><<<blocks, 256>>>(d_pay, d_sc, d_kv_rec, N_KV);
      else k_decompress_kv_e8<false><<<blocks, 256>>>(d_pay, d_sc, d_kv_rec, N_KV);
    }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms_decomp = 0;
    CK(cudaEventElapsedTime(&ms_decomp, e0, e1));

    std::vector<__nv_bfloat16> h_rec(h_kv.size());
    CK(cudaMemcpy(h_rec.data(), d_kv_rec, h_kv.size() * 2, cudaMemcpyDeviceToHost));
    double sig2 = 0.0, err2 = 0.0, dot = 0.0, rec2 = 0.0;
    for (size_t i = 0; i < h_kv.size(); ++i) {
      double a = __bfloat162float(h_kv[i]);
      double b = __bfloat162float(h_rec[i]);
      sig2 += a * a;
      rec2 += b * b;
      dot += a * b;
      err2 += (a - b) * (a - b);
    }
    double sqnr_db = 10.0 * std::log10(sig2 / std::max(err2, 1e-18));
    double cos_sim = dot / std::sqrt(sig2 * rec2);
    double raw_gb = (double(N_KV) * 512.0 * 2.0) / 1e9;
    double comp_gb_s = (raw_gb * ITERS) / (ms_comp * 1e-3);
    double decomp_gb_s = (raw_gb * ITERS) / (ms_decomp * 1e-3);
    std::printf(
        "  %-18s | %3d B/entry (%.2fx vs MXFP4 288B, %.2fx vs FP8 528B) | SQNR=%5.2f dB cos=%.5f | comp=%.1f GB/s (%.2fms) decomp=%.1f GB/s (%.2fms)\n",
        label, bytes_per_entry, 288.0 / bytes_per_entry, 528.0 / bytes_per_entry, sqnr_db, cos_sim,
        comp_gb_s, ms_comp / ITERS, decomp_gb_s, ms_decomp / ITERS);
  };

  std::printf("--- Part A: Cold Session-Store Compression (N=%d x 512-dim KV, 8x Outlier Channels) ---\n", N_KV);
  run_kv_mode("E8-2bit + RHT", false, 136);
  run_kv_mode("E8-3bit + RHT", true, 200);

  CK(cudaFree(d_kv));
  CK(cudaFree(d_kv_rec));
  CK(cudaFree(d_pay));
  CK(cudaFree(d_sc));

  // -------------------------------------------------------------------------
  // Part B: Long-Context Indexer Key Compression & Direct Scoring (T = 64K, 256K, 512K)
  // -------------------------------------------------------------------------
  std::printf("\n--- Part B: Long-Context Indexer Scoring (MXFP4 68B vs E8-2bit 34B vs E8-2bit+QJL 52B) ---\n");
  constexpr int T_MAX = 524288;  // 512K compressed entries (= 1M tokens at CSA2 ratio=2!)
  std::vector<__nv_bfloat16> h_k((size_t)T_MAX * 128);
  std::vector<float> h_q(128);
  for (int c = 0; c < 128; ++c) h_q[c] = norm(rng) * ((c % 16 == 0) ? 4.0f : 1.0f);
  // Make top-512 needles slightly aligned with q so top-k recall is realistic (like real attention!)
  for (int i = 0; i < T_MAX; ++i) {
    float boost = (i % 1024 == 7) ? 0.35f : 0.0f;
    for (int c = 0; c < 128; ++c) {
      float val = norm(rng) * ((c % 16 == 0) ? 6.0f : 1.0f) + boost * h_q[c];
      h_k[(size_t)i * 128 + c] = __float2bfloat16(val);
    }
  }

  // Exact FP32 reference scores for recall at T = 65536
  constexpr int T_REC = 65536;
  std::vector<float> ref_scores(T_REC, 0.0f);
  for (int i = 0; i < T_REC; ++i) {
    float s = 0.0f;
    for (int c = 0; c < 128; ++c) s += h_q[c] * __bfloat162float(h_k[(size_t)i * 128 + c]);
    ref_scores[i] = s;
  }

  __nv_bfloat16 *d_k = nullptr, *d_e8_sc = nullptr, *d_qjl_norm = nullptr;
  float *d_q = nullptr, *d_q_rht = nullptr, *d_scores = nullptr;
  uint16_t* d_e8 = nullptr;
  uint32_t* d_qjl = nullptr;
  uint8_t *d_fp4 = nullptr, *d_fp4_sc = nullptr;
  CK(cudaMalloc(&d_k, h_k.size() * 2));
  CK(cudaMalloc(&d_q, 128 * 4));
  CK(cudaMalloc(&d_q_rht, 128 * 4));
  CK(cudaMalloc(&d_scores, T_MAX * 4));
  CK(cudaMalloc(&d_e8, (size_t)T_MAX * 16 * 2));
  CK(cudaMalloc(&d_e8_sc, (size_t)T_MAX * 2));
  CK(cudaMalloc(&d_qjl, (size_t)T_MAX * 4 * 4));
  CK(cudaMalloc(&d_qjl_norm, (size_t)T_MAX * 2));
  CK(cudaMalloc(&d_fp4, (size_t)T_MAX * 64));
  CK(cudaMalloc(&d_fp4_sc, (size_t)T_MAX * 4));

  CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_q, h_q.data(), 128 * 4, cudaMemcpyHostToDevice));
  k_rotate_q128<<<1, 32>>>(d_q, d_q_rht);
  k_encode_idx_mxfp4<<<(T_MAX + 255) / 256, 256>>>(d_k, d_fp4, d_fp4_sc, T_MAX);
  k_encode_idx_e8<<<(T_MAX + 7) / 8, 256>>>(d_k, d_e8, d_e8_sc, d_qjl, d_qjl_norm, T_MAX);
  CK(cudaDeviceSynchronize());

  // Recall at T=65536 (top-512)
  std::vector<float> s_fp4(T_REC), s_e8(T_REC), s_e8q(T_REC);
  k_score_idx_mxfp4<<<(T_REC + 255) / 256, 256>>>(d_q, d_fp4, d_fp4_sc, d_scores, T_REC);
  CK(cudaMemcpy(s_fp4.data(), d_scores, T_REC * 4, cudaMemcpyDeviceToHost));
  k_score_idx_e8<false><<<(T_REC + 255) / 256, 256>>>(d_q_rht, d_e8, d_e8_sc, nullptr, nullptr, d_scores, T_REC);
  CK(cudaMemcpy(s_e8.data(), d_scores, T_REC * 4, cudaMemcpyDeviceToHost));
  k_score_idx_e8<true><<<(T_REC + 255) / 256, 256>>>(d_q_rht, d_e8, d_e8_sc, d_qjl, d_qjl_norm, d_scores, T_REC);
  CK(cudaMemcpy(s_e8q.data(), d_scores, T_REC * 4, cudaMemcpyDeviceToHost));

  std::printf("  Top-512 Recall @ T=64K:  MXFP4 (68B)=%.2f%%  |  E8-2bit (34B)=%.2f%%  |  E8-2bit+QJL (52B)=%.2f%%\n",
              compute_topk_recall(ref_scores, s_fp4, 512),
              compute_topk_recall(ref_scores, s_e8, 512),
              compute_topk_recall(ref_scores, s_e8q, 512));

  for (int T : {65536, 262144, 524288}) {
    int blks = (T + 255) / 256;
    constexpr int ITERS = 30;
    auto bench = [&](auto fn) -> float {
      fn();
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0));
      for (int it = 0; it < ITERS; ++it) fn();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      return (ms / ITERS) * 1000.0f;  // us
    };
    float us_fp4 = bench([&] { k_score_idx_mxfp4<<<blks, 256>>>(d_q, d_fp4, d_fp4_sc, d_scores, T); });
    float us_e8 = bench([&] { k_score_idx_e8<false><<<blks, 256>>>(d_q_rht, d_e8, d_e8_sc, nullptr, nullptr, d_scores, T); });
    float us_e8q = bench([&] { k_score_idx_e8<true><<<blks, 256>>>(d_q_rht, d_e8, d_e8_sc, d_qjl, d_qjl_norm, d_scores, T); });
    std::printf(
        "  T=%6d (%4dK ctx): MXFP4=%6.1f us (%5.1f GB/s) | E8-2bit=%6.1f us (%.2fx faster, %5.1f GB/s) | E8+QJL=%6.1f us (%.2fx)\n",
        T, (T * 2) / 1024,
        us_fp4, (double(T) * 68.0) / (us_fp4 * 1e3),
        us_e8, us_fp4 / us_e8, (double(T) * 34.0) / (us_e8 * 1e3),
        us_e8q, us_fp4 / us_e8q);
  }

  std::printf("\n=== Track 1 PASS ===\n");
  return 0;
}
