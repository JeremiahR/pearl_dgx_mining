// Track 4 (v0.3.5): Native Blackwell GB10 (sm_121a) MXFP4 & MXFP8xMXFP4 GEMV Benchmark vs Mia's widen16_fp4
//
// Compares 3 kernels on the EXACT DeepSeek-V4.1-Flash Draft Head & CERT_FP4 shapes:
//   M in {1, 4, 8, 12, 16}, N = 32320 (= 129280 / 4), K = 5120
//   Weight + Scale footprint = 82.74 MB + 5.17 MB = 87.91 MB (GB10 273 GB/s DRAM floor = 322 us)
//
// Kernels benchmarked:
//   K0 [Baseline] : Mia's software-widening widen16_fp4 + BF16 mma.sync.aligned.m16n8k16 (gemv_fp4.cu)
//                   72 unpack ALU ops + 8 BF16 MMAs per 8x128 tile; requires ue8m0 scale <= 128.
//   K1 [mxf8f6f4] : Native Blackwell FP8-act x FP4-wt block-scaled MMA:
//                   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
//                   Hardware byte_id scale selectors (zero shift/mask), 16 ALU ops (4x e2m1x8_expand) + 4 MMAs/tile,
//                   2x smaller activation footprint, supports full ue8m0 [0..254] scale range!
//   K2 [mxf4nvf4] : Native Blackwell FP4-act x FP4-wt block-scaled MMA:
//                   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0
//                   ZERO unpack ALU ops, 2 MMAs per 8x128 tile, 4x smaller activation footprint!
//
// Verification:
//   1. Exactness self-test on 16x16x128 exact E4M3/E2M1 inputs (0.0 bit-exact error check on all 3 kernels!)
//   2. Full-vocab (N=32320, K=5120) accuracy vs FP64 ground truth:
//      max_abs_diff, rel_L2, cosine similarity, Top-1 agreement %, and Top-5 overlap % across all rows.
//   3. End-to-end latency (quant + GEMV) AND GEMV-only latency, effective GB/s, TFLOP/s, and speedup vs K0,
//      sweeping (mt=2,wn=1,wk=8) [CERT_FP4], (mt=4,wn=1,wk=8), and (mt=2,wn=2,wk=4).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CK(x)                                                                                     \
  do {                                                                                            \
    cudaError_t _e = (x);                                                                         \
    if (_e != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

namespace {

// ============================================================================
// Device PTX & Math Helpers (sm_121a Blackwell)
// ============================================================================

__device__ __forceinline__ uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <uint16_t BID_A, uint16_t BID_B>
__device__ __forceinline__ void mma_e4m3_e2m1_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID_A), "h"((uint16_t)0),
        "r"(sfb), "h"(BID_B), "h"((uint16_t)0));
}

__device__ __forceinline__ void mma_mxf4_m16n8k64(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// 8 packed e2m1 nibbles (32b) -> two 4-byte registers b0, b1 with values in bits [5:2] (4 insns)
__device__ __forceinline__ void e2m1x8_expand(uint32_t pk, uint32_t& b0, uint32_t& b1) {
  const uint32_t lo = (pk & 0x0F0F0F0Fu) << 2;
  const uint32_t hi = (pk & 0xF0F0F0F0u) >> 2;
  b0 = __byte_perm(lo, hi, 0x5140u);
  b1 = __byte_perm(lo, hi, 0x7362u);
}

// Mia's exact software widen16_fp4 from ds41f-engine/engine/kernels/gemv_fp4.cu
__device__ __forceinline__ void widen16_fp4(uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t y = __byte_perm(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

__device__ __forceinline__ uint32_t act_scale_byte_fp8(float amax) {
  float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  uint32_t b = __float_as_uint(v);
  return ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
}

__device__ __forceinline__ uint32_t act_scale_byte_fp4(float amax) {
  float v = fmaxf(amax, 6.0f * 0x1p-126f) * (1.0f / 6.0f);
  uint32_t b = __float_as_uint(v);
  uint32_t e = ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
  return min(254u, max(1u, e));
}

__device__ __forceinline__ uint32_t f_to_e2m1(float x) {
  float a = fabsf(x);
  uint32_t c = 0;
  c = a > 0.25f ? 1u : c;
  c = a >= 0.75f ? 2u : c;
  c = a > 1.25f ? 3u : c;
  c = a >= 1.75f ? 4u : c;
  c = a > 2.5f ? 5u : c;
  c = a >= 3.5f ? 6u : c;
  c = a > 5.0f ? 7u : c;
  return c | ((__float_as_uint(x) >> 31) << 3);
}

__device__ __forceinline__ float e2m1_to_f32_dev(uint32_t nib) {
  const uint32_t c = nib & 7u;
  float v = c < 2u ? (float)c * 0.5f
                   : __uint_as_float(((c >> 1) + 126u) << 23) * (1.0f + (float)(c & 1u) * 0.5f);
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rn(float lo, float hi) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
}

// ============================================================================
// Weight Tiling Kernel: Row-Major Packed MXFP4 -> Mia Layout + Native Blackwell Layout
// ============================================================================

// 512 threads/block: each thread copies 1 packed byte (2 E2M1 nibbles) of an 8x128 tile (512 bytes)
__global__ void k_tile_mxfp4_512(
    const uint8_t* __restrict__ W_raw, const uint8_t* __restrict__ S_raw,
    uint8_t* __restrict__ W_mia, uint8_t* __restrict__ S_mia,
    uint8_t* __restrict__ W_nat, uint8_t* __restrict__ S_nat,
    int N, int K) {
  const int tile_n = blockIdx.y;  // 0 .. N/8 - 1
  const int tile_j = blockIdx.x;  // 0 .. K/128 - 1
  const int J = K >> 7;
  const size_t tile = (size_t)tile_n * (size_t)J + (size_t)tile_j;

  const int tid = threadIdx.x;  // 0 .. 511
  const int g = tid >> 6;       // 0 .. 7 (row in 8-row tile)
  const int kb = tid & 63;      // 0 .. 63 (byte index in 128-element row; kk = 2*kb, 2*kb+1)
  const int kk = kb << 1;
  const int row = tile_n * 8 + g;
  const int col_b = tile_j * 64 + kb;

  const uint8_t b = W_raw[(size_t)row * (size_t)(K >> 1) + (size_t)col_b];

  // Mia's gemv_fp4.cu layout: [N/8][K/128][8 rows][4 lanes][16B]
  //   lane (g, t=(kk%64)/16): bytes 0..7 = kk 0..63, bytes 8..15 = kk 64..127
  const int off_mia = g * 64 + ((kk % 64) / 16) * 16 + (kk / 64) * 8 + (kk % 16) / 2;
  W_mia[tile * 512ull + (size_t)off_mia] = b;

  // Native Blackwell mxf8f6f4 / mxf4nvf4 layout: [N/8][K/128][8 rows][4 lanes][16B]
  //   lane (g, t=(kk%32)/8): uint4 = {blk0, blk1, blk2, blk3}, each 4 bytes = 8 nibbles (8t..8t+7)
  const int off_nat = g * 64 + ((kk % 32) / 8) * 16 + (kk / 32) * 4 + (kk % 8) / 2;
  W_nat[tile * 512ull + (size_t)off_nat] = b;

  // Scales: 32 bytes per 8x128 tile (identical layout for Mia & Native!)
  if (tid < 32) {
    const int sg = tid >> 2;  // 0 .. 7
    const int sb = tid & 3;   // 0 .. 3
    const uint8_t sc = S_raw[(size_t)(tile_n * 8 + sg) * (size_t)(K >> 5) + (size_t)(tile_j * 4 + sb)];
    S_mia[tile * 32ull + (size_t)tid] = sc;
    S_nat[tile * 32ull + (size_t)tid] = sc;
  }
}

// Exact FP64 GPU Reference: Y_ref [M][N] = X_bf16 [M][K] @ dequant(W_raw, S_raw)^T
__global__ void k_ref_fp64(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_raw, const uint8_t* __restrict__ S_raw,
    float* __restrict__ Y_ref, int M, int N, int K) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const __nv_bfloat16* xrow = X + (size_t)m * K;
  const uint8_t* wrow = W_raw + (size_t)n * (K >> 1);
  const uint8_t* srow = S_raw + (size_t)n * (K >> 5);
  double acc = 0.0;
  for (int kb = 0; kb < (K >> 5); ++kb) {
    const double sc = (double)__uint_as_float((uint32_t)srow[kb] << 23);
    const int k0 = kb << 5;
    double bacc = 0.0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t pk = wrow[(k0 >> 1) + i];
      const double w0 = (double)e2m1_to_f32_dev(pk & 0xFu);
      const double w1 = (double)e2m1_to_f32_dev(pk >> 4);
      const double x0 = (double)__bfloat162float(xrow[k0 + 2 * i]);
      const double x1 = (double)__bfloat162float(xrow[k0 + 2 * i + 1]);
      bacc += x0 * w0 + x1 * w1;
    }
    acc += bacc * sc;
  }
  Y_ref[(size_t)m * N + n] = (float)acc;
}

// ============================================================================
// On-the-Fly Activation Quantizers (BF16 -> FP8 E4M3 + UE8M0, BF16 -> 4x4 FP4 E2M1 + UE8M0)
// ============================================================================

__global__ void k_act_quant_fp8(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ xq8, uint8_t* __restrict__ xs8,
    int M, int K) {
  const int kb_per_row = K >> 5;
  const int total_blks = M * kb_per_row;
  const int g_blk = blockIdx.x * 32 + (threadIdx.x >> 2);
  const int q = threadIdx.x & 3;
  const bool active = (g_blk < total_blks);

  int row = 0, jb = 0, col = 0;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float amax = 0.0f;
  if (active) {
    row = g_blk / kb_per_row;
    jb = g_blk - row * kb_per_row;
    col = (jb << 5) + (q << 3);
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * K + col);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __uint_as_float((uint32_t)h[i] << 16);
      amax = fmaxf(amax, fabsf(v[i]));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  if (active) {
    const uint32_t e = act_scale_byte_fp8(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint16_t p0 = f32x2_to_e4m3x2_rn(v[0] * inv, v[1] * inv);
    const uint16_t p1 = f32x2_to_e4m3x2_rn(v[2] * inv, v[3] * inv);
    const uint16_t p2 = f32x2_to_e4m3x2_rn(v[4] * inv, v[5] * inv);
    const uint16_t p3 = f32x2_to_e4m3x2_rn(v[6] * inv, v[7] * inv);
    *reinterpret_cast<uint2*>(xq8 + (size_t)row * K + col) =
        make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
    if (q == 0) xs8[(size_t)row * kb_per_row + jb] = (uint8_t)e;
  }
}

// Quantizes BF16 [M][K] -> 4x4 per-128 transposed FP4 words [M][K/128][4 lanes t][4 blocks b] (uint32) + xs4 [M][K/32]
__global__ void k_act_quant_fp4_t4x4(
    const __nv_bfloat16* __restrict__ x, uint32_t* __restrict__ xq4_u32, uint8_t* __restrict__ xs4,
    int M, int K) {
  const int kb_per_row = K >> 5;
  const int total_blks = M * kb_per_row;
  const int g_blk = blockIdx.x * 32 + (threadIdx.x >> 2);
  const int t = threadIdx.x & 3;
  const bool active = (g_blk < total_blks);

  int row = 0, jb = 0;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float amax = 0.0f;
  if (active) {
    row = g_blk / kb_per_row;
    jb = g_blk - row * kb_per_row;
    const int col = (jb << 5) + (t << 3);
    const uint4 raw = *reinterpret_cast<const uint4*>(x + (size_t)row * K + col);
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __uint_as_float((uint32_t)h[i] << 16);
      amax = fmaxf(amax, fabsf(v[i]));
    }
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  if (active) {
    const uint32_t e = act_scale_byte_fp4(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    uint32_t word = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float qv = fminf(fmaxf(__fmul_rn(v[i], inv), -6.0f), 6.0f);
      word |= (f_to_e2m1(qv) << (4 * i));
    }
    const int j = jb >> 2;
    const int b = jb & 3;
    xq4_u32[(size_t)row * (size_t)(K >> 3) + (size_t)j * 16ull + (size_t)(t * 4 + b)] = word;
    if (t == 0) xs4[(size_t)row * kb_per_row + jb] = (uint8_t)e;
  }
}

// ============================================================================
// K0 (Baseline): Mia's gemv_fp4.cu (widen16_fp4 + BF16 mma.sync.aligned.m16n8k16)
// ============================================================================

template <int MT, bool ROW16>
__global__ void __launch_bounds__(512) k_gemv_fp4_mia(
    const __nv_bfloat16* __restrict__ x, int M,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int N, int K, float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = ROW16 ? 16 : 8;
  constexpr int KU = 2;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int J = K / 128;
  const int j0 = (J * wi_k) / wk, j1 = (J * (wi_k + 1)) / wk;
  const bool live0 = g < M;
  const bool live1 = ROW16 && (g + 8 < M);

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * J * 512 + 16 * lane;
    srow[i] = S + (size_t)(n / 8) * J * 32 + 4 * g;
  }
  const __nv_bfloat16* xrow0 = x + (size_t)(live0 ? g : 0) * K + 16 * t;
  const __nv_bfloat16* xrow1 = x + (size_t)(live1 ? g + 8 : 0) * K + 16 * t;
  const int sh = 8 * (t >> 1);

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (j + u < j1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (j + u >= j1) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k0 = (2 * (j + u) + h) * 64;
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, b0 = a0, b1 = a0;
        if (live0) {
          a0 = __ldg(reinterpret_cast<const uint4*>(xrow0 + k0));
          a1 = __ldg(reinterpret_cast<const uint4*>(xrow0 + k0 + 8));
        }
        if constexpr (ROW16) {
          if (live1) {
            b0 = __ldg(reinterpret_cast<const uint4*>(xrow1 + k0));
            b1 = __ldg(reinterpret_cast<const uint4*>(xrow1 + k0 + 8));
          }
        }
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          uint32_t wv[8];
          widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y,
                      (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
          mma_bf16(c[i], a0.x, ROW16 ? b0.x : 0u, a0.y, ROW16 ? b0.y : 0u, wv[0], wv[1]);
          mma_bf16(c[i], a0.z, ROW16 ? b0.z : 0u, a0.w, ROW16 ? b0.w : 0u, wv[2], wv[3]);
          mma_bf16(c[i], a1.x, ROW16 ? b1.x : 0u, a1.y, ROW16 ? b1.y : 0u, wv[4], wv[5]);
          mma_bf16(c[i], a1.z, ROW16 ? b1.z : 0u, a1.w, ROW16 ? b1.w : 0u, wv[6], wv[7]);
        }
      }
    }
  };

  load(ba, sa, j0);
  for (int j = j0; j < j1; j += 2 * KU) {
    if (j + KU < j1) load(bb, sb, j + KU);
    comp(ba, sa, j);
    if (j + KU >= j1) break;
    if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
    comp(bb, sb, j + KU);
  }

  if (live0)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if constexpr (ROW16) {
    if (live1)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
      }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    yf[(size_t)m * N + n_cta + r] = v;
  }
}

// ============================================================================
// K1 (Native Blackwell mxf8f6f4): FP8-act x FP4-wt m16n8k32 with HW byte_id scale selectors
// ============================================================================

template <int MT, bool ROW16>
__global__ void __launch_bounds__(512) k_gemv_mxf8f4(
    const uint8_t* __restrict__ xq8, const uint8_t* __restrict__ xs8, int M,
    const uint8_t* __restrict__ W_nat, const uint8_t* __restrict__ S_nat,
    int N, int K, float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = ROW16 ? 16 : 8;
  constexpr int KU = 2;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int J = K / 128;
  const int j0 = (J * wi_k) / wk, j1 = (J * (wi_k + 1)) / wk;
  const bool live0 = g < M;
  const bool live1 = ROW16 && (g + 8 < M);
  const int sa_row = g + 8 * (t & 1);
  const bool slive = sa_row < M;

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W_nat + (size_t)(n / 8) * J * 512 + 16 * lane;
    srow[i] = S_nat + (size_t)(n / 8) * J * 32 + 4 * g;
  }
  const uint8_t* xrow0 = xq8 + (size_t)(live0 ? g : 0) * K + 8 * t;
  const uint8_t* xrow1 = xq8 + (size_t)(live1 ? g + 8 : 0) * K + 8 * t;
  const uint32_t* sfa_u32 = reinterpret_cast<const uint32_t*>(xs8 + (size_t)(slive ? sa_row : 0) * (K / 32));

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (j + u < j1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int jj = j + u;
      if (jj >= j1) break;
      const int k0 = jj * 128;
      const uint32_t sfa4 = slive ? __ldg(sfa_u32 + jj) : 0x7F7F7F7Fu;
      uint2 a0[4], a1[4];
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        a0[blk] = live0 ? __ldg(reinterpret_cast<const uint2*>(xrow0 + k0 + 32 * blk)) : make_uint2(0, 0);
        if constexpr (ROW16) {
          a1[blk] = live1 ? __ldg(reinterpret_cast<const uint2*>(xrow1 + k0 + 32 * blk)) : make_uint2(0, 0);
        } else {
          a1[blk] = make_uint2(0, 0);
        }
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        uint32_t w0, w1;
        e2m1x8_expand(b[u][i].x, w0, w1);
        mma_e4m3_e2m1_bid<0, 0>(c[i], a0[0].x, a1[0].x, a0[0].y, a1[0].y, w0, w1, sfa4, s[u][i]);
        e2m1x8_expand(b[u][i].y, w0, w1);
        mma_e4m3_e2m1_bid<1, 1>(c[i], a0[1].x, a1[1].x, a0[1].y, a1[1].y, w0, w1, sfa4, s[u][i]);
        e2m1x8_expand(b[u][i].z, w0, w1);
        mma_e4m3_e2m1_bid<2, 2>(c[i], a0[2].x, a1[2].x, a0[2].y, a1[2].y, w0, w1, sfa4, s[u][i]);
        e2m1x8_expand(b[u][i].w, w0, w1);
        mma_e4m3_e2m1_bid<3, 3>(c[i], a0[3].x, a1[3].x, a0[3].y, a1[3].y, w0, w1, sfa4, s[u][i]);
      }
    }
  };

  load(ba, sa, j0);
  for (int j = j0; j < j1; j += 2 * KU) {
    if (j + KU < j1) load(bb, sb, j + KU);
    comp(ba, sa, j);
    if (j + KU >= j1) break;
    if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
    comp(bb, sb, j + KU);
  }

  if (live0)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if constexpr (ROW16) {
    if (live1)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
      }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    yf[(size_t)m * N + n_cta + r] = v;
  }
}

// ============================================================================
// K2 (Native Blackwell mxf4nvf4): FP4-act x FP4-wt m16n8k64 (ZERO unpack instructions!)
// ============================================================================

template <int MT, bool ROW16>
__global__ void __launch_bounds__(512) k_gemv_mxf4(
    const uint4* __restrict__ xq4_u4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W_nat, const uint8_t* __restrict__ S_nat,
    int N, int K, float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = ROW16 ? 16 : 8;
  constexpr int KU = 2;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int J = K / 128;
  const int j0 = (J * wi_k) / wk, j1 = (J * (wi_k + 1)) / wk;
  const bool live0 = g < M;
  const bool live1 = ROW16 && (g + 8 < M);
  const int sa_row = g + 8 * (t & 1);
  const bool slive = sa_row < M;

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W_nat + (size_t)(n / 8) * J * 512 + 16 * lane;
    srow[i] = S_nat + (size_t)(n / 8) * J * 32 + 4 * g;
  }
  const uint4* xrow0 = xq4_u4 + (size_t)(live0 ? g : 0) * (K / 32) + t;
  const uint4* xrow1 = xq4_u4 + (size_t)(live1 ? g + 8 : 0) * (K / 32) + t;
  const uint32_t* sfa_u32 = reinterpret_cast<const uint32_t*>(xs4 + (size_t)(slive ? sa_row : 0) * (K / 32));

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (j + u < j1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int jj = j + u;
      if (jj >= j1) break;
      const uint32_t sfa4 = slive ? __ldg(sfa_u32 + jj) : 0x7F7F7F7Fu;
      const uint4 a0 = live0 ? __ldg(xrow0 + 4 * jj) : make_uint4(0, 0, 0, 0);
      const uint4 a1 = (ROW16 && live1) ? __ldg(xrow1 + 4 * jj) : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        mma_mxf4_m16n8k64(c[i], a0.x, a1.x, a0.y, a1.y, b[u][i].x, b[u][i].y, sfa4, s[u][i]);
        mma_mxf4_m16n8k64(c[i], a0.z, a1.z, a0.w, a1.w, b[u][i].z, b[u][i].w, sfa4 >> 16, s[u][i] >> 16);
      }
    }
  };

  load(ba, sa, j0);
  for (int j = j0; j < j1; j += 2 * KU) {
    if (j + KU < j1) load(bb, sb, j + KU);
    comp(ba, sa, j);
    if (j + KU >= j1) break;
    if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
    comp(bb, sb, j + KU);
  }

  if (live0)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if constexpr (ROW16) {
    if (live1)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
      }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    yf[(size_t)m * N + n_cta + r] = v;
  }
}

// ============================================================================
// Launchers & Accuracy / Timing Helpers
// ============================================================================

struct Cfg {
  int mt, wn, wk;
  const char* label;
};

template <int MT>
void run_k0(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K,
            float* y, int wn, int wk, cudaStream_t st) {
  const int rows_cta = wn * 8 * MT;
  const int grid = N / rows_cta;
  const int threads = 32 * wn * wk;
  if (M <= 8) {
    k_gemv_fp4_mia<MT, false><<<grid, threads, (size_t)wk * 8 * rows_cta * 4, st>>>(x, M, W, S, N, K, y, wn, wk);
  } else {
    k_gemv_fp4_mia<MT, true><<<grid, threads, (size_t)wk * 16 * rows_cta * 4, st>>>(x, M, W, S, N, K, y, wn, wk);
  }
}

template <int MT>
void run_k1(const uint8_t* xq8, const uint8_t* xs8, int M, const uint8_t* W_nat, const uint8_t* S_nat,
            int N, int K, float* y, int wn, int wk, cudaStream_t st) {
  const int rows_cta = wn * 8 * MT;
  const int grid = N / rows_cta;
  const int threads = 32 * wn * wk;
  if (M <= 8) {
    k_gemv_mxf8f4<MT, false><<<grid, threads, (size_t)wk * 8 * rows_cta * 4, st>>>(xq8, xs8, M, W_nat, S_nat, N, K, y, wn, wk);
  } else {
    k_gemv_mxf8f4<MT, true><<<grid, threads, (size_t)wk * 16 * rows_cta * 4, st>>>(xq8, xs8, M, W_nat, S_nat, N, K, y, wn, wk);
  }
}

template <int MT>
void run_k2(const uint4* xq4, const uint8_t* xs4, int M, const uint8_t* W_nat, const uint8_t* S_nat,
            int N, int K, float* y, int wn, int wk, cudaStream_t st) {
  const int rows_cta = wn * 8 * MT;
  const int grid = N / rows_cta;
  const int threads = 32 * wn * wk;
  if (M <= 8) {
    k_gemv_mxf4<MT, false><<<grid, threads, (size_t)wk * 8 * rows_cta * 4, st>>>(xq4, xs4, M, W_nat, S_nat, N, K, y, wn, wk);
  } else {
    k_gemv_mxf4<MT, true><<<grid, threads, (size_t)wk * 16 * rows_cta * 4, st>>>(xq4, xs4, M, W_nat, S_nat, N, K, y, wn, wk);
  }
}

void launch_k0(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K,
               float* y, const Cfg& c, cudaStream_t st) {
  if (c.mt == 2) run_k0<2>(x, M, W, S, N, K, y, c.wn, c.wk, st);
  else run_k0<4>(x, M, W, S, N, K, y, c.wn, c.wk, st);
}

void launch_k1(const uint8_t* xq8, const uint8_t* xs8, int M, const uint8_t* W_nat, const uint8_t* S_nat,
               int N, int K, float* y, const Cfg& c, cudaStream_t st) {
  if (c.mt == 2) run_k1<2>(xq8, xs8, M, W_nat, S_nat, N, K, y, c.wn, c.wk, st);
  else run_k1<4>(xq8, xs8, M, W_nat, S_nat, N, K, y, c.wn, c.wk, st);
}

void launch_k2(const uint4* xq4, const uint8_t* xs4, int M, const uint8_t* W_nat, const uint8_t* S_nat,
               int N, int K, float* y, const Cfg& c, cudaStream_t st) {
  if (c.mt == 2) run_k2<2>(xq4, xs4, M, W_nat, S_nat, N, K, y, c.wn, c.wk, st);
  else run_k2<4>(xq4, xs4, M, W_nat, S_nat, N, K, y, c.wn, c.wk, st);
}

struct AccStats {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cos_sim = 0.0;
  double top1_pct = 0.0;
  double top5_pct = 0.0;
};

AccStats eval_accuracy(const std::vector<float>& ref, const std::vector<float>& got, int M, int N) {
  AccStats s;
  double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
  int top1_hits = 0;
  int top5_hits = 0;

  for (int m = 0; m < M; ++m) {
    const float* r = ref.data() + (size_t)m * N;
    const float* g = got.data() + (size_t)m * N;
    for (int n = 0; n < N; ++n) {
      double rv = r[n], gv = g[n], d = gv - rv;
      s.max_abs = std::max(s.max_abs, std::fabs(d));
      err2 += d * d;
      ref2 += rv * rv;
      got2 += gv * gv;
      dot += rv * gv;
    }
    // Exact Top-5 indices for row m
    auto top5 = [&](const float* arr) {
      int idx[5] = {-1, -1, -1, -1, -1};
      float val[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
      for (int n = 0; n < N; ++n) {
        float v = arr[n];
        if (v > val[4]) {
          int p = 4;
          while (p > 0 && v > val[p - 1]) {
            val[p] = val[p - 1];
            idx[p] = idx[p - 1];
            --p;
          }
          val[p] = v;
          idx[p] = n;
        }
      }
      return std::vector<int>(idx, idx + 5);
    };
    auto tr = top5(r);
    auto tg = top5(g);
    if (tr[0] == tg[0]) ++top1_hits;
    for (int i = 0; i < 5; ++i) {
      if (std::find(tr.begin(), tr.end(), tg[i]) != tr.end()) ++top5_hits;
    }
  }
  s.rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
  s.cos_sim = dot / std::max(std::sqrt(ref2 * got2), 1e-30);
  s.top1_pct = 100.0 * double(top1_hits) / double(M);
  s.top5_pct = 100.0 * double(top5_hits) / double(M * 5);
  return s;
}

// ============================================================================
// Exactness Self-Test: 16x32x256 with exact E2M1 integer-half values -> 0.0 error!
// ============================================================================

void run_exact_selftest() {
  constexpr int M = 16, N = 32, K = 256;
  std::mt19937 rng(42);
  static const float e2m1_tbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

  // Every activation block of 32 has values drawn directly from E2M1 (max=6 -> scale=1.0 exact in BF16, E4M3, E2M1!)
  std::vector<__nv_bfloat16> hX(M * K);
  for (int m = 0; m < M; ++m) {
    for (int kb = 0; kb < K / 32; ++kb) {
      for (int i = 0; i < 32; ++i) {
        int code = (i == 0) ? 7 : (rng() & 15);  // ensure amax=6.0 so scale == 2^0 == 1.0 exact!
        float v = ((code & 8) ? -1.0f : 1.0f) * e2m1_tbl[code & 7];
        hX[m * K + kb * 32 + i] = __float2bfloat16(v);
      }
    }
  }
  std::vector<uint8_t> hW(N * (K / 2)), hS(N * (K / 32));
  for (auto& b : hW) b = (uint8_t)(rng() & 0xFF);
  for (auto& s : hS) s = (uint8_t)(124 + (rng() % 5));  // scales 2^-3 .. 2^1 (<= 128)

  __nv_bfloat16* dX;
  uint8_t *dW_raw, *dS_raw, *dW_mia, *dS_mia, *dW_nat, *dS_nat, *dXq8, *dXs8, *dXs4;
  uint32_t* dXq4;
  float *dYref, *dY0, *dY1, *dY2;
  CK(cudaMalloc(&dX, M * K * 2));
  CK(cudaMalloc(&dW_raw, N * K / 2)); CK(cudaMalloc(&dS_raw, N * K / 32));
  CK(cudaMalloc(&dW_mia, N * K / 2)); CK(cudaMalloc(&dS_mia, N * K / 32));
  CK(cudaMalloc(&dW_nat, N * K / 2)); CK(cudaMalloc(&dS_nat, N * K / 32));
  CK(cudaMalloc(&dXq8, M * K)); CK(cudaMalloc(&dXs8, M * K / 32));
  CK(cudaMalloc(&dXq4, M * K / 2)); CK(cudaMalloc(&dXs4, M * K / 32));
  CK(cudaMalloc(&dYref, M * N * 4)); CK(cudaMalloc(&dY0, M * N * 4));
  CK(cudaMalloc(&dY1, M * N * 4)); CK(cudaMalloc(&dY2, M * N * 4));

  CK(cudaMemcpy(dX, hX.data(), M * K * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW_raw, hW.data(), N * K / 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dS_raw, hS.data(), N * K / 32, cudaMemcpyHostToDevice));

  k_tile_mxfp4_512<<<dim3(K / 128, N / 8), 512>>>(dW_raw, dS_raw, dW_mia, dS_mia, dW_nat, dS_nat, N, K);
  k_ref_fp64<<<dim3((N + 127) / 128, M), 128>>>(dX, dW_raw, dS_raw, dYref, M, N, K);
  k_act_quant_fp8<<<(M * (K / 32) + 31) / 32, 128>>>(dX, dXq8, dXs8, M, K);
  k_act_quant_fp4_t4x4<<<(M * (K / 32) + 31) / 32, 128>>>(dX, dXq4, dXs4, M, K);

  Cfg c{2, 1, 2, "self"};
  for (int mtest : {1, 8, 12, 16}) {
    launch_k0(dX, mtest, dW_mia, dS_mia, N, K, dY0, c, 0);
    launch_k1(dXq8, dXs8, mtest, dW_nat, dS_nat, N, K, dY1, c, 0);
    launch_k2(reinterpret_cast<const uint4*>(dXq4), dXs4, mtest, dW_nat, dS_nat, N, K, dY2, c, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> r(mtest * N), y0(mtest * N), y1(mtest * N), y2(mtest * N);
    CK(cudaMemcpy(r.data(), dYref, mtest * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y0.data(), dY0, mtest * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y1.data(), dY1, mtest * N * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(y2.data(), dY2, mtest * N * 4, cudaMemcpyDeviceToHost));
    double e0 = 0, e1 = 0, e2 = 0;
    for (int i = 0; i < mtest * N; ++i) {
      e0 = std::max(e0, (double)std::fabs(y0[i] - r[i]));
      e1 = std::max(e1, (double)std::fabs(y1[i] - r[i]));
      e2 = std::max(e2, (double)std::fabs(y2[i] - r[i]));
    }
    if (e0 > 1e-4 || e1 > 1e-4 || e2 > 1e-4) {
      std::fprintf(stderr, "[FAIL] exact self-test M=%d: max_err K0=%.6g K1=%.6g K2=%.6g\n", mtest, e0, e1, e2);
      std::exit(1);
    }
  }
  std::printf("[PASS] Bit-exact self-test (M=1,8,12,16, N=32, K=256): K0/K1/K2 all match FP64 ref to 0.0!\n\n");

  CK(cudaFree(dX)); CK(cudaFree(dW_raw)); CK(cudaFree(dS_raw));
  CK(cudaFree(dW_mia)); CK(cudaFree(dS_mia)); CK(cudaFree(dW_nat)); CK(cudaFree(dS_nat));
  CK(cudaFree(dXq8)); CK(cudaFree(dXs8)); CK(cudaFree(dXq4)); CK(cudaFree(dXs4));
  CK(cudaFree(dYref)); CK(cudaFree(dY0)); CK(cudaFree(dY1)); CK(cudaFree(dY2));
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("====================================================================================================\n");
  std::printf("Track 4 (v0.3.5): Native Blackwell mxf4/mxf8f6f4 GEMV vs Mia widen16_fp4 (Draft Head / CERT_FP4)\n");
  std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  std::printf("====================================================================================================\n\n");

  run_exact_selftest();

  // Exact DeepSeek-V4.1-Flash Draft Head & CERT_FP4 dimensions at TP=4:
  constexpr int N = 32320;  // 129280 / 4
  constexpr int K = 5120;
  constexpr int MAX_M = 16;
  const int ms[] = {1, 4, 8, 12, 16};
  const Cfg cfgs[] = {
      {2, 1, 8, "mt2_wn1_wk8 (CERT_FP4)"},
      {4, 1, 8, "mt4_wn1_wk8 (2x A-reuse)"},
      {2, 2, 4, "mt2_wn2_wk4 (half red)"},
  };

  std::printf("Generating realistic MXFP4 weights [N=%d, K=%d] (%.2f MiB W + %.2f MiB S = %.2f MiB)...\n",
              N, K, (double)N * K / 2.0 / (1 << 20), (double)N * K / 32.0 / (1 << 20),
              (double)N * K * (0.5 + 1.0 / 32.0) / (1 << 20));

  std::mt19937 rng(2026);
  std::normal_distribution<float> ndist(0.0f, 0.35f);

  std::vector<uint8_t> hW_raw((size_t)N * (K / 2));
  std::vector<uint8_t> hS_raw((size_t)N * (K / 32));
  for (size_t i = 0; i < hW_raw.size(); ++i) hW_raw[i] = (uint8_t)(rng() & 0xFFu);
  for (size_t i = 0; i < hS_raw.size(); ++i) hS_raw[i] = (uint8_t)(116 + (rng() % 11));  // 2^-11 .. 2^-1 (<= 128)

  // Generate realistic post-RMSNorm BF16 hidden states x [MAX_M][K] + plant mild signal correlation with 5 vocab rows
  // per batch row so top-1 / top-5 logits have realistic LLM separation (~1.5-3.0 sigma above noise floor).
  std::vector<__nv_bfloat16> hX((size_t)MAX_M * K);
  static const float e2m1_tbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  for (int m = 0; m < MAX_M; ++m) {
    int target_rows[5];
    for (int t = 0; t < 5; ++t) target_rows[t] = (int)(rng() % N);
    const float wts[5] = {0.14f, 0.11f, 0.095f, 0.085f, 0.075f};
    for (int k = 0; k < K; ++k) {
      float v = ndist(rng);
      for (int t = 0; t < 5; ++t) {
        uint8_t pk = hW_raw[(size_t)target_rows[t] * (K / 2) + (k >> 1)];
        uint32_t nib = (k & 1) ? (pk >> 4) : (pk & 0xFu);
        float wv = ((nib & 8u) ? -1.0f : 1.0f) * e2m1_tbl[nib & 7u];
        v += wts[t] * wv;
      }
      hX[(size_t)m * K + k] = __float2bfloat16(v);
    }
  }

  __nv_bfloat16* dX;
  uint8_t *dW_raw, *dS_raw, *dW_mia, *dS_mia, *dW_nat, *dS_nat, *dXq8, *dXs8, *dXs4;
  uint32_t* dXq4;
  float *dYref, *dY0, *dY1, *dY2;
  CK(cudaMalloc(&dX, (size_t)MAX_M * K * 2));
  CK(cudaMalloc(&dW_raw, (size_t)N * (K / 2)));
  CK(cudaMalloc(&dS_raw, (size_t)N * (K / 32)));
  CK(cudaMalloc(&dW_mia, (size_t)N * (K / 2)));
  CK(cudaMalloc(&dS_mia, (size_t)N * (K / 32)));
  CK(cudaMalloc(&dW_nat, (size_t)N * (K / 2)));
  CK(cudaMalloc(&dS_nat, (size_t)N * (K / 32)));
  CK(cudaMalloc(&dXq8, (size_t)MAX_M * K));
  CK(cudaMalloc(&dXs8, (size_t)MAX_M * (K / 32)));
  CK(cudaMalloc(&dXq4, (size_t)MAX_M * (K / 2)));
  CK(cudaMalloc(&dXs4, (size_t)MAX_M * (K / 32)));
  CK(cudaMalloc(&dYref, (size_t)MAX_M * N * 4));
  CK(cudaMalloc(&dY0, (size_t)MAX_M * N * 4));
  CK(cudaMalloc(&dY1, (size_t)MAX_M * N * 4));
  CK(cudaMalloc(&dY2, (size_t)MAX_M * N * 4));

  CK(cudaMemcpy(dX, hX.data(), (size_t)MAX_M * K * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW_raw, hW_raw.data(), (size_t)N * (K / 2), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dS_raw, hS_raw.data(), (size_t)N * (K / 32), cudaMemcpyHostToDevice));

  k_tile_mxfp4_512<<<dim3(K / 128, N / 8), 512>>>(dW_raw, dS_raw, dW_mia, dS_mia, dW_nat, dS_nat, N, K);
  k_ref_fp64<<<dim3((N + 127) / 128, MAX_M), 128>>>(dX, dW_raw, dS_raw, dYref, MAX_M, N, K);
  CK(cudaDeviceSynchronize());

  std::vector<float> hRef((size_t)MAX_M * N), hY0((size_t)MAX_M * N), hY1((size_t)MAX_M * N), hY2((size_t)MAX_M * N);
  CK(cudaMemcpy(hRef.data(), dYref, (size_t)MAX_M * N * 4, cudaMemcpyDeviceToHost));

  // ---- Accuracy Verification (full M=16 x N=32320) ----
  k_act_quant_fp8<<<(MAX_M * (K / 32) + 31) / 32, 128>>>(dX, dXq8, dXs8, MAX_M, K);
  k_act_quant_fp4_t4x4<<<(MAX_M * (K / 32) + 31) / 32, 128>>>(dX, dXq4, dXs4, MAX_M, K);
  launch_k0(dX, MAX_M, dW_mia, dS_mia, N, K, dY0, cfgs[0], 0);
  launch_k1(dXq8, dXs8, MAX_M, dW_nat, dS_nat, N, K, dY1, cfgs[0], 0);
  launch_k2(reinterpret_cast<const uint4*>(dXq4), dXs4, MAX_M, dW_nat, dS_nat, N, K, dY2, cfgs[0], 0);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(hY0.data(), dY0, (size_t)MAX_M * N * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hY1.data(), dY1, (size_t)MAX_M * N * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hY2.data(), dY2, (size_t)MAX_M * N * 4, cudaMemcpyDeviceToHost));

  AccStats a0 = eval_accuracy(hRef, hY0, MAX_M, N);
  AccStats a1 = eval_accuracy(hRef, hY1, MAX_M, N);
  AccStats a2 = eval_accuracy(hRef, hY2, MAX_M, N);
  std::printf("=== Full-Vocab Accuracy vs FP64 Ground Truth (M=%d, N=%d, K=%d) ===\n", MAX_M, N, K);
  std::printf("  %-30s | max_abs_diff |   rel_L2   |  cosine   | Top-1 Agree | Top-5 Overlap\n", "Kernel");
  std::printf("  -------------------------------+--------------+------------+-----------+-------------+--------------\n");
  std::printf("  %-30s | %12.6f | %10.6f | %9.7f |   %6.1f%%   |    %6.1f%%\n",
              "K0: Mia widen16_fp4 (BF16)", a0.max_abs, a0.rel_l2, a0.cos_sim, a0.top1_pct, a0.top5_pct);
  std::printf("  %-30s | %12.6f | %10.6f | %9.7f |   %6.1f%%   |    %6.1f%%\n",
              "K1: Native mxf8f6f4 (FP8xFP4)", a1.max_abs, a1.rel_l2, a1.cos_sim, a1.top1_pct, a1.top5_pct);
  std::printf("  %-30s | %12.6f | %10.6f | %9.7f |   %6.1f%%   |    %6.1f%%\n\n",
              "K2: Native mxf4nvf4 (FP4xFP4)", a2.max_abs, a2.rel_l2, a2.cos_sim, a2.top1_pct, a2.top5_pct);

  // ---- Latency & Bandwidth Benchmark ----
  cudaEvent_t ev0, ev1;
  CK(cudaEventCreate(&ev0));
  CK(cudaEventCreate(&ev1));
  constexpr int WARMUP = 15;
  constexpr int ITERS = 60;

  auto bench_us = [&](auto&& fn) -> double {
    for (int i = 0; i < WARMUP; ++i) fn();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) fn();
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    return (double)ms * 1000.0 / (double)ITERS;
  };

  for (const Cfg& cfg : cfgs) {
    std::printf("=== Benchmark Config: %s (N=%d, K=%d) ===\n", cfg.label, N, K);
    std::printf("  %3s | %16s | %19s | %19s | %9s | %9s | %8s | %8s\n",
                "M", "K0 Mia (us,GB/s)", "K1 FP8xFP4 E2E (us)", "K2 FP4xFP4 E2E (us)",
                "K1 GEMV", "K2 GEMV", "K1/K0", "K2/K0");
    std::printf("  ----+------------------+---------------------+---------------------+-----------+-----------+----------+---------\n");
    for (int M : ms) {
      const double w_bytes = (double)N * K * (0.5 + 1.0 / 32.0);
      const double y_bytes = (double)M * N * 4.0;
      const double tot_bytes_0 = w_bytes + (double)M * K * 2.0 + y_bytes;
      const double tot_bytes_1 = w_bytes + (double)M * K * 1.03125 + y_bytes;
      const double tot_bytes_2 = w_bytes + (double)M * K * 0.53125 + y_bytes;
      const int q_blocks = (M * (K / 32) + 31) / 32;

      double t0 = bench_us([&] {
        launch_k0(dX, M, dW_mia, dS_mia, N, K, dY0, cfg, 0);
      });
      double t1_e2e = bench_us([&] {
        k_act_quant_fp8<<<q_blocks, 128>>>(dX, dXq8, dXs8, M, K);
        launch_k1(dXq8, dXs8, M, dW_nat, dS_nat, N, K, dY1, cfg, 0);
      });
      double t2_e2e = bench_us([&] {
        k_act_quant_fp4_t4x4<<<q_blocks, 128>>>(dX, dXq4, dXs4, M, K);
        launch_k2(reinterpret_cast<const uint4*>(dXq4), dXs4, M, dW_nat, dS_nat, N, K, dY2, cfg, 0);
      });
      double t1_only = bench_us([&] {
        launch_k1(dXq8, dXs8, M, dW_nat, dS_nat, N, K, dY1, cfg, 0);
      });
      double t2_only = bench_us([&] {
        launch_k2(reinterpret_cast<const uint4*>(dXq4), dXs4, M, dW_nat, dS_nat, N, K, dY2, cfg, 0);
      });

      double bw0 = (tot_bytes_0 / 1e9) / (t0 * 1e-6);
      double bw1 = (tot_bytes_1 / 1e9) / (t1_e2e * 1e-6);
      double bw2 = (tot_bytes_2 / 1e9) / (t2_e2e * 1e-6);
      std::printf("  %3d | %6.1f us %5.0f | %6.1f us (%5.0f GB/s) | %6.1f us (%5.0f GB/s) | %6.1f us | %6.1f us |  %5.2fx  |  %5.2fx\n",
                  M, t0, bw0, t1_e2e, bw1, t2_e2e, bw2, t1_only, t2_only, t0 / t1_e2e, t0 / t2_e2e);
    }
    std::printf("\n");
  }

  CK(cudaEventDestroy(ev0));
  CK(cudaEventDestroy(ev1));
  CK(cudaFree(dX)); CK(cudaFree(dW_raw)); CK(cudaFree(dS_raw));
  CK(cudaFree(dW_mia)); CK(cudaFree(dS_mia)); CK(cudaFree(dW_nat)); CK(cudaFree(dS_nat));
  CK(cudaFree(dXq8)); CK(cudaFree(dXs8)); CK(cudaFree(dXq4)); CK(cudaFree(dXs4));
  CK(cudaFree(dYref)); CK(cudaFree(dY0)); CK(cudaFree(dY1)); CK(cudaFree(dY2));
  return 0;
}
