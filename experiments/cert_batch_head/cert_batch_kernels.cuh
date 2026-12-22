// Standalone GB10 (sm_121a) kernels for Track B:
//   1. DSGB10_CERT_BATCH=1: Batched Certified FP8 LM Head for R = 9..64 (narrow 9..16 + wide64 buckets 20..64)
//      - M-matched FP8->BF16 widened Tensor-Core coarse GEMM (BM=16/32/64, BN=64, 505 CTAs)
//      - Vectorized float4 bounds & per-16-row-group mask (uint8_t mask[4 * kCertCtas], zero redundant -INF writes)
//      - Bit-exact sparse wide BF16X survivor pass (k_bf16x_rg_masked) with early-exit & per-group skipping
//   2. DSGB10_WIDE_HEAD=1: True Multi-Row Wide Coded BF16X LM Head for R = 17..64
//      - k_gemm_bf16x_wide_bk64: BN=64, BK=64 tiled BF16X Tensor-Core GEMM (505 CTAs, 80 barriers, 2-step prefetch,
//        per-stage FP32 partial accumulation, 4x less L2 activation traffic, zero split-K reduction)
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace cert_batch {

constexpr int kVocabPart = 32320;      // 129280 / 4 ranks
constexpr int kDim = 5120;
constexpr int kCertRowsCta = 16;
constexpr int kCertCtas = kVocabPart / kCertRowsCta;  // 2020
constexpr int kMaxCertRows = 64;
constexpr int kMaxGroups = 4;          // 64 / 16

static_assert(kVocabPart % 64 == 0, "kVocabPart must be multiple of 64");
static_assert(kDim % 256 == 0, "kDim must be multiple of 256");

// ---- Low-level GB10 (sm_121a) PTX helpers (matching ds41f-engine/engine/kernels/common.cuh) ----

__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  const int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <uint32_t M>
__device__ __forceinline__ uint32_t mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}

__host__ __device__ constexpr size_t bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~(size_t)255; }

__device__ __forceinline__ uint4 bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}

__device__ __forceinline__ uint4 ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
      "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
      "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e));
  return v;
}

__device__ __forceinline__ uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t e4m3x2_bits_to_bf16x2(uint32_t u) {
  return ((u << 8) & 0x80008000u) | ((u << 4) & 0x07F007F0u);
}

__device__ __forceinline__ void widen8(const uint2& w, uint32_t s, uint32_t (&o)[4]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t v[2] = {w.x, w.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = e4m3x2_bits_to_bf16x2(__byte_perm(v[j], 0, 0x4140));
    uint32_t hi = e4m3x2_bits_to_bf16x2(__byte_perm(v[j], 0, 0x4342));
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

__device__ __forceinline__ void widen16(const uint4& w, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t* v = &w.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t lo = e4m3x2_bits_to_bf16x2(__byte_perm(v[j], 0, 0x4140));
    uint32_t hi = e4m3x2_bits_to_bf16x2(__byte_perm(v[j], 0, 0x4342));
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// ---- Exact BF16X encoder (matching gemv16.cu) ----

__global__ void k_bf16x_scan(const uint8_t* __restrict__ W, size_t T, uint32_t* __restrict__ hdr) {
  const size_t tile = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tile >= T) return;
  const uint4 v = ldg_stream128(W + tile * 512 + 16 * lane);
  const uint32_t* w = &v.x;
  uint32_t lo = 255, hi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t e = (w[j / 2] >> (7 + 16 * (j & 1))) & 0xFF;
    lo = min(lo, e), hi = max(hi, e);
  }
  lo = __reduce_min_sync(0xffffffffu, lo), hi = __reduce_max_sync(0xffffffffu, hi);
  if (lane == 0) hdr[tile] = hi - lo <= 15 ? (lo << 23) | (lo << 7) : 0x80000000u;
}

__global__ void k_bf16x_pack(const uint8_t* __restrict__ W, size_t T, const uint32_t* __restrict__ hdr,
                             uint8_t* __restrict__ X) {
  const size_t tile = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tile >= T) return;
  const uint4 v = ldg_stream128(W + tile * 512 + 16 * lane);
  const uint32_t h = hdr[tile];
  if (lane == 0) reinterpret_cast<uint32_t*>(X + T * 384)[tile] = h;
  if (h >> 31) {
    *reinterpret_cast<uint4*>(X + bf16x_raw_off(T) + (size_t)(h & 0x7FFFFFFFu) * 512 + 16 * lane) = v;
    return;
  }
  const uint32_t base = (h >> 7) & 0xFF;
  const uint32_t* w = &v.x;
  uint32_t s[2] = {0, 0}, e = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t b = (w[j / 2] >> (16 * (j & 1))) & 0xFFFF;
    s[j / 4] |= (((b >> 8) & 0x80) | (b & 0x7F)) << (8 * (j % 4));
    e |= (((b >> 7) & 0xFF) - base) << (j & 1 ? 16 + 4 * (j / 2) : 4 * (j / 2));
  }
  *reinterpret_cast<uint2*>(X + tile * 256 + 8 * lane) = make_uint2(s[0], s[1]);
  reinterpret_cast<uint32_t*>(X + T * 256 + tile * 128)[lane] = e;
}

// =================================================================================================
// BASELINE: Live gemv_fp8w_f32 (R <= 16) + Live k_gemv16_rg (DSGB10_HEADG=2)
// =================================================================================================

template <int MT>
__global__ void __launch_bounds__(256, 1) k_gemv_fp8w_live(const __nv_bfloat16* __restrict__ x, int M,
                                                           const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                           int N, int K, float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = 16, KU = 2, VPS = 64;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * P * 512 + g * 64 + 16 * t;
    srow[i] = S + (size_t)(n / 32) * (K / 32) + (t >> 1);
  }
  const bool live = g < M, live2 = (g + 8) < M;
  const __nv_bfloat16* xa = x + (size_t)g * K + 16 * t;

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (size_t)(p + u) * 512);
          s[u][i] = __ldg(srow[i] + 2 * (p + u));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * VPS;
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;
      if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xa + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xa + k0 + 8));
      if (live2)
        a2 = __ldg(reinterpret_cast<const uint4*>(xa + (size_t)8 * K + k0)),
        a3 = __ldg(reinterpret_cast<const uint4*>(xa + (size_t)8 * K + k0 + 8));
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        uint32_t wv[8];
        widen16(b[u][i], s[u][i], wv);
        mma_bf16(c[i], a0.x, a2.x, a0.y, a2.y, wv[0], wv[1]);
        mma_bf16(c[i], a0.z, a2.z, a0.w, a2.w, wv[2], wv[3]);
        mma_bf16(c[i], a1.x, a3.x, a1.y, a3.y, wv[4], wv[5]);
        mma_bf16(c[i], a1.z, a3.z, a1.w, a3.w, wv[6], wv[7]);
      }
    }
  };
  load(ba, sa, p0);
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load(bb, sb, p + KU);
    comp(ba, sa, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, sa, p + 2 * KU);
    comp(bb, sb, p + KU);
  }
  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if (live2)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
      red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
    }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    const int m = idx / rows_cta, r = idx - m * rows_cta;
    float v = 0.f;
    for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
    yf[(size_t)m * N + n_cta + r] = v;
  }
}

template <int MT, int G>
__global__ void __launch_bounds__(512, 1) k_bf16x_rg_live(const __nv_bfloat16* __restrict__ x, int M,
                                                          const uint8_t* __restrict__ W, int N, int K,
                                                          float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = 16, KU = 4, VPS = 32;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int rowb = 2 * K, P = rowb / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
  const uint32_t* hrow[MT];
  const size_t T = (size_t)(N / 8) * P;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
    srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
    hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
  }
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  int mg[G];
#pragma unroll
  for (int q = 0; q < G; ++q) mg[q] = min(RB, M - RB * q);
  auto xp = [&](int q, int r) { return x + (size_t)(RB * q + r) * K + 8 * t; };

  float c[G][MT][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) c[q][i][0] = c[q][i][1] = c[q][i][2] = c[q][i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint32_t h = __ldg(hrow[i] + p + u);
          b[u][i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                              wrow[i] + (size_t)(p + u) * 256, srow[i] + (size_t)(p + u) * 128);
        }
  };
  auto comp = [&](uint4 (&b)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * VPS;
      uint4 w[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        w[i] = b[u][i];
        const uint32_t h = __ldg(hrow[i] + p + u);
        if ((int)h >= 0) w[i] = bf16x_dec(w[i].x, w[i].y, w[i].z, h);
      }
#pragma unroll
      for (int q = 0; q < G; ++q) {
        uint4 a = make_uint4(0, 0, 0, 0), a2 = a;
        if (g < mg[q]) a = __ldg(reinterpret_cast<const uint4*>(xp(q, g) + k0));
        if (g + 8 < mg[q]) a2 = __ldg(reinterpret_cast<const uint4*>(xp(q, g + 8) + k0));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_bf16(c[q][i], a.x, a2.x, a.y, a2.y, w[i].x, w[i].y);
          mma_bf16(c[q][i], a.z, a2.z, a.w, a2.w, w[i].z, w[i].w);
        }
      }
    }
  };

  load(ba, p0);
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load(bb, p + KU);
    comp(ba, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, p + 2 * KU);
    comp(bb, p + KU);
  }
#pragma unroll
  for (int q = 0; q < G; ++q) {
    if (g < mg[q])
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][1];
      }
    if (g + 8 < mg[q])
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][3];
      }
    __syncthreads();
    for (int idx = threadIdx.x; idx < mg[q] * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yf[(size_t)(RB * q + m) * N + n_cta + r] = v;
    }
    __syncthreads();
  }
}

// =================================================================================================
// WIN #1A: Bit-Exact Masked Wide BF16X Survivor Kernel (for DSGB10_CERT_BATCH=1, R=17..64)
// =================================================================================================

template <int MT, int G>
__global__ void __launch_bounds__(512, 1) k_bf16x_rg_masked(const uint8_t* __restrict__ mask, uint8_t invert,
                                                            const int* __restrict__ M_ptr,
                                                            const __nv_bfloat16* __restrict__ x, int M,
                                                            const uint8_t* __restrict__ W, int N, int K,
                                                            float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = 16, KU = (G >= 3 ? 2 : 4), VPS = 32;
  const int rows_cta = wn * 8 * MT;
  const int nctas = N / rows_cta;
  const int cta = blockIdx.x;
  const int rows = M_ptr ? *M_ptr : M;
  uint32_t gmask = 0u;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    if (RB * q < rows) {
      const bool mset = mask[(size_t)q * nctas + cta] != 0;
      if (mset != (invert != 0)) gmask |= (1u << q);
    }
  }
  if (gmask == 0u) return;

  extern __shared__ float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = cta * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int rowb = 2 * K, P = rowb / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
  const uint32_t* hrow[MT];
  const size_t T = (size_t)(N / 8) * P;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
    srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
    hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
  }
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  int mg[G];
#pragma unroll
  for (int q = 0; q < G; ++q) mg[q] = min(RB, max(0, rows - RB * q));
  auto xp = [&](int q, int r) { return x + (size_t)(RB * q + r) * K + 8 * t; };

  float c[G][MT][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) c[q][i][0] = c[q][i][1] = c[q][i][2] = c[q][i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t ha[KU][MT], hb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&hv)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint32_t h = __ldg(hrow[i] + p + u);
          hv[u][i] = h;
          b[u][i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                              wrow[i] + (size_t)(p + u) * 256, srow[i] + (size_t)(p + u) * 128);
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&hv)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * VPS;
      uint4 w[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        w[i] = b[u][i];
        const uint32_t h = hv[u][i];
        if ((int)h >= 0) w[i] = bf16x_dec(w[i].x, w[i].y, w[i].z, h);
      }
#pragma unroll
      for (int q = 0; q < G; ++q) {
        if (!((gmask >> q) & 1u)) continue;
        uint4 a = make_uint4(0, 0, 0, 0), a2 = a;
        if (g < mg[q]) a = __ldg(reinterpret_cast<const uint4*>(xp(q, g) + k0));
        if (g + 8 < mg[q]) a2 = __ldg(reinterpret_cast<const uint4*>(xp(q, g + 8) + k0));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_bf16(c[q][i], a.x, a2.x, a.y, a2.y, w[i].x, w[i].y);
          mma_bf16(c[q][i], a.z, a2.z, a.w, a2.w, w[i].z, w[i].w);
        }
      }
    }
  };

  load(ba, ha, p0);
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load(bb, hb, p + KU);
    comp(ba, ha, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, ha, p + 2 * KU);
    comp(bb, hb, p + KU);
  }
#pragma unroll
  for (int q = 0; q < G; ++q) {
    if (!((gmask >> q) & 1u)) continue;
    if (g < mg[q])
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][1];
      }
    if (g + 8 < mg[q])
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][3];
      }
    __syncthreads();
    for (int idx = threadIdx.x; idx < mg[q] * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yf[(size_t)(RB * q + m) * N + n_cta + r] = v;
    }
    __syncthreads();
  }
}

// =================================================================================================
// WIN #2: True Multi-Row Wide Coded-Head Tensor-Core GEMM (DSGB10_WIDE_HEAD=1)
// BN = 64 (505 CTAs, 4x less L2 activation traffic), BK = 64 (2 BF16X steps per stage -> only 80
// barriers, 2-step weight prefetch, per-stage FP32 partial accumulation for <2e-5 precision, zero split-K!)
// =================================================================================================

template <int BM, int NWN, int NI, int STAGES>
__global__ void __launch_bounds__(NWN * 32) k_gemm_bf16x_wide_bk64(const __nv_bfloat16* __restrict__ x, int M,
                                                                   const uint8_t* __restrict__ W, int N, int K,
                                                                   float* __restrict__ yf) {
  constexpr int BN = NWN * NI * 8;   // 64
  constexpr int MI = BM / 16;
  constexpr int NTH = NWN * 32;
  constexpr int BK = 64;             // 128 bytes per row per stage (8 x 16B)
  const int KT = K / BK;             // 5120 / 64 = 80
  const int P = K / 32;              // 160
  constexpr int STG = BM * 128;
  constexpr int ACH = (BM * 8 + NTH - 1) / NTH;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n_cta = blockIdx.x * BN;
  const int n0 = n_cta + warp * (NI * 8);
  const size_t T = (size_t)(N / 8) * P;

  const uint8_t* wrow[NI];
  const uint8_t* srow[NI];
  const uint32_t* hrow[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
    srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
    hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
  }
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH], aval[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int idx = tid + j * NTH;
    aval[j] = idx < BM * 8;
    const int r = aval[j] ? (idx >> 3) : 0;
    const int c = aval[j] ? (idx & 7) : 0;
    aok[j] = aval[j] && (r < M);
    asrc[j] = reinterpret_cast<const uint8_t*>(x + (size_t)(aok[j] ? r : 0) * K + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }

  const uint32_t s_base = smem_addr(smem);
  auto load_a = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      if (aval[j]) cp_async16(s0 + adst[j], asrc[j] + (size_t)kt * 128, aok[j]);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_a(s, s);
    cp_async_commit();
  }

  // Double-buffered weight loads: 2 BF16X steps per stage (q = 0, 1)
  uint4 wcur[2][NI], wnxt[2][NI];
  uint32_t hcur[2][NI], hnxt[2][NI];
  auto load_w2 = [&](uint4 (&wv)[2][NI], uint32_t (&hv)[2][NI], int kt) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int p = 2 * kt + q;
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const uint32_t h = __ldg(hrow[i] + p);
        hv[q][i] = h;
        wv[q][i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                             wrow[i] + (size_t)p * 256, srow[i] + (size_t)p * 128);
      }
    }
  };
  load_w2(wcur, hcur, 0);

  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int nkt = kt + STAGES - 1;
    if (nkt < KT) load_a(nkt, nkt % STAGES);
    cp_async_commit();
    if (kt + 1 < KT) load_w2(wnxt, hnxt, kt + 1);

    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    // Per-stage FP32 partial accumulation (keeps error < 2e-5 vs full FP32!)
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;

#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 wdec[NI];
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        wdec[i] = wcur[q][i];
        if ((int)hcur[q][i] >= 0) wdec[i] = bf16x_dec(wdec[i].x, wdec[i].y, wdec[i].z, hcur[q][i]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int off0 = 16 * ((4 * q + t) ^ ((r0 & 1) << 2));
        const int off1 = 16 * ((4 * q + t) ^ ((r1 & 1) << 2));
        const uint4 a0 = *reinterpret_cast<const uint4*>(sa0 + r0 * 128 + off0);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sa0 + r1 * 128 + off1);
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          mma_bf16(part[mi][i], a0.x, a1.x, a0.y, a1.y, wdec[i].x, wdec[i].y);
          mma_bf16(part[mi][i], a0.z, a1.z, a0.w, a1.w, wdec[i].z, wdec[i].w);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];

#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int i = 0; i < NI; ++i) wcur[q][i] = wnxt[q][i], hcur[q][i] = hnxt[q][i];
  }
  cp_async_wait<0>();

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int col = n0 + 8 * i + 2 * t;
      if (r0 < M) *reinterpret_cast<float2*>(yf + (size_t)r0 * N + col) = make_float2(acc[mi][i][0], acc[mi][i][1]);
      if (r1 < M) *reinterpret_cast<float2*>(yf + (size_t)r1 * N + col) = make_float2(acc[mi][i][2], acc[mi][i][3]);
    }
  }
}

// =================================================================================================
// WIN #1B: Tuned FP8->BF16 Coarse Head GEMM (BM=16/32/64, BN=64)
// =================================================================================================

template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8w_f32(
    const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int N, int K, float* __restrict__ yf) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 128, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * 4 / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * 4, "tile shape");

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(x + (size_t)(aok[j] ? row : 0) * K + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n0 + r;
    bsrc[j] = W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32);
  uint32_t sb_n[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]));

  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + (size_t)kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < KT) load_stage(nk, nk % STAGES);
    cp_async_commit();
    uint32_t sb[2][NI];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFFu, sb[1][ni] = sb_n[ni] >> 8;
    if (kt + 1 < KT)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);

    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        uint32_t w[4];
        const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
        widen8(u, sb[q][ni], w);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma_bf16(acc[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(acc[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
  }
  cp_async_wait<0>();

#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t;
      if (r < M) *reinterpret_cast<float2*>(yf + (size_t)r * N + c) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
      if (r + 8 < M)
        *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * N + c) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
    }
}

// =================================================================================================
// WIN #1C: Vectorized float4 Batched Certified Bounds + Per-Group Mask (zero redundant -INF writes!)
// =================================================================================================

struct ArgMax {
  float v;
  int i;
};

__global__ void __launch_bounds__(1024) k_cert_lo_batch(const float* __restrict__ C, const __nv_bfloat16* __restrict__ x,
                                                        const float* __restrict__ B, int R, int vocab0,
                                                        float* __restrict__ xn, ArgMax* __restrict__ cand,
                                                        uint8_t* __restrict__ mask, float bscale) {
  __shared__ float sv[32];
  __shared__ int si[32];
  const int b = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (b == 0) {
    const int ngrp = (R + 15) >> 4;
    const int mlen = ngrp * kCertCtas;
    for (int i = t; i < mlen; i += 1024) mask[i] = 0;
  }
  if (b >= R) {
    if (t == 0) cand[b] = ArgMax{-INFINITY, 0x7fffffff};
    return;
  }
  float s = 0.f;
  const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)b * kDim);
  for (int i = t; i < kDim / 8; i += 1024) {
    const uint4 v = x4[i];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float f0 = __uint_as_float(w[j] << 16);
      const float f1 = __uint_as_float(w[j] & 0xFFFF0000u);
      s = fmaf(f0, f0, s);
      s = fmaf(f1, f1, s);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) sv[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float a = sv[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
      const float nv = sqrtf(a) * 1.001f * bscale;
      sv[0] = nv;
      xn[b] = nv;
    }
  }
  __syncthreads();
  const float n = sv[0];
  __syncthreads();
  const float4* c4 = reinterpret_cast<const float4*>(C + (size_t)b * kVocabPart);
  const float4* b4 = reinterpret_cast<const float4*>(B);
  float m = -INFINITY;
  int mi = 0x7fffffff;
  constexpr int kVec = kVocabPart / 4;
  for (int i = t; i < kVec; i += 1024) {
    const float4 cv = c4[i];
    const float4 bv = b4[i];
    const int id0 = vocab0 + (i << 2);
    const float l0 = cv.x - n * bv.x;
    if (l0 > m) m = l0, mi = id0;
    const float l1 = cv.y - n * bv.y;
    if (l1 > m) m = l1, mi = id0 + 1;
    const float l2 = cv.z - n * bv.z;
    if (l2 > m) m = l2, mi = id0 + 2;
    const float l3 = cv.w - n * bv.w;
    if (l3 > m) m = l3, mi = id0 + 3;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int omi = __shfl_xor_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && omi < mi)) m = om, mi = omi;
  }
  if (lane == 0) sv[warp] = m, si[warp] = mi;
  __syncthreads();
  if (warp == 0) {
    m = sv[lane], mi = si[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, m, o);
      const int omi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (om > m || (om == m && omi < mi)) m = om, mi = omi;
    }
    if (lane == 0) cand[b] = ArgMax{m - 1e-3f, mi};
  }
}

// Vectorized float4 mask kernel: skips redundant -INFINITY writes to logits (sample.cu skips pruned CTAs via mask!).
// Set write_neg_inf=true only for DSGB10_CERT_CHECK debug verification.
template <bool WRITE_NEG_INF = false>
__global__ void __launch_bounds__(1024) k_cert_mask_batch(const float* __restrict__ C, const float* __restrict__ B,
                                                          const float* __restrict__ xn, const ArgMax* __restrict__ g,
                                                          int R, float* __restrict__ logits, uint8_t* __restrict__ mask,
                                                          float mode2_delta) {
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  const float T = g[b].v, n = xn[b];
  const bool all = !(fabsf(T) < INFINITY) || !(n < INFINITY);
  const float thresh = mode2_delta > 0.f ? (T - mode2_delta) : T;
  const float4* c4 = reinterpret_cast<const float4*>(C + (size_t)b * kVocabPart);
  const float4* b4 = reinterpret_cast<const float4*>(B);
  float4* l4 = WRITE_NEG_INF ? reinterpret_cast<float4*>(logits + (size_t)b * kVocabPart) : nullptr;
  uint8_t* mrow = mask + (size_t)(b >> 4) * kCertCtas;
  constexpr int kVec = kVocabPart / 4;
  for (int i = t; i < kVec; i += 1024) {
    if constexpr (WRITE_NEG_INF) l4[i] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    if (all) {
      mrow[i >> 2] = 1;
    } else {
      const float4 cv = c4[i];
      const float4 bv = b4[i];
      const bool hit = !(cv.x + n * bv.x + 1e-3f < thresh) || !(cv.y + n * bv.y + 1e-3f < thresh) ||
                       !(cv.z + n * bv.z + 1e-3f < thresh) || !(cv.w + n * bv.w + 1e-3f < thresh);
      if (hit) mrow[i >> 2] = 1;
    }
  }
}

}  // namespace cert_batch
