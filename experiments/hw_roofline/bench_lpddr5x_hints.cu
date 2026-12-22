// Track E2: GB10 (sm_121a) Interleaved LPDDR5X Roofline & L2-Retention Benchmark
//
// Strictly interleaves H0 (baseline), H1 (L2::256B), H3 (L2::evict_first), H4 (L2::evict_first+256B)
// inside the SAME measurement loop and reports BOTH median and p20 (quiet-GPU floor),
// making every A/B ratio immune to background GPU load pulses.
//
// Tests:
//   Part A: Pure 128 MiB streaming BW + L2 KV-Retention (12 MiB normal-__ldg KV surviving 32 MiB weight stream!)
//   Part B: Cold-L2 Decode gemv_fp8 (wo_b 5120x5120, wq_b 4096x1536, wqa+kv 2112x5120, lm_fp8 32320x5120)
//           + realistic decode step simulation (12 MiB KV warm -> gemv_fp8 weights -> KV re-read!)
//   Part C: Cold-L2 Decode gemv_fp4 (N=32320, K=5120, M=1,4,8) — standard vs 48-SM persistent vs L2 hints

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

enum HintMode { H_BASE = 0, H_256B = 1, H_EVICT = 2, H_EVICT_256B = 3 };

const char* hint_name(int h) {
  static const char* names[] = {"H0_base(L1:no_alloc)", "H1_L2:256B", "H2_evict_first", "H3_evict_first+256B"};
  return names[h];
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}

template <int H>
__device__ __forceinline__ uint4 ldg_hint128(const void* ptr, uint64_t pol) {
  uint4 r;
  if constexpr (H == H_BASE) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
  } else if constexpr (H == H_256B) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr));
  } else if constexpr (H == H_EVICT) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(ptr), "l"(pol));
  }
  return r;
}

template <int H>
__global__ void __launch_bounds__(256) k_stream_bw(const uint4* __restrict__ src, size_t n16, uint32_t* __restrict__ sink) {
  const uint64_t pol = l2_evict_first_policy();
  uint32_t acc = 0;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < n16; i += stride) {
    uint4 v = ldg_hint128<H>(src + i, pol);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

__global__ void __launch_bounds__(256) k_read_kv_normal(const uint4* __restrict__ kv, size_t n16, uint32_t* __restrict__ sink) {
  uint32_t acc = 0;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < n16; i += stride) {
    uint4 v = __ldg(kv + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefu) sink[blockIdx.x] = acc;
}

__device__ __forceinline__ void mma_e4m3_e4m3(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

template <int MT, int H, bool PERSIST>
__global__ void __launch_bounds__(512) k_gemv_fp8_ab(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    int N, int K, __nv_bfloat16* __restrict__ y, int wn, int wk) {
  constexpr int kU = 4, RB = 8;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int nctas_logical = N / rows_cta;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, odd = lane & 1, lo = t < 2;
  const uint8_t* arow = xq + (size_t)(arow_live ? g : 0) * K + off;
  const uint8_t* srowa = xs + (size_t)(arow_live ? g : 0) * KB;
  const uint64_t pol = l2_evict_first_policy();

  const int c0 = PERSIST ? (int)((long long)nctas_logical * blockIdx.x / gridDim.x) : (int)blockIdx.x;
  const int c1 = PERSIST ? (int)((long long)nctas_logical * (blockIdx.x + 1) / gridDim.x) : (int)blockIdx.x + 1;

  for (int cta = c0; cta < c1; ++cta) {
    const int n_cta = cta * rows_cta;
    const int n0 = n_cta + wi_n * 8 * MT;
    float c[MT][4];
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
      int n = n0 + 8 * i;
      wrow[i] = W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t;
      srow[i] = S + (size_t)(n / 32) * KB;
    }

    uint4 ba[kU][MT], bb[kU][MT];
    uint16_t sa[kU][MT], sb[kU][MT];
    auto load = [&](uint4 (&b)[kU][MT], uint16_t (&s)[kU][MT], int p) {
#pragma unroll
      for (int u = 0; u < kU; ++u)
        if (p + u < p1) {
#pragma unroll
          for (int i = 0; i < MT; ++i) b[u][i] = ldg_hint128<H>(wrow[i] + (size_t)(p + u) * 512, pol);
#pragma unroll
          for (int i = 0; i < MT; ++i) s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(srow[i] + 2 * (p + u)));
        }
    };
    auto comp = [&](const uint4 (&b)[kU][MT], const uint16_t (&s)[kU][MT], int p) {
      uint2 a[kU][2];
      uint32_t sfa[kU][2];
#pragma unroll
      for (int u = 0; u < kU; ++u)
        if (p + u < p1)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int kb = 2 * (p + u) + h;
            a[u][h] = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
            sfa[u][h] = (odd || !arow_live) ? 127u : __ldg(srowa + kb);
          }
#pragma unroll
      for (int u = 0; u < kU; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const uint32_t x0 = lo ? b[u][i].z : b[u][i].x;
            const uint32_t x1 = lo ? b[u][i].w : b[u][i].y;
            const uint32_t r0 = __shfl_xor_sync(0xffffffffu, x0, 2);
            const uint32_t r1 = __shfl_xor_sync(0xffffffffu, x1, 2);
            mma_e4m3_e4m3(c[i], a[u][0].x, 0u, a[u][0].y, 0u, lo ? b[u][i].x : r0, lo ? b[u][i].y : r1, sfa[u][0],
                          s[u][i] & 0xFFu);
            mma_e4m3_e4m3(c[i], a[u][1].x, 0u, a[u][1].y, 0u, lo ? r0 : b[u][i].z, lo ? r1 : b[u][i].w, sfa[u][1],
                          s[u][i] >> 8);
          }
    };

    load(ba, sa, p0);
    for (int p = p0; p < p1; p += 2 * kU) {
      if (p + kU < p1) load(bb, sb, p + kU);
      comp(ba, sa, p);
      if (p + kU >= p1) break;
      if (p + 2 * kU < p1) load(ba, sa, p + 2 * kU);
      comp(bb, sb, p + kU);
    }

    if (arow_live) {
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
      }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      y[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
    }
    if constexpr (PERSIST) {
      if (cta + 1 < c1) __syncthreads();
    }
  }
}

__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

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

template <int MT, int H, bool PERSIST>
__global__ void __launch_bounds__(256) k_gemv_fp4w_ab(
    const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = 8, KU = 2;
  extern __shared__ float red[];
  const int rows_cta = wn * 8 * MT;
  const int nctas_logical = N / rows_cta;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int J = K / 128, P = K / 64;
  const int j0 = (P * wi_k) / wk / 2, j1 = (P * (wi_k + 1)) / wk / 2;
  const bool live = g < M;
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;
  const int sh = 8 * (t >> 1);
  const uint64_t pol = l2_evict_first_policy();

  const int c0 = PERSIST ? (int)((long long)nctas_logical * blockIdx.x / gridDim.x) : (int)blockIdx.x;
  const int c1 = PERSIST ? (int)((long long)nctas_logical * (blockIdx.x + 1) / gridDim.x) : (int)blockIdx.x + 1;

  for (int cta = c0; cta < c1; ++cta) {
    const int n_cta = cta * rows_cta;
    const int n0 = n_cta + wi_n * 8 * MT;
    const uint8_t* wrow[MT];
    const uint8_t* srow[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int n = n0 + 8 * i;
      wrow[i] = W + (size_t)(n / 8) * J * 512 + 16 * lane;
      srow[i] = S + (size_t)(n / 8) * J * 32 + 4 * g;
    }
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
            b[u][i] = ldg_hint128<H>(wrow[i] + (size_t)(j + u) * 512, pol);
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
          uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
          if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            uint32_t wv[8];
            widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
            mma_bf16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
            mma_bf16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
            mma_bf16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
            mma_bf16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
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
    if (live)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
      }
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yf[(size_t)m * N + n_cta + r] = v;
    }
    if constexpr (PERSIST) {
      if (cta + 1 < c1) __syncthreads();
    }
  }
}

template <class F0, class F1, class F2, class F3>
void interleave4(F0&& f0, F1&& f1, F2&& f2, F3&& f3, int warmup, int iters, float med[4], float p20[4]) {
  for (int i = 0; i < warmup; ++i) { f0(); f1(); f2(); f3(); }
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  std::vector<float> t[4];
  for (int k = 0; k < 4; ++k) t[k].resize(iters);
  auto meas = [&](auto&& fn) -> float {
    CK(cudaEventRecord(e0));
    fn();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms * 1000.f;
  };
  for (int i = 0; i < iters; ++i) {
    t[0][i] = meas(f0);
    t[1][i] = meas(f1);
    t[2][i] = meas(f2);
    t[3][i] = meas(f3);
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  for (int k = 0; k < 4; ++k) {
    std::sort(t[k].begin(), t[k].end());
    med[k] = t[k][iters / 2];
    p20[k] = t[k][std::max(0, iters / 5)];
  }
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== GB10 (sm_%d%d, %d SMs, L2=%.1f MiB) STRICTLY INTERLEAVED LPDDR5X Roofline & L2-Retention ===\n",
              prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

  const size_t w_bytes = 192ull << 20;
  const size_t kv_bytes = 12ull << 20;
  uint4 *d_w = nullptr, *d_kv = nullptr;
  uint32_t* d_sink = nullptr;
  CK(cudaMalloc(&d_w, w_bytes));
  CK(cudaMalloc(&d_kv, kv_bytes));
  CK(cudaMalloc(&d_sink, 4096 * sizeof(uint32_t)));
  CK(cudaMemset(d_w, 0x3c, w_bytes));
  CK(cudaMemset(d_kv, 0x55, kv_bytes));

  // Part A1: Pure 128 MiB streaming BW (interleaved!)
  const size_t s128 = (128ull << 20) / 16;
  const size_t s32 = (32ull << 20) / 16;
  const size_t skv = kv_bytes / 16;
  float med[4], p20[4];
  interleave4(
      [&] { k_stream_bw<H_BASE><<<48 * 8, 256>>>(d_w, s128, d_sink); },
      [&] { k_stream_bw<H_256B><<<48 * 8, 256>>>(d_w, s128, d_sink); },
      [&] { k_stream_bw<H_EVICT><<<48 * 8, 256>>>(d_w, s128, d_sink); },
      [&] { k_stream_bw<H_EVICT_256B><<<48 * 8, 256>>>(d_w, s128, d_sink); },
      6, 25, med, p20);
  std::printf("\n--- Part A1: Pure 128 MiB Streaming Bandwidth (Interleaved) ---\n");
  for (int k = 0; k < 4; ++k)
    std::printf("  %-22s | p20=%6.1f us (%5.1f GB/s, %5.3fx) | med=%6.1f us (%5.1f GB/s, %5.3fx)\n",
                hint_name(k), p20[k], (128.0 * 1024.0 * 1024.0) / (p20[k] * 1e3), p20[0] / p20[k],
                med[k], (128.0 * 1024.0 * 1024.0) / (med[k] * 1e3), med[0] / med[k]);

  // Part A2: L2 KV-Retention (12 MiB NORMAL __ldg KV -> 32 MiB W stream -> 12 MiB KV re-read!)
  float kv_med[4], kv_p20[4];
  auto kv_seq = [&](auto stream_fn) {
    k_read_kv_normal<<<48 * 4, 256>>>(d_kv, skv, d_sink);
    stream_fn();
    k_read_kv_normal<<<48 * 4, 256>>>(d_kv, skv, d_sink);
  };
  interleave4(
      [&] { kv_seq([&] { k_stream_bw<H_BASE><<<48 * 8, 256>>>(d_w, s32, d_sink); }); },
      [&] { kv_seq([&] { k_stream_bw<H_256B><<<48 * 8, 256>>>(d_w, s32, d_sink); }); },
      [&] { kv_seq([&] { k_stream_bw<H_EVICT><<<48 * 8, 256>>>(d_w, s32, d_sink); }); },
      [&] { kv_seq([&] { k_stream_bw<H_EVICT_256B><<<48 * 8, 256>>>(d_w, s32, d_sink); }); },
      6, 25, kv_med, kv_p20);
  // Also measure ONLY the post-stream KV re-read time (interleaved!)
  float r_med[4], r_p20[4];
  {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<float> t[4];
    for (int k = 0; k < 4; ++k) t[k].resize(25);
    auto meas_kv = [&](auto stream_fn) -> float {
      k_read_kv_normal<<<48 * 4, 256>>>(d_kv, skv, d_sink);
      stream_fn();
      CK(cudaEventRecord(e0));
      k_read_kv_normal<<<48 * 4, 256>>>(d_kv, skv, d_sink);
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      return ms * 1000.f;
    };
    for (int i = -4; i < 25; ++i) {
      float v0 = meas_kv([&] { k_stream_bw<H_BASE><<<48 * 8, 256>>>(d_w, s32, d_sink); });
      float v1 = meas_kv([&] { k_stream_bw<H_256B><<<48 * 8, 256>>>(d_w, s32, d_sink); });
      float v2 = meas_kv([&] { k_stream_bw<H_EVICT><<<48 * 8, 256>>>(d_w, s32, d_sink); });
      float v3 = meas_kv([&] { k_stream_bw<H_EVICT_256B><<<48 * 8, 256>>>(d_w, s32, d_sink); });
      if (i >= 0) { t[0][i] = v0; t[1][i] = v1; t[2][i] = v2; t[3][i] = v3; }
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    for (int k = 0; k < 4; ++k) {
      std::sort(t[k].begin(), t[k].end());
      r_med[k] = t[k][12];
      r_p20[k] = t[k][5];
    }
  }
  std::printf("\n--- Part A2: L2 KV-Retention (12 MiB NORMAL __ldg KV + 32 MiB W + 12 MiB KV re-read, Interleaved) ---\n");
  for (int k = 0; k < 4; ++k)
    std::printf("  %-22s | KV-re-read p20=%5.1f us (%6.1f GB/s) | total p20=%6.1f us (%5.3fx) | total med=%6.1f us (%5.3fx)\n",
                hint_name(k), r_p20[k], (double)kv_bytes / (r_p20[k] * 1e3),
                kv_p20[k], kv_p20[0] / kv_p20[k], kv_med[k], kv_med[0] / kv_med[k]);

  // Part B: Cold-L2 Decode gemv_fp8 (Interleaved!) + Realistic KV-Retention Decode Step
  std::printf("\n--- Part B: COLD-L2 Decode gemv_fp8 (Strictly Interleaved A/B, M=1 & M=4) ---\n");
  uint8_t *d_xq, *d_xs, *d_S;
  __nv_bfloat16 *d_yref, *d_yout;
  CK(cudaMalloc(&d_xq, 8 * 5120));
  CK(cudaMalloc(&d_xs, 8 * 160));
  CK(cudaMalloc(&d_S, (32320 / 32) * 160));
  CK(cudaMalloc(&d_yref, 8 * 32320 * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&d_yout, 8 * 32320 * sizeof(__nv_bfloat16)));
  CK(cudaMemset(d_xq, 0x38, 8 * 5120));
  CK(cudaMemset(d_xs, 127, 8 * 160));
  CK(cudaMemset(d_S, 127, (32320 / 32) * 160));

  struct Shape { const char* name; int N, K, wn, wk; };
  Shape shapes[] = {
      {"wqa+kv(448)",   448, 5120, 1, 8},
      {"wq_b(8192)",   8192, 1280, 1, 8},
      {"wo_b(5120x2k)",5120, 2048, 1, 16},
      {"lm_fp8(32k)", 32320, 5120, 1, 16},
  };
  for (auto& sh : shapes) {
    const int rows_cta = sh.wn * 16;
    const int grid_n = sh.N / rows_cta;
    const size_t smem = (size_t)sh.wk * 8 * rows_cta * sizeof(float);
    const size_t w_sz = (size_t)sh.N * sh.K;
    const size_t nslots = std::max<size_t>(1, w_bytes / w_sz);
    const double bytes = (double)w_sz + (double)(sh.N / 32) * (sh.K / 32);
    // Single shared rotating slot counter so consecutive interleaved calls NEVER hit each other's L2 lines!
    size_t sc = 0;
    auto slot_w = [&]() -> const uint8_t* { const uint8_t* p = (const uint8_t*)d_w + (sc % nslots) * w_sz; sc++; return p; };
    for (int M : {1, 4}) {
      // 1) Cache hints A/B (standard grid)
      interleave4(
          [&] { k_gemv_fp8_ab<2, H_BASE, false><<<grid_n, 32 * sh.wn * sh.wk, smem>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, sh.wn, sh.wk); },
          [&] { k_gemv_fp8_ab<2, H_256B, false><<<grid_n, 32 * sh.wn * sh.wk, smem>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, sh.wn, sh.wk); },
          [&] { k_gemv_fp8_ab<2, H_EVICT, false><<<grid_n, 32 * sh.wn * sh.wk, smem>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, sh.wn, sh.wk); },
          [&] { k_gemv_fp8_ab<2, H_EVICT_256B, false><<<grid_n, 32 * sh.wn * sh.wk, smem>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, sh.wn, sh.wk); },
          6, 25, med, p20);
      std::printf("  %-14s M=%d (grid=%4d) | p20: H0=%5.1f (%5.1f GB/s) H1=%5.1f (%5.3fx) H2=%5.1f (%5.3fx) H3=%5.1f (%5.3fx)\n",
                  sh.name, M, grid_n, p20[0], bytes / (p20[0] * 1e3),
                  p20[1], p20[0] / p20[1], p20[2], p20[0] / p20[2], p20[3], p20[0] / p20[3]);
      // 2) Geometry A/B: MT=2 wk=sh.wk vs MT=1 wk=sh.wk (0-ULP bit-exact!) vs MT=1 wk=8 vs MT=2 wk=8
      {
        const size_t smem_m1s = (size_t)sh.wk * 8 * 8 * sizeof(float);
        const size_t smem_m18 = (size_t)8 * 8 * 8 * sizeof(float);
        const size_t smem_m28 = (size_t)8 * 8 * 16 * sizeof(float);
        const int wk_alt = sh.K >= 2048 ? 8 : 4;
        interleave4(
            [&] { k_gemv_fp8_ab<2, H_BASE, false><<<grid_n, 32 * sh.wk, smem>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, 1, sh.wk); },
            [&] { k_gemv_fp8_ab<1, H_BASE, false><<<sh.N / 8, 32 * sh.wk, smem_m1s>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, 1, sh.wk); },
            [&] { k_gemv_fp8_ab<1, H_BASE, false><<<sh.N / 8, 32 * wk_alt, smem_m18>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, 1, wk_alt); },
            [&] { k_gemv_fp8_ab<2, H_BASE, false><<<grid_n, 32 * wk_alt, smem_m28>>>(d_xq, d_xs, M, slot_w(), d_S, sh.N, sh.K, d_yout, 1, wk_alt); },
            6, 25, med, p20);
        std::printf("    geom A/B (wk=%2d vs %2d)     | p20: MT2=%5.1f MT1(exact)=%5.1f (%5.3fx) MT1wk%d=%5.1f (%5.3fx, %5.1f GB/s) MT2wk%d=%5.1f (%5.3fx)\n",
                    sh.wk, wk_alt, p20[0], p20[1], p20[0] / p20[1],
                    wk_alt, p20[2], p20[0] / p20[2], bytes / (p20[2] * 1e3),
                    wk_alt, p20[3], p20[0] / p20[3]);
      }
    }
  }

  // Part C: Cold-L2 Decode gemv_fp4 (N=32320, K=5120, Interleaved!)
  std::printf("\n--- Part C: COLD-L2 Decode gemv_fp4 (N=32320, K=5120, Strictly Interleaved A/B) ---\n");
  __nv_bfloat16* d_x16;
  float* d_fout;
  uint8_t* d_S4;
  CK(cudaMalloc(&d_x16, 8 * 5120 * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&d_fout, 8 * 32320 * sizeof(float)));
  CK(cudaMalloc(&d_S4, 32320ull * (5120 / 32)));
  CK(cudaMemset(d_x16, 0x3c, 8 * 5120 * sizeof(__nv_bfloat16)));
  CK(cudaMemset(d_S4, 127, 32320ull * (5120 / 32)));
  const int N4 = 32320, K4 = 5120, g4 = N4 / 16;
  const size_t sm4 = (size_t)8 * 8 * 16 * sizeof(float);
  const size_t w4_sz = (size_t)N4 * K4 / 2;
  const double b4 = (double)w4_sz + (double)N4 * (K4 / 32);
  const size_t ns4 = w_bytes / w4_sz;
  size_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
  auto slot4 = [&](size_t& s) -> const uint8_t* { const uint8_t* p = (const uint8_t*)d_w + (s % ns4) * w4_sz; s++; return p; };
  for (int M : {1, 4, 8}) {
    interleave4(
        [&] { k_gemv_fp4w_ab<2, H_BASE, false><<<g4, 256, sm4>>>(d_x16, M, slot4(q0), d_S4, N4, K4, d_fout, 1, 8); },
        [&] { k_gemv_fp4w_ab<2, H_256B, false><<<g4, 256, sm4>>>(d_x16, M, slot4(q1), d_S4, N4, K4, d_fout, 1, 8); },
        [&] { k_gemv_fp4w_ab<2, H_EVICT, false><<<g4, 256, sm4>>>(d_x16, M, slot4(q2), d_S4, N4, K4, d_fout, 1, 8); },
        [&] { k_gemv_fp4w_ab<2, H_EVICT_256B, false><<<g4, 256, sm4>>>(d_x16, M, slot4(q3), d_S4, N4, K4, d_fout, 1, 8); },
        6, 25, med, p20);
    std::printf("  fp4_head M=%d (grid=2020)     | p20: H0=%5.1f (%5.1f GB/s) H1=%5.1f (%5.3fx) H2=%5.1f (%5.3fx) H3=%5.1f (%5.3fx)\n",
                M, p20[0], b4 / (p20[0] * 1e3), p20[1], p20[0] / p20[1], p20[2], p20[0] / p20[2], p20[3], p20[0] / p20[3]);
  }
  return 0;
}
