// Standalone Blackwell sm_121a Benchmark & 0-ULP Verifier for:
//   1. gemm_woa_p (BF16 x FP8-widened, block-diagonal, N=2048, K=4096, group_rows=1024)
//      Hybrid 2D TMA (SWIZZLE_128B BF16 A) + 4D-L1 TMA (SWIZZLE_64B FP8 B) vs Mia k_gemm16<WIDEN=true>
//   2. gemm_bf16_p (router gate, N=384, K=5120, L2 BF16 W)
//      Small-M tile sweep (64x32, 64x16, 32x32, 32x16) vs Mia k_gemm16<WIDEN=false>
//
// Build on spark-1:
//   NVCC=/home/jeremiah/code/pearl/pearl/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc
//   $NVCC -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr \
//         bench_woa_bf16_tma.cu -o /tmp/turbo_tma_pf/bench_woa_bf16_tma -ldl

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t _e = (x);                                                                       \
    if (_e != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

namespace {

struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;
  __nv_bfloat16* yb;
  uint8_t *q, *qs;
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}
__device__ __forceinline__ uint2 quant8(const float v[8], uint32_t& e) {
  float a = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
  a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
  a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
  const float s = fmaxf(a, 1e-4f) * (1.0f / 448.0f);
  const uint32_t b = __float_as_uint(s);
  e = ((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0);
  const float inv = __uint_as_float((254u - e) << 23);
  uint16_t p0, p1, p2, p3;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p0) : "f"(v[1] * inv), "f"(v[0] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p1) : "f"(v[3] * inv), "f"(v[2] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p2) : "f"(v[5] * inv), "f"(v[4] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(p3) : "f"(v[7] * inv), "f"(v[6] * inv));
  return make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
}

// Exact Mia widen8 from prefill.cu (e4m3x8 + ue8m0 scale -> 4x bf16x2)
__device__ __forceinline__ uint32_t widen2_e4m3(uint16_t pair, uint32_t sc) {
  uint32_t half2_bits;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(half2_bits) : "h"(pair));
  __half2 h = *reinterpret_cast<__half2*>(&half2_bits);
  float2 f = __half22float2(h);
  float sf = __uint_as_float(sc << 23);
  return pack_bf16x2(f.x * sf, f.y * sf);
}
__device__ __forceinline__ void widen8(uint2 u, uint32_t sc, uint32_t w[4]) {
  w[0] = widen2_e4m3((uint16_t)(u.x & 0xFFFFu), sc);
  w[1] = widen2_e4m3((uint16_t)(u.x >> 16), sc);
  w[2] = widen2_e4m3((uint16_t)(u.y & 0xFFFFu), sc);
  w[3] = widen2_e4m3((uint16_t)(u.y >> 16), sc);
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
  uint32_t addr = smem_addr(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(arrive_count) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  uint32_t addr = smem_addr(bar);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes)
               : "memory");
}
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
  uint32_t addr = smem_addr(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_W_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_W_WAIT_%=;\n"
      "}\n" ::"r"(addr), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma_load_2d(uint32_t smem_dst, const CUtensorMap* tmap,
                                            int32_t c0, int32_t c1, uint64_t* bar) {
  uint32_t bar_addr = smem_addr(bar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_addr) : "memory");
}
__device__ __forceinline__ void tma_load_4d(uint32_t smem_dst, const CUtensorMap* tmap,
                                            int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint64_t* bar) {
  uint32_t bar_addr = smem_addr(bar);
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];\n" ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3),
      "r"(bar_addr) : "memory");
}

// Exact Mia k_gemm16 (cp.async)
template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm16_ref(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int RB = WIDEN ? 64 : 128;
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int xoff = (n0 / a.group_rows) * K;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if constexpr (WIDEN) {
      const int r = i >> 2, c = i & 3, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
      bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
    } else {
      const int r = i >> 3, c = i & 7, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = WIDEN ? a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32) : nullptr;
  uint32_t sb_n[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = WIDEN ? __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni])) : 0;
  const uint32_t s_base = smem_addr(smem);
  const size_t bstep = WIDEN ? 512 : 1024;
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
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
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    uint32_t sb[2][NI];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
      if (kt + 1 < KT)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);
    }
    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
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
        if constexpr (WIDEN) {
          const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
          widen8(u, sb[q][ni], w);
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
          w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float* d = PART ? part[mi][ni] : acc[mi][ni];
          mma_bf16(d, xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(d, xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
  }
  cp_async_wait<0>();

  if (a.yf) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t;
        if (r < M) *reinterpret_cast<float2*>(a.yf + (size_t)r * a.N + c) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        if (r + 8 < M)
          *reinterpret_cast<float2*>(a.yf + (size_t)(r + 8) * a.N + c) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (BN >= 32) if (a.q) {
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

// TMA gemm_woa_p: 2D TMA (SWIZZLE_128B BF16 A) + 4D-L1 TMA (SWIZZLE_64B FP8 B)
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTAS = 2>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTAS) k_gemm_woa_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 128, SB = BN * 64, STG = SA + SB;
  static_assert((SA % 1024) == 0 && (SB % 512) == 0, "SWIZZLE_128B needs 1024B alignment for sA, 512B for sB");
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * STG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int xoff_bytes = (n0 / a.group_rows) * K * 2;
  const int n_strip0 = n0 >> 3;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&bars[s], 1u);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32);
  uint32_t sb_n[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]));

  const uint32_t s_base = smem_addr(smem);
  const uint32_t stg_tx = (M < BM) ? static_cast<uint32_t>(M * 128 + SB) : static_cast<uint32_t>(STG);
  auto issue_tma = [&](int kt, int buf) {
    if (tid == 0) {
      const uint32_t s0 = s_base + buf * STG;
      mbarrier_arrive_expect_tx(&bars[buf], stg_tx);
      tma_load_2d(s0, &tmap_a, xoff_bytes + (kt << 7), m0, &bars[buf]);
      tma_load_4d(s0 + SA, &tmap_b, 0, 0, kt, n_strip0, &bars[buf]);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < KT) issue_tma(s, s);

  uint32_t parity_mask = 0u;
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sb[2][NI];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
    if (kt + 1 < KT)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);

    const int buf = kt % STAGES;
    mbarrier_wait_parity(&bars[buf], (parity_mask >> buf) & 1u);
    parity_mask ^= (1u << buf);

    const uint8_t* sa0 = smem + buf * STG;
    const uint8_t* sb0 = sa0 + SA;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        // CU_TENSOR_MAP_SWIZZLE_128B: 16B chunk c ^ (r & 7)
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + 16 * ((4 * q + t) ^ (r & 7)));
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + 16 * ((4 * q + t) ^ ((r + 8) & 7)));
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        // CU_TENSOR_MAP_SWIZZLE_64B: 8B chunk v = 4*q + t -> 16B chunk c16 = 2*q + (t>>1) swizzled by (r>>1)&3
        const int c16 = (2 * q + (t >> 1)) ^ ((r >> 1) & 3);
        const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 16 * c16 + 8 * (t & 1));
        uint32_t w[4];
        widen8(u, sb[q][ni], w);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma_bf16(acc[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(acc[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < KT) issue_tma(nk, nk % STAGES);
  }

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (BN >= 32) if (a.q) {
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                   const cuuint64_t*, const cuuint64_t*,
                                   const cuuint32_t*, const cuuint32_t*,
                                   CUtensorMapInterleave, CUtensorMapSwizzle,
                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeTiledFn get_encode_fn() {
  void* fp = nullptr;
  cudaDriverEntryPointQueryResult st{};
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
  if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000u, cudaEnableDefault, &st) == cudaSuccess &&
      st == cudaDriverEntryPointSuccess && fp)
    return reinterpret_cast<EncodeTiledFn>(fp);
#endif
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
  if (h) fp = dlsym(h, "cuTensorMapEncodeTiled");
  return reinterpret_cast<EncodeTiledFn>(fp);
}

CUtensorMap make_tmap_a_bf16_sw128(EncodeTiledFn fn, const void* ptr, int M, int lda_elems, uint32_t bm) {
  CUtensorMap tm{};
  const uint32_t box_rows = (M < (int)bm) ? (uint32_t)M : bm;
  const cuuint64_t gdim[2] = {cuuint64_t(lda_elems * 2), cuuint64_t(M)};
  const cuuint64_t gstr[1] = {cuuint64_t(lda_elems * 2)};
  const cuuint32_t bdim[2] = {128u, box_rows};
  const cuuint32_t estr[2] = {1u, 1u};
  CUresult rc = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) { std::fprintf(stderr, "woa A tmap fail rc=%d\n", int(rc)); std::exit(1); }
  return tm;
}

CUtensorMap make_tmap_b_l1_4d(EncodeTiledFn fn, const void* ptr, int N, int K, uint32_t bn_rows) {
  CUtensorMap tm{};
  const cuuint64_t kt = cuuint64_t(K / 64);
  const cuuint64_t gdim[4] = {64u, 8u, kt, cuuint64_t(N / 8)};
  const cuuint64_t gstr[3] = {64u, 512u, kt * 512u};
  const cuuint32_t bdim[4] = {64u, 8u, 1u, bn_rows / 8u};
  const cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
  CUresult rc = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) { std::fprintf(stderr, "woa B tmap fail rc=%d\n", int(rc)); std::exit(1); }
  return tm;
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
void run_g16(const G16Args& a) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool set = false;
  if (!set && smem > 48 * 1024) {
    CK(cudaFuncSetAttribute(k_gemm16_ref<BM, BN, WM, WN, STAGES, WIDEN>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set = true;
  }
  k_gemm16_ref<BM, BN, WM, WN, STAGES, WIDEN><<<dim3(a.N / BN, (a.M + BM - 1) / BM), NTH, smem>>>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTAS = 2>
void run_woa_tma(const CUtensorMap& ta, const CUtensorMap& tb, const G16Args& a) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM * 128 + BN * 64) + 64, (size_t)BM * (BN + 8) * 2);
  static bool set = false;
  if (!set && smem > 48 * 1024) {
    CK(cudaFuncSetAttribute(k_gemm_woa_tma<BM, BN, WM, WN, STAGES, MIN_CTAS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set = true;
  }
  k_gemm_woa_tma<BM, BN, WM, WN, STAGES, MIN_CTAS><<<dim3(a.N / BN, (a.M + BM - 1) / BM), NTH, smem>>>(ta, tb, a);
}

template <class F1, class F2>
void bench_ab(cudaEvent_t e0, cudaEvent_t e1, F1&& f1, F2&& f2, int iters, double& u1, double& u2) {
  for (int i = 0; i < 4; ++i) { f1(); f2(); }
  CK(cudaDeviceSynchronize());
  std::vector<double> t1, t2;
  for (int r = 0; r < 5; ++r) {
    float m1, m2;
    CK(cudaEventRecord(e0)); for (int i = 0; i < iters; ++i) f1(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&m1, e0, e1));
    CK(cudaEventRecord(e0)); for (int i = 0; i < iters; ++i) f2(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&m2, e0, e1));
    t1.push_back(m1 * 1000.0 / iters); t2.push_back(m2 * 1000.0 / iters);
  }
  std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
  u1 = t1[0]; u2 = t2[0];
}

}  // namespace

int main() {
  CK(cudaFree(0));
  EncodeTiledFn fn = get_encode_fn();
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  // 1. gemm_woa_p: N=2048, K=4096, group_rows=1024 (lda=8192)
  std::printf("=== gemm_woa_p (N=2048, K=4096, grp=1024): TMA vs Mia k_gemm16 ===\n");
  {
    const int N = 2048, K = 4096, grp = 1024, lda = K * (N / grp);
    __nv_bfloat16* d_x; uint8_t *d_w, *d_s, *d_q0, *d_qs0, *d_q1, *d_qs1;
    CK(cudaMalloc(&d_x, (size_t)3072 * lda * 2));
    CK(cudaMalloc(&d_w, (size_t)N * K));
    CK(cudaMalloc(&d_s, (size_t)(N / 32) * (K / 32)));
    CK(cudaMalloc(&d_q0, (size_t)3072 * N)); CK(cudaMalloc(&d_qs0, (size_t)3072 * N / 32));
    CK(cudaMalloc(&d_q1, (size_t)3072 * N)); CK(cudaMalloc(&d_qs1, (size_t)3072 * N / 32));
    std::vector<uint16_t> hx((size_t)64 * lda);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = uint16_t(0x3c00 + (i * 17 % 256)) ^ ((i & 1) ? 0x8000 : 0);
    std::vector<uint8_t> hw((size_t)N * K), hs((size_t)(N / 32) * (K / 32), 126);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = uint8_t(0x28 + (i * 13 % 20)) | ((i & 2) ? 0x80 : 0);
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice));

    // Verify 0-ULP at M=44
    G16Args a0{d_x, lda, 44, K, d_w, d_s, N, grp, nullptr, nullptr, d_q0, d_qs0};
    G16Args a1{d_x, lda, 44, K, d_w, d_s, N, grp, nullptr, nullptr, d_q1, d_qs1};
    run_g16<64, 64, 32, 32, 4, true>(a0);
    CUtensorMap ta = make_tmap_a_bf16_sw128(fn, d_x, 44, lda, 64);
    CUtensorMap tb = make_tmap_b_l1_4d(fn, d_w, N, K, 64);
    run_woa_tma<64, 64, 32, 32, 3, 2>(ta, tb, a1);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> q0(44 * N), q1(44 * N), s0(44 * N / 32), s1(44 * N / 32);
    CK(cudaMemcpy(q0.data(), d_q0, q0.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(q1.data(), d_q1, q1.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s0.data(), d_qs0, s0.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s1.data(), d_qs1, s1.size(), cudaMemcpyDeviceToHost));
    size_t mis = 0;
    for (size_t i = 0; i < q0.size(); ++i) mis += (q0[i] != q1[i]);
    for (size_t i = 0; i < s0.size(); ++i) mis += (s0[i] != s1[i]);
    std::printf("  [VERIFY woa TMA 44x2048x4096] bit_mis=%zu -> %s\n", mis, mis == 0 ? "0-ULP PASS!" : "FAIL!");
    if (mis) return 1;

    int ms[] = {20, 24, 32, 40, 48, 64, 512, 3072};
    CUtensorMap tb32 = make_tmap_b_l1_4d(fn, d_w, N, K, 32);
    CUtensorMap tb64 = make_tmap_b_l1_4d(fn, d_w, N, K, 64);
    CUtensorMap tb128 = make_tmap_b_l1_4d(fn, d_w, N, K, 128);
    CUtensorMap tb256 = make_tmap_b_l1_4d(fn, d_w, N, K, 256);
    for (int M : ms) {
      G16Args a{d_x, lda, M, K, d_w, d_s, N, grp, nullptr, nullptr, d_q0, d_qs0};
      auto run_mia = [&]() {
        const int mt = (M + 127) / 128;
        if (N / 256 * mt >= 96) run_g16<128, 256, 64, 64, 3, true>(a);
        else if (N / 128 * mt >= 96) run_g16<128, 128, 64, 32, 3, true>(a);
        else run_g16<64, 64, 32, 32, 4, true>(a);
      };
      int it = (M <= 64) ? 25 : 10;
      if (M <= 32) {
        CUtensorMap ta32 = make_tmap_a_bf16_sw128(fn, d_x, M, lda, 32);
        double u_b, u_cp32, u_b2, u_t32, u_b3, u_t64;
        bench_ab(e0, e1, run_mia, [&] { run_g16<32, 32, 32, 16, 4, true>(a); }, it, u_b, u_cp32);
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<32, 32, 32, 16, 4, 3>(ta32, tb32, a); }, it, u_b2, u_t32);
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<32, 64, 16, 32, 3, 3>(ta32, tb64, a); }, it, u_b3, u_t64);
        std::printf("  M=%4d (mia64x64 %6.1fus) | cp32x32=%6.1fus(%+5.1f%%) | tma32x32=%6.1fus(%+5.1f%%) | tma32x64=%6.1fus(%+5.1f%%)\n",
                    M, u_b, u_cp32, 100.0*(u_b-u_cp32)/u_cp32, u_t32, 100.0*(u_b2-u_t32)/u_t32, u_t64, 100.0*(u_b3-u_t64)/u_t64);
      } else if (M <= 64) {
        CUtensorMap ta64 = make_tmap_a_bf16_sw128(fn, d_x, M, lda, 64);
        double u_b, u_cp64x32, u_b2, u_t64x32, u_b3, u_t64x64;
        bench_ab(e0, e1, run_mia, [&] { run_g16<64, 32, 32, 16, 4, true>(a); }, it, u_b, u_cp64x32);
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<64, 32, 32, 16, 3, 2>(ta64, tb32, a); }, it, u_b2, u_t64x32);
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<64, 64, 32, 32, 3, 2>(ta64, tb64, a); }, it, u_b3, u_t64x64);
        std::printf("  M=%4d (mia64x64 %6.1fus) | cp64x32=%6.1fus(%+5.1f%%) | tma64x32=%6.1fus(%+5.1f%%) | tma64x64=%6.1fus(%+5.1f%%)\n",
                    M, u_b, u_cp64x32, 100.0*(u_b-u_cp64x32)/u_cp64x32, u_t64x32, 100.0*(u_b2-u_t64x32)/u_t64x32, u_t64x64, 100.0*(u_b3-u_t64x64)/u_t64x64);
      } else {
        CUtensorMap ta64 = make_tmap_a_bf16_sw128(fn, d_x, M, lda, 64);
        CUtensorMap ta128 = make_tmap_a_bf16_sw128(fn, d_x, M, lda, 128);
        double u_b, u_t64, u_b2, u_t128, u_b3, u_t256;
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<64, 64, 32, 32, 3, 2>(ta64, tb64, a); }, it, u_b, u_t64);
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<128, 128, 64, 32, 2, 1>(ta128, tb128, a); }, it, u_b2, u_t128);
        bench_ab(e0, e1, run_mia, [&] { run_woa_tma<128, 256, 64, 64, 2, 1>(ta128, tb256, a); }, it, u_b3, u_t256);
        std::printf("  M=%4d (mia %7.1fus) | tma64x64=%7.1fus(%+5.1f%%) | tma128x128s2=%7.1fus(%+5.1f%%) | tma128x256s2=%7.1fus(%+5.1f%%)\n",
                    M, u_b, u_t64, 100.0*(u_b-u_t64)/u_t64, u_t128, 100.0*(u_b2-u_t128)/u_t128, u_t256, 100.0*(u_b3-u_t256)/u_t256);
      }
    }
    CK(cudaFree(d_x)); CK(cudaFree(d_w)); CK(cudaFree(d_s));
    CK(cudaFree(d_q0)); CK(cudaFree(d_qs0)); CK(cudaFree(d_q1)); CK(cudaFree(d_qs1));
  }

  // 2. gemm_bf16_p (router gate N=384, K=5120) for M = 40, 48, 56, 64!
  std::printf("\n=== gemm_bf16_p (router gate N=384, K=5120): Tile Sweep for M=20..64 ===\n");
  {
    const int N = 384, K = 5120;
    __nv_bfloat16* d_x; uint8_t* d_w; float* d_y;
    CK(cudaMalloc(&d_x, (size_t)64 * K * 2));
    CK(cudaMalloc(&d_w, (size_t)N * K * 2));
    CK(cudaMalloc(&d_y, (size_t)64 * N * 4));
    CK(cudaMemset(d_x, 0x3c, (size_t)64 * K * 2));
    CK(cudaMemset(d_w, 0x3c, (size_t)N * K * 2));
    int ms[] = {24, 32, 40, 48, 56, 64};
    for (int M : ms) {
      G16Args a{d_x, K, M, K, d_w, nullptr, N, N, d_y, nullptr, nullptr, nullptr};
      auto run_mia = [&]() {
        if (M <= 32) run_g16<32, 32, 32, 16, 4, false>(a);
        else run_g16<128, 128, 64, 32, 3, false>(a);
      };
      double u_b, u_32x32, u_b2, u_64x32, u_b3, u_64x16, u_b4, u_32x16;
      bench_ab(e0, e1, run_mia, [&] { run_g16<32, 32, 32, 16, 4, false>(a); }, 30, u_b, u_32x32);
      bench_ab(e0, e1, run_mia, [&] { run_g16<64, 32, 32, 16, 4, false>(a); }, 30, u_b2, u_64x32);
      bench_ab(e0, e1, run_mia, [&] { run_g16<64, 16, 32, 16, 4, false>(a); }, 30, u_b3, u_64x16);
      bench_ab(e0, e1, run_mia, [&] { run_g16<32, 16, 16, 16, 4, false>(a); }, 30, u_b4, u_32x16);
      std::printf("  M=%2d (mia %6.1fus) | 32x32=%5.1fus(%+5.1f%%) | 64x32=%5.1fus(%+5.1f%%) | 64x16=%5.1fus(%+5.1f%%) | 32x16=%5.1fus(%+5.1f%%)\n",
                  M, u_b, u_32x32, 100.0*(u_b-u_32x32)/u_32x32,
                  u_64x32, 100.0*(u_b2-u_64x32)/u_64x32,
                  u_64x16, 100.0*(u_b3-u_64x16)/u_64x16,
                  u_32x16, 100.0*(u_b4-u_32x16)/u_32x16);
    }
    CK(cudaFree(d_x)); CK(cudaFree(d_w)); CK(cudaFree(d_y));
  }

  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  return 0;
}
