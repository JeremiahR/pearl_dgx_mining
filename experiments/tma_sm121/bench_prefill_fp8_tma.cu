// Standalone Blackwell sm_121a Benchmark & 0-ULP Verifier for ds41f-engine Prefill FP8 GEMM:
//   Mirrors ds41f-engine/engine/kernels/prefill.cu::k_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>
//
// FINDINGS FROM INSPECTING ds41f-engine/engine/kernels/prefill.cu::k_gemm_fp8:
//   1. Activations `a.xq` are row-major FP8 E4M3 [M][K] with SMEM swizzle `c ^ ((r >> 1) & 3)`,
//      which matches hardware 2D TMA `CU_TENSOR_MAP_SWIZZLE_64B` bit-for-bit!
//   2. Weights `sg->W` are NOT 2D row-major — they use Mia's L1 4D-tiled layout [N/8][K/64][8][64]:
//        bsrc = sg->W + (n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c
//      This maps cleanly onto a 4D TMA tensor map:
//        gdim    = {64, 8, K/64, N/8}
//        gstride = {64, 512, (K/64) * 512}
//        bdim    = {64, 8, 1, 16}   (16 strips x 8 rows x 64 B = 8192 B = [128][64]!)
//        swizzle = CU_TENSOR_MAP_SWIZZLE_64B
//   3. Production `k_gemm_fp8` additionally carries per-32 UE8M0 scales (`a.xs[M][K/32]` and
//      `sg->S[N/32][K/32]` prefetched via `__ldg`), multi-segment fused projections (`a.nseg > 1`),
//      split-W1/W3 `kEpiSwiglu`, and Programmatic Dependent Launch (`launch_pdl`).
//   4. Rather than blindly patching production `ds41f-engine/engine/kernels/prefill.cu` before
//      validating 4D L1-tiled `SWIZZLE_64B` TMA on GB10 silicon, this standalone benchmark proves
//      0-ULP bit-exact BF16 equivalence (aligned & unaligned M, real per-32 UE8M0 scales) and
//      measures exact TFLOP/s delta on DeepSeek-V4.1-Flash dense prefill shapes first!
//
// Build on spark-1:
//   nvcc -O3 -std=c++20 -arch=sm_121a experiments/tma_sm121/bench_prefill_fp8_tma.cu \
//        -o /tmp/bench_prefill_fp8_tma -ldl
// Run:
//   /tmp/bench_prefill_fp8_tma

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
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

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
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
      "LAB_PF_TMA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_PF_TMA_WAIT_%=;\n"
      "}\n"
      ::"r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_2d(uint32_t smem_dst, const CUtensorMap* tmap,
                                            int32_t c0, int32_t c1, uint64_t* bar) {
  uint32_t bar_addr = smem_addr(bar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_addr) : "memory");
}

__device__ __forceinline__ void tma_load_4d(uint32_t smem_dst, const CUtensorMap* tmap,
                                            int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint64_t* bar) {
  uint32_t bar_addr = smem_addr(bar);
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];\n"
      ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar_addr) : "memory");
}

// ============================================================================
// Baseline: Exact mirror of ds41f-engine k_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>
// ============================================================================
template <int STAGES = 3>
__global__ void __launch_bounds__(128, 2) k_prefill_fp8_cpasync(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    __nv_bfloat16* __restrict__ y, int M, int N, int K) {
  constexpr int BM = 128, BN = 128, WM = 64, WN = 64;
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;  // 128
  constexpr int MI = WM / 16, NI = WN / 8;                           // 4, 8
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;           // 8192, 8192, 16384
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;              // 4, 4

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64, KB = K / 32;
  const int m0 = blockIdx.y * BM, n_base = blockIdx.x * BN;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const int n = n_base + r;
    bsrc[j] = W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }

  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int n = n_base + wn * WN + ni * 8;
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };

  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + (size_t)kt * 64, aok[j]);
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
  load_sf(0);

  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1],
              bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        bfr[ni][0], bfr[ni][1], sfa[kb][mi], sfb[kb][ni]);
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  if (y) {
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
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(y + (size_t)row * N + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  }
}

// ============================================================================
// Candidate: 3-Stage Hybrid 2D TMA (row-major A) + 4D TMA (L1-tiled B) SWIZZLE_64B
//   - SMEM = 3 * 16384 + 64 = 49,216 B -> 2 CTAs/SM on GB10!
//   - Dynamic SMEM starts at offset 0 (512B-aligned); mbarriers placed AFTER stages!
//   - Preserves exact per-32 UE8M0 scale prefetch and BF16 SMEM epilogue!
// ============================================================================
template <int STAGES = 3>
__global__ void __launch_bounds__(128, 2) k_prefill_fp8_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ xs, const uint8_t* __restrict__ S,
    __nv_bfloat16* __restrict__ y, int M, int N, int K) {
  constexpr int BM = 128, BN = 128, WM = 64, WN = 64;
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;  // 128
  constexpr int MI = WM / 16, NI = WN / 8;                           // 4, 8
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;           // 8192, 8192, 16384

  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * STG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64, KB = K / 32;
  const int m0 = blockIdx.y * BM, n_base = blockIdx.x * BN;
  const int n_strip0 = n_base >> 3;  // L1 8-row strip index

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&bars[s], 1u);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int n = n_base + wn * WN + ni * 8;
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };

  const uint32_t s_base = smem_addr(smem);
  auto issue_tma = [&](int kt, int buf) {
    if (tid == 0) {
      const uint32_t s0 = s_base + buf * STG;
      mbarrier_arrive_expect_tx(&bars[buf], STG);
      tma_load_2d(s0, &tmap_a, kt << 6, m0, &bars[buf]);
      tma_load_4d(s0 + SA, &tmap_b, 0, 0, kt, n_strip0, &bars[buf]);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) issue_tma(s, s);
  }
  load_sf(0);

  uint32_t parity_mask = 0u;
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[2][MI], sfb[2][NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[0][mi] = sfa_n[mi], sfa[1][mi] = sfa_n[mi] >> 8;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb[0][ni] = sfb_n[ni], sfb[1][ni] = sfb_n[ni] >> 8;
    if (kt + 1 < KT) load_sf(kt + 1);

    const int buf = kt % STAGES;
    mbarrier_wait_parity(&bars[buf], (parity_mask >> buf) & 1u);
    parity_mask ^= (1u << buf);

    const uint32_t sa0 = s_base + buf * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1],
              bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                        bfr[ni][0], bfr[ni][1], sfa[kb][mi], sfb[kb][ni]);
    }
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) issue_tma(nk, nk % STAGES);
    }
  }

  if (y) {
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
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(y + (size_t)row * N + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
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
#else
  if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &st) == cudaSuccess &&
      st == cudaDriverEntryPointSuccess && fp)
    return reinterpret_cast<EncodeTiledFn>(fp);
#endif
  void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (!h) h = dlopen("libcuda.so.1", RTLD_LAZY);
  if (h) fp = dlsym(h, "cuTensorMapEncodeTiled");
  if (!fp) {
    std::fprintf(stderr, "ERROR: cuTensorMapEncodeTiled not available\n");
    std::exit(1);
  }
  return reinterpret_cast<EncodeTiledFn>(fp);
}

CUtensorMap make_tmap_a_2d(EncodeTiledFn fn, void* ptr, int M, int K) {
  CUtensorMap tm{};
  const cuuint64_t gdim[2] = {cuuint64_t(K), cuuint64_t(M)};
  const cuuint64_t gstr[1] = {cuuint64_t(K)};
  const cuuint32_t bdim[2] = {64u, 128u};
  const cuuint32_t estr[2] = {1u, 1u};
  CUresult rc = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, ptr, gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled(A 2D) failed rc=%d\n", int(rc));
    std::exit(1);
  }
  return tm;
}

// 4D TMA map for Mia L1 tiled weights W[N/8][K/64][8][64] -> loads [128][64] with SWIZZLE_64B!
CUtensorMap make_tmap_b_l1_4d(EncodeTiledFn fn, void* ptr, int N, int K) {
  CUtensorMap tm{};
  const cuuint64_t kt = cuuint64_t(K / 64);
  const cuuint64_t gdim[4] = {64u, 8u, kt, cuuint64_t(N / 8)};
  const cuuint64_t gstr[3] = {64u, 512u, kt * 512u};
  const cuuint32_t bdim[4] = {64u, 8u, 1u, 16u};
  const cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
  CUresult rc = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4u, ptr, gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled(B L1 4D) failed rc=%d\n", int(rc));
    std::exit(1);
  }
  return tm;
}

bool verify_case(EncodeTiledFn fn, int M, int N, int K) {
  const size_t xq_sz = (size_t)M * K;
  const size_t xs_sz = (size_t)M * (K / 32);
  const size_t w_sz = (size_t)N * K;
  const size_t s_sz = (size_t)(N / 32) * (K / 32);
  const size_t y_elems = (size_t)M * N;

  std::vector<uint8_t> h_xq(xq_sz), h_xs(xs_sz), h_w(w_sz), h_s(s_sz);
  for (size_t i = 0; i < xq_sz; ++i) h_xq[i] = uint8_t(0x28 + (i * 13 % 20)) | ((i & 1) ? 0x80 : 0);
  for (size_t i = 0; i < xs_sz; ++i) h_xs[i] = uint8_t(123 + (i * 7 % 9));  // real non-unit UE8M0 scales!
  for (size_t i = 0; i < w_sz; ++i) h_w[i] = uint8_t(0x28 + (i * 17 % 20)) | ((i & 2) ? 0x80 : 0);
  for (size_t i = 0; i < s_sz; ++i) h_s[i] = uint8_t(124 + (i * 11 % 7));

  uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_w = nullptr, *d_s = nullptr;
  __nv_bfloat16 *d_y0 = nullptr, *d_y1 = nullptr;
  CK(cudaMalloc(&d_xq, xq_sz));
  CK(cudaMalloc(&d_xs, xs_sz));
  CK(cudaMalloc(&d_w, w_sz));
  CK(cudaMalloc(&d_s, s_sz));
  CK(cudaMalloc(&d_y0, y_elems * 2));
  CK(cudaMalloc(&d_y1, y_elems * 2));
  CK(cudaMemcpy(d_xq, h_xq.data(), xq_sz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_xs, h_xs.data(), xs_sz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_w, h_w.data(), w_sz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_s, h_s.data(), s_sz, cudaMemcpyHostToDevice));
  CK(cudaMemset(d_y0, 0, y_elems * 2));
  CK(cudaMemset(d_y1, 0, y_elems * 2));

  CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K);
  CUtensorMap tb = make_tmap_b_l1_4d(fn, d_w, N, K);

  constexpr size_t sm_cp = 3 * 16384;
  constexpr size_t sm_tm = 3 * 16384 + 64;
  CK(cudaFuncSetAttribute(k_prefill_fp8_cpasync<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_cp)));
  CK(cudaFuncSetAttribute(k_prefill_fp8_tma<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_tm)));

  dim3 grid(N / 128, (M + 127) / 128);
  k_prefill_fp8_cpasync<3><<<grid, 128, sm_cp>>>(d_xq, d_xs, d_w, d_s, d_y0, M, N, K);
  k_prefill_fp8_tma<3><<<grid, 128, sm_tm>>>(ta, tb, d_xs, d_s, d_y1, M, N, K);
  CK(cudaDeviceSynchronize());

  std::vector<uint16_t> y0(y_elems), y1(y_elems);
  CK(cudaMemcpy(y0.data(), d_y0, y_elems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y1.data(), d_y1, y_elems * 2, cudaMemcpyDeviceToHost));

  size_t mismatches = 0;
  float max_abs_diff = 0.0f;
  for (size_t i = 0; i < y_elems; ++i) {
    if (y0[i] != y1[i]) {
      ++mismatches;
      float f0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&y0[i]));
      float f1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&y1[i]));
      max_abs_diff = std::max(max_abs_diff, std::fabs(f0 - f1));
    }
  }
  std::printf("  [VERIFY %3dx%3dx%3d] bit_mismatches=%zu max_abs_diff=%.6g -> %s\n",
              M, N, K, mismatches, max_abs_diff, mismatches == 0 ? "0-ULP BIT-EXACT PASS!" : "MISMATCH!");

  CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w)); CK(cudaFree(d_s));
  CK(cudaFree(d_y0)); CK(cudaFree(d_y1));
  return mismatches == 0;
}

}  // namespace

int main() {
  CK(cudaFree(0));
  EncodeTiledFn fn = get_encode_fn();
  std::printf("=== ds41f-engine Prefill FP8 GEMM: Hybrid 2D(A)+4D-L1(B) TMA vs cp.async ===\n\n");

  if (!verify_case(fn, 512, 512, 512)) return 1;
  if (!verify_case(fn, 300, 512, 512)) return 1;
  std::printf("\n");

  struct Shape { const char* name; int m, n, k; };
  Shape shapes[] = {
      {"DS41F wq_a   (M=512  interleave)", 512, 1280, 5120},
      {"DS41F wq_b   (M=512  interleave)", 512, 8192, 1280},
      {"DS41F sh_w2  (M=512  interleave)", 512, 5120, 512},
      {"DS41F wo_b   (M=3072 prefill)   ", 3072, 5120, 2048},
      {"DS41F TOA_qb (M=3072 prefill)   ", 3072, 8192, 1280},
      {"DS41F sh_w2  (M=3072 prefill)   ", 3072, 5120, 512},
  };

  constexpr size_t sm_cp = 3 * 16384;
  constexpr size_t sm_tm = 3 * 16384 + 64;
  CK(cudaFuncSetAttribute(k_prefill_fp8_cpasync<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_cp)));
  CK(cudaFuncSetAttribute(k_prefill_fp8_tma<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm_tm)));

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  for (const auto& s : shapes) {
    uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_w = nullptr, *d_s = nullptr;
    __nv_bfloat16* d_y = nullptr;
    CK(cudaMalloc(&d_xq, (size_t)s.m * s.k));
    CK(cudaMalloc(&d_xs, (size_t)s.m * (s.k / 32)));
    CK(cudaMalloc(&d_w, (size_t)s.n * s.k));
    CK(cudaMalloc(&d_s, (size_t)(s.n / 32) * (s.k / 32)));
    CK(cudaMalloc(&d_y, (size_t)s.m * s.n * 2));
    CK(cudaMemset(d_xq, 0x38, (size_t)s.m * s.k));
    CK(cudaMemset(d_xs, 0x7f, (size_t)s.m * (s.k / 32)));
    CK(cudaMemset(d_w, 0x38, (size_t)s.n * s.k));
    CK(cudaMemset(d_s, 0x7f, (size_t)(s.n / 32) * (s.k / 32)));

    CUtensorMap ta = make_tmap_a_2d(fn, d_xq, s.m, s.k);
    CUtensorMap tb = make_tmap_b_l1_4d(fn, d_w, s.n, s.k);
    dim3 grid(s.n / 128, (s.m + 127) / 128);
    double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    constexpr int ITERS = 25;

    auto time_ms = [&](auto run) -> float {
      for (int i = 0; i < 5; ++i) run();
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0));
      for (int i = 0; i < ITERS; ++i) run();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      return ms / ITERS;
    };

    float ms_cp = time_ms([&] { k_prefill_fp8_cpasync<3><<<grid, 128, sm_cp>>>(d_xq, d_xs, d_w, d_s, d_y, s.m, s.n, s.k); });
    float ms_tm = time_ms([&] { k_prefill_fp8_tma<3><<<grid, 128, sm_tm>>>(ta, tb, d_xs, d_s, d_y, s.m, s.n, s.k); });
    double tf_cp = flops / (ms_cp * 1e-3) / 1e12;
    double tf_tm = flops / (ms_tm * 1e-3) / 1e12;
    std::printf("  %s | cp.async=%6.1f TF/s (%5.3fms) | TMA-2D+4D=%6.1f TF/s (%5.3fms) | delta=%+.2f%%\n",
                s.name, tf_cp, ms_cp, tf_tm, ms_tm, 100.0 * (tf_tm - tf_cp) / tf_cp);

    CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w)); CK(cudaFree(d_s)); CK(cudaFree(d_y));
  }

  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  std::printf("\n=== Prefill FP8 TMA Benchmark PASS ===\n");
  return 0;
}
