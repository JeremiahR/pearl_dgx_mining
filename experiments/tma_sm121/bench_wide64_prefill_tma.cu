// Comprehensive Blackwell sm_121a Benchmark, 0-ULP Verifier & CUDA Graph Safety Test
// for ds41f-engine Prefill & Wide-64 C=8 Decode TMA GEMMs:
//   1. k_gemm_fp8_tma (Hybrid 2D(A) + 4D-L1(B), SWIZZLE_64B, full STAGES-deep prologue,
//      hardware byte_id scale selection, multi-segment nseg=1..4, kEpiBf16 + kEpiSwiglu + kEpiBf16Sum4)
//      - Large-M prefill (M = 512, 3072)
//      - Small-M wide-64 C=8 decode (M = 20, 24, 28, 32, 40, 48, 56, 64) across ALL DeepSeek shapes
//   2. CUDA Graph capture + 50x replay bit-exact verification (both aligned & unaligned M, multi-seg & SwiGLU)
//   3. gemm_woa_p (BF16 x FP8-widened, block-diagonal) TMA + small-M tile comparison
//   4. gemm_bf16_p (router gate N=384, K=5120) tile/TMA comparison
//
// Build on spark-1:
//   NVCC=/home/jeremiah/code/pearl/pearl/.venv/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc
//   $NVCC -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr \
//         bench_wide64_prefill_tma.cu -o /tmp/turbo_tma_pf/bench_wide64_prefill_tma -ldl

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
#include <cstring>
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

constexpr int kMaxSegs = 4;
enum { kEpiBf16 = 0, kEpiSwiglu = 1, kEpiBf16Sum4 = 2 };

struct Fp8Seg {
  const uint8_t* W;
  const uint8_t* S;
  __nv_bfloat16* y;
  int N;
  int ld = 0;
};

struct GemmArgs {
  const uint8_t *xq, *xs;
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];
  int tile0[kMaxSegs + 1];
  uint8_t *hq, *hs;
  int n_inter;
  const __nv_bfloat16* sum_part = nullptr;
  size_t sum_slot = 0;
};

struct TmaBPack {
  CUtensorMap m[kMaxSegs];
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

template <uint16_t BID>
__device__ __forceinline__ void mma_e4m3_e4m3_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID), "h"((uint16_t)0),
        "r"(sfb), "h"(BID), "h"((uint16_t)0));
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
__device__ __forceinline__ float swiglu(float g, float u) {
  g = fminf(g, 10.0f);
  u = fminf(fmaxf(u, -10.0f), 10.0f);
  return (g / (1.0f + expf(-g))) * u;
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
      "LAB_TMA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_TMA_WAIT_%=;\n"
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

// ============================================================================
// Baseline: Exact Mia k_gemm_fp8 from ds41f-engine/engine/kernels/prefill.cu
// ============================================================================
template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8_ref(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  const int m0 = blockIdx.y * BM, nt = blockIdx.x;
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + ni * 8, sg);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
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
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiBf16Sum4) {
    const Fp8Seg& sg = a.seg[si];
    const size_t ld = sg.ld ? sg.ld : sg.N;
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M) {
        const size_t off = (size_t)row * ld + n_base + 8 * c8;
        float s[8], f[8];
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + off), s);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + 2 * a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = pack_bf16x2(s[2 * j], s[2 * j + 1]);
        *reinterpret_cast<uint4*>(sg.y + off) = make_uint4(out[0], out[1], out[2], out[3]);
      }
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

// ============================================================================
// Candidate: Full-Prologue Hybrid 2D(A)+4D-L1(B) TMA k_gemm_fp8_tma
//   - FULL_PROLOGUE=true issues STAGES tiles up front (STAGES-1 in flight during MMA!)
//   - Hardware byte_id scale selection (zero shift/mask, fewer registers)
//   - Supports ALL 3 epilogues (kEpiBf16, kEpiSwiglu, kEpiBf16Sum4) & nseg=1..4
// ============================================================================
template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTAS = 2, bool FULL_PROLOGUE = true>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTAS) k_gemm_fp8_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ TmaBPack tmap_b,
    GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  static_assert(NI % 2 == 0, "NI even");
  static_assert((SA % 512) == 0 && (SB % 512) == 0, "SWIZZLE_64B requires 512B stage alignment");
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * STG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  const int m0 = blockIdx.y * BM, nt = blockIdx.x;
  int si = 0;
  if constexpr (EPI == kEpiBf16) {
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  }
  const int n_base = (EPI == kEpiSwiglu) ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  const int n_strip0 = n_base >> 3;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&bars[s], 1u);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if constexpr (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    } else {
      sg = &a.seg[si];
      return n_base + r;
    }
  };

  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + ni * 8, sg);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };

  const uint32_t s_base = smem_addr(smem);
  const uint32_t a_tx = static_cast<uint32_t>(min(BM, M) * 64);
  const uint32_t stg_tx = (M < BM) ? (a_tx + SB) : static_cast<uint32_t>(STG);
  const CUtensorMap* tb_sel = (si == 0) ? &tmap_b.m[0] : (si == 1) ? &tmap_b.m[1] : (si == 2) ? &tmap_b.m[2] : &tmap_b.m[3];
  auto issue_tma = [&](int kt, int buf) {
    if (tid == 0) {
      const uint32_t s0 = s_base + buf * STG;
      mbarrier_arrive_expect_tx(&bars[buf], stg_tx);
      tma_load_2d(s0, &tmap_a, kt << 6, m0, &bars[buf]);
      if constexpr (EPI == kEpiSwiglu) {
        tma_load_4d(s0 + SA, &tmap_b.m[0], 0, 0, kt, n_strip0, &bars[buf]);
        tma_load_4d(s0 + SA + SB / 2, &tmap_b.m[1], 0, 0, kt, n_strip0, &bars[buf]);
      } else {
        tma_load_4d(s0 + SA, tb_sel, 0, 0, kt, n_strip0, &bars[buf]);
      }
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  constexpr int PRO = FULL_PROLOGUE ? STAGES : (STAGES - 1);
#pragma unroll
  for (int s = 0; s < PRO; ++s) {
    if (s < KT) issue_tma(s, s);
  }
  load_sf(0);

  uint32_t parity_mask = 0u;
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa_c[MI], sfb_c[NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_c[ni] = sfb_n[ni];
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
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            mma_e4m3_e4m3_bid<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                 bfr[ni][0], bfr[ni][1], sfa_c[mi], sfb_c[ni]);
          else
            mma_e4m3_e4m3_bid<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                 bfr[ni][0], bfr[ni][1], sfa_c[mi], sfb_c[ni]);
        }
    }
    __syncthreads();
    {
      const int nk = kt + PRO;
      if (nk < KT) issue_tma(nk, FULL_PROLOGUE ? buf : (nk % STAGES));
    }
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
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiBf16Sum4) {
    const Fp8Seg& sg = a.seg[si];
    const size_t ld = sg.ld ? sg.ld : sg.N;
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M) {
        const size_t off = (size_t)row * ld + n_base + 8 * c8;
        float s[8], f[8];
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + off), s);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + 2 * a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = pack_bf16x2(s[2 * j], s[2 * j + 1]);
        *reinterpret_cast<uint4*>(sg.y + off) = make_uint4(out[0], out[1], out[2], out[3]);
      }
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

// ============================================================================
// Dynamic TMA Encoder (no -lcuda link dependency!)
// ============================================================================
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

CUtensorMap make_tmap_a_2d(EncodeTiledFn fn, const void* ptr, int M, int K, uint32_t bm,
                           CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  CUtensorMap tm{};
  // When M < bm (single M-tile, e.g. wide-64 C=8 decode), set box_rows = M to eliminate
  // 100% of Blackwell TMA out-of-bounds zero-fill stalls!
  const uint32_t box_rows = (M < (int)bm) ? static_cast<uint32_t>(M) : bm;
  const cuuint64_t gdim[2] = {cuuint64_t(K), cuuint64_t(M)};
  const cuuint64_t gstr[1] = {cuuint64_t(K)};
  const cuuint32_t bdim[2] = {64u, box_rows};
  const cuuint32_t estr[2] = {1u, 1u};
  CUresult rc = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled(A 2D bm=%u box=%u M=%d) failed rc=%d\n", bm, box_rows, M, int(rc));
    std::exit(1);
  }
  return tm;
}

CUtensorMap make_tmap_b_l1_4d(EncodeTiledFn fn, const void* ptr, int N, int K, uint32_t bn_rows,
                              CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) {
  CUtensorMap tm{};
  const cuuint64_t kt = cuuint64_t(K / 64);
  const cuuint64_t gdim[4] = {64u, 8u, kt, cuuint64_t(N / 8)};
  const cuuint64_t gstr[3] = {64u, 512u, kt * 512u};
  const cuuint32_t bdim[4] = {64u, 8u, 1u, bn_rows / 8u};
  const cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
  CUresult rc = fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4u, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuTensorMapEncodeTiled(B L1 4D bn=%u) failed rc=%d\n", bn_rows, int(rc));
    std::exit(1);
  }
  return tm;
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void run_ref(const GemmArgs& a, int ntiles, cudaStream_t st = 0) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool set = false;
  if (!set && smem > 48 * 1024) {
    CK(cudaFuncSetAttribute(k_gemm_fp8_ref<BM, BN, WM, WN, STAGES, EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set = true;
  }
  k_gemm_fp8_ref<BM, BN, WM, WN, STAGES, EPI><<<dim3(ntiles, (a.M + BM - 1) / BM), NTH, smem, st>>>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTAS = 2, bool FULL_PRO = true>
void run_tma(const CUtensorMap& ta, const TmaBPack& tb, const GemmArgs& a, int ntiles, cudaStream_t st = 0) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64 + 64, (size_t)BM * (BN + 8) * 2);
  static bool set = false;
  if (!set && smem > 48 * 1024) {
    CK(cudaFuncSetAttribute(k_gemm_fp8_tma<BM, BN, WM, WN, STAGES, EPI, MIN_CTAS, FULL_PRO>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    set = true;
  }
  k_gemm_fp8_tma<BM, BN, WM, WN, STAGES, EPI, MIN_CTAS, FULL_PRO>
      <<<dim3(ntiles, (a.M + BM - 1) / BM), NTH, smem, st>>>(ta, tb, a);
}

// ============================================================================
// Verification Helpers: 0-ULP Bit-Exact & CUDA Graph Capture/Replay (50x)
// ============================================================================
bool verify_single_and_graph(EncodeTiledFn fn, int M, int N, int K, int bm, int bn, const char* tag) {
  const size_t xq_sz = (size_t)M * K, xs_sz = (size_t)M * (K / 32);
  const size_t w_sz = (size_t)N * K, s_sz = (size_t)(N / 32) * (K / 32);
  const size_t y_elems = (size_t)M * N;
  std::vector<uint8_t> h_xq(xq_sz), h_xs(xs_sz), h_w(w_sz), h_s(s_sz);
  for (size_t i = 0; i < xq_sz; ++i) h_xq[i] = uint8_t(0x28 + (i * 13 % 20)) | ((i & 1) ? 0x80 : 0);
  for (size_t i = 0; i < xs_sz; ++i) h_xs[i] = uint8_t(123 + (i * 7 % 9));
  for (size_t i = 0; i < w_sz; ++i) h_w[i] = uint8_t(0x28 + (i * 17 % 20)) | ((i & 2) ? 0x80 : 0);
  for (size_t i = 0; i < s_sz; ++i) h_s[i] = uint8_t(124 + (i * 11 % 7));

  uint8_t *d_xq, *d_xs, *d_w, *d_s;
  __nv_bfloat16 *d_y0, *d_y1, *d_y2;
  CK(cudaMalloc(&d_xq, xq_sz)); CK(cudaMalloc(&d_xs, xs_sz));
  CK(cudaMalloc(&d_w, w_sz)); CK(cudaMalloc(&d_s, s_sz));
  CK(cudaMalloc(&d_y0, y_elems * 2)); CK(cudaMalloc(&d_y1, y_elems * 2)); CK(cudaMalloc(&d_y2, y_elems * 2));
  CK(cudaMemcpy(d_xq, h_xq.data(), xq_sz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_xs, h_xs.data(), xs_sz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_w, h_w.data(), w_sz, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_s, h_s.data(), s_sz, cudaMemcpyHostToDevice));
  CK(cudaMemset(d_y0, 0, y_elems * 2)); CK(cudaMemset(d_y1, 0, y_elems * 2)); CK(cudaMemset(d_y2, 0, y_elems * 2));

  GemmArgs a0{}, a1{};
  a0.xq = d_xq; a0.xs = d_xs; a0.M = M; a0.K = K; a0.nseg = 1;
  a0.seg[0] = {d_w, d_s, d_y0, N, 0}; a0.tile0[0] = 0; a0.tile0[1] = N / 64;
  run_ref<32, 64, 32, 32, 4, kEpiBf16>(a0, N / 64);

  a1 = a0; a1.seg[0].y = d_y1; a1.tile0[1] = N / bn;
  CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K, bm);
  TmaBPack tb{};
  tb.m[0] = make_tmap_b_l1_4d(fn, d_w, N, K, bn);

  auto launch_one = [&](const GemmArgs& args, cudaStream_t st) {
    if (bm == 128 && bn == 128) run_tma<128, 128, 64, 64, 3, kEpiBf16, 2, true>(ta, tb, args, N / 128, st);
    else if (bm == 64 && bn == 128) run_tma<64, 128, 32, 64, 3, kEpiBf16, 2, true>(ta, tb, args, N / 128, st);
    else if (bm == 64 && bn == 64) run_tma<64, 64, 32, 32, 3, kEpiBf16, 4, true>(ta, tb, args, N / 64, st);
    else if (bm == 64 && bn == 32) run_tma<64, 32, 32, 16, 4, kEpiBf16, 4, true>(ta, tb, args, N / 32, st);
    else if (bm == 32 && bn == 64) run_tma<32, 64, 32, 32, 4, kEpiBf16, 4, true>(ta, tb, args, N / 64, st);
    else if (bm == 32 && bn == 32) run_tma<32, 32, 32, 16, 4, kEpiBf16, 4, true>(ta, tb, args, N / 32, st);
  };
  launch_one(a1, 0);
  CK(cudaDeviceSynchronize());

  // CUDA Graph capture + 50x replay test!
  cudaStream_t cap_st;
  CK(cudaStreamCreate(&cap_st));
  GemmArgs a2 = a1; a2.seg[0].y = d_y2;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
  launch_one(a2, cap_st);
  CK(cudaStreamEndCapture(cap_st, &graph));
  CK(cudaGraphInstantiate(&exec, graph, 0));
  for (int rep = 0; rep < 50; ++rep) {
    CK(cudaGraphLaunch(exec, cap_st));
  }
  CK(cudaStreamSynchronize(cap_st));
  CK(cudaGraphExecDestroy(exec));
  CK(cudaGraphDestroy(graph));
  CK(cudaStreamDestroy(cap_st));

  std::vector<uint16_t> y0(y_elems), y1(y_elems), y2(y_elems);
  CK(cudaMemcpy(y0.data(), d_y0, y_elems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y1.data(), d_y1, y_elems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y2.data(), d_y2, y_elems * 2, cudaMemcpyDeviceToHost));

  size_t mis_direct = 0, mis_graph = 0;
  float mad = 0.f;
  for (size_t i = 0; i < y_elems; ++i) {
    if (y0[i] != y1[i]) {
      ++mis_direct;
      mad = std::max(mad, std::fabs(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&y0[i])) -
                                    __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&y1[i]))));
    }
    if (y0[i] != y2[i]) ++mis_graph;
  }
  std::printf("  [VERIFY %-14s %3dx%4dx%4d] direct_mis=%zu graph50x_mis=%zu max_diff=%.6g -> %s\n",
              tag, M, N, K, mis_direct, mis_graph, mad, (mis_direct == 0 && mis_graph == 0) ? "0-ULP PASS!" : "FAIL!");
  CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w)); CK(cudaFree(d_s));
  CK(cudaFree(d_y0)); CK(cudaFree(d_y1)); CK(cudaFree(d_y2));
  return mis_direct == 0 && mis_graph == 0;
}

bool verify_multiseg_and_swiglu(EncodeTiledFn fn) {
  bool ok = true;
  // 1. Multi-segment (nseg=2: wq_a N=320 + wkv N=128, K=5120, M=44)
  {
    const int M = 44, N0 = 320, N1 = 128, K = 5120;
    uint8_t *d_xq, *d_xs, *d_w0, *d_s0, *d_w1, *d_s1;
    __nv_bfloat16 *d_y0a, *d_y0b, *d_y1a, *d_y1b;
    CK(cudaMalloc(&d_xq, (size_t)M * K)); CK(cudaMalloc(&d_xs, (size_t)M * K / 32));
    CK(cudaMalloc(&d_w0, (size_t)N0 * K)); CK(cudaMalloc(&d_s0, (size_t)(N0 / 32) * (K / 32)));
    CK(cudaMalloc(&d_w1, (size_t)N1 * K)); CK(cudaMalloc(&d_s1, (size_t)(N1 / 32) * (K / 32)));
    CK(cudaMalloc(&d_y0a, (size_t)M * N0 * 2)); CK(cudaMalloc(&d_y0b, (size_t)M * N0 * 2));
    CK(cudaMalloc(&d_y1a, (size_t)M * N1 * 2)); CK(cudaMalloc(&d_y1b, (size_t)M * N1 * 2));
    std::vector<uint8_t> h(std::max((size_t)M * K, (size_t)N0 * K));
    for (size_t i = 0; i < h.size(); ++i) h[i] = uint8_t(0x28 + (i * 19 % 22)) | ((i & 1) ? 0x80 : 0);
    CK(cudaMemcpy(d_xq, h.data(), (size_t)M * K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w0, h.data(), (size_t)N0 * K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1, h.data() + 1024, (size_t)N1 * K, cudaMemcpyHostToDevice));
    std::vector<uint8_t> hs((size_t)M * K / 32, 127);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = uint8_t(124 + (i * 5 % 7));
    CK(cudaMemcpy(d_xs, hs.data(), (size_t)M * K / 32, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s0, hs.data(), (size_t)(N0 / 32) * (K / 32), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1, hs.data(), (size_t)(N1 / 32) * (K / 32), cudaMemcpyHostToDevice));

    GemmArgs ar{}, at{};
    ar.xq = d_xq; ar.xs = d_xs; ar.M = M; ar.K = K; ar.nseg = 2;
    ar.seg[0] = {d_w0, d_s0, d_y0a, N0, 0}; ar.seg[1] = {d_w1, d_s1, d_y1a, N1, 0};
    ar.tile0[0] = 0; ar.tile0[1] = N0 / 64; ar.tile0[2] = (N0 + N1) / 64;
    run_ref<128, 64, 64, 32, 4, kEpiBf16>(ar, ar.tile0[2]);

    at = ar; at.seg[0].y = d_y0b; at.seg[1].y = d_y1b;
    at.tile0[0] = 0; at.tile0[1] = N0 / 32; at.tile0[2] = (N0 + N1) / 32;
    CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K, 64);
    TmaBPack tb{};
    tb.m[0] = make_tmap_b_l1_4d(fn, d_w0, N0, K, 32);
    tb.m[1] = make_tmap_b_l1_4d(fn, d_w1, N1, K, 32);
    run_tma<64, 32, 32, 16, 4, kEpiBf16, 4, true>(ta, tb, at, at.tile0[2]);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> a0(M * N0), b0(M * N0), a1(M * N1), b1(M * N1);
    CK(cudaMemcpy(a0.data(), d_y0a, M * N0 * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b0.data(), d_y0b, M * N0 * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a1.data(), d_y1a, M * N1 * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b1.data(), d_y1b, M * N1 * 2, cudaMemcpyDeviceToHost));
    size_t mis = 0;
    for (size_t i = 0; i < a0.size(); ++i) mis += (a0[i] != b0[i]);
    for (size_t i = 0; i < a1.size(); ++i) mis += (a1[i] != b1[i]);
    std::printf("  [VERIFY nseg=2 wqa+wkv %dx(320+128)x5120] bit_mis=%zu -> %s\n", M, mis, mis == 0 ? "0-ULP PASS!" : "FAIL!");
    ok &= (mis == 0);
    CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w0)); CK(cudaFree(d_s0));
    CK(cudaFree(d_w1)); CK(cudaFree(d_s1)); CK(cudaFree(d_y0a)); CK(cudaFree(d_y0b));
    CK(cudaFree(d_y1a)); CK(cudaFree(d_y1b));
  }
  // 2. SwiGLU (sh_w1 + sh_w3, N=576, K=5120, M=52)
  {
    const int M = 52, N = 576, K = 5120;
    uint8_t *d_xq, *d_xs, *d_w1, *d_s1, *d_w3, *d_s3, *d_hq0, *d_hs0, *d_hq1, *d_hs1;
    CK(cudaMalloc(&d_xq, (size_t)M * K)); CK(cudaMalloc(&d_xs, (size_t)M * K / 32));
    CK(cudaMalloc(&d_w1, (size_t)N * K)); CK(cudaMalloc(&d_s1, (size_t)(N / 32) * (K / 32)));
    CK(cudaMalloc(&d_w3, (size_t)N * K)); CK(cudaMalloc(&d_s3, (size_t)(N / 32) * (K / 32)));
    CK(cudaMalloc(&d_hq0, (size_t)M * N)); CK(cudaMalloc(&d_hs0, (size_t)M * N / 32));
    CK(cudaMalloc(&d_hq1, (size_t)M * N)); CK(cudaMalloc(&d_hs1, (size_t)M * N / 32));
    std::vector<uint8_t> h((size_t)N * K);
    for (size_t i = 0; i < h.size(); ++i) h[i] = uint8_t(0x26 + (i * 11 % 18)) | ((i & 1) ? 0x80 : 0);
    CK(cudaMemcpy(d_xq, h.data(), (size_t)M * K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w1, h.data(), (size_t)N * K, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w3, h.data() + 777, (size_t)N * K - 777, cudaMemcpyHostToDevice));
    std::vector<uint8_t> hs((size_t)N * K / 32, 126);
    CK(cudaMemcpy(d_xs, hs.data(), (size_t)M * K / 32, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s1, hs.data(), (size_t)(N / 32) * (K / 32), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s3, hs.data(), (size_t)(N / 32) * (K / 32), cudaMemcpyHostToDevice));

    GemmArgs ar{}, at{};
    ar.xq = d_xq; ar.xs = d_xs; ar.M = M; ar.K = K; ar.nseg = 2; ar.n_inter = N;
    ar.seg[0] = {d_w1, d_s1, nullptr, N, 0}; ar.seg[1] = {d_w3, d_s3, nullptr, N, 0};
    ar.hq = d_hq0; ar.hs = d_hs0;
    run_ref<128, 128, 64, 64, 3, kEpiSwiglu>(ar, N / 64);

    at = ar; at.hq = d_hq1; at.hs = d_hs1;
    CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K, 64);
    TmaBPack tb{};
    tb.m[0] = make_tmap_b_l1_4d(fn, d_w1, N, K, 32);
    tb.m[1] = make_tmap_b_l1_4d(fn, d_w3, N, K, 32);
    run_tma<64, 64, 32, 32, 4, kEpiSwiglu, 3, true>(ta, tb, at, N / 32);
    CK(cudaDeviceSynchronize());

    std::vector<uint8_t> q0(M * N), q1(M * N), s0(M * N / 32), s1(M * N / 32);
    CK(cudaMemcpy(q0.data(), d_hq0, q0.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(q1.data(), d_hq1, q1.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s0.data(), d_hs0, s0.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s1.data(), d_hs1, s1.size(), cudaMemcpyDeviceToHost));
    size_t mis = 0;
    for (size_t i = 0; i < q0.size(); ++i) mis += (q0[i] != q1[i]);
    for (size_t i = 0; i < s0.size(); ++i) mis += (s0[i] != s1[i]);
    std::printf("  [VERIFY SwiGLU sh_w1/3 %dx%dx%d] bit_mis=%zu -> %s\n", M, N, K, mis, mis == 0 ? "0-ULP PASS!" : "FAIL!");
    ok &= (mis == 0);
    CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w1)); CK(cudaFree(d_s1));
    CK(cudaFree(d_w3)); CK(cudaFree(d_s3)); CK(cudaFree(d_hq0)); CK(cudaFree(d_hs0));
    CK(cudaFree(d_hq1)); CK(cudaFree(d_hs1));
  }
  return ok;
}

// Interleaved back-to-back timer (cancels background load drift)
template <class F1, class F2>
void bench_ab_interleaved(cudaEvent_t e0, cudaEvent_t e1, F1&& f_base, F2&& f_cand,
                          int warm, int iters, int rounds, double& us_base, double& us_cand) {
  for (int i = 0; i < warm; ++i) { f_base(); f_cand(); }
  CK(cudaDeviceSynchronize());
  std::vector<double> tb, tc;
  tb.reserve(rounds); tc.reserve(rounds);
  for (int r = 0; r < rounds; ++r) {
    float ms1 = 0, ms2 = 0;
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) f_base();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms1, e0, e1));

    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) f_cand();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms2, e0, e1));

    tb.push_back(ms1 * 1000.0 / iters);
    tc.push_back(ms2 * 1000.0 / iters);
  }
  // Use best-of-rounds minimum of interleaved A/B pairs (eliminates background idle-miner burst spikes)
  std::sort(tb.begin(), tb.end());
  std::sort(tc.begin(), tc.end());
  us_base = tb[0];
  us_cand = tc[0];
}

}  // namespace

int main() {
  CK(cudaFree(0));
  EncodeTiledFn fn = get_encode_fn();
  std::printf("=== ds41f-engine Blackwell sm_121a TMA Prefill & Wide-64 C=8 Decode Suite ===\n\n");

  // 1. 0-ULP Bit-exact + CUDA Graph 50x verification across ALL tile shapes (including odd M=21,41!)
  bool ok = true;
  ok &= verify_single_and_graph(fn, 300, 512, 512, 128, 128, "TMA 128x128");
  ok &= verify_single_and_graph(fn, 52, 512, 512, 64, 128, "TMA 64x128");
  ok &= verify_single_and_graph(fn, 41, 512, 512, 64, 64, "TMA 64x64 odd");
  ok &= verify_single_and_graph(fn, 44, 512, 512, 64, 32, "TMA 64x32");
  ok &= verify_single_and_graph(fn, 21, 512, 512, 32, 64, "TMA 32x64 odd");
  ok &= verify_single_and_graph(fn, 20, 512, 512, 32, 32, "TMA 32x32");
  ok &= verify_multiseg_and_swiglu(fn);
  if (!ok) return 1;

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  // 2. Large-M Prefill A/B: Mia cp.async vs TMA (Schedule A vs Full-Prologue Schedule C)
  std::printf("\n--- SECTION A: Large-M Prefill (BM=128, BN=128, STAGES=3, 48KB, 2 CTAs/SM) ---\n");
  struct Shape { const char* name; int m, n, k; };
  Shape pf_shapes[] = {
      {"wq_a   (M=512  N=1280 K=5120)", 512, 1280, 5120},
      {"wq_b   (M=512  N=8192 K=1280)", 512, 8192, 1280},
      {"wo_b   (M=512  N=5120 K=2048)", 512, 5120, 2048},
      {"wo_b   (M=3072 N=5120 K=2048)", 3072, 5120, 2048},
      {"wq_b   (M=3072 N=8192 K=1280)", 3072, 8192, 1280},
      {"sh_w2  (M=3072 N=5120 K=576) ", 3072, 5120, 576},
  };
  for (const auto& s : pf_shapes) {
    uint8_t *d_xq, *d_xs, *d_w, *d_s; __nv_bfloat16* d_y;
    CK(cudaMalloc(&d_xq, (size_t)s.m * s.k)); CK(cudaMalloc(&d_xs, (size_t)s.m * s.k / 32));
    CK(cudaMalloc(&d_w, (size_t)s.n * s.k)); CK(cudaMalloc(&d_s, (size_t)(s.n / 32) * (s.k / 32)));
    CK(cudaMalloc(&d_y, (size_t)s.m * s.n * 2));
    CK(cudaMemset(d_xq, 0x38, (size_t)s.m * s.k)); CK(cudaMemset(d_xs, 0x7f, (size_t)s.m * s.k / 32));
    CK(cudaMemset(d_w, 0x38, (size_t)s.n * s.k)); CK(cudaMemset(d_s, 0x7f, (size_t)(s.n / 32) * (s.k / 32)));
    GemmArgs a{}; a.xq = d_xq; a.xs = d_xs; a.M = s.m; a.K = s.k; a.nseg = 1;
    a.seg[0] = {d_w, d_s, d_y, s.n, 0}; a.tile0[0] = 0; a.tile0[1] = s.n / 128;
    CUtensorMap ta = make_tmap_a_2d(fn, d_xq, s.m, s.k, 128);
    TmaBPack tb{}; tb.m[0] = make_tmap_b_l1_4d(fn, d_w, s.n, s.k, 128);

    double us_cp, us_ta, us_cp2, us_tc;
    bench_ab_interleaved(e0, e1,
        [&] { run_ref<128, 128, 64, 64, 3, kEpiBf16>(a, s.n / 128); },
        [&] { run_tma<128, 128, 64, 64, 3, kEpiBf16, 2, false>(ta, tb, a, s.n / 128); },
        4, 15, 5, us_cp, us_ta);
    bench_ab_interleaved(e0, e1,
        [&] { run_ref<128, 128, 64, 64, 3, kEpiBf16>(a, s.n / 128); },
        [&] { run_tma<128, 128, 64, 64, 3, kEpiBf16, 2, true>(ta, tb, a, s.n / 128); },
        4, 15, 5, us_cp2, us_tc);
    double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    std::printf("  %s | cp=%.1fTF (%.0fus) | TMA-SchA=%.1fTF (%+.1f%%) | TMA-FullPro=%.1fTF (%+.1f%%)\n",
                s.name, flops / (us_cp2 * 1e-6) / 1e12, us_cp2,
                flops / (us_ta * 1e-6) / 1e12, 100.0 * (us_cp - us_ta) / us_ta,
                flops / (us_tc * 1e-6) / 1e12, 100.0 * (us_cp2 - us_tc) / us_tc);
    CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w)); CK(cudaFree(d_s)); CK(cudaFree(d_y));
  }

  // 3. Small-M Wide-64 C=8 Decode Sweep (M = 20, 24, 28, 32, 40, 48, 56, 64)
  //    Compare against Mia's EXACT DSGB10_PF_SMALL=1 baseline dispatch in prefill.cu!
  std::printf("\n--- SECTION B: Small-M Wide-64 C=8 Decode (M = 20,24,28,32,40,48,56,64) ---\n");
  struct WShape { const char* name; int n, k; };
  WShape wide_shapes[] = {
      {"wq_a+wkv (per-rank N=448  K=5120)", 448, 5120},
      {"wq_a     (full     N=1280 K=5120)", 1280, 5120},
      {"wkv/sh1  (narrow   N=576  K=5120)", 576, 5120},
      {"wq_b     (prompt   N=3072 K=1280)", 3072, 1280},
      {"wq_b     (per-rank N=8192 K=1280)", 8192, 1280},
      {"wo_b     (prompt   N=5120 K=1536)", 5120, 1536},
      {"wo_b     (per-rank N=5120 K=2048)", 5120, 2048},
      {"sh_w2    (per-rank N=5120 K=576) ", 5120, 576},
  };
  int ms_list[] = {20, 24, 28, 32, 40, 48, 56, 64};

  for (const auto& ws : wide_shapes) {
    std::printf("\n  Shape: %s\n", ws.name);
    uint8_t *d_xq, *d_xs, *d_w, *d_s; __nv_bfloat16* d_y;
    CK(cudaMalloc(&d_xq, (size_t)64 * ws.k)); CK(cudaMalloc(&d_xs, (size_t)64 * ws.k / 32));
    CK(cudaMalloc(&d_w, (size_t)ws.n * ws.k)); CK(cudaMalloc(&d_s, (size_t)(ws.n / 32) * (ws.k / 32)));
    CK(cudaMalloc(&d_y, (size_t)64 * ws.n * 2));
    CK(cudaMemset(d_xq, 0x38, (size_t)64 * ws.k)); CK(cudaMemset(d_xs, 0x7f, (size_t)64 * ws.k / 32));
    CK(cudaMemset(d_w, 0x38, (size_t)ws.n * ws.k)); CK(cudaMemset(d_s, 0x7f, (size_t)(ws.n / 32) * (ws.k / 32)));

    // Prebuild B maps for BN=32, 64, 128
    TmaBPack tb32{}, tb64{}, tb128{};
    tb32.m[0] = make_tmap_b_l1_4d(fn, d_w, ws.n, ws.k, 32);
    tb64.m[0] = make_tmap_b_l1_4d(fn, d_w, ws.n, ws.k, 64);
    bool has128 = (ws.n % 128 == 0);
    if (has128) tb128.m[0] = make_tmap_b_l1_4d(fn, d_w, ws.n, ws.k, 128);

    for (int M : ms_list) {
      GemmArgs a{}; a.xq = d_xq; a.xs = d_xs; a.M = M; a.K = ws.k; a.nseg = 1;
      a.seg[0] = {d_w, d_s, d_y, ws.n, 0}; a.tile0[0] = 0;

      // Mia's exact DSGB10_PF_SMALL=1 baseline dispatch:
      auto run_mia = [&]() {
        if (M <= 32) {
          const int sb = (ws.n / 32 <= 96) ? 32 : 64;
          a.tile0[1] = ws.n / sb;
          if (sb == 32) run_ref<32, 32, 32, 16, 4, kEpiBf16>(a, ws.n / 32);
          else run_ref<32, 64, 32, 32, 4, kEpiBf16>(a, ws.n / 64);
        } else if (ws.n / 128 < 48) {
          a.tile0[1] = ws.n / 64;
          run_ref<128, 64, 64, 32, 4, kEpiBf16>(a, ws.n / 64);
        } else {
          a.tile0[1] = ws.n / 128;
          run_ref<128, 128, 64, 64, 3, kEpiBf16>(a, ws.n / 128);
        }
      };

      const char* mia_tag = (M <= 32) ? ((ws.n / 32 <= 96) ? "cp32x32" : "cp32x64")
                                      : ((ws.n / 128 < 48) ? "cp128x64" : "cp128x128");
      if (M <= 32) {
        CUtensorMap ta32 = make_tmap_a_2d(fn, d_xq, M, ws.k, 32, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        double u_b1, u_32x32, u_b2, u_32x64, u_b3, u_32x64_4w, u_b4, u_32x128;
        bench_ab_interleaved(e0, e1, run_mia, [&] {
          a.tile0[1] = ws.n / 32; run_tma<32, 32, 32, 16, 4, kEpiBf16, 4, true>(ta32, tb32, a, ws.n / 32);
        }, 5, 40, 5, u_b1, u_32x32);
        bench_ab_interleaved(e0, e1, run_mia, [&] {
          a.tile0[1] = ws.n / 64; run_tma<32, 64, 32, 32, 4, kEpiBf16, 4, true>(ta32, tb64, a, ws.n / 64);
        }, 5, 40, 5, u_b2, u_32x64);
        bench_ab_interleaved(e0, e1, run_mia, [&] {
          a.tile0[1] = ws.n / 64; run_tma<32, 64, 16, 32, 4, kEpiBf16, 3, true>(ta32, tb64, a, ws.n / 64);
        }, 5, 40, 5, u_b3, u_32x64_4w);
        if (has128) {
          bench_ab_interleaved(e0, e1, run_mia, [&] {
            a.tile0[1] = ws.n / 128; run_tma<32, 128, 16, 64, 3, kEpiBf16, 2, true>(ta32, tb128, a, ws.n / 128);
          }, 5, 40, 5, u_b4, u_32x128);
        }
        std::printf("    M=%2d (%-9s %5.1fus) | tma32x32=%5.1fus(%+5.1f%%) | tma32x64=%5.1fus(%+5.1f%%) | tma32x64(4w)=%5.1fus(%+5.1f%%)",
                    M, mia_tag, u_b2,
                    u_32x32, 100.0 * (u_b1 - u_32x32) / u_32x32,
                    u_32x64, 100.0 * (u_b2 - u_32x64) / u_32x64,
                    u_32x64_4w, 100.0 * (u_b3 - u_32x64_4w) / u_32x64_4w);
        if (has128)
          std::printf(" | tma32x128=%5.1fus(%+5.1f%%)", u_32x128, 100.0 * (u_b4 - u_32x128) / u_32x128);
        std::printf("\n");
      } else {
        CUtensorMap ta64 = make_tmap_a_2d(fn, d_xq, M, ws.k, 64, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
        double u_b1, u_64x32, u_b2, u_64x64_s3, u_b3, u_64x64_s4, u_b4, u_64x128;
        bench_ab_interleaved(e0, e1, run_mia, [&] {
          a.tile0[1] = ws.n / 32; run_tma<64, 32, 32, 16, 4, kEpiBf16, 4, true>(ta64, tb32, a, ws.n / 32);
        }, 5, 40, 5, u_b1, u_64x32);
        bench_ab_interleaved(e0, e1, run_mia, [&] {
          a.tile0[1] = ws.n / 64; run_tma<64, 64, 32, 32, 3, kEpiBf16, 4, true>(ta64, tb64, a, ws.n / 64);
        }, 5, 40, 5, u_b2, u_64x64_s3);
        bench_ab_interleaved(e0, e1, run_mia, [&] {
          a.tile0[1] = ws.n / 64; run_tma<64, 64, 32, 32, 4, kEpiBf16, 3, true>(ta64, tb64, a, ws.n / 64);
        }, 5, 40, 5, u_b3, u_64x64_s4);
        if (has128) {
          bench_ab_interleaved(e0, e1, run_mia, [&] {
            a.tile0[1] = ws.n / 128; run_tma<64, 128, 32, 64, 3, kEpiBf16, 2, true>(ta64, tb128, a, ws.n / 128);
          }, 5, 40, 5, u_b4, u_64x128);
        }
        std::printf("    M=%2d (%-9s %5.1fus) | tma64x32=%5.1fus(%+5.1f%%) | tma64x64s3=%5.1fus(%+5.1f%%) | tma64x64s4=%5.1fus(%+5.1f%%)",
                    M, mia_tag, u_b2,
                    u_64x32, 100.0 * (u_b1 - u_64x32) / u_64x32,
                    u_64x64_s3, 100.0 * (u_b2 - u_64x64_s3) / u_64x64_s3,
                    u_64x64_s4, 100.0 * (u_b3 - u_64x64_s4) / u_64x64_s4);
        if (has128)
          std::printf(" | tma64x128=%5.1fus(%+5.1f%%)", u_64x128, 100.0 * (u_b4 - u_64x128) / u_64x128);
        std::printf("\n");
      }
    }
    CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w)); CK(cudaFree(d_s)); CK(cudaFree(d_y));
  }

  // 4. Shared expert SwiGLU (sh_w1 + sh_w3, N=576, K=5120) for M = 24, 32, 48, 64, 512, 3072
  std::printf("\n--- SECTION C: Shared Expert SwiGLU (N=576, K=5120) ---\n");
  {
    const int N = 576, K = 5120;
    uint8_t *d_xq, *d_xs, *d_w1, *d_s1, *d_w3, *d_s3, *d_hq, *d_hs;
    CK(cudaMalloc(&d_xq, (size_t)3072 * K)); CK(cudaMalloc(&d_xs, (size_t)3072 * K / 32));
    CK(cudaMalloc(&d_w1, (size_t)N * K)); CK(cudaMalloc(&d_s1, (size_t)(N / 32) * (K / 32)));
    CK(cudaMalloc(&d_w3, (size_t)N * K)); CK(cudaMalloc(&d_s3, (size_t)(N / 32) * (K / 32)));
    CK(cudaMalloc(&d_hq, (size_t)3072 * N)); CK(cudaMalloc(&d_hs, (size_t)3072 * N / 32));
    CK(cudaMemset(d_xq, 0x38, (size_t)3072 * K)); CK(cudaMemset(d_xs, 0x7f, (size_t)3072 * K / 32));
    CK(cudaMemset(d_w1, 0x38, (size_t)N * K)); CK(cudaMemset(d_s1, 0x7f, (size_t)(N / 32) * (K / 32)));
    CK(cudaMemset(d_w3, 0x38, (size_t)N * K)); CK(cudaMemset(d_s3, 0x7f, (size_t)(N / 32) * (K / 32)));

    TmaBPack tb32{}, tb64{};
    tb32.m[0] = make_tmap_b_l1_4d(fn, d_w1, N, K, 32);
    tb32.m[1] = make_tmap_b_l1_4d(fn, d_w3, N, K, 32);
    tb64.m[0] = make_tmap_b_l1_4d(fn, d_w1, N, K, 64);
    tb64.m[1] = make_tmap_b_l1_4d(fn, d_w3, N, K, 64);

    int sw_ms[] = {24, 32, 48, 64, 512, 3072};
    for (int M : sw_ms) {
      GemmArgs a{}; a.xq = d_xq; a.xs = d_xs; a.M = M; a.K = K; a.nseg = 2; a.n_inter = N;
      a.seg[0] = {d_w1, d_s1, nullptr, N, 0}; a.seg[1] = {d_w3, d_s3, nullptr, N, 0};
      a.hq = d_hq; a.hs = d_hs;
      double u_b, u_t;
      if (M <= 32) {
        CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K, 32);
        bench_ab_interleaved(e0, e1,
            [&] { run_ref<128, 128, 64, 64, 3, kEpiSwiglu>(a, N / 64); },
            [&] { run_tma<32, 64, 32, 32, 4, kEpiSwiglu, 4, true>(ta, tb32, a, N / 32); },
            5, 30, 5, u_b, u_t);
        double u_cp32, u_t2;
        bench_ab_interleaved(e0, e1,
            [&] { run_ref<32, 64, 32, 32, 4, kEpiSwiglu>(a, N / 32); },
            [&] { run_tma<32, 64, 32, 32, 4, kEpiSwiglu, 4, true>(ta, tb32, a, N / 32); },
            5, 30, 5, u_cp32, u_t2);
        std::printf("  M=%4d | cp128x128=%6.1fus | cp32x64=%6.1fus | tma32x64=%6.1fus (vs 128: %+5.1f%%, vs 32: %+5.1f%%)\n",
                    M, u_b, u_cp32, u_t2, 100.0 * (u_b - u_t) / u_t, 100.0 * (u_cp32 - u_t2) / u_t2);
      } else if (M <= 64) {
        CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K, 64);
        bench_ab_interleaved(e0, e1,
            [&] { run_ref<128, 128, 64, 64, 3, kEpiSwiglu>(a, N / 64); },
            [&] { run_tma<64, 64, 32, 32, 4, kEpiSwiglu, 3, true>(ta, tb32, a, N / 32); },
            5, 30, 5, u_b, u_t);
        std::printf("  M=%4d | cp128x128=%6.1fus | tma64x64=%6.1fus (%+5.1f%%)\n",
                    M, u_b, u_t, 100.0 * (u_b - u_t) / u_t);
      } else {
        CUtensorMap ta = make_tmap_a_2d(fn, d_xq, M, K, 128);
        bench_ab_interleaved(e0, e1,
            [&] { run_ref<128, 128, 64, 64, 3, kEpiSwiglu>(a, N / 64); },
            [&] { run_tma<128, 128, 64, 64, 3, kEpiSwiglu, 2, true>(ta, tb64, a, N / 64); },
            4, 15, 5, u_b, u_t);
        std::printf("  M=%4d | cp128x128=%6.1fus | tma128x128=%6.1fus (%+5.1f%%)\n",
                    M, u_b, u_t, 100.0 * (u_b - u_t) / u_t);
      }
    }
    CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w1)); CK(cudaFree(d_s1));
    CK(cudaFree(d_w3)); CK(cudaFree(d_s3)); CK(cudaFree(d_hq)); CK(cudaFree(d_hs));
  }

  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
  std::printf("\n=== ALL BENCHMARKS & VERIFICATIONS COMPLETE ===\n");
  return 0;
}
