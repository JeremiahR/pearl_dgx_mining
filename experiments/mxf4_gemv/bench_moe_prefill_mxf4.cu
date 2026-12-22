// Track E3: Grouped MoE Prefill/Wide64 Benchmark at C=8 (R = 20..64, plus 128) on GB10 (sm_121a)
//
// Exact DeepSeek-V4.1-Flash TP=4 MoE dimensions:
//   E = 384 routed experts, topK = 6, K = 5120 (kDimP), Inter = 576 (kInterP)
//   W1, W3: [E][576/16][80][32][16 B] FP4 + ue8m0 scales [E][576/16][80][8][4 B]
//   W2    : [E][5120/16][9][32][16 B] FP4 + ue8m0 scales [E][5120/16][9][8][4 B]
//
// Compares 3 paths back-to-back on identical grouped tiles & realistic Zipf routing (M in {20, 32, 48, 64, 128}):
//   Path 0 [Baseline] : Mia's exact k_moe_up_p<4> (kTileRows=64, 42 KB SMEM = 2 CTA/SM, shift-mask mma_e4m3_e2m1)
//                       and k_moe_down_p (kTileRows=64, 47 KB SMEM = 2 CTA/SM, 20-insn e2m1x4_expand + shift-mask).
//   Path 1 [Opt-FP8xFP4, 0-ULP Bit-Exact] :
//                       Compact kTileRows=16 SMEM (11-13 KB -> 6-8 CTAs/SM!) + 4-insn e2m1x8_expand
//                       + hardware mma_e4m3_e2m1_bid (zero scale shift/mask) + active-tile grid.
//   Path 2 [Native mxf4nvf4, e2m1 x e2m1] :
//                       Blackwell mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64
//                       ZERO weight unpack ALU, 2x fewer MMAs, 2x smaller activation SMEM,
//                       using Mia's EXACT existing W1/W3/W2 weight layout (ZERO weight re-packing!),
//                       including online FP8->MXFP4 activation quantization cost!

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

constexpr int kE = 384;
constexpr int kTopK = 6;
constexpr int kDimP = 5120;
constexpr int kInterP = 576;
constexpr int kKB1P = kDimP / 32;    // 160
constexpr int kKB2P = kInterP / 32;  // 18
constexpr int kP1P = kDimP / 64;     // 80
constexpr int kP2P = kInterP / 64;   // 9
constexpr size_t kW13P = (size_t)kInterP * kDimP / 2;
constexpr size_t kS13P = (size_t)kInterP * kKB1P;
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2;
constexpr size_t kS2P = (size_t)kDimP * kKB2P;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ uint64_t l2_policy(int mode) {
  uint64_t p = 0;
  if (mode == 1) asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (mode == 2) asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}

__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  uint4 r;
  if (pol) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  }
  return r;
}

__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  uint32_t r;
  if (pol) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  } else {
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  }
  return r;
}

__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* gptr, bool pred, uint64_t pol) {
  if (pol) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %3, 0;\n"
                 " @p cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 " @!p st.shared.v4.u32 [%0], {0,0,0,0};\n}"
                 ::"r"(saddr), "l"(gptr), "l"(pol), "r"((int)pred) : "memory");
  } else {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %2, 0;\n"
                 " @p cp.async.cg.shared.global [%0], [%1], 16;\n"
                 " @!p st.shared.v4.u32 [%0], {0,0,0,0};\n}"
                 ::"r"(saddr), "l"(gptr), "r"((int)pred) : "memory");
  }
}

__device__ __forceinline__ void cp_async8(uint32_t saddr, const void* gptr, bool pred, uint64_t pol) {
  if (pol) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %3, 0;\n"
                 " @p cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
                 " @!p st.shared.v2.u32 [%0], {0x7F7F7F7F,0x7F7F7F7F};\n}"
                 ::"r"(saddr), "l"(gptr), "l"(pol), "r"((int)pred) : "memory");
  } else {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %2, 0;\n"
                 " @p cp.async.ca.shared.global [%0], [%1], 8;\n"
                 " @!p st.shared.v2.u32 [%0], {0x7F7F7F7F,0x7F7F7F7F};\n}"
                 ::"r"(saddr), "l"(gptr), "r"((int)pred) : "memory");
  }
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ uint32_t e2m1x4_expand(uint32_t v16) {
  uint32_t p = __byte_perm(v16, 0, 0x1100);
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}

__device__ __forceinline__ void e2m1x8_expand(uint32_t pk, uint32_t& b0, uint32_t& b1) {
  const uint32_t lo = (pk & 0x0F0F0F0Fu) << 2;
  const uint32_t hi = (pk & 0xF0F0F0F0u) >> 2;
  b0 = __byte_perm(lo, hi, 0x5140u);
  b1 = __byte_perm(lo, hi, 0x7362u);
}

__device__ __forceinline__ void mma_e4m3_e2m1(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

template <uint16_t BID_A, uint16_t BID_B>
__device__ __forceinline__ void mma_e4m3_e2m1_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID_A), "h"((uint16_t)0),
        "r"(sfb), "h"(BID_B), "h"((uint16_t)0));
}

template <uint16_t BID_A, uint16_t BID_B>
__device__ __forceinline__ void mma_mxf4_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID_A), "h"((uint16_t)0),
        "r"(sfb), "h"(BID_B), "h"((uint16_t)0));
}

__device__ __forceinline__ float swiglu(float g, float u) { return (g / (1.f + __expf(-g))) * u; }
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ float bf2f(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ uint32_t act_scale_byte_fp8(float amax) {
  float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
  uint32_t b = __float_as_uint(v);
  return ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
}
__device__ __forceinline__ uint8_t quant_e4m3(float v, uint32_t ex) {
  float sc = __uint_as_float((254u - ex) << 23);
  return (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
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
__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
  return __half2float(*reinterpret_cast<__half*>(&hr));
}

// Quantize FP8 [M, K] + ue8m0 [M, K/32] -> MXFP4 [M, K/2] + ue8m0 [M, K/32]
// Matches Mia's exact k-permutation inside each 32-element block so Mia's W1/W3/W2 work with ZERO re-packing!
// In Mia's FP8xFP4 block: lane t (0..3) reads FP8 bytes [4t..4t+3] and [16+4t..16+4t+3], paired against
// FP4 nibbles [0..7] of lane t's 32-bit word `w`. So nibbles 0..3 correspond to k=4t..4t+3 and nibbles 4..7
// correspond to k=16+4t..16+4t+3!
// In mma_mxf4_m16n8k64, lane t's `a0` (32 bits = 8 nibbles) pairs 1-to-1 with lane t's `b0` (8 nibbles = `w`)!
// So lane t's 4 packed FP4 bytes in `xq4` simply pack FP8 elements [4t..4t+3, 16+4t..16+4t+3] into nibbles [0..7]!
__global__ void k_fp8_to_mxfp4_perm(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                    uint8_t* __restrict__ xq4, uint8_t* __restrict__ xs4, int M, int K) {
  const int KB = K / 32;
  const int blk_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (blk_idx >= M * KB) return;
  const int m = blk_idx / KB, kb = blk_idx % KB;
  const float s_in = __uint_as_float((uint32_t)xs[blk_idx] << 23);
  const float val = e4m3_to_f32_dev(xq[(size_t)m * K + kb * 32 + lane]) * s_in;
  const uint32_t ex = act_scale_byte_fp4(warp_max(fabsf(val)));
  const float inv = __uint_as_float((254u - ex) << 23);
  const uint32_t nib = f_to_e2m1(val * inv);

  // Pack nibbles contiguously: lane 2*j and 2*j+1 -> byte j (exact match to Mia's W1/W3/W2 layout!)
  const uint32_t partner = __shfl_xor_sync(0xffffffffu, nib, 1);
  if ((lane & 1) == 0) {
    xq4[(size_t)m * (K / 2) + kb * 16 + (lane >> 1)] = (uint8_t)(nib | (partner << 4));
  }
  if (lane == 0) xs4[blk_idx] = (uint8_t)ex;
}

struct MoeArgs {
  const uint8_t *xq, *xs;
  const uint8_t *xq4, *xs4;
  const uint8_t *w1, *s1, *w3, *s3, *w2, *s2;
  const int4* tiles;
  const int* ntiles;
  const int* perm_tok;
  const float* perm_w;
  uint8_t *hq, *hs;
  uint8_t *hq4, *hs4;
  __nv_bfloat16* dout;
};

// ============================================================================
// UP KERNELS: U0 (Mia exact kTileRows=64) vs U1 (Compact kTileRows=16, bid) vs U2 (mxf4nvf4)
// ============================================================================

template <int TILE_ROWS, bool USE_BID>
__global__ void __launch_bounds__(128) k_up_fp8xfp4(MoeArgs a) {
  constexpr int KU = 4, KC = 64 * KU, NCH = kDimP / KC;
  constexpr int MT_MAX = TILE_ROWS / 16;
  __shared__ __align__(16) uint8_t sA[2][TILE_ROWS * KC];
  __shared__ __align__(16) uint8_t sS[2][TILE_ROWS * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[TILE_ROWS][64 + 8];
  __shared__ int stok[TILE_ROWS];
  __shared__ float srw[TILE_ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy(te.w <= TILE_ROWS ? 1 : 0);
  const uint64_t pol_x = l2_policy(2);
  if (tid < TILE_ROWS) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < TILE_ROWS * (KC / 16) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16(sA0 + buf * TILE_ROWS * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < TILE_ROWS)
      cp_async8(sS0 + buf * TILE_ROWS * (KC / 32) + tid * (KC / 32),
                a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    cp_async_commit();
  };
  const uint8_t* w1p = a.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;

  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128(w3p + (size_t)(p0 + u) * 512, pol_w);
      s[u][0] = ldg32(s1p + (size_t)(p0 + u) * 32, pol_w);
      s[u][1] = ldg32(s3p + (size_t)(p0 + u) * 32, pol_w);
    }
  };
  float acc[MT_MAX][4][4];
#pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;
        uint32_t af[MT_MAX][4], sfa[MT_MAX];
#pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            uint32_t b0, b1;
            e2m1x8_expand(word, b0, b1);
            if constexpr (USE_BID) {
              constexpr uint16_t BID = 0;  // dispatched below
              (void)BID;
#pragma unroll
              for (int mi = 0; mi < MT_MAX; ++mi)
                if (mi < mt) {
                  if (h == 0 && blk == 0) mma_e4m3_e2m1_bid<0, 0>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][mat]);
                  else if (h == 0 && blk == 1) mma_e4m3_e2m1_bid<0, 1>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][mat]);
                  else if (h == 1 && blk == 0) mma_e4m3_e2m1_bid<0, 2>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][mat]);
                  else mma_e4m3_e2m1_bid<0, 3>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][mat]);
                }
            } else {
              const uint32_t sfb = (s[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
              for (int mi = 0; mi < MT_MAX; ++mi)
                if (mi < mt)
                  mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
            }
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
    }
    cp_async_wait<0>();
    __syncthreads();
    compute(wb, sb, 1);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {
    if (mi >= mt) break;
    const int r0 = mi * 16 + g, r1 = r0 + 8;
    const float w0 = r0 < rows ? srw[r0] : 0.f;
    const float w1 = r1 < rows ? srw[r1] : 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = warp * 16 + h * 8 + 2 * t;
      if (r0 < rows) {
        float v0 = w0 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][0])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][0])));
        float v1 = w0 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][1])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][1])));
        *reinterpret_cast<uint32_t*>(&sH[r0][col]) = pack_bf16x2(v0, v1);
      }
      if (r1 < rows) {
        float v2 = w1 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][2])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][2])));
        float v3 = w1 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][3])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][3])));
        *reinterpret_cast<uint32_t*>(&sH[r1][col]) = pack_bf16x2(v2, v3);
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte_fp8(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// U2: Native Blackwell mxf4nvf4 (e2m1 x e2m1, m16n8k64, ZERO unpack ALU, 2x smaller SMEM, emits BOTH hq4+hs4 directly!)
template <int TILE_ROWS>
__global__ void __launch_bounds__(128) k_up_mxf4(MoeArgs a) {
  constexpr int KU = 4, KC_B = 32 * KU;  // 128 bytes = 256 FP4 values per chunk!
  constexpr int NCH = (kDimP / 2) / KC_B;  // 20 chunks
  constexpr int MT_MAX = TILE_ROWS / 16;
  __shared__ __align__(16) uint8_t sA[2][TILE_ROWS * KC_B];  // 2x smaller than FP8!
  __shared__ __align__(16) uint8_t sS[2][TILE_ROWS * (2 * KU)];
  __shared__ __align__(16) __nv_bfloat16 sH[TILE_ROWS][64 + 8];
  __shared__ int stok[TILE_ROWS];
  __shared__ float srw[TILE_ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy(te.w <= TILE_ROWS ? 1 : 0);
  const uint64_t pol_x = l2_policy(2);
  if (tid < TILE_ROWS) {
    stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
    constexpr int n16_row = KC_B / 16;  // 8
    constexpr int total16 = TILE_ROWS * n16_row;
#pragma unroll
    for (int i = tid; i < total16; i += 128) {
      const int r = i / n16_row, c16 = i % n16_row;
      cp_async16(sA0 + buf * TILE_ROWS * KC_B + r * KC_B + 16 * c16,
                 a.xq4 + (size_t)stok[r] * (kDimP / 2) + c * KC_B + 16 * c16, r < rows, pol_x);
    }
    if (tid < TILE_ROWS)
      cp_async8(sS0 + buf * TILE_ROWS * (2 * KU) + tid * (2 * KU),
                a.xs4 + (size_t)stok[tid] * kKB1P + c * (2 * KU), tid < rows, pol_x);
    cp_async_commit();
  };
  const uint8_t* w1p = a.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;

  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128(w3p + (size_t)(p0 + u) * 512, pol_w);
      s[u][0] = ldg32(s1p + (size_t)(p0 + u) * 32, pol_w);
      s[u][1] = ldg32(s3p + (size_t)(p0 + u) * 32, pol_w);
    }
  };
  float acc[MT_MAX][4][4];
#pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf) {
    const uint8_t* A = &sA[buf][0];
    const uint16_t* S = reinterpret_cast<const uint16_t*>(&sS[buf][0]);  // 2 scale bytes per u!
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      uint32_t af[MT_MAX][4], sfa[MT_MAX];
#pragma unroll
      for (int mi = 0; mi < MT_MAX; ++mi) {
        if (mi >= mt) break;
        const int r = mi * 16 + g;
        // 32 bytes per u: block 0 at +0..+15 (4 bytes/t), block 1 at +16..+31 (4 bytes/t)
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A + r * KC_B + u * 32 + 4 * t);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A + (r + 8) * KC_B + u * 32 + 4 * t);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A + r * KC_B + u * 32 + 16 + 4 * t);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A + (r + 8) * KC_B + u * 32 + 16 + 4 * t);
        af[mi][0] = a0; af[mi][1] = a1; af[mi][2] = a2; af[mi][3] = a3;
        sfa[mi] = (uint32_t)S[(mi * 16 + g + 8 * (lane & 1)) * KU + u];
      }
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
#pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {
          if (mi < mt) {
            mma_mxf4_bid<0, 0>(acc[mi][2 * mat + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w[u][mat].x, w[u][mat].y, sfa[mi], s[u][mat]);
            mma_mxf4_bid<0, 1>(acc[mi][2 * mat + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w[u][mat].z, w[u][mat].w, sfa[mi], s[u][mat]);
          }
        }
      }
    }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
    }
    cp_async_wait<0>();
    __syncthreads();
    compute(wb, sb, 1);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi) {
    if (mi >= mt) break;
    const int r0 = mi * 16 + g, r1 = r0 + 8;
    const float w0 = r0 < rows ? srw[r0] : 0.f;
    const float w1 = r1 < rows ? srw[r1] : 0.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = warp * 16 + h * 8 + 2 * t;
      if (r0 < rows) {
        float v0 = w0 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][0])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][0])));
        float v1 = w0 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][1])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][1])));
        *reinterpret_cast<uint32_t*>(&sH[r0][col]) = pack_bf16x2(v0, v1);
      }
      if (r1 < rows) {
        float v2 = w1 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][2])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][2])));
        float v3 = w1 * swiglu(bf2f(__float2bfloat16_rn(acc[mi][h][3])), bf2f(__float2bfloat16_rn(acc[mi][2 + h][3])));
        *reinterpret_cast<uint32_t*>(&sH[r1][col]) = pack_bf16x2(v2, v3);
      }
    }
  }
  __syncthreads();
  // Quantize SwiGLU directly into MXFP4 (matching Mia's W2 k-perm)!
  for (int u = warp; u < rows * 2; u += 4) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r][32 * jb + lane]);
    const uint32_t ex = act_scale_byte_fp4(warp_max(fabsf(v)));
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t nib = f_to_e2m1(v * inv);
    const uint32_t partner = __shfl_xor_sync(0xffffffffu, nib, 1);
    if ((lane & 1) == 0) {
      a.hq4[(size_t)(base + r) * (kInterP / 2) + (q * 2 + jb) * 16 + (lane >> 1)] =
          (uint8_t)(nib | (partner << 4));
    }
    if (lane == 0) a.hs4[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// ============================================================================
// DOWN KERNELS: D0 (Mia exact kTileRows=64, e2m1x4_expand) vs D1 (kTileRows=16, e2m1x8+bid) vs D2 (mxf4nvf4)
// ============================================================================

template <int TILE_ROWS, bool USE_OPT>
__global__ void __launch_bounds__(128) k_down_fp8xfp4(MoeArgs a) {
  constexpr int KU = 3, LDA = kInterP;
  constexpr int MT_MAX = TILE_ROWS / 16;
  __shared__ __align__(16) uint8_t sA[TILE_ROWS * LDA];
  __shared__ __align__(16) uint8_t sS[TILE_ROWS * kKB2P];
  constexpr int HALF_R = TILE_ROWS < 32 ? TILE_ROWS : 32;
  __shared__ __align__(16) __nv_bfloat16 sO[HALF_R * 136];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.y, ng = blockIdx.x;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy(te.w <= TILE_ROWS ? 1 : 0);
  const uint64_t pol_h = l2_policy(2);
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < TILE_ROWS * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < TILE_ROWS * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        s[u][i] = ldg32(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[MT_MAX][4][4];
#pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        uint32_t af[MT_MAX][4], sfa[MT_MAX];
#pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            uint32_t b0, b1;
            if constexpr (USE_OPT) {
              e2m1x8_expand(word, b0, b1);
#pragma unroll
              for (int mi = 0; mi < MT_MAX; ++mi)
                if (mi < mt) {
                  if (h == 0 && blk == 0) mma_e4m3_e2m1_bid<0, 0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][i]);
                  else if (h == 0 && blk == 1) mma_e4m3_e2m1_bid<0, 1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][i]);
                  else if (h == 1 && blk == 0) mma_e4m3_e2m1_bid<0, 2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][i]);
                  else mma_e4m3_e2m1_bid<0, 3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], s[u][i]);
                }
            } else {
              b0 = e2m1x4_expand(word & 0xFFFFu);
              b1 = e2m1x4_expand(word >> 16);
              const uint32_t sfb = (s[u][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
              for (int mi = 0; mi < MT_MAX; ++mi)
                if (mi < mt)
                  mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
            }
          }
      }
  };

  load_w(wa, sa, 0);
  cp_async_wait<0>();
  __syncthreads();
  load_w(wb, sb, 3);
  compute(wa, sa, 0);
  load_w(wa, sa, 6);
  compute(wb, sb, 3);
  compute(wa, sa, 6);

  // Store BF16 output
  for (int hf = 0; hf < TILE_ROWS / HALF_R; ++hf) {
    if (hf * HALF_R >= rows) break;
    __syncthreads();
#pragma unroll
    for (int mi = hf * (HALF_R / 16); mi < (hf + 1) * (HALF_R / 16); ++mi) {
      if (mi >= mt) break;
      const int r = mi * 16 - hf * HALF_R + g;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = warp * 32 + j * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[r * 136 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(r + 8) * 136 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
    }
    __syncthreads();
    const int n = min(HALF_R, rows - hf * HALF_R);
    for (int i = tid; i < n * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15;
      *reinterpret_cast<uint4*>(a.dout + (size_t)(base + hf * HALF_R + r) * kDimP + ng * 128 + c8 * 8) =
          *reinterpret_cast<const uint4*>(&sO[r * 136 + c8 * 8]);
    }
  }
}

// D2: Native Blackwell mxf4nvf4 Down kernel (e2m1 x e2m1, ZERO unpack ALU, 2x smaller SMEM)
template <int TILE_ROWS>
__global__ void __launch_bounds__(128) k_down_mxf4(MoeArgs a) {
  constexpr int KU = 3, LDA_B = kInterP / 2;  // 288 bytes per row!
  constexpr int MT_MAX = TILE_ROWS / 16;
  __shared__ __align__(16) uint8_t sA[TILE_ROWS * LDA_B];  // 4.6 KB for TILE_ROWS=16!
  __shared__ __align__(16) uint8_t sS[TILE_ROWS * kKB2P];
  constexpr int HALF_R = TILE_ROWS < 32 ? TILE_ROWS : 32;
  __shared__ __align__(16) __nv_bfloat16 sO[HALF_R * 136];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.y, ng = blockIdx.x;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy(te.w <= TILE_ROWS ? 1 : 0);
  const uint64_t pol_h = l2_policy(2);
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < TILE_ROWS * (LDA_B / 16); i += 128) {
    const int r = i / (LDA_B / 16), c16 = i % (LDA_B / 16);
    cp_async16(sA0 + r * LDA_B + 16 * c16,
               a.hq4 + (size_t)(base + (r < rows ? r : 0)) * LDA_B + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < TILE_ROWS * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs4[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        s[u][i] = ldg32(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[MT_MAX][4][4];
#pragma unroll
  for (int mi = 0; mi < MT_MAX; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    const uint16_t* S16 = reinterpret_cast<const uint16_t*>(sS);
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int p = p0 + u;
      uint32_t af[MT_MAX][4], sfa[MT_MAX];
#pragma unroll
      for (int mi = 0; mi < MT_MAX; ++mi) {
        if (mi >= mt) break;
        const int r = mi * 16 + g;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(sA + r * LDA_B + p * 32 + 4 * t);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(sA + (r + 8) * LDA_B + p * 32 + 4 * t);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(sA + r * LDA_B + p * 32 + 16 + 4 * t);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(sA + (r + 8) * LDA_B + p * 32 + 16 + 4 * t);
        sfa[mi] = (uint32_t)S16[(mi * 16 + g + 8 * (lane & 1)) * kP2P + p];
      }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int mi = 0; mi < MT_MAX; ++mi) {
          if (mi < mt) {
            mma_mxf4_bid<0, 0>(acc[mi][2 * i + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w[u][i].x, w[u][i].y, sfa[mi], s[u][i]);
            mma_mxf4_bid<0, 1>(acc[mi][2 * i + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w[u][i].z, w[u][i].w, sfa[mi], s[u][i]);
          }
        }
    }
  };

  load_w(wa, sa, 0);
  cp_async_wait<0>();
  __syncthreads();
  load_w(wb, sb, 3);
  compute(wa, sa, 0);
  load_w(wa, sa, 6);
  compute(wb, sb, 3);
  compute(wa, sa, 6);

  for (int hf = 0; hf < TILE_ROWS / HALF_R; ++hf) {
    if (hf * HALF_R >= rows) break;
    __syncthreads();
#pragma unroll
    for (int mi = hf * (HALF_R / 16); mi < (hf + 1) * (HALF_R / 16); ++mi) {
      if (mi >= mt) break;
      const int r = mi * 16 - hf * HALF_R + g;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = warp * 32 + j * 8 + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[r * 136 + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(r + 8) * 136 + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
    }
    __syncthreads();
    const int n = min(HALF_R, rows - hf * HALF_R);
    for (int i = tid; i < n * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15;
      *reinterpret_cast<uint4*>(a.dout + (size_t)(base + hf * HALF_R + r) * kDimP + ng * 128 + c8 * 8) =
          *reinterpret_cast<const uint4*>(&sO[r * 136 + c8 * 8]);
    }
  }
}

template <class F0, class F1, class F2, class F3>
void time_interleaved4(F0&& f0, F1&& f1, F2&& f2, F3&& f3, int warmup, int iters,
                       float& m0, float& m1, float& m2, float& m3,
                       float& p0, float& p1, float& p2, float& p3) {
  for (int i = 0; i < warmup; ++i) { f0(); f1(); f2(); f3(); }
  CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  std::vector<float> t0(iters), t1(iters), t2(iters), t3(iters);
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
    t0[i] = meas(f0);
    t1[i] = meas(f1);
    t2[i] = meas(f2);
    t3[i] = meas(f3);
  }
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));
  std::sort(t0.begin(), t0.end());
  std::sort(t1.begin(), t1.end());
  std::sort(t2.begin(), t2.end());
  std::sort(t3.begin(), t3.end());
  m0 = t0[iters / 2]; m1 = t1[iters / 2]; m2 = t2[iters / 2]; m3 = t3[iters / 2];
  int qi = std::max(0, iters / 5);
  p0 = t0[qi]; p1 = t1[qi]; p2 = t2[qi]; p3 = t3[qi];
}

void build_tiles(int M, int tile_rows, bool skewed, std::vector<int4>& tiles, std::vector<int>& perm_tok,
                 std::vector<float>& perm_w, int& active_experts) {
  std::mt19937 rng(42 + M);
  const int P = M * kTopK;
  std::vector<std::vector<std::pair<int, float>>> buckets(kE);
  // Build skewed Zipf-like weights across 384 experts (realistic coding MoE routing)
  std::vector<double> probs(kE);
  for (int e = 0; e < kE; ++e) probs[e] = skewed ? 1.0 / std::pow(e + 4.0, 0.85) : 1.0;
  std::discrete_distribution<int> dist(probs.begin(), probs.end());
  for (int m = 0; m < M; ++m) {
    int chosen[kTopK];
    for (int k = 0; k < kTopK; ++k) {
      int e;
      for (;;) {
        e = dist(rng);
        bool dup = false;
        for (int j = 0; j < k; ++j) dup |= (chosen[j] == e);
        if (!dup) break;
      }
      chosen[k] = e;
      buckets[e].push_back({m, 1.0f / kTopK});
    }
  }
  tiles.clear();
  perm_tok.clear();
  perm_w.clear();
  active_experts = 0;
  for (int e = 0; e < kE; ++e) {
    int c = (int)buckets[e].size();
    if (!c) continue;
    active_experts++;
    int base = (int)perm_tok.size();
    for (auto& kv : buckets[e]) {
      perm_tok.push_back(kv.first);
      perm_w.push_back(kv.second);
    }
    for (int j = 0; j < c; j += tile_rows) {
      tiles.push_back(make_int4(e, base + j, std::min(tile_rows, c - j), c));
    }
  }
}

double cosine_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, float& max_abs) {
  double dot = 0, na = 0, nb = 0;
  max_abs = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    float fa = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a[i]));
    float fb = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b[i]));
    dot += (double)fa * fb;
    na += (double)fa * fa;
    nb += (double)fb * fb;
    max_abs = std::max(max_abs, std::fabs(fa - fb));
  }
  return dot / (std::sqrt(na * nb) + 1e-12);
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== GB10 (sm_%d%d, %d SMs) Grouped moe_prefill (C=8: R=20..64,128) mxf8f6f4 vs mxf4nvf4 ===\n",
              prop.major, prop.minor, prop.multiProcessorCount);
  std::printf("Shape: E=%d topK=%d K=%d Inter=%d (W1+W3+W2 = %.1f MB/expert, %.1f GB total)\n\n",
              kE, kTopK, kDimP, kInterP, (double)(2 * kW13P + kW2P) / 1e6, (double)kE * (2 * kW13P + kW2P) / 1e9);

  // Allocate full 384-expert FP4 weight tables (~1.77 GB total — fits easily in 128 GiB GB10!)
  uint8_t *d_w1, *d_s1, *d_w3, *d_s3, *d_w2, *d_s2;
  CK(cudaMalloc(&d_w1, (size_t)kE * kW13P));
  CK(cudaMalloc(&d_s1, (size_t)kE * kS13P));
  CK(cudaMalloc(&d_w3, (size_t)kE * kW13P));
  CK(cudaMalloc(&d_s3, (size_t)kE * kS13P));
  CK(cudaMalloc(&d_w2, (size_t)kE * kW2P));
  CK(cudaMalloc(&d_s2, (size_t)kE * kS2P));

  // Fill with realistic non-trivial random FP4 weights & ue8m0 scales
  {
    std::mt19937 rng(1234);
    std::vector<uint8_t> tmp(std::max(kW13P, kW2P));
    for (auto& v : tmp) v = (uint8_t)(rng() & 0xFFu);
    for (int e = 0; e < kE; ++e) {
      // Shift pattern slightly per expert so experts differ
      size_t off = (size_t)(e * 17) % 1024;
      CK(cudaMemcpy(d_w1 + (size_t)e * kW13P, tmp.data() + off, kW13P - off, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_w3 + (size_t)e * kW13P, tmp.data() + ((off + 31) % 1024), kW13P - ((off + 31) % 1024), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_w2 + (size_t)e * kW2P, tmp.data() + ((off + 63) % 1024), kW2P - ((off + 63) % 1024), cudaMemcpyHostToDevice));
    }
    CK(cudaMemset(d_s1, 122, (size_t)kE * kS13P));
    CK(cudaMemset(d_s3, 122, (size_t)kE * kS13P));
    CK(cudaMemset(d_s2, 122, (size_t)kE * kS2P));
  }

  constexpr int kMaxM = 128;
  constexpr int kMaxP = kMaxM * kTopK;
  uint8_t *d_xq, *d_xs, *d_xq4, *d_xs4, *d_hq, *d_hs, *d_hq4, *d_hs4;
  __nv_bfloat16 *d_dout0, *d_dout1, *d_dout2;
  int4 *d_tiles64, *d_tiles16;
  int *d_nt64, *d_nt16, *d_ptok;
  float* d_pw;
  CK(cudaMalloc(&d_xq, (size_t)kMaxM * kDimP));
  CK(cudaMalloc(&d_xs, (size_t)kMaxM * kKB1P));
  CK(cudaMalloc(&d_xq4, (size_t)kMaxM * (kDimP / 2)));
  CK(cudaMalloc(&d_xs4, (size_t)kMaxM * kKB1P));
  CK(cudaMalloc(&d_hq, (size_t)kMaxP * kInterP));
  CK(cudaMalloc(&d_hs, (size_t)kMaxP * kKB2P));
  CK(cudaMalloc(&d_hq4, (size_t)kMaxP * (kInterP / 2)));
  CK(cudaMalloc(&d_hs4, (size_t)kMaxP * kKB2P));
  CK(cudaMalloc(&d_dout0, (size_t)kMaxP * kDimP * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&d_dout1, (size_t)kMaxP * kDimP * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&d_dout2, (size_t)kMaxP * kDimP * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&d_tiles64, (kE + kMaxP) * sizeof(int4)));
  CK(cudaMalloc(&d_tiles16, (kE + kMaxP) * sizeof(int4)));
  CK(cudaMalloc(&d_nt64, sizeof(int)));
  CK(cudaMalloc(&d_nt16, sizeof(int)));
  CK(cudaMalloc(&d_ptok, kMaxP * sizeof(int)));
  CK(cudaMalloc(&d_pw, kMaxP * sizeof(float)));

  // Gaussian-ish FP8 activations
  {
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> h_xq((size_t)kMaxM * kDimP);
    for (auto& v : h_xq) {
      float x = nd(rng);
      v = (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    }
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_xs, 126, (size_t)kMaxM * kKB1P));
  }

  for (int M : {20, 32, 48, 64, 128}) {
    std::vector<int4> t64, t16;
    std::vector<int> ptok, ptok16;
    std::vector<float> pw, pw16;
    int act_e = 0, act_e16 = 0;
    build_tiles(M, 64, true, t64, ptok, pw, act_e);
    build_tiles(M, 16, true, t16, ptok16, pw16, act_e16);
    int nt64 = (int)t64.size(), nt16 = (int)t16.size();
    const int P = M * kTopK;
    const int maxt64 = kE + P / 64 + 1;

    CK(cudaMemcpy(d_tiles64, t64.data(), t64.size() * sizeof(int4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tiles16, t16.data(), t16.size() * sizeof(int4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nt64, &nt64, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nt16, &nt16, sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ptok, ptok.data(), ptok.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_pw, pw.data(), pw.size() * sizeof(float), cudaMemcpyHostToDevice));

    MoeArgs a64{d_xq, d_xs, d_xq4, d_xs4, d_w1, d_s1, d_w3, d_s3, d_w2, d_s2, d_tiles64, d_nt64, d_ptok, d_pw, d_hq, d_hs, d_hq4, d_hs4, d_dout0};
    MoeArgs a16 = a64;
    a16.tiles = d_tiles16;
    a16.ntiles = d_nt16;
    a16.dout = d_dout1;
    MoeArgs am4 = a16;
    am4.dout = d_dout2;

    // Correctness check first
    k_up_fp8xfp4<64, false><<<dim3(kInterP / 64, maxt64), 128>>>(a64);
    k_down_fp8xfp4<64, false><<<dim3(kDimP / 128, maxt64), 128>>>(a64);
    k_up_fp8xfp4<16, true><<<dim3(kInterP / 64, nt16), 128>>>(a16);
    k_down_fp8xfp4<16, true><<<dim3(kDimP / 128, nt16), 128>>>(a16);
    const int q_warps = M * kKB1P;
    k_fp8_to_mxfp4_perm<<<(q_warps + 7) / 8, 256>>>(d_xq, d_xs, d_xq4, d_xs4, M, kDimP);
    k_up_mxf4<16><<<dim3(kInterP / 64, nt16), 128>>>(am4);
    k_down_mxf4<16><<<dim3(kDimP / 128, nt16), 128>>>(am4);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> h0((size_t)P * kDimP), h1((size_t)P * kDimP), h2((size_t)P * kDimP);
    CK(cudaMemcpy(h0.data(), d_dout0, h0.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h1.data(), d_dout1, h1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), d_dout2, h2.size() * 2, cudaMemcpyDeviceToHost));
    int diff_exact = 0;
    for (size_t i = 0; i < h0.size(); ++i) diff_exact += (h0[i] != h1[i]);
    float max_abs_m4 = 0.f;
    double cos_m4 = cosine_bf16(h0, h2, max_abs_m4);

    // Strictly interleaved A/B benchmarks (immune to background idle-mining pulses!)
    float u0, u1, u1s, u2, pu0, pu1, pu1s, pu2;
    time_interleaved4(
        [&] { k_up_fp8xfp4<64, false><<<dim3(kInterP / 64, maxt64), 128>>>(a64); },
        [&] { k_up_fp8xfp4<16, true><<<dim3(kInterP / 64, nt16), 128>>>(a16); },
        [&] { k_up_fp8xfp4<16, true><<<dim3(kInterP / 64, maxt64), 128>>>(a16); },
        [&] {
          k_fp8_to_mxfp4_perm<<<(q_warps + 7) / 8, 256>>>(d_xq, d_xs, d_xq4, d_xs4, M, kDimP);
          k_up_mxf4<16><<<dim3(kInterP / 64, nt16), 128>>>(am4);
        },
        4, 15, u0, u1, u1s, u2, pu0, pu1, pu1s, pu2);

    float d0, d1, d1s, d2, pd0, pd1, pd1s, pd2;
    time_interleaved4(
        [&] { k_down_fp8xfp4<64, false><<<dim3(kDimP / 128, maxt64), 128>>>(a64); },
        [&] { k_down_fp8xfp4<16, true><<<dim3(kDimP / 128, nt16), 128>>>(a16); },
        [&] { k_down_fp8xfp4<16, true><<<dim3(kDimP / 128, maxt64), 128>>>(a16); },
        [&] { k_down_mxf4<16><<<dim3(kDimP / 128, nt16), 128>>>(am4); },
        4, 15, d0, d1, d1s, d2, pd0, pd1, pd1s, pd2);

    const double w_bytes_total = (double)act_e * (2.0 * (kW13P + kS13P) + (kW2P + kS2P));
    const float t0 = u0 + d0, t1 = u1 + d1, t1s = u1s + d1s, t2 = u2 + d2;
    const float pt0 = pu0 + pd0, pt1 = pu1 + pd1, pt1s = pu1s + pd1s, pt2 = pu2 + pd2;
    std::printf("M=%3d (P=%3d, actE=%3d/%d, tiles64=%d tiles16=%d, W=%.0f MB):\n", M, P, act_e, kE, nt64, nt16, w_bytes_total / 1e6);
    std::printf("  [P0 Mia-64  ] med: up=%7.1f down=%7.1f tot=%7.1f us (%5.1f GB/s) | p20: up=%7.1f down=%7.1f tot=%7.1f us (%5.1f GB/s) 1.000x\n",
                u0, d0, t0, w_bytes_total / (t0 * 1e3), pu0, pd0, pt0, w_bytes_total / (pt0 * 1e3));
    std::printf("  [P1 Opt-16  ] med: up=%7.1f down=%7.1f tot=%7.1f us (%5.3fx)      | p20: up=%7.1f down=%7.1f tot=%7.1f us (%5.3fx) bit_diff=%d\n",
                u1, d1, t1, t0 / t1, pu1, pd1, pt1, pt0 / pt1, diff_exact);
    std::printf("  [P1 StatGrid] med: up=%7.1f down=%7.1f tot=%7.1f us (%5.3fx)      | p20: up=%7.1f down=%7.1f tot=%7.1f us (%5.3fx)\n",
                u1s, d1s, t1s, t0 / t1s, pu1s, pd1s, pt1s, pt0 / pt1s);
    std::printf("  [P2 MXF4-16 ] med: up=%7.1f down=%7.1f tot=%7.1f us (%5.3fx)      | p20: up=%7.1f down=%7.1f tot=%7.1f us (%5.3fx) cos=%.6f max_abs=%.4f\n\n",
                u2, d2, t2, t0 / t2, pu2, pd2, pt2, pt0 / pt2, cos_m4, max_abs_m4);
  }
  return 0;
}
