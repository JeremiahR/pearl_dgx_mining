// GB10 (sm_121a) Silicon A/B Benchmark: Live GPU E8-3bit / E8-2bit + RHT Sparse Indexer
// vs Mia's EXACT MXFP4 index_dense_kernel (attn/indexer.cu) & Exact FP32 Reference.
//
// Evaluates:
//   1. Algebraic correctness of mma_u8s8 + E8 unpack + q_bias vs scalar FP32 dequantized dot
//   2. Exact 32-head ReLU-weighted Top-512 & Top-2048 Block-Pool recall vs FP32 reference
//      at T = 16K, 64K, 128K, 256K, 512K compressed entries (outlier + Gaussian distributions)
//   3. Full end-to-end index_dense & index_dense_blocks wall latency (us) on real GB10 silicon
//      back-to-back for C=1 (R=1, 4, 8) and C=8 multi-session (R=8, 16, 32, 64)

#include "e8_live_indexer.cuh"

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

constexpr int kIdxHeads = 32;
constexpr int kIdxDim = 128;
constexpr int kSelThreads = 1024;
constexpr int kSelPer = 16;
constexpr int kSelChunk = kSelThreads * kSelPer;
constexpr int kDensePos = (kSelThreads / 32) * 16;  // 512 positions per chunk
constexpr int kDenseCand = 10240;
constexpr int kDenseBmax = 2 * kSelChunk;
constexpr int kDenseHist = 32;
constexpr int kDenseRows = 8;
constexpr int kMaxDecodeRows = 16;

// ============================================================================
// Exact dsgb10 attn_common.cuh primitives (for bit-exact Mia MXFP4 baseline!)
// ============================================================================
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ float bfround(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ uint32_t key_from_bf16(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); }
__device__ __forceinline__ uint8_t f_to_ue8m0(float p2) { return (uint8_t)(__float_as_uint(p2) >> 23); }
__device__ __forceinline__ float fast_round_scale(float amax, float inv) {
  uint32_t b = __float_as_uint(__fmul_rn(amax, inv));
  int e = (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);
  return __uint_as_float((uint32_t)(e + 127) << 23);
}
__device__ __forceinline__ float fp4_e8m0_scale(float amax) {
  return fast_round_scale(fmaxf(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
}
__device__ __forceinline__ float pow2_inv(float s) {
  return __uint_as_float(s < INFINITY ? (254u << 23) - __float_as_uint(s) : 0u);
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
  return c | (__float_as_uint(x) >> 31 << 3);
}
__device__ __forceinline__ uint32_t fp4_code_inv(float x, float inv) {
  return f_to_e2m1(fminf(fmaxf(__fmul_rn(x, inv), -6.0f), 6.0f));
}
__device__ __forceinline__ int fp4x128_byte(int cb) {
  int cw = cb >> 2;
  return (((cw & 3) << 2) | (cw >> 2)) * 4 + (cb & 3);
}
__device__ __forceinline__ void rope_pair(float& x0, float& x1, float c, float s, bool inverse) {
  if (inverse) s = -s;
  float r = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
  float i = __fmaf_rn(x1, c, __fmul_rn(x0, s));
  x0 = r;
  x1 = i;
}
__device__ __forceinline__ void mma_fp4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ uint32_t bf16x2_rn_ix(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t relu_mul_bf16x2_ix(uint32_t x, uint32_t w) {
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}

// ============================================================================
// Shared selection & dense infrastructure (verbatim from attn/indexer.cu!)
// ============================================================================
struct SelectArgs {
  const uint16_t* keys;
  int keys_stride;
  int n;
  const int* pos;
  int rows, ratio;
  int unit;
  const int* blocks;
  int nblocks;
  int kmax;
  int* out_pos;
  uint16_t* out_key;
  int out_stride;
};

__device__ __forceinline__ int scan_pos(const SelectArgs& a, int r, int i, int lo) {
  if (a.blocks) {
    int b = a.blocks[(size_t)r * a.nblocks + (i >> 3)];
    return b < 0 ? -1 : b * 8 + (i & 7);
  }
  return lo / a.unit + i;
}

__device__ __forceinline__ uint32_t block_excl_scan(uint32_t v, uint32_t* tmp, uint32_t* total) {
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) tmp[w] = x;
  __syncthreads();
  if (w == 0) {
    uint32_t s = tmp[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      uint32_t y = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += y;
    }
    tmp[32 + lane] = s;
  }
  __syncthreads();
  *total = tmp[63];
  return (w ? tmp[32 + w - 1] : 0) + x - v;
}

template <bool kL2>
__device__ __forceinline__ void load16(const uint16_t* row, int i0, int n, uint32_t (&k)[16]) {
  if (i0 + 16 <= n) {
    const uint4* p = reinterpret_cast<const uint4*>(row + i0);
    uint4 a = kL2 ? __ldcg(p) : p[0], b = kL2 ? __ldcg(p + 1) : p[1];
    const uint32_t wd[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      k[2 * j] = wd[j] & 0xffff;
      k[2 * j + 1] = wd[j] >> 16;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 16; ++j) k[j] = i0 + j < n ? (kL2 ? __ldcg(row + i0 + j) : row[i0 + j]) : 0u;
  }
}

template <bool kL2>
__device__ __forceinline__ void load8(const uint16_t* row, int i0, uint32_t (&k)[8]) {
  const uint4* p = reinterpret_cast<const uint4*>(row + i0);
  uint4 a = kL2 ? __ldcg(p) : p[0];
  const uint32_t wd[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    k[2 * j] = wd[j] & 0xffff;
    k[2 * j + 1] = wd[j] >> 16;
  }
}

__device__ __forceinline__ void threshold_key(const uint32_t* h2, uint32_t bin, uint32_t above, uint32_t K,
                                              uint32_t* info) {
  int tid = threadIdx.x;
  if (tid < 32) {
    uint32_t c = h2[31 - tid], incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      uint32_t y = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += y;
    }
    uint32_t excl = incl - c;
    if (above + excl < K && K <= above + incl) {
      info[2] = (bin << 5) | (31 - tid);
      info[3] = K - (above + excl);
    }
  }
  __syncthreads();
}

template <bool kL2>
__device__ __forceinline__ void select_bins(const SelectArgs& a, int r, int lo, int n, uint32_t top, uint32_t next,
                                            int cap, uint16_t* ckey, uint32_t* cidx, const uint16_t* bmax,
                                            uint16_t* blist) {
  __shared__ uint32_t h2[32];
  __shared__ uint32_t tmp[64];
  __shared__ uint32_t info[5];
  int tid = threadIdx.x;
  const uint16_t* row = a.keys + (size_t)r * a.keys_stride;
  if (tid < 32) h2[tid] = 0;
  uint32_t total, pre = block_excl_scan(top + next, tmp, &total);
  uint32_t K = min((uint32_t)a.kmax, total);
  if (K > 0) {
    if (pre < K && K <= pre + top) {
      info[0] = 2047 - 2 * tid;
      info[1] = pre;
      info[4] = top;
    } else if (pre + top < K && K <= pre + top + next) {
      info[0] = 2046 - 2 * tid;
      info[1] = pre + top;
      info[4] = next;
    }
  }
  __syncthreads();
  int* opos = a.out_pos + (size_t)r * a.out_stride;
  uint16_t* okey = a.out_key + (size_t)r * a.out_stride;
  if (K > 0 && info[1] + info[4] <= (uint32_t)cap) {
    uint32_t bin = info[0], above = info[1], nc = 0;
    auto take = [&](uint32_t k, int i, uint32_t& o) {
      if (k && (k >> 5) >= bin && o < (uint32_t)cap) {
        ckey[o] = (uint16_t)k;
        cidx[o++] = i;
        if ((k >> 5) == bin) atomicAdd(&h2[k & 31], 1u);
      }
    };
    if (bmax) {
      const int nb = (n + 7) / 8;
      uint32_t nl = 0;
      __shared__ uint32_t nlow;
      if (tid == 0) nlow = 0;
      __syncthreads();
      for (int base = 0; base < nb; base += kSelChunk) {
        const int b0 = base + tid * kSelPer;
        uint32_t m[16], sel = 0;
        load16<kL2>(bmax, b0, nb, m);
#pragma unroll
        for (int j = 0; j < 16; ++j) sel |= (uint32_t)(m[j] && (m[j] >> 5) >= bin) << j;
        uint32_t tot, o = nl + block_excl_scan(__popc(sel), tmp, &tot);
        for (uint32_t t = sel; t; t &= t - 1)
          if (o < (uint32_t)cap) {
            const uint32_t blk = b0 + __ffs(t) - 1;
            if (blk < 65536u) atomicAdd(&nlow, 1u);
            blist[o++] = (uint16_t)(blk & 0xFFFFu);
          }
        nl += tot;
      }
      __syncthreads();
      nl = min(nl, (uint32_t)cap);
      for (uint32_t base = 0; base < nl; base += kSelThreads) {
        const uint32_t i = base + tid;
        const int i0 = i < nl ? (int)((blist[i] | (i >= nlow ? 0x10000u : 0u)) * 8) : 0;
        uint32_t k[8] = {}, c = 0;
        if (i < nl) {
          load8<kL2>(row, i0, k);
#pragma unroll
          for (int j = 0; j < 8; ++j) c += k[j] && (k[j] >> 5) >= bin;
        }
        uint32_t tot, o = nc + block_excl_scan(c, tmp, &tot);
        if (i < nl) {
#pragma unroll
          for (int j = 0; j < 8; ++j) take(k[j], i0 + j, o);
        }
        nc += tot;
      }
    } else {
      for (int base = 0; base < n; base += kSelChunk) {
        int i0 = base + tid * kSelPer;
        uint32_t k[16], c = 0;
        load16<kL2>(row, i0, n, k);
#pragma unroll
        for (int j = 0; j < 16; ++j) c += k[j] && (k[j] >> 5) >= bin;
        uint32_t tot, o = nc + block_excl_scan(c, tmp, &tot);
#pragma unroll
        for (int j = 0; j < 16; ++j) take(k[j], i0 + j, o);
        nc += tot;
      }
    }
    __syncthreads();
    threshold_key(h2, bin, above, K, info);
    nc = min(nc, (uint32_t)cap);
    uint32_t theta = info[2], need = info[3], per = (nc + kSelThreads - 1) / kSelThreads;
    uint32_t c0 = min(nc, tid * per), c1 = min(nc, c0 + per), gt = 0, eq = 0;
    for (uint32_t i = c0; i < c1; ++i) {
      gt += ckey[i] > theta;
      eq += ckey[i] == theta;
    }
    uint32_t tot, p = block_excl_scan(gt << 16 | eq, tmp, &tot);
    uint32_t tie = p & 0xffff, o = (p >> 16) + min(tie, need);
    for (uint32_t i = c0; i < c1; ++i) {
      uint32_t k = ckey[i];
      if (k > theta || (k == theta && tie++ < need)) {
        opos[o] = scan_pos(a, r, cidx[i], lo);
        okey[o] = (uint16_t)k;
        ++o;
      }
    }
  } else if (K > 0) {
    uint32_t bin = info[0], above = info[1];
    for (int base = 0; base < n; base += kSelChunk) {
      uint32_t k[16];
      load16<kL2>(row, base + tid * kSelPer, n, k);
#pragma unroll
      for (int j = 0; j < 16; ++j)
        if (k[j] && (k[j] >> 5) == bin) atomicAdd(&h2[k[j] & 31], 1u);
    }
    __syncthreads();
    threshold_key(h2, bin, above, K, info);
    uint32_t theta = info[2], need = info[3], sel_base = 0, tie_base = 0;
    for (int base = 0; base < n; base += kSelChunk) {
      int i0 = base + tid * kSelPer;
      uint32_t k[16];
      load16<kL2>(row, i0, n, k);
      uint32_t gt = 0, eq = 0;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        gt += k[j] > theta;
        eq += k[j] == theta;
      }
      uint32_t tot, p = block_excl_scan(gt << 16 | eq, tmp, &tot);
      uint32_t tie = tie_base + (p & 0xffff);
      uint32_t o = sel_base + (p >> 16) + min(tie, need);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        bool take = k[j] > theta || (k[j] == theta && tie++ < need);
        if (take) {
          opos[o] = scan_pos(a, r, i0 + j, lo);
          okey[o] = (uint16_t)k[j];
          ++o;
        }
      }
      sel_base += tot >> 16;
      tie_base += tot & 0xffff;
    }
  }
  for (int i = K + tid; i < a.kmax; i += kSelThreads) {
    opos[i] = -1;
    okey[i] = 0;
  }
}

__device__ __forceinline__ void hist_add_base(uint32_t* h, uint32_t key) {
  atomicAdd(&h[key >> 6], 1u << ((key >> 1) & 16));
}
__device__ __forceinline__ void hist_flush(uint32_t w, uint32_t* g) {
  if (w & 0xffff) atomicAdd(g, w & 0xffff);
  if (w >> 16) atomicAdd(g + 1, w >> 16);
}
__device__ __forceinline__ uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void select_dense(const SelectArgs& a, int r, uint32_t* gh, int n, int cap, uint16_t* ckey,
                                             uint32_t* cidx, const uint16_t* bmax, uint16_t* blist) {
  int tid = threadIdx.x;
  uint32_t top = __ldcg(gh + 2047 - 2 * tid), next = __ldcg(gh + 2046 - 2 * tid);
  gh[2047 - 2 * tid] = 0;
  gh[2046 - 2 * tid] = 0;
  select_bins<true>(a, r, 0, n, top, next, cap, ckey, cidx, bmax, blist);
}
__device__ __forceinline__ int dense_per(int rows, int chunks, int G) {
  int per = 1;
  while (per < rows && (chunks >= G || (rows + per - 1) / per * ((chunks + 1) / 2) > G)) ++per;
  return per;
}

// ============================================================================
// Common Args for both Baseline MXFP4 and Live E8 index_dense
// ============================================================================
struct BenchDenseArgs {
  const uint16_t* iq_pre;
  const float* wproj;
  const float2* table;
  const int* pos;
  int rows, ratio;
  const uint8_t* k;
  const uint8_t* ksc;
  size_t k_stride, sc_stride;
  const int* slot;
  const int* blocks;
  int nblocks;
  uint16_t* keys;
  int keys_stride;
  uint16_t* bkeys;
  int bkeys_stride;
  SelectArgs top, pool;
  uint32_t* scratch;
  int cap;
};

struct QIn {
  uint2 raw;
  float2 cs[2];
};
__device__ __forceinline__ QIn q_load(const uint16_t* src, int p, const float2* table, int lane) {
  QIn in;
  in.raw = *reinterpret_cast<const uint2*>(src + 4 * lane);
  in.cs[0] = in.cs[1] = make_float2(0.f, 0.f);
  if (lane >= 16) {
    const float2* tb = table + (size_t)p * 32 + 2 * lane - 32;
    in.cs[0] = tb[0];
    in.cs[1] = tb[1];
  }
  return in;
}

// ============================================================================
// BASELINE: Mia's EXACT MXFP4 index_dense_kernel (attn/indexer.cu)
// ============================================================================
struct TileKeysFP4 {
  int p0, p1;
  uint4 k0, k1;
  uint32_t sa;
};
__device__ __forceinline__ TileKeysFP4 load_tile_fp4(const BenchDenseArgs& a, uint32_t e0, const int* blist, int i0,
                                                     int n, int lane) {
  int g = lane >> 2, t = lane & 3;
  TileKeysFP4 k;
  if (blist) {
    int b0 = blist[i0 >> 3], b1 = (i0 >> 3) + 1 < a.nblocks ? blist[(i0 >> 3) + 1] : -1;
    k.p0 = b0 < 0 ? -1 : b0 * 8 + g;
    k.p1 = b1 < 0 ? -1 : b1 * 8 + g;
  } else {
    k.p0 = i0 + g < n ? i0 + g : -1;
    k.p1 = i0 + 8 + g < n ? i0 + 8 + g : -1;
  }
  k.k0 = make_uint4(0, 0, 0, 0);
  k.k1 = k.k0;
  uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
  const uint32_t* ksc32 = reinterpret_cast<const uint32_t*>(a.ksc);
  if (k.p0 >= 0) {
    const uint32_t e = e0 + k.p0;
    k.k0 = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)e * 64) + t);
    s0 = __ldg(ksc32 + e);
  }
  if (k.p1 >= 0) {
    const uint32_t e = e0 + k.p1;
    k.k1 = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)e * 64) + t);
    s1 = __ldg(ksc32 + e);
  }
  k.sa = (t & 1) ? s1 : s0;
  return k;
}

__device__ __forceinline__ void q_prep_fp4(const QIn& in, float wproj, int lane, uint8_t* q_out, uint32_t* sc_out,
                                           float* w_out) {
  const uint2 raw = in.raw;
  float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u), __uint_as_float(raw.y << 16),
                __uint_as_float(raw.y & 0xffff0000u)};
  if (lane >= 16) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float2 cs = in.cs[j];
      rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
      v[2 * j] = bfround(v[2 * j]);
      v[2 * j + 1] = bfround(v[2 * j + 1]);
    }
  }
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  const float s = fp4_e8m0_scale(am), inv = pow2_inv(s);
  uint32_t c[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = fp4_code_inv(v[i], inv);
  *reinterpret_cast<uint16_t*>(q_out + fp4x128_byte(2 * lane)) = (uint16_t)(c[0] | c[1] << 4 | c[2] << 8 | c[3] << 12);
  uint32_t e = f_to_ue8m0(s);
  uint32_t word = __shfl_sync(0xffffffffu, e, 0) | __shfl_sync(0xffffffffu, e, 8) << 8 |
                  __shfl_sync(0xffffffffu, e, 16) << 16 | __shfl_sync(0xffffffffu, e, 24) << 24;
  if (lane == 0) {
    *sc_out = word;
    *w_out = __fmul_rn(wproj, 0x1p-6f);
  }
}

__device__ __forceinline__ void score_tile_row_fp4(const TileKeysFP4& k, const uint8_t (*sq)[64], const uint32_t* ssc,
                                                   const float* sw, int len, int i0, uint16_t* krow, uint16_t* brow,
                                                   int lane, uint32_t* hk, uint32_t* hb) {
  int g = lane >> 2, t = lane & 3;
  float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    int h = nt * 8 + g;
    uint4 qv = *reinterpret_cast<const uint4*>(&sq[h][16 * t]);
    uint32_t qs = ssc[h];
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    mma_fp4(d, k.k0.x, k.k1.x, k.k0.y, k.k1.y, qv.x, qv.y, k.sa & 0xffff, qs & 0xffff);
    mma_fp4(d, k.k0.z, k.k1.z, k.k0.w, k.k1.w, qv.z, qv.w, k.sa >> 16, qs >> 16);
    const float2 ww = *reinterpret_cast<const float2*>(&sw[nt * 8 + 2 * t]);
    const uint32_t wpk = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
    const uint32_t u01 = relu_mul_bf16x2_ix(bf16x2_rn_ix(d[0], d[1]), wpk);
    const uint32_t u23 = relu_mul_bf16x2_ix(bf16x2_rn_ix(d[2], d[3]), wpk);
    acc0 = __fadd_rn(acc0, __uint_as_float(u01 << 16));
    acc0 = __fadd_rn(acc0, __uint_as_float(u01 & 0xffff0000u));
    acc1 = __fadd_rn(acc1, __uint_as_float(u23 << 16));
    acc1 = __fadd_rn(acc1, __uint_as_float(u23 & 0xffff0000u));
  }
  acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 1));
  acc0 = __fadd_rn(acc0, __shfl_xor_sync(0xffffffffu, acc0, 2));
  acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 1));
  acc1 = __fadd_rn(acc1, __shfl_xor_sync(0xffffffffu, acc1, 2));
  uint32_t key0 = (k.p0 >= 0 && k.p0 < len) ? key_from_bf16(f2bf(acc0)) : 0u;
  uint32_t key1 = (k.p1 >= 0 && k.p1 < len) ? key_from_bf16(f2bf(acc1)) : 0u;
  if (t == 0) krow[i0 + g] = (uint16_t)key0;
  if (t == 1) krow[i0 + 8 + g] = (uint16_t)key1;
  if (hk && t < 2 && (t ? key1 : key0)) hist_add_base(hk, t ? key1 : key0);
  if (brow) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      key0 = max(key0, __shfl_xor_sync(0xffffffffu, key0, o));
      key1 = max(key1, __shfl_xor_sync(0xffffffffu, key1, o));
    }
    if (lane == 0) {
      int pin = len > 0 ? (len - 1) >> 3 : -1, b = i0 >> 3;
      uint32_t m0 = b == pin ? 0xFFFF : key0, m1 = b + 1 == pin ? 0xFFFF : key1;
      brow[i0 >> 3] = (uint16_t)m0;
      brow[(i0 >> 3) + 1] = (uint16_t)m1;
      if (hb && m0) hist_add_base(hb, m0);
      if (hb && m1) hist_add_base(hb, m1);
    }
  }
}

constexpr size_t kFp4SmemScore = (size_t)kDenseRows * kIdxHeads * (64 + 8) + 2 * (size_t)kDenseRows * 4096;
constexpr size_t kFp4Smem = kFp4SmemScore > (size_t)kDenseCand * 8 ? kFp4SmemScore : (size_t)kDenseCand * 8;

template <bool kSlots, int kRows>
__global__ void __launch_bounds__(kSelThreads) index_dense_fp4_kernel(BenchDenseArgs a) {
  extern __shared__ __align__(16) uint8_t dsm[];
  __shared__ int slen[kRows], sslot[kRows];
  __shared__ int ticket;
  const int R = a.rows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool pool = a.pool.out_pos != nullptr;
  if (tid < R) {
    slen[tid] = (a.pos[tid] + 1) / a.ratio;
    if (kSlots) sslot[tid] = a.slot[tid];
  }
  __syncthreads();
  auto last_of = [&](int r) {
    if (kSlots)
      while (r + 1 < R && sslot[r + 1] == sslot[r]) ++r;
    else
      r = R - 1;
    return r;
  };
  uint8_t(*sq)[kIdxHeads][64] = reinterpret_cast<uint8_t(*)[kIdxHeads][64]>(dsm);
  uint32_t* ssc = reinterpret_cast<uint32_t*>(dsm + kDenseRows * kIdxHeads * 64);
  float* sw = reinterpret_cast<float*>(ssc + kDenseRows * kIdxHeads);
  uint32_t* hk = reinterpret_cast<uint32_t*>(sw + kDenseRows * kIdxHeads);
  uint32_t* hb = hk + kDenseRows * 1024;
  uint32_t* gk = a.scratch + kDenseHist;
  uint32_t* gb = gk + kRows * 2048;
  const int G = gridDim.x;
  int s0 = 0, s1 = R, n = 0, Gs = G, bl = blockIdx.x;
  if (a.blocks) {
    n = a.nblocks * 8;
  } else if (!kSlots || last_of(0) == R - 1) {
    n = slen[R - 1];
  } else {
    int S = 0, W = 0;
    for (int e, a0 = 0; a0 < R; a0 = e) {
      e = last_of(a0) + 1;
      ++S;
      W += (e - a0) * ((slen[e - 1] + kDensePos - 1) / kDensePos);
    }
    Gs = 0;
    for (int e, a0 = 0, off = 0; a0 < R; a0 = e, off += Gs) {
      e = last_of(a0) + 1;
      n = slen[e - 1];
      Gs = 1 + (W ? (G - S) * ((e - a0) * ((n + kDensePos - 1) / kDensePos)) / W : 0);
      if ((int)blockIdx.x < off + Gs) {
        s0 = a0, s1 = e, bl = blockIdx.x - off;
        break;
      }
      if (e == R) Gs = 0;
    }
  }
  const int nchunks = (n + kDensePos - 1) / kDensePos, Rs = s1 - s0;
  int per = a.blocks || !Gs ? 1 : dense_per(Rs, nchunks, Gs);
  if (kRows > kDenseRows) per = min(per, kDenseRows);
  const int groups = (Rs + per - 1) / per;
  const int stride = max(1, min(nchunks, Gs / groups));
  const int r0 = s0 + bl % groups * per, r1 = min(s1, r0 + per);
  const int q0 = kRows > kDenseRows ? r0 : 0;
  int c = Gs && bl < groups * stride ? bl / groups : nchunks;
  if (c < nchunks && r0 < r1) {
    for (int i = (r0 - q0) * 1024 + tid; i < (r1 - q0) * 1024; i += kSelThreads) {
      hk[i] = 0;
      hb[i] = 0;
    }
    const int* rb = a.blocks ? a.blocks + (size_t)r0 * a.nblocks : nullptr;
    const uint32_t e0 = kSlots ? (uint32_t)sslot[r0] * (uint32_t)(a.k_stride / 64) : 0u;
    TileKeysFP4 cur = load_tile_fp4(a, e0, rb, c * kDensePos + warp * 16, n, lane);
    QIn qi = q_load(a.iq_pre + ((size_t)r0 * kIdxHeads + warp) * kIdxDim, a.pos[r0], a.table, lane);
    float wq = a.wproj[r0 * kIdxHeads + warp];
    for (int r = r0; r < r1; ++r) {
      QIn qn = qi;
      float wn = wq;
      if (r + 1 < r1) {
        qn = q_load(a.iq_pre + ((size_t)(r + 1) * kIdxHeads + warp) * kIdxDim, a.pos[r + 1], a.table, lane);
        wn = a.wproj[(r + 1) * kIdxHeads + warp];
      }
      q_prep_fp4(qi, wq, lane, sq[r - q0][warp], &ssc[(r - q0) * kIdxHeads + warp], &sw[(r - q0) * kIdxHeads + warp]);
      qi = qn;
      wq = wn;
    }
    __syncthreads();
    for (; c < nchunks; c += stride) {
      const int i0 = c * kDensePos + warp * 16;
      TileKeysFP4 nxt = cur;
      if (c + stride < nchunks) nxt = load_tile_fp4(a, e0, rb, i0 + stride * kDensePos, n, lane);
      if (i0 < n)
        for (int r = r0; r < r1; ++r)
          score_tile_row_fp4(cur, sq[r - q0], ssc + (r - q0) * kIdxHeads, sw + (r - q0) * kIdxHeads, slen[r], i0,
                             a.keys + (size_t)r * a.keys_stride,
                             a.bkeys ? a.bkeys + (size_t)r * a.bkeys_stride : nullptr, lane,
                             hk + (r - q0) * 1024, pool ? hb + (r - q0) * 1024 : nullptr);
      cur = nxt;
    }
    __syncthreads();
    for (int r = r0; r < r1; ++r) {
      hist_flush(hk[(r - q0) * 1024 + tid], gk + r * 2048 + 2 * tid);
      if (pool) hist_flush(hb[(r - q0) * 1024 + tid], gb + r * 2048 + 2 * tid);
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) ticket = atomicAdd(a.scratch, 1u);
  __syncthreads();
  const int S = min(G, R), first = ticket - (G - S);
  if (first < 0) return;
  if (tid == 0)
    while (ld_acquire(a.scratch) < (uint32_t)G) __nanosleep(32);
  __syncthreads();
  __threadfence();
  uint16_t* ckey = reinterpret_cast<uint16_t*>(dsm);
  uint32_t* cidx = reinterpret_cast<uint32_t*>(dsm + kDenseCand * 2);
  uint16_t* blist = reinterpret_cast<uint16_t*>(dsm + kDenseCand * 6);
  for (int r = first; r < R; r += S) {
    const int nr = a.blocks ? a.nblocks * 8 : slen[last_of(r)];
    select_dense(a.top, r, gk + r * 2048, nr, a.cap, ckey, cidx,
                 nr > kDenseBmax ? a.bkeys + (size_t)r * a.bkeys_stride : nullptr, blist);
    if (pool) {
      __syncthreads();
      select_dense(a.pool, r, gb + r * 2048, (nr + 7) / 8, a.cap, ckey, cidx, nullptr, nullptr);
    }
    __syncthreads();
  }
  if (tid == 0 && atomicAdd(a.scratch + 1, 1u) == (uint32_t)S - 1) {
    a.scratch[0] = 0;
    a.scratch[1] = 0;
  }
}

// ============================================================================
// NEW: Live GPU E8-3bit / E8-2bit + RHT index_dense_kernel (INT8 MMA!)
//   SMEM layout:
//     Non-pool (7 of 8 layers): kE8GroupRows=8 -> sq (32 KB) + meta (2 KB) + hk (32 KB) = 66 KB
//     Pool (Layer 20):          kE8GroupRows=8 -> sq (32 KB) + meta (2 KB) + hk (32 KB) + hb (32 KB) = 98 KB!
//     (Fits cleanly in GB10's 99.0 KiB = 101,376 B MaxOptinSmem!)
// ============================================================================
template <bool kPool>
constexpr size_t e8_dense_smem() {
  const size_t score_b = (size_t)kDenseRows * kIdxHeads * (128 + 8) +
                         (kPool ? 2 : 1) * (size_t)kDenseRows * 4096;
  const size_t cand_b = (size_t)kDenseCand * 8;
  return score_b > cand_b ? score_b : cand_b;
}

template <pearl_e8_idx::KeyLayout LAYOUT, bool kSlots, int kRows, bool kPool>
__global__ void __launch_bounds__(kSelThreads) index_dense_e8_kernel(BenchDenseArgs a) {
  extern __shared__ __align__(16) uint8_t dsm[];
  __shared__ int slen[kRows], sslot[kRows];
  __shared__ int ticket;
  const int R = a.rows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < R) {
    slen[tid] = (a.pos[tid] + 1) / a.ratio;
    if (kSlots) sslot[tid] = a.slot[tid];
  }
  __syncthreads();
  auto last_of = [&](int r) {
    if (kSlots)
      while (r + 1 < R && sslot[r + 1] == sslot[r]) ++r;
    else
      r = R - 1;
    return r;
  };
  uint4(*sq)[kIdxHeads][8] = reinterpret_cast<uint4(*)[kIdxHeads][8]>(dsm);  // [8][32][8] = 32768 B
  float* sw_eff = reinterpret_cast<float*>(dsm + (size_t)kDenseRows * kIdxHeads * 128);
  int* sq_bias = reinterpret_cast<int*>(sw_eff + kDenseRows * kIdxHeads);
  uint32_t* hk = reinterpret_cast<uint32_t*>(sq_bias + kDenseRows * kIdxHeads);
  uint32_t* hb = kPool ? (hk + kDenseRows * 1024) : nullptr;
  uint32_t* gk = a.scratch + kDenseHist;
  uint32_t* gb = gk + kRows * 2048;

  const int G = gridDim.x;
  int s0 = 0, s1 = R, n = 0, Gs = G, bl = blockIdx.x;
  if (a.blocks) {
    n = a.nblocks * 8;
  } else if (!kSlots || last_of(0) == R - 1) {
    n = slen[R - 1];
  } else {
    int S = 0, W = 0;
    for (int e, a0 = 0; a0 < R; a0 = e) {
      e = last_of(a0) + 1;
      ++S;
      W += (e - a0) * ((slen[e - 1] + kDensePos - 1) / kDensePos);
    }
    Gs = 0;
    for (int e, a0 = 0, off = 0; a0 < R; a0 = e, off += Gs) {
      e = last_of(a0) + 1;
      n = slen[e - 1];
      Gs = 1 + (W ? (G - S) * ((e - a0) * ((n + kDensePos - 1) / kDensePos)) / W : 0);
      if ((int)blockIdx.x < off + Gs) {
        s0 = a0, s1 = e, bl = blockIdx.x - off;
        break;
      }
      if (e == R) Gs = 0;
    }
  }
  const int nchunks = (n + kDensePos - 1) / kDensePos, Rs = s1 - s0;
  int per = a.blocks || !Gs ? 1 : dense_per(Rs, nchunks, Gs);
  if (kRows > kDenseRows) per = min(per, kDenseRows);
  const int groups = (Rs + per - 1) / per;
  const int stride = max(1, min(nchunks, Gs / groups));
  const int r0 = s0 + bl % groups * per, r1 = min(s1, r0 + per);
  const int q0 = kRows > kDenseRows ? r0 : 0;
  int c = Gs && bl < groups * stride ? bl / groups : nchunks;
  if (c < nchunks && r0 < r1) {
    for (int i = (r0 - q0) * 1024 + tid; i < (r1 - q0) * 1024; i += kSelThreads) {
      hk[i] = 0;
      if constexpr (kPool) hb[i] = 0;
    }
    const int* rb = a.blocks ? a.blocks + (size_t)r0 * a.nblocks : nullptr;
    const uint8_t* kb = a.k + (kSlots ? (size_t)sslot[r0] * a.k_stride : 0ull);
    const uint8_t* scb = a.ksc + (kSlots ? (size_t)sslot[r0] * a.sc_stride : 0ull);

    auto cur = pearl_e8_idx::load_tile_e8<LAYOUT>(kb, scb, rb, a.nblocks, c * kDensePos + warp * 16, n, 0, lane);
    QIn qi = q_load(a.iq_pre + ((size_t)r0 * kIdxHeads + warp) * kIdxDim, a.pos[r0], a.table, lane);
    float wq = a.wproj[r0 * kIdxHeads + warp];
    for (int r = r0; r < r1; ++r) {
      QIn qn = qi;
      float wn = wq;
      if (r + 1 < r1) {
        qn = q_load(a.iq_pre + ((size_t)(r + 1) * kIdxHeads + warp) * kIdxDim, a.pos[r + 1], a.table, lane);
        wn = a.wproj[(r + 1) * kIdxHeads + warp];
      }
      const uint2 raw = qi.raw;
      float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                    __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u)};
      if (lane >= 16) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float2 cs = qi.cs[j];
          rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
          v[2 * j] = bfround(v[2 * j]);
          v[2 * j + 1] = bfround(v[2 * j + 1]);
        }
      }
      pearl_e8_idx::warp_prep_query_s8<pearl_e8_idx::layout_is_3bit<LAYOUT>()>(
          v, wq, warp, lane, sq[r - q0][warp], &sw_eff[(r - q0) * kIdxHeads + warp],
          &sq_bias[(r - q0) * kIdxHeads + warp]);
      qi = qn;
      wq = wn;
    }
    __syncthreads();
    for (; c < nchunks; c += stride) {
      const int i0 = c * kDensePos + warp * 16;
      const pearl_e8_idx::UnpackedTileU8 u = pearl_e8_idx::unpack_tile_u8<LAYOUT>(cur);
      const int p0 = cur.p0, p1 = cur.p1;
      const uint32_t sc01 = cur.sc01;
      if (c + stride < nchunks)
        cur = pearl_e8_idx::load_tile_e8<LAYOUT>(kb, scb, rb, a.nblocks, i0 + stride * kDensePos, n, 0, lane);
      if (i0 < n) {
        for (int r = r0; r < r1; ++r) {
          pearl_e8_idx::score_tile_row_e8(u, p0, p1, sc01, sq[r - q0],
                                          sw_eff + (r - q0) * kIdxHeads, sq_bias + (r - q0) * kIdxHeads, slen[r], i0, 0,
                                          a.keys + (size_t)r * a.keys_stride,
                                          a.bkeys ? a.bkeys + (size_t)r * a.bkeys_stride : nullptr, lane,
                                          hk + (r - q0) * 1024, kPool ? (hb + (r - q0) * 1024) : nullptr);
        }
      }
    }
    __syncthreads();
    for (int r = r0; r < r1; ++r) {
      hist_flush(hk[(r - q0) * 1024 + tid], gk + r * 2048 + 2 * tid);
      if constexpr (kPool) hist_flush(hb[(r - q0) * 1024 + tid], gb + r * 2048 + 2 * tid);
    }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) ticket = atomicAdd(a.scratch, 1u);
  __syncthreads();
  const int S = min(G, R), first = ticket - (G - S);
  if (first < 0) return;
  if (tid == 0)
    while (ld_acquire(a.scratch) < (uint32_t)G) __nanosleep(32);
  __syncthreads();
  __threadfence();
  uint16_t* ckey = reinterpret_cast<uint16_t*>(dsm);
  uint32_t* cidx = reinterpret_cast<uint32_t*>(dsm + kDenseCand * 2);
  uint16_t* blist = reinterpret_cast<uint16_t*>(dsm + kDenseCand * 6);
  for (int r = first; r < R; r += S) {
    const int nr = a.blocks ? a.nblocks * 8 : slen[last_of(r)];
    select_dense(a.top, r, gk + r * 2048, nr, a.cap, ckey, cidx,
                 nr > kDenseBmax ? a.bkeys + (size_t)r * a.bkeys_stride : nullptr, blist);
    if constexpr (kPool) {
      __syncthreads();
      select_dense(a.pool, r, gb + r * 2048, (nr + 7) / 8, a.cap, ckey, cidx, nullptr, nullptr);
    }
    __syncthreads();
  }
  if (tid == 0 && atomicAdd(a.scratch + 1, 1u) == (uint32_t)S - 1) {
    a.scratch[0] = 0;
    a.scratch[1] = 0;
  }
}

// ============================================================================
// Encoders & Exact FP32 32-head ReLU Reference Scorer
// ============================================================================
__global__ void k_encode_fp4_mia(const uint16_t* __restrict__ k_bf16, uint8_t* __restrict__ ik_k,
                                 uint8_t* __restrict__ ik_sc, int num_keys) {
  const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (e >= num_keys) return;
  const int lane = threadIdx.x & 31;
  const uint2 raw = *reinterpret_cast<const uint2*>(k_bf16 + (size_t)e * kIdxDim + 4 * lane);
  float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u)};
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
  const float s = fp4_e8m0_scale(am), inv = pow2_inv(s);
  uint32_t c0 = fp4_code_inv(v[0], inv), c1 = fp4_code_inv(v[1], inv);
  uint32_t c2 = fp4_code_inv(v[2], inv), c3 = fp4_code_inv(v[3], inv);
  *reinterpret_cast<uint16_t*>(ik_k + (size_t)e * 64 + fp4x128_byte(2 * lane)) =
      (uint16_t)(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
  if ((lane & 7) == 0) ik_sc[(size_t)e * 4 + (lane >> 3)] = f_to_ue8m0(s);
}

template <pearl_e8_idx::KeyLayout LAYOUT>
__global__ void k_encode_e8_soa(const uint16_t* __restrict__ k_bf16, uint8_t* __restrict__ ik_k,
                                uint8_t* __restrict__ ik_sc, int num_keys) {
  const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (e >= num_keys) return;
  const int lane = threadIdx.x & 31;
  const uint2 raw = *reinterpret_cast<const uint2*>(k_bf16 + (size_t)e * kIdxDim + 4 * lane);
  float v[4] = {__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u)};
  pearl_e8_idx::warp_encode_key_soa<LAYOUT>(v, lane, e, ik_k, ik_sc);
}

// Exact FP32 reference: score[r][p] = sum_{h=0..31} (wproj[r,h] * 2^-6) * ReLU(q[r,h] . k[p])
// Note: for recall test, we pass identity RoPE (cos=1, sin=0) so q and k are already in post-RoPE space.
__global__ void k_score_exact_fp32_32h(const uint16_t* __restrict__ q_bf16, const float* __restrict__ wproj,
                                       const uint16_t* __restrict__ k_bf16, float* __restrict__ out_scores,
                                       int num_keys) {
  __shared__ float sQ[kIdxHeads][kIdxDim];
  __shared__ float sW[kIdxHeads];
  for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += blockDim.x) sQ[0][i] = bf2f(q_bf16[i]);
  if (threadIdx.x < kIdxHeads) sW[threadIdx.x] = wproj[threadIdx.x] * 0x1p-6f;
  __syncthreads();
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= num_keys) return;
  float kv[kIdxDim];
  const uint16_t* kp = k_bf16 + (size_t)p * kIdxDim;
  for (int c = 0; c < kIdxDim; ++c) kv[c] = bf2f(kp[c]);
  float total = 0.0f;
  for (int h = 0; h < kIdxHeads; ++h) {
    float dot = 0.0f;
    for (int c = 0; c < kIdxDim; ++c) dot = fmaf(sQ[h][c], kv[c], dot);
    total = fmaf(fmaxf(dot, 0.0f), sW[h], total);
  }
  out_scores[p] = total;
}

double compute_topk_recall_ids(const std::vector<float>& ref, const std::vector<int>& approx_ids, int k_ref) {
  const int n = (int)ref.size();
  std::vector<int> ir(n);
  for (int i = 0; i < n; ++i) ir[i] = i;
  std::nth_element(ir.begin(), ir.begin() + k_ref, ir.end(), [&](int a, int b) { return ref[a] > ref[b]; });
  std::vector<uint8_t> mark(n, 0);
  for (int i = 0; i < k_ref; ++i) mark[ir[i]] = 1;
  int hit = 0;
  for (int id : approx_ids)
    if (id >= 0 && id < n) hit += mark[id];
  return 100.0 * double(hit) / double(k_ref);
}

double compute_pool_recall_ids(const std::vector<float>& ref, const std::vector<int>& approx_blks, int k_blks) {
  const int nb = (int)ref.size() / 8;
  std::vector<float> bmax(nb, -1e30f);
  for (int b = 0; b < nb; ++b) {
    float m = ref[b * 8];
    for (int j = 1; j < 8; ++j) m = std::max(m, ref[b * 8 + j]);
    bmax[b] = m;
  }
  bmax[nb - 1] = 1e30f;  // pinned newest block!
  return compute_topk_recall_ids(bmax, approx_blks, std::min(k_blks, nb));
}

__global__ void k_flush_l2(uint4* __restrict__ buf, size_t n4, uint32_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    buf[i] = make_uint4(seed + (uint32_t)i, seed ^ 0x55AA55AAu, (uint32_t)(i >> 1), seed);
  }
}

}  // namespace

int main() {
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  std::printf("=== GB10 Live GPU E8-3bit/2bit + RHT Indexer vs Mia MXFP4 (SMs=%d) ===\n", sms);
  std::printf("SMEM: FP4=%zu B | E8(no-pool)=%zu B | E8(pool)=%zu B\n\n",
              kFp4Smem, e8_dense_smem<false>(), e8_dense_smem<true>());

  auto set_smem = [](auto fn, size_t sz) {
    CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sz));
  };
  set_smem(index_dense_fp4_kernel<false, kDenseRows>, kFp4Smem);
  set_smem(index_dense_fp4_kernel<true, kDenseRows>, kFp4Smem);
  set_smem(index_dense_fp4_kernel<false, kMaxDecodeRows>, kFp4Smem);
  set_smem(index_dense_fp4_kernel<true, kMaxDecodeRows>, kFp4Smem);

  auto set_e8_smem = [&](auto tag) {
    constexpr pearl_e8_idx::KeyLayout L = decltype(tag)::value;
    set_smem(index_dense_e8_kernel<L, false, kDenseRows, false>, e8_dense_smem<false>());
    set_smem(index_dense_e8_kernel<L, true, kDenseRows, false>, e8_dense_smem<false>());
    set_smem(index_dense_e8_kernel<L, false, kMaxDecodeRows, false>, e8_dense_smem<false>());
    set_smem(index_dense_e8_kernel<L, true, kMaxDecodeRows, false>, e8_dense_smem<false>());
    set_smem(index_dense_e8_kernel<L, false, kDenseRows, true>, e8_dense_smem<true>());
    set_smem(index_dense_e8_kernel<L, true, kDenseRows, true>, e8_dense_smem<true>());
    set_smem(index_dense_e8_kernel<L, false, kMaxDecodeRows, true>, e8_dense_smem<true>());
    set_smem(index_dense_e8_kernel<L, true, kMaxDecodeRows, true>, e8_dense_smem<true>());
  };
  set_e8_smem(std::integral_constant<pearl_e8_idx::KeyLayout, pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked>{});
  set_e8_smem(std::integral_constant<pearl_e8_idx::KeyLayout, pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked>{});
  set_e8_smem(std::integral_constant<pearl_e8_idx::KeyLayout, pearl_e8_idx::KeyLayout::kE8_3Bit_Tiled512>{});

  constexpr int T_MAX = 524288;  // 512K entries (= 1M ctx @ ratio=2, 512K @ ratio=1)
  constexpr int R_MAX = 64;
  constexpr int kTopk = 512;
  constexpr int kPool = 2048;
  constexpr int kKeysStride = T_MAX;
  constexpr int kBkeysStride = T_MAX / 8;

  // Allocate device memory
  uint16_t *d_k_bf16 = nullptr, *d_iq = nullptr;
  uint8_t *d_fp4_k = nullptr, *d_fp4_sc = nullptr;
  uint8_t *d_e3_k = nullptr, *d_e3_sc = nullptr;
  uint8_t *d_e3t_k = nullptr, *d_e3t_sc = nullptr;
  uint8_t *d_e2_k = nullptr, *d_e2_sc = nullptr;
  float *d_wproj = nullptr, *d_ref = nullptr;
  float2* d_rope = nullptr;
  int *d_pos = nullptr, *d_slot = nullptr, *d_blocks = nullptr;
  int *d_out_pos = nullptr, *d_pool_pos = nullptr;
  uint16_t *d_keys = nullptr, *d_bkeys = nullptr, *d_out_key = nullptr, *d_pool_key = nullptr;
  uint32_t* d_scratch = nullptr;

  CK(cudaMalloc(&d_k_bf16, (size_t)T_MAX * kIdxDim * 2));
  CK(cudaMalloc(&d_iq, (size_t)R_MAX * kIdxHeads * kIdxDim * 2));
  CK(cudaMalloc(&d_wproj, (size_t)R_MAX * kIdxHeads * 4));
  CK(cudaMalloc(&d_ref, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_rope, (size_t)(T_MAX + 64) * 32 * sizeof(float2)));
  CK(cudaMalloc(&d_fp4_k, (size_t)T_MAX * 64));
  CK(cudaMalloc(&d_fp4_sc, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_e3_k, (size_t)T_MAX * 64));
  CK(cudaMalloc(&d_e3_sc, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_e3t_k, (size_t)T_MAX * 64));
  CK(cudaMalloc(&d_e3t_sc, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_e2_k, (size_t)T_MAX * 64));
  CK(cudaMalloc(&d_e2_sc, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_pos, R_MAX * 4));
  CK(cudaMalloc(&d_slot, R_MAX * 4));
  CK(cudaMalloc(&d_blocks, (size_t)R_MAX * kPool * 4));
  CK(cudaMalloc(&d_keys, (size_t)kMaxDecodeRows * kKeysStride * 2));
  CK(cudaMalloc(&d_bkeys, (size_t)kMaxDecodeRows * kBkeysStride * 2));
  CK(cudaMalloc(&d_out_pos, (size_t)R_MAX * kTopk * 4));
  CK(cudaMalloc(&d_out_key, (size_t)R_MAX * kTopk * 2));
  CK(cudaMalloc(&d_pool_pos, (size_t)R_MAX * kPool * 4));
  CK(cudaMalloc(&d_pool_key, (size_t)R_MAX * kPool * 2));
  CK(cudaMalloc(&d_scratch, (kDenseHist + 2 * kMaxDecodeRows * 2048) * 4));
  CK(cudaMemset(d_scratch, 0, (kDenseHist + 2 * kMaxDecodeRows * 2048) * 4));

  // Identity RoPE table (cos=1, sin=0) so exact FP32 reference matches post-RoPE directly
  std::vector<float2> h_rope((size_t)(T_MAX + 64) * 32, make_float2(1.0f, 0.0f));
  CK(cudaMemcpy(d_rope, h_rope.data(), h_rope.size() * sizeof(float2), cudaMemcpyHostToDevice));

  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> wdist(0.2f, 2.5f);

  // ===========================================================================
  // PART 1: EXACT 32-Head ReLU-Weighted Top-512 & Top-2048 Pool Recall
  // ===========================================================================
  for (int dist_mode = 0; dist_mode < 2; ++dist_mode) {
    const bool outliers = (dist_mode == 0);
    std::printf("--- Part 1%c: Exact 32-Head ReLU-Weighted Recall (%s) ---\n",
                outliers ? 'A' : 'B',
                outliers ? "Realistic DeepSeek 6x Outlier Channels + Needles" : "Isotropic Gaussian + Needles");

    constexpr int N_Q = 4;
    std::vector<uint16_t> h_iq((size_t)N_Q * kIdxHeads * kIdxDim);
    std::vector<float> h_w((size_t)N_Q * kIdxHeads);
    std::vector<float> q_ref_f((size_t)N_Q * kIdxHeads * kIdxDim);

    for (int r = 0; r < N_Q; ++r) {
      for (int h = 0; h < kIdxHeads; ++h) {
        h_w[r * kIdxHeads + h] = wdist(rng);
        for (int c = 0; c < kIdxDim; ++c) {
          float v = norm(rng) * (outliers && (c % 16 == 0) ? 4.5f : 1.0f);
          uint16_t bf = __bfloat16_as_ushort(__float2bfloat16_rn(v));
          h_iq[((size_t)r * kIdxHeads + h) * kIdxDim + c] = bf;
          q_ref_f[((size_t)r * kIdxHeads + h) * kIdxDim + c] = __bfloat162float(__ushort_as_bfloat16(bf));
        }
      }
    }

    std::vector<uint16_t> h_k((size_t)T_MAX * kIdxDim);
    for (int i = 0; i < T_MAX; ++i) {
      const int needle_r = (i % 512 == 13) ? ((i / 512) % N_Q) : -1;
      const int needle_h = (i / 512) % kIdxHeads;
      for (int c = 0; c < kIdxDim; ++c) {
        float v = norm(rng) * (outliers && (c % 16 == 0) ? 6.0f : 1.0f);
        if (needle_r >= 0) {
          // Sparse multi-head signal aligned with 4 active query heads
          for (int dh = 0; dh < 4; ++dh) {
            int hh = (needle_h + dh) % kIdxHeads;
            v += 0.16f * q_ref_f[((size_t)needle_r * kIdxHeads + hh) * kIdxDim + c];
          }
        }
        h_k[(size_t)i * kIdxDim + c] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
      }
    }

    CK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wproj, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_k_bf16, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));

    k_encode_fp4_mia<<<(T_MAX + 7) / 8, 256>>>(d_k_bf16, d_fp4_k, d_fp4_sc, T_MAX);
    k_encode_e8_soa<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked><<<(T_MAX + 7) / 8, 256>>>(d_k_bf16, d_e3_k, d_e3_sc, T_MAX);
    k_encode_e8_soa<pearl_e8_idx::KeyLayout::kE8_3Bit_Tiled512><<<(T_MAX + 7) / 8, 256>>>(d_k_bf16, d_e3t_k, d_e3t_sc, T_MAX);
    k_encode_e8_soa<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked><<<(T_MAX + 7) / 8, 256>>>(d_k_bf16, d_e2_k, d_e2_sc, T_MAX);
    CK(cudaDeviceSynchronize());

    std::printf("  %-7s | %-18s | %-18s | %-18s\n", "Entries", "MXFP4 (68B)", "E8-3bit (50B)", "E8-2bit (34B)");
    std::printf("          | Top512   Pool2048  | Top512   Pool2048  | Top512   Pool2048\n");
    std::printf("  --------|--------------------|--------------------|-------------------\n");

    for (int T : {16384, 65536, 131072, 262144, 524288}) {
      std::vector<int> h_pos(N_Q, T - 1);
      CK(cudaMemcpy(d_pos, h_pos.data(), N_Q * 4, cudaMemcpyHostToDevice));

      auto make_args = [&](uint8_t* kk, uint8_t* ks) {
        BenchDenseArgs a{};
        a.iq_pre = d_iq;
        a.wproj = d_wproj;
        a.table = d_rope;
        a.pos = d_pos;
        a.rows = N_Q;
        a.ratio = 1;
        a.k = kk;
        a.ksc = ks;
        a.keys = d_keys;
        a.keys_stride = kKeysStride;
        a.bkeys = d_bkeys;
        a.bkeys_stride = kBkeysStride;
        a.top = SelectArgs{d_keys, kKeysStride, -1, d_pos, N_Q, 1, 1, nullptr, 0, kTopk, d_out_pos, d_out_key, kTopk};
        a.pool = SelectArgs{d_bkeys, kBkeysStride, -1, d_pos, N_Q, 1, 8, nullptr, 0, kPool, d_pool_pos, d_pool_key, kPool};
        a.scratch = d_scratch;
        a.cap = kDenseCand;
        return a;
      };

      // Compute exact FP32 reference scores for all N_Q rows
      std::vector<std::vector<float>> refs(N_Q, std::vector<float>(T));
      for (int r = 0; r < N_Q; ++r) {
        k_score_exact_fp32_32h<<<(T + 255) / 256, 256>>>(d_iq + (size_t)r * kIdxHeads * kIdxDim,
                                                         d_wproj + r * kIdxHeads, d_k_bf16, d_ref, T);
        CK(cudaMemcpy(refs[r].data(), d_ref, (size_t)T * 4, cudaMemcpyDeviceToHost));
      }

      auto eval = [&](auto launch_fn, double& r_top, double& r_pool) {
        launch_fn();
        CK(cudaDeviceSynchronize());
        std::vector<int> hp(N_Q * kTopk), hb(N_Q * kPool);
        CK(cudaMemcpy(hp.data(), d_out_pos, hp.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), d_pool_pos, hb.size() * 4, cudaMemcpyDeviceToHost));
        r_top = r_pool = 0.0;
        for (int r = 0; r < N_Q; ++r) {
          std::vector<int> tp(hp.begin() + r * kTopk, hp.begin() + (r + 1) * kTopk);
          std::vector<int> bp(hb.begin() + r * kPool, hb.begin() + (r + 1) * kPool);
          r_top += compute_topk_recall_ids(refs[r], tp, kTopk);
          r_pool += compute_pool_recall_ids(refs[r], bp, kPool);
        }
        r_top /= N_Q;
        r_pool /= N_Q;
      };

      double fp4_t, fp4_p, e3_t, e3_p, e2_t, e2_p;
      eval([&] { index_dense_fp4_kernel<false, kDenseRows><<<sms, kSelThreads, kFp4Smem>>>(make_args(d_fp4_k, d_fp4_sc)); }, fp4_t, fp4_p);
      eval([&] { index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, false, kDenseRows, true><<<sms, kSelThreads, e8_dense_smem<true>()>>>(make_args(d_e3_k, d_e3_sc)); }, e3_t, e3_p);
      eval([&] { index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, false, kDenseRows, true><<<sms, kSelThreads, e8_dense_smem<true>()>>>(make_args(d_e2_k, d_e2_sc)); }, e2_t, e2_p);

      std::printf("  %5dK  | %6.2f%%   %6.2f%%  | %6.2f%%   %6.2f%%  | %6.2f%%   %6.2f%%\n",
                  T / 1024, fp4_t, fp4_p, e3_t, e3_p, e2_t, e2_p);
    }
    std::printf("\n");
  }

  // ===========================================================================
  // PART 2: GB10 End-to-End Wall Latency A/B (L2-COLD = Real 40-Layer Inference!)
  // ===========================================================================
  constexpr size_t kFlushBytes = 48ull << 20;  // 48 MiB > 2x GB10 24 MiB L2!
  uint4* d_flush = nullptr;
  CK(cudaMalloc(&d_flush, kFlushBytes));

  cudaEvent_t ev0, ev1;
  CK(cudaEventCreate(&ev0));
  CK(cudaEventCreate(&ev1));
  auto bench_cold_us = [&](auto fn, int iters = 15) -> float {
    fn();
    CK(cudaDeviceSynchronize());
    double total_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
      k_flush_l2<<<96, 256>>>(d_flush, kFlushBytes / 16, (uint32_t)i);
      CK(cudaEventRecord(ev0));
      fn();
      CK(cudaEventRecord(ev1));
      CK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, ev0, ev1));
      total_ms += ms;
    }
    return float((total_ms / iters) * 1000.0);
  };
  auto bench_us = bench_cold_us;

  // Fill realistic R_MAX queries
  {
    std::vector<uint16_t> h_iq((size_t)R_MAX * kIdxHeads * kIdxDim, 0x3F80u);
    std::vector<float> h_w((size_t)R_MAX * kIdxHeads, 1.0f);
    CK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wproj, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
  }

  std::printf("--- Part 2A: C=1 Single-Session Dense Indexer Wall Latency (us, no-pool L2/L8/L14) ---\n");
  std::printf("  %-12s | %9s | %9s (%5s) | %9s (%5s) | %9s (%5s)\n",
              "Config", "MXFP4 68B", "E8-3b 50B", "Ratio", "E8-3b T512", "Ratio", "E8-2b 34B", "Ratio");
  std::printf("  -------------|-----------|-------------------|-------------------|------------------\n");

  for (int T : {16384, 65536, 131072, 262144, 524288}) {
    for (int R : {1, 4, 8}) {
      std::vector<int> h_pos(R);
      for (int r = 0; r < R; ++r) h_pos[r] = T - R + r;
      CK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));

      auto make_args = [&](uint8_t* kk, uint8_t* ks) {
        BenchDenseArgs a{};
        a.iq_pre = d_iq;
        a.wproj = d_wproj;
        a.table = d_rope;
        a.pos = d_pos;
        a.rows = R;
        a.ratio = 1;
        a.k = kk;
        a.ksc = ks;
        a.keys = d_keys;
        a.keys_stride = kKeysStride;
        a.bkeys = d_bkeys;
        a.bkeys_stride = kBkeysStride;
        a.top = SelectArgs{d_keys, kKeysStride, -1, d_pos, R, 1, 1, nullptr, 0, kTopk, d_out_pos, d_out_key, kTopk};
        a.pool = SelectArgs{};
        a.scratch = d_scratch;
        a.cap = kDenseCand;
        return a;
      };

      float u_fp4 = bench_us([&] { index_dense_fp4_kernel<false, kDenseRows><<<sms, kSelThreads, kFp4Smem>>>(make_args(d_fp4_k, d_fp4_sc)); });
      float u_e3  = bench_us([&] { index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, false, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_args(d_e3_k, d_e3_sc)); });
      float u_e3t = bench_us([&] { index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_Tiled512, false, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_args(d_e3t_k, d_e3t_sc)); });
      float u_e2  = bench_us([&] { index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, false, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_args(d_e2_k, d_e2_sc)); });

      char cfg[32];
      std::snprintf(cfg, sizeof(cfg), "T=%3dK R=%d", T / 1024, R);
      std::printf("  %-12s | %7.1f us | %7.1f us (%4.2fx) | %7.1f us (%4.2fx) | %7.1f us (%4.2fx)\n",
                  cfg, u_fp4, u_e3, u_fp4 / u_e3, u_e3t, u_fp4 / u_e3t, u_e2, u_fp4 / u_e2);
    }
  }

  // Part 2B: C=8 Multi-Session Batched Decode (8 independent sessions, each at T_sess = 64K entries!)
  // Total distinct key entries scanned = 8 * 64K = 512K (fits in T_MAX=512K with k_stride = 64K * 64!)
  std::printf("\n--- Part 2B: C=8 Multi-Session Batched Decode (8 sessions x 64K entries = 512K total!) ---\n");
  std::printf("  %-16s | %9s | %9s (%5s) | %9s (%5s) | %9s (%5s)\n",
              "Config", "MXFP4 68B", "E8-3b 50B", "Ratio", "E8-3b T512", "Ratio", "E8-2b 34B", "Ratio");
  std::printf("  -----------------|-----------|-------------------|-------------------|------------------\n");

  constexpr int kSessT = 65536;
  for (int r_per_sess : {1, 2, 4, 8}) {
    const int R = 8 * r_per_sess;  // 8, 16, 32, 64!
    std::vector<int> h_pos(R), h_slot(R);
    for (int s = 0; s < 8; ++s) {
      for (int j = 0; j < r_per_sess; ++j) {
        h_pos[s * r_per_sess + j] = kSessT - r_per_sess + j;
        h_slot[s * r_per_sess + j] = s;
      }
    }
    CK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot, h_slot.data(), R * 4, cudaMemcpyHostToDevice));

    // Mirror model.cu: loop r0 += 16 (kMaxDecodeRows)
    auto run_batched = [&](auto launch_chunk) {
      for (int r0 = 0; r0 < R; r0 += kMaxDecodeRows) {
        int m = std::min(kMaxDecodeRows, R - r0);
        launch_chunk(r0, m);
      }
    };
    auto make_chunk = [&](uint8_t* kk, uint8_t* ks, int r0, int m) {
      BenchDenseArgs a{};
      a.iq_pre = d_iq + (size_t)r0 * kIdxHeads * kIdxDim;
      a.wproj = d_wproj + (size_t)r0 * kIdxHeads;
      a.table = d_rope;
      a.pos = d_pos + r0;
      a.rows = m;
      a.ratio = 1;
      a.k = kk;
      a.ksc = ks;
      a.k_stride = (size_t)kSessT * 64;
      a.sc_stride = (size_t)kSessT * 4;
      a.slot = d_slot + r0;
      a.keys = d_keys;
      a.keys_stride = kSessT;
      a.bkeys = d_bkeys;
      a.bkeys_stride = kSessT / 8;
      a.top = SelectArgs{d_keys, kSessT, -1, d_pos + r0, m, 1, 1, nullptr, 0, kTopk, d_out_pos + (size_t)r0 * kTopk, d_out_key + (size_t)r0 * kTopk, kTopk};
      a.pool = SelectArgs{};
      a.scratch = d_scratch;
      a.cap = kDenseCand;
      return a;
    };

    float u_fp4 = bench_us([&] {
      run_batched([&](int r0, int m) {
        if (m <= kDenseRows) index_dense_fp4_kernel<true, kDenseRows><<<sms, kSelThreads, kFp4Smem>>>(make_chunk(d_fp4_k, d_fp4_sc, r0, m));
        else index_dense_fp4_kernel<true, kMaxDecodeRows><<<sms, kSelThreads, kFp4Smem>>>(make_chunk(d_fp4_k, d_fp4_sc, r0, m));
      });
    });
    float u_e3 = bench_us([&] {
      run_batched([&](int r0, int m) {
        if (m <= kDenseRows) index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, true, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_chunk(d_e3_k, d_e3_sc, r0, m));
        else index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, true, kMaxDecodeRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_chunk(d_e3_k, d_e3_sc, r0, m));
      });
    });
    float u_e3t = bench_us([&] {
      run_batched([&](int r0, int m) {
        if (m <= kDenseRows) index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_Tiled512, true, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_chunk(d_e3t_k, d_e3t_sc, r0, m));
        else index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_Tiled512, true, kMaxDecodeRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_chunk(d_e3t_k, d_e3t_sc, r0, m));
      });
    });
    float u_e2 = bench_us([&] {
      run_batched([&](int r0, int m) {
        if (m <= kDenseRows) index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, true, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_chunk(d_e2_k, d_e2_sc, r0, m));
        else index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, true, kMaxDecodeRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_chunk(d_e2_k, d_e2_sc, r0, m));
      });
    });

    char cfg[32];
    std::snprintf(cfg, sizeof(cfg), "C=8 R=%2d (%d/s)", R, r_per_sess);
    std::printf("  %-16s | %7.1f us | %7.1f us (%4.2fx) | %7.1f us (%4.2fx) | %7.1f us (%4.2fx)\n",
                cfg, u_fp4, u_e3, u_fp4 / u_e3, u_e3t, u_fp4 / u_e3t, u_e2, u_fp4 / u_e2);
  }

  // Part 2C: Reindex Block-List Scan (Layers 24, 28, 32, 36: 2048 blocks = 16384 entries/row)
  std::printf("\n--- Part 2C: Reindex Block-List Scan (2048 blocks = 16K entries/row, L24/28/32/36) ---\n");
  {
    std::vector<int> h_blks((size_t)R_MAX * kPool);
    for (int r = 0; r < R_MAX; ++r)
      for (int b = 0; b < kPool; ++b) h_blks[(size_t)r * kPool + b] = (b * 7 + r * 3) % (kSessT / 8);
    CK(cudaMemcpy(d_blocks, h_blks.data(), h_blks.size() * 4, cudaMemcpyHostToDevice));
  }
  for (int R : {1, 4, 8, 32, 64}) {
    std::vector<int> h_pos(R, kSessT - 1), h_slot(R);
    for (int r = 0; r < R; ++r) h_slot[r] = (R >= 8) ? (r * 8 / R) : 0;
    CK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot, h_slot.data(), R * 4, cudaMemcpyHostToDevice));

    auto make_blk = [&](uint8_t* kk, uint8_t* ks, int r0, int m) {
      BenchDenseArgs a{};
      a.iq_pre = d_iq + (size_t)r0 * kIdxHeads * kIdxDim;
      a.wproj = d_wproj + (size_t)r0 * kIdxHeads;
      a.table = d_rope;
      a.pos = d_pos + r0;
      a.rows = m;
      a.ratio = 1;
      a.k = kk;
      a.ksc = ks;
      a.k_stride = (size_t)kSessT * 64;
      a.sc_stride = (size_t)kSessT * 4;
      a.slot = d_slot + r0;
      a.blocks = d_blocks + (size_t)r0 * kPool;
      a.nblocks = kPool;
      a.keys = d_keys;
      a.keys_stride = kPool * 8;
      a.bkeys = nullptr;
      a.bkeys_stride = 0;
      a.top = SelectArgs{d_keys, kPool * 8, kPool * 8, d_pos + r0, m, 1, 1, d_blocks + (size_t)r0 * kPool, kPool, kTopk, d_out_pos + (size_t)r0 * kTopk, d_out_key + (size_t)r0 * kTopk, kTopk};
      a.pool = SelectArgs{};
      a.scratch = d_scratch;
      a.cap = kDenseCand;
      return a;
    };

    float u_fp4 = bench_us([&] {
      for (int r0 = 0; r0 < R; r0 += kMaxDecodeRows) {
        int m = std::min(kMaxDecodeRows, R - r0);
        if (m <= kDenseRows) index_dense_fp4_kernel<true, kDenseRows><<<sms, kSelThreads, kFp4Smem>>>(make_blk(d_fp4_k, d_fp4_sc, r0, m));
        else index_dense_fp4_kernel<true, kMaxDecodeRows><<<sms, kSelThreads, kFp4Smem>>>(make_blk(d_fp4_k, d_fp4_sc, r0, m));
      }
    });
    float u_e3 = bench_us([&] {
      for (int r0 = 0; r0 < R; r0 += kMaxDecodeRows) {
        int m = std::min(kMaxDecodeRows, R - r0);
        if (m <= kDenseRows) index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, true, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_blk(d_e3_k, d_e3_sc, r0, m));
        else index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, true, kMaxDecodeRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_blk(d_e3_k, d_e3_sc, r0, m));
      }
    });
    float u_e2 = bench_us([&] {
      for (int r0 = 0; r0 < R; r0 += kMaxDecodeRows) {
        int m = std::min(kMaxDecodeRows, R - r0);
        if (m <= kDenseRows) index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, true, kDenseRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_blk(d_e2_k, d_e2_sc, r0, m));
        else index_dense_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, true, kMaxDecodeRows, false><<<sms, kSelThreads, e8_dense_smem<false>()>>>(make_blk(d_e2_k, d_e2_sc, r0, m));
      }
    });
    std::printf("  Reindex R=%2d     | %7.1f us | %7.1f us (%4.2fx) |          n/a      | %7.1f us (%4.2fx)\n",
                R, u_fp4, u_e3, u_fp4 / u_e3, u_e2, u_fp4 / u_e2);
  }

  std::printf("\n=== Benchmark Complete ===\n");
  return 0;
}
