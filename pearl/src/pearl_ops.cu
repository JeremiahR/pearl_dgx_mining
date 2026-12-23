#include "pearl_blake3.cuh"
#include "pearl_v4.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace pearl {

namespace {

constexpr float kQuantMax = 448.0f;
constexpr float kNormFloor = 2.3283064365386963e-10f;  // 2^-32 exact
constexpr float kStripG = 0.08f;
constexpr float kStripGSmall = 0.1f;
constexpr float kStripSmallRms = 8.0f;
constexpr int kStripExpOffset = 9;
constexpr int kE4M3Bias = 7;

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
  uint16_t h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
  return __uint_as_float(uint32_t(h) << 16);
}

__device__ __forceinline__ float rndb(float x) {
  return bf16_to_f32(f32_to_bf16_rn(x));
}

__device__ __forceinline__ float bf16_fma_f32(float a, float b, float c) {
  uint16_t ha = f32_to_bf16_rn(a);
  uint16_t hb = f32_to_bf16_rn(b);
  uint16_t hc = f32_to_bf16_rn(c);
  uint16_t hd;
  asm("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(hd) : "h"(ha), "h"(hb), "h"(hc));
  return bf16_to_f32(hd);
}

__device__ __forceinline__ float round_l2_grid(float x) {
  uint16_t h = f32_to_bf16_rn(x);
  uint32_t t = (uint32_t(h) + 2u) & ~3u;
  return __uint_as_float(t << 16);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_rn(float x) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(x), "f"(x));
  return uint8_t(packed & 0xFFu);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_rn(float lo, float hi) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(hi), "f"(lo));
  return packed;
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  // Exact widening via f16x2 -> f32
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(uint16_t(b)));
  __half h = *reinterpret_cast<const __half*>(&f16x2);
  return __half2float(h);
}

__device__ __forceinline__ void e4m3x2_to_f32x2(uint16_t pair, float& lo, float& hi) {
  // Packed 2-wide exact widening: 1 cvt.rn.f16x2.e4m3x2 instead of 2 (100% bit-identical to e4m3_to_f32!)
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(pair));
  __half2 h2 = *reinterpret_cast<const __half2*>(&f16x2);
  float2 f2 = __half22float2(h2);
  lo = f2.x;
  hi = f2.y;
}

// Compile-time precomputed BLAKE3 subkey & message blocks (uses pearl_blake3.cuh kSeedASubkey)
__device__ __forceinline__ void blake3_seed_a_from_words(
    const uint32_t ha[8], const uint32_t seed_b8[8], const uint32_t key_a[8],
    uint32_t m_rows, uint8_t hash_id_a, uint32_t h, uint32_t seed_a[8]) {
  uint32_t m0[16], m1[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m0[i] = ha[i];
    m0[8 + i] = __ldg(seed_b8 + i);
    m1[i] = key_a[i];
  }
  m1[8] = m_rows;
  m1[9] = uint32_t(hash_id_a) | ((h & 0xFFFFFFu) << 8);
  m1[10] = h >> 24;
  m1[11] = 0u; m1[12] = 0u; m1[13] = 0u; m1[14] = 0u; m1[15] = 0u;
  uint32_t seed_a_subkey[8];
  pearl_subkey_seed_a(seed_a_subkey);
  blake3_hash_2blocks_keyed_words(m0, m1, 41u, seed_a_subkey, seed_a);
}

__device__ __forceinline__ void blake3_subkey_noise_line(const uint32_t seed_a[8], uint32_t out[8]) {
  pearl_subkey_noise_line(seed_a, out);
}

__device__ __forceinline__ void blake3_subkey_jackpot(const uint32_t seed_a[8], uint32_t out[8]) {
  pearl_subkey_jackpot(seed_a, out);
}

__device__ __forceinline__ void ops_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void ops_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

inline bool ops_pdl_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_PDL")) {
      if (std::atoi(v) == 0) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 9;
  }();
  return on;
}

inline bool nq_bk128_mid_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_BK128_MID")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

template <typename... KArgs, typename... Args>
inline void launch_pdl_ops(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st,
                           Args... args) {
  if (ops_pdl_enabled()) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
  } else {
    kernel<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
  }
}

__device__ __forceinline__ uint32_t ops_smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ops_cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}

__device__ __forceinline__ void ops_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ops_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k32_mxf8_unit(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  uint32_t sa = 0x7f7f7f7fu;
  uint32_t sb = 0x7f7f7f7fu;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3), "r"(sa), "r"(sb));
}

// Fast splitmix64/xorshift PRNG for idle centered triangular int8 codes (passes JackpotPolicy checks 1-4).
__device__ __forceinline__ uint32_t hash_u64_to_u32(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return uint32_t(x);
}

// 1 block per row: generates M x K centered triangular int8 codes in [-127, 127] and exact (sumsq, amax)
// assuming constant unit BF16 scale 1.0 (0x3f80).
__global__ void k_fill_idle_a(int8_t* __restrict__ codes, float* __restrict__ sumsq_out,
                              float* __restrict__ amax_out, int m, int k, uint64_t seed) {
  int row = blockIdx.x;
  if (row >= m) return;
  int tid = threadIdx.x;
  int8_t* row_ptr = codes + (size_t)row * k;
  uint64_t ssq = 0;
  int mx = 0;
  int k4 = k >> 2;
  uint32_t* row_u32 = reinterpret_cast<uint32_t*>(row_ptr);
  for (int i = tid; i < k4; i += blockDim.x) {
    uint64_t base = seed ^ ((uint64_t)row * 0x9e3779b97f4a7c15ull) ^ ((uint64_t)i * 0x517cc1b727220a95ull);
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t r = hash_u64_to_u32(base + uint64_t(j) * 0x9e3779b97f4a7c15ull);
      // Centered triangular in [-127, 127], identical distribution to zk-pow/src/v4/api/mine.rs
      int val = int(r & 127u) + int((r >> 16) & 127u) - 127;
      packed |= (uint32_t(uint8_t(int8_t(val))) << (8 * j));
      ssq += uint64_t(val * val);
      int av = val < 0 ? -val : val;
      if (av > mx) mx = av;
    }
    row_u32[i] = packed;
  }

  // Warp reduce
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
    mx = max(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
  }
  __shared__ uint64_t sh_ssq[8];
  __shared__ int sh_mx[8];
  int wid = tid >> 5;
  int lane = tid & 31;
  if (lane == 0) {
    sh_ssq[wid] = ssq;
    sh_mx[wid] = mx;
  }
  __syncthreads();
  if (wid == 0) {
    int nwarps = blockDim.x >> 5;
    uint64_t t_ssq = (lane < nwarps) ? sh_ssq[lane] : 0ull;
    int t_mx = (lane < nwarps) ? sh_mx[lane] : 0;
    for (int off = 16; off > 0; off >>= 1) {
      t_ssq += __shfl_down_sync(0xFFFFFFFFu, t_ssq, off);
      t_mx = max(t_mx, __shfl_down_sync(0xFFFFFFFFu, t_mx, off));
    }
    if (lane == 0) {
      sumsq_out[row] = float(t_ssq);
      amax_out[row] = float(t_mx);
    }
  }
}

// Fused V4 idle A fill (centered triangular int8 in [-127, 127]) + exact per-row (sumsq, amax)
// + 1024-byte keyed BLAKE3 Merkle leaves (zero DRAM read-back, 100%-coalesced 128B GMEM stores!).
// Requires (k % 1024 == 0) and leaves_per_row = k / 1024 in {1, 2, 4, 8, 16, 32}.
template <int LEAVES_PER_ROW>
__global__ void k_fill_idle_a_merkle_leaves(uint4* __restrict__ dst_u4, float* __restrict__ sumsq_out,
                                            float* __restrict__ amax_out, int m, uint64_t seed,
                                            const uint32_t* __restrict__ d_key8,
                                            uint32_t* __restrict__ out_cvs) {
  __shared__ uint4 sBuf[128 * 8];  // 16 KB (128 leaves x 128 B/chunk)
  __shared__ uint32_t sKey[8];
  const int tid = threadIdx.x;
  if (tid < 8) sKey[tid] = d_key8[tid];
  __syncthreads();

  const size_t num_leaves = (size_t)m * (size_t)LEAVES_PER_ROW;
  const size_t base_leaf = (size_t)blockIdx.x * 128ull;
  const size_t leaf = base_leaf + (size_t)tid;
  const bool active = (leaf < num_leaves);
  const bool single_leaf = (num_leaves == 1ull);

  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = sKey[i];

  uint64_t ssq = 0;
  int mx = 0;

  auto gen_u32 = [&](uint64_t base) -> uint32_t {
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t r = hash_u64_to_u32(base + uint64_t(j) * 0x9e3779b97f4a7c15ull);
      int val = int(r & 127u) + int((r >> 16) & 127u) - 127;
      packed |= (uint32_t(uint8_t(int8_t(val))) << (8 * j));
      ssq += uint64_t(val * val);
      int av = val < 0 ? -val : val;
      if (av > mx) mx = av;
    }
    return packed;
  };

  const int row = int(leaf / (size_t)LEAVES_PER_ROW);
  const int leaf_in_row = int(leaf % (size_t)LEAVES_PER_ROW);
  const int grp = tid >> 3;
  const int lane8 = tid & 7;

#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    if (active) {
      const int u32_base = leaf_in_row * 256 + ch * 32;
      uint4 v[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        int i0 = u32_base + q * 4;
        uint64_t rseed = seed ^ ((uint64_t)row * 0x9e3779b97f4a7c15ull);
        v[q].x = gen_u32(rseed ^ ((uint64_t)(i0 + 0) * 0x517cc1b727220a95ull));
        v[q].y = gen_u32(rseed ^ ((uint64_t)(i0 + 1) * 0x517cc1b727220a95ull));
        v[q].z = gen_u32(rseed ^ ((uint64_t)(i0 + 2) * 0x517cc1b727220a95ull));
        v[q].w = gen_u32(rseed ^ ((uint64_t)(i0 + 3) * 0x517cc1b727220a95ull));
        sBuf[tid * 8 + q] = v[q];
      }
      uint32_t m0[16] = {
          v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w,
          v[2].x, v[2].y, v[2].z, v[2].w, v[3].x, v[3].y, v[3].z, v[3].w};
      uint32_t f0 = B3F_KEYED_HASH | ((ch == 0) ? B3F_CHUNK_START : 0u);
      blake3_compress(cv, m0, (uint64_t)leaf, 64u, f0, cv);

      uint32_t m1[16] = {
          v[4].x, v[4].y, v[4].z, v[4].w, v[5].x, v[5].y, v[5].z, v[5].w,
          v[6].x, v[6].y, v[6].z, v[6].w, v[7].x, v[7].y, v[7].z, v[7].w};
      uint32_t f1 = B3F_KEYED_HASH | ((ch == 7) ? (B3F_CHUNK_END | (single_leaf ? B3F_ROOT : 0u)) : 0u);
      blake3_compress(cv, m1, (uint64_t)leaf, 64u, f1, cv);
    }
    __syncthreads();

#pragma unroll
    for (int w = 0; w < 8; ++w) {
      int local_leaf = w * 16 + grp;
      size_t g_leaf = base_leaf + (size_t)local_leaf;
      if (g_leaf < num_leaves) {
        dst_u4[g_leaf * 64ull + (size_t)ch * 8ull + (size_t)lane8] = sBuf[local_leaf * 8 + lane8];
      }
    }
    __syncthreads();
  }

  if (active) {
    uint32_t* dst = out_cvs + leaf * 8ull;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = cv[i];
  }

  // Exact intra-warp reduction across LEAVES_PER_ROW consecutive lanes for row (sumsq, amax)
#pragma unroll
  for (int off = LEAVES_PER_ROW >> 1; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
    mx = max(mx, __shfl_down_sync(0xFFFFFFFFu, mx, off));
  }
  if (active && leaf_in_row == 0) {
    sumsq_out[row] = float(ssq);
    amax_out[row] = float(mx);
  }
}

__global__ void k_fill_unit_scales(uint16_t* __restrict__ scales, size_t count) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < count; i += stride) {
    scales[i] = 0x3F80u;
  }
}

// Prequant Blackwell PTX helpers:
//   - redux.sync.max.u32 (1 hardware instruction for non-negative FP32 warp amax)
//   - packed mul.rn.f32x2 (2x FP32 multiplies per instruction on sm_100+/sm_121a)
//   - prmt byte packing + dp4a int8 sum-of-squares
__device__ __forceinline__ int prequant_iabs(int x) { return x < 0 ? -x : x; }

__device__ __forceinline__ float prequant_warp_max_nonneg_f32(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t res;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(res) : "r"(__float_as_uint(v)));
  return __uint_as_float(res);
#else
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
  }
  return v;
#endif
}

__device__ __forceinline__ void prequant_f32x2_mul_rn(
    float& o0, float& o1, float a0, float a1, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("{\n\t"
      ".reg .b64 pa, pb, pd;\n\t"
      "mov.b64 pa, {%2, %3};\n\t"
      "mov.b64 pb, {%4, %4};\n\t"
      "mul.rn.f32x2 pd, pa, pb;\n\t"
      "mov.b64 {%0, %1}, pd;\n\t"
      "}\n"
      : "=f"(o0), "=f"(o1)
      : "f"(a0), "f"(a1), "f"(b));
#else
  o0 = __fmul_rn(a0, b);
  o1 = __fmul_rn(a1, b);
#endif
}

__device__ __forceinline__ uint32_t prequant_pack_i8x4(int q0, int q1, int q2, int q3) {
  uint32_t p01 = __byte_perm(uint32_t(q0), uint32_t(q1), 0x0040u);
  uint32_t p23 = __byte_perm(uint32_t(q2), uint32_t(q3), 0x0040u);
  return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ int prequant_ssq_i8x8(
    uint32_t p_lo, uint32_t p_hi,
    int q0, int q1, int q2, int q3, int q4, int q5, int q6, int q7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  (void)q0; (void)q1; (void)q2; (void)q3;
  (void)q4; (void)q5; (void)q6; (void)q7;
  int s = __dp4a(int(p_lo), int(p_lo), 0);
  return __dp4a(int(p_hi), int(p_hi), s);
#else
  (void)p_lo; (void)p_hi;
  return q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7;
#endif
}

// Pre-quantize BF16 (rows x k) into int8 codes + BF16 scales (1 per 8 elements) + exact (sumsq, amax).
// Mirrors miner_base/prequant.py PrequantMatrix.encode + exact_norms.
// Uses SIMD max.bf16x2 intra-block amax, packed mul.rn.f32x2, prmt+dp4a, and 1-insn redux.sync.max.u32.
__global__ void k_prequant_bf16(const __nv_bfloat16* __restrict__ in, int8_t* __restrict__ codes,
                                uint16_t* __restrict__ scales, float* __restrict__ sumsq_out,
                                float* __restrict__ amax_out, int rows, int k) {
  int row = blockIdx.x;
  if (row >= rows) return;
  int tid = threadIdx.x;
  int nblocks = k >> 3;
  const __nv_bfloat16* x_row = in + (size_t)row * k;
  int8_t* c_row = codes + (size_t)row * k;
  uint16_t* s_row = scales + (size_t)row * nblocks;

  const float inv_127 = __frcp_rn(127.0f);

  float ssq = 0.0f;
  float rmax = 0.0f;
  for (int b = tid; b < nblocks; b += blockDim.x) {
    const uint4 raw = reinterpret_cast<const uint4*>(x_row)[b];

    // SIMD max.bf16x2 across 8 BF16 elements + min_amax (2^-100 = 0x0D80 exact BF16)
    float bmax;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    {
      uint32_t ax0 = raw.x & 0x7FFF7FFFu;
      uint32_t ax1 = raw.y & 0x7FFF7FFFu;
      uint32_t ax2 = raw.z & 0x7FFF7FFFu;
      uint32_t ax3 = raw.w & 0x7FFF7FFFu;
      uint32_t m01, m23, m03, m03_c, m_final;
      asm("max.bf16x2 %0, %1, %2;" : "=r"(m01) : "r"(ax0), "r"(ax1));
      asm("max.bf16x2 %0, %1, %2;" : "=r"(m23) : "r"(ax2), "r"(ax3));
      asm("max.bf16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
      asm("max.bf16x2 %0, %1, %2;" : "=r"(m03_c) : "r"(m03), "r"(0x0D800D80u));
      uint32_t m_swap = __byte_perm(m03_c, m03_c, 0x1032u);
      asm("max.bf16x2 %0, %1, %2;" : "=r"(m_final) : "r"(m03_c), "r"(m_swap));
      bmax = __uint_as_float(m_final & 0xFFFF0000u);
    }
#else
    {
      const float min_amax = 7.888609052210118e-31f;  // 2^-100
      const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
      bmax = min_amax;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        bmax = fmaxf(bmax, fabsf(bf16_to_f32(h[j])));
      }
    }
#endif

    uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
    s_row[b] = sc_h;
    float sc = bf16_to_f32(sc_h);
    float inv_sc = __frcp_rn(sc);

    // Packed BF16 -> FP32 unpack + 4x mul.rn.f32x2 (bit-exact with scalar __fmul_rn)
    float s0, s1, s2, s3, s4, s5, s6, s7;
    prequant_f32x2_mul_rn(s0, s1,
                          __uint_as_float(__byte_perm(raw.x, 0u, 0x1044u)),
                          __uint_as_float(raw.x & 0xFFFF0000u), inv_sc);
    prequant_f32x2_mul_rn(s2, s3,
                          __uint_as_float(__byte_perm(raw.y, 0u, 0x1044u)),
                          __uint_as_float(raw.y & 0xFFFF0000u), inv_sc);
    prequant_f32x2_mul_rn(s4, s5,
                          __uint_as_float(__byte_perm(raw.z, 0u, 0x1044u)),
                          __uint_as_float(raw.z & 0xFFFF0000u), inv_sc);
    prequant_f32x2_mul_rn(s6, s7,
                          __uint_as_float(__byte_perm(raw.w, 0u, 0x1044u)),
                          __uint_as_float(raw.w & 0xFFFF0000u), inv_sc);

    int q0 = max(-127, min(127, __float2int_rn(s0)));
    int q1 = max(-127, min(127, __float2int_rn(s1)));
    int q2 = max(-127, min(127, __float2int_rn(s2)));
    int q3 = max(-127, min(127, __float2int_rn(s3)));
    int q4 = max(-127, min(127, __float2int_rn(s4)));
    int q5 = max(-127, min(127, __float2int_rn(s5)));
    int q6 = max(-127, min(127, __float2int_rn(s6)));
    int q7 = max(-127, min(127, __float2int_rn(s7)));

    uint32_t p_lo = prequant_pack_i8x4(q0, q1, q2, q3);
    uint32_t p_hi = prequant_pack_i8x4(q4, q5, q6, q7);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);

    int b_ssq = prequant_ssq_i8x8(p_lo, p_hi, q0, q1, q2, q3, q4, q5, q6, q7);
    int m0 = max(prequant_iabs(q0), prequant_iabs(q1));
    int m1 = max(prequant_iabs(q2), prequant_iabs(q3));
    int m2 = max(prequant_iabs(q4), prequant_iabs(q5));
    int m3 = max(prequant_iabs(q6), prequant_iabs(q7));
    int b_amax = max(max(m0, m1), max(m2, m3));

    ssq += float(b_ssq) * (sc * sc);
    rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
  }

  rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
  }
  __shared__ float sh_ssq[8];
  __shared__ float sh_mx[8];
  int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    sh_ssq[wid] = ssq;
    sh_mx[wid] = rmax;
  }
  __syncthreads();
  if (wid == 0) {
    int nw = blockDim.x >> 5;
    float t_ssq = (lane < nw) ? sh_ssq[lane] : 0.0f;
    float t_mx = (lane < nw) ? sh_mx[lane] : 0.0f;
    t_mx = prequant_warp_max_nonneg_f32(t_mx);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      t_ssq += __shfl_down_sync(0xFFFFFFFFu, t_ssq, off);
    }
    if (lane == 0) {
      sumsq_out[row] = t_ssq;
      amax_out[row] = t_mx;
    }
  }
}

// Pre-quantize Mia L1 tiled FP8 weights + ue8m0 [N/32][K/32] scales directly into Pearl int8 + BF16 scales.
// L1 layout: element (n, k) at ((n/8)*(K/64) + k/64)*512 + (n%8)*64 + k%64.
// Scales: ue8m0 [N/32][K/32] -> float scale = 2^(s - 127).
__global__ void k_prequant_mia_l1_fp8(const uint8_t* __restrict__ l1_fp8, const uint8_t* __restrict__ ue8m0,
                                      int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
                                      float* __restrict__ sumsq_out, float* __restrict__ amax_out, int n, int k) {
  int row = blockIdx.x;
  if (row >= n) return;
  int tid = threadIdx.x;
  int nblocks = k >> 3;
  int k64 = k >> 6;
  int k32 = k >> 5;
  int8_t* c_row = codes + (size_t)row * k;
  uint16_t* s_row = scales + (size_t)row * nblocks;
  const uint8_t* sc_row = ue8m0 + (size_t)(row >> 5) * k32;

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

  float ssq = 0.0f;
  float rmax = 0.0f;
  for (int b = tid; b < nblocks; b += blockDim.x) {
    int col0 = b << 3;
    uint8_t s_byte = __ldg(sc_row + (col0 >> 5));
    float w_scale = __uint_as_float(uint32_t(s_byte) << 23);
    size_t tile_off = (((size_t)(row >> 3) * k64 + (col0 >> 6)) << 9) + ((row & 7) << 6) + (col0 & 63);
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(l1_fp8 + tile_off));
    float f[8];
    e4m3x2_to_f32x2(uint16_t(raw.x), f[0], f[1]);
    e4m3x2_to_f32x2(uint16_t(raw.x >> 16), f[2], f[3]);
    e4m3x2_to_f32x2(uint16_t(raw.y), f[4], f[5]);
    e4m3x2_to_f32x2(uint16_t(raw.y >> 16), f[6], f[7]);
    float v[8];
    prequant_f32x2_mul_rn(v[0], v[1], f[0], f[1], w_scale);
    prequant_f32x2_mul_rn(v[2], v[3], f[2], f[3], w_scale);
    prequant_f32x2_mul_rn(v[4], v[5], f[4], f[5], w_scale);
    prequant_f32x2_mul_rn(v[6], v[7], f[6], f[7], w_scale);
    float bmax = min_amax;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bmax = fmaxf(bmax, fabsf(v[j]));
    }
    uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
    s_row[b] = sc_h;
    float sc = bf16_to_f32(sc_h);
    float inv_sc = __frcp_rn(sc);

    float s0, s1, s2, s3, s4, s5, s6, s7;
    prequant_f32x2_mul_rn(s0, s1, v[0], v[1], inv_sc);
    prequant_f32x2_mul_rn(s2, s3, v[2], v[3], inv_sc);
    prequant_f32x2_mul_rn(s4, s5, v[4], v[5], inv_sc);
    prequant_f32x2_mul_rn(s6, s7, v[6], v[7], inv_sc);

    int q0 = max(-127, min(127, __float2int_rn(s0)));
    int q1 = max(-127, min(127, __float2int_rn(s1)));
    int q2 = max(-127, min(127, __float2int_rn(s2)));
    int q3 = max(-127, min(127, __float2int_rn(s3)));
    int q4 = max(-127, min(127, __float2int_rn(s4)));
    int q5 = max(-127, min(127, __float2int_rn(s5)));
    int q6 = max(-127, min(127, __float2int_rn(s6)));
    int q7 = max(-127, min(127, __float2int_rn(s7)));

    uint32_t p_lo = prequant_pack_i8x4(q0, q1, q2, q3);
    uint32_t p_hi = prequant_pack_i8x4(q4, q5, q6, q7);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);

    int b_ssq = prequant_ssq_i8x8(p_lo, p_hi, q0, q1, q2, q3, q4, q5, q6, q7);
    int m0 = max(prequant_iabs(q0), prequant_iabs(q1));
    int m1 = max(prequant_iabs(q2), prequant_iabs(q3));
    int m2 = max(prequant_iabs(q4), prequant_iabs(q5));
    int m3 = max(prequant_iabs(q6), prequant_iabs(q7));
    int b_amax = max(max(m0, m1), max(m2, m3));

    ssq += float(b_ssq) * (sc * sc);
    rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
  }

  rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
  }
  __shared__ float sh_ssq[8];
  __shared__ float sh_mx[8];
  int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    sh_ssq[wid] = ssq;
    sh_mx[wid] = rmax;
  }
  __syncthreads();
  if (wid == 0) {
    int nw = blockDim.x >> 5;
    float t_ssq = (lane < nw) ? sh_ssq[lane] : 0.0f;
    float t_mx = (lane < nw) ? sh_mx[lane] : 0.0f;
    t_mx = prequant_warp_max_nonneg_f32(t_mx);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      t_ssq += __shfl_down_sync(0xFFFFFFFFu, t_ssq, off);
    }
    if (lane == 0) {
      sumsq_out[row] = t_ssq;
      amax_out[row] = t_mx;
    }
  }
}

// Pre-quantize two vertically-concatenated Mia L1 tiled FP8 weight matrices ([n_split, k] and [n - n_split, k])
// into a single logical [n, k] Pearl int8 + BF16 scales buffer with ZERO extra weight copy!
__global__ void k_prequant_mia_l1_fp8_cat2(
    const uint8_t* __restrict__ l1_fp8_0, const uint8_t* __restrict__ ue8m0_0,
    const uint8_t* __restrict__ l1_fp8_1, const uint8_t* __restrict__ ue8m0_1,
    int n_split,
    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out, int n, int k) {
  int row = blockIdx.x;
  if (row >= n) return;
  const bool second = (l1_fp8_1 != nullptr && row >= n_split);
  const uint8_t* l1_fp8 = second ? l1_fp8_1 : l1_fp8_0;
  const uint8_t* ue8m0 = second ? ue8m0_1 : ue8m0_0;
  const int src_row = second ? (row - n_split) : row;

  int tid = threadIdx.x;
  int nblocks = k >> 3;
  int k64 = k >> 6;
  int k32 = k >> 5;
  int8_t* c_row = codes + (size_t)row * k;
  uint16_t* s_row = scales + (size_t)row * nblocks;
  const uint8_t* sc_row = ue8m0 + (size_t)(src_row >> 5) * k32;

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

  float ssq = 0.0f;
  float rmax = 0.0f;
  for (int b = tid; b < nblocks; b += blockDim.x) {
    int col0 = b << 3;
    uint8_t s_byte = __ldg(sc_row + (col0 >> 5));
    float w_scale = __uint_as_float(uint32_t(s_byte) << 23);
    size_t tile_off = (((size_t)(src_row >> 3) * k64 + (col0 >> 6)) << 9) + ((src_row & 7) << 6) + (col0 & 63);
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(l1_fp8 + tile_off));
    float f[8];
    e4m3x2_to_f32x2(uint16_t(raw.x), f[0], f[1]);
    e4m3x2_to_f32x2(uint16_t(raw.x >> 16), f[2], f[3]);
    e4m3x2_to_f32x2(uint16_t(raw.y), f[4], f[5]);
    e4m3x2_to_f32x2(uint16_t(raw.y >> 16), f[6], f[7]);
    float v[8];
    prequant_f32x2_mul_rn(v[0], v[1], f[0], f[1], w_scale);
    prequant_f32x2_mul_rn(v[2], v[3], f[2], f[3], w_scale);
    prequant_f32x2_mul_rn(v[4], v[5], f[4], f[5], w_scale);
    prequant_f32x2_mul_rn(v[6], v[7], f[6], f[7], w_scale);
    float bmax = min_amax;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bmax = fmaxf(bmax, fabsf(v[j]));
    }
    uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
    s_row[b] = sc_h;
    float sc = bf16_to_f32(sc_h);
    float inv_sc = __frcp_rn(sc);

    float s0, s1, s2, s3, s4, s5, s6, s7;
    prequant_f32x2_mul_rn(s0, s1, v[0], v[1], inv_sc);
    prequant_f32x2_mul_rn(s2, s3, v[2], v[3], inv_sc);
    prequant_f32x2_mul_rn(s4, s5, v[4], v[5], inv_sc);
    prequant_f32x2_mul_rn(s6, s7, v[6], v[7], inv_sc);

    int q0 = max(-127, min(127, __float2int_rn(s0)));
    int q1 = max(-127, min(127, __float2int_rn(s1)));
    int q2 = max(-127, min(127, __float2int_rn(s2)));
    int q3 = max(-127, min(127, __float2int_rn(s3)));
    int q4 = max(-127, min(127, __float2int_rn(s4)));
    int q5 = max(-127, min(127, __float2int_rn(s5)));
    int q6 = max(-127, min(127, __float2int_rn(s6)));
    int q7 = max(-127, min(127, __float2int_rn(s7)));

    uint32_t p_lo = prequant_pack_i8x4(q0, q1, q2, q3);
    uint32_t p_hi = prequant_pack_i8x4(q4, q5, q6, q7);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);

    int b_ssq = prequant_ssq_i8x8(p_lo, p_hi, q0, q1, q2, q3, q4, q5, q6, q7);
    int m0 = max(prequant_iabs(q0), prequant_iabs(q1));
    int m1 = max(prequant_iabs(q2), prequant_iabs(q3));
    int m2 = max(prequant_iabs(q4), prequant_iabs(q5));
    int m3 = max(prequant_iabs(q6), prequant_iabs(q7));
    int b_amax = max(max(m0, m1), max(m2, m3));

    ssq += float(b_ssq) * (sc * sc);
    rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
  }

  rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
  }
  __shared__ float sh_ssq[8];
  __shared__ float sh_mx[8];
  int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    sh_ssq[wid] = ssq;
    sh_mx[wid] = rmax;
  }
  __syncthreads();
  if (wid == 0) {
    int nw = blockDim.x >> 5;
    float t_ssq = (lane < nw) ? sh_ssq[lane] : 0.0f;
    float t_mx = (lane < nw) ? sh_mx[lane] : 0.0f;
    t_mx = prequant_warp_max_nonneg_f32(t_mx);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      t_ssq += __shfl_down_sync(0xFFFFFFFFu, t_ssq, off);
    }
    if (lane == 0) {
      sumsq_out[row] = t_ssq;
      amax_out[row] = t_mx;
    }
  }
}

// Fused SwiGLU + BF16 rounding + per-32 act_quant (bit-exact with ds41f kernels/prefill.cu kEpiSwiglu):
// Each 4-lane quad handles one 32-element group of one row (8 elements/lane, 32 quads per 128-thread CTA).
__global__ void k_swiglu_act_quant_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ w13_bf16,
    uint8_t* __restrict__ hq, uint8_t* __restrict__ hs,
    int m, int n_inter) {
  const int nb_per_row = n_inter >> 5;
  const size_t total_blocks = (size_t)m * (size_t)nb_per_row;
  const size_t g_blk = (size_t)blockIdx.x * 32ull + (size_t)(threadIdx.x >> 2);
  const int q = threadIdx.x & 3;
  const bool active = (g_blk < total_blocks);

  int row = 0, jb = 0, col = 0;
  float h[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float amax = 0.0f;
  if (active) {
    row = (int)(g_blk / (size_t)nb_per_row);
    jb = (int)(g_blk - (size_t)row * (size_t)nb_per_row);
    col = (jb << 5) + (q << 3);
    const size_t base = (size_t)row * (size_t)(2 * n_inter) + (size_t)col;
    const uint4 raw_gt = *reinterpret_cast<const uint4*>(w13_bf16 + base);
    const uint4 raw_up = *reinterpret_cast<const uint4*>(w13_bf16 + base + (size_t)n_inter);
    const uint16_t* gt_h = reinterpret_cast<const uint16_t*>(&raw_gt);
    const uint16_t* up_h = reinterpret_cast<const uint16_t*>(&raw_up);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float gt = fminf(bf16_to_f32(gt_h[i]), 10.0f);
      float up = fminf(fmaxf(bf16_to_f32(up_h[i]), -10.0f), 10.0f);
      float sg = gt / (1.0f + expf(-gt)) * up;
      float hv = rndb(sg);
      h[i] = hv;
      amax = fmaxf(amax, fabsf(hv));
    }
  }
  // Unconditional quad reduction across all 32 lanes of the warp (inactive lanes hold 0.0f)
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

  if (active) {
    float v = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(v);
    uint32_t e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u);
    float inv = __uint_as_float((254u - e) << 23);
    uint16_t p0 = f32x2_to_e4m3x2_rn(h[0] * inv, h[1] * inv);
    uint16_t p1 = f32x2_to_e4m3x2_rn(h[2] * inv, h[3] * inv);
    uint16_t p2 = f32x2_to_e4m3x2_rn(h[4] * inv, h[5] * inv);
    uint16_t p3 = f32x2_to_e4m3x2_rn(h[6] * inv, h[7] * inv);
    uint2 qv = make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16));
    *reinterpret_cast<uint2*>(hq + (size_t)row * (size_t)n_inter + (size_t)col) = qv;
    if (q == 0) {
      hs[(size_t)row * (size_t)nb_per_row + (size_t)jb] = (uint8_t)e;
    }
  }
}

// Pre-quantize row-major FP8 E4M3 activations [rows][k] + row-major ue8m0 [rows][k/32] scales into Pearl int8 + BF16 scales.
// 1 warp (32 threads) per row, 4 rows per 128-thread block: ZERO SMEM, ZERO __syncthreads(), 100% active lanes for k=1280!
__global__ void k_prequant_row_fp8(const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
                                   int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
                                   float* __restrict__ sumsq_out, float* __restrict__ amax_out, int rows, int k) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + wid;
  if (row >= rows) return;
  int nblocks = k >> 3;
  int k32 = k >> 5;
  const uint2* x_row = reinterpret_cast<const uint2*>(row_fp8 + (size_t)row * k);
  const uint8_t* sc_row = ue8m0_row + (size_t)row * k32;
  uint2* c_row = reinterpret_cast<uint2*>(codes + (size_t)row * k);
  uint16_t* s_row = scales + (size_t)row * nblocks;

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

  float ssq = 0.0f;
  float rmax = 0.0f;
  for (int b = lane; b < nblocks; b += 32) {
    uint2 raw = __ldg(x_row + b);
    uint8_t s_byte = __ldg(sc_row + (b >> 2));
    float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
    float f[8];
    e4m3x2_to_f32x2(uint16_t(raw.x), f[0], f[1]);
    e4m3x2_to_f32x2(uint16_t(raw.x >> 16), f[2], f[3]);
    e4m3x2_to_f32x2(uint16_t(raw.y), f[4], f[5]);
    e4m3x2_to_f32x2(uint16_t(raw.y >> 16), f[6], f[7]);
    float v[8];
    prequant_f32x2_mul_rn(v[0], v[1], f[0], f[1], a_scale);
    prequant_f32x2_mul_rn(v[2], v[3], f[2], f[3], a_scale);
    prequant_f32x2_mul_rn(v[4], v[5], f[4], f[5], a_scale);
    prequant_f32x2_mul_rn(v[6], v[7], f[6], f[7], a_scale);
    float bmax = min_amax;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bmax = fmaxf(bmax, fabsf(v[j]));
    }
    uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
    s_row[b] = sc_h;
    float sc = bf16_to_f32(sc_h);
    float inv_sc = __frcp_rn(sc);

    float s0, s1, s2, s3, s4, s5, s6, s7;
    prequant_f32x2_mul_rn(s0, s1, v[0], v[1], inv_sc);
    prequant_f32x2_mul_rn(s2, s3, v[2], v[3], inv_sc);
    prequant_f32x2_mul_rn(s4, s5, v[4], v[5], inv_sc);
    prequant_f32x2_mul_rn(s6, s7, v[6], v[7], inv_sc);

    int q0 = max(-127, min(127, __float2int_rn(s0)));
    int q1 = max(-127, min(127, __float2int_rn(s1)));
    int q2 = max(-127, min(127, __float2int_rn(s2)));
    int q3 = max(-127, min(127, __float2int_rn(s3)));
    int q4 = max(-127, min(127, __float2int_rn(s4)));
    int q5 = max(-127, min(127, __float2int_rn(s5)));
    int q6 = max(-127, min(127, __float2int_rn(s6)));
    int q7 = max(-127, min(127, __float2int_rn(s7)));

    uint32_t p_lo = prequant_pack_i8x4(q0, q1, q2, q3);
    uint32_t p_hi = prequant_pack_i8x4(q4, q5, q6, q7);
    c_row[b] = make_uint2(p_lo, p_hi);

    int b_ssq = prequant_ssq_i8x8(p_lo, p_hi, q0, q1, q2, q3, q4, q5, q6, q7);
    int m0 = max(prequant_iabs(q0), prequant_iabs(q1));
    int m1 = max(prequant_iabs(q2), prequant_iabs(q3));
    int m2 = max(prequant_iabs(q4), prequant_iabs(q5));
    int m3 = max(prequant_iabs(q6), prequant_iabs(q7));
    int b_amax = max(max(m0, m1), max(m2, m3));

    ssq += float(b_ssq) * (sc * sc);
    rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
  }

  rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
  }
  if (lane == 0) {
    sumsq_out[row] = ssq;
    amax_out[row] = rmax;
  }
}

__global__ void k_exact_stats(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                              float* __restrict__ sumsq_out, float* __restrict__ amax_out, int rows, int k) {
  int row = blockIdx.x;
  if (row >= rows) return;
  int tid = threadIdx.x;
  int nblocks = k >> 3;
  const uint64_t* c_row = reinterpret_cast<const uint64_t*>(codes + (size_t)row * k);
  const uint16_t* s_row = scales + (size_t)row * nblocks;
  float ssq = 0.0f, rmax = 0.0f;
  for (int b = tid; b < nblocks; b += blockDim.x) {
    uint64_t packed = c_row[b];
    float sc = bf16_to_f32(s_row[b]);
    int b_ssq = 0, b_amax = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int q = int(int8_t((packed >> (8 * j)) & 0xFFu));
      b_ssq += q * q;
      b_amax = max(b_amax, q < 0 ? -q : q);
    }
    ssq += float(b_ssq) * (sc * sc);
    rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
  }
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
    rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off));
  }
  __shared__ float sh_ssq[8], sh_mx[8];
  int wid = tid >> 5, lane = tid & 31;
  if (lane == 0) {
    sh_ssq[wid] = ssq;
    sh_mx[wid] = rmax;
  }
  __syncthreads();
  if (wid == 0) {
    int nw = blockDim.x >> 5;
    float t_ssq = (lane < nw) ? sh_ssq[lane] : 0.0f;
    float t_mx = (lane < nw) ? sh_mx[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      t_ssq += __shfl_down_sync(0xFFFFFFFFu, t_ssq, off);
      t_mx = fmaxf(t_mx, __shfl_down_sync(0xFFFFFFFFu, t_mx, off));
    }
    if (lane == 0) {
      sumsq_out[row] = t_ssq;
      amax_out[row] = t_mx;
    }
  }
}

// ============================================================================
// GPU Keyed BLAKE3 Merkle Tree (1024-byte leaves, bit-exact with pearl-blake3)
// ============================================================================

__global__ void k_merkle_leaves_1024(const uint8_t* __restrict__ data, size_t num_bytes,
                                     const uint32_t* __restrict__ key8, uint32_t* __restrict__ out_cvs,
                                     size_t num_leaves) {
  size_t leaf = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (leaf >= num_leaves) return;
  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = key8[i];

  size_t base = leaf * 1024ull;
  bool single_leaf = (num_leaves == 1);

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    uint32_t m[16];
    size_t off = base + (size_t)blk * 64ull;
    if (off + 64ull <= num_bytes) {
      const uint4* p4 = reinterpret_cast<const uint4*>(data + off);
      uint4 v0 = p4[0], v1 = p4[1], v2 = p4[2], v3 = p4[3];
      m[0] = v0.x; m[1] = v0.y; m[2] = v0.z; m[3] = v0.w;
      m[4] = v1.x; m[5] = v1.y; m[6] = v1.z; m[7] = v1.w;
      m[8] = v2.x; m[9] = v2.y; m[10] = v2.z; m[11] = v2.w;
      m[12] = v3.x; m[13] = v3.y; m[14] = v3.z; m[15] = v3.w;
    } else {
#pragma unroll
      for (int w = 0; w < 16; ++w) m[w] = 0u;
      for (size_t j = 0; j < 64ull && off + j < num_bytes; ++j) {
        m[j >> 2] |= uint32_t(data[off + j]) << ((j & 3u) * 8u);
      }
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == 15) {
      flags |= B3F_CHUNK_END;
      if (single_leaf) flags |= B3F_ROOT;
    }
    blake3_compress(cv, m, (uint64_t)leaf, 64u, flags, cv);
  }

  uint32_t* dst = out_cvs + leaf * 8ull;
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = cv[i];
}

// Multi-level 64x (6 Merkle levels) 1-warp reduction: reduces 64 contiguous CVs -> 1 CV in SMEM
// using __syncwarp() (zero __syncthreads(), zero SMEM bank conflicts via stride-9 padding!).
// When QUAD_B3=true, switches to 4-lane cooperative quad BLAKE3 once cur <= 16 (levels 2..5:
// 16 -> 8 -> 4 -> 2 -> 1), keeping all 32 warp lanes active for 4x fewer G calls/lane!
// Caller guarantees n_in > 64 (so B3F_ROOT is never set at any level inside this kernel).
template <bool QUAD_B3>
__device__ __forceinline__ void merkle_reduce_chunk64_warp(
    const uint32_t* __restrict__ in_cvs, uint32_t* __restrict__ out_cvs,
    const uint32_t* __restrict__ key8, size_t n_in, size_t chunk_idx) {
  __shared__ uint32_t sh[32][9];  // 1152 B; stride 9 -> 0 bank conflicts for all active lanes!
  const int tid = threadIdx.x;    // 0..31
  const size_t base = chunk_idx * 64ull;
  const int len = (int)((n_in - base < 64ull) ? (n_in - base) : 64ull);

  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = __ldg(key8 + i);

  ops_pdl_wait();

  if (len <= 1) {
    ops_pdl_launch_dependents();
    if (tid < 8) out_cvs[chunk_idx * 8ull + tid] = in_cvs[base * 8ull + tid];
    return;
  }

  // Level 0: load directly from GMEM (uint4 vectorized) and compress len -> next (<= 32) into sh
  int cur = len;
  int next = (cur + 1) >> 1;
  if (QUAD_B3 && cur <= 16) {
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = key[lane4];
    const uint32_t key_hi = key[lane4 + 4u];
    const bool active = (qid < next);
    const size_t l = base + (size_t)qid * 2ull;
    const size_t r = l + 1ull;
    const bool do_hash = active && (r < base + (size_t)len);
    uint32_t m[16];
    if (do_hash) {
      const uint4* pl4 = reinterpret_cast<const uint4*>(in_cvs + l * 8ull);
      uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
      uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
      m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
      m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
      m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
      m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) m[i] = 0u;
    }
    uint32_t res_lo, res_hi;
    blake3_compress_quad(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res_lo, res_hi);
    if (active) {
      if (!do_hash) {
        res_lo = __ldg(in_cvs + l * 8ull + lane4);
        res_hi = __ldg(in_cvs + l * 8ull + lane4 + 4u);
      }
      sh[qid][lane4] = res_lo;
      sh[qid][lane4 + 4u] = res_hi;
    }
  } else if (tid < next) {
    size_t l = base + (size_t)tid * 2ull;
    size_t r = l + 1ull;
    uint32_t res[8];
    const uint4* pl4 = reinterpret_cast<const uint4*>(in_cvs + l * 8ull);
    uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
    if (r >= base + (size_t)len) {
      res[0] = a0.x; res[1] = a0.y; res[2] = a0.z; res[3] = a0.w;
      res[4] = a1.x; res[5] = a1.y; res[6] = a1.z; res[7] = a1.w;
    } else {
      uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
      uint32_t m[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                        b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
      blake3_compress(key, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
  }
  __syncwarp(0xFFFFFFFFu);
  cur = next;

  // Wide levels (cur > 16 when QUAD_B3, else all levels) in scalar mode
  constexpr int kQuadCutoff = QUAD_B3 ? 16 : 1;
  while (cur > kQuadCutoff) {
    next = (cur + 1) >> 1;
    uint32_t res[8];
    if (tid < next) {
      int l = tid * 2, r = l + 1;
      if (r >= cur) {
#pragma unroll
        for (int i = 0; i < 8; ++i) res[i] = sh[l][i];
      } else {
        uint32_t m[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m[i] = sh[l][i];
          m[8 + i] = sh[r][i];
        }
        blake3_compress(key, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res);
      }
    }
    __syncwarp(0xFFFFFFFFu);
    if (tid < next) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
    __syncwarp(0xFFFFFFFFu);
    cur = next;
  }

  // Narrow levels (cur <= 16 -> next <= 8): 8 quads in 1 warp, 1 quad-pass/level!
  if constexpr (QUAD_B3) {
    if (cur > 1) {
      const int qid = tid >> 2;
      const uint32_t lane4 = uint32_t(tid) & 3u;
      const uint32_t key_lo = key[lane4];
      const uint32_t key_hi = key[lane4 + 4u];
      const uint32_t rot12 = b3_opaque_rot12();
      while (cur > 1) {
        next = (cur + 1) >> 1;
        const bool active = (qid < next);
        const int l = qid * 2, r = l + 1;
        const bool do_hash = active && (r < cur);
        uint32_t m[16];
        if (do_hash) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            m[i] = sh[l][i];
            m[8 + i] = sh[r][i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) m[i] = 0u;
        }
        uint32_t res_lo, res_hi;
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
        if (active && !do_hash) {
          res_lo = sh[l][lane4];
          res_hi = sh[l][lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (active) {
          sh[qid][lane4] = res_lo;
          sh[qid][lane4 + 4u] = res_hi;
        }
        __syncwarp(0xFFFFFFFFu);
        cur = next;
      }
    }
  }

  ops_pdl_launch_dependents();
  if (tid < 8) out_cvs[chunk_idx * 8ull + tid] = sh[0][tid];
}

// Multi-level 256x (8 Merkle levels) 4-warp reduction: reduces 256 contiguous CVs -> 1 CV in SMEM.
// When QUAD_B3=true, switches to 4-warp quad-lane for cur in (16, 64] and 1-warp quad-lane
// (__syncwarp(), zero __syncthreads()) for cur <= 16 (levels 4..7)!
// Caller guarantees n_in > 256 (so B3F_ROOT is never set at any level inside this kernel).
template <bool QUAD_B3>
__device__ __forceinline__ void merkle_reduce_chunk256_cta(
    const uint32_t* __restrict__ in_cvs, uint32_t* __restrict__ out_cvs,
    const uint32_t* __restrict__ key8, size_t n_in, size_t chunk_idx) {
  __shared__ uint32_t sh[128][9];  // 4608 B; stride 9 -> minimal/zero bank conflicts
  __shared__ uint32_t skey[8];
  const int tid = threadIdx.x;     // 0..127
  const size_t base = chunk_idx * 256ull;
  const int len = (int)((n_in - base < 256ull) ? (n_in - base) : 256ull);

  if (tid < 8) skey[tid] = __ldg(key8 + tid);
  __syncthreads();

  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = skey[i];

  ops_pdl_wait();

  if (len <= 1) {
    ops_pdl_launch_dependents();
    if (tid < 8) out_cvs[chunk_idx * 8ull + tid] = in_cvs[base * 8ull + tid];
    return;
  }

  int cur = len;
  int next = (cur + 1) >> 1;
  if (QUAD_B3 && cur <= 64) {
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = skey[lane4];
    const uint32_t key_hi = skey[lane4 + 4u];
    const bool active = (qid < next);
    const size_t l = base + (size_t)qid * 2ull;
    const size_t r = l + 1ull;
    const bool do_hash = active && (r < base + (size_t)len);
    uint32_t m[16];
    if (do_hash) {
      const uint4* pl4 = reinterpret_cast<const uint4*>(in_cvs + l * 8ull);
      uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
      uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
      m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
      m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
      m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
      m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) m[i] = 0u;
    }
    uint32_t res_lo, res_hi;
    blake3_compress_quad(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res_lo, res_hi);
    if (active) {
      if (!do_hash) {
        res_lo = __ldg(in_cvs + l * 8ull + lane4);
        res_hi = __ldg(in_cvs + l * 8ull + lane4 + 4u);
      }
      sh[qid][lane4] = res_lo;
      sh[qid][lane4 + 4u] = res_hi;
    }
  } else if (tid < next) {
    size_t l = base + (size_t)tid * 2ull;
    size_t r = l + 1ull;
    uint32_t res[8];
    const uint4* pl4 = reinterpret_cast<const uint4*>(in_cvs + l * 8ull);
    uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
    if (r >= base + (size_t)len) {
      res[0] = a0.x; res[1] = a0.y; res[2] = a0.z; res[3] = a0.w;
      res[4] = a1.x; res[5] = a1.y; res[6] = a1.z; res[7] = a1.w;
    } else {
      uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
      uint32_t m[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                        b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
      blake3_compress(key, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
  }
  __syncthreads();
  cur = next;

  constexpr int kQuadCutoff = QUAD_B3 ? 64 : 1;
  while (cur > kQuadCutoff) {
    next = (cur + 1) >> 1;
    uint32_t res[8];
    if (tid < next) {
      int l = tid * 2, r = l + 1;
      if (r >= cur) {
#pragma unroll
        for (int i = 0; i < 8; ++i) res[i] = sh[l][i];
      } else {
        uint32_t m[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m[i] = sh[l][i];
          m[8 + i] = sh[r][i];
        }
        blake3_compress(key, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res);
      }
    }
    __syncthreads();
    if (tid < next) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
    __syncthreads();
    cur = next;
  }

  if constexpr (QUAD_B3) {
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = skey[lane4];
    const uint32_t key_hi = skey[lane4 + 4u];
    const uint32_t rot12 = b3_opaque_rot12();
    // 4-warp quad-lane for cur in (16, 64] (next <= 32 quads)
    while (cur > 16) {
      next = (cur + 1) >> 1;
      const bool active = (qid < next);
      const int l = qid * 2, r = l + 1;
      const bool do_hash = active && (r < cur);
      uint32_t m[16];
      if (do_hash) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m[i] = sh[l][i];
          m[8 + i] = sh[r][i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = 0u;
      }
      uint32_t res_lo, res_hi;
      blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
      if (active && !do_hash) {
        res_lo = sh[l][lane4];
        res_hi = sh[l][lane4 + 4u];
      }
      __syncthreads();
      if (active) {
        sh[qid][lane4] = res_lo;
        sh[qid][lane4 + 4u] = res_hi;
      }
      __syncthreads();
      cur = next;
    }
    // Final levels cur <= 16 (next <= 8 quads) on Warp 0 ONLY with __syncwarp() (0 __syncthreads()!)
    if (tid < 32) {
      while (cur > 1) {
        next = (cur + 1) >> 1;
        const bool active = (qid < next);
        const int l = qid * 2, r = l + 1;
        const bool do_hash = active && (r < cur);
        uint32_t m[16];
        if (do_hash) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            m[i] = sh[l][i];
            m[8 + i] = sh[r][i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) m[i] = 0u;
        }
        uint32_t res_lo, res_hi;
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
        if (active && !do_hash) {
          res_lo = sh[l][lane4];
          res_hi = sh[l][lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (active) {
          sh[qid][lane4] = res_lo;
          sh[qid][lane4 + 4u] = res_hi;
        }
        __syncwarp(0xFFFFFFFFu);
        cur = next;
      }
      ops_pdl_launch_dependents();
      if (tid < 8) out_cvs[chunk_idx * 8ull + tid] = sh[0][tid];
    }
    return;
  }

  ops_pdl_launch_dependents();
  if (tid < 8) out_cvs[chunk_idx * 8ull + tid] = sh[0][tid];
}

template <bool QUAD_B3 = false>
__global__ void k_merkle_reduce_64(const uint32_t* __restrict__ in_cvs, uint32_t* __restrict__ out_cvs,
                                   const uint32_t* __restrict__ key8, size_t n_in) {
  merkle_reduce_chunk64_warp<QUAD_B3>(in_cvs, out_cvs, key8, n_in, (size_t)blockIdx.x);
}

template <bool QUAD_B3 = false>
__global__ void k_merkle_reduce_256(const uint32_t* __restrict__ in_cvs, uint32_t* __restrict__ out_cvs,
                                    const uint32_t* __restrict__ key8, size_t n_in) {
  merkle_reduce_chunk256_cta<QUAD_B3>(in_cvs, out_cvs, key8, n_in, (size_t)blockIdx.x);
}

template <bool QUAD_B3 = false>
__global__ void k_merkle_reduce_64_pair(const uint32_t* __restrict__ in_a, uint32_t* __restrict__ out_a,
                                        size_t na, size_t blocks_a,
                                        const uint32_t* __restrict__ in_b, uint32_t* __restrict__ out_b,
                                        size_t nb, const uint32_t* __restrict__ key8) {
  const size_t bx = (size_t)blockIdx.x;
  if (bx < blocks_a) {
    merkle_reduce_chunk64_warp<QUAD_B3>(in_a, out_a, key8, na, bx);
  } else {
    merkle_reduce_chunk64_warp<QUAD_B3>(in_b, out_b, key8, nb, bx - blocks_a);
  }
}

template <bool QUAD_B3 = false>
__global__ void k_merkle_reduce_256_pair(const uint32_t* __restrict__ in_a, uint32_t* __restrict__ out_a,
                                         size_t na, size_t blocks_a,
                                         const uint32_t* __restrict__ in_b, uint32_t* __restrict__ out_b,
                                         size_t nb, const uint32_t* __restrict__ key8) {
  const size_t bx = (size_t)blockIdx.x;
  if (bx < blocks_a) {
    merkle_reduce_chunk256_cta<QUAD_B3>(in_a, out_a, key8, na, bx);
  } else {
    merkle_reduce_chunk256_cta<QUAD_B3>(in_b, out_b, key8, nb, bx - blocks_a);
  }
}

// Single-block finalize for <= 256 nodes (Level 0 reads directly from GMEM, stride-9 SMEM).
template <bool QUAD_B3 = false>
__global__ void k_merkle_finish(const uint32_t* __restrict__ in_cvs, uint32_t* __restrict__ root_out,
                                const uint32_t* __restrict__ key8, int n_in) {
  __shared__ uint32_t sh[128][9];
  __shared__ uint32_t skey[8];
  const int tid = threadIdx.x;  // 0..127
  if (tid < 8) skey[tid] = __ldg(key8 + tid);
  __syncthreads();
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = skey[i];

  int cur = n_in;
  if (cur <= 1) {
    if (cur == 1 && tid < 8) root_out[tid] = in_cvs[tid];
    return;
  }

  int next = (cur + 1) >> 1;
  if (QUAD_B3 && cur <= 64) {
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = skey[lane4];
    const uint32_t key_hi = skey[lane4 + 4u];
    const bool active = (qid < next);
    const int l = qid * 2, r = l + 1;
    const bool do_hash = active && (r < cur);
    uint32_t m[16];
    if (do_hash) {
      const uint4* pl4 = reinterpret_cast<const uint4*>(in_cvs + l * 8);
      uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
      uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
      m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
      m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
      m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
      m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) m[i] = 0u;
    }
    uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
    uint32_t res_lo, res_hi;
    blake3_compress_quad(key_lo, key_hi, m, 0ull, 64u, flags, res_lo, res_hi);
    if (active) {
      if (!do_hash) {
        res_lo = __ldg(in_cvs + l * 8 + lane4);
        res_hi = __ldg(in_cvs + l * 8 + lane4 + 4u);
      }
      sh[qid][lane4] = res_lo;
      sh[qid][lane4 + 4u] = res_hi;
    }
  } else if (tid < next) {
    int l = tid * 2, r = l + 1;
    uint32_t res[8];
    const uint4* pl4 = reinterpret_cast<const uint4*>(in_cvs + l * 8);
    uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
    if (r >= cur) {
      res[0] = a0.x; res[1] = a0.y; res[2] = a0.z; res[3] = a0.w;
      res[4] = a1.x; res[5] = a1.y; res[6] = a1.z; res[7] = a1.w;
    } else {
      uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
      uint32_t m[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                        b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
      uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
      blake3_compress(key, m, 0ull, 64u, flags, res);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
  }
  __syncthreads();
  cur = next;

  constexpr int kQuadCutoff = QUAD_B3 ? 64 : 1;
  while (cur > kQuadCutoff) {
    next = (cur + 1) >> 1;
    uint32_t res[8];
    if (tid < next) {
      int l = tid * 2, r = l + 1;
      if (r >= cur) {
#pragma unroll
        for (int i = 0; i < 8; ++i) res[i] = sh[l][i];
      } else {
        uint32_t m[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m[i] = sh[l][i];
          m[8 + i] = sh[r][i];
        }
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        blake3_compress(key, m, 0ull, 64u, flags, res);
      }
    }
    __syncthreads();
    if (tid < next) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
    __syncthreads();
    cur = next;
  }

  if constexpr (QUAD_B3) {
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = skey[lane4];
    const uint32_t key_hi = skey[lane4 + 4u];
    const uint32_t rot12 = b3_opaque_rot12();
    while (cur > 16) {
      next = (cur + 1) >> 1;
      const bool active = (qid < next);
      const int l = qid * 2, r = l + 1;
      const bool do_hash = active && (r < cur);
      uint32_t m[16];
      if (do_hash) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          m[i] = sh[l][i];
          m[8 + i] = sh[r][i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = 0u;
      }
      uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
      uint32_t res_lo, res_hi;
      blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
      if (active && !do_hash) {
        res_lo = sh[l][lane4];
        res_hi = sh[l][lane4 + 4u];
      }
      __syncthreads();
      if (active) {
        sh[qid][lane4] = res_lo;
        sh[qid][lane4 + 4u] = res_hi;
      }
      __syncthreads();
      cur = next;
    }
    if (tid < 32) {
      while (cur > 1) {
        next = (cur + 1) >> 1;
        const bool active = (qid < next);
        const int l = qid * 2, r = l + 1;
        const bool do_hash = active && (r < cur);
        uint32_t m[16];
        if (do_hash) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            m[i] = sh[l][i];
            m[8 + i] = sh[r][i];
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) m[i] = 0u;
        }
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        uint32_t res_lo, res_hi;
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
        if (active && !do_hash) {
          res_lo = sh[l][lane4];
          res_hi = sh[l][lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (active) {
          sh[qid][lane4] = res_lo;
          sh[qid][lane4 + 4u] = res_hi;
        }
        __syncwarp(0xFFFFFFFFu);
        cur = next;
      }
      if (tid < 8) root_out[tid] = sh[0][tid];
    }
    return;
  }

  if (tid < 8) root_out[tid] = sh[0][tid];
}

// Fused dual-array Merkle leaf hashing in 1 grid (eliminates serial launch gap between codes & scales!).
__global__ void k_merkle_leaves_pair_1024(const uint8_t* __restrict__ data_a, size_t bytes_a, size_t leaves_a,
                                          uint32_t* __restrict__ out_a,
                                          const uint8_t* __restrict__ data_b, size_t bytes_b, size_t leaves_b,
                                          uint32_t* __restrict__ out_b,
                                          const uint32_t* __restrict__ key8) {
  size_t gidx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = leaves_a + leaves_b;
  if (gidx >= total) return;

  const bool is_b = (gidx >= leaves_a);
  const uint8_t* data = is_b ? data_b : data_a;
  const size_t num_bytes = is_b ? bytes_b : bytes_a;
  const size_t num_leaves = is_b ? leaves_b : leaves_a;
  const size_t leaf = is_b ? (gidx - leaves_a) : gidx;
  uint32_t* out_cvs = is_b ? out_b : out_a;

  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = key8[i];

  size_t base = leaf * 1024ull;
  bool single_leaf = (num_leaves == 1);

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    uint32_t m[16];
    size_t off = base + (size_t)blk * 64ull;
    if (off + 64ull <= num_bytes) {
      const uint4* p4 = reinterpret_cast<const uint4*>(data + off);
      uint4 v0 = p4[0], v1 = p4[1], v2 = p4[2], v3 = p4[3];
      m[0] = v0.x; m[1] = v0.y; m[2] = v0.z; m[3] = v0.w;
      m[4] = v1.x; m[5] = v1.y; m[6] = v1.z; m[7] = v1.w;
      m[8] = v2.x; m[9] = v2.y; m[10] = v2.z; m[11] = v2.w;
      m[12] = v3.x; m[13] = v3.y; m[14] = v3.z; m[15] = v3.w;
    } else {
#pragma unroll
      for (int w = 0; w < 16; ++w) m[w] = 0u;
      for (size_t j = 0; j < 64ull && off + j < num_bytes; ++j) {
        m[j >> 2] |= uint32_t(data[off + j]) << ((j & 3u) * 8u);
      }
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == 15) {
      flags |= B3F_CHUNK_END;
      if (single_leaf) flags |= B3F_ROOT;
    }
    blake3_compress(cv, m, (uint64_t)leaf, 64u, flags, cv);
  }

  uint32_t* dst = out_cvs + leaf * 8ull;
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = cv[i];
}

// Single-CTA (256 threads) fused dual Merkle finish + finalize_a_keys!
// Warps 0..3 (tid 0..127) reduce tree A (na <= 256) in sh_a[128][9],
// Warps 4..7 (tid 128..255) reduce tree B (nb <= 256) in sh_b[128][9] simultaneously.
// When QUAD_B3=true, all Merkle levels with cur <= 64 AND the 4-deep finalize_a_keys chain
// (HA -> seed_A0 -> seed_A1 -> noise_key_A || jackpot_key) run in 4-lane cooperative quad BLAKE3!
template <bool QUAD_B3 = false>
__global__ void k_merkle_finish_pair_and_finalize_a_keys(
    const uint32_t* __restrict__ in_a, int na, uint32_t* __restrict__ root_a,
    const uint32_t* __restrict__ in_b, int nb, uint32_t* __restrict__ root_b,
    const uint32_t* __restrict__ key8,
    const uint32_t* __restrict__ seed_b8,
    uint32_t m_rows, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* __restrict__ a_keys_out) {
  __shared__ uint32_t sh_a[128][9];
  __shared__ uint32_t sh_b[128][9];
  __shared__ uint32_t skey[8];
  __shared__ uint32_t sSeedA[8];

  const int tid = threadIdx.x;  // 0..255
  const bool is_b = (tid >= 128);
  const int ltid = tid & 127;   // 0..127
  const int qid = ltid >> 2;    // 0..31
  const uint32_t lane4 = uint32_t(ltid) & 3u;
  if (tid < 8) skey[tid] = __ldg(key8 + tid);
  __syncthreads();

  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = skey[i];
  const uint32_t key_lo = QUAD_B3 ? skey[lane4] : 0u;
  const uint32_t key_hi = QUAD_B3 ? skey[lane4 + 4u] : 0u;
  const uint32_t rot12 = QUAD_B3 ? b3_opaque_rot12() : 12u;

  // Wait for upstream leaf/reduce CVs, then immediately release dependent k_noisy_quant across the other 47 SMs
  // so it prefetches f_self/f_other & computes alpha/beta while this 1 CTA finishes Merkle root + finalize_a_keys!
  ops_pdl_wait();
  ops_pdl_launch_dependents();

  // Step 0: load from GMEM (or existing single-leaf root) into sh_a / sh_b
  {
    const uint32_t* in_ptr = is_b ? in_b : in_a;
    const uint32_t* root_ptr = is_b ? root_b : root_a;
    const int n = is_b ? nb : na;
    uint32_t (*sh_ptr)[9] = is_b ? sh_b : sh_a;
    if (n <= 1) {
      if (ltid < 8) sh_ptr[0][ltid] = root_ptr[ltid];
    } else if (QUAD_B3 && n <= 64) {
      int next = (n + 1) >> 1;
      bool active = (qid < next);
      int l = qid * 2, r = l + 1;
      bool do_hash = active && (r < n);
      uint32_t msg[16];
      if (do_hash) {
        const uint4* pl4 = reinterpret_cast<const uint4*>(in_ptr + l * 8);
        uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
        uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
        msg[0] = a0.x; msg[1] = a0.y; msg[2] = a0.z; msg[3] = a0.w;
        msg[4] = a1.x; msg[5] = a1.y; msg[6] = a1.z; msg[7] = a1.w;
        msg[8] = b0.x; msg[9] = b0.y; msg[10] = b0.z; msg[11] = b0.w;
        msg[12] = b1.x; msg[13] = b1.y; msg[14] = b1.z; msg[15] = b1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) msg[i] = 0u;
      }
      uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((n == 2) ? B3F_ROOT : 0u);
      uint32_t res_lo, res_hi;
      blake3_compress_quad_r12(key_lo, key_hi, msg, 0ull, 64u, flags, rot12, res_lo, res_hi);
      if (active) {
        if (!do_hash) {
          res_lo = __ldg(in_ptr + l * 8 + lane4);
          res_hi = __ldg(in_ptr + l * 8 + lane4 + 4u);
        }
        sh_ptr[qid][lane4] = res_lo;
        sh_ptr[qid][lane4 + 4u] = res_hi;
      }
    } else {
      int next = (n + 1) >> 1;
      if (ltid < next) {
        int l = ltid * 2, r = l + 1;
        uint32_t res[8];
        const uint4* pl4 = reinterpret_cast<const uint4*>(in_ptr + l * 8);
        uint4 a0 = __ldg(pl4 + 0), a1 = __ldg(pl4 + 1);
        if (r >= n) {
          res[0] = a0.x; res[1] = a0.y; res[2] = a0.z; res[3] = a0.w;
          res[4] = a1.x; res[5] = a1.y; res[6] = a1.z; res[7] = a1.w;
        } else {
          uint4 b0 = __ldg(pl4 + 2), b1 = __ldg(pl4 + 3);
          uint32_t msg[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                              b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((n == 2) ? B3F_ROOT : 0u);
          blake3_compress(key, msg, 0ull, 64u, flags, res);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sh_ptr[ltid][i] = res[i];
      }
    }
  }
  __syncthreads();

  int cur_a = (na > 1) ? ((na + 1) >> 1) : 1;
  int cur_b = (nb > 1) ? ((nb + 1) >> 1) : 1;
  int max_cur = (cur_a > cur_b) ? cur_a : cur_b;

  // Uniform-barrier loop so all 256 threads always hit every __syncthreads() unconditionally!
  while (max_cur > 1) {
    int my_cur = is_b ? cur_b : cur_a;
    int my_next = (my_cur + 1) >> 1;
    uint32_t (*my_sh)[9] = is_b ? sh_b : sh_a;
    const bool use_quad = QUAD_B3 && (my_cur > 1) && (my_cur <= 64);
    uint32_t res[8];
    uint32_t q_res_lo = 0u, q_res_hi = 0u;
    bool do_work = false;
    if (use_quad) {
      do_work = (qid < my_next);
      int l = qid * 2, r = l + 1;
      bool do_hash = do_work && (r < my_cur);
      uint32_t msg[16];
      if (do_hash) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          msg[i] = my_sh[l][i];
          msg[8 + i] = my_sh[r][i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) msg[i] = 0u;
      }
      uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((my_cur == 2) ? B3F_ROOT : 0u);
      blake3_compress_quad_r12(key_lo, key_hi, msg, 0ull, 64u, flags, rot12, q_res_lo, q_res_hi);
      if (do_work && !do_hash) {
        q_res_lo = my_sh[l][lane4];
        q_res_hi = my_sh[l][lane4 + 4u];
      }
    } else {
      do_work = (my_cur > 1) && (ltid < my_next);
      if (do_work) {
        int l = ltid * 2, r = l + 1;
        if (r >= my_cur) {
#pragma unroll
          for (int i = 0; i < 8; ++i) res[i] = my_sh[l][i];
        } else {
          uint32_t msg[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            msg[i] = my_sh[l][i];
            msg[8 + i] = my_sh[r][i];
          }
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((my_cur == 2) ? B3F_ROOT : 0u);
          blake3_compress(key, msg, 0ull, 64u, flags, res);
        }
      }
    }
    __syncthreads();
    if (do_work) {
      if (use_quad) {
        my_sh[qid][lane4] = q_res_lo;
        my_sh[qid][lane4 + 4u] = q_res_hi;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) my_sh[ltid][i] = res[i];
      }
    }
    __syncthreads();
    if (cur_a > 1) cur_a = (cur_a + 1) >> 1;
    if (cur_b > 1) cur_b = (cur_b + 1) >> 1;
    max_cur = (cur_a > cur_b) ? cur_a : cur_b;
  }

  // Write both roots to GMEM (needed for reuse_prev_a and B-side callers)
  if (!is_b && na > 1 && ltid < 8) root_a[ltid] = sh_a[0][ltid];
  if (is_b && nb > 1 && ltid < 8) root_b[ltid] = sh_b[0][ltid];

  // Fused finalize_a_keys: HA -> seed_A -> (noise_key_A || jackpot_key) in 4 serial compressions!
  if (a_keys_out != nullptr && tid < 32) {
    if constexpr (QUAD_B3) {
      uint32_t ha_msg[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ha_msg[i] = sh_a[0][i];
        ha_msg[8 + i] = sh_b[0][i];
      }
      uint32_t ha_lo, ha_hi;
      blake3_compress_quad_r12(key_lo, key_hi, ha_msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, rot12, ha_lo, ha_hi);
      if (qid == 0) {
        sSeedA[lane4] = ha_lo;
        sSeedA[lane4 + 4u] = ha_hi;
        a_keys_out->ha[lane4] = ha_lo;
        a_keys_out->ha[lane4 + 4u] = ha_hi;
      }
      __syncwarp(0xFFFFFFFFu);

      uint32_t m0[16], m1[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        m0[i] = sSeedA[i];
        m0[8 + i] = __ldg(seed_b8 + i);
        m1[i] = skey[i];
      }
      m1[8] = m_rows;
      m1[9] = uint32_t(hash_id_a) | ((h & 0xFFFFFFu) << 8);
      m1[10] = h >> 24;
      m1[11] = 0u; m1[12] = 0u; m1[13] = 0u; m1[14] = 0u; m1[15] = 0u;

      const uint32_t lm0 = 0u - (lane4 & 1u);
      const uint32_t lm1 = 0u - (lane4 >> 1);
      const uint32_t sk_lo = b3_quad_pick(0xEAE10F06u, 0x3BEB8204u, 0x7F92FB2Cu, 0xDDE5F7BCu, lm0, lm1);
      const uint32_t sk_hi = b3_quad_pick(0x92811148u, 0xCA5DB4FCu, 0xAE8FA534u, 0x999246C0u, lm0, lm1);
      uint32_t sa_lo, sa_hi;
      blake3_compress_quad_r12(sk_lo, sk_hi, m0, 0ull, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, rot12, sa_lo, sa_hi);
      blake3_compress_quad_r12(sa_lo, sa_hi, m1, 0ull, 41u, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, rot12, sa_lo, sa_hi);
      if (qid == 0) {
        a_keys_out->seed_a[lane4] = sa_lo;
        a_keys_out->seed_a[lane4 + 4u] = sa_hi;
      }

      // Parallel subkeys: Quad 0 -> noise_key_a ("pearl/v4/FP8/noise-line"), Quad 1 -> jackpot_key ("pearl/v4/FP8/jackpot")
      const bool is_jp = (qid == 1);
      uint32_t sub_m[16] = {
          0x72616570u, 0x34762F6Cu, 0x3850462Fu,
          is_jp ? 0x63616A2Fu : 0x696F6E2Fu,
          is_jp ? 0x746F706Bu : 0x6C2D6573u,
          is_jp ? 0u : 0x00656E69u,
          0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      uint32_t lbl_len = is_jp ? 20u : 23u;
      uint32_t sub_lo, sub_hi;
      blake3_compress_quad_r12(sa_lo, sa_hi, sub_m, 0ull, lbl_len, B3F_SINGLE_BLOCK_KEYED, rot12, sub_lo, sub_hi);
      if (qid == 0) {
        a_keys_out->noise_key_a[lane4] = sub_lo;
        a_keys_out->noise_key_a[lane4 + 4u] = sub_hi;
      } else if (qid == 1) {
        a_keys_out->jackpot_key[lane4] = sub_lo;
        a_keys_out->jackpot_key[lane4 + 4u] = sub_hi;
      }
    } else {
      if (tid == 0) {
        uint32_t ha_msg[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          ha_msg[i] = sh_a[0][i];
          ha_msg[8 + i] = sh_b[0][i];
        }
        uint32_t ha[8];
        blake3_compress(key, ha_msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, ha);

        uint32_t seed_a[8];
        blake3_seed_a_from_words(ha, seed_b8, key, m_rows, hash_id_a, h, seed_a);

#pragma unroll
        for (int i = 0; i < 8; ++i) {
          sSeedA[i] = seed_a[i];
          a_keys_out->ha[i] = ha[i];
          a_keys_out->seed_a[i] = seed_a[i];
        }
      }
      __syncwarp(0xFFFFFFFFu);

      if (tid == 0) {
        uint32_t noise_key_a[8];
        blake3_subkey_noise_line(sSeedA, noise_key_a);
#pragma unroll
        for (int i = 0; i < 8; ++i) a_keys_out->noise_key_a[i] = noise_key_a[i];
      } else if (tid == 1) {
        uint32_t jackpot_key[8];
        blake3_subkey_jackpot(sSeedA, jackpot_key);
#pragma unroll
        for (int i = 0; i < 8; ++i) a_keys_out->jackpot_key[i] = jackpot_key[i];
      }
    }
  }
}

// 2-thread GPU kernel: HA -> seed_A -> (noise_key_A || jackpot_key) (zero host sync, precomputed kSeedASubkey!)
__global__ void k_finalize_a_keys(const uint32_t* __restrict__ root_codes8,
                                  const uint32_t* __restrict__ root_scales8,
                                  const uint32_t* __restrict__ key_a8,
                                  const uint32_t* __restrict__ seed_b8,
                                  uint32_t m, uint8_t hash_id_a, uint32_t h,
                                  DeviceAKeys* __restrict__ out) {
  __shared__ uint32_t sSeedA[8];
  const int tid = threadIdx.x;
  ops_pdl_wait();
  ops_pdl_launch_dependents();
  if (tid == 0) {
    uint32_t key_a[8];
    uint32_t ha_msg[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      key_a[i] = __ldg(key_a8 + i);
      ha_msg[i] = __ldg(root_codes8 + i);
      ha_msg[8 + i] = __ldg(root_scales8 + i);
    }
    uint32_t ha[8];
    blake3_compress(key_a, ha_msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, ha);

    uint32_t seed_a[8];
    blake3_seed_a_from_words(ha, seed_b8, key_a, m, hash_id_a, h, seed_a);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sSeedA[i] = seed_a[i];
      out->ha[i] = ha[i];
      out->seed_a[i] = seed_a[i];
    }
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t noise_key_a[8];
    blake3_subkey_noise_line(sSeedA, noise_key_a);
#pragma unroll
    for (int i = 0; i < 8; ++i) out->noise_key_a[i] = noise_key_a[i];
  } else if (tid == 1) {
    uint32_t jackpot_key[8];
    blake3_subkey_jackpot(sSeedA, jackpot_key);
#pragma unroll
    for (int i = 0; i < 8; ++i) out->jackpot_key[i] = jackpot_key[i];
  }
}

// ============================================================================
// Noise Line Generator (bit-exact with zk-pow/src/v4/api/noise.rs)
// ============================================================================

__device__ __forceinline__ void generate_noise_line_32(
    const uint32_t noise_key[8], uint8_t side, uint8_t factor, uint32_t line_idx, uint8_t out_e4m3[32]) {
  uint32_t m[16] = {};
  m[0] = uint32_t(side) | (uint32_t(factor) << 8) | ((line_idx & 0xFFFFu) << 16);
  m[1] = line_idx >> 16;
  uint32_t w[8];
  blake3_compress(noise_key, m, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, w);

  int xs[32];
  uint32_t ssq = 0;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    uint32_t b = (w[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
    int mag = int(b & 0x7Fu) + 1;
    xs[i] = (b & 0x80u) ? -mag : mag;
    ssq += uint32_t(mag * mag);
  }
  uint32_t v = ssq * 1024u;  // <= 32 * 16384 * 1024 = 2^29
  uint32_t c = uint32_t(sqrtf(float(v)));
  while ((c + 1u) * (c + 1u) <= v) ++c;
  while (c * c > v) --c;
  float scale = rndb(8192.0f / rndb(float(c)));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    float val = rndb(float(xs[i]) * scale);
    out_e4m3[i] = f32_to_e4m3_rn(val);
  }
}

__global__ void k_generate_noise_lines(const uint32_t* __restrict__ noise_key8, uint8_t side, uint8_t factor,
                                       uint8_t* __restrict__ out, int num_lines) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_lines) return;
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = noise_key8[i];
  uint8_t line[32];
  generate_noise_line_32(key, side, factor, uint32_t(idx), line);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)idx * 32ull);
  const uint4* src = reinterpret_cast<const uint4*>(line);
  dst[0] = src[0];
  dst[1] = src[1];
}

// Coalesced dual-output noise line generator: writes both [K][32] row-major AND [K/64][32][64] tiled-transposed!
// 1 CTA (64 threads) per 64-line K-tile; runs once per 12 min in background prep_st.
__global__ void k_generate_noise_lines_tiled_t(const uint32_t* __restrict__ noise_key8, uint8_t side, uint8_t factor,
                                               uint8_t* __restrict__ out, uint8_t* __restrict__ out_tiled_t,
                                               int num_lines) {
  __shared__ alignas(16) uint8_t sTile[32][64];  // 2048 B: sTile[p][dk]
  const int dk = threadIdx.x;  // 0..63
  const int kt = blockIdx.x;
  const int idx = kt * 64 + dk;
  if (idx >= num_lines) return;

  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = __ldg(noise_key8 + i);
  uint8_t line[32];
  generate_noise_line_32(key, side, factor, uint32_t(idx), line);

  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)idx * 32ull);
  const uint4* src = reinterpret_cast<const uint4*>(line);
  dst[0] = src[0];
  dst[1] = src[1];

#pragma unroll
  for (int p = 0; p < 32; ++p) sTile[p][dk] = line[p];
  __syncthreads();

  // Coalesced 16B stores: 128 uint4s = 2 per thread into [kt][32][64]
  uint4* dst_t = reinterpret_cast<uint4*>(out_tiled_t + (size_t)kt * 2048ull);
  const uint4* src_t = reinterpret_cast<const uint4*>(&sTile[0][0]);
  dst_t[dk] = src_t[dk];
  dst_t[dk + 64] = src_t[dk + 64];
}

// ============================================================================
// Wave 2-P3: Roofline Fused Row-FP8 Prequant + Dual 1024-Byte Blake3 Merkle Leaves
// ============================================================================
// - Vectorized 16B (uint4) LDG.E.128 / STG.E.128 for row_fp8 & codes + 4B (uint32) STG.E.32 for scales
// - Half ue8m0 scale loads (2 consecutive 8-elem blocks share 1 ue8m0 byte)
// - Coherent L1/L2 scale-leaf read-back (after __threadfence_block + __syncthreads): eliminates sScales SMEM!
// - Streaming 256B-chunk sCodes_u4 for K in {2048, 5120}: 20 KB SMEM (4 CTAs/SM, 1 exact wave on M=3072!)
//   and 80 code leaves across Warps 0..2 + 20 scale leaves in parallel on Warp 3 (4x higher BLAKE3 parallelism!)
// - Zero SMEM bank conflicts on all STS.128 & LDS.128 via XOR swizzle (q ^ (c_leaf & 7))
// - 100% bit-exact partial last-CTA handling for ALL rows > 0 across K in {1280, 2048, 5120}

__device__ __forceinline__ uint4 ldg_coherent_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void stg_cs_u4(void* dst, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void prequant_block8_u2(
    uint2 raw, float a_scale, float inv_127, float min_amax,
    uint16_t& sc_h_out, uint32_t& p_lo_out, uint32_t& p_hi_out,
    float& ssq_acc, float& rmax_acc) {
  float f[8];
  e4m3x2_to_f32x2(uint16_t(raw.x), f[0], f[1]);
  e4m3x2_to_f32x2(uint16_t(raw.x >> 16), f[2], f[3]);
  e4m3x2_to_f32x2(uint16_t(raw.y), f[4], f[5]);
  e4m3x2_to_f32x2(uint16_t(raw.y >> 16), f[6], f[7]);
  float v[8];
  float bmax = min_amax;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[j] = f[j] * a_scale;
    bmax = fmaxf(bmax, fabsf(v[j]));
  }
  uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
  sc_h_out = sc_h;
  float sc = bf16_to_f32(sc_h);
  float inv_sc = __frcp_rn(sc);

  int b_ssq = 0;
  int b_amax = 0;
  uint32_t p_lo = 0, p_hi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float qf = rintf(__fmul_rn(v[j], inv_sc));
    int qi = max(-127, min(127, __float2int_rn(qf)));
    p_lo |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
    b_ssq += qi * qi;
    b_amax = max(b_amax, qi < 0 ? -qi : qi);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float qf = rintf(__fmul_rn(v[j + 4], inv_sc));
    int qi = max(-127, min(127, __float2int_rn(qf)));
    p_hi |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
    b_ssq += qi * qi;
    b_amax = max(b_amax, qi < 0 ? -qi : qi);
  }
  p_lo_out = p_lo;
  p_hi_out = p_hi;
  ssq_acc += float(b_ssq) * (sc * sc);
  rmax_acc = fmaxf(rmax_acc, float(b_amax) * fabsf(sc));
}

__device__ __forceinline__ void hash_scale_leaf_coherent(
    const uint16_t* __restrict__ scales, size_t bytes_s,
    size_t g_s_leaf, size_t total_s_leaves,
    const uint32_t sKey[8], uint32_t* __restrict__ out_s_cvs) {
  const bool single_s = (total_s_leaves == 1ull);
  const size_t base = g_s_leaf * 1024ull;
  const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(scales);

  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = sKey[i];

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    uint32_t m[16];
    const size_t off = base + (size_t)blk * 64ull;
    if (off + 64ull <= bytes_s) {
      uint4 v0 = ldg_coherent_u4(sc_bytes + off + 0ull);
      uint4 v1 = ldg_coherent_u4(sc_bytes + off + 16ull);
      uint4 v2 = ldg_coherent_u4(sc_bytes + off + 32ull);
      uint4 v3 = ldg_coherent_u4(sc_bytes + off + 48ull);
      m[0] = v0.x; m[1] = v0.y; m[2] = v0.z; m[3] = v0.w;
      m[4] = v1.x; m[5] = v1.y; m[6] = v1.z; m[7] = v1.w;
      m[8] = v2.x; m[9] = v2.y; m[10] = v2.z; m[11] = v2.w;
      m[12] = v3.x; m[13] = v3.y; m[14] = v3.z; m[15] = v3.w;
    } else {
#pragma unroll
      for (int w = 0; w < 16; ++w) m[w] = 0u;
      const volatile uint8_t* vsc = reinterpret_cast<const volatile uint8_t*>(sc_bytes);
      for (size_t j = 0; j < 64ull && off + j < bytes_s; ++j) {
        m[j >> 2] |= uint32_t(vsc[off + j]) << ((j & 3u) * 8u);
      }
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == 15) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress(cv, m, (uint64_t)g_s_leaf, 64u, flags, cv);
  }

  uint4* dst4 = reinterpret_cast<uint4*>(out_s_cvs + g_s_leaf * 8ull);
  dst4[0] = make_uint4(cv[0], cv[1], cv[2], cv[3]);
  dst4[1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
}

__device__ __forceinline__ void hash_scale_leaf_coherent_quad(
    const uint16_t* __restrict__ scales, size_t bytes_s,
    size_t g_s_leaf, size_t total_s_leaves, bool active,
    uint32_t key_lo, uint32_t key_hi, uint32_t* __restrict__ out_s_cvs) {
  const uint32_t lane4 = uint32_t(threadIdx.x) & 3u;
  const bool single_s = (total_s_leaves == 1ull);
  const size_t base = g_s_leaf * 1024ull;
  const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(scales);

  uint32_t cv_lo = key_lo;
  uint32_t cv_hi = key_hi;
  const uint32_t rot12 = b3_opaque_rot12();

#pragma unroll 1
  for (int blk = 0; blk < 16; ++blk) {
    uint32_t w[16] = {};
    if (active) {
      const size_t off = base + (size_t)blk * 64ull;
      if (off + 64ull <= bytes_s) {
        uint4 v0 = ldg_coherent_u4(sc_bytes + off + 0ull);
        uint4 v1 = ldg_coherent_u4(sc_bytes + off + 16ull);
        uint4 v2 = ldg_coherent_u4(sc_bytes + off + 32ull);
        uint4 v3 = ldg_coherent_u4(sc_bytes + off + 48ull);
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
        w[8] = v2.x; w[9] = v2.y; w[10] = v2.z; w[11] = v2.w;
        w[12] = v3.x; w[13] = v3.y; w[14] = v3.z; w[15] = v3.w;
      } else {
        const volatile uint8_t* vsc = reinterpret_cast<const volatile uint8_t*>(sc_bytes);
        for (size_t j = 0; j < 64ull && off + j < bytes_s; ++j) {
          w[j >> 2] |= uint32_t(vsc[off + j]) << ((j & 3u) * 8u);
        }
      }
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == 15) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress_quad_r12(cv_lo, cv_hi, w, (uint64_t)g_s_leaf, 64u, flags, rot12, cv_lo, cv_hi);
  }

  if (active) {
    uint32_t* dst = out_s_cvs + g_s_leaf * 8ull;
    dst[lane4] = cv_lo;
    dst[lane4 + 4u] = cv_hi;
  }
}

// Streaming 256B-chunk fused prequant + dual Merkle leaves for K % 1024 == 0 (K = 5120, RTILE = 16; K = 2048, RTILE = 32).
// - sCodes_u4 = C_LEAVES * 256 B (20 KB for <16,5120> -> 4 CTAs/SM = 1 exact wave on M=3072; 16 KB for <32,2048> -> 6 CTAs/SM!)
// - Zero sScales SMEM (Warp 3 hashes all S_LEAVES coherently from L1/L2 in parallel with Warps 0..2 on ch == 3!)
// - Optional QUAD_B3=true (PEARL_PF_QUAD_B3=1): 32 quads (all 4 warps) cooperate on code & scale leaves,
//   cutting register pressure and eliminating the ch == 3 Warp-3 scale-leaf tail bottleneck!
template <int RTILE, int K, bool QUAD_B3 = false>
__global__ __launch_bounds__(128, 4)
void k_prequant_row_fp8_merkle_stream(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out,
    const uint32_t* __restrict__ key8,
    uint32_t* __restrict__ out_c_cvs, size_t total_c_leaves,
    uint32_t* __restrict__ out_s_cvs, size_t total_s_leaves,
    int rows) {
  static_assert((K % 1024) == 0, "K must be multiple of 1024 for streaming leaf kernel");
  static_assert((RTILE % 16) == 0, "RTILE must be multiple of 16");
  constexpr int LEAVES_PER_ROW = K / 1024;
  constexpr int C_LEAVES = RTILE * LEAVES_PER_ROW;
  constexpr int S_LEAVES = (RTILE * (K / 4)) / 1024;
  static_assert(C_LEAVES <= 96, "C_LEAVES must fit in Warps 0..2");
  static_assert(S_LEAVES <= 32, "S_LEAVES must fit in Warp 3");
  constexpr int K32 = K >> 5;
  constexpr int R_ITERS = RTILE / 16;
  constexpr int CHUNK_U4 = 16;  // 256 bytes = 4 BLAKE3 blocks per streaming chunk
  constexpr int C_Q_ITERS = (C_LEAVES + 31) / 32;

  __shared__ alignas(16) uint4 sCodes_u4[C_LEAVES * CHUNK_U4];
  __shared__ uint32_t sKey[8];

  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3
  const int qid = tid >> 2;     // 0..31
  const uint32_t lane4 = uint32_t(tid) & 3u;
  if (tid < 8) sKey[tid] = __ldg(key8 + tid);
  __syncthreads();
  ops_pdl_wait();

  const int row_base = blockIdx.x * RTILE;
  const size_t my_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)tid;
  const bool c_active = (tid < C_LEAVES) && (my_c_leaf < total_c_leaves);
  const bool single_c = (total_c_leaves == 1ull);

  uint32_t c_cv[QUAD_B3 ? 1 : 8];
  uint32_t c_cv_lo[QUAD_B3 ? C_Q_ITERS : 1];
  uint32_t c_cv_hi[QUAD_B3 ? C_Q_ITERS : 1];
  const uint32_t key_lo = QUAD_B3 ? sKey[lane4] : 0u;
  const uint32_t key_hi = QUAD_B3 ? sKey[lane4 + 4u] : 0u;
  const uint32_t rot12 = QUAD_B3 ? b3_opaque_rot12() : 12u;
  if constexpr (QUAD_B3) {
#pragma unroll
    for (int ci = 0; ci < C_Q_ITERS; ++ci) {
      c_cv_lo[ci] = key_lo;
      c_cv_hi[ci] = key_hi;
    }
  } else {
    if (c_active) {
#pragma unroll
      for (int i = 0; i < 8; ++i) c_cv[i] = sKey[i];
    }
  }

  float r_ssq[R_ITERS];
  float r_amax[R_ITERS];
#pragma unroll
  for (int rs = 0; rs < R_ITERS; ++rs) {
    r_ssq[rs] = 0.0f;
    r_amax[rs] = 0.0f;
  }

  const int lrow_base = tid >> 3;  // 0..15 (16 rows processed concurrently, 8 lanes/row = 128B full L2 line!)
  const int lane8 = tid & 7;       // 0..7
  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

#pragma unroll 1
  for (int ch = 0; ch < 4; ++ch) {
#pragma unroll
    for (int rs = 0; rs < R_ITERS; ++rs) {
      const int lrow = rs * 16 + lrow_base;
      const int grow = row_base + lrow;
      if (grow < rows) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)grow * K);
        const uint8_t* sc_row = ue8m0_row + (size_t)grow * K32;
        uint4* gc_row4 = reinterpret_cast<uint4*>(codes + (size_t)grow * K);
        uint32_t* gs_row2 = reinterpret_cast<uint32_t*>(scales + (size_t)grow * (K >> 3));

#pragma unroll
        for (int lir = 0; lir < LEAVES_PER_ROW; ++lir) {
          const int c_leaf = lrow * LEAVES_PER_ROW + lir;
          const int swiz = c_leaf & 7;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int q = h * 8 + lane8;
            const int u4_idx = lir * 64 + ch * 16 + q;
            uint4 raw = __ldg(x_row4 + u4_idx);
            uint8_t s_byte = __ldg(sc_row + (u4_idx >> 1));
            float a_scale = __uint_as_float(uint32_t(s_byte) << 23);

            uint16_t sc_h0, sc_h1;
            uint32_t p0_lo, p0_hi, p1_lo, p1_hi;
            prequant_block8_u2(make_uint2(raw.x, raw.y), a_scale, inv_127, min_amax,
                               sc_h0, p0_lo, p0_hi, r_ssq[rs], r_amax[rs]);
            prequant_block8_u2(make_uint2(raw.z, raw.w), a_scale, inv_127, min_amax,
                               sc_h1, p1_lo, p1_hi, r_ssq[rs], r_amax[rs]);

            uint4 packed_u4 = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);
            gc_row4[u4_idx] = packed_u4;
            gs_row2[u4_idx] = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
            sCodes_u4[c_leaf * CHUNK_U4 + (q ^ swiz)] = packed_u4;
          }
        }
      }
    }

    if (ch == 3) __threadfence_block();
    __syncthreads();
    if (ch == 3) ops_pdl_launch_dependents();

    if constexpr (QUAD_B3) {
#pragma unroll
      for (int ci = 0; ci < C_Q_ITERS; ++ci) {
        if (ci * 32 + (wid << 3) < C_LEAVES) {
          const int c_local = ci * 32 + qid;
          const size_t q_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
          const bool c_act = (c_local < C_LEAVES) && (q_c_leaf < total_c_leaves);
          const int safe_local = c_act ? c_local : 0;
          const uint4* src_u4 = sCodes_u4 + safe_local * CHUNK_U4;
          const int swiz = safe_local & 7;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int qbase = b << 2;
            uint4 v0 = src_u4[(qbase + 0) ^ swiz];
            uint4 v1 = src_u4[(qbase + 1) ^ swiz];
            uint4 v2 = src_u4[(qbase + 2) ^ swiz];
            uint4 v3 = src_u4[(qbase + 3) ^ swiz];
            uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                              v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
            const int blk = ch * 4 + b;
            uint32_t flags = B3F_KEYED_HASH;
            if (blk == 0) flags |= B3F_CHUNK_START;
            if (blk == 15) {
              flags |= B3F_CHUNK_END;
              if (single_c) flags |= B3F_ROOT;
            }
            blake3_compress_quad_r12(c_cv_lo[ci], c_cv_hi[ci], m, (uint64_t)q_c_leaf, 64u, flags, rot12,
                                     c_cv_lo[ci], c_cv_hi[ci]);
          }
          if (ch == 3 && c_act) {
            uint32_t* dst = out_c_cvs + q_c_leaf * 8ull;
            dst[lane4] = c_cv_lo[ci];
            dst[lane4 + 4u] = c_cv_hi[ci];
          }
        }
      }
      if (ch == 3) {
        // Reverse warp order (Warps 3, 2, 1, 0) overlaps scale leaves on Warps 2..3
        // with ci == 2 code leaves on Warps 0..1 when C_LEAVES == 80!
        const int r_wid = 3 - wid;
        if ((r_wid << 3) < S_LEAVES) {
          const int s_local = (r_wid << 3) + (qid & 7);
          const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)s_local;
          const bool s_act = (s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
          const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
          hash_scale_leaf_coherent_quad(scales, bytes_s, g_s_leaf, total_s_leaves, s_act, key_lo, key_hi, out_s_cvs);
        }
      }
    } else {
      if (c_active) {
        const uint4* src_u4 = sCodes_u4 + tid * CHUNK_U4;
        const int swiz = tid & 7;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int qbase = b << 2;
          uint4 v0 = src_u4[(qbase + 0) ^ swiz];
          uint4 v1 = src_u4[(qbase + 1) ^ swiz];
          uint4 v2 = src_u4[(qbase + 2) ^ swiz];
          uint4 v3 = src_u4[(qbase + 3) ^ swiz];
          uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
          const int blk = ch * 4 + b;
          uint32_t flags = B3F_KEYED_HASH;
          if (blk == 0) flags |= B3F_CHUNK_START;
          if (blk == 15) {
            flags |= B3F_CHUNK_END;
            if (single_c) flags |= B3F_ROOT;
          }
          blake3_compress(c_cv, m, (uint64_t)my_c_leaf, 64u, flags, c_cv);
        }
        if (ch == 3) {
          uint4* dst4 = reinterpret_cast<uint4*>(out_c_cvs + my_c_leaf * 8ull);
          dst4[0] = make_uint4(c_cv[0], c_cv[1], c_cv[2], c_cv[3]);
          dst4[1] = make_uint4(c_cv[4], c_cv[5], c_cv[6], c_cv[7]);
        }
      } else if (ch == 3 && tid >= 96 && tid < 96 + S_LEAVES) {
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)(tid - 96);
        if (g_s_leaf < total_s_leaves) {
          const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
          hash_scale_leaf_coherent(scales, bytes_s, g_s_leaf, total_s_leaves, sKey, out_s_cvs);
        }
      }
    }

    if (ch < 3) __syncthreads();
  }

#pragma unroll
  for (int rs = 0; rs < R_ITERS; ++rs) {
    float ssq = r_ssq[rs];
    float rmax = r_amax[rs];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off, 8);
      rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off, 8));
    }
    const int grow = row_base + rs * 16 + lrow_base;
    if (lane8 == 0 && grow < rows) {
      sumsq_out[grow] = ssq;
      amax_out[grow] = rmax;
    }
  }
}

// Non-streaming fused prequant + dual Merkle leaves for K % 1024 != 0 (e.g., K = 1280, RTILE = 32):
// - 16 lanes/row (100% lane efficiency on K=1280: 80 uint4s / 16 = 5 exact iters, 256B coalesced LDG.128/STG.128!)
// - Zero sScales SMEM (40 KB sCodes_u4 -> 2 CTAs/SM = 1 exact wave on M=3072; Warps 0..1 codes || Warp 2 scales!)
// - Optional QUAD_B3=true (PEARL_PF_QUAD_B3=1): quad-lane BLAKE3 runs codes & scales with zero SMEM/GMEM
//   intra-warp divergence (1 single pass for <16,1280> & <8,2048>, 2 passes for <32,1280> & <8,5120>)!
template <int RTILE, int K, bool QUAD_B3 = false>
__global__ __launch_bounds__(128, 2)
void k_prequant_row_fp8_merkle_leaves(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out,
    const uint32_t* __restrict__ key8,
    uint32_t* __restrict__ out_c_cvs, size_t total_c_leaves,
    uint32_t* __restrict__ out_s_cvs, size_t total_s_leaves,
    int rows) {
  static_assert((RTILE % 8) == 0, "RTILE must be multiple of 8");
  static_assert((K % 256) == 0, "K must be multiple of 256 (16 uint4s)");
  static_assert((RTILE * K) % 1024 == 0, "RTILE*K must be multiple of 1024");
  static_assert((RTILE * (K / 4)) % 1024 == 0, "RTILE*(K/4) must be multiple of 1024");
  constexpr int NBLOCKS16 = K >> 4;
  constexpr int K32 = K >> 5;
  constexpr int C_LEAVES = (RTILE * K) / 1024;
  constexpr int S_LEAVES = (RTILE * (K / 4)) / 1024;
  static_assert(C_LEAVES <= 64, "C_LEAVES must fit in Warps 0..1");
  static_assert(S_LEAVES <= 32, "S_LEAVES must fit in Warp 2");

  __shared__ alignas(16) uint4 sCodes_u4[C_LEAVES * 64];
  __shared__ uint32_t sKey[8];

  const int tid = threadIdx.x;  // 0..127
  const int lrow_base = tid >> 4;  // 0..7 (8 rows concurrently, 16 lanes/row = 256B!)
  const int lane16 = tid & 15;     // 0..15
  if (tid < 8) sKey[tid] = __ldg(key8 + tid);

  const int row_base = blockIdx.x * RTILE;
  if (row_base + RTILE > rows) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < C_LEAVES * 64; i += 128) sCodes_u4[i] = z4;
    __syncthreads();
  }
  ops_pdl_wait();

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

#pragma unroll
  for (int rs = 0; rs < RTILE / 8; ++rs) {
    const int lrow = rs * 8 + lrow_base;
    const int grow = row_base + lrow;
    float ssq = 0.0f;
    float rmax = 0.0f;
    if (grow < rows) {
      const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)grow * K);
      const uint8_t* sc_row = ue8m0_row + (size_t)grow * K32;
      uint4* gc_row4 = reinterpret_cast<uint4*>(codes + (size_t)grow * K);
      uint32_t* gs_row2 = reinterpret_cast<uint32_t*>(scales + (size_t)grow * (K >> 3));

      for (int u4_idx = lane16; u4_idx < NBLOCKS16; u4_idx += 16) {
        uint4 raw = __ldg(x_row4 + u4_idx);
        uint8_t s_byte = __ldg(sc_row + (u4_idx >> 1));
        float a_scale = __uint_as_float(uint32_t(s_byte) << 23);

        uint16_t sc_h0, sc_h1;
        uint32_t p0_lo, p0_hi, p1_lo, p1_hi;
        prequant_block8_u2(make_uint2(raw.x, raw.y), a_scale, inv_127, min_amax,
                           sc_h0, p0_lo, p0_hi, ssq, rmax);
        prequant_block8_u2(make_uint2(raw.z, raw.w), a_scale, inv_127, min_amax,
                           sc_h1, p1_lo, p1_hi, ssq, rmax);

        uint4 packed_u4 = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);
        gc_row4[u4_idx] = packed_u4;
        gs_row2[u4_idx] = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);

        const int u4_global = lrow * NBLOCKS16 + u4_idx;
        const int c_leaf = u4_global >> 6;
        const int c_in = u4_global & 63;
        const int cq = c_in ^ (c_leaf & 7);
        sCodes_u4[c_leaf * 64 + cq] = packed_u4;
      }
    }

#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off, 16);
      rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off, 16));
    }
    if (lane16 == 0 && grow < rows) {
      sumsq_out[grow] = ssq;
      amax_out[grow] = rmax;
    }
  }

  __threadfence_block();
  __syncthreads();
  ops_pdl_launch_dependents();

  if constexpr (QUAD_B3) {
    const int wid = tid >> 5;
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = sKey[lane4];
    const uint32_t key_hi = sKey[lane4 + 4u];
    const uint32_t rot12 = b3_opaque_rot12();
    const bool single_c = (total_c_leaves == 1ull);

    auto hash_code_leaf_quad = [&](int c_local) {
      const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
      const bool active = (c_local < C_LEAVES) && (g_leaf < total_c_leaves);
      const int safe_local = active ? c_local : 0;
      const uint4* src_u4 = sCodes_u4 + safe_local * 64;
      const int swiz = safe_local & 7;
      uint32_t cv_lo = key_lo;
      uint32_t cv_hi = key_hi;
#pragma unroll 1
      for (int blk = 0; blk < 16; ++blk) {
        const int qbase = blk << 2;
        uint4 v0 = src_u4[(qbase + 0) ^ swiz];
        uint4 v1 = src_u4[(qbase + 1) ^ swiz];
        uint4 v2 = src_u4[(qbase + 2) ^ swiz];
        uint4 v3 = src_u4[(qbase + 3) ^ swiz];
        uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                          v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        uint32_t flags = B3F_KEYED_HASH;
        if (blk == 0) flags |= B3F_CHUNK_START;
        if (blk == 15) {
          flags |= B3F_CHUNK_END;
          if (single_c) flags |= B3F_ROOT;
        }
        blake3_compress_quad_r12(cv_lo, cv_hi, m, (uint64_t)g_leaf, 64u, flags, rot12, cv_lo, cv_hi);
      }
      if (active) {
        uint32_t* dst = out_c_cvs + g_leaf * 8ull;
        dst[lane4] = cv_lo;
        dst[lane4 + 4u] = cv_hi;
      }
    };

    constexpr int C_LAST_BASE = ((C_LEAVES - 1) / 32) * 32;
    constexpr int C_LAST_WARPS = ((C_LEAVES - C_LAST_BASE) + 7) / 8;
    constexpr bool PARALLEL_SCALES = ((4 - C_LAST_WARPS) * 8 >= S_LEAVES);

    // Full 32-quad passes for code leaves (0 iterations when C_LEAVES <= 32)
    for (int c_base = 0; c_base < C_LAST_BASE; c_base += 32) {
      hash_code_leaf_quad(c_base + qid);
    }
    // Final pass: Warps 0..C_LAST_WARPS-1 hash remaining code leaves; unused warps hash scales in parallel!
    if (wid < C_LAST_WARPS) {
      hash_code_leaf_quad(C_LAST_BASE + qid);
    } else if constexpr (PARALLEL_SCALES) {
      const int s_wid = wid - C_LAST_WARPS;
      if ((s_wid << 3) < S_LEAVES) {
        const int s_local = (s_wid << 3) + (qid & 7);
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)s_local;
        const bool s_act = (s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
        const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
        hash_scale_leaf_coherent_quad(scales, bytes_s, g_s_leaf, total_s_leaves, s_act, key_lo, key_hi, out_s_cvs);
      }
    }
    if constexpr (!PARALLEL_SCALES) {
      if ((wid << 3) < S_LEAVES) {
        const int s_local = qid;
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)s_local;
        const bool s_act = (s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
        const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
        hash_scale_leaf_coherent_quad(scales, bytes_s, g_s_leaf, total_s_leaves, s_act, key_lo, key_hi, out_s_cvs);
      }
    }
    return;
  }

  if (tid < C_LEAVES) {
    const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)tid;
    if (g_leaf < total_c_leaves) {
      const bool single_leaf = (total_c_leaves == 1ull);
      const uint4* src_u4 = sCodes_u4 + tid * 64;
      const int swiz = tid & 7;

      uint32_t cv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) cv[i] = sKey[i];

#pragma unroll 1
      for (int blk = 0; blk < 16; ++blk) {
        const int qbase = blk << 2;
        uint4 v0 = src_u4[(qbase + 0) ^ swiz];
        uint4 v1 = src_u4[(qbase + 1) ^ swiz];
        uint4 v2 = src_u4[(qbase + 2) ^ swiz];
        uint4 v3 = src_u4[(qbase + 3) ^ swiz];
        uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                          v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        uint32_t flags = B3F_KEYED_HASH;
        if (blk == 0) flags |= B3F_CHUNK_START;
        if (blk == 15) {
          flags |= B3F_CHUNK_END;
          if (single_leaf) flags |= B3F_ROOT;
        }
        blake3_compress(cv, m, (uint64_t)g_leaf, 64u, flags, cv);
      }

      uint4* dst4 = reinterpret_cast<uint4*>(out_c_cvs + g_leaf * 8ull);
      dst4[0] = make_uint4(cv[0], cv[1], cv[2], cv[3]);
      dst4[1] = make_uint4(cv[4], cv[5], cv[6], cv[7]);
    }
  } else if (tid >= 64 && tid < 64 + S_LEAVES) {
    const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)(tid - 64);
    if (g_s_leaf < total_s_leaves) {
      const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
      hash_scale_leaf_coherent(scales, bytes_s, g_s_leaf, total_s_leaves, sKey, out_s_cvs);
    }
  }
}

// ============================================================================
// Wave 2-P3: Warp-Independent BK=128 Roofline NoisyQuant (side == 0, TC_PEEL_A)
// ============================================================================
// - Each warp independently owns 16 rows (BM = WARPS * 16 = 64 for 4 warps -> 48 CTAs = 1 CTA/SM on M=3072)
// - ZERO sCodes, ZERO sScales, ZERO sPrime in SMEM! Direct register LDG.E.128 (codes) + LDG.E.64 (32B sector scales)
//   + software-pipelined prefetch + 4-SHFL in-register transpose + streaming STG.E.128.CS (preserves 24 MB L2!)
// - BK = 128 -> ONLY 1 __syncthreads() per 128 cols (40 barriers vs 160 on K=5120 = 4x fewer barriers!)
// - 4x less F_self/F_other L2 traffic (15.4 MB vs 61.4 MB) + 4x faster E-line generation across all 4 warps
// - Fast in-register 4x4 byte transpose for !FO_TILED_T too (zero scalar LDS.U8 in inner loop!)
// - 100% BIT-EXACT vs k_noisy_quant_sm121_impl (identical E, alpha, beta, strip rewrite, exact K-order A'@F_B!)
__device__ __forceinline__ void transpose4x4_u32_lanes(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, int t) {
  const bool t1 = (t & 1) != 0;
  uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, t1 ? a0 : a1, 1);
  uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, t1 ? a2 : a3, 1);
  uint32_t b0 = t1 ? s0 : a0;
  uint32_t b1 = t1 ? a1 : s0;
  uint32_t b2 = t1 ? s1 : a2;
  uint32_t b3 = t1 ? a3 : s1;

  const bool t2 = (t & 2) != 0;
  uint32_t u0 = __shfl_xor_sync(0xFFFFFFFFu, t2 ? b0 : b2, 2);
  uint32_t u1 = __shfl_xor_sync(0xFFFFFFFFu, t2 ? b1 : b3, 2);
  a0 = t2 ? u0 : b0;
  a1 = t2 ? u1 : b1;
  a2 = t2 ? b2 : u0;
  a3 = t2 ? b3 : u1;
}

// Blackwell sm_121a packed f32x2 & register-direct peel helpers for NoisyQuant:
//   - nq_f32x2_mul_rn: 2x IEEE-754 mul.rn.f32 per instruction (bit-identical to scalar __fmul_rn)
//   - nq_dequant_scale_noise_f32x2: magic-bias int8->f32 + mul.rn.f32x2 + fma.rn.f32x2 (100% bit-exact!)
//   - e4m3x2_to_f16x2_u32 + mma_m16n8k16_f16: optional register-direct F16 peel (PEARL_NQ_F16_PEEL=1)
__device__ __forceinline__ void nq_f32x2_mul_rn(
    float& o0, float& o1, float a0, float a1, float b0, float b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("{\n\t"
      ".reg .b64 pa, pb, pd;\n\t"
      "mov.b64 pa, {%2, %3};\n\t"
      "mov.b64 pb, {%4, %5};\n\t"
      "mul.rn.f32x2 pd, pa, pb;\n\t"
      "mov.b64 {%0, %1}, pd;\n\t"
      "}\n"
      : "=f"(o0), "=f"(o1)
      : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
#else
  o0 = __fmul_rn(a0, b0);
  o1 = __fmul_rn(a1, b1);
#endif
}

__device__ __forceinline__ void nq_dequant_scale_noise_f32x2(
    float& x0, float& x1,
    uint32_t b0_bits, uint32_t b1_bits,
    float coeff, float beta, float n0, float n1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  const uint64_t neg_magic_x2 = 0xCB000080CB000080ull;  // {-8388736.0f, -8388736.0f} = -(2^23 + 128)
  asm("{\n\t"
      ".reg .b64 pb, pm, pq, pc, ps, pbeta, pn, px;\n\t"
      "mov.b64 pb, {%2, %3};\n\t"
      "mov.b64 pm, %8;\n\t"
      "add.rn.f32x2 pq, pb, pm;\n\t"
      "mov.b64 pc, {%4, %4};\n\t"
      "mul.rn.f32x2 ps, pc, pq;\n\t"
      "mov.b64 pbeta, {%5, %5};\n\t"
      "mov.b64 pn, {%6, %7};\n\t"
      "fma.rn.f32x2 px, pbeta, pn, ps;\n\t"
      "mov.b64 {%0, %1}, px;\n\t"
      "}\n"
      : "=f"(x0), "=f"(x1)
      : "r"(b0_bits), "r"(b1_bits), "f"(coeff), "f"(beta), "f"(n0), "f"(n1), "l"(neg_magic_x2));
#else
  float q0 = __uint_as_float(b0_bits) - 8388736.0f;
  float q1 = __uint_as_float(b1_bits) - 8388736.0f;
  x0 = __fmaf_rn(beta, n0, __fmul_rn(coeff, q0));
  x1 = __fmaf_rn(beta, n1, __fmul_rn(coeff, q1));
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t pair) {
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(pair));
  return f16x2;
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

template <int WARPS, bool FO_TILED_T, bool USE_F32X2 = true, bool USE_F16_PEEL = false>
__global__ __launch_bounds__(WARPS * 32, (WARPS == 4) ? 3 : 4)
void k_noisy_quant_tc_peel_a_bk128(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const float* __restrict__ sumsq, const float* __restrict__ amax,
    const uint32_t* __restrict__ noise_key8, uint8_t side,
    const uint8_t* __restrict__ f_self,   // K x 32 FP8 E4M3
    const uint8_t* __restrict__ f_other,  // K x 32 or [K/64][32][64] FP8 E4M3
    uint8_t* __restrict__ prime_out,      // rows x K FP8 E4M3
    uint8_t* __restrict__ e_out,          // rows x 32 FP8 E4M3 (nullable)
    float* __restrict__ inv_alpha_out,    // rows (nullable)
    __nv_bfloat16* __restrict__ peel_out, // rows x 64 bf16
    int rows, int k) {
  constexpr int NTHREADS = WARPS * 32;
  constexpr int BM = WARPS * 16;

  const int cta_row0 = blockIdx.x * BM;
  if (cta_row0 >= rows) return;

  const int tid = threadIdx.x;  // 0 .. NTHREADS-1
  const int wid = tid >> 5;     // 0 .. WARPS-1
  const int lane = tid & 31;    // 0 .. 31

  __shared__ alignas(16) uint8_t sE[BM][32];
  __shared__ float sAlpha[BM];
  __shared__ float sBeta[BM];
  __shared__ uint8_t sStripBound[BM];
  __shared__ uint8_t sStripExpOr1[BM];
  __shared__ alignas(16) uint8_t sF[2][128][32];
  __shared__ alignas(16) uint8_t sF_o[2][2][32][64];

  // 1. Pre-PDL phase: compute (alpha, beta, inv_alpha, strip_state) from Stage-1 (sumsq, amax)
  //    and prefetch stage-0 f_self/f_other into SMEM while finish_pair / finalize_a_keys completes on 1 SM!
  if (lane < 16) {
    const int lr = wid * 16 + lane;
    const int r = cta_row0 + lr;
    if (r < rows) {
      const float delta_r = bf16_to_f32(0x4035u);
      const float delta_over_std = bf16_to_f32(0x3835u);
      float l2 = fmaxf(round_l2_grid(sqrtf(sumsq[r] / float(k))), kNormFloor);
      float linf = fmaxf(rndb(amax[r]), kNormFloor);
      float nb = bf16_fma_f32(delta_r, l2, linf);
      float alpha = rndb(kQuantMax / nb);
      float beta = rndb(rndb(alpha * l2) * delta_over_std);
      sAlpha[lr] = alpha;
      sBeta[lr] = beta;
      if (inv_alpha_out) inv_alpha_out[r] = __frcp_rn(alpha);

      float s = __fmul_rn(alpha, l2);
      float g_strip = (s < kStripSmallRms) ? kStripGSmall : kStripG;
      uint8_t gs_e4m3 = f32_to_e4m3_rn(__fmul_rn(g_strip, s));
      sStripBound[lr] = gs_e4m3 & 0x7Fu;
      int exp_unbiased = int((__float_as_uint(s) >> 23) & 0xFFu) - 127 - kStripExpOffset + kE4M3Bias;
      sStripExpOr1[lr] = uint8_t(((exp_unbiased & 0xF) << 3) | 1);
    } else {
      sAlpha[lr] = 1.0f;
      sBeta[lr] = 0.0f;
      sStripBound[lr] = 0;
      sStripExpOr1[lr] = 1;
    }
  }

  auto load_f_stage = [&](int stage, int k0) {
#pragma unroll
    for (int idx = tid; idx < 256; idx += NTHREADS) {
      const int fr = idx >> 1;   // 0..127
      const int fc16 = idx & 1;  // 0..1
      const int fc16_swiz = fc16 ^ ((fr >> 2) & 1);
      ops_cp_async16(ops_smem_u32(&sF[stage][fr][fc16_swiz * 16]),
                     f_self + (size_t)(k0 + fr) * 32ull + fc16 * 16, true);
    }
    if constexpr (FO_TILED_T) {
      const size_t kt_base = (size_t)(k0 >> 6);
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
        for (int idx = tid; idx < 128; idx += NTHREADS) {
          const int fo_p = idx >> 2;   // 0..31
          const int fo_c16 = idx & 3;  // 0..3
          const int fo_c16_swiz = fo_c16 ^ ((fo_p >> 1) & 3);
          ops_cp_async16(ops_smem_u32(&sF_o[stage][kh][fo_p][fo_c16_swiz * 16]),
                         f_other + (kt_base + (size_t)kh) * 2048ull + (size_t)fo_p * 64ull + fo_c16 * 16, true);
        }
      }
    }
    ops_cp_async_commit();
    if constexpr (!FO_TILED_T) {
      // Coalesced LDG.E.128 + 4-lane in-register 4x4 byte transpose directly into XOR-swizzled sF_o[stage][kh][32][64]
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
        for (int idx = tid; idx < 128; idx += NTHREADS) {
          const int r = idx >> 1;      // 0..63
          const int c16_in = idx & 1;  // 0..1
          const int rr = r & 3;        // 0..3
          const int r_base = r & ~3;   // 0, 4, ..., 60
          uint4 v = __ldg(reinterpret_cast<const uint4*>(
              f_other + (size_t)(k0 + kh * 64 + r) * 32ull + c16_in * 16));
          uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            uint32_t x = words[j];
            uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, x, 2);
            uint32_t y = (rr & 1) ? __byte_perm(x1, x, 0x7351u) : __byte_perm(x, x1, 0x6240u);
            uint32_t y1 = __shfl_xor_sync(0xFFFFFFFFu, y, 4);
            uint32_t z = (rr & 2) ? __byte_perm(y1, y, 0x7632u) : __byte_perm(y, y1, 0x5410u);
            const int p = c16_in * 16 + j * 4 + rr;
            const int c16_swiz = (r_base >> 4) ^ ((p >> 1) & 3);
            *reinterpret_cast<uint32_t*>(&sF_o[stage][kh][p][c16_swiz * 16 + (r_base & 15)]) = z;
          }
        }
      }
    }
  };

  const int n_k128 = k >> 7;
  const int nblocks = k >> 3;
  if (n_k128 > 0) load_f_stage(0, 0);

  // Wait for finish_pair / finalize_a_keys to finish writing noise_key8, then generate E lines (0 extra live regs!).
  ops_pdl_wait();
  if (lane < 16) {
    const int lr = wid * 16 + lane;
    const int r = cta_row0 + lr;
    if (r < rows) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = __ldg(noise_key8 + i);
      generate_noise_line_32(key, side, 0u, uint32_t(r), sE[lr]);
      if (e_out) {
        const uint4* src = reinterpret_cast<const uint4*>(sE[lr]);
        uint4* dst = reinterpret_cast<uint4*>(e_out + (size_t)r * 32ull);
        dst[0] = src[0];
        dst[1] = src[1];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) sE[lr][i] = 0;
    }
  }

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int lr0 = wid * 16 + g;
  const int lr1 = wid * 16 + g + 8;
  const int r0 = cta_row0 + lr0;
  const int r1 = cta_row0 + lr1;
  const bool v0 = (r0 < rows);
  const bool v1 = (r1 < rows);

  const int8_t* c_ptr0 = codes + (size_t)r0 * (size_t)k + 16 * t;
  const int8_t* c_ptr1 = codes + (size_t)r1 * (size_t)k + 16 * t;
  const uint16_t* s_ptr0 = (scales != nullptr) ? (scales + (size_t)r0 * (size_t)nblocks + 4 * t) : nullptr;
  const uint16_t* s_ptr1 = (scales != nullptr) ? (scales + (size_t)r1 * (size_t)nblocks + 4 * t) : nullptr;
  uint8_t* p_ptr0 = prime_out + (size_t)r0 * (size_t)k + 16 * t;
  uint8_t* p_ptr1 = prime_out + (size_t)r1 * (size_t)k + 16 * t;

  // Issue initial DRAM loads for kt=0 (first 64 cols of codes + full 128 cols = 32B sector of scales)
  uint4 c0_h0 = (n_k128 > 0 && v0) ? __ldg(reinterpret_cast<const uint4*>(c_ptr0)) : make_uint4(0u, 0u, 0u, 0u);
  uint4 c1_h0 = (n_k128 > 0 && v1) ? __ldg(reinterpret_cast<const uint4*>(c_ptr1)) : make_uint4(0u, 0u, 0u, 0u);
  uint2 sc0 = (n_k128 > 0 && v0 && s_ptr0) ? __ldg(reinterpret_cast<const uint2*>(s_ptr0))
                                           : make_uint2(0x3F803F80u, 0x3F803F80u);
  uint2 sc1 = (n_k128 > 0 && v1 && s_ptr1) ? __ldg(reinterpret_cast<const uint2*>(s_ptr1))
                                           : make_uint2(0x3F803F80u, 0x3F803F80u);

  ops_cp_async_wait<0>();
  __syncthreads();

  auto load4 = [](const uint8_t* p) -> uint32_t {
    return *reinterpret_cast<const uint32_t*>(p);
  };
  const uint32_t a0 = load4(&sE[lr0][4 * t]);
  const uint32_t a1 = load4(&sE[lr1][4 * t]);
  const uint32_t a2 = load4(&sE[lr0][16 + 4 * t]);
  const uint32_t a3 = load4(&sE[lr1][16 + 4 * t]);

  const float alpha0 = sAlpha[lr0], beta0 = sBeta[lr0];
  const float alpha1 = sAlpha[lr1], beta1 = sBeta[lr1];
  const uint8_t sb0 = sStripBound[lr0], se0 = sStripExpOr1[lr0];
  const uint8_t sb1 = sStripBound[lr1], se1 = sStripExpOr1[lr1];

  // Each warp accumulates all 32 peel columns (4 tiles of 8 cols) in exact K-order!
  float p_d[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  auto quant_pair = [&](bool valid, float alpha, float beta, uint8_t sb, uint8_t se,
                        float sc, uint16_t qpair, float n0, float n1) -> uint16_t {
    float coeff = __fmul_rn(alpha, sc);
    int8_t q0_i8 = int8_t(qpair & 0xFFu);
    int8_t q1_i8 = int8_t(qpair >> 8);
    float x0 = __fmaf_rn(beta, n0, __fmul_rn(coeff, float(q0_i8)));
    float x1 = __fmaf_rn(beta, n1, __fmul_rn(coeff, float(q1_i8)));

    // Unconditional warp shuffle across all 32 lanes for exact 4-element coin group
    const int coin_src = (lane & ~1);
    uint32_t x_coin_bits = __shfl_sync(0xFFFFFFFFu, __float_as_uint(x0), coin_src);
    if (!valid) return 0u;
    bool coin_ok = (((x_coin_bits >> 8) & 0x7Fu) < 112u);

    uint16_t e4_pair = f32x2_to_e4m3x2_rn(x0, x1);
    uint8_t e0 = uint8_t(e4_pair & 0xFFu);
    uint8_t e1 = uint8_t(e4_pair >> 8);
    if (coin_ok) {
      if ((e0 & 0x7Fu) < sb) e0 = (e0 & 0x87u) | se;
      if ((e1 & 0x7Fu) < sb) e1 = (e1 & 0x87u) | se;
    }
    return uint16_t(e0) | (uint16_t(e1) << 8);
  };

  auto quant_pair_f32x2 = [&](bool valid, float coeff, float beta, uint8_t sb, uint8_t se,
                              uint32_t b0_bits, uint32_t b1_bits, float n0, float n1) -> uint16_t {
    float x0, x1;
    nq_dequant_scale_noise_f32x2(x0, x1, b0_bits, b1_bits, coeff, beta, n0, n1);

    // Unconditional warp shuffle across all 32 lanes for exact 4-element coin group
    const int coin_src = (lane & ~1);
    uint32_t x_coin_bits = __shfl_sync(0xFFFFFFFFu, __float_as_uint(x0), coin_src);
    if (!valid) return 0u;
    bool coin_ok = (((x_coin_bits >> 8) & 0x7Fu) < 112u);

    uint16_t e4_pair = f32x2_to_e4m3x2_rn(x0, x1);
    uint8_t e0 = uint8_t(e4_pair & 0xFFu);
    uint8_t e1 = uint8_t(e4_pair >> 8);
    if (coin_ok) {
      if ((e0 & 0x7Fu) < sb) e0 = (e0 & 0x87u) | se;
      if ((e1 & 0x7Fu) < sb) e1 = (e1 & 0x87u) | se;
    }
    return uint16_t(e0) | (uint16_t(e1) << 8);
  };

  auto process_half64 = [&](int cur, int kh, size_t k_off, uint4 c0_in, uint4 c1_in, uint2 sc0_in, uint2 sc1_in) {
    // 1. In-register unpack of 64-byte row tile from contiguous uint4 -> (sub0..sub7) lane layout
    uint32_t q0_0 = __byte_perm(c0_in.x, c0_in.z, 0x5410u);
    uint32_t q0_1 = __byte_perm(c0_in.x, c0_in.z, 0x7632u);
    uint32_t q0_2 = __byte_perm(c0_in.y, c0_in.w, 0x5410u);
    uint32_t q0_3 = __byte_perm(c0_in.y, c0_in.w, 0x7632u);
    transpose4x4_u32_lanes(q0_0, q0_1, q0_2, q0_3, t);

    uint32_t q1_0 = __byte_perm(c1_in.x, c1_in.z, 0x5410u);
    uint32_t q1_1 = __byte_perm(c1_in.x, c1_in.z, 0x7632u);
    uint32_t q1_2 = __byte_perm(c1_in.y, c1_in.w, 0x5410u);
    uint32_t q1_3 = __byte_perm(c1_in.y, c1_in.w, 0x7632u);
    transpose4x4_u32_lanes(q1_0, q1_1, q1_2, q1_3, t);

    uint32_t q0_arr[4] = {q0_0, q0_1, q0_2, q0_3};
    uint32_t q1_arr[4] = {q1_0, q1_1, q1_2, q1_3};

    // Broadcast 2 bf16 scales per grp inside the unrolled loop to minimize peak live registers
    const int sc_lane_base = (g << 2) + (kh << 1);

    // 2. Compute 8 tiles of m16n8k32 (E @ F_self^T) + exact NoisyQuant + strip rewrite
    uint32_t ep0[4], ep1[4];
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      const int sc_src = sc_lane_base + (grp >> 1);
      const uint32_t s0_pair = __shfl_sync(0xFFFFFFFFu, (grp & 1) ? sc0_in.y : sc0_in.x, sc_src);
      const uint32_t s1_pair = __shfl_sync(0xFFFFFFFFu, (grp & 1) ? sc1_in.y : sc1_in.x, sc_src);

      const int col_even = kh * 64 + grp * 16;
      const int rf0 = col_even + g;
      const int sw0 = (rf0 >> 2) & 1;
      uint32_t b0_e = load4(&sF[cur][rf0][(0 ^ sw0) * 16 + 4 * t]);
      uint32_t b1_e = load4(&sF[cur][rf0][(1 ^ sw0) * 16 + 4 * t]);
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0_e, b1_e, d0, d1, d2, d3);

      const int rf1 = col_even + 8 + g;
      const int sw1 = (rf1 >> 2) & 1;
      uint32_t b0_o = load4(&sF[cur][rf1][(0 ^ sw1) * 16 + 4 * t]);
      uint32_t b1_o = load4(&sF[cur][rf1][(1 ^ sw1) * 16 + 4 * t]);
      float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
      mma_m16n8k32_mxf8_unit(d4, d5, d6, d7, a0, a1, a2, a3, b0_o, b1_o, d4, d5, d6, d7);

      uint16_t e0_lo, e1_lo, e0_hi, e1_hi;
      if constexpr (USE_F32X2) {
        // Packed BF16 scale unpack (prmt 0x1044 + mask 0xFFFF0000) + packed mul.rn.f32x2
        float c0_lo, c0_hi, c1_lo, c1_hi;
        nq_f32x2_mul_rn(c0_lo, c0_hi, alpha0, alpha0,
                        __uint_as_float(__byte_perm(s0_pair, 0u, 0x1044u)),
                        __uint_as_float(s0_pair & 0xFFFF0000u));
        nq_f32x2_mul_rn(c1_lo, c1_hi, alpha1, alpha1,
                        __uint_as_float(__byte_perm(s1_pair, 0u, 0x1044u)),
                        __uint_as_float(s1_pair & 0xFFFF0000u));

        // Magic-bias int8 -> f32 dequant + packed f32x2 scale & noise FMA
        const uint32_t qb0 = q0_arr[grp] ^ 0x80808080u;
        const uint32_t qb1 = q1_arr[grp] ^ 0x80808080u;
        e0_lo = quant_pair_f32x2(v0, c0_lo, beta0, sb0, se0,
                                 __byte_perm(qb0, 0x4B000000u, 0x7650u),
                                 __byte_perm(qb0, 0x4B000000u, 0x7651u), d0, d1);
        e1_lo = quant_pair_f32x2(v1, c1_lo, beta1, sb1, se1,
                                 __byte_perm(qb1, 0x4B000000u, 0x7650u),
                                 __byte_perm(qb1, 0x4B000000u, 0x7651u), d2, d3);
        e0_hi = quant_pair_f32x2(v0, c0_hi, beta0, sb0, se0,
                                 __byte_perm(qb0, 0x4B000000u, 0x7652u),
                                 __byte_perm(qb0, 0x4B000000u, 0x7653u), d4, d5);
        e1_hi = quant_pair_f32x2(v1, c1_hi, beta1, sb1, se1,
                                 __byte_perm(qb1, 0x4B000000u, 0x7652u),
                                 __byte_perm(qb1, 0x4B000000u, 0x7653u), d6, d7);
      } else {
        e0_lo = quant_pair(v0, alpha0, beta0, sb0, se0, bf16_to_f32(uint16_t(s0_pair & 0xFFFFu)),
                           uint16_t(q0_arr[grp] & 0xFFFFu), d0, d1);
        e1_lo = quant_pair(v1, alpha1, beta1, sb1, se1, bf16_to_f32(uint16_t(s1_pair & 0xFFFFu)),
                           uint16_t(q1_arr[grp] & 0xFFFFu), d2, d3);
        e0_hi = quant_pair(v0, alpha0, beta0, sb0, se0, bf16_to_f32(uint16_t(s0_pair >> 16)),
                           uint16_t(q0_arr[grp] >> 16), d4, d5);
        e1_hi = quant_pair(v1, alpha1, beta1, sb1, se1, bf16_to_f32(uint16_t(s1_pair >> 16)),
                           uint16_t(q1_arr[grp] >> 16), d6, d7);
      }
      ep0[grp] = uint32_t(e0_lo) | (uint32_t(e0_hi) << 16);
      ep1[grp] = uint32_t(e1_lo) | (uint32_t(e1_hi) << 16);

      if constexpr (USE_F16_PEEL) {
        // Register-direct FP16 Tensor Core peel (cvt.rn.f16x2.e4m3x2 + m16n8k16, zero Step-4 transpose!)
        const uint32_t fa0 = e4m3x2_to_f16x2_u32(e0_lo);
        const uint32_t fa1 = e4m3x2_to_f16x2_u32(e1_lo);
        const uint32_t fa2 = e4m3x2_to_f16x2_u32(e0_hi);
        const uint32_t fa3 = e4m3x2_to_f16x2_u32(e1_hi);
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          const int p_col = pt * 8 + g;
          const int c16_swiz = grp ^ ((p_col >> 1) & 3);
          const uint16_t fb0_e4 = *reinterpret_cast<const uint16_t*>(
              &sF_o[cur][kh][p_col][c16_swiz * 16 + 2 * t]);
          const uint16_t fb1_e4 = *reinterpret_cast<const uint16_t*>(
              &sF_o[cur][kh][p_col][c16_swiz * 16 + 8 + 2 * t]);
          const uint32_t fb0 = e4m3x2_to_f16x2_u32(fb0_e4);
          const uint32_t fb1 = e4m3x2_to_f16x2_u32(fb1_e4);
          mma_m16n8k16_f16(p_d[pt][0], p_d[pt][1], p_d[pt][2], p_d[pt][3],
                           fa0, fa1, fa2, fa3, fb0, fb1,
                           p_d[pt][0], p_d[pt][1], p_d[pt][2], p_d[pt][3]);
        }
      }
    }

    // 3. In-register repack -> contiguous uint4 streaming STG.E.128.CS to prime_out (zero SMEM!)
    transpose4x4_u32_lanes(ep0[0], ep0[1], ep0[2], ep0[3], t);
    uint32_t w0_0 = __byte_perm(ep0[0], ep0[1], 0x5410u);
    uint32_t w0_1 = __byte_perm(ep0[2], ep0[3], 0x5410u);
    uint32_t w0_2 = __byte_perm(ep0[0], ep0[1], 0x7632u);
    uint32_t w0_3 = __byte_perm(ep0[2], ep0[3], 0x7632u);
    if (v0) stg_cs_u4(p_ptr0 + k_off, make_uint4(w0_0, w0_1, w0_2, w0_3));

    transpose4x4_u32_lanes(ep1[0], ep1[1], ep1[2], ep1[3], t);
    uint32_t w1_0 = __byte_perm(ep1[0], ep1[1], 0x5410u);
    uint32_t w1_1 = __byte_perm(ep1[2], ep1[3], 0x5410u);
    uint32_t w1_2 = __byte_perm(ep1[0], ep1[1], 0x7632u);
    uint32_t w1_3 = __byte_perm(ep1[2], ep1[3], 0x7632u);
    if (v1) stg_cs_u4(p_ptr1 + k_off, make_uint4(w1_0, w1_1, w1_2, w1_3));

    if constexpr (!USE_F16_PEEL) {
      // 4. In-register transpose -> exact m16n8k32 A fragments for A' @ F_B (ks=0 and ks=32, zero SMEM!)
      transpose4x4_u32_lanes(w0_0, w0_1, w0_2, w0_3, t);
      transpose4x4_u32_lanes(w1_0, w1_1, w1_2, w1_3, t);

      uint32_t pa_r0[4] = {w0_0, w0_1, w0_2, w0_3};
      uint32_t pa_r1[4] = {w1_0, w1_1, w1_2, w1_3};

#pragma unroll
      for (int ks_idx = 0; ks_idx < 2; ++ks_idx) {
        const int c16_base = ks_idx * 2;
        const uint32_t pa0 = pa_r0[ks_idx * 2 + 0];
        const uint32_t pa1 = pa_r1[ks_idx * 2 + 0];
        const uint32_t pa2 = pa_r0[ks_idx * 2 + 1];
        const uint32_t pa3 = pa_r1[ks_idx * 2 + 1];
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          const int p_col = pt * 8 + g;
          const int p_swiz = (p_col >> 1) & 3;
          uint32_t pb0 = load4(&sF_o[cur][kh][p_col][(c16_base ^ p_swiz) * 16 + 4 * t]);
          uint32_t pb1 = load4(&sF_o[cur][kh][p_col][((c16_base + 1) ^ p_swiz) * 16 + 4 * t]);
          mma_m16n8k32_mxf8_unit(p_d[pt][0], p_d[pt][1], p_d[pt][2], p_d[pt][3],
                                 pa0, pa1, pa2, pa3, pb0, pb1,
                                 p_d[pt][0], p_d[pt][1], p_d[pt][2], p_d[pt][3]);
        }
      }
    }
  };

  for (int kt = 0; kt < n_k128; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    const size_t k0 = (size_t)kt << 7;
    if (kt + 1 < n_k128) load_f_stage(nxt, int(k0 + 128ull));

    // Prefetch second 64 cols (same 128B cache line!) while computing first 64 cols
    uint4 c0_h1 = v0 ? __ldg(reinterpret_cast<const uint4*>(c_ptr0 + k0 + 64ull)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 c1_h1 = v1 ? __ldg(reinterpret_cast<const uint4*>(c_ptr1 + k0 + 64ull)) : make_uint4(0u, 0u, 0u, 0u);

    process_half64(cur, 0, k0, c0_h0, c1_h0, sc0, sc1);

    // Prefetch next BK=128 tile (codes_0 + full 32B sector of scales) while computing second 64 cols
    uint4 c0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 c1_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint2 sc0_nxt = make_uint2(0x3F803F80u, 0x3F803F80u);
    uint2 sc1_nxt = make_uint2(0x3F803F80u, 0x3F803F80u);
    if (kt + 1 < n_k128) {
      const size_t k_nxt = k0 + 128ull;
      if (v0) c0_nxt = __ldg(reinterpret_cast<const uint4*>(c_ptr0 + k_nxt));
      if (v1) c1_nxt = __ldg(reinterpret_cast<const uint4*>(c_ptr1 + k_nxt));
      if (v0 && s_ptr0) sc0_nxt = __ldg(reinterpret_cast<const uint2*>(s_ptr0 + (k_nxt >> 3)));
      if (v1 && s_ptr1) sc1_nxt = __ldg(reinterpret_cast<const uint2*>(s_ptr1 + (k_nxt >> 3)));
    }

    process_half64(cur, 1, k0 + 64ull, c0_h1, c1_h1, sc0, sc1);

    c0_h0 = c0_nxt;
    c1_h0 = c1_nxt;
    sc0 = sc0_nxt;
    sc1 = sc1_nxt;

    if (kt + 1 < n_k128) {
      ops_cp_async_wait<0>();
      __syncthreads();
    }
  }

  // Release downstream TMA GEMM to launch & initialize mbarriers while peel_out epilogue drains!
  ops_pdl_launch_dependents();

  // Epilogue: each warp writes all 64 BF16 peel columns [beta * E, A' @ F_B] for its 16 rows
  if (v0) {
    __nv_bfloat16* dst = peel_out + (size_t)r0 * 64ull;
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      const int col_p = pt * 8 + 2 * t;
      float e0_f, e1_f;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[lr0][col_p]), e0_f, e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta0 * e0_f, beta0 * e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(p_d[pt][0], p_d[pt][1]);
    }
  }
  if (v1) {
    __nv_bfloat16* dst = peel_out + (size_t)r1 * 64ull;
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      const int col_p = pt * 8 + 2 * t;
      float e0_f, e1_f;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[lr1][col_p]), e0_f, e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta1 * e0_f, beta1 * e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(p_d[pt][2], p_d[pt][3]);
    }
  }
}

// ============================================================================
// Bit-Exact NoisyQuant (E @ F^T via Blackwell m16n8k32 FP8 MMA + strip rewrite)
// Legacy/B-side/idle/non-128-K fallback path (side == 1 SCALAR_PEEL_B, idle, or k % 128 != 0)
// ============================================================================
template <bool TC_PEEL_A, bool SCALAR_PEEL_B, bool FO_TILED_T, bool USE_F32X2 = true>
__global__ __launch_bounds__(128, (TC_PEEL_A && FO_TILED_T) ? 8 : ((TC_PEEL_A || SCALAR_PEEL_B) ? 6 : 10))
void k_noisy_quant_sm121_impl(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const float* __restrict__ sumsq, const float* __restrict__ amax,
    const uint32_t* __restrict__ noise_key8, uint8_t side,
    const uint8_t* __restrict__ f_self,   // K x 32 FP8 E4M3
    const uint8_t* __restrict__ f_other,  // K x 32 or [K/64][32][64] FP8 E4M3 (nullable)
    uint8_t* __restrict__ prime_out,      // rows x K FP8 E4M3
    uint8_t* __restrict__ e_out,          // rows x 32 FP8 E4M3 (nullable)
    float* __restrict__ inv_alpha_out,    // rows (nullable)
    __nv_bfloat16* __restrict__ peel_out, // rows x 64 bf16 (nullable)
    int rows, int k) {
  const int row0 = blockIdx.x * 16;
  if (row0 >= rows) return;
  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;    // 0..31

  __shared__ uint8_t sE[16][32];
  __shared__ float sAlpha[16];
  __shared__ float sBeta[16];
  __shared__ uint8_t sStripBound[16];
  __shared__ uint8_t sStripExpOr1[16];
  __shared__ alignas(16) int8_t sCodes[2][16][64];
  __shared__ alignas(16) uint16_t sScales[2][16][8];
  __shared__ alignas(16) uint8_t sPrime[16][64];
  __shared__ alignas(16) uint8_t sF[2][64][32];
  // When FO_TILED_T && TC_PEEL_A: [2][32][64] = 4096 B (-2048 B SMEM -> 8 CTAs/SM!) with XOR swizzle (0 bank conflicts!)
  // Otherwise: [2][64][48] = 6144 B for legacy [K][32] layout.
  constexpr int FO_D0 = (TC_PEEL_A || SCALAR_PEEL_B) ? 2 : 1;
  constexpr int FO_D1 = (TC_PEEL_A && FO_TILED_T) ? 32 : ((TC_PEEL_A || SCALAR_PEEL_B) ? 64 : 1);
  constexpr int FO_D2 = (TC_PEEL_A && FO_TILED_T) ? 64 : ((TC_PEEL_A || SCALAR_PEEL_B) ? 48 : 1);
  __shared__ alignas(16) uint8_t sF_o[FO_D0][FO_D1][FO_D2];
  constexpr int PEEL_D0 = SCALAR_PEEL_B ? 16 : 1;
  constexpr int PEEL_D1 = SCALAR_PEEL_B ? 32 : 1;
  __shared__ float sPeel[PEEL_D0][PEEL_D1];

  // 1. Pre-PDL phase: compute exact (alpha, beta, strip_state) & prefetch stage 0
  if (tid < 16) {
    int r = row0 + tid;
    if (r < rows) {
      const float delta_r = bf16_to_f32(0x4035u);
      const float delta_over_std = bf16_to_f32(0x3835u);
      float l2 = fmaxf(round_l2_grid(sqrtf(sumsq[r] / float(k))), kNormFloor);
      float linf = fmaxf(rndb(amax[r]), kNormFloor);
      float nb = bf16_fma_f32(delta_r, l2, linf);
      float alpha = rndb(kQuantMax / nb);
      float beta = rndb(rndb(alpha * l2) * delta_over_std);
      sAlpha[tid] = alpha;
      sBeta[tid] = beta;
      if (inv_alpha_out) inv_alpha_out[r] = __frcp_rn(alpha);

      float s = __fmul_rn(alpha, l2);
      float g = (s < kStripSmallRms) ? kStripGSmall : kStripG;
      uint8_t gs_e4m3 = f32_to_e4m3_rn(__fmul_rn(g, s));
      sStripBound[tid] = gs_e4m3 & 0x7Fu;
      int exp_unbiased = int((__float_as_uint(s) >> 23) & 0xFFu) - 127 - kStripExpOffset + kE4M3Bias;
      sStripExpOr1[tid] = uint8_t(((exp_unbiased & 0xF) << 3) | 1);
    } else {
      sAlpha[tid] = 1.0f;
      sBeta[tid] = 0.0f;
      sStripBound[tid] = 0;
      sStripExpOr1[tid] = 1;
    }
  }
  if constexpr (SCALAR_PEEL_B) {
    for (int i = tid; i < 16 * 32; i += 128) sPeel[i >> 5][i & 31] = 0.0f;
  }

  // Coalesced 64-column double-buffered cp.async helper with bank-conflict-free XOR swizzles
  const int io_r = tid >> 2;           // 0..15 (for tid < 64)
  const int io_c16 = tid & 3;          // 0..3
  const int io_c16_swiz = io_c16 ^ ((io_r >> 1) & 3);
  const int f_r = tid >> 1;            // 0..63
  const int f_c16 = tid & 1;           // 0..1
  const int f_c16_swiz = f_c16 ^ ((f_r >> 2) & 1);
  const int fo_p = tid >> 2;           // 0..31 (for FO_TILED_T)
  const int fo_c16 = tid & 3;          // 0..3
  const int fo_c16_swiz = fo_c16 ^ ((fo_p >> 1) & 3);
  const int nblocks = k >> 3;
  const int n_k64 = k >> 6;

  auto load_stage = [&](int stage, int k0) {
    if (tid < 64) {
      int gr = row0 + io_r;
      ops_cp_async16(ops_smem_u32(&sCodes[stage][io_r][io_c16_swiz * 16]),
                     codes + (size_t)gr * k + k0 + io_c16 * 16, gr < rows);
    }
    if (tid < 16) {
      int gr = row0 + tid;
      ops_cp_async16(ops_smem_u32(sScales[stage][tid]),
                     scales + (size_t)gr * nblocks + (k0 >> 3), (gr < rows) && (scales != nullptr));
    }
    ops_cp_async16(ops_smem_u32(&sF[stage][f_r][f_c16_swiz * 16]),
                   f_self + (size_t)(k0 + f_r) * 32ull + f_c16 * 16, true);
    if constexpr (TC_PEEL_A && FO_TILED_T) {
      const size_t kt_idx = (size_t)(k0 >> 6);
      ops_cp_async16(ops_smem_u32(&sF_o[stage][fo_p][fo_c16_swiz * 16]),
                     f_other + kt_idx * 2048ull + (size_t)fo_p * 64ull + fo_c16 * 16, true);
    } else if constexpr (TC_PEEL_A || SCALAR_PEEL_B) {
      ops_cp_async16(ops_smem_u32(&sF_o[stage][f_r][f_c16 * 16]),
                     f_other + (size_t)(k0 + f_r) * 32ull + f_c16 * 16, true);
    }
    ops_cp_async_commit();
  };

  if (n_k64 > 0) load_stage(0, 0);
  if constexpr (TC_PEEL_A) {
    ops_pdl_wait();
  }
  if (tid < 16) {
    int r = row0 + tid;
    if (r < rows) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = __ldg(noise_key8 + i);
      generate_noise_line_32(key, side, 0u, uint32_t(r), sE[tid]);
      if (e_out) {
        const uint4* src = reinterpret_cast<const uint4*>(sE[tid]);
        uint4* dst = reinterpret_cast<uint4*>(e_out + (size_t)r * 32ull);
        dst[0] = src[0];
        dst[1] = src[1];
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) sE[tid][i] = 0;
    }
  }
  ops_cp_async_wait<0>();
  __syncthreads();

  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int g_swiz = (g >> 1) & 3;
  auto load4 = [](const uint8_t* p) -> uint32_t {
    return *reinterpret_cast<const uint32_t*>(p);
  };
  uint32_t a0 = load4(&sE[g][4 * t]);
  uint32_t a1 = load4(&sE[g + 8][4 * t]);
  uint32_t a2 = load4(&sE[g][16 + 4 * t]);
  uint32_t a3 = load4(&sE[g + 8][16 + 4 * t]);

  const float alpha0 = sAlpha[g], beta0 = sBeta[g];
  const float alpha1 = sAlpha[g + 8], beta1 = sBeta[g + 8];
  const uint8_t sb0 = sStripBound[g], se0 = sStripExpOr1[g];
  const uint8_t sb1 = sStripBound[g + 8], se1 = sStripExpOr1[g + 8];

  const int r0 = row0 + g;
  const int r1 = row0 + g + 8;
  const int p_col = wid * 8 + g;
  const int p_swiz = (p_col >> 1) & 3;
  float p_d0 = 0.0f, p_d1 = 0.0f, p_d2 = 0.0f, p_d3 = 0.0f;

  for (int kt = 0; kt < n_k64; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    const int k0 = kt << 6;
    if (kt + 1 < n_k64) load_stage(nxt, k0 + 64);

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      int local_col = wid * 16 + sub * 8;
      int row_f = local_col + g;
      int swiz_f = (row_f >> 2) & 1;
      uint32_t b0 = load4(&sF[cur][row_f][(0 ^ swiz_f) * 16 + 4 * t]);
      uint32_t b1 = load4(&sF[cur][row_f][(1 ^ swiz_f) * 16 + 4 * t]);

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);

      int local_blk = local_col >> 3;  // 0..7
      int lc0 = local_col + 2 * t;
      int lc0_swiz = lc0 ^ (g_swiz << 4);

      auto process_row = [&](int r, float coeff, float beta, uint8_t sb, uint8_t se,
                             float n0, float n1, int local_row) {
        // CRITICAL: ALL 32 lanes MUST execute __shfl_sync(0xFFFFFFFFu, ...) unconditionally!
        const bool valid = (r < rows);
        uint16_t qpair = valid ? *reinterpret_cast<const uint16_t*>(&sCodes[cur][local_row][lc0_swiz]) : 0u;
        float x0, x1;
        if constexpr (USE_F32X2) {
          const uint32_t qb = uint32_t(qpair) ^ 0x00008080u;
          nq_dequant_scale_noise_f32x2(x0, x1,
                                       __byte_perm(qb, 0x4B000000u, 0x7650u),
                                       __byte_perm(qb, 0x4B000000u, 0x7651u),
                                       coeff, beta, n0, n1);
        } else {
          int8_t q0_i8 = int8_t(qpair & 0xFFu);
          int8_t q1_i8 = int8_t(qpair >> 8);
          x0 = __fmaf_rn(beta, n0, __fmul_rn(coeff, float(q0_i8)));
          x1 = __fmaf_rn(beta, n1, __fmul_rn(coeff, float(q1_i8)));
        }

        int coin_src = (lane & ~1);
        uint32_t x_coin_bits = __shfl_sync(0xFFFFFFFFu, __float_as_uint(x0), coin_src);
        if (!valid) {
          *reinterpret_cast<uint16_t*>(&sPrime[local_row][lc0_swiz]) = 0u;
          return;
        }
        bool coin_ok = (((x_coin_bits >> 8) & 0x7Fu) < 112u);

        uint16_t e4_pair = f32x2_to_e4m3x2_rn(x0, x1);
        uint8_t e0 = uint8_t(e4_pair & 0xFFu);
        uint8_t e1 = uint8_t(e4_pair >> 8);
        if (coin_ok) {
          if ((e0 & 0x7Fu) < sb) e0 = (e0 & 0x87u) | se;
          if ((e1 & 0x7Fu) < sb) e1 = (e1 & 0x87u) | se;
        }
        *reinterpret_cast<uint16_t*>(&sPrime[local_row][lc0_swiz]) = uint16_t(e0) | (uint16_t(e1) << 8);

        if constexpr (SCALAR_PEEL_B) {
          float w0 = rndb(beta * rndb(n0)) - e4m3_to_f32(e0);
          float w1 = rndb(beta * rndb(n1)) - e4m3_to_f32(e1);
          const uint8_t* f0 = sF_o[cur][lc0];
          const uint8_t* f1 = sF_o[cur][lc0 + 1];
          for (int p = 0; p < 32; ++p) {
            float contrib = w0 * e4m3_to_f32(f0[p]) + w1 * e4m3_to_f32(f1[p]);
            atomicAdd(&sPeel[local_row][p], contrib);
          }
        }
      };

      const float sc0 = (r0 < rows && scales) ? bf16_to_f32(sScales[cur][g][local_blk]) : 1.0f;
      const float sc1 = (r1 < rows && scales) ? bf16_to_f32(sScales[cur][g + 8][local_blk]) : 1.0f;
      float coeff0, coeff1;
      if constexpr (USE_F32X2) {
        nq_f32x2_mul_rn(coeff0, coeff1, alpha0, alpha1, sc0, sc1);
      } else {
        coeff0 = __fmul_rn(alpha0, sc0);
        coeff1 = __fmul_rn(alpha1, sc1);
      }
      process_row(r0, coeff0, beta0, sb0, se0, d0, d1, g);
      process_row(r1, coeff1, beta1, sb1, se1, d2, d3, g + 8);
    }

    __syncthreads();
    if (tid < 64) {
      int gr = row0 + io_r;
      if (gr < rows) {
        *reinterpret_cast<uint4*>(prime_out + (size_t)gr * k + k0 + io_c16 * 16) =
            reinterpret_cast<const uint4*>(sPrime[io_r])[io_c16_swiz];
      }
    }
    if constexpr (TC_PEEL_A) {
#pragma unroll
      for (int ks = 0; ks < 64; ks += 32) {
        const int c16_base = ks >> 4;  // 0 or 2
        const int ca0 = (c16_base ^ g_swiz) * 16 + 4 * t;
        const int ca1 = ((c16_base + 1) ^ g_swiz) * 16 + 4 * t;
        uint32_t pa0 = load4(&sPrime[g][ca0]);
        uint32_t pa1 = load4(&sPrime[g + 8][ca0]);
        uint32_t pa2 = load4(&sPrime[g][ca1]);
        uint32_t pa3 = load4(&sPrime[g + 8][ca1]);
        uint32_t pb0, pb1;
        if constexpr (FO_TILED_T) {
          // 2 aligned, 0-bank-conflict LDS.32 loads (replaces 8 scalar LDS.U8 + 6 shifts/ORs!)
          pb0 = load4(&sF_o[cur][p_col][(c16_base ^ p_swiz) * 16 + 4 * t]);
          pb1 = load4(&sF_o[cur][p_col][((c16_base + 1) ^ p_swiz) * 16 + 4 * t]);
        } else {
          int kb0 = ks + 4 * t;
          int kb1 = ks + 16 + 4 * t;
          pb0 = uint32_t(sF_o[cur][kb0 + 0][p_col]) |
                (uint32_t(sF_o[cur][kb0 + 1][p_col]) << 8) |
                (uint32_t(sF_o[cur][kb0 + 2][p_col]) << 16) |
                (uint32_t(sF_o[cur][kb0 + 3][p_col]) << 24);
          pb1 = uint32_t(sF_o[cur][kb1 + 0][p_col]) |
                (uint32_t(sF_o[cur][kb1 + 1][p_col]) << 8) |
                (uint32_t(sF_o[cur][kb1 + 2][p_col]) << 16) |
                (uint32_t(sF_o[cur][kb1 + 3][p_col]) << 24);
        }
        mma_m16n8k32_mxf8_unit(p_d0, p_d1, p_d2, p_d3, pa0, pa1, pa2, pa3, pb0, pb1, p_d0, p_d1, p_d2, p_d3);
      }
    }
    if (kt + 1 < n_k64) ops_cp_async_wait<0>();
    __syncthreads();
  }

  if constexpr (TC_PEEL_A) {
    ops_pdl_launch_dependents();
    int col_p = wid * 8 + 2 * t;
    if (r0 < rows) {
      __nv_bfloat16* dst = peel_out + (size_t)r0 * 64ull;
      float e0_f, e1_f;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[g][col_p]), e0_f, e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta0 * e0_f, beta0 * e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(p_d0, p_d1);
    }
    if (r1 < rows) {
      __nv_bfloat16* dst = peel_out + (size_t)r1 * 64ull;
      float e0_f, e1_f;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[g + 8][col_p]), e0_f, e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta1 * e0_f, beta1 * e1_f);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(p_d2, p_d3);
    }
  } else if constexpr (SCALAR_PEEL_B) {
    for (int idx = tid; idx < 16 * 32; idx += 128) {
      int lr = idx >> 5;
      int p = idx & 31;
      int r = row0 + lr;
      if (r < rows) {
        float be = sBeta[lr] * e4m3_to_f32(sE[lr][p]);
        float mp = sPeel[lr][p];
        __nv_bfloat16* dst = peel_out + (size_t)r * 64ull;
        dst[p] = __float2bfloat16(mp);
        dst[32 + p] = __float2bfloat16(-be);
      }
    }
  }
}

// ============================================================================
// Wave 2 (W2-P4): Slim-L1I 256-Thread (8-Warp) Decode A-Prep + 2-Kernel PDL Multi-CTA Split-K
//   - Single __noinline__ L0I-resident (~11 KB) b3_compress_blocks_smem shared across ALL 7
//     BLAKE3 call sites (shrinks kernel from 7,376 insns / 118 KB -> ~2,100 insns / ~34 KB, 0 spills!)
//   - Zero-padded last Merkle leaf tail in SMEM eliminates divergent partial-block byte loop in Stage 2
//   - Stage 1 (8 warps) fuses (alpha, beta, inv_alpha, strip) right after warp stats reduction
//   - Stage 2b ping-pong Merkle reduction (1 __syncwarp()/level, zero msg copy)
//   - Stage 4b (8 warps, 64 K-cols/iter): eliminates sub=0..1 and ks=0..1 serial loops (2x less work/warp
//     + 2 warps/SM sub-partition latency hiding), XOR-swizzled sF & sPrime (0 bank conflicts!),
//     and zero-gather d_f_b_t ([K/64][32][64]) fast path (2 aligned LDS.32 vs LDS+4 SHFL+3 PRMT!)
//   - Optional 2-kernel PDL Multi-CTA Split-K (PEARL_DEC_PREP_MODE=1 or auto on large K/M with scratch)
//     splits Stage 4b across 4-8 SMs while chaining PDL straight into k_pearl_decode_16x128x64!
// ============================================================================
__device__ __forceinline__ void ops_ld_shared_v4_u32(
    uint32_t saddr, uint32_t& x, uint32_t& y, uint32_t& z, uint32_t& w) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
               : "r"(saddr));
}

__device__ __forceinline__ void ops_st_shared_v4_u32(
    uint32_t saddr, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "r"(saddr), "r"(x), "r"(y), "r"(z), "r"(w)
               : "memory");
}

// Single shared L0I-resident (~11 KB) BLAKE3 engine for all decode-prep stages.
// All 7 args are scalar uint32_t with void return -> 0 B local memory spills!
// Requires 16B-aligned SMEM addresses; alias-safe for cv_saddr == out_saddr and msg_saddr == out_saddr.
__noinline__ __device__ void b3_compress_blocks_smem(
    uint32_t cv_saddr, uint32_t msg_saddr, uint32_t out_saddr,
    uint32_t ctr_lo, uint32_t block_len, uint32_t flags, uint32_t n_blocks) {
  uint32_t cv[8];
  ops_ld_shared_v4_u32(cv_saddr, cv[0], cv[1], cv[2], cv[3]);
  ops_ld_shared_v4_u32(cv_saddr + 16u, cv[4], cv[5], cv[6], cv[7]);

#pragma unroll 1
  for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
    uint32_t msg[16];
    const uint32_t m_addr = msg_saddr + (blk << 6);
    ops_ld_shared_v4_u32(m_addr + 0u,  msg[0],  msg[1],  msg[2],  msg[3]);
    ops_ld_shared_v4_u32(m_addr + 16u, msg[4],  msg[5],  msg[6],  msg[7]);
    ops_ld_shared_v4_u32(m_addr + 32u, msg[8],  msg[9],  msg[10], msg[11]);
    ops_ld_shared_v4_u32(m_addr + 48u, msg[12], msg[13], msg[14], msg[15]);

    uint32_t bf = flags;
    if (n_blocks > 1u) {
      bf = flags & ~B3F_ROOT;
      if (blk == 0u) bf |= B3F_CHUNK_START;
      if (blk + 1u == n_blocks) bf |= B3F_CHUNK_END | (flags & B3F_ROOT);
    }
    blake3_compress(cv, msg, uint64_t(ctr_lo), block_len, bf, cv);
  }

  ops_st_shared_v4_u32(out_saddr, cv[0], cv[1], cv[2], cv[3]);
  ops_st_shared_v4_u32(out_saddr + 16u, cv[4], cv[5], cv[6], cv[7]);
}

// Convert 8 BLAKE3 digest words into a 32-byte FP8 E4M3 noise line (bit-exact with generate_noise_line_32).
__device__ __forceinline__ void decode_prep_e_from_b3_words(const uint32_t w[8], uint8_t* dst32) {
  int xs[32];
  uint32_t ssq = 0u;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    uint32_t b = (w[i >> 2] >> ((i & 3) * 8)) & 0xFFu;
    int mag = int(b & 0x7Fu) + 1;
    xs[i] = (b & 0x80u) ? -mag : mag;
    ssq += uint32_t(mag * mag);
  }
  uint32_t v = ssq * 1024u;  // <= 32 * 16384 * 1024 = 2^29
  uint32_t c = uint32_t(sqrtf(float(v)));
  while ((c + 1u) * (c + 1u) <= v) ++c;
  while (c * c > v) --c;
  float scale = rndb(8192.0f / rndb(float(c)));
  uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst32);
#pragma unroll
  for (int g4 = 0; g4 < 8; ++g4) {
    float v0 = rndb(float(xs[g4 * 4 + 0]) * scale);
    float v1 = rndb(float(xs[g4 * 4 + 1]) * scale);
    float v2 = rndb(float(xs[g4 * 4 + 2]) * scale);
    float v3 = rndb(float(xs[g4 * 4 + 3]) * scale);
    uint16_t p0 = f32x2_to_e4m3x2_rn(v0, v1);
    uint16_t p1 = f32x2_to_e4m3x2_rn(v2, v3);
    dst_u32[g4] = uint32_t(p0) | (uint32_t(p1) << 16);
  }
}

// Single shared L0I-resident (~5 KB) quad-lane BLAKE3 engine for all decode-prep stages.
// 4 converged warp lanes (lane4 = threadIdx.x & 3) cooperate per compression; all 32 warp lanes
// MUST enter converged (0xFFFFFFFFu mask). Predicates only the SMEM store via `write_out`.
// All args are scalar registers with void return -> 0 B local memory spills!
// Requires 16B-aligned SMEM addresses; alias-safe for cv_saddr == out_saddr and msg_saddr == out_saddr.
__noinline__ __device__ void b3_compress_blocks_smem_quad(
    uint32_t cv_saddr, uint32_t msg_saddr, uint32_t out_saddr,
    uint32_t ctr_lo, uint32_t block_len, uint32_t flags, uint32_t n_blocks, bool write_out) {
  const uint32_t lane4 = uint32_t(threadIdx.x) & 3u;
  uint32_t cv_lo, cv_hi;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(cv_lo) : "r"(cv_saddr + (lane4 << 2)));
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(cv_hi) : "r"(cv_saddr + ((lane4 + 4u) << 2)));
  const uint32_t rot12 = b3_opaque_rot12();

#pragma unroll 1
  for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
    uint32_t msg[16];
    const uint32_t m_addr = msg_saddr + (blk << 6);
    ops_ld_shared_v4_u32(m_addr + 0u,  msg[0],  msg[1],  msg[2],  msg[3]);
    ops_ld_shared_v4_u32(m_addr + 16u, msg[4],  msg[5],  msg[6],  msg[7]);
    ops_ld_shared_v4_u32(m_addr + 32u, msg[8],  msg[9],  msg[10], msg[11]);
    ops_ld_shared_v4_u32(m_addr + 48u, msg[12], msg[13], msg[14], msg[15]);

    uint32_t bf = flags;
    if (n_blocks > 1u) {
      bf = flags & ~B3F_ROOT;
      if (blk == 0u) bf |= B3F_CHUNK_START;
      if (blk + 1u == n_blocks) bf |= B3F_CHUNK_END | (flags & B3F_ROOT);
    }
    blake3_compress_quad_r12(cv_lo, cv_hi, msg, uint64_t(ctr_lo), block_len, bf, rot12, cv_lo, cv_hi);
  }

  if (write_out) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(out_saddr + (lane4 << 2)), "r"(cv_lo) : "memory");
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(out_saddr + ((lane4 + 4u) << 2)), "r"(cv_hi) : "memory");
  }
}

struct alignas(16) DecPrepScratch {
  float alpha[16];          //   64 B (offset 0)
  float beta[16];           //   64 B (offset 64)
  uint8_t strip_bound[16];  //   16 B (offset 128)
  uint8_t strip_exp[16];    //   16 B (offset 144)
  uint8_t e_lines[16][32];  //  512 B (offset 160)
  uint32_t peel_done;       //    4 B (offset 672) -- reset by Stage123 kernel every launch!
  uint32_t pad[3];          //   12 B (offset 676)
  float peel_accum[16][32]; // 2048 B (offset 688) -- zeroed by Stage123 kernel every launch!
};
static_assert(sizeof(DecPrepScratch) <= 4096, "DecPrepScratch must fit in 4 KB");

__device__ __forceinline__ bool decode_prep_mine_active(const DecodeStats* d_dec_stats) {
  if (d_dec_stats == nullptr) return true;
  uint32_t dis;
  asm volatile("ld.global.cv.u32 %0, [%1];\n" : "=r"(dis) : "l"(&d_dec_stats->mine_disabled));
  return dis == 0u;
}

template <bool FUSE_RMSNORM, bool FO_TILED_T, bool QUAD_B3 = false>
__global__ __launch_bounds__(256, 1) void k_decode_prep_a_impl(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    const __nv_bfloat16* __restrict__ x_bf16, const __nv_bfloat16* __restrict__ norm_w, float eps,
    int8_t* __restrict__ codes_out, uint16_t* __restrict__ scales_out,
    const uint32_t* __restrict__ key_a8, const uint32_t* __restrict__ seed_b8,
    const uint8_t* __restrict__ f_a, const uint8_t* __restrict__ f_b,
    DeviceAKeys* __restrict__ a_keys_out,
    uint8_t* __restrict__ prime_out, float* __restrict__ inv_alpha_out,
    __nv_bfloat16* __restrict__ peel_out,
    int m, int k,
    const DecodeStats* __restrict__ d_dec_stats) {
  extern __shared__ __align__(16) uint8_t dsmem[];
  // 1040B stride per 1024B Merkle leaf (+16B = +4 banks/lane -> ZERO bank conflicts for LDS.128!)
  uint8_t* sCodes_raw = dsmem;                                    // 32 * 1040 = 33,280 B
  uint8_t* sScales_raw = dsmem + 33280;                           //  8 * 1040 =  8,320 B
  uint32_t* sCvsC_0 = reinterpret_cast<uint32_t*>(dsmem + 41600); //  1,024 B (<=32 leaves x 8 u32)
  uint32_t* sCvsC_1 = reinterpret_cast<uint32_t*>(dsmem + 42624); //    512 B (<=16 parents x 8 u32)
  uint32_t* sCvsS_0 = reinterpret_cast<uint32_t*>(dsmem + 43136); //    256 B (<= 8 leaves x 8 u32)
  uint32_t* sCvsS_1 = reinterpret_cast<uint32_t*>(dsmem + 43392); //    128 B (<= 4 parents x 8 u32)
  uint8_t* sE_raw = dsmem + 43520;                                //    512 B [16][32]
  uint8_t* sPrime_raw = dsmem + 44032;                            //  1,024 B [16][64] (reused as Stage 3/4a B3 msg scratch)
  uint8_t* sF_raw = dsmem + 45056;                                //  4,096 B [2][64][32] (reused post-loop as sPeelHalf[16][32])
  uint8_t* sFo_raw = dsmem + 49152;                               //  4,096 B (FO_TILED_T) or 6,144 B (legacy) -> <= 55,296 B

  __shared__ alignas(16) uint32_t sKeyA[8];
  __shared__ alignas(16) uint32_t sNka[8];
  __shared__ alignas(16) uint32_t sSeedASubkey[8];
  __shared__ float sAlpha[16];
  __shared__ float sBeta[16];
  __shared__ uint8_t sStripBound[16];
  __shared__ uint8_t sStripExpOr1[16];
  __shared__ uint32_t sMineOn;

  const int tid = threadIdx.x;  // 0..255 (8 warps = 2 warps/SM sub-partition)
  const int wid = tid >> 5;     // 0..7
  const int lane = tid & 31;    // 0..31
  const int nblocks = k >> 3;
  const int k32 = k >> 5;
  const int n_k64 = k >> 6;

  // XOR-swizzled sF[2][64][32] and sFo_t[2][32][64] (0 SMEM bank conflicts!)
  const int f_r = tid >> 1;               // 0..63 (for tid < 128)
  const int f_c16 = tid & 1;              // 0..1
  const int f_c16_swiz = f_c16 ^ ((f_r >> 2) & 1);
  const int fo_tid = tid - 128;           // 0..127 (for tid >= 128)
  const int fo_p = fo_tid >> 2;           // 0..31 (for FO_TILED_T)
  const int fo_c16 = fo_tid & 3;          // 0..3
  const int fo_c16_swiz = fo_c16 ^ ((fo_p >> 1) & 3);
  const int fo_r_leg = fo_tid >> 1;       // 0..63 (for legacy [K][32])
  const int fo_c16_leg = fo_tid & 1;      // 0..1

  auto sF = [&](int stg, int r, int c) -> uint8_t& { return sF_raw[(stg * 64 + r) * 32 + c]; };
  auto sFo_t = [&](int stg, int p, int c) -> uint8_t& { return sFo_raw[(stg * 32 + p) * 64 + c]; };
  auto sFo_leg = [&](int stg, int r, int c) -> uint8_t& { return sFo_raw[(stg * 64 + r) * 48 + c]; };

  auto load_f_stage = [&](int stg, int k0) {
    if (tid < 128) {
      ops_cp_async16(ops_smem_u32(&sF(stg, f_r, f_c16_swiz * 16)),
                     f_a + (size_t)(k0 + f_r) * 32ull + f_c16 * 16, true);
    } else {
      if constexpr (FO_TILED_T) {
        const size_t kt_idx = (size_t)(k0 >> 6);
        ops_cp_async16(ops_smem_u32(&sFo_t(stg, fo_p, fo_c16_swiz * 16)),
                       f_b + kt_idx * 2048ull + (size_t)fo_p * 64ull + fo_c16 * 16, true);
      } else {
        ops_cp_async16(ops_smem_u32(&sFo_leg(stg, fo_r_leg, fo_c16_leg * 16)),
                       f_b + (size_t)(k0 + fo_r_leg) * 32ull + fo_c16_leg * 16, true);
      }
    }
    ops_cp_async_commit();
  };

  // Pre-PDL: load immutable key_a8 & prefetch stage-0 F_A/F_B into SMEM, then release k_pearl_decode!
  if (tid < 8) sKeyA[tid] = key_a8[tid];
  if (tid == 0) pearl_subkey_seed_a(sSeedASubkey);
  if (n_k64 > 0) load_f_stage(0, 0);
  ops_pdl_launch_dependents();
  ops_pdl_wait();
  if (tid == 0) sMineOn = decode_prep_mine_active(d_dec_stats) ? 1u : 0u;
  __syncthreads();
  const bool mine_on = (sMineOn != 0u);

  auto sCodePtr = [&](int byte_off) -> uint8_t* {
    return sCodes_raw + byte_off + ((byte_off >> 10) << 4);
  };
  auto sScalePtr = [&](int elem_idx) -> uint16_t* {
    int boff = elem_idx << 1;
    return reinterpret_cast<uint16_t*>(sScales_raw + boff + ((boff >> 10) << 4));
  };

  // Stage 1 (8 warps): Row-FP8 (or fused BF16 RMSNorm) prequant + fused (alpha, beta, inv_alpha, strip)!
  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;
  const float inv_k = 1.0f / float(k);

  for (int r = wid; r < m; r += 8) {
    uint64_t* gc_row = reinterpret_cast<uint64_t*>(codes_out + (size_t)r * k);
    uint16_t* gs_row = scales_out + (size_t)r * nblocks;
    const int c_row_off = r * k;
    const int s_row_off = r * nblocks;

    float rms_inv = 1.0f;
    if constexpr (FUSE_RMSNORM) {
      const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + (size_t)r * k);
      float sq = 0.0f;
      for (int b = lane; b < nblocks; b += 32) {
        uint4 raw = x4[b];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float xf = bf16_to_f32(h[j]);
          sq = __fmaf_rn(xf, xf, sq);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
      rms_inv = rsqrtf(sq * inv_k + eps);
    }

    const uint64_t* x_row = FUSE_RMSNORM ? nullptr : reinterpret_cast<const uint64_t*>(row_fp8 + (size_t)r * k);
    const uint8_t* sc_row = FUSE_RMSNORM ? nullptr : (ue8m0_row + (size_t)r * k32);
    const uint4* x4 = FUSE_RMSNORM ? reinterpret_cast<const uint4*>(x_bf16 + (size_t)r * k) : nullptr;
    const uint4* w4 = FUSE_RMSNORM ? reinterpret_cast<const uint4*>(norm_w) : nullptr;

    float ssq = 0.0f;
    float rmax = 0.0f;
    for (int b = lane; b < nblocks; b += 32) {
      float v[8];
      float bmax = min_amax;
      if constexpr (FUSE_RMSNORM) {
        uint4 raw = x4[b];
        uint4 wv = w4[b];
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&raw);
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = rndb(bf16_to_f32(wh[j]) * (bf16_to_f32(xh[j]) * rms_inv));
          bmax = fmaxf(bmax, fabsf(v[j]));
        }
      } else {
        uint64_t raw8 = x_row[b];
        uint8_t s_byte = sc_row[b >> 2];
        float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
        uint32_t lo32 = uint32_t(raw8);
        uint32_t hi32 = uint32_t(raw8 >> 32);
        e4m3x2_to_f32x2(uint16_t(lo32), v[0], v[1]);
        e4m3x2_to_f32x2(uint16_t(lo32 >> 16), v[2], v[3]);
        e4m3x2_to_f32x2(uint16_t(hi32), v[4], v[5]);
        e4m3x2_to_f32x2(uint16_t(hi32 >> 16), v[6], v[7]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] *= a_scale;
          bmax = fmaxf(bmax, fabsf(v[j]));
        }
      }

      uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
      gs_row[b] = sc_h;
      *sScalePtr(s_row_off + b) = sc_h;
      float sc = bf16_to_f32(sc_h);
      float inv_sc = __frcp_rn(sc);

      int b_ssq = 0, b_amax = 0;
      uint32_t p_lo = 0u, p_hi = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int qi = max(-127, min(127, __float2int_rn(rintf(__fmul_rn(v[j], inv_sc)))));
        p_lo |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
        b_ssq += qi * qi;
        b_amax = max(b_amax, qi < 0 ? -qi : qi);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int qi = max(-127, min(127, __float2int_rn(rintf(__fmul_rn(v[4 + j], inv_sc)))));
        p_hi |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
        b_ssq += qi * qi;
        b_amax = max(b_amax, qi < 0 ? -qi : qi);
      }
      uint64_t packed = uint64_t(p_lo) | (uint64_t(p_hi) << 32);
      gc_row[b] = packed;
      *reinterpret_cast<uint64_t*>(sCodePtr(c_row_off + (b << 3))) = packed;
      ssq += float(b_ssq) * (sc * sc);
      rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
    }
    for (int off = 16; off > 0; off >>= 1) {
      ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
      rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off));
    }
    if (lane == 0) {
      const float delta_r = bf16_to_f32(0x4035u);
      const float delta_over_std = bf16_to_f32(0x3835u);
      float l2 = fmaxf(round_l2_grid(sqrtf(ssq * inv_k)), kNormFloor);
      float linf = fmaxf(rndb(rmax), kNormFloor);
      float nb = bf16_fma_f32(delta_r, l2, linf);
      float alpha = rndb(kQuantMax / nb);
      sAlpha[r] = alpha;
      inv_alpha_out[r] = __frcp_rn(alpha);
      if (mine_on) {
        float beta = rndb(rndb(alpha * l2) * delta_over_std);
        sBeta[r] = beta;
        float s = __fmul_rn(alpha, l2);
        float gv = (s < kStripSmallRms) ? kStripGSmall : kStripG;
        uint8_t gs_e4m3 = f32_to_e4m3_rn(__fmul_rn(gv, s));
        sStripBound[r] = gs_e4m3 & 0x7Fu;
        int exp_unbiased = int((__float_as_uint(s) >> 23) & 0xFFu) - 127 - kStripExpOffset + kE4M3Bias;
        sStripExpOr1[r] = uint8_t(((exp_unbiased & 0xF) << 3) | 1);
      } else {
        sBeta[r] = 0.0f;
        sStripBound[r] = 0;
        sStripExpOr1[r] = 1;
      }
    }
  }

  auto sE = [&](int r, int c) -> uint8_t& { return sE_raw[r * 32 + c]; };
  auto sPrime = [&](int r, int c) -> uint8_t& { return sPrime_raw[r * 64 + c]; };

  if (mine_on) {
  // Zero unused tail of the final code/scale Merkle leaf (disjoint from Stage 1 writes, 0 extra syncs!)
  const size_t bytes_c = (size_t)m * (size_t)k;
  const size_t bytes_s = (size_t)m * (size_t)nblocks * 2ull;
  const int lc = (int)((bytes_c + 1023ull) / 1024ull);
  const int ls = (int)((bytes_s + 1023ull) / 1024ull);
  const int c_tail_start = int(bytes_c - (size_t)(lc - 1) * 1024ull);
  if (c_tail_start < 1024) {
    uint4* tail_c = reinterpret_cast<uint4*>(sCodes_raw + (size_t)(lc - 1) * 1040ull);
    int q = (c_tail_start >> 4) + tid;
    if (q < 64) tail_c[q] = make_uint4(0u, 0u, 0u, 0u);
  }
  const int s_tail_start = int(bytes_s - (size_t)(ls - 1) * 1024ull);
  if (s_tail_start < 1024) {
    uint4* tail_s = reinterpret_cast<uint4*>(sScales_raw + (size_t)(ls - 1) * 1040ull);
    int q = (s_tail_start >> 4) + tid;
    if (q < 64) tail_s[q] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  if constexpr (QUAD_B3) {
    const int qid = lane >> 2;
    const uint32_t lane4 = uint32_t(lane) & 3u;

    // Stage 2 (Quad-Lane): Dual 1024B BLAKE3 Merkle leaves spread across Warps 0..3 (or 0..7 if >32 leaves)
    const int total_leaves = lc + ls;
    const int n_leaf_warps = (total_leaves <= 32) ? 4 : 8;
    const int qpw = (total_leaves + n_leaf_warps - 1) / n_leaf_warps;
    if (wid < n_leaf_warps) {
      const int lidx = wid * qpw + qid;
      const bool active = (qid < qpw) && (lidx < total_leaves);
      const int safe_lidx = active ? lidx : 0;
      const bool is_s = (safe_lidx >= lc);
      const int leaf = is_s ? (safe_lidx - lc) : safe_lidx;
      const bool single_leaf = ((is_s ? ls : lc) == 1);
      const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * 1040ull;
      uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
      uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
          uint32_t(leaf), 64u, flags, 16u, active);
    }
    __syncthreads();

    // Stage 2b (multi-warp pre-pass only when next_c + next_s > 8, e.g., lc >= 15)
    int cur_c = lc;
    int cur_s = ls;
    uint32_t* src_c = sCvsC_0;
    uint32_t* dst_c = sCvsC_1;
    uint32_t* src_s = sCvsS_0;
    uint32_t* dst_s = sCvsS_1;
    while (true) {
      int next_c = (cur_c > 1) ? ((cur_c + 1) >> 1) : 0;
      int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
      int total_p = next_c + next_s;
      if (total_p <= 8) break;
      if (wid < 4) {
        int pidx = wid * 8 + qid;
        bool active = (pidx < total_p);
        bool do_s = active && (pidx >= next_c);
        int idx = do_s ? (pidx - next_c) : (active ? pidx : 0);
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int l = idx * 2, r = l + 1;
        bool do_hash = active && (r < cur);
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        b3_compress_blocks_smem_quad(
            ops_smem_u32(sKeyA),
            ops_smem_u32(do_hash ? (src + l * 8) : src_c),
            ops_smem_u32(dst + idx * 8),
            0u, 64u, flags, 1u, do_hash);
        if (active && !do_hash) {
          dst[idx * 8 + lane4] = src[l * 8 + lane4];
          dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
        }
      }
      __syncthreads();
      if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
      if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
    }

    // Stage 2b (<= 8 parents) + Stage 3 inside Warp 0 (quad-lane), while Warp 1 zeroes unused rows!
    if (wid == 0) {
      while (cur_c > 1 || cur_s > 1) {
        int next_c = (cur_c > 1) ? ((cur_c + 1) >> 1) : 0;
        int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
        int total_p = next_c + next_s;
        bool active = (qid < total_p);
        bool do_s = active && (qid >= next_c);
        int idx = do_s ? (qid - next_c) : (active ? qid : 0);
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int l = idx * 2, r = l + 1;
        bool do_hash = active && (r < cur);
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        b3_compress_blocks_smem_quad(
            ops_smem_u32(sKeyA),
            ops_smem_u32(do_hash ? (src + l * 8) : src_c),
            ops_smem_u32(dst + idx * 8),
            0u, 64u, flags, 1u, do_hash);
        if (active && !do_hash) {
          dst[idx * 8 + lane4] = src[l * 8 + lane4];
          dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
        if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
      }

      uint32_t* sTmp3 = reinterpret_cast<uint32_t*>(sPrime_raw);
      uint32_t* msg0 = sTmp3 + 0;     // 64 B
      uint32_t* msg1 = sTmp3 + 16;    // 64 B
      uint32_t* cv_ha = sTmp3 + 32;   // 32 B
      uint32_t* cv_sa0 = sTmp3 + 40;  // 32 B
      uint32_t* cv_sa = sTmp3 + 48;   // 32 B
      uint32_t* cv_sub0 = sTmp3 + 56; // 32 B
      uint32_t* cv_sub1 = sTmp3 + 64; // 32 B

      if (lane < 8) {
        msg0[lane] = src_c[lane];
        msg0[8 + lane] = src_s[lane];
      }
      __syncwarp(0xFFFFFFFFu);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sKeyA), ops_smem_u32(msg0), ops_smem_u32(cv_ha),
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u, (qid == 0));
      __syncwarp(0xFFFFFFFFu);

      if (lane < 8) {
        msg0[lane] = cv_ha[lane];
        msg0[8 + lane] = seed_b8[lane];
        msg1[lane] = sKeyA[lane];
      } else if (lane == 8) {
        msg1[8] = uint32_t(m);
      } else if (lane == 9) {
        msg1[9] = uint32_t(kHashId1024) | (4u << 8);
      } else if (lane < 16) {
        msg1[lane] = 0u;
      }
      __syncwarp(0xFFFFFFFFu);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sSeedASubkey), ops_smem_u32(msg0), ops_smem_u32(cv_sa0),
          0u, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, 1u, (qid == 0));
      __syncwarp(0xFFFFFFFFu);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(cv_sa0), ops_smem_u32(msg1), ops_smem_u32(cv_sa),
          0u, 41u, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, 1u, (qid == 0));
      __syncwarp(0xFFFFFFFFu);

      if (lane < 16) {
        uint32_t w0 = 0u, w1 = 0u;
        if (lane == 0) { w0 = 0x72616570u; w1 = 0x72616570u; }
        else if (lane == 1) { w0 = 0x34762F6Cu; w1 = 0x34762F6Cu; }
        else if (lane == 2) { w0 = 0x3850462Fu; w1 = 0x3850462Fu; }
        else if (lane == 3) { w0 = 0x696F6E2Fu; w1 = 0x63616A2Fu; }
        else if (lane == 4) { w0 = 0x6C2D6573u; w1 = 0x746F706Bu; }
        else if (lane == 5) { w0 = 0x00656E69u; w1 = 0u; }
        msg0[lane] = w0;
        msg1[lane] = w1;
      }
      __syncwarp(0xFFFFFFFFu);
      {
        const bool is_sub1 = (qid == 1);
        uint32_t* lm = is_sub1 ? msg1 : msg0;
        uint32_t* lout = is_sub1 ? cv_sub1 : cv_sub0;
        uint32_t lbl_len = is_sub1 ? 20u : 23u;
        b3_compress_blocks_smem_quad(
            ops_smem_u32(cv_sa), ops_smem_u32(lm), ops_smem_u32(lout),
            0u, lbl_len, B3F_SINGLE_BLOCK_KEYED, 1u, (qid < 2));
      }
      __syncwarp(0xFFFFFFFFu);
      if (lane < 8) {
        a_keys_out->ha[lane] = cv_ha[lane];
        a_keys_out->seed_a[lane] = cv_sa[lane];
        uint32_t nk = cv_sub0[lane];
        a_keys_out->noise_key_a[lane] = nk;
        sNka[lane] = nk;
        a_keys_out->jackpot_key[lane] = cv_sub1[lane];
      }
    } else if (wid == 1) {
      if (lane < 16 && lane >= m) {
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        uint4* se4 = reinterpret_cast<uint4*>(&sE(lane, 0));
        se4[0] = z4;
        se4[1] = z4;
        sAlpha[lane] = 1.0f;
        sBeta[lane] = 0.0f;
        sStripBound[lane] = 0;
        sStripExpOr1[lane] = 1;
      }
    }
    __syncthreads();

    // Stage 4a (Quad-Lane): Generate E noise lines across Warps 0..3 (rpw <= 4 quads/warp -> 1 pass!)
    const int rpw = (m + 3) >> 2;
    if (wid < 4) {
      const int r = wid * rpw + qid;
      const bool active = (qid < rpw) && (r < m);
      const int safe_r = active ? r : 0;
      uint32_t* msg_r = reinterpret_cast<uint32_t*>(sPrime_raw) + safe_r * 16;
      uint32_t* out_r = sCvsC_0 + safe_r * 8;
      if (active) {
        uint4* m4 = reinterpret_cast<uint4*>(msg_r);
        m4[lane4] = make_uint4((lane4 == 0u) ? (uint32_t(r) << 16) : 0u, 0u, 0u, 0u);
      }
      __syncwarp(0xFFFFFFFFu);
      uint32_t msg_saddr = active ? ops_smem_u32(msg_r) : ops_smem_u32(sCodes_raw);
      uint32_t out_saddr = active ? ops_smem_u32(out_r) : ops_smem_u32(sCvsC_0);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sNka), msg_saddr, out_saddr,
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u, active);
      __syncwarp(0xFFFFFFFFu);
      if (active && lane4 == 0u) {
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = out_r[i];
        decode_prep_e_from_b3_words(w, &sE(r, 0));
      }
    }
  } else {
  // Stage 2: Dual 1024B BLAKE3 Merkle leaves spread across warps 0..3 (1 warp/SM sub-partition, 0 ALU contention!)
  const int total_leaves = lc + ls;
  const int lpw = (total_leaves + 3) >> 2;
  if (wid < 4 && lane < lpw) {
    const int lidx = wid * lpw + lane;
    if (lidx < total_leaves) {
      const bool is_s = (lidx >= lc);
      const int leaf = is_s ? (lidx - lc) : lidx;
      const bool single_leaf = ((is_s ? ls : lc) == 1);
      const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * 1040ull;
      uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
      uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
      b3_compress_blocks_smem(
          ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
          uint32_t(leaf), 64u, flags, 16u);
    }
  }
  __syncthreads();

  // Stage 2b + Stage 3 inside Warp 0 (ping-pong Merkle + finalize_a_keys via L0I-hot b3_compress_blocks_smem!)
  // Meanwhile Warp 1 zeroes unused rows m..15 of sE/sAlpha/sBeta/sStrip concurrently (0 critical-path cycles!).
  if (wid == 0) {
    int cur_c = lc;
    int cur_s = ls;
    uint32_t* src_c = sCvsC_0;
    uint32_t* dst_c = sCvsC_1;
    uint32_t* src_s = sCvsS_0;
    uint32_t* dst_s = sCvsS_1;
    while (cur_c > 1 || cur_s > 1) {
      int next_c = (cur_c > 1) ? ((cur_c + 1) >> 1) : 0;
      int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
      const bool do_c = (lane < next_c);
      const bool do_s = (lane >= 16) && ((lane - 16) < next_s);
      if (do_c || do_s) {
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int idx = do_s ? (lane - 16) : lane;
        int l = idx * 2, r = l + 1;
        if (r >= cur) {
          const uint4* s4 = reinterpret_cast<const uint4*>(src + l * 8);
          uint4* d4 = reinterpret_cast<uint4*>(dst + idx * 8);
          d4[0] = s4[0];
          d4[1] = s4[1];
        } else {
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
          b3_compress_blocks_smem(
              ops_smem_u32(sKeyA), ops_smem_u32(src + l * 8), ops_smem_u32(dst + idx * 8),
              0u, 64u, flags, 1u);
        }
      }
      __syncwarp();
      if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
      if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
    }

    // Reuse sPrime_raw (1024 B, 16B-aligned, unused until Stage 4b) for Stage 3 messages & CVs
    uint32_t* sTmp3 = reinterpret_cast<uint32_t*>(sPrime_raw);
    uint32_t* msg0 = sTmp3 + 0;     // 64 B
    uint32_t* msg1 = sTmp3 + 16;    // 64 B
    uint32_t* cv_ha = sTmp3 + 32;   // 32 B
    uint32_t* cv_sa0 = sTmp3 + 40;  // 32 B
    uint32_t* cv_sa = sTmp3 + 48;   // 32 B
    uint32_t* cv_sub0 = sTmp3 + 56; // 32 B
    uint32_t* cv_sub1 = sTmp3 + 64; // 32 B

    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        msg0[i] = src_c[i];
        msg0[8 + i] = src_s[i];
      }
      b3_compress_blocks_smem(
          ops_smem_u32(sKeyA), ops_smem_u32(msg0), ops_smem_u32(cv_ha),
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u);

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        msg0[i] = cv_ha[i];
        msg0[8 + i] = seed_b8[i];
        msg1[i] = sKeyA[i];
      }
      msg1[8] = uint32_t(m);
      msg1[9] = uint32_t(kHashId1024) | (4u << 8);
      msg1[10] = 0u; msg1[11] = 0u; msg1[12] = 0u; msg1[13] = 0u; msg1[14] = 0u; msg1[15] = 0u;

      b3_compress_blocks_smem(
          ops_smem_u32(sSeedASubkey), ops_smem_u32(msg0), ops_smem_u32(cv_sa0),
          0u, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, 1u);
      b3_compress_blocks_smem(
          ops_smem_u32(cv_sa0), ops_smem_u32(msg1), ops_smem_u32(cv_sa),
          0u, 41u, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, 1u);
    }
    __syncwarp();
    if (lane < 2) {
      uint32_t* lm = (lane == 0) ? msg0 : msg1;
      uint32_t* lout = (lane == 0) ? cv_sub0 : cv_sub1;
      lm[0] = 0x72616570u;
      lm[1] = 0x34762F6Cu;
      lm[2] = 0x3850462Fu;
      uint32_t lbl_len;
      if (lane == 0) {
        lm[3] = 0x696F6E2Fu;
        lm[4] = 0x6C2D6573u;
        lm[5] = 0x00656E69u;
        lbl_len = 23u;
      } else {
        lm[3] = 0x63616A2Fu;
        lm[4] = 0x746F706Bu;
        lm[5] = 0u;
        lbl_len = 20u;
      }
#pragma unroll
      for (int i = 6; i < 16; ++i) lm[i] = 0u;
      b3_compress_blocks_smem(
          ops_smem_u32(cv_sa), ops_smem_u32(lm), ops_smem_u32(lout),
          0u, lbl_len, B3F_SINGLE_BLOCK_KEYED, 1u);
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a_keys_out->ha[i] = cv_ha[i];
          a_keys_out->seed_a[i] = cv_sa[i];
          uint32_t nk = cv_sub0[i];
          a_keys_out->noise_key_a[i] = nk;
          sNka[i] = nk;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a_keys_out->jackpot_key[i] = cv_sub1[i];
        }
      }
    }
  } else if (wid == 1) {
    if (lane < 16 && lane >= m) {
      uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      uint4* se4 = reinterpret_cast<uint4*>(&sE(lane, 0));
      se4[0] = z4;
      se4[1] = z4;
      sAlpha[lane] = 1.0f;
      sBeta[lane] = 0.0f;
      sStripBound[lane] = 0;
      sStripExpOr1[lane] = 1;
    }
  }
  __syncthreads();

  // Stage 4a: Generate E noise lines across warps 0..3 via L0I-hot b3_compress_blocks_smem!
  const int rpw = (m + 3) >> 2;
  if (wid < 4 && lane < rpw) {
    int r = wid * rpw + lane;
    if (r < m) {
      uint32_t* msg_r = reinterpret_cast<uint32_t*>(sPrime_raw) + r * 16;
      uint32_t* out_r = sCvsC_0 + r * 8;
      uint4* m4 = reinterpret_cast<uint4*>(msg_r);
      m4[0] = make_uint4(uint32_t(r) << 16, 0u, 0u, 0u);
      m4[1] = make_uint4(0u, 0u, 0u, 0u);
      m4[2] = make_uint4(0u, 0u, 0u, 0u);
      m4[3] = make_uint4(0u, 0u, 0u, 0u);
      b3_compress_blocks_smem(
          ops_smem_u32(sNka), ops_smem_u32(msg_r), ops_smem_u32(out_r),
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u);
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) w[i] = out_r[i];
      decode_prep_e_from_b3_words(w, &sE(r, 0));
    }
  }
  }
  } else {
    // Live inference mining OFF: skip BLAKE3 Merkle, finalize_a_keys, and noise generation!
    if (tid < 32) {
      reinterpret_cast<uint4*>(sE_raw)[tid] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16 && tid >= m) {
      sAlpha[tid] = 1.0f;
      sBeta[tid] = 0.0f;
      sStripBound[tid] = 0;
      sStripExpOr1[tid] = 1;
    }
  }
  if (n_k64 > 0) ops_cp_async_wait<0>();
  __syncthreads();

  // Stage 4b (8 warps, 0 sub/ks loops, XOR-swizzled sF/sPrime/sFo_t -> 0 bank conflicts!):
  //   - NoisyQuant: warp wid (0..7) owns 8 K-cols (local_col = wid * 8) -> 64 K-cols in 1 step!
  //   - Peel MMA: wid_n = wid & 3 (8 of 32 F_B cols), wid_k = wid >> 2 (ks = 0 or 32) -> 1 MMA/warp!
  const int io_r = tid >> 2;
  const int io_c16 = tid & 3;
  const int io_c16_swiz = io_c16 ^ ((io_r >> 1) & 3);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int g_swiz = (g >> 1) & 3;
  const bool hi_rows = (m > 8);
  const int wid_n = wid & 3;
  const int wid_k = wid >> 2;
  const int local_col = wid * 8;
  const int row_f = local_col + g;
  const int swiz_f = (row_f >> 2) & 1;
  const int lc0 = local_col + 2 * t;
  const int lc0_swiz = lc0 ^ (g_swiz << 4);

  auto load4 = [](const uint8_t* p) -> uint32_t { return *reinterpret_cast<const uint32_t*>(p); };
  const uint32_t a0 = load4(&sE(g, 4 * t));
  const uint32_t a1 = hi_rows ? load4(&sE(g + 8, 4 * t)) : 0u;
  const uint32_t a2 = load4(&sE(g, 16 + 4 * t));
  const uint32_t a3 = hi_rows ? load4(&sE(g + 8, 16 + 4 * t)) : 0u;

  const float alpha0 = sAlpha[g], beta0 = sBeta[g];
  const float alpha1 = sAlpha[g + 8], beta1 = sBeta[g + 8];
  const uint8_t sb0 = sStripBound[g], se0 = sStripExpOr1[g];
  const uint8_t sb1 = sStripBound[g + 8], se1 = sStripExpOr1[g + 8];

  const int c_row_base0 = g * k + lc0;
  const int c_row_base1 = (g + 8) * k + lc0;
  const int s_row_base0 = g * nblocks + wid;
  const int s_row_base1 = (g + 8) * nblocks + wid;

  const int c16_base = wid_k << 1;  // 0 or 2
  const int ca0 = (c16_base ^ g_swiz) * 16 + 4 * t;
  const int ca1 = ((c16_base + 1) ^ g_swiz) * 16 + 4 * t;
  const int p_col = wid_n * 8 + g;
  const int p_swiz = (p_col >> 1) & 3;
  const int fo_pb0_off = (c16_base ^ p_swiz) * 16 + 4 * t;
  const int fo_pb1_off = ((c16_base + 1) ^ p_swiz) * 16 + 4 * t;

  float p_d0 = 0.0f, p_d1 = 0.0f, p_d2 = 0.0f, p_d3 = 0.0f;

  for (int kt = 0; kt < n_k64; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    const int k0 = kt << 6;
    if (kt + 1 < n_k64) load_f_stage(nxt, k0 + 64);

    uint32_t b0 = load4(&sF(cur, row_f, (0 ^ swiz_f) * 16 + 4 * t));
    uint32_t b1 = load4(&sF(cur, row_f, (1 ^ swiz_f) * 16 + 4 * t));
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);

    auto process_row = [&](int r, int c_off, int s_off, float alpha, float beta, uint8_t sb, uint8_t se,
                           float n0, float n1) {
      const bool valid = (r < m);
      float sc = valid ? bf16_to_f32(*sScalePtr(s_off)) : 1.0f;
      float coeff = __fmul_rn(alpha, sc);
      uint16_t qpair = valid ? *reinterpret_cast<const uint16_t*>(sCodePtr(c_off)) : 0u;
      float x0 = __fmaf_rn(beta, n0, __fmul_rn(coeff, float(int8_t(qpair & 0xFFu))));
      float x1 = __fmaf_rn(beta, n1, __fmul_rn(coeff, float(int8_t(qpair >> 8))));
      int coin_src = (lane & ~1);
      uint32_t x_coin_bits = __shfl_sync(0xFFFFFFFFu, __float_as_uint(x0), coin_src);
      if (!valid) {
        *reinterpret_cast<uint16_t*>(&sPrime(r, lc0_swiz)) = 0u;
        return;
      }
      bool coin_ok = (((x_coin_bits >> 8) & 0x7Fu) < 112u);
      uint16_t e4_pair = f32x2_to_e4m3x2_rn(x0, x1);
      uint8_t e0 = uint8_t(e4_pair & 0xFFu);
      uint8_t e1 = uint8_t(e4_pair >> 8);
      if (coin_ok) {
        if ((e0 & 0x7Fu) < sb) e0 = (e0 & 0x87u) | se;
        if ((e1 & 0x7Fu) < sb) e1 = (e1 & 0x87u) | se;
      }
      *reinterpret_cast<uint16_t*>(&sPrime(r, lc0_swiz)) = uint16_t(e0) | (uint16_t(e1) << 8);
    };
    process_row(g, c_row_base0 + k0, s_row_base0 + (kt << 3), alpha0, beta0, sb0, se0, d0, d1);
    if (hi_rows) {
      process_row(g + 8, c_row_base1 + k0, s_row_base1 + (kt << 3), alpha1, beta1, sb1, se1, d2, d3);
    }

    __syncthreads();
    if (tid < 64 && io_r < m) {
      *reinterpret_cast<uint4*>(prime_out + (size_t)io_r * k + k0 + io_c16 * 16) =
          reinterpret_cast<const uint4*>(&sPrime(io_r, 0))[io_c16_swiz];
    }

    uint32_t pa0 = load4(&sPrime(g, ca0));
    uint32_t pa1 = hi_rows ? load4(&sPrime(g + 8, ca0)) : 0u;
    uint32_t pa2 = load4(&sPrime(g, ca1));
    uint32_t pa3 = hi_rows ? load4(&sPrime(g + 8, ca1)) : 0u;
    uint32_t pb0, pb1;
    if constexpr (FO_TILED_T) {
      pb0 = load4(&sFo_t(cur, p_col, fo_pb0_off));
      pb1 = load4(&sFo_t(cur, p_col, fo_pb1_off));
    } else {
      const int fo_c4 = wid_n * 8 + (g & 4);
      const int fo_row_off = g & 3;
      const int fo_base_lane = ((g & 4) << 2) + t;
      const uint32_t fo_sel01 = uint32_t(fo_row_off) | (uint32_t(fo_row_off + 4) << 4);
      auto load_fo_col4 = [&](int kb) -> uint32_t {
        uint32_t u = load4(&sFo_leg(cur, kb + fo_row_off, fo_c4));
        uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 0);
        uint32_t u1 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 4);
        uint32_t u2 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 8);
        uint32_t u3 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 12);
        uint32_t p01 = __byte_perm(u0, u1, fo_sel01);
        uint32_t p23 = __byte_perm(u2, u3, fo_sel01);
        return __byte_perm(p01, p23, 0x5410u);
      };
      const int ks = wid_k << 5;
      pb0 = load_fo_col4(ks + 4 * t);
      pb1 = load_fo_col4(ks + 16 + 4 * t);
    }
    mma_m16n8k32_mxf8_unit(p_d0, p_d1, p_d2, p_d3, pa0, pa1, pa2, pa3, pb0, pb1, p_d0, p_d1, p_d2, p_d3);

    if (kt + 1 < n_k64) ops_cp_async_wait<0>();
    __syncthreads();
  }

  // Combine wid_k == 1 peel half into wid_k == 0 via sF_raw (4096 B >= 16*32*4 = 2048 B)
  float (*sPeelHalf)[32] = reinterpret_cast<float (*)[32]>(sF_raw);
  const int col_p = wid_n * 8 + 2 * t;
  if (wid_k == 1) {
    if (g < m) {
      sPeelHalf[g][col_p + 0] = p_d0;
      sPeelHalf[g][col_p + 1] = p_d1;
    }
    if (hi_rows && g + 8 < m) {
      sPeelHalf[g + 8][col_p + 0] = p_d2;
      sPeelHalf[g + 8][col_p + 1] = p_d3;
    }
  }
  __syncthreads();
  if (wid_k == 0) {
    if (g < m) {
      __nv_bfloat16* dst = peel_out + (size_t)g * 64ull;
      float e0, e1;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE(g, col_p)), e0, e1);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta0 * e0, beta0 * e1);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) =
          __floats2bfloat162_rn(p_d0 + sPeelHalf[g][col_p + 0], p_d1 + sPeelHalf[g][col_p + 1]);
    }
    if (hi_rows && g + 8 < m) {
      __nv_bfloat16* dst = peel_out + (size_t)(g + 8) * 64ull;
      float e0, e1;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE(g + 8, col_p)), e0, e1);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta1 * e0, beta1 * e1);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) =
          __floats2bfloat162_rn(p_d2 + sPeelHalf[g + 8][col_p + 0], p_d3 + sPeelHalf[g + 8][col_p + 1]);
    }
  }
}

// ============================================================================
// Option B (2-Kernel PDL Multi-CTA Split-K Decode A-Prep):
//   Kernel 1 (1 CTA, 256T): Stage 1 (Prequant/RMSNorm) + Stage 2 (Merkle leaves)
//     + Stage 2b/3 (Merkle tree + a_keys) + Stage 4a (E lines) -> writes DecPrepScratch (2.7 KB L2)
//     while Warp 1 zeroes peel_accum/peel_done concurrently (100% CUDA-graph replay safe!).
//   Kernel 2 (4-8 CTAs, 256T): PDL-chained Split-K NoisyQuant + Peel across 4-8 SMs
//     (4-5 K-tiles/CTA!) AND chains PDL launch_dependents straight into k_pearl_decode_16x128x64!
// ============================================================================
template <bool FUSE_RMSNORM, bool QUAD_B3 = false>
__global__ __launch_bounds__(256, 1) void k_decode_prep_stage123_impl(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    const __nv_bfloat16* __restrict__ x_bf16, const __nv_bfloat16* __restrict__ norm_w, float eps,
    int8_t* __restrict__ codes_out, uint16_t* __restrict__ scales_out,
    const uint32_t* __restrict__ key_a8, const uint32_t* __restrict__ seed_b8,
    DeviceAKeys* __restrict__ a_keys_out,
    float* __restrict__ inv_alpha_out,
    DecPrepScratch* __restrict__ scratch,
    int m, int k,
    const DecodeStats* __restrict__ d_dec_stats) {
  extern __shared__ __align__(16) uint8_t dsmem[];
  uint8_t* sCodes_raw = dsmem;                                    // 32 * 1040 = 33,280 B
  uint8_t* sScales_raw = dsmem + 33280;                           //  8 * 1040 =  8,320 B
  uint32_t* sCvsC_0 = reinterpret_cast<uint32_t*>(dsmem + 41600); //  1,024 B
  uint32_t* sCvsC_1 = reinterpret_cast<uint32_t*>(dsmem + 42624); //    512 B
  uint32_t* sCvsS_0 = reinterpret_cast<uint32_t*>(dsmem + 43136); //    256 B
  uint32_t* sCvsS_1 = reinterpret_cast<uint32_t*>(dsmem + 43392); //    128 B
  uint8_t* sTmp_raw = dsmem + 43520;                              //  1,024 B (Stage 3/4a B3 msg scratch) -> 44,544 B <= 48 KB

  __shared__ alignas(16) uint32_t sKeyA[8];
  __shared__ alignas(16) uint32_t sNka[8];
  __shared__ alignas(16) uint32_t sSeedASubkey[8];
  __shared__ uint32_t sMineOn;

  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 5;     // 0..7
  const int lane = tid & 31;    // 0..31
  const int nblocks = k >> 3;
  const int k32 = k >> 5;

  if (tid < 8) sKeyA[tid] = key_a8[tid];
  if (tid == 0) pearl_subkey_seed_a(sSeedASubkey);
  ops_pdl_launch_dependents();
  ops_pdl_wait();
  if (tid == 0) sMineOn = decode_prep_mine_active(d_dec_stats) ? 1u : 0u;
  __syncthreads();
  const bool mine_on = (sMineOn != 0u);

  auto sCodePtr = [&](int byte_off) -> uint8_t* {
    return sCodes_raw + byte_off + ((byte_off >> 10) << 4);
  };
  auto sScalePtr = [&](int elem_idx) -> uint16_t* {
    int boff = elem_idx << 1;
    return reinterpret_cast<uint16_t*>(sScales_raw + boff + ((boff >> 10) << 4));
  };

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;
  const float inv_k = 1.0f / float(k);

  for (int r = wid; r < m; r += 8) {
    uint64_t* gc_row = reinterpret_cast<uint64_t*>(codes_out + (size_t)r * k);
    uint16_t* gs_row = scales_out + (size_t)r * nblocks;
    const int c_row_off = r * k;
    const int s_row_off = r * nblocks;

    float rms_inv = 1.0f;
    if constexpr (FUSE_RMSNORM) {
      const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + (size_t)r * k);
      float sq = 0.0f;
      for (int b = lane; b < nblocks; b += 32) {
        uint4 raw = x4[b];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float xf = bf16_to_f32(h[j]);
          sq = __fmaf_rn(xf, xf, sq);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
      rms_inv = rsqrtf(sq * inv_k + eps);
    }

    const uint64_t* x_row = FUSE_RMSNORM ? nullptr : reinterpret_cast<const uint64_t*>(row_fp8 + (size_t)r * k);
    const uint8_t* sc_row = FUSE_RMSNORM ? nullptr : (ue8m0_row + (size_t)r * k32);
    const uint4* x4 = FUSE_RMSNORM ? reinterpret_cast<const uint4*>(x_bf16 + (size_t)r * k) : nullptr;
    const uint4* w4 = FUSE_RMSNORM ? reinterpret_cast<const uint4*>(norm_w) : nullptr;

    float ssq = 0.0f;
    float rmax = 0.0f;
    for (int b = lane; b < nblocks; b += 32) {
      float v[8];
      float bmax = min_amax;
      if constexpr (FUSE_RMSNORM) {
        uint4 raw = x4[b];
        uint4 wv = w4[b];
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&raw);
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = rndb(bf16_to_f32(wh[j]) * (bf16_to_f32(xh[j]) * rms_inv));
          bmax = fmaxf(bmax, fabsf(v[j]));
        }
      } else {
        uint64_t raw8 = x_row[b];
        uint8_t s_byte = sc_row[b >> 2];
        float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
        uint32_t lo32 = uint32_t(raw8);
        uint32_t hi32 = uint32_t(raw8 >> 32);
        e4m3x2_to_f32x2(uint16_t(lo32), v[0], v[1]);
        e4m3x2_to_f32x2(uint16_t(lo32 >> 16), v[2], v[3]);
        e4m3x2_to_f32x2(uint16_t(hi32), v[4], v[5]);
        e4m3x2_to_f32x2(uint16_t(hi32 >> 16), v[6], v[7]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] *= a_scale;
          bmax = fmaxf(bmax, fabsf(v[j]));
        }
      }

      uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
      gs_row[b] = sc_h;
      *sScalePtr(s_row_off + b) = sc_h;
      float sc = bf16_to_f32(sc_h);
      float inv_sc = __frcp_rn(sc);

      int b_ssq = 0, b_amax = 0;
      uint32_t p_lo = 0u, p_hi = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int qi = max(-127, min(127, __float2int_rn(rintf(__fmul_rn(v[j], inv_sc)))));
        p_lo |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
        b_ssq += qi * qi;
        b_amax = max(b_amax, qi < 0 ? -qi : qi);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int qi = max(-127, min(127, __float2int_rn(rintf(__fmul_rn(v[4 + j], inv_sc)))));
        p_hi |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
        b_ssq += qi * qi;
        b_amax = max(b_amax, qi < 0 ? -qi : qi);
      }
      uint64_t packed = uint64_t(p_lo) | (uint64_t(p_hi) << 32);
      gc_row[b] = packed;
      *reinterpret_cast<uint64_t*>(sCodePtr(c_row_off + (b << 3))) = packed;
      ssq += float(b_ssq) * (sc * sc);
      rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
    }
    for (int off = 16; off > 0; off >>= 1) {
      ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
      rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off));
    }
    if (lane == 0) {
      const float delta_r = bf16_to_f32(0x4035u);
      const float delta_over_std = bf16_to_f32(0x3835u);
      float l2 = fmaxf(round_l2_grid(sqrtf(ssq * inv_k)), kNormFloor);
      float linf = fmaxf(rndb(rmax), kNormFloor);
      float nb = bf16_fma_f32(delta_r, l2, linf);
      float alpha = rndb(kQuantMax / nb);
      scratch->alpha[r] = alpha;
      inv_alpha_out[r] = __frcp_rn(alpha);
      if (mine_on) {
        float beta = rndb(rndb(alpha * l2) * delta_over_std);
        scratch->beta[r] = beta;
        float s = __fmul_rn(alpha, l2);
        float gv = (s < kStripSmallRms) ? kStripGSmall : kStripG;
        uint8_t gs_e4m3 = f32_to_e4m3_rn(__fmul_rn(gv, s));
        scratch->strip_bound[r] = gs_e4m3 & 0x7Fu;
        int exp_unbiased = int((__float_as_uint(s) >> 23) & 0xFFu) - 127 - kStripExpOffset + kE4M3Bias;
        scratch->strip_exp[r] = uint8_t(((exp_unbiased & 0xF) << 3) | 1);
      } else {
        scratch->beta[r] = 0.0f;
        scratch->strip_bound[r] = 0;
        scratch->strip_exp[r] = 1;
      }
    }
  }

  if (!mine_on) {
    // Live inference mining OFF: skip BLAKE3 Merkle, finalize_a_keys, and E-line generation;
    // still reset DecPrepScratch accumulators, peel_done, e_lines, and unused rows for split-K kernel!
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 128) {
      reinterpret_cast<uint4*>(&scratch->peel_accum[0][0])[tid] = z4;
    }
    if (tid < 32) {
      reinterpret_cast<uint4*>(&scratch->e_lines[0][0])[tid] = z4;
    }
    if (tid == 0) scratch->peel_done = 0u;
    if (tid < 16 && tid >= m) {
      scratch->alpha[tid] = 1.0f;
      scratch->beta[tid] = 0.0f;
      scratch->strip_bound[tid] = 0;
      scratch->strip_exp[tid] = 1;
    }
    return;
  }

  const size_t bytes_c = (size_t)m * (size_t)k;
  const size_t bytes_s = (size_t)m * (size_t)nblocks * 2ull;
  const int lc = (int)((bytes_c + 1023ull) / 1024ull);
  const int ls = (int)((bytes_s + 1023ull) / 1024ull);
  const int c_tail_start = int(bytes_c - (size_t)(lc - 1) * 1024ull);
  if (c_tail_start < 1024) {
    uint4* tail_c = reinterpret_cast<uint4*>(sCodes_raw + (size_t)(lc - 1) * 1040ull);
    int q = (c_tail_start >> 4) + tid;
    if (q < 64) tail_c[q] = make_uint4(0u, 0u, 0u, 0u);
  }
  const int s_tail_start = int(bytes_s - (size_t)(ls - 1) * 1024ull);
  if (s_tail_start < 1024) {
    uint4* tail_s = reinterpret_cast<uint4*>(sScales_raw + (size_t)(ls - 1) * 1040ull);
    int q = (s_tail_start >> 4) + tid;
    if (q < 64) tail_s[q] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  if constexpr (QUAD_B3) {
    const int qid = lane >> 2;
    const uint32_t lane4 = uint32_t(lane) & 3u;

    // Stage 2 (Quad-Lane): Dual 1024B BLAKE3 Merkle leaves spread across Warps 0..3 (or 0..7 if >32 leaves)
    const int total_leaves = lc + ls;
    const int n_leaf_warps = (total_leaves <= 32) ? 4 : 8;
    const int qpw = (total_leaves + n_leaf_warps - 1) / n_leaf_warps;
    if (wid < n_leaf_warps) {
      const int lidx = wid * qpw + qid;
      const bool active = (qid < qpw) && (lidx < total_leaves);
      const int safe_lidx = active ? lidx : 0;
      const bool is_s = (safe_lidx >= lc);
      const int leaf = is_s ? (safe_lidx - lc) : safe_lidx;
      const bool single_leaf = ((is_s ? ls : lc) == 1);
      const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * 1040ull;
      uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
      uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
          uint32_t(leaf), 64u, flags, 16u, active);
    }
    __syncthreads();

    // Stage 2b (multi-warp pre-pass only when next_c + next_s > 8, e.g., lc >= 15)
    int cur_c = lc;
    int cur_s = ls;
    uint32_t* src_c = sCvsC_0;
    uint32_t* dst_c = sCvsC_1;
    uint32_t* src_s = sCvsS_0;
    uint32_t* dst_s = sCvsS_1;
    while (true) {
      int next_c = (cur_c > 1) ? ((cur_c + 1) >> 1) : 0;
      int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
      int total_p = next_c + next_s;
      if (total_p <= 8) break;
      if (wid < 4) {
        int pidx = wid * 8 + qid;
        bool active = (pidx < total_p);
        bool do_s = active && (pidx >= next_c);
        int idx = do_s ? (pidx - next_c) : (active ? pidx : 0);
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int l = idx * 2, r = l + 1;
        bool do_hash = active && (r < cur);
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        b3_compress_blocks_smem_quad(
            ops_smem_u32(sKeyA),
            ops_smem_u32(do_hash ? (src + l * 8) : src_c),
            ops_smem_u32(dst + idx * 8),
            0u, 64u, flags, 1u, do_hash);
        if (active && !do_hash) {
          dst[idx * 8 + lane4] = src[l * 8 + lane4];
          dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
        }
      }
      __syncthreads();
      if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
      if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
    }

    // Stage 2b (<= 8 parents) + Stage 3 inside Warp 0 (quad-lane), while Warp 1 resets peel_accum!
    if (wid == 0) {
      while (cur_c > 1 || cur_s > 1) {
        int next_c = (cur_c > 1) ? ((cur_c + 1) >> 1) : 0;
        int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
        int total_p = next_c + next_s;
        bool active = (qid < total_p);
        bool do_s = active && (qid >= next_c);
        int idx = do_s ? (qid - next_c) : (active ? qid : 0);
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int l = idx * 2, r = l + 1;
        bool do_hash = active && (r < cur);
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        b3_compress_blocks_smem_quad(
            ops_smem_u32(sKeyA),
            ops_smem_u32(do_hash ? (src + l * 8) : src_c),
            ops_smem_u32(dst + idx * 8),
            0u, 64u, flags, 1u, do_hash);
        if (active && !do_hash) {
          dst[idx * 8 + lane4] = src[l * 8 + lane4];
          dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
        if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
      }

      uint32_t* sTmp3 = reinterpret_cast<uint32_t*>(sTmp_raw);
      uint32_t* msg0 = sTmp3 + 0;
      uint32_t* msg1 = sTmp3 + 16;
      uint32_t* cv_ha = sTmp3 + 32;
      uint32_t* cv_sa0 = sTmp3 + 40;
      uint32_t* cv_sa = sTmp3 + 48;
      uint32_t* cv_sub0 = sTmp3 + 56;
      uint32_t* cv_sub1 = sTmp3 + 64;

      if (lane < 8) {
        msg0[lane] = src_c[lane];
        msg0[8 + lane] = src_s[lane];
      }
      __syncwarp(0xFFFFFFFFu);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sKeyA), ops_smem_u32(msg0), ops_smem_u32(cv_ha),
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u, (qid == 0));
      __syncwarp(0xFFFFFFFFu);

      if (lane < 8) {
        msg0[lane] = cv_ha[lane];
        msg0[8 + lane] = seed_b8[lane];
        msg1[lane] = sKeyA[lane];
      } else if (lane == 8) {
        msg1[8] = uint32_t(m);
      } else if (lane == 9) {
        msg1[9] = uint32_t(kHashId1024) | (4u << 8);
      } else if (lane < 16) {
        msg1[lane] = 0u;
      }
      __syncwarp(0xFFFFFFFFu);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sSeedASubkey), ops_smem_u32(msg0), ops_smem_u32(cv_sa0),
          0u, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, 1u, (qid == 0));
      __syncwarp(0xFFFFFFFFu);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(cv_sa0), ops_smem_u32(msg1), ops_smem_u32(cv_sa),
          0u, 41u, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, 1u, (qid == 0));
      __syncwarp(0xFFFFFFFFu);

      if (lane < 16) {
        uint32_t w0 = 0u, w1 = 0u;
        if (lane == 0) { w0 = 0x72616570u; w1 = 0x72616570u; }
        else if (lane == 1) { w0 = 0x34762F6Cu; w1 = 0x34762F6Cu; }
        else if (lane == 2) { w0 = 0x3850462Fu; w1 = 0x3850462Fu; }
        else if (lane == 3) { w0 = 0x696F6E2Fu; w1 = 0x63616A2Fu; }
        else if (lane == 4) { w0 = 0x6C2D6573u; w1 = 0x746F706Bu; }
        else if (lane == 5) { w0 = 0x00656E69u; w1 = 0u; }
        msg0[lane] = w0;
        msg1[lane] = w1;
      }
      __syncwarp(0xFFFFFFFFu);
      {
        const bool is_sub1 = (qid == 1);
        uint32_t* lm = is_sub1 ? msg1 : msg0;
        uint32_t* lout = is_sub1 ? cv_sub1 : cv_sub0;
        uint32_t lbl_len = is_sub1 ? 20u : 23u;
        b3_compress_blocks_smem_quad(
            ops_smem_u32(cv_sa), ops_smem_u32(lm), ops_smem_u32(lout),
            0u, lbl_len, B3F_SINGLE_BLOCK_KEYED, 1u, (qid < 2));
      }
      __syncwarp(0xFFFFFFFFu);
      if (lane < 8) {
        a_keys_out->ha[lane] = cv_ha[lane];
        a_keys_out->seed_a[lane] = cv_sa[lane];
        uint32_t nk = cv_sub0[lane];
        a_keys_out->noise_key_a[lane] = nk;
        sNka[lane] = nk;
        a_keys_out->jackpot_key[lane] = cv_sub1[lane];
      }
    } else if (wid == 1) {
      // Concurrently reset DecPrepScratch peel accumulators & done counter (0 critical-path cycles, CUDA-graph safe!)
      uint4* pa4 = reinterpret_cast<uint4*>(&scratch->peel_accum[0][0]);
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int i = 0; i < 4; ++i) pa4[i * 32 + lane] = z4;
      if (lane == 0) scratch->peel_done = 0u;
      if (lane < 16 && lane >= m) {
        scratch->alpha[lane] = 1.0f;
        scratch->beta[lane] = 0.0f;
        scratch->strip_bound[lane] = 0;
        scratch->strip_exp[lane] = 1;
        uint4* e4 = reinterpret_cast<uint4*>(&scratch->e_lines[lane][0]);
        e4[0] = z4;
        e4[1] = z4;
      }
    }
    __syncthreads();

    // Stage 4a (Quad-Lane): Generate E lines directly into scratch->e_lines[0..m-1] (rpw <= 4 quads/warp -> 1 pass!)
    const int rpw = (m + 3) >> 2;
    if (wid < 4) {
      const int r = wid * rpw + qid;
      const bool active = (qid < rpw) && (r < m);
      const int safe_r = active ? r : 0;
      uint32_t* msg_r = reinterpret_cast<uint32_t*>(sTmp_raw) + safe_r * 16;
      uint32_t* out_r = sCvsC_0 + safe_r * 8;
      if (active) {
        uint4* m4 = reinterpret_cast<uint4*>(msg_r);
        m4[lane4] = make_uint4((lane4 == 0u) ? (uint32_t(r) << 16) : 0u, 0u, 0u, 0u);
      }
      __syncwarp(0xFFFFFFFFu);
      uint32_t msg_saddr = active ? ops_smem_u32(msg_r) : ops_smem_u32(sCodes_raw);
      uint32_t out_saddr = active ? ops_smem_u32(out_r) : ops_smem_u32(sCvsC_0);
      b3_compress_blocks_smem_quad(
          ops_smem_u32(sNka), msg_saddr, out_saddr,
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u, active);
      __syncwarp(0xFFFFFFFFu);
      if (active && lane4 == 0u) {
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = out_r[i];
        decode_prep_e_from_b3_words(w, &scratch->e_lines[r][0]);
      }
    }
    return;
  }

  const int total_leaves = lc + ls;
  const int lpw = (total_leaves + 3) >> 2;
  if (wid < 4 && lane < lpw) {
    const int lidx = wid * lpw + lane;
    if (lidx < total_leaves) {
      const bool is_s = (lidx >= lc);
      const int leaf = is_s ? (lidx - lc) : lidx;
      const bool single_leaf = ((is_s ? ls : lc) == 1);
      const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * 1040ull;
      uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
      uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
      b3_compress_blocks_smem(
          ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
          uint32_t(leaf), 64u, flags, 16u);
    }
  }
  __syncthreads();

  if (wid == 0) {
    int cur_c = lc;
    int cur_s = ls;
    uint32_t* src_c = sCvsC_0;
    uint32_t* dst_c = sCvsC_1;
    uint32_t* src_s = sCvsS_0;
    uint32_t* dst_s = sCvsS_1;
    while (cur_c > 1 || cur_s > 1) {
      int next_c = (cur_c > 1) ? ((cur_c + 1) >> 1) : 0;
      int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
      const bool do_c = (lane < next_c);
      const bool do_s = (lane >= 16) && ((lane - 16) < next_s);
      if (do_c || do_s) {
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int idx = do_s ? (lane - 16) : lane;
        int l = idx * 2, r = l + 1;
        if (r >= cur) {
          const uint4* s4 = reinterpret_cast<const uint4*>(src + l * 8);
          uint4* d4 = reinterpret_cast<uint4*>(dst + idx * 8);
          d4[0] = s4[0];
          d4[1] = s4[1];
        } else {
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
          b3_compress_blocks_smem(
              ops_smem_u32(sKeyA), ops_smem_u32(src + l * 8), ops_smem_u32(dst + idx * 8),
              0u, 64u, flags, 1u);
        }
      }
      __syncwarp();
      if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
      if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
    }

    uint32_t* sTmp3 = reinterpret_cast<uint32_t*>(sTmp_raw);
    uint32_t* msg0 = sTmp3 + 0;
    uint32_t* msg1 = sTmp3 + 16;
    uint32_t* cv_ha = sTmp3 + 32;
    uint32_t* cv_sa0 = sTmp3 + 40;
    uint32_t* cv_sa = sTmp3 + 48;
    uint32_t* cv_sub0 = sTmp3 + 56;
    uint32_t* cv_sub1 = sTmp3 + 64;

    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        msg0[i] = src_c[i];
        msg0[8 + i] = src_s[i];
      }
      b3_compress_blocks_smem(
          ops_smem_u32(sKeyA), ops_smem_u32(msg0), ops_smem_u32(cv_ha),
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u);

#pragma unroll
      for (int i = 0; i < 8; ++i) {
        msg0[i] = cv_ha[i];
        msg0[8 + i] = seed_b8[i];
        msg1[i] = sKeyA[i];
      }
      msg1[8] = uint32_t(m);
      msg1[9] = uint32_t(kHashId1024) | (4u << 8);
      msg1[10] = 0u; msg1[11] = 0u; msg1[12] = 0u; msg1[13] = 0u; msg1[14] = 0u; msg1[15] = 0u;

      b3_compress_blocks_smem(
          ops_smem_u32(sSeedASubkey), ops_smem_u32(msg0), ops_smem_u32(cv_sa0),
          0u, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, 1u);
      b3_compress_blocks_smem(
          ops_smem_u32(cv_sa0), ops_smem_u32(msg1), ops_smem_u32(cv_sa),
          0u, 41u, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, 1u);
    }
    __syncwarp();
    if (lane < 2) {
      uint32_t* lm = (lane == 0) ? msg0 : msg1;
      uint32_t* lout = (lane == 0) ? cv_sub0 : cv_sub1;
      lm[0] = 0x72616570u;
      lm[1] = 0x34762F6Cu;
      lm[2] = 0x3850462Fu;
      uint32_t lbl_len;
      if (lane == 0) {
        lm[3] = 0x696F6E2Fu;
        lm[4] = 0x6C2D6573u;
        lm[5] = 0x00656E69u;
        lbl_len = 23u;
      } else {
        lm[3] = 0x63616A2Fu;
        lm[4] = 0x746F706Bu;
        lm[5] = 0u;
        lbl_len = 20u;
      }
#pragma unroll
      for (int i = 6; i < 16; ++i) lm[i] = 0u;
      b3_compress_blocks_smem(
          ops_smem_u32(cv_sa), ops_smem_u32(lm), ops_smem_u32(lout),
          0u, lbl_len, B3F_SINGLE_BLOCK_KEYED, 1u);
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a_keys_out->ha[i] = cv_ha[i];
          a_keys_out->seed_a[i] = cv_sa[i];
          uint32_t nk = cv_sub0[i];
          a_keys_out->noise_key_a[i] = nk;
          sNka[i] = nk;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a_keys_out->jackpot_key[i] = cv_sub1[i];
        }
      }
    }
  } else if (wid == 1) {
    // Concurrently reset DecPrepScratch peel accumulators & done counter (0 critical-path cycles, CUDA-graph safe!)
    uint4* pa4 = reinterpret_cast<uint4*>(&scratch->peel_accum[0][0]);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) pa4[i * 32 + lane] = z4;
    if (lane == 0) scratch->peel_done = 0u;
    if (lane < 16 && lane >= m) {
      scratch->alpha[lane] = 1.0f;
      scratch->beta[lane] = 0.0f;
      scratch->strip_bound[lane] = 0;
      scratch->strip_exp[lane] = 1;
      uint4* e4 = reinterpret_cast<uint4*>(&scratch->e_lines[lane][0]);
      e4[0] = z4;
      e4[1] = z4;
    }
  }
  __syncthreads();

  // Stage 4a: Generate E lines directly into scratch->e_lines[0..m-1] via L0I-hot b3_compress_blocks_smem!
  const int rpw = (m + 3) >> 2;
  if (wid < 4 && lane < rpw) {
    int r = wid * rpw + lane;
    if (r < m) {
      uint32_t* msg_r = reinterpret_cast<uint32_t*>(sTmp_raw) + r * 16;
      uint32_t* out_r = sCvsC_0 + r * 8;
      uint4* m4 = reinterpret_cast<uint4*>(msg_r);
      m4[0] = make_uint4(uint32_t(r) << 16, 0u, 0u, 0u);
      m4[1] = make_uint4(0u, 0u, 0u, 0u);
      m4[2] = make_uint4(0u, 0u, 0u, 0u);
      m4[3] = make_uint4(0u, 0u, 0u, 0u);
      b3_compress_blocks_smem(
          ops_smem_u32(sNka), ops_smem_u32(msg_r), ops_smem_u32(out_r),
          0u, 64u, B3F_SINGLE_BLOCK_KEYED, 1u);
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) w[i] = out_r[i];
      decode_prep_e_from_b3_words(w, &scratch->e_lines[r][0]);
    }
  }
}

template <bool FO_TILED_T>
__global__ __launch_bounds__(256, 2) void k_decode_prep_nq_splitk_impl(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const uint8_t* __restrict__ f_a, const uint8_t* __restrict__ f_b,
    DecPrepScratch* __restrict__ scratch,
    uint8_t* __restrict__ prime_out, __nv_bfloat16* __restrict__ peel_out,
    int m, int k) {
  __shared__ alignas(16) uint8_t sE[16][32];
  __shared__ alignas(16) uint8_t sPrime[16][64];
  __shared__ alignas(16) uint8_t sF[2][64][32];
  constexpr int FO_D1 = FO_TILED_T ? 32 : 64;
  constexpr int FO_D2 = FO_TILED_T ? 64 : 48;
  __shared__ alignas(16) uint8_t sFo[2][FO_D1][FO_D2];
  __shared__ float sAlpha[16];
  __shared__ float sBeta[16];
  __shared__ uint8_t sStripBound[16];
  __shared__ uint8_t sStripExpOr1[16];
  __shared__ uint32_t sIsLast;

  const int tid = threadIdx.x;  // 0..255
  const int wid = tid >> 5;     // 0..7
  const int lane = tid & 31;    // 0..31
  const int nblocks = k >> 3;
  const int n_k64 = k >> 6;
  const int kt_beg = (int(blockIdx.x) * n_k64) / int(gridDim.x);
  const int kt_end = (int(blockIdx.x + 1) * n_k64) / int(gridDim.x);

  const int f_r = tid >> 1;
  const int f_c16 = tid & 1;
  const int f_c16_swiz = f_c16 ^ ((f_r >> 2) & 1);
  const int fo_tid = tid - 128;
  const int fo_p = fo_tid >> 2;
  const int fo_c16 = fo_tid & 3;
  const int fo_c16_swiz = fo_c16 ^ ((fo_p >> 1) & 3);
  const int fo_r_leg = fo_tid >> 1;
  const int fo_c16_leg = fo_tid & 1;

  auto load_f_stage = [&](int stg, int k0) {
    if (tid < 128) {
      ops_cp_async16(ops_smem_u32(&sF[stg][f_r][f_c16_swiz * 16]),
                     f_a + (size_t)(k0 + f_r) * 32ull + f_c16 * 16, true);
    } else {
      if constexpr (FO_TILED_T) {
        const size_t kt_idx = (size_t)(k0 >> 6);
        ops_cp_async16(ops_smem_u32(&sFo[stg][fo_p][fo_c16_swiz * 16]),
                       f_b + kt_idx * 2048ull + (size_t)fo_p * 64ull + fo_c16 * 16, true);
      } else {
        ops_cp_async16(ops_smem_u32(&sFo[stg][fo_r_leg][fo_c16_leg * 16]),
                       f_b + (size_t)(k0 + fo_r_leg) * 32ull + fo_c16_leg * 16, true);
      }
    }
    ops_cp_async_commit();
  };

  // Pre-PDL: immediately chain k_pearl_decode onto remaining 39-43 SMs & prefetch kt_beg F_A/F_B!
  ops_pdl_launch_dependents();
  if (kt_beg < kt_end) load_f_stage(0, kt_beg << 6);
  ops_pdl_wait();

  // Load L2-hot E lines & quantization parameters produced by Stage123 kernel
  if (tid < 32) {
    reinterpret_cast<uint4*>(&sE[0][0])[tid] = reinterpret_cast<const uint4*>(&scratch->e_lines[0][0])[tid];
  }
  if (tid < 16) {
    sAlpha[tid] = scratch->alpha[tid];
    sBeta[tid] = scratch->beta[tid];
    sStripBound[tid] = scratch->strip_bound[tid];
    sStripExpOr1[tid] = scratch->strip_exp[tid];
  }
  if (kt_beg < kt_end) ops_cp_async_wait<0>();
  __syncthreads();

  const int io_r = tid >> 2;
  const int io_c16 = tid & 3;
  const int io_c16_swiz = io_c16 ^ ((io_r >> 1) & 3);
  const int g = lane >> 2;
  const int t = lane & 3;
  const int g_swiz = (g >> 1) & 3;
  const bool hi_rows = (m > 8);
  const int wid_n = wid & 3;
  const int wid_k = wid >> 2;
  const int local_col = wid * 8;
  const int row_f = local_col + g;
  const int swiz_f = (row_f >> 2) & 1;
  const int lc0 = local_col + 2 * t;
  const int lc0_swiz = lc0 ^ (g_swiz << 4);

  auto load4 = [](const uint8_t* p) -> uint32_t { return *reinterpret_cast<const uint32_t*>(p); };
  const uint32_t a0 = load4(&sE[g][4 * t]);
  const uint32_t a1 = hi_rows ? load4(&sE[g + 8][4 * t]) : 0u;
  const uint32_t a2 = load4(&sE[g][16 + 4 * t]);
  const uint32_t a3 = hi_rows ? load4(&sE[g + 8][16 + 4 * t]) : 0u;

  const float alpha0 = sAlpha[g], beta0 = sBeta[g];
  const float alpha1 = sAlpha[g + 8], beta1 = sBeta[g + 8];
  const uint8_t sb0 = sStripBound[g], se0 = sStripExpOr1[g];
  const uint8_t sb1 = sStripBound[g + 8], se1 = sStripExpOr1[g + 8];

  const int8_t* c_row0 = codes + (size_t)g * k + lc0;
  const int8_t* c_row1 = codes + (size_t)(g + 8) * k + lc0;
  const uint16_t* s_row0 = scales + (size_t)g * nblocks + wid;
  const uint16_t* s_row1 = scales + (size_t)(g + 8) * nblocks + wid;

  const int c16_base = wid_k << 1;
  const int ca0 = (c16_base ^ g_swiz) * 16 + 4 * t;
  const int ca1 = ((c16_base + 1) ^ g_swiz) * 16 + 4 * t;
  const int p_col = wid_n * 8 + g;
  const int p_swiz = (p_col >> 1) & 3;
  const int fo_pb0_off = (c16_base ^ p_swiz) * 16 + 4 * t;
  const int fo_pb1_off = ((c16_base + 1) ^ p_swiz) * 16 + 4 * t;

  float p_d0 = 0.0f, p_d1 = 0.0f, p_d2 = 0.0f, p_d3 = 0.0f;

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int step = kt - kt_beg;
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int k0 = kt << 6;
    if (kt + 1 < kt_end) load_f_stage(nxt, k0 + 64);

    uint32_t b0 = load4(&sF[cur][row_f][(0 ^ swiz_f) * 16 + 4 * t]);
    uint32_t b1 = load4(&sF[cur][row_f][(1 ^ swiz_f) * 16 + 4 * t]);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);

    auto process_row = [&](int r, const int8_t* c_ptr, const uint16_t* s_ptr,
                           float alpha, float beta, uint8_t sb, uint8_t se, float n0, float n1) {
      const bool valid = (r < m);
      float sc = valid ? bf16_to_f32(__ldg(s_ptr)) : 1.0f;
      float coeff = __fmul_rn(alpha, sc);
      uint16_t qpair = valid ? __ldg(reinterpret_cast<const uint16_t*>(c_ptr)) : 0u;
      float x0 = __fmaf_rn(beta, n0, __fmul_rn(coeff, float(int8_t(qpair & 0xFFu))));
      float x1 = __fmaf_rn(beta, n1, __fmul_rn(coeff, float(int8_t(qpair >> 8))));
      int coin_src = (lane & ~1);
      uint32_t x_coin_bits = __shfl_sync(0xFFFFFFFFu, __float_as_uint(x0), coin_src);
      if (!valid) {
        *reinterpret_cast<uint16_t*>(&sPrime[r][lc0_swiz]) = 0u;
        return;
      }
      bool coin_ok = (((x_coin_bits >> 8) & 0x7Fu) < 112u);
      uint16_t e4_pair = f32x2_to_e4m3x2_rn(x0, x1);
      uint8_t e0 = uint8_t(e4_pair & 0xFFu);
      uint8_t e1 = uint8_t(e4_pair >> 8);
      if (coin_ok) {
        if ((e0 & 0x7Fu) < sb) e0 = (e0 & 0x87u) | se;
        if ((e1 & 0x7Fu) < sb) e1 = (e1 & 0x87u) | se;
      }
      *reinterpret_cast<uint16_t*>(&sPrime[r][lc0_swiz]) = uint16_t(e0) | (uint16_t(e1) << 8);
    };
    process_row(g, c_row0 + k0, s_row0 + (kt << 3), alpha0, beta0, sb0, se0, d0, d1);
    if (hi_rows) {
      process_row(g + 8, c_row1 + k0, s_row1 + (kt << 3), alpha1, beta1, sb1, se1, d2, d3);
    }

    __syncthreads();
    if (tid < 64 && io_r < m) {
      *reinterpret_cast<uint4*>(prime_out + (size_t)io_r * k + k0 + io_c16 * 16) =
          reinterpret_cast<const uint4*>(&sPrime[io_r][0])[io_c16_swiz];
    }

    uint32_t pa0 = load4(&sPrime[g][ca0]);
    uint32_t pa1 = hi_rows ? load4(&sPrime[g + 8][ca0]) : 0u;
    uint32_t pa2 = load4(&sPrime[g][ca1]);
    uint32_t pa3 = hi_rows ? load4(&sPrime[g + 8][ca1]) : 0u;
    uint32_t pb0, pb1;
    if constexpr (FO_TILED_T) {
      pb0 = load4(&sFo[cur][p_col][fo_pb0_off]);
      pb1 = load4(&sFo[cur][p_col][fo_pb1_off]);
    } else {
      const int fo_c4 = wid_n * 8 + (g & 4);
      const int fo_row_off = g & 3;
      const int fo_base_lane = ((g & 4) << 2) + t;
      const uint32_t fo_sel01 = uint32_t(fo_row_off) | (uint32_t(fo_row_off + 4) << 4);
      auto load_fo_col4 = [&](int kb) -> uint32_t {
        uint32_t u = load4(&sFo[cur][kb + fo_row_off][fo_c4]);
        uint32_t u0 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 0);
        uint32_t u1 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 4);
        uint32_t u2 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 8);
        uint32_t u3 = __shfl_sync(0xFFFFFFFFu, u, fo_base_lane + 12);
        uint32_t p01 = __byte_perm(u0, u1, fo_sel01);
        uint32_t p23 = __byte_perm(u2, u3, fo_sel01);
        return __byte_perm(p01, p23, 0x5410u);
      };
      const int ks = wid_k << 5;
      pb0 = load_fo_col4(ks + 4 * t);
      pb1 = load_fo_col4(ks + 16 + 4 * t);
    }
    mma_m16n8k32_mxf8_unit(p_d0, p_d1, p_d2, p_d3, pa0, pa1, pa2, pa3, pb0, pb1, p_d0, p_d1, p_d2, p_d3);

    if (kt + 1 < kt_end) ops_cp_async_wait<0>();
    __syncthreads();
  }

  // Combine wid_k == 1 into wid_k == 0 in SMEM, then atomically accumulate into L2 scratch->peel_accum!
  float (*sPeelHalf)[32] = reinterpret_cast<float (*)[32]>(&sF[0][0][0]);
  const int col_p = wid_n * 8 + 2 * t;
  if (wid_k == 1) {
    if (g < m) {
      sPeelHalf[g][col_p + 0] = p_d0;
      sPeelHalf[g][col_p + 1] = p_d1;
    }
    if (hi_rows && g + 8 < m) {
      sPeelHalf[g + 8][col_p + 0] = p_d2;
      sPeelHalf[g + 8][col_p + 1] = p_d3;
    }
  }
  __syncthreads();

  if (wid_k == 0) {
    if (g < m) {
      atomicAdd(&scratch->peel_accum[g][col_p + 0], p_d0 + sPeelHalf[g][col_p + 0]);
      atomicAdd(&scratch->peel_accum[g][col_p + 1], p_d1 + sPeelHalf[g][col_p + 1]);
    }
    if (hi_rows && g + 8 < m) {
      atomicAdd(&scratch->peel_accum[g + 8][col_p + 0], p_d2 + sPeelHalf[g + 8][col_p + 0]);
      atomicAdd(&scratch->peel_accum[g + 8][col_p + 1], p_d3 + sPeelHalf[g + 8][col_p + 1]);
    }
    __threadfence();
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t done = atomicAdd(&scratch->peel_done, 1u) + 1u;
    sIsLast = (done == gridDim.x) ? 1u : 0u;
    if (sIsLast) __threadfence();
  }
  __syncthreads();

  if (sIsLast && wid_k == 0) {
    if (g < m) {
      __nv_bfloat16* dst = peel_out + (size_t)g * 64ull;
      float e0, e1;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[g][col_p]), e0, e1);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta0 * e0, beta0 * e1);
      float pa0 = __ldcg(&scratch->peel_accum[g][col_p + 0]);
      float pa1 = __ldcg(&scratch->peel_accum[g][col_p + 1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(pa0, pa1);
    }
    if (hi_rows && g + 8 < m) {
      __nv_bfloat16* dst = peel_out + (size_t)(g + 8) * 64ull;
      float e0, e1;
      e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[g + 8][col_p]), e0, e1);
      *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta1 * e0, beta1 * e1);
      float pa2 = __ldcg(&scratch->peel_accum[g + 8][col_p + 0]);
      float pa3 = __ldcg(&scratch->peel_accum[g + 8][col_p + 1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(pa2, pa3);
    }
  }
}

constexpr size_t kDecPrepSmemTiledT = 53248;   // 52 KB (FO_TILED_T=true)
constexpr size_t kDecPrepSmemLegacy = 55296;   // 54 KB (FO_TILED_T=false)
constexpr size_t kDecPrepSmemStage123 = 45056; // 44 KB (< 48 KB default)

static bool g_attr_dp[2][2] = {{false, false}, {false, false}};
static bool g_attr_dp_quad[2][2] = {{false, false}, {false, false}};

// PEARL_DEC_PREP_MODE:
//   0 = force 1-CTA 256-thread slim-L1I
//   1 = force 2-kernel PDL Multi-CTA split-K (when d_scratch_u32 != nullptr)
//  -1 = auto (default: 2-kernel split-K for n_k64 >= 32 && m > 8 when d_scratch_u32 != nullptr, else 1-CTA)
inline int dec_prep_mode() {
  static const int mode = []() -> int {
    if (const char* v = std::getenv("PEARL_DEC_PREP_MODE")) {
      return std::atoi(v);
    }
    return -1;
  }();
  return mode;
}

// PEARL_DEC_QUAD_B3 (default ON = 1): 4-lane cooperative quad BLAKE3 in decode-prep Stages 2/2b/3/4a
inline bool dec_quad_b3_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_DEC_QUAD_B3")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

// PEARL_MERKLE_QUAD_B3 (default ON = 1): hybrid scalar-wide + quad-lane narrow Merkle reduce & finish+finalize_a_keys
inline bool merkle_quad_b3_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_MERKLE_QUAD_B3")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

// PEARL_PF_QUAD_B3 (default ON = 1 in v0.8.0): quad-lane BLAKE3 in prefill fused prequant+Merkle leaf kernels
inline bool pf_quad_b3_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_PF_QUAD_B3")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

template <bool FUSE_RMSNORM>
inline void launch_decode_prep_dispatch(
    const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
    const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
    int8_t* d_codes, uint16_t* d_scales,
    const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
    const uint8_t* d_f_a, const uint8_t* d_f_b,
    DeviceAKeys* d_a_keys_out,
    uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
    int m, int k, cudaStream_t st, bool f_b_tiled_t, uint32_t* d_scratch_u32,
    const DecodeStats* d_dec_stats) {
  if (m <= 0 || k <= 0) return;
  const int n_k64 = k >> 6;
  const int mode = dec_prep_mode();
  const bool quad_b3 = dec_quad_b3_enabled();
  // Measured on GB10 sm_121a: 2-kernel PDL Multi-CTA split-K (mode 1) beats 1-CTA on ALL decode
  // shapes M=4..16 (-3.5 to -8.2 us/call vs mode 0, -12 to -20 us/call vs Wave 1).
  const bool use_splitk = (d_scratch_u32 != nullptr && n_k64 >= 4) && (mode != 0);
  if (use_splitk) {
    auto* scratch = reinterpret_cast<DecPrepScratch*>(d_scratch_u32);
    if (quad_b3) {
      launch_pdl_ops(k_decode_prep_stage123_impl<FUSE_RMSNORM, true>, dim3(1), dim3(256), kDecPrepSmemStage123, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8, d_a_keys_out, d_inv_alpha_out, scratch, m, k,
                     d_dec_stats);
    } else {
      launch_pdl_ops(k_decode_prep_stage123_impl<FUSE_RMSNORM, false>, dim3(1), dim3(256), kDecPrepSmemStage123, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8, d_a_keys_out, d_inv_alpha_out, scratch, m, k,
                     d_dec_stats);
    }
    const int g_ctas = std::min(n_k64, (n_k64 >= 32) ? 8 : 4);
    if (f_b_tiled_t) {
      launch_pdl_ops(k_decode_prep_nq_splitk_impl<true>, dim3(g_ctas), dim3(256), 0, st,
                     d_codes, d_scales, d_f_a, d_f_b, scratch, d_prime_out, d_peel_out, m, k);
    } else {
      launch_pdl_ops(k_decode_prep_nq_splitk_impl<false>, dim3(g_ctas), dim3(256), 0, st,
                     d_codes, d_scales, d_f_a, d_f_b, scratch, d_prime_out, d_peel_out, m, k);
    }
    return;
  }

  constexpr int ridx = FUSE_RMSNORM ? 1 : 0;
  if (f_b_tiled_t) {
    if (quad_b3) {
      if (!g_attr_dp_quad[ridx][1]) {
        cudaFuncSetAttribute(k_decode_prep_a_impl<FUSE_RMSNORM, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemTiledT);
        g_attr_dp_quad[ridx][1] = true;
      }
      launch_pdl_ops(k_decode_prep_a_impl<FUSE_RMSNORM, true, true>, dim3(1), dim3(256), kDecPrepSmemTiledT, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8,
                     d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, d_dec_stats);
    } else {
      if (!g_attr_dp[ridx][1]) {
        cudaFuncSetAttribute(k_decode_prep_a_impl<FUSE_RMSNORM, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemTiledT);
        g_attr_dp[ridx][1] = true;
      }
      launch_pdl_ops(k_decode_prep_a_impl<FUSE_RMSNORM, true, false>, dim3(1), dim3(256), kDecPrepSmemTiledT, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8,
                     d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, d_dec_stats);
    }
  } else {
    if (quad_b3) {
      if (!g_attr_dp_quad[ridx][0]) {
        cudaFuncSetAttribute(k_decode_prep_a_impl<FUSE_RMSNORM, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemLegacy);
        g_attr_dp_quad[ridx][0] = true;
      }
      launch_pdl_ops(k_decode_prep_a_impl<FUSE_RMSNORM, false, true>, dim3(1), dim3(256), kDecPrepSmemLegacy, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8,
                     d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, d_dec_stats);
    } else {
      if (!g_attr_dp[ridx][0]) {
        cudaFuncSetAttribute(k_decode_prep_a_impl<FUSE_RMSNORM, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemLegacy);
        g_attr_dp[ridx][0] = true;
      }
      launch_pdl_ops(k_decode_prep_a_impl<FUSE_RMSNORM, false, false>, dim3(1), dim3(256), kDecPrepSmemLegacy, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8,
                     d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, d_dec_stats);
    }
  }
}

}  // namespace

void launch_fill_idle_a(int8_t* d_a_codes, float* d_sumsq, float* d_amax,
                        int m, int k, uint64_t seed, cudaStream_t st) {
  k_fill_idle_a<<<m, 256, 0, st>>>(d_a_codes, d_sumsq, d_amax, m, k, seed);
}

void launch_fill_idle_a_merkle(int8_t* d_a_codes, float* d_sumsq, float* d_amax,
                               int m, int k, uint64_t seed,
                               const uint32_t* d_key8, uint32_t* d_scratch_u32,
                               uint32_t* d_root8, cudaStream_t st) {
  if (m > 0 && (k % 1024) == 0) {
    int lpr = k / 1024;
    size_t num_leaves = (size_t)m * (size_t)lpr;
    int blocks = (int)((num_leaves + 127ull) / 128ull);
    uint32_t* out_cvs = (num_leaves == 1ull) ? d_root8 : d_scratch_u32;
    bool fused = true;
    if (lpr == 4) {
      k_fill_idle_a_merkle_leaves<4><<<blocks, 128, 0, st>>>(
          reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8, out_cvs);
    } else if (lpr == 2) {
      k_fill_idle_a_merkle_leaves<2><<<blocks, 128, 0, st>>>(
          reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8, out_cvs);
    } else if (lpr == 8) {
      k_fill_idle_a_merkle_leaves<8><<<blocks, 128, 0, st>>>(
          reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8, out_cvs);
    } else if (lpr == 1) {
      k_fill_idle_a_merkle_leaves<1><<<blocks, 128, 0, st>>>(
          reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8, out_cvs);
    } else {
      fused = false;
    }
    if (fused) {
      if (num_leaves > 1ull) {
        launch_merkle_reduce_leaves(d_scratch_u32, num_leaves, d_key8, d_root8, st);
      }
      return;
    }
  }
  launch_fill_idle_a(d_a_codes, d_sumsq, d_amax, m, k, seed, st);
  launch_merkle_root_1024(d_a_codes, (size_t)m * (size_t)k, d_key8, d_scratch_u32, d_root8, st);
}

void launch_fill_unit_scales(uint16_t* d_scales, size_t count, cudaStream_t st) {
  int blocks = (int)std::min<size_t>((count + 255ull) / 256ull, 4096ull);
  k_fill_unit_scales<<<blocks, 256, 0, st>>>(d_scales, count);
}

void launch_prequant_bf16(const __nv_bfloat16* d_in, int8_t* d_codes, uint16_t* d_scales,
                          float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st) {
  int threads = (k <= 2048) ? 128 : 128;  // 640/128 = 5 exact blocks/thread for k=5120, half reduction overhead!
  k_prequant_bf16<<<rows, threads, 0, st>>>(d_in, d_codes, d_scales, d_sumsq, d_amax, rows, k);
}

void launch_prequant_mia_l1_fp8(const uint8_t* d_l1_fp8, const uint8_t* d_ue8m0_scales,
                                int8_t* d_codes, uint16_t* d_scales,
                                float* d_sumsq, float* d_amax, int n, int k, cudaStream_t st) {
  k_prequant_mia_l1_fp8<<<n, 256, 0, st>>>(d_l1_fp8, d_ue8m0_scales, d_codes, d_scales, d_sumsq, d_amax, n, k);
}

void launch_prequant_mia_l1_fp8_cat2(const uint8_t* d_l1_fp8_0, const uint8_t* d_ue8m0_0,
                                     const uint8_t* d_l1_fp8_1, const uint8_t* d_ue8m0_1,
                                     int n_split,
                                     int8_t* d_codes, uint16_t* d_scales,
                                     float* d_sumsq, float* d_amax, int n, int k, cudaStream_t st) {
  k_prequant_mia_l1_fp8_cat2<<<n, 256, 0, st>>>(
      d_l1_fp8_0, d_ue8m0_0, d_l1_fp8_1, d_ue8m0_1, n_split, d_codes, d_scales, d_sumsq, d_amax, n, k);
}

void launch_swiglu_act_quant_bf16_to_fp8(const __nv_bfloat16* d_w13_bf16,
                                         uint8_t* d_hq, uint8_t* d_hs,
                                         int m, int n_inter, cudaStream_t st) {
  if (m <= 0 || n_inter <= 0 || (n_inter % 32) != 0) return;
  const size_t total_blocks = (size_t)m * (size_t)(n_inter >> 5);
  const int blocks = (int)((total_blocks + 31ull) / 32ull);
  k_swiglu_act_quant_bf16_to_fp8<<<blocks, 128, 0, st>>>(d_w13_bf16, d_hq, d_hs, m, n_inter);
}

void launch_prequant_row_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                             int8_t* d_codes, uint16_t* d_scales,
                             float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st) {
  int blocks = (rows + 3) / 4;
  k_prequant_row_fp8<<<blocks, 128, 0, st>>>(d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, rows, k);
}

void launch_exact_stats(const int8_t* d_codes, const uint16_t* d_scales,
                        float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st) {
  k_exact_stats<<<rows, 256, 0, st>>>(d_codes, d_scales, d_sumsq, d_amax, rows, k);
}

void launch_merkle_reduce_leaves(uint32_t* d_scratch_u32, size_t num_leaves, const uint32_t* d_key8,
                                 uint32_t* d_root8, cudaStream_t st) {
  if (num_leaves <= 1ull) return;
  const bool quad = merkle_quad_b3_enabled();
  size_t cur = num_leaves;
  uint32_t* src = d_scratch_u32;
  uint32_t* dst = d_scratch_u32 + num_leaves * 8ull;
  while (cur > 256ull) {
    if (cur <= 16384ull) {
      size_t next = (cur + 63ull) >> 6;
      if (quad) {
        k_merkle_reduce_64<true><<<(int)next, 32, 0, st>>>(src, dst, d_key8, cur);
      } else {
        k_merkle_reduce_64<false><<<(int)next, 32, 0, st>>>(src, dst, d_key8, cur);
      }
      cur = next;
    } else {
      size_t next = (cur + 255ull) >> 8;
      if (quad) {
        k_merkle_reduce_256<true><<<(int)next, 128, 0, st>>>(src, dst, d_key8, cur);
      } else {
        k_merkle_reduce_256<false><<<(int)next, 128, 0, st>>>(src, dst, d_key8, cur);
      }
      cur = next;
    }
    std::swap(src, dst);
  }
  if (quad) {
    k_merkle_finish<true><<<1, 128, 0, st>>>(src, d_root8, d_key8, (int)cur);
  } else {
    k_merkle_finish<false><<<1, 128, 0, st>>>(src, d_root8, d_key8, (int)cur);
  }
}

void launch_merkle_root_1024(const void* d_data, size_t num_bytes, const uint32_t* d_key8,
                             uint32_t* d_scratch_u32, uint32_t* d_root8, cudaStream_t st) {
  size_t num_leaves = (num_bytes + 1023ull) / 1024ull;
  if (num_leaves == 0) num_leaves = 1;
  uint32_t* buf0 = d_scratch_u32;

  int blocks = (int)((num_leaves + 127ull) / 128ull);
  k_merkle_leaves_1024<<<blocks, 128, 0, st>>>(
      reinterpret_cast<const uint8_t*>(d_data), num_bytes, d_key8,
      (num_leaves == 1) ? d_root8 : buf0, num_leaves);
  if (num_leaves == 1) return;
  launch_merkle_reduce_leaves(d_scratch_u32, num_leaves, d_key8, d_root8, st);
}

static void launch_merkle_reduce_and_finish_pair(
    uint32_t* buf_a0, uint32_t* buf_a1, size_t la, uint32_t* d_root_a8,
    uint32_t* buf_b0, uint32_t* buf_b1, size_t lb, uint32_t* d_root_b8,
    const uint32_t* d_key8, cudaStream_t st,
    const uint32_t* d_seed_b8, uint32_t m_rows, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* d_a_keys_out) {
  const bool quad = merkle_quad_b3_enabled();
  size_t cur_a = la, cur_b = lb;
  uint32_t *src_a = buf_a0, *dst_a = buf_a1;
  uint32_t *src_b = buf_b0, *dst_b = buf_b1;

  // Multi-level dual-tree reduction: 64x (1-warp, <=16384 leaves -> <=256 in 1 launch!) or 256x (<=65536 -> <=256 in 1 launch!)
  // PDL-chained across reduce -> finish_pair -> noisy_quant when PEARL_PDL=1!
  while (cur_a > 256ull || cur_b > 256ull) {
    const size_t max_cur = (cur_a > cur_b) ? cur_a : cur_b;
    if (max_cur <= 16384ull) {
      const size_t blocks_a = (cur_a > 256ull) ? ((cur_a + 63ull) >> 6) : 0ull;
      const size_t blocks_b = (cur_b > 256ull) ? ((cur_b + 63ull) >> 6) : 0ull;
      if (quad) {
        launch_pdl_ops(k_merkle_reduce_64_pair<true>, dim3((unsigned int)(blocks_a + blocks_b)), dim3(32), 0, st,
                       src_a, dst_a, cur_a, blocks_a, src_b, dst_b, cur_b, d_key8);
      } else {
        launch_pdl_ops(k_merkle_reduce_64_pair<false>, dim3((unsigned int)(blocks_a + blocks_b)), dim3(32), 0, st,
                       src_a, dst_a, cur_a, blocks_a, src_b, dst_b, cur_b, d_key8);
      }
      if (blocks_a > 0ull) { cur_a = blocks_a; std::swap(src_a, dst_a); }
      if (blocks_b > 0ull) { cur_b = blocks_b; std::swap(src_b, dst_b); }
    } else {
      const size_t blocks_a = (cur_a > 256ull) ? ((cur_a + 255ull) >> 8) : 0ull;
      const size_t blocks_b = (cur_b > 256ull) ? ((cur_b + 255ull) >> 8) : 0ull;
      if (quad) {
        launch_pdl_ops(k_merkle_reduce_256_pair<true>, dim3((unsigned int)(blocks_a + blocks_b)), dim3(128), 0, st,
                       src_a, dst_a, cur_a, blocks_a, src_b, dst_b, cur_b, d_key8);
      } else {
        launch_pdl_ops(k_merkle_reduce_256_pair<false>, dim3((unsigned int)(blocks_a + blocks_b)), dim3(128), 0, st,
                       src_a, dst_a, cur_a, blocks_a, src_b, dst_b, cur_b, d_key8);
      }
      if (blocks_a > 0ull) { cur_a = blocks_a; std::swap(src_a, dst_a); }
      if (blocks_b > 0ull) { cur_b = blocks_b; std::swap(src_b, dst_b); }
    }
  }

  if (cur_a > 1ull || cur_b > 1ull) {
    if (quad) {
      launch_pdl_ops(k_merkle_finish_pair_and_finalize_a_keys<true>, dim3(1), dim3(256), 0, st,
                     src_a, (int)cur_a, d_root_a8, src_b, (int)cur_b, d_root_b8, d_key8,
                     d_seed_b8, m_rows, hash_id_a, h, d_a_keys_out);
    } else {
      launch_pdl_ops(k_merkle_finish_pair_and_finalize_a_keys<false>, dim3(1), dim3(256), 0, st,
                     src_a, (int)cur_a, d_root_a8, src_b, (int)cur_b, d_root_b8, d_key8,
                     d_seed_b8, m_rows, hash_id_a, h, d_a_keys_out);
    }
  } else if (d_a_keys_out != nullptr) {
    launch_pdl_ops(k_finalize_a_keys, dim3(1), dim3(2), 0, st,
                   d_root_a8, d_root_b8, d_key8, d_seed_b8, m_rows, hash_id_a, h, d_a_keys_out);
  }
}

void launch_merkle_roots_pair_1024(const void* d_data_a, size_t bytes_a,
                                   const void* d_data_b, size_t bytes_b,
                                   const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                   uint32_t* d_root_a8, uint32_t* d_root_b8, cudaStream_t st,
                                   const uint32_t* d_seed_b8, uint32_t m_rows,
                                   uint8_t hash_id_a, uint32_t h,
                                   DeviceAKeys* d_a_keys_out) {
  size_t la = std::max<size_t>(1ull, (bytes_a + 1023ull) / 1024ull);
  size_t lb = std::max<size_t>(1ull, (bytes_b + 1023ull) / 1024ull);
  uint32_t* buf_a0 = d_scratch_u32;
  uint32_t* buf_a1 = buf_a0 + la * 8ull;
  uint32_t* buf_b0 = buf_a1 + la * 8ull;
  uint32_t* buf_b1 = buf_b0 + lb * 8ull;

  int blocks = (int)((la + lb + 127ull) / 128ull);
  k_merkle_leaves_pair_1024<<<blocks, 128, 0, st>>>(
      reinterpret_cast<const uint8_t*>(d_data_a), bytes_a, la, (la == 1) ? d_root_a8 : buf_a0,
      reinterpret_cast<const uint8_t*>(d_data_b), bytes_b, lb, (lb == 1) ? d_root_b8 : buf_b0,
      d_key8);

  launch_merkle_reduce_and_finish_pair(
      buf_a0, buf_a1, la, d_root_a8, buf_b0, buf_b1, lb, d_root_b8, d_key8, st,
      d_seed_b8, m_rows, hash_id_a, h, d_a_keys_out);
}

void launch_prequant_row_fp8_merkle(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                                    int8_t* d_codes, uint16_t* d_scales,
                                    float* d_sumsq, float* d_amax,
                                    const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                    uint32_t* d_root_codes8, uint32_t* d_root_scales8,
                                    int rows, int k, cudaStream_t st,
                                    const uint32_t* d_seed_b8,
                                    uint8_t hash_id_a, uint32_t h,
                                    DeviceAKeys* d_a_keys_out) {
  size_t bytes_a = (size_t)rows * (size_t)k;
  size_t bytes_b = (size_t)rows * (size_t)(k >> 3) * 2ull;
  size_t la = std::max<size_t>(1ull, (bytes_a + 1023ull) / 1024ull);
  size_t lb = std::max<size_t>(1ull, (bytes_b + 1023ull) / 1024ull);
  uint32_t* buf_a0 = d_scratch_u32;
  uint32_t* buf_a1 = buf_a0 + la * 8ull;
  uint32_t* buf_b0 = buf_a1 + la * 8ull;
  uint32_t* buf_b1 = buf_b0 + lb * 8ull;

  uint32_t* out_a = (la == 1) ? d_root_codes8 : buf_a0;
  uint32_t* out_b = (lb == 1) ? d_root_scales8 : buf_b0;

  const bool pf_quad = pf_quad_b3_enabled();
  bool fused = false;
  if (rows > 0 && k == 1280) {
    if (rows >= 2560) {
      // RTILE=32 -> 40 code leaves + 10 scale leaves, 40 KB SMEM -> 2 CTAs/SM (1 exact wave on M=3072)
      int blocks = (rows + 31) / 32;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<32, 1280, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<32, 1280, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    } else {
      // Small/medium M (incl. Qh=1536, Q=1680, Q=2056): RTILE=16 avoids the 65-CTA wave-2 cliff (20 KB SMEM, 4 CTAs/SM)
      int blocks = (rows + 15) / 16;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<16, 1280, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<16, 1280, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    }
    fused = true;
  } else if (rows > 0 && k == 2048) {
    if (rows >= 2560) {
      // Streaming 256B-chunk RTILE=32 -> 64 code leaves + 16 scale leaves, 16 KB SMEM -> 6 CTAs/SM
      int blocks = (rows + 31) / 32;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<32, 2048, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<32, 2048, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    } else if (rows >= 1024) {
      // Streaming 256B-chunk RTILE=16 -> 32 code leaves + 8 scale leaves, 8 KB SMEM:
      // exact 96 CTAs = 2 waves on Qh=1536 and 129 CTAs on Q=2056 (eliminates 65-CTA wave-2 cliff!)
      int blocks = (rows + 15) / 16;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<16, 2048, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<16, 2048, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    } else {
      // Small M (e.g. M=512): RTILE=8 -> 64 CTAs (saturates all 48 SMs, 16 KB SMEM)
      int blocks = (rows + 7) / 8;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<8, 2048, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<8, 2048, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    }
    fused = true;
  } else if (rows > 0 && k == 5120) {
    if (rows >= 2048) {
      // Streaming 256B-chunk RTILE=16 -> 80 code leaves + 20 scale leaves, 20 KB SMEM -> 4 CTAs/SM (1 exact wave on M=3072)
      int blocks = (rows + 15) / 16;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<16, 5120, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<16, 5120, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    } else {
      // Small/medium M (e.g. M=512): RTILE=8 -> 64 CTAs (fills all 48 SMs instead of 32 CTAs!)
      int blocks = (rows + 7) / 8;
      if (pf_quad) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<8, 5120, true>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<8, 5120, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8, out_a, la, out_b, lb, rows);
      }
    }
    fused = true;
  }

  if (!fused) {
    launch_prequant_row_fp8(d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, rows, k, st);
    launch_merkle_roots_pair_1024(d_codes, bytes_a, d_scales, bytes_b, d_key8, d_scratch_u32,
                                  d_root_codes8, d_root_scales8, st,
                                  d_seed_b8, (uint32_t)rows, hash_id_a, h, d_a_keys_out);
    return;
  }

  launch_merkle_reduce_and_finish_pair(
      buf_a0, buf_a1, la, d_root_codes8, buf_b0, buf_b1, lb, d_root_scales8, d_key8, st,
      d_seed_b8, (uint32_t)rows, hash_id_a, h, d_a_keys_out);
}

void launch_decode_prep_a_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                              int8_t* d_codes, uint16_t* d_scales,
                              const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                              const uint8_t* d_f_a, const uint8_t* d_f_b,
                              DeviceAKeys* d_a_keys_out,
                              uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                              int m, int k, cudaStream_t st,
                              bool f_b_tiled_t, uint32_t* d_scratch_u32,
                              const DecodeStats* d_dec_stats) {
  launch_decode_prep_dispatch<false>(
      d_row_fp8, d_ue8m0_row, static_cast<const __nv_bfloat16*>(nullptr),
      static_cast<const __nv_bfloat16*>(nullptr), 0.0f,
      d_codes, d_scales, d_key_a8, d_seed_b8,
      d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out,
      m, k, st, f_b_tiled_t, d_scratch_u32, d_dec_stats);
}

void launch_decode_prep_a_rmsnorm(const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
                                  int8_t* d_codes, uint16_t* d_scales,
                                  const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                                  const uint8_t* d_f_a, const uint8_t* d_f_b,
                                  DeviceAKeys* d_a_keys_out,
                                  uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                                  int m, int k, cudaStream_t st,
                                  bool f_b_tiled_t, uint32_t* d_scratch_u32,
                                  const DecodeStats* d_dec_stats) {
  launch_decode_prep_dispatch<true>(
      static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
      d_x_bf16, d_norm_w, eps,
      d_codes, d_scales, d_key_a8, d_seed_b8,
      d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out,
      m, k, st, f_b_tiled_t, d_scratch_u32, d_dec_stats);
}

void launch_finalize_a_keys(const uint32_t* d_root_codes8, const uint32_t* d_root_scales8,
                            const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                            uint32_t m, uint8_t hash_id_a, uint32_t h,
                            DeviceAKeys* d_out, cudaStream_t st) {
  launch_pdl_ops(k_finalize_a_keys, dim3(1), dim3(2), 0, st,
                 d_root_codes8, d_root_scales8, d_key_a8, d_seed_b8, m, hash_id_a, h, d_out);
}

void launch_generate_noise_lines(const uint32_t* d_noise_key8, uint8_t side, uint8_t factor,
                                 uint8_t* d_out, int num_lines, cudaStream_t st,
                                 uint8_t* d_out_tiled_t) {
  if (d_out_tiled_t != nullptr && (num_lines % 64) == 0 && num_lines > 0) {
    k_generate_noise_lines_tiled_t<<<num_lines / 64, 64, 0, st>>>(
        d_noise_key8, side, factor, d_out, d_out_tiled_t, num_lines);
    return;
  }
  int blocks = (num_lines + 127) / 128;
  k_generate_noise_lines<<<blocks, 128, 0, st>>>(d_noise_key8, side, factor, d_out, num_lines);
}

static inline bool nq_f32x2_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_F32X2")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: bit-exact packed f32x2 + magic-bias prmt dequant
  }();
  return on;
}

static inline bool nq_f16_peel_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_F16_PEEL")) {
      return std::atoi(v) != 0;
    }
    return false;  // Default OFF: bit-exact mxf8f6f4 m16n8k32 peel; set =1 to A/B test f16x2 register-direct peel
  }();
  return on;
}

template <int WARPS>
static inline void dispatch_nq_bk128(
    const int8_t* d_codes, const uint16_t* d_scales,
    const float* d_sumsq, const float* d_amax,
    const uint32_t* d_noise_key8, uint8_t side,
    const uint8_t* d_f_self, const uint8_t* d_f_other,
    uint8_t* d_prime_out, uint8_t* d_e_out,
    float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
    int rows, int k, int blocks, cudaStream_t st,
    bool f_other_tiled_t, bool use_f32x2, bool use_f16_peel) {
  constexpr int NTHREADS = WARPS * 32;
  if (use_f32x2) {
    if (use_f16_peel) {
      if (f_other_tiled_t) {
        launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, true, true, true>,
                       dim3(blocks), dim3(NTHREADS), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      } else {
        launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, false, true, true>,
                       dim3(blocks), dim3(NTHREADS), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      }
    } else {
      if (f_other_tiled_t) {
        launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, true, true, false>,
                       dim3(blocks), dim3(NTHREADS), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      } else {
        launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, false, true, false>,
                       dim3(blocks), dim3(NTHREADS), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      }
    }
  } else {
    if (f_other_tiled_t) {
      launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, true, false, false>,
                     dim3(blocks), dim3(NTHREADS), 0, st,
                     d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                     d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    } else {
      launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, false, false, false>,
                     dim3(blocks), dim3(NTHREADS), 0, st,
                     d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                     d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    }
  }
}

void launch_noisy_quant(const int8_t* d_codes, const uint16_t* d_scales,
                        const float* d_sumsq, const float* d_amax,
                        const uint32_t* d_noise_key8, uint8_t side,
                        const uint8_t* d_f_self, const uint8_t* d_f_other,
                        uint8_t* d_prime_out, uint8_t* d_e_out,
                        float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                        int rows, int k, cudaStream_t st,
                        bool f_other_tiled_t) {
  if (rows <= 0 || k <= 0) return;
  const bool tc_peel_a = (d_peel_out != nullptr && d_f_other != nullptr && side == 0);
  const bool scalar_peel_b = (d_peel_out != nullptr && d_f_other != nullptr && side != 0);
  const bool use_f32x2 = nq_f32x2_enabled();
  const bool use_f16_peel = nq_f16_peel_enabled();
  if (tc_peel_a) {
    // Measured on GB10 sm_121a:
    //   - rows >= 2304: BK=128 WARPS=4 (64 rows/CTA, 128 threads -> 48 CTAs = 1 CTA/SM on Q=3072)
    //   - 1024 <= rows < 2304 (PEARL_NQ_BK128_MID=1): BK=128 WARPS=2 (32 rows/CTA, 64 threads ->
    //     exact 48 CTAs on Qh=1536, 53 CTAs on Q=1680, 65 CTAs on Q=2056)
    //   - rows < 1024: legacy 8-CTA/SM k_noisy_quant_sm121_impl (16 rows/CTA, 128 threads)
    if ((k & 127) == 0 && k > 0 && rows >= 2304) {
      int blocks = (rows + 63) / 64;
      dispatch_nq_bk128<4>(d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                           d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
                           rows, k, blocks, st, f_other_tiled_t, use_f32x2, use_f16_peel);
      return;
    }
    if ((k & 127) == 0 && k > 0 && rows >= 1024 && nq_bk128_mid_enabled()) {
      int blocks = (rows + 31) / 32;
      dispatch_nq_bk128<2>(d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                           d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
                           rows, k, blocks, st, f_other_tiled_t, use_f32x2, use_f16_peel);
      return;
    }
    int blocks = (rows + 15) / 16;
    if (use_f32x2) {
      if (f_other_tiled_t) {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, true, true>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      } else {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, false, true>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      }
    } else {
      if (f_other_tiled_t) {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, true, false>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      } else {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, false, false>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
      }
    }
  } else if (scalar_peel_b) {
    int blocks = (rows + 15) / 16;
    if (use_f32x2) {
      k_noisy_quant_sm121_impl<false, true, false, true><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    } else {
      k_noisy_quant_sm121_impl<false, true, false, false><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    }
  } else {
    int blocks = (rows + 15) / 16;
    if (use_f32x2) {
      k_noisy_quant_sm121_impl<false, false, false, true><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    } else {
      k_noisy_quant_sm121_impl<false, false, false, false><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    }
  }
}

void warm_ops_smem_attributes() {
  (void)ops_pdl_enabled();
  (void)nq_bk128_mid_enabled();
  (void)nq_f32x2_enabled();
  (void)nq_f16_peel_enabled();
  (void)dec_prep_mode();
  cudaFuncSetAttribute(k_decode_prep_a_impl<false, false>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemLegacy);
  g_attr_dp[0][0] = true;
  cudaFuncSetAttribute(k_decode_prep_a_impl<false, true>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemTiledT);
  g_attr_dp[0][1] = true;
  cudaFuncSetAttribute(k_decode_prep_a_impl<true, false>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemLegacy);
  g_attr_dp[1][0] = true;
  cudaFuncSetAttribute(k_decode_prep_a_impl<true, true>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kDecPrepSmemTiledT);
  g_attr_dp[1][1] = true;
}

}  // namespace pearl
