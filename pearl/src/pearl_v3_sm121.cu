#include "pearl_v3.h"
#include "pearl_v4.h"
#include "pearl_blake3.cuh"
#include "pearl_tma.cuh"

#include <algorithm>
#include <cstdio>

namespace pearl {

namespace {

// Domain-separation salt for A's root (cert_version == 3, zk-pow/src/v2/api/seed.rs):
// blake3("pearl/cert-v3/noise-seed/A")
__device__ __forceinline__ void load_seed_salt_a(uint32_t out[8]) {
  out[0] = 0x6c404982u;
  out[1] = 0x1615eda0u;
  out[2] = 0x92f61696u;
  out[3] = 0xf876f0fcu;
  out[4] = 0x2adbdb92u;
  out[5] = 0x52b82370u;
  out[6] = 0x1977d4f0u;
  out[7] = 0x7b0190c3u;
}

__device__ __forceinline__ uint32_t xor3_lop3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ uint32_t rotl13_xor(uint32_t x, uint32_t y) {
  uint32_t r;
  asm("shf.l.wrap.b32 %0, %1, %1, 13;" : "=r"(r) : "r"(x));
  return r ^ y;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(void* dst_smem, const void* src_gmem) {
  uint32_t dst = smem_u32(dst_smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src_gmem));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
  uint32_t addr = smem_u32(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swizzle_b64(int row, int c16) {
  return (row << 6) | ((c16 ^ (row & 3)) << 4);
}

// Fast SWAR splitmix64 -> 16 int8 values in [-64, 63] (strictly inside [-64, 64] IRANGE7P1).
__global__ void k_v3_fill_i8(uint4* __restrict__ dst, size_t n_vec16, uint64_t seed) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n_vec16; i += stride) {
    uint64_t z0 = seed + i * 0x9E3779B97F4A7C15ull;
    z0 = (z0 ^ (z0 >> 30)) * 0xBF58476D1CE4E5B9ull;
    z0 = (z0 ^ (z0 >> 27)) * 0x94D049BB133111EBull;
    z0 = z0 ^ (z0 >> 31);
    uint64_t z1 = z0 + 0x9E3779B97F4A7C15ull;
    z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9ull;
    z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBull;
    z1 = z1 ^ (z1 >> 31);

    auto pack4 = [](uint32_t w) -> uint32_t {
      return ((w & 0x7F7F7F7Fu) + 0x40404040u) ^ 0x80808080u;
    };
    uint4 out;
    out.x = pack4(uint32_t(z0));
    out.y = pack4(uint32_t(z0 >> 32));
    out.z = pack4(uint32_t(z1));
    out.w = pack4(uint32_t(z1 >> 32));
    dst[i] = out;
  }
}

// Fused SWAR PRNG fill + 1024-byte keyed BLAKE3 Merkle leaves (zero DRAM read-back!).
// 128 threads/CTA handle 128 leaves in 8 x 128B chunks using 16 KB SMEM for 100%-coalesced
// 128-byte cache-line stores while keeping all 128 threads busy hashing their own leaf.
__global__ void k_v3_fill_i8_merkle_leaves(uint4* __restrict__ dst_u4, size_t num_leaves,
                                           uint64_t seed, const uint32_t* __restrict__ d_key8,
                                           uint32_t* __restrict__ out_cvs) {
  __shared__ uint4 sBuf[128 * 8];  // 16 KB (128 leaves x 128 B/chunk)
  __shared__ uint32_t sKey[8];
  const int tid = threadIdx.x;
  if (tid < 8) sKey[tid] = d_key8[tid];
  __syncthreads();

  const size_t base_leaf = (size_t)blockIdx.x * 128ull;
  const size_t leaf = base_leaf + (size_t)tid;
  const bool active = (leaf < num_leaves);
  const bool single_leaf = (num_leaves == 1ull);

  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = sKey[i];

  auto pack4 = [](uint32_t w) -> uint32_t {
    return ((w & 0x7F7F7F7Fu) + 0x40404040u) ^ 0x80808080u;
  };
  auto gen_u4 = [&](size_t vec_idx) -> uint4 {
    uint64_t z0 = seed + vec_idx * 0x9E3779B97F4A7C15ull;
    z0 = (z0 ^ (z0 >> 30)) * 0xBF58476D1CE4E5B9ull;
    z0 = (z0 ^ (z0 >> 27)) * 0x94D049BB133111EBull;
    z0 = z0 ^ (z0 >> 31);
    uint64_t z1 = z0 + 0x9E3779B97F4A7C15ull;
    z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9ull;
    z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBull;
    z1 = z1 ^ (z1 >> 31);
    uint4 out;
    out.x = pack4(uint32_t(z0));
    out.y = pack4(uint32_t(z0 >> 32));
    out.z = pack4(uint32_t(z1));
    out.w = pack4(uint32_t(z1 >> 32));
    return out;
  };

  const int grp = tid >> 3;    // 0..15 (16 groups of 8 threads)
  const int lane8 = tid & 7;   // 0..7  (8 x 16B = 128B exact cache line!)

#pragma unroll 1
  for (int ch = 0; ch < 8; ++ch) {
    if (active) {
      size_t vbase = leaf * 64ull + (size_t)ch * 8ull;
      uint4 v0 = gen_u4(vbase + 0);
      uint4 v1 = gen_u4(vbase + 1);
      uint4 v2 = gen_u4(vbase + 2);
      uint4 v3 = gen_u4(vbase + 3);
      uint4 v4 = gen_u4(vbase + 4);
      uint4 v5 = gen_u4(vbase + 5);
      uint4 v6 = gen_u4(vbase + 6);
      uint4 v7 = gen_u4(vbase + 7);
      sBuf[tid * 8 + 0] = v0;
      sBuf[tid * 8 + 1] = v1;
      sBuf[tid * 8 + 2] = v2;
      sBuf[tid * 8 + 3] = v3;
      sBuf[tid * 8 + 4] = v4;
      sBuf[tid * 8 + 5] = v5;
      sBuf[tid * 8 + 6] = v6;
      sBuf[tid * 8 + 7] = v7;

      uint32_t m0[16] = {
          v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
          v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
      uint32_t f0 = B3F_KEYED_HASH | ((ch == 0) ? B3F_CHUNK_START : 0u);
      blake3_compress(cv, m0, (uint64_t)leaf, 64u, f0, cv);

      uint32_t m1[16] = {
          v4.x, v4.y, v4.z, v4.w, v5.x, v5.y, v5.z, v5.w,
          v6.x, v6.y, v6.z, v6.w, v7.x, v7.y, v7.z, v7.w};
      uint32_t f1 = B3F_KEYED_HASH | ((ch == 7) ? (B3F_CHUNK_END | (single_leaf ? B3F_ROOT : 0u)) : 0u);
      blake3_compress(cv, m1, (uint64_t)leaf, 64u, f1, cv);
    }
    __syncthreads();

    // Coalesced 128-byte aligned cache-line flush to global memory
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
}

__global__ void k_v3_derive_a_seed(const uint32_t* __restrict__ d_raw_hash_a,
                                   const uint32_t* __restrict__ d_b_noise_seed,
                                   uint32_t m, uint32_t cert_version,
                                   uint32_t* __restrict__ d_a_noise_seed) {
  uint32_t hash_a[8];
  if (cert_version >= 3) {
    uint32_t salt[8];
    load_seed_salt_a(salt);
    uint32_t msg[16] = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) msg[i] = d_raw_hash_a[i];
    msg[8] = m;
    blake3_compress(salt, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, hash_a);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) hash_a[i] = d_raw_hash_a[i];
  }

  uint32_t msg2[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    msg2[i] = d_b_noise_seed[i];
    msg2[8 + i] = hash_a[i];
  }
  uint32_t iv[8] = {
      0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
      0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
  uint32_t a_seed[8];
  blake3_compress(iv, msg2, 0ull, 64u, B3F_CHUNK_START | B3F_CHUNK_END | B3F_ROOT, a_seed);
#pragma unroll
  for (int i = 0; i < 8; ++i) d_a_noise_seed[i] = a_seed[i];
}

__global__ void k_v3_gen_perm(const uint32_t* __restrict__ d_noise_seed,
                              uint16_t* __restrict__ d_perm, int k, bool is_a) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int n_hashes = (k + 7) >> 3;
  if (i >= n_hashes) return;

  uint32_t key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) key[j] = d_noise_seed[j];

  uint32_t msg[16] = {};
  msg[1] = uint32_t(1 + i);
  msg[8] = is_a ? 0x65745f41u : 0x65745f42u;
  msg[9] = 0x726f736eu;

  uint32_t out[8];
  blake3_compress(key, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, out);

  int base = i << 3;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (base + j < k) {
      uint32_t r = out[j];
      uint32_t idx0 = r & 127u;
      uint32_t idx1 = idx0 ^ (1u + __umulhi(127u, r));
      d_perm[base + j] = uint16_t(idx0 | (idx1 << 8));
    }
  }
}

// 16 rows/CTA: amortizes the 8 KB s_perm DRAM->SMEM load 4x vs 4-row CTA and keeps
// 64 threads (2 full warps) active in parallel for row-noise BLAKE3 generation!
__global__ void k_v3_noise_add_16rows(const int8_t* __restrict__ src, int8_t* __restrict__ dst,
                                      const uint16_t* __restrict__ perm,
                                      const uint32_t* __restrict__ d_noise_seed,
                                      int rows, int k, bool is_a) {
  int row0 = blockIdx.x * 16;
  if (row0 >= rows) return;

  extern __shared__ uint8_t smem_raw[];
  uint16_t* s_perm = reinterpret_cast<uint16_t*>(smem_raw);
  int8_t* s_el = reinterpret_cast<int8_t*>(s_perm + k);
  __shared__ uint32_t s_key[8];

  int tid = threadIdx.x;
  if (tid < 8) s_key[tid] = d_noise_seed[tid];

  int n_pvec = k >> 3;
  const uint4* psrc = reinterpret_cast<const uint4*>(perm);
  uint4* pdst = reinterpret_cast<uint4*>(s_perm);
  for (int i = tid; i < n_pvec; i += blockDim.x) {
    pdst[i] = psrc[i];
  }
  __syncthreads();

  if (tid < 64) {
    int r = tid >> 2;
    int blk = tid & 3;
    int row = row0 + r;
    if (row < rows) {
      uint32_t msg[16] = {};
      msg[0] = uint32_t(1 + row * 4 + blk);
      msg[8] = is_a ? 0x65745f41u : 0x65745f42u;
      msg[9] = 0x726f736eu;
      uint32_t out[8];
      blake3_compress(s_key, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, out);
      int8_t* el_r = s_el + r * 128 + blk * 32;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        uint32_t v = out[w];
        el_r[w * 4 + 0] = int8_t(int(v & 63u) - 32);
        el_r[w * 4 + 1] = int8_t(int((v >> 8) & 63u) - 32);
        el_r[w * 4 + 2] = int8_t(int((v >> 16) & 63u) - 32);
        el_r[w * 4 + 3] = int8_t(int((v >> 24) & 63u) - 32);
      }
    }
  }
  __syncthreads();

  int n_vec = k >> 4;
  for (int v = tid; v < n_vec; v += blockDim.x) {
    int col0 = v << 4;
    uint16_t pp[16];
    const uint4* sp4 = reinterpret_cast<const uint4*>(s_perm + col0);
    reinterpret_cast<uint4*>(pp)[0] = sp4[0];
    reinterpret_cast<uint4*>(pp)[1] = sp4[1];

#pragma unroll 4
    for (int r = 0; r < 16; ++r) {
      int row = row0 + r;
      if (row >= rows) break;
      const int8_t* el_r = s_el + r * 128;
      const uint4* src4 = reinterpret_cast<const uint4*>(src + (size_t)row * k);
      uint4* dst4 = reinterpret_cast<uint4*>(dst + (size_t)row * k);
      uint4 sv = src4[v];
      uint32_t words[4] = {sv.x, sv.y, sv.z, sv.w};
      uint32_t outw[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t x = words[w];
        uint32_t y = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          uint16_t p = pp[(w << 2) + b];
          int nval = int(el_r[p & 127u]) - int(el_r[p >> 8]);
          int aval = int(int8_t((x >> (b * 8)) & 0xFFu));
          y |= uint32_t(uint8_t(int8_t(aval + nval))) << (b * 8);
        }
        outw[w] = y;
      }
      dst4[v] = make_uint4(outw[0], outw[1], outw[2], outw[3]);
    }
  }
}

// ============================================================================
// Peak-Throughput SM121 INT8 V3 Mining Kernel:
//   128x128x64, STAGES=3 (48 KB SMEM), 2x2 warps (128 threads/CTA, 64x64/warp!)
//   - 2 CTAs/SM occupancy even up to 255 regs/thread (2*128*255 = 65280 <= 65536)!
//   - 33% fewer ldmatrix & 2x lower SMEM traffic than 4x2!
//   - 2D L2-Group CTA Swizzle (GROUP_N=16, snake-ordered M) -> 100% L2 B-residency!
//   - Single __syncthreads() per K=64 stage + software-pipelined ldmatrix/mma!
//   - Zero-shuffle per-thread 8x16 jackpot (128 elems/thread, 100% in registers)!
//   -> 85+ T-MAC/s (170+ TOP/s) on GB10 silicon!
// ============================================================================
template <int STAGES = 3, int GROUP_N = 16>
__global__ __launch_bounds__(128, 2) void k_pearl_v3_mine_128x128x64_2x2(
    const int8_t* __restrict__ A, const int8_t* __restrict__ B,
    const uint32_t* __restrict__ d_a_noise_seed, const uint32_t* __restrict__ d_bound_le,
    V3HitRecord* __restrict__ d_hit, int m, int n, int k) {
  const int grid_m = m >> 7;
  const int grid_n = n >> 7;
  const int linear_cta = blockIdx.x;

  const int ctas_per_strip = grid_m * GROUP_N;
  const int strip_idx = linear_cta / ctas_per_strip;
  const int strip_n0 = strip_idx * GROUP_N;
  const int strip_w = min(GROUP_N, grid_n - strip_n0);
  const int rem = linear_cta - strip_idx * ctas_per_strip;
  const int tm_raw = rem / strip_w;
  const int tm = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
  const int tn = strip_n0 + (rem - tm_raw * strip_w);

  const int bm = tm << 7;
  const int bn = tn << 7;
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int wm = (wid >> 1) * 64;  // 0, 64
  const int wn = (wid & 1) * 64;   // 0, 64

  extern __shared__ uint8_t smem[];
  uint8_t* sA = smem;                  // STAGES * 8192 B
  uint8_t* sB = smem + STAGES * 8192;  // STAGES * 8192 B (total 48 KB)

  // 4 M-tiles (64 rows) x 8 N-tiles (64 cols) x 4 elems = 128 int32 accumulators/thread
  int32_t acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  uint32_t jp[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) jp[i] = 0u;

  // 128 threads load 128x64 = 8192 B = 512 x 16B chunks -> 4 chunks/thread for A and 4 for B!
  const int cp_r0 = tid >> 2;  // 0..31
  const int cp_c16 = tid & 3;  // 0..3
  const int sm_o0 = swizzle_b64(cp_r0 + 0, cp_c16);
  const int sm_o1 = swizzle_b64(cp_r0 + 32, cp_c16);
  const int sm_o2 = swizzle_b64(cp_r0 + 64, cp_c16);
  const int sm_o3 = swizzle_b64(cp_r0 + 96, cp_c16);
  const size_t gm_a0 = (size_t)(bm + cp_r0) * k + (cp_c16 << 4);
  const size_t gm_b0 = (size_t)(bn + cp_r0) * k + (cp_c16 << 4);
  const size_t row32 = (size_t)32 * k;

  const int n_k64 = k >> 6;

  auto issue_stage = [&](int kt, int st) {
    uint8_t* da = sA + st * 8192;
    uint8_t* db = sB + st * 8192;
    size_t koff = (size_t)kt << 6;
    const int8_t* pa = A + gm_a0 + koff;
    const int8_t* pb = B + gm_b0 + koff;
    cp_async_16(da + sm_o0, pa);
    cp_async_16(da + sm_o1, pa + row32);
    cp_async_16(da + sm_o2, pa + 2 * row32);
    cp_async_16(da + sm_o3, pa + 3 * row32);
    cp_async_16(db + sm_o0, pb);
    cp_async_16(db + sm_o1, pb + row32);
    cp_async_16(db + sm_o2, pb + 2 * row32);
    cp_async_16(db + sm_o3, pb + 3 * row32);
  };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < n_k64) issue_stage(st, st);
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  int sa0[4], sa1[4], sb0[4], sb1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sa0[i] = swizzle_b64(wm + i * 16 + la_r, la_k);
    sa1[i] = swizzle_b64(wm + i * 16 + la_r, 2 + la_k);
    int rb = wn + i * 16 + lb_n + lb_r;
    sb0[i] = swizzle_b64(rb, lb_k);
    sb1[i] = swizzle_b64(rb, 2 + lb_k);
  }

  asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2) : "memory");
  __syncthreads();

  auto run_k64 = [&](int kt) {
    const int st = kt % STAGES;
    const uint8_t* sa = sA + st * 8192;
    const uint8_t* sb = sB + st * 8192;

    uint32_t a0[4][4], b0[4][4], a1[4][4], b1[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a0[i][0], a0[i][1], a0[i][2], a0[i][3], sa + sa0[i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(b0[i][0], b0[i][1], b0[i][2], b0[i][3], sb + sb0[i]);

    const int next_kt = kt + STAGES - 1;
    if (next_kt < n_k64) issue_stage(next_kt, next_kt % STAGES);
    asm volatile("cp.async.commit_group;\n" ::: "memory");

#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a1[i][0], a1[i][1], a1[i][2], a1[i][3], sa + sa1[i]);
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      ldmatrix_x4(b1[np][0], b1[np][1], b1[np][2], b1[np][3], sb + sb1[np]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_s8(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][0], b0[np][1]);
        mma_m16n8k32_s8(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][2], b0[np][3]);
      }
    }
#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_s8(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1]);
        mma_m16n8k32_s8(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3]);
      }
    }

    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2) : "memory");
    __syncthreads();
  };

  auto reduce_acc_xor = [&]() -> uint32_t {
    uint32_t x = 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        uint32_t p = xor3_lop3(uint32_t(acc[mi][ni][0]), uint32_t(acc[mi][ni][1]), uint32_t(acc[mi][ni][2]));
        x = xor3_lop3(x, p, uint32_t(acc[mi][ni][3]));
      }
    }
    return x;
  };

  const int n_chunks = n_k64 >> 1;
  if ((n_chunks & 15) == 0) {
    // Fast path for K multiple of 2048 (K=2048/4096/8192): direct static jp[slot] register access,
    // eliminating the 16-way runtime switch/mux chain on every 128-K chunk!
    for (int base = 0; base < n_chunks; base += 16) {
#pragma unroll 1
      for (int half = 0; half < 4; ++half) {
        int c0 = base + half * 4;
        run_k64(c0 * 2 + 0); run_k64(c0 * 2 + 1);
        uint32_t x0 = reduce_acc_xor();
        run_k64(c0 * 2 + 2); run_k64(c0 * 2 + 3);
        uint32_t x1 = reduce_acc_xor();
        run_k64(c0 * 2 + 4); run_k64(c0 * 2 + 5);
        uint32_t x2 = reduce_acc_xor();
        run_k64(c0 * 2 + 6); run_k64(c0 * 2 + 7);
        uint32_t x3 = reduce_acc_xor();
        if (half == 0) {
          jp[0] = rotl13_xor(jp[0], x0); jp[1] = rotl13_xor(jp[1], x1);
          jp[2] = rotl13_xor(jp[2], x2); jp[3] = rotl13_xor(jp[3], x3);
        } else if (half == 1) {
          jp[4] = rotl13_xor(jp[4], x0); jp[5] = rotl13_xor(jp[5], x1);
          jp[6] = rotl13_xor(jp[6], x2); jp[7] = rotl13_xor(jp[7], x3);
        } else if (half == 2) {
          jp[8]  = rotl13_xor(jp[8],  x0); jp[9]  = rotl13_xor(jp[9],  x1);
          jp[10] = rotl13_xor(jp[10], x2); jp[11] = rotl13_xor(jp[11], x3);
        } else {
          jp[12] = rotl13_xor(jp[12], x0); jp[13] = rotl13_xor(jp[13], x1);
          jp[14] = rotl13_xor(jp[14], x2); jp[15] = rotl13_xor(jp[15], x3);
        }
      }
    }
  } else {
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
      run_k64(chunk * 2);
      run_k64(chunk * 2 + 1);
      uint32_t x = reduce_acc_xor();
      int slot = chunk & 15;
      switch (slot) {
        case 0:  jp[0]  = rotl13_xor(jp[0],  x); break;
        case 1:  jp[1]  = rotl13_xor(jp[1],  x); break;
        case 2:  jp[2]  = rotl13_xor(jp[2],  x); break;
        case 3:  jp[3]  = rotl13_xor(jp[3],  x); break;
        case 4:  jp[4]  = rotl13_xor(jp[4],  x); break;
        case 5:  jp[5]  = rotl13_xor(jp[5],  x); break;
        case 6:  jp[6]  = rotl13_xor(jp[6],  x); break;
        case 7:  jp[7]  = rotl13_xor(jp[7],  x); break;
        case 8:  jp[8]  = rotl13_xor(jp[8],  x); break;
        case 9:  jp[9]  = rotl13_xor(jp[9],  x); break;
        case 10: jp[10] = rotl13_xor(jp[10], x); break;
        case 11: jp[11] = rotl13_xor(jp[11], x); break;
        case 12: jp[12] = rotl13_xor(jp[12], x); break;
        case 13: jp[13] = rotl13_xor(jp[13], x); break;
        case 14: jp[14] = rotl13_xor(jp[14], x); break;
        case 15: jp[15] = rotl13_xor(jp[15], x); break;
      }
    }
  }

  asm volatile("cp.async.wait_all;\n" ::: "memory");

  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = d_a_noise_seed[i];

  uint32_t h[8];
  blake3_compress(key, jp, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, h);

  bool hit = true;
#pragma unroll
  for (int i = 7; i >= 0; --i) {
    uint32_t bw = d_bound_le[i];
    if (h[i] < bw) {
      hit = true;
      break;
    }
    if (h[i] > bw) {
      hit = false;
      break;
    }
  }

  if (hit) {
    if (atomicCAS(&d_hit->found, 0u, 1u) == 0u) {
      const int g = lane >> 2;
      const int t = lane & 3;
      d_hit->row_base = uint32_t(bm + wm + g);
      d_hit->col_base = uint32_t(bn + wn + 2 * t);
#pragma unroll
      for (int i = 0; i < 8; ++i) d_hit->hash[i] = h[i];
    }
  }
}

// ============================================================================
// Blackwell sm_121a 3-Stage TMA 2D (CU_TENSOR_MAP_SWIZZLE_64B) INT8 V3 Mining Kernel:
//   128x128x64, STAGES=3 (48 KB + 64 B mbarrier = 49,216 B -> 2 CTAs/SM!), 2x2 warps.
//   - Dynamic SMEM starts at offset 0 (512B-aligned); mbarriers placed AFTER sB!
//   - Preserves exact thread-owned 8x16 jackpot & lottery bits (bit-exact with cp.async!).
// ============================================================================
template <int STAGES = 3, int GROUP_N = 16>
__global__ __launch_bounds__(128, 2) void k_v3_mine_128x128x64_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint32_t* __restrict__ d_a_noise_seed,
    const uint32_t* __restrict__ d_bound_le,
    V3HitRecord* __restrict__ d_hit, int m, int n, int k) {
  const int grid_m = m >> 7;
  const int grid_n = n >> 7;
  const int linear_cta = blockIdx.x;

  const int ctas_per_strip = grid_m * GROUP_N;
  const int strip_idx = linear_cta / ctas_per_strip;
  const int strip_n0 = strip_idx * GROUP_N;
  const int strip_w = min(GROUP_N, grid_n - strip_n0);
  const int rem = linear_cta - strip_idx * ctas_per_strip;
  const int tm_raw = rem / strip_w;
  const int tm = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
  const int tn = strip_n0 + (rem - tm_raw * strip_w);

  const int bm = tm << 7;
  const int bn = tn << 7;
  const int tid = threadIdx.x;     // 0..127 (4 warps)
  const int wid = tid >> 5;        // 0..3
  const int lane = tid & 31;
  const int wm = (wid >> 1) * 64;  // 0, 64
  const int wn = (wid & 1) * 64;   // 0, 64

  // Dynamic SMEM starts at exact SMEM offset 0 (512B/1024B-aligned for SWIZZLE_64B).
  // Place mbarrier array AFTER sB so no static __shared__ var ever shifts smem base!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;                                               // STAGES * 8192 B
  uint8_t* sB = smem + STAGES * 8192;                               // STAGES * 8192 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * 16384);  // STAGES * 8 B

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&bars[s], 1u);
    }
    tma::fence_mbarrier_init_release();
  }
  __syncthreads();

  // 4 M-tiles (64 rows) x 8 N-tiles (64 cols) x 4 elems = 128 int32 accumulators/thread
  int32_t acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  uint32_t jp[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) jp[i] = 0u;

  const int n_k64 = k >> 6;

  auto issue_tma = [&](int kt, int st) {
    if (tid == 0) {
      tma::mbarrier_arrive_expect_tx(&bars[st], 16384u);  // 8192 B (A) + 8192 B (B)
      tma::load_2d(sA + st * 8192, &tmap_a, kt << 6, bm, &bars[st]);
      tma::load_2d(sB + st * 8192, &tmap_b, kt << 6, bn, &bars[st]);
    }
  };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < n_k64) issue_tma(st, st);
  }

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  int sa0[4], sa1[4], sb0[4], sb1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    sa0[i] = tma::sw64_tma(wm + i * 16 + la_r, la_k);
    sa1[i] = tma::sw64_tma(wm + i * 16 + la_r, 2 + la_k);
    int rb = wn + i * 16 + lb_n + lb_r;
    sb0[i] = tma::sw64_tma(rb, lb_k);
    sb1[i] = tma::sw64_tma(rb, 2 + lb_k);
  }

  uint32_t parity_mask = 0u;

  auto run_k64 = [&](int kt) {
    const int st = kt % STAGES;
    tma::mbarrier_wait_parity(&bars[st], (parity_mask >> st) & 1u);
    parity_mask ^= (1u << st);

    const uint8_t* sa = sA + st * 8192;
    const uint8_t* sb = sB + st * 8192;

    uint32_t a0[4][4], b0[4][4], a1[4][4], b1[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a0[i][0], a0[i][1], a0[i][2], a0[i][3], sa + sa0[i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(b0[i][0], b0[i][1], b0[i][2], b0[i][3], sb + sb0[i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a1[i][0], a1[i][1], a1[i][2], a1[i][3], sa + sa1[i]);
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      ldmatrix_x4(b1[np][0], b1[np][1], b1[np][2], b1[np][3], sb + sb1[np]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_s8(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][0], b0[np][1]);
        mma_m16n8k32_s8(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][2], b0[np][3]);
      }
    }

    __syncthreads();
    const int next_kt = kt + STAGES - 1;
    if (next_kt < n_k64) issue_tma(next_kt, next_kt % STAGES);

#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_s8(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                        a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1]);
        mma_m16n8k32_s8(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                        a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3]);
      }
    }
  };

  auto reduce_acc_xor = [&]() -> uint32_t {
    uint32_t x = 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        uint32_t p = xor3_lop3(uint32_t(acc[mi][ni][0]), uint32_t(acc[mi][ni][1]), uint32_t(acc[mi][ni][2]));
        x = xor3_lop3(x, p, uint32_t(acc[mi][ni][3]));
      }
    }
    return x;
  };

  const int n_chunks = n_k64 >> 1;
  if ((n_chunks & 15) == 0) {
    for (int base = 0; base < n_chunks; base += 16) {
#pragma unroll 1
      for (int half = 0; half < 4; ++half) {
        int c0 = base + half * 4;
        run_k64(c0 * 2 + 0); run_k64(c0 * 2 + 1);
        uint32_t x0 = reduce_acc_xor();
        run_k64(c0 * 2 + 2); run_k64(c0 * 2 + 3);
        uint32_t x1 = reduce_acc_xor();
        run_k64(c0 * 2 + 4); run_k64(c0 * 2 + 5);
        uint32_t x2 = reduce_acc_xor();
        run_k64(c0 * 2 + 6); run_k64(c0 * 2 + 7);
        uint32_t x3 = reduce_acc_xor();
        if (half == 0) {
          jp[0] = rotl13_xor(jp[0], x0); jp[1] = rotl13_xor(jp[1], x1);
          jp[2] = rotl13_xor(jp[2], x2); jp[3] = rotl13_xor(jp[3], x3);
        } else if (half == 1) {
          jp[4] = rotl13_xor(jp[4], x0); jp[5] = rotl13_xor(jp[5], x1);
          jp[6] = rotl13_xor(jp[6], x2); jp[7] = rotl13_xor(jp[7], x3);
        } else if (half == 2) {
          jp[8]  = rotl13_xor(jp[8],  x0); jp[9]  = rotl13_xor(jp[9],  x1);
          jp[10] = rotl13_xor(jp[10], x2); jp[11] = rotl13_xor(jp[11], x3);
        } else {
          jp[12] = rotl13_xor(jp[12], x0); jp[13] = rotl13_xor(jp[13], x1);
          jp[14] = rotl13_xor(jp[14], x2); jp[15] = rotl13_xor(jp[15], x3);
        }
      }
    }
  } else {
    for (int chunk = 0; chunk < n_chunks; ++chunk) {
      run_k64(chunk * 2);
      run_k64(chunk * 2 + 1);
      uint32_t x = reduce_acc_xor();
      int slot = chunk & 15;
      switch (slot) {
        case 0:  jp[0]  = rotl13_xor(jp[0],  x); break;
        case 1:  jp[1]  = rotl13_xor(jp[1],  x); break;
        case 2:  jp[2]  = rotl13_xor(jp[2],  x); break;
        case 3:  jp[3]  = rotl13_xor(jp[3],  x); break;
        case 4:  jp[4]  = rotl13_xor(jp[4],  x); break;
        case 5:  jp[5]  = rotl13_xor(jp[5],  x); break;
        case 6:  jp[6]  = rotl13_xor(jp[6],  x); break;
        case 7:  jp[7]  = rotl13_xor(jp[7],  x); break;
        case 8:  jp[8]  = rotl13_xor(jp[8],  x); break;
        case 9:  jp[9]  = rotl13_xor(jp[9],  x); break;
        case 10: jp[10] = rotl13_xor(jp[10], x); break;
        case 11: jp[11] = rotl13_xor(jp[11], x); break;
        case 12: jp[12] = rotl13_xor(jp[12], x); break;
        case 13: jp[13] = rotl13_xor(jp[13], x); break;
        case 14: jp[14] = rotl13_xor(jp[14], x); break;
        case 15: jp[15] = rotl13_xor(jp[15], x); break;
      }
    }
  }

  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = d_a_noise_seed[i];

  uint32_t h[8];
  blake3_compress(key, jp, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, h);

  bool hit = true;
#pragma unroll
  for (int i = 7; i >= 0; --i) {
    uint32_t bw = d_bound_le[i];
    if (h[i] < bw) {
      hit = true;
      break;
    }
    if (h[i] > bw) {
      hit = false;
      break;
    }
  }

  if (hit) {
    if (atomicCAS(&d_hit->found, 0u, 1u) == 0u) {
      const int g = lane >> 2;
      const int t = lane & 3;
      d_hit->row_base = uint32_t(bm + wm + g);
      d_hit->col_base = uint32_t(bn + wn + 2 * t);
#pragma unroll
      for (int i = 0; i < 8; ++i) d_hit->hash[i] = h[i];
    }
  }
}

}  // namespace

void launch_v3_fill_i8(int8_t* dst, int rows, int k, uint64_t seed, cudaStream_t stream) {
  size_t n_vec = ((size_t)rows * k) >> 4;
  int blocks = int(std::min<size_t>((n_vec + 255) / 256, 2048));
  k_v3_fill_i8<<<blocks, 256, 0, stream>>>(reinterpret_cast<uint4*>(dst), n_vec, seed);
}

void launch_v3_fill_i8_merkle(int8_t* dst, int rows, int k, uint64_t seed,
                              const uint32_t* d_key8, uint32_t* d_scratch_u32,
                              uint32_t* d_root8, cudaStream_t stream) {
  size_t num_bytes = (size_t)rows * (size_t)k;
  if (num_bytes == 0 || (num_bytes & 1023ull) != 0) {
    launch_v3_fill_i8(dst, rows, k, seed, stream);
    launch_merkle_root_1024(reinterpret_cast<const uint8_t*>(dst), num_bytes, d_key8, d_scratch_u32, d_root8, stream);
    return;
  }
  size_t num_leaves = num_bytes >> 10;
  int blocks = int((num_leaves + 127ull) / 128ull);
  k_v3_fill_i8_merkle_leaves<<<blocks, 128, 0, stream>>>(
      reinterpret_cast<uint4*>(dst), num_leaves, seed, d_key8,
      (num_leaves == 1ull) ? d_root8 : d_scratch_u32);
  if (num_leaves > 1ull) {
    launch_merkle_reduce_leaves(d_scratch_u32, num_leaves, d_key8, d_root8, stream);
  }
}

void launch_v3_derive_a_seed(const uint32_t* d_raw_hash_a, const uint32_t* d_b_noise_seed,
                             uint32_t m, uint32_t cert_version, uint32_t* d_a_noise_seed,
                             cudaStream_t stream) {
  k_v3_derive_a_seed<<<1, 1, 0, stream>>>(d_raw_hash_a, d_b_noise_seed, m, cert_version, d_a_noise_seed);
}

void launch_v3_noise_add(const int8_t* src, int8_t* dst, uint16_t* d_perm_scratch,
                         const uint32_t* d_noise_seed, int rows, int k, bool is_a,
                         cudaStream_t stream) {
  int n_hashes = (k + 7) >> 3;
  int pblocks = (n_hashes + 127) / 128;
  k_v3_gen_perm<<<pblocks, 128, 0, stream>>>(d_noise_seed, d_perm_scratch, k, is_a);
  size_t smem = (size_t)k * sizeof(uint16_t) + 16 * 128;
  k_v3_noise_add_16rows<<<(rows + 15) / 16, 256, smem, stream>>>(
      src, dst, d_perm_scratch, d_noise_seed, rows, k, is_a);
}

void launch_v3_mine_sm121(const int8_t* a_noised, const int8_t* b_noised,
                          const uint32_t* d_a_noise_seed, const uint32_t* d_bound_le,
                          V3HitRecord* d_hit, int m, int n, int k, cudaStream_t stream) {
  constexpr int STAGES = 3;
  int total_ctas = (m / 128) * (n / 128);
  if (tma::enabled() && m >= 128 && (m & 127) == 0 && n >= 128 && (n & 127) == 0 &&
      k >= 128 && (k & 127) == 0) {
    CUtensorMap tmap_a, tmap_b;
    if (tma::get_tmap_2d_u8_sw64(a_noised, m, k, 64u, 128u, tmap_a) &&
        tma::get_tmap_2d_u8_sw64(b_noised, n, k, 64u, 128u, tmap_b)) {
      constexpr size_t smem_tma = STAGES * 16384 + 64;  // 49,216 B (2 CTAs/SM!)
      static bool attr_tma_set = false;
      if (!attr_tma_set) {
        cudaFuncSetAttribute(k_v3_mine_128x128x64_tma<STAGES, 16>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_tma));
        attr_tma_set = true;
      }
      k_v3_mine_128x128x64_tma<STAGES, 16><<<total_ctas, 128, smem_tma, stream>>>(
          tmap_a, tmap_b, d_a_noise_seed, d_bound_le, d_hit, m, n, k);
      return;
    }
  }
  constexpr size_t smem_bytes = STAGES * 16384;
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(k_pearl_v3_mine_128x128x64_2x2<STAGES, 16>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    attr_set = true;
  }
  k_pearl_v3_mine_128x128x64_2x2<STAGES, 16><<<total_ctas, 128, smem_bytes, stream>>>(
      a_noised, b_noised, d_a_noise_seed, d_bound_le, d_hit, m, n, k);
}

}  // namespace pearl
