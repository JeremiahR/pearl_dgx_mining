#include "pearl_blake3.cuh"
#include "pearl_nq_ptx.cuh"
#include "pearl_v4.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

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

__device__ __forceinline__ uint8_t f32_amax_to_ue8m0_e4m3(float amax) {
  if (!(amax > 0.0f)) return 0x7Fu;  // 1.0 (all zeros -> 0 * 1.0 = 0)
  // Smallest power-of-2 s = 2^(e - 127) such that amax / s <= 448.0f (s >= amax / 448.0f).
  float q = amax * (1.0f / 448.0f);
  uint32_t bits = __float_as_uint(q);
  uint32_t exp = (bits >> 23) & 0xFFu;
  if ((bits & 0x007FFFFFu) != 0u) ++exp;
  if (exp < 1u) exp = 1u;
  if (exp > 253u) exp = 253u;  // 448 * 2^126 > FLT_MAX; guarantees 254 - exp >= 1 (normal inv_f32)
  return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float ue8m0_inv_f32(uint8_t ue) {
  return __uint_as_float((254u - uint32_t(ue)) << 23);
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
    return true;
  }();
  return on;
}

inline bool nq_alloc_aprime_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_ALLOC_APRIME")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline bool pf_duo_b3_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_DUO_B3")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline bool nq_splitk_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_SPLITK")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline bool nq_bm32_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_BM32")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

inline bool pf_5120_1pass_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_PF_5120_1PASS")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

inline bool pf_5120_zsc_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_PF_5120_ZSC")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: Zero-sCodes Zero-Barrier Quad K=5120 (20.7 KB, 4 CTAs/SM, L2::evict_last)
  }();
  return on;
}

inline bool pf_dual_closer_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_DUAL_CLOSER")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: Dual-Tree Parallel Closer (Warps 0-1 Tree A || Warps 2-3 Tree B, up to 2048)
  }();
  return on;
}

inline bool pf_wob_leaves8_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_PF_WOB_LEAVES8")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: Route 1024..2048 x 2048 to leaves<8,2048,1024> (4 CTAs/SM, 0 serial scale tail)
  }();
  return on;
}

inline bool pf_quad_1pass_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_PF_QUAD_1PASS")) {
      return std::atoi(v) != 0;
    }
    return false;  // Default OFF: 2-pass Duo (2 threads/leaf) beats 1-pass Quad by -28 ms on 92K
  }();
  return on;
}

inline bool nq_resident_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_RESIDENT")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: Resident SMEM noise factors (0 K-loop cp.async, 0 K-loop barriers!)
  }();
  return on;
}

inline bool nq_large_splitk_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_LARGE_SPLITK")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: WARPS=4 SPLIT_K for M>512 (8 warps/SM on 1536x2048, 3072x1280, 3072x5120)
  }();
  return on;
}

inline bool nq_lowm_bm16_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NQ_LOWM_BM16")) {
      return std::atoi(v) != 0;
    }
    return true;  // Default ON: BM=16 (WARPS=1) + uncapped ksplit up to 16 for M<=256
  }();
  return on;
}

__device__ __forceinline__ uint64_t l2_policy_evict_last() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0;\n" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}

__device__ __forceinline__ uint4 ldg_l2_evict_last_u4(const void* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm("ld.global.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
#else
  (void)policy;
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ void ops_prefetch_l2(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
#else
  (void)p;
#endif
}

__device__ __forceinline__ void ops_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

// Register-chained single-loop 4-step A-keys finalizer (HA -> seed_A0 -> seed_A1 -> noise_key_A || jackpot_key).
// Caller MUST enter with all 32 warp lanes converged (0xFFFFFFFFu mask).
// Carries [cv0, cv1] in registers across steps 0..3, broadcasts HA via width-4 __shfl_sync (0 SMEM round-trips,
// 0 __syncwarp()s!), and always stamps a_keys_out->hash_id_a.
__device__ __forceinline__ void finalize_a_keys_quad_reg(
    const uint32_t key_a[8], const uint32_t root_c[8], const uint32_t root_s[8],
    const uint32_t* __restrict__ seed_b8,
    uint32_t m_rows, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* __restrict__ a_keys_out,
    uint32_t* sNka_out = nullptr) {
  const int lane = threadIdx.x & 31;
  const int qid = lane >> 2;
  const uint32_t lane4 = uint32_t(lane) & 3u;
  const uint32_t k0 = 0u - (lane4 & 1u);
  const uint32_t k1 = 0u - (lane4 >> 1);
  const uint32_t rot12 = b3_opaque_rot12();
  const bool is_jp = (qid == 1);

  uint32_t cv0 = key_a[lane4];
  uint32_t cv1 = key_a[lane4 + 4u];
  uint32_t m[16] = {
      root_c[0], root_c[1], root_c[2], root_c[3], root_c[4], root_c[5], root_c[6], root_c[7],
      root_s[0], root_s[1], root_s[2], root_s[3], root_s[4], root_s[5], root_s[6], root_s[7]};
  uint32_t blen = 64u;
  uint32_t flags = B3F_SINGLE_BLOCK_KEYED;

#pragma unroll 1
  for (int step = 0; step < 4; ++step) {
    uint32_t out0, out1;
    blake3_compress_quad_r12(cv0, cv1, m, 0ull, blen, flags, rot12, out0, out1);
    if (step == 0) {
      if (qid == 0) {
        a_keys_out->ha[lane4] = out0;
        a_keys_out->ha[lane4 + 4u] = out1;
      }
      cv0 = b3_quad_pick(0xEAE10F06u, 0x3BEB8204u, 0x7F92FB2Cu, 0xDDE5F7BCu, k0, k1);
      cv1 = b3_quad_pick(0x92811148u, 0xCA5DB4FCu, 0xAE8FA534u, 0x999246C0u, k0, k1);
      m[0] = __shfl_sync(0xFFFFFFFFu, out0, 0, 4);
      m[1] = __shfl_sync(0xFFFFFFFFu, out0, 1, 4);
      m[2] = __shfl_sync(0xFFFFFFFFu, out0, 2, 4);
      m[3] = __shfl_sync(0xFFFFFFFFu, out0, 3, 4);
      m[4] = __shfl_sync(0xFFFFFFFFu, out1, 0, 4);
      m[5] = __shfl_sync(0xFFFFFFFFu, out1, 1, 4);
      m[6] = __shfl_sync(0xFFFFFFFFu, out1, 2, 4);
      m[7] = __shfl_sync(0xFFFFFFFFu, out1, 3, 4);
#pragma unroll
      for (int i = 0; i < 8; ++i) m[8 + i] = __ldg(seed_b8 + i);
      blen = 64u;
      flags = B3F_KEYED_HASH | B3F_CHUNK_START;
    } else if (step == 1) {
      cv0 = out0;
      cv1 = out1;
#pragma unroll
      for (int i = 0; i < 8; ++i) m[i] = key_a[i];
      m[8] = m_rows;
      m[9] = uint32_t(hash_id_a) | ((h & 0xFFFFFFu) << 8);
      m[10] = h >> 24;
      m[11] = 0u; m[12] = 0u; m[13] = 0u; m[14] = 0u; m[15] = 0u;
      blen = 41u;
      flags = B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT;
    } else if (step == 2) {
      if (qid == 0) {
        a_keys_out->seed_a[lane4] = out0;
        a_keys_out->seed_a[lane4 + 4u] = out1;
        if (lane4 == 0u) a_keys_out->hash_id_a = uint32_t(hash_id_a);
      }
      cv0 = out0;
      cv1 = out1;
      m[0] = 0x72616570u;
      m[1] = 0x34762F6Cu;
      m[2] = 0x3850462Fu;
      m[3] = is_jp ? 0x63616A2Fu : 0x696F6E2Fu;
      m[4] = is_jp ? 0x746F706Bu : 0x6C2D6573u;
      m[5] = is_jp ? 0u : 0x00656E69u;
#pragma unroll
      for (int i = 6; i < 16; ++i) m[i] = 0u;
      blen = is_jp ? 20u : 23u;
      flags = B3F_SINGLE_BLOCK_KEYED;
    } else {
      if (qid == 0) {
        a_keys_out->noise_key_a[lane4] = out0;
        a_keys_out->noise_key_a[lane4 + 4u] = out1;
        if (sNka_out != nullptr) {
          sNka_out[lane4] = out0;
          sNka_out[lane4 + 4u] = out1;
        }
      } else if (qid == 1) {
        a_keys_out->jackpot_key[lane4] = out0;
        a_keys_out->jackpot_key[lane4 + 4u] = out1;
      }
    }
  }
}

// 1-thread GPU kernel: HB -> seed_B -> noise_key_B (100% bit-exact with pearl-proof-bridge::pearl_v4_seed_b).
__global__ void k_finalize_b_keys(const uint32_t* __restrict__ root_codes8,
                                  const uint32_t* __restrict__ root_scales8,
                                  const uint32_t* __restrict__ key_b8,
                                  uint32_t k, uint32_t r, uint32_t n,
                                  uint8_t hash_id_b, uint32_t w,
                                  uint32_t* __restrict__ hb8,
                                  uint32_t* __restrict__ seed_b8,
                                  uint32_t* __restrict__ noise_key_b8) {
  if (threadIdx.x != 0) return;
  ops_pdl_wait();
  ops_pdl_launch_dependents();

  uint32_t key_b[8];
  uint32_t hb_msg[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    key_b[i] = __ldg(key_b8 + i);
    hb_msg[i] = __ldg(root_codes8 + i);
    hb_msg[8 + i] = __ldg(root_scales8 + i);
  }
  uint32_t hb[8];
  blake3_compress(key_b, hb_msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, hb);

  // p_B (19 bytes LE): k(u32) | r(u16) | Quant::Fp8E4M3Prequant(0u8) | Device::B200(1u8)
  //                    | n(u32) | hash_id_b(u8) | w(u32) | e(0u16)
  uint32_t m0[16], m1[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m0[i] = hb[i];
    m0[8 + i] = key_b[i];
  }
  m1[0] = k;
  m1[1] = (r & 0xFFFFu) | 0x01000000u;
  m1[2] = n;
  m1[3] = uint32_t(hash_id_b) | ((w & 0xFFFFFFu) << 8);
  m1[4] = w >> 24;
#pragma unroll
  for (int i = 5; i < 16; ++i) m1[i] = 0u;

  uint32_t seed_b_subkey[8];
  pearl_subkey("pearl/v4/FP8/seed-B", 19u, nullptr, seed_b_subkey);
  uint32_t seed_b[8];
  blake3_hash_2blocks_keyed_words(m0, m1, 19u, seed_b_subkey, seed_b);

  uint32_t noise_key_b[8];
  pearl_subkey_noise_line(seed_b, noise_key_b);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    hb8[i] = hb[i];
    seed_b8[i] = seed_b[i];
    noise_key_b8[i] = noise_key_b[i];
  }
}

// 1-thread GPU atomic HitSignal reset (Grace ARM64 / Blackwell system-scope safe).
__global__ void k_reset_hit_signal(HitRecord* __restrict__ d_hit, uint32_t* __restrict__ d_hit_lock) {
  if (threadIdx.x != 0 || d_hit == nullptr) return;
  uint32_t status = 0u;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(status) : "l"(&d_hit->found) : "memory");
  if (status != 0u) {
    d_hit->magic[0] = 0u;
    d_hit->magic[1] = 0u;
    d_hit->found = 0u;
    __threadfence_system();
    uint32_t* lock_ptr = d_hit_lock ? d_hit_lock : &d_hit->lock;
    uint32_t old_lock = 0u;
    asm volatile("atom.acq_rel.gpu.global.exch.b32 %0, [%1], 0;\n"
                 : "=r"(old_lock) : "l"(lock_ptr) : "memory");
    (void)old_lock;
  }
}

// Fast 32x32 FP32 Gram factor G[j, p] = sum_{c=0}^{k-1} F_B[c, j] * F_A[c, p]
// for algebraic Tensor-Core B-side peel: (beta_B * E_B @ F_B^T - B') @ F_A = (beta_B * E_B) @ G - B' @ F_A.
// Single 1024-thread CTA, deterministic c=0..k-1 order, zero SMEM bank conflicts, 16.5 KB SMEM.
__global__ void k_gram_factor_32x32(const uint8_t* __restrict__ f_b, const uint8_t* __restrict__ f_a,
                                    float* __restrict__ gram_out, int k) {
  __shared__ float sFB[64][33];
  __shared__ float sFA[64][33];

  const int tid = threadIdx.x;  // 0..1023
  const int j = tid >> 5;       // 0..31
  const int p = tid & 31;       // 0..31
  const bool load_a = (tid >= 512);
  const int ltid = tid & 511;   // 0..511
  const int lr = ltid >> 3;     // 0..63
  const int lc4 = (ltid & 7) << 2;  // 0, 4, ..., 28

  float acc = 0.0f;
  for (int k0 = 0; k0 < k; k0 += 64) {
    const int tile_k = ((k - k0) < 64) ? (k - k0) : 64;
    if (lr < tile_k) {
      const uint8_t* src = load_a ? f_a : f_b;
      const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(src + (size_t)(k0 + lr) * 32ull + lc4));
      float v0, v1, v2, v3;
      e4m3x2_to_f32x2(uint16_t(w4), v0, v1);
      e4m3x2_to_f32x2(uint16_t(w4 >> 16), v2, v3);
      float (*dst)[33] = load_a ? sFA : sFB;
      dst[lr][lc4 + 0] = v0;
      dst[lr][lc4 + 1] = v1;
      dst[lr][lc4 + 2] = v2;
      dst[lr][lc4 + 3] = v3;
    }
    __syncthreads();
#pragma unroll 8
    for (int c = 0; c < tile_k; ++c) {
      acc = __fmaf_rn(sFB[c][j], sFA[c][p], acc);
    }
    __syncthreads();
  }
  gram_out[j * 32 + p] = acc;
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

// Deterministic 4-byte centered triangular int8 generator for V4 idle A codes.
// Shared bit-identically by k_fill_idle_a, k_fill_idle_a_merkle_leaves, and k_noisy_quant_idle_from_seed!
__device__ __forceinline__ uint32_t idle_a_gen_u32(uint64_t rseed, int u32_col) {
  const uint64_t base = rseed ^ ((uint64_t)u32_col * 0x517cc1b727220a95ull);
  uint32_t packed = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t r = hash_u64_to_u32(base + uint64_t(j) * 0x9e3779b97f4a7c15ull);
    int val = int(r & 127u) + int((r >> 16) & 127u) - 127;
    packed |= (uint32_t(uint8_t(int8_t(val))) << (8 * j));
  }
  return packed;
}

__device__ __forceinline__ uint32_t idle_a_gen_u32_stats(
    uint64_t rseed, int u32_col, uint64_t& ssq, int& mx) {
  const uint64_t base = rseed ^ ((uint64_t)u32_col * 0x517cc1b727220a95ull);
  uint32_t packed = 0u;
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

// In-CTA aligned power-of-2 subtree Merkle reduction for 128-thread CTAs.
// Reduces `NSUB` aligned `SUB`-leaf subtrees in-place inside `sCvs[NSUB * SUB][9]` and writes
// the `<= NSUB` reduced CVs to `out_cvs[(blockIdx.x * NSUB + s) * 8]`.
// Sets B3F_ROOT iff `is_single_root` (`total_leaves <= SUB`) and `live_s == 2`.
template <int NSUB, int SUB>
__device__ __forceinline__ void merkle_reduce_smem_subtrees_cta(
    uint32_t (*sCvs)[9], const uint32_t sKey[8], int valid_leaves,
    bool is_single_root, uint32_t* __restrict__ out_cvs) {
  static_assert(SUB >= 1 && (SUB & (SUB - 1)) == 0, "SUB must be a power of 2");
  static_assert(NSUB * SUB <= 128, "NSUB * SUB must fit in 128-thread CTA");
  const int tid = threadIdx.x;  // 0..127
  if constexpr (SUB > 1) {
    const int qid = tid >> 2;
    const uint32_t lane4 = uint32_t(tid) & 3u;
    const uint32_t key_lo = sKey[lane4];
    const uint32_t key_hi = sKey[lane4 + 4u];
    const uint32_t rot12 = b3_opaque_rot12();
    uint32_t key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = sKey[i];

    int lv = 0;
    for (int sub_cap = SUB; sub_cap > 1; sub_cap >>= 1, ++lv) {
      const int half_cap = sub_cap >> 1;
      const int total_pairs = NSUB * half_cap;
      if (total_pairs > 32) {
        uint32_t res[8];
        bool active = false;
        int dst_idx = 0;
        if (tid < total_pairs) {
          const int s = tid / half_cap;
          const int p = tid - s * half_cap;
          int init_s = valid_leaves - s * SUB;
          if (init_s < 0) init_s = 0;
          if (init_s > SUB) init_s = SUB;
          const int live_s = (init_s > 0) ? ((init_s + (1 << lv) - 1) >> lv) : 0;
          const int next_s = (live_s + 1) >> 1;
          active = (p < next_s);
          dst_idx = s * SUB + p;
          if (active) {
            const int l = s * SUB + p * 2;
            if (p * 2 + 1 >= live_s) {
#pragma unroll
              for (int i = 0; i < 8; ++i) res[i] = sCvs[l][i];
            } else {
              uint32_t m[16];
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                m[i] = sCvs[l][i];
                m[8 + i] = sCvs[l + 1][i];
              }
              const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((is_single_root && live_s == 2) ? B3F_ROOT : 0u);
              blake3_compress(key, m, 0ull, 64u, flags, res);
            }
          }
        }
        __syncthreads();
        if (active) {
#pragma unroll
          for (int i = 0; i < 8; ++i) sCvs[dst_idx][i] = res[i];
        }
        __syncthreads();
      } else {
        const bool in_range = (qid < total_pairs);
        const int s = in_range ? (qid / half_cap) : 0;
        const int p = in_range ? (qid - s * half_cap) : 0;
        int init_s = valid_leaves - s * SUB;
        if (init_s < 0) init_s = 0;
        if (init_s > SUB) init_s = SUB;
        const int live_s = (init_s > 0) ? ((init_s + (1 << lv) - 1) >> lv) : 0;
        const int next_s = (live_s + 1) >> 1;
        const bool active = in_range && (p < next_s);
        const int l = s * SUB + p * 2;
        const bool do_hash = active && (p * 2 + 1 < live_s);
        uint32_t res_lo = 0u, res_hi = 0u;
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
          uint32_t m[16];
          if (do_hash) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              m[i] = sCvs[l][i];
              m[8 + i] = sCvs[l + 1][i];
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) m[i] = 0u;
          }
          const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((is_single_root && live_s == 2) ? B3F_ROOT : 0u);
          blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
        }
        if (active && !do_hash) {
          res_lo = sCvs[l][lane4];
          res_hi = sCvs[l][lane4 + 4u];
        }
        __syncthreads();
        if (active) {
          sCvs[s * SUB + p][lane4] = res_lo;
          sCvs[s * SUB + p][lane4 + 4u] = res_hi;
        }
        __syncthreads();
      }
    }
  }

  // Coalesced write of the <= NSUB subtree roots to global scratch (or root_out when is_single_root)
  if (tid < NSUB * 8) {
    const int s = tid >> 3;
    const int w = tid & 7;
    if (s * SUB < valid_leaves) {
      out_cvs[(size_t)(blockIdx.x * NSUB + s) * 8ull + (size_t)w] = sCvs[s * SUB][w];
    }
  }
}

__device__ __forceinline__ uint4 ldg_cg_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void merkle_load_cv_cg(const uint32_t* __restrict__ ptr, uint32_t out[8]) {
  uint4 v0 = ldg_cg_u4(ptr + 0);
  uint4 v1 = ldg_cg_u4(ptr + 4);
  out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
  out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}

__device__ __noinline__ void merkle_parent_pair(
    const uint32_t key[8], const uint32_t a[8], const uint32_t b[8], uint32_t out[8]) {
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    m[i] = a[i];
    m[8 + i] = b[i];
  }
  blake3_compress(key, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, out);
}

// Reduces `len` (1..4) contiguous CVs at `in_cvs + base * 8` into `out[8]` (never sets B3F_ROOT).
__device__ __noinline__ void merkle_reduce_4_cg(
    const uint32_t* __restrict__ in_cvs, int base, int len, const uint32_t key[8], uint32_t out[8]) {
  uint32_t a[8], b[8];
  merkle_load_cv_cg(in_cvs + (base + 0) * 8, a);
  if (len >= 2) {
    merkle_load_cv_cg(in_cvs + (base + 1) * 8, b);
    merkle_parent_pair(key, a, b, a);
  }
  if (len >= 3) {
    uint32_t c[8];
    merkle_load_cv_cg(in_cvs + (base + 2) * 8, c);
    if (len >= 4) {
      merkle_load_cv_cg(in_cvs + (base + 3) * 8, b);
      merkle_parent_pair(key, c, b, c);
    }
    merkle_parent_pair(key, a, c, a);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = a[i];
}

// Reduces `len` (1..8) contiguous CVs at `in_cvs + base * 8` into `out[8]` (never sets B3F_ROOT).
__device__ __noinline__ void merkle_reduce_8_cg(
    const uint32_t* __restrict__ in_cvs, int base, int len, const uint32_t key[8], uint32_t out[8]) {
  uint32_t lo[8];
  const int len_lo = (len < 4) ? len : 4;
  merkle_reduce_4_cg(in_cvs, base, len_lo, key, lo);
  if (len > 4) {
    uint32_t hi[8];
    merkle_reduce_4_cg(in_cvs, base + 4, len - 4, key, hi);
    merkle_parent_pair(key, lo, hi, lo);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = lo[i];
}

// Reduces `len` (1..16) contiguous CVs at `in_cvs + base * 8` into `out[8]` (never sets B3F_ROOT).
__device__ __noinline__ void merkle_reduce_16_cg(
    const uint32_t* __restrict__ in_cvs, int base, int len, const uint32_t key[8], uint32_t out[8]) {
  uint32_t lo[8];
  const int len_lo = (len < 8) ? len : 8;
  merkle_reduce_8_cg(in_cvs, base, len_lo, key, lo);
  if (len > 8) {
    uint32_t hi[8];
    merkle_reduce_8_cg(in_cvs, base + 8, len - 8, key, hi);
    merkle_parent_pair(key, lo, hi, lo);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = lo[i];
}

// Reduces `len` (1..32) contiguous CVs at `in_cvs + base * 8` into `out[8]` (never sets B3F_ROOT).
__device__ __noinline__ void merkle_reduce_32_cg(
    const uint32_t* __restrict__ in_cvs, int base, int len, const uint32_t key[8], uint32_t out[8]) {
  uint32_t lo[8];
  const int len_lo = (len < 16) ? len : 16;
  merkle_reduce_16_cg(in_cvs, base, len_lo, key, lo);
  if (len > 16) {
    uint32_t hi[8];
    merkle_reduce_16_cg(in_cvs, base + 16, len - 16, key, hi);
    merkle_parent_pair(key, lo, hi, lo);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = lo[i];
}

// Last-CTA single-stage Merkle closer for <= 2048 GMEM roots (128 threads, 4608 B SMEM `sh[128][9]`).
// Reads `in_cvs` via coherent L2 loads (16-to-1 for 1025..2048, 8-to-1 for 513..1024, 4-to-1 for 257..512,
// 2-to-1 for <=256), reduces to root in `sh[0][0..7]` and writes `root_out` with ZERO extra SMEM or global writes.
// Marked __noinline__ so it compiles once and is shared across all prequant+merkle kernels (zero I-cache/cicc bloat).
__device__ __noinline__ void merkle_close_1tree_cta(
    const uint32_t* __restrict__ in_cvs, int n_in,
    const uint32_t sKey[8], uint32_t (*sh)[9], uint32_t* __restrict__ root_out) {
  const int tid = threadIdx.x;  // 0..127
  const int qid = tid >> 2;
  const uint32_t lane4 = uint32_t(tid) & 3u;
  const uint32_t key_lo = sKey[lane4];
  const uint32_t key_hi = sKey[lane4 + 4u];
  const uint32_t rot12 = b3_opaque_rot12();

  int cur = n_in;
  if (cur <= 1) {
    if (cur == 1 && tid < 8) {
      uint32_t w = __ldcg(in_cvs + tid);
      sh[0][tid] = w;
      if (root_out != nullptr && root_out != in_cvs) root_out[tid] = w;
    }
    __syncthreads();
    return;
  }

  int next;
  if (cur > 1024) {
    next = (cur + 15) >> 4;  // 65..128
    if (tid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = tid * 16;
      const int len = ((cur - base) < 16) ? (cur - base) : 16;
      uint32_t res[8];
      merkle_reduce_16_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
  } else if (cur > 512) {
    next = (cur + 7) >> 3;  // 65..128
    if (tid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = tid * 8;
      const int len = ((cur - base) < 8) ? (cur - base) : 8;
      uint32_t res[8];
      merkle_reduce_8_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
  } else if (cur > 256) {
    next = (cur + 3) >> 2;  // 65..128
    if (tid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = tid * 4;
      const int len = ((cur - base) < 4) ? (cur - base) : 4;
      uint32_t res[8];
      merkle_reduce_4_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
  } else {
    next = (cur + 1) >> 1;
    if (cur <= 64) {
      const bool active = (qid < next);
      const int l = qid * 2, r = l + 1;
      const bool do_hash = active && (r < cur);
      uint32_t res_lo = 0u, res_hi = 0u;
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
        uint32_t m[16];
        if (do_hash) {
          uint4 a0 = ldg_cg_u4(in_cvs + l * 8 + 0);
          uint4 a1 = ldg_cg_u4(in_cvs + l * 8 + 4);
          uint4 b0 = ldg_cg_u4(in_cvs + r * 8 + 0);
          uint4 b1 = ldg_cg_u4(in_cvs + r * 8 + 4);
          m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
          m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
          m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
          m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) m[i] = 0u;
        }
        const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
      }
      if (active) {
        if (!do_hash) {
          res_lo = __ldcg(in_cvs + l * 8 + lane4);
          res_hi = __ldcg(in_cvs + l * 8 + lane4 + 4u);
        }
        sh[qid][lane4] = res_lo;
        sh[qid][lane4 + 4u] = res_hi;
      }
    } else if (tid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int l = tid * 2, r = l + 1;
      uint32_t res[8];
      if (r >= cur) {
        merkle_load_cv_cg(in_cvs + l * 8, res);
      } else {
        uint32_t m[16];
        uint4 a0 = ldg_cg_u4(in_cvs + l * 8 + 0);
        uint4 a1 = ldg_cg_u4(in_cvs + l * 8 + 4);
        uint4 b0 = ldg_cg_u4(in_cvs + r * 8 + 0);
        uint4 b1 = ldg_cg_u4(in_cvs + r * 8 + 4);
        m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
        m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
        m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
        m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
        const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        blake3_compress(key, m, 0ull, 64u, flags, res);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[tid][i] = res[i];
    }
  }
  __syncthreads();
  cur = next;

  while (cur > 64) {
    uint32_t key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) key[i] = sKey[i];
    next = (cur + 1) >> 1;
    uint32_t res[8];
    if (tid < next) {
      const int l = tid * 2, r = l + 1;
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
        const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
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

  while (cur > 16) {
    next = (cur + 1) >> 1;
    const bool active = (qid < next);
    const int l = qid * 2, r = l + 1;
    const bool do_hash = active && (r < cur);
    uint32_t res_lo = 0u, res_hi = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
      blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
    }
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
      uint32_t res_lo = 0u, res_hi = 0u;
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
        const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
      }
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
    if (tid < 8 && root_out != nullptr) root_out[tid] = sh[0][tid];
  }
  __syncthreads();
}

// Named 64-thread half-CTA barrier (Warps 0-1 use bar 1, Warps 2-3 use bar 2) for independent dual-tree closing!
__device__ __forceinline__ void merkle_bar_sync_64(int bar_id) {
  if (bar_id == 1) {
    asm volatile("bar.sync 1, 64;\n" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 64;\n" ::: "memory");
  }
}

// 64-thread (2-warp) power-of-2 group closer (G=2/4/8/16/32 -> <= 64 -> Duo -> Quad -> Warp-only).
// Closes up to 2048 GMEM roots into `sh[0][0..7]` and `root_out` using ONLY 64 slots of SMEM (`sh[64][9]`)!
__device__ __noinline__ void merkle_close_halfcta_64(
    const uint32_t* __restrict__ in_cvs, int n_in,
    const uint32_t sKey[8], uint32_t (*sh)[9], uint32_t* __restrict__ root_out, int bar_id) {
  const int ltid = threadIdx.x & 63;  // 0..63
  const int lduo = ltid >> 1;         // 0..31
  const int lqid = ltid >> 2;         // 0..15
  const uint32_t lane2 = uint32_t(ltid) & 1u;
  const uint32_t lane4 = uint32_t(ltid) & 3u;
  const uint32_t key_lo = sKey[lane4];
  const uint32_t key_hi = sKey[lane4 + 4u];
  const uint32_t dkey0 = sKey[lane2 * 2u + 0u];
  const uint32_t dkey1 = sKey[lane2 * 2u + 1u];
  const uint32_t dkey2 = sKey[lane2 * 2u + 4u];
  const uint32_t dkey3 = sKey[lane2 * 2u + 5u];
  const uint32_t rot12 = b3_opaque_rot12();

  int cur = n_in;
  if (cur <= 1) {
    if (cur == 1 && ltid < 8) {
      uint32_t w = __ldcg(in_cvs + ltid);
      sh[0][ltid] = w;
      if (root_out != nullptr && root_out != in_cvs) root_out[ltid] = w;
    }
    merkle_bar_sync_64(bar_id);
    return;
  }

  int next;
  if (cur > 1024) {
    next = (cur + 31) >> 5;  // 33..64
    if (ltid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = ltid * 32;
      const int len = ((cur - base) < 32) ? (cur - base) : 32;
      uint32_t res[8];
      merkle_reduce_32_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[ltid][i] = res[i];
    }
  } else if (cur > 512) {
    next = (cur + 15) >> 4;  // 33..64
    if (ltid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = ltid * 16;
      const int len = ((cur - base) < 16) ? (cur - base) : 16;
      uint32_t res[8];
      merkle_reduce_16_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[ltid][i] = res[i];
    }
  } else if (cur > 256) {
    next = (cur + 7) >> 3;  // 33..64
    if (ltid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = ltid * 8;
      const int len = ((cur - base) < 8) ? (cur - base) : 8;
      uint32_t res[8];
      merkle_reduce_8_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[ltid][i] = res[i];
    }
  } else if (cur > 128) {
    next = (cur + 3) >> 2;  // 33..64
    if (ltid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int base = ltid * 4;
      const int len = ((cur - base) < 4) ? (cur - base) : 4;
      uint32_t res[8];
      merkle_reduce_4_cg(in_cvs, base, len, key, res);
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[ltid][i] = res[i];
    }
  } else if (cur > 64) {
    next = (cur + 1) >> 1;  // 33..64
    if (ltid < next) {
      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = sKey[i];
      const int l = ltid * 2, r = l + 1;
      uint32_t res[8];
      if (r >= cur) {
        merkle_load_cv_cg(in_cvs + l * 8, res);
      } else {
        uint32_t m[16];
        uint4 a0 = ldg_cg_u4(in_cvs + l * 8 + 0);
        uint4 a1 = ldg_cg_u4(in_cvs + l * 8 + 4);
        uint4 b0 = ldg_cg_u4(in_cvs + r * 8 + 0);
        uint4 b1 = ldg_cg_u4(in_cvs + r * 8 + 4);
        m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
        m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
        m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
        m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
        blake3_compress(key, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[ltid][i] = res[i];
    }
  } else if (cur > 32) {
    next = (cur + 1) >> 1;  // 17..32 -> Duo BLAKE3 (32 duos = 64 threads!)
    const bool active = (lduo < next);
    const int l = lduo * 2, r = l + 1;
    const bool do_hash = active && (r < cur);
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
      uint32_t m[16];
      if (do_hash) {
        uint4 a0 = ldg_cg_u4(in_cvs + l * 8 + 0);
        uint4 a1 = ldg_cg_u4(in_cvs + l * 8 + 4);
        uint4 b0 = ldg_cg_u4(in_cvs + r * 8 + 0);
        uint4 b1 = ldg_cg_u4(in_cvs + r * 8 + 4);
        m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
        m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
        m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
        m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = 0u;
      }
      blake3_compress_duo_r12(dkey0, dkey1, dkey2, dkey3, m, 0u, 0u, 64u,
                              B3F_KEYED_HASH | B3F_PARENT, rot12, r0, r1, r2, r3);
    }
    if (active) {
      if (!do_hash) {
        r0 = __ldcg(in_cvs + l * 8 + lane2 * 2u + 0u);
        r1 = __ldcg(in_cvs + l * 8 + lane2 * 2u + 1u);
        r2 = __ldcg(in_cvs + l * 8 + lane2 * 2u + 4u);
        r3 = __ldcg(in_cvs + l * 8 + lane2 * 2u + 5u);
      }
      sh[lduo][lane2 * 2u + 0u] = r0;
      sh[lduo][lane2 * 2u + 1u] = r1;
      sh[lduo][lane2 * 2u + 4u] = r2;
      sh[lduo][lane2 * 2u + 5u] = r3;
    }
  } else {
    next = (cur + 1) >> 1;  // 1..16 -> Quad BLAKE3 (16 quads = 64 threads!)
    const bool active = (lqid < next);
    const int l = lqid * 2, r = l + 1;
    const bool do_hash = active && (r < cur);
    uint32_t res_lo = 0u, res_hi = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
      uint32_t m[16];
      if (do_hash) {
        uint4 a0 = ldg_cg_u4(in_cvs + l * 8 + 0);
        uint4 a1 = ldg_cg_u4(in_cvs + l * 8 + 4);
        uint4 b0 = ldg_cg_u4(in_cvs + r * 8 + 0);
        uint4 b1 = ldg_cg_u4(in_cvs + r * 8 + 4);
        m[0] = a0.x; m[1] = a0.y; m[2] = a0.z; m[3] = a0.w;
        m[4] = a1.x; m[5] = a1.y; m[6] = a1.z; m[7] = a1.w;
        m[8] = b0.x; m[9] = b0.y; m[10] = b0.z; m[11] = b0.w;
        m[12] = b1.x; m[13] = b1.y; m[14] = b1.z; m[15] = b1.w;
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = 0u;
      }
      const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
      blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
    }
    if (active) {
      if (!do_hash) {
        res_lo = __ldcg(in_cvs + l * 8 + lane4);
        res_hi = __ldcg(in_cvs + l * 8 + lane4 + 4u);
      }
      sh[lqid][lane4] = res_lo;
      sh[lqid][lane4 + 4u] = res_hi;
    }
  }
  merkle_bar_sync_64(bar_id);
  cur = next;

  // Stage 2: 33..64 -> 17..32 using 2-lane Duo BLAKE3 (all 64 threads active!)
  if (cur > 32) {
    next = (cur + 1) >> 1;
    const bool active = (lduo < next);
    const int l = lduo * 2, r = l + 1;
    const bool do_hash = active && (r < cur);
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      blake3_compress_duo_r12(dkey0, dkey1, dkey2, dkey3, m, 0u, 0u, 64u,
                              B3F_KEYED_HASH | B3F_PARENT, rot12, r0, r1, r2, r3);
    }
    if (active && !do_hash) {
      r0 = sh[l][lane2 * 2u + 0u];
      r1 = sh[l][lane2 * 2u + 1u];
      r2 = sh[l][lane2 * 2u + 4u];
      r3 = sh[l][lane2 * 2u + 5u];
    }
    merkle_bar_sync_64(bar_id);
    if (active) {
      sh[lduo][lane2 * 2u + 0u] = r0;
      sh[lduo][lane2 * 2u + 1u] = r1;
      sh[lduo][lane2 * 2u + 4u] = r2;
      sh[lduo][lane2 * 2u + 5u] = r3;
    }
    merkle_bar_sync_64(bar_id);
    cur = next;
  }

  // Stage 3: 17..32 -> 9..16 using 4-lane Quad BLAKE3 (all 64 threads active!)
  if (cur > 16) {
    next = (cur + 1) >> 1;
    const bool active = (lqid < next);
    const int l = lqid * 2, r = l + 1;
    const bool do_hash = active && (r < cur);
    uint32_t res_lo = 0u, res_hi = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u,
                               B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
    }
    if (active && !do_hash) {
      res_lo = sh[l][lane4];
      res_hi = sh[l][lane4 + 4u];
    }
    merkle_bar_sync_64(bar_id);
    if (active) {
      sh[lqid][lane4] = res_lo;
      sh[lqid][lane4 + 4u] = res_hi;
    }
    merkle_bar_sync_64(bar_id);
    cur = next;
  }

  // Stage 4: <= 16 -> 1 inside a single warp (zero CTA barriers!)
  if (ltid < 32) {
    while (cur > 1) {
      next = (cur + 1) >> 1;
      const bool active = (lqid < next);
      const int l = lqid * 2, r = l + 1;
      const bool do_hash = active && (r < cur);
      uint32_t res_lo = 0u, res_hi = 0u;
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
        const uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
      }
      if (active && !do_hash) {
        res_lo = sh[l][lane4];
        res_hi = sh[l][lane4 + 4u];
      }
      __syncwarp(0xFFFFFFFFu);
      if (active) {
        sh[lqid][lane4] = res_lo;
        sh[lqid][lane4 + 4u] = res_hi;
      }
      __syncwarp(0xFFFFFFFFu);
      cur = next;
    }
    if (ltid < 8 && root_out != nullptr) root_out[ltid] = sh[0][ltid];
  }
}

// Dual-Tree Parallel Closer (128 threads, 4608 B SMEM `sCvs[128][9]`):
// Warps 0-1 close Tree A (`in_c`, n_c <= 2048) into `sCvs[0][0..7]` & `root_c_out`,
// Warps 2-3 SIMULTANEOUSLY close Tree B (`in_s`, n_s <= 2048) into `sCvs[64][0..7]` & `root_s_out`!
__device__ __noinline__ void merkle_close_2trees_cta(
    const uint32_t* __restrict__ in_c, int n_c, uint32_t* __restrict__ root_c_out,
    const uint32_t* __restrict__ in_s, int n_s, uint32_t* __restrict__ root_s_out,
    const uint32_t sKey[8], uint32_t (*sCvs)[9]) {
  if (threadIdx.x < 64) {
    merkle_close_halfcta_64(in_c, n_c, sKey, sCvs, root_c_out, 1);
  } else if (threadIdx.x < 128) {
    merkle_close_halfcta_64(in_s, n_s, sKey, sCvs + 64, root_s_out, 2);
  }
  __syncthreads();
}

// Fused V4 idle A fill (centered triangular int8 in [-127, 127]) + exact per-row (sumsq, amax)
// + 1024-byte keyed BLAKE3 Merkle leaves + in-CTA 128->1 subtree reduction + optional last-CTA closer!
// WRITE_CODES=false (NOWRITE_IDLE_A): skips 16 MB DRAM write + sBuf SMEM writes + all 16 chunk barriers!
// Requires (k % 1024 == 0) and leaves_per_row = k / 1024 in {1, 2, 4, 8}.
template <int LEAVES_PER_ROW, bool WRITE_CODES = true>
__global__ void k_fill_idle_a_merkle_leaves(uint4* __restrict__ dst_u4, float* __restrict__ sumsq_out,
                                            float* __restrict__ amax_out, int m, uint64_t seed,
                                            const uint32_t* __restrict__ d_key8,
                                            uint32_t* __restrict__ out_cvs,
                                            uint32_t* __restrict__ root_out,
                                            int32_t* __restrict__ d_merkle_cnt) {
  __shared__ alignas(16) uint4 sBuf[WRITE_CODES ? (128 * 8) : 288];  // 16 KB (WRITE_CODES) or 4.6 KB (sCvs[128][9])
  __shared__ uint32_t sKey[8];
  __shared__ uint32_t sIsLast;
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

  const int row = int(leaf / (size_t)LEAVES_PER_ROW);
  const int leaf_in_row = int(leaf % (size_t)LEAVES_PER_ROW);
  const uint64_t rseed = seed ^ ((uint64_t)row * 0x9e3779b97f4a7c15ull);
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
        v[q].x = idle_a_gen_u32_stats(rseed, i0 + 0, ssq, mx);
        v[q].y = idle_a_gen_u32_stats(rseed, i0 + 1, ssq, mx);
        v[q].z = idle_a_gen_u32_stats(rseed, i0 + 2, ssq, mx);
        v[q].w = idle_a_gen_u32_stats(rseed, i0 + 3, ssq, mx);
        if constexpr (WRITE_CODES) {
          sBuf[tid * 8 + q] = v[q];
        }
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
    if constexpr (WRITE_CODES) {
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

  // Alias dead sBuf as sCvs[128][9] (4.6 KB): reduce 128 leaves -> 1 CTA root in-CTA!
  uint32_t (*sCvs)[9] = reinterpret_cast<uint32_t (*)[9]>(sBuf);
  if (active) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sCvs[tid][i] = cv[i];
  }
  __syncthreads();

  const int valid_leaves = (int)((num_leaves - base_leaf < 128ull) ? (num_leaves - base_leaf) : 128ull);
  const bool is_single_cta = (num_leaves <= 128ull);
  merkle_reduce_smem_subtrees_cta<1, 128>(
      sCvs, sKey, valid_leaves, is_single_cta, is_single_cta ? root_out : out_cvs);

  // Self-resetting last-CTA closer: collapses 3 idle Merkle launches -> 1 launch when blocks <= 2048!
  if (!is_single_cta && d_merkle_cnt != nullptr && gridDim.x <= 2048u) {
    __syncthreads();
    if (tid == 0) {
      uint32_t old = ptx_atom_add_acq_rel_u32(reinterpret_cast<uint32_t*>(d_merkle_cnt), 1u);
      uint32_t last = (old + 1u == gridDim.x) ? 1u : 0u;
      sIsLast = last;
      if (last) {
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(d_merkle_cnt) : "memory");
      }
    }
    __syncthreads();
    if (sIsLast) {
      merkle_close_1tree_cta(out_cvs, int(gridDim.x), sKey, sCvs, root_out);
    }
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
[[maybe_unused]] __device__ __forceinline__ int prequant_iabs(int x) { return x < 0 ? -x : x; }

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

[[maybe_unused]] __device__ __forceinline__ uint32_t prequant_pack_i8x4(int q0, int q1, int q2, int q3) {
  uint32_t p01 = __byte_perm(uint32_t(q0), uint32_t(q1), 0x0040u);
  uint32_t p23 = __byte_perm(uint32_t(q2), uint32_t(q3), 0x0040u);
  return __byte_perm(p01, p23, 0x5410u);
}

[[maybe_unused]] __device__ __forceinline__ int prequant_ssq_i8x8(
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
    float inv_sc = ptx_rcp_newton_bf16_scale(sc);

    float v[8] = {
        __uint_as_float(__byte_perm(raw.x, 0u, 0x1044u)),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float(__byte_perm(raw.y, 0u, 0x1044u)),
        __uint_as_float(raw.y & 0xFFFF0000u),
        __uint_as_float(__byte_perm(raw.z, 0u, 0x1044u)),
        __uint_as_float(raw.z & 0xFFFF0000u),
        __uint_as_float(__byte_perm(raw.w, 0u, 0x1044u)),
        __uint_as_float(raw.w & 0xFFFF0000u)};
    uint32_t p_lo, p_hi, b_ssq;
    ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);
    uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);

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
    float inv_sc = ptx_rcp_newton_bf16_scale(sc);

    uint32_t p_lo, p_hi, b_ssq;
    ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);
    uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);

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
    float inv_sc = ptx_rcp_newton_bf16_scale(sc);

    uint32_t p_lo, p_hi, b_ssq;
    ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);
    uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);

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

// Pre-quantize `k_slices` horizontally-concatenated Mia L1 tiled FP8 weight matrices (each [n, k_slice] stored
// contiguously back-to-back in l1_fp8_base and [n/32, k_slice/32] in ue8m0_base) into a single logical
// [n, k_slices * k_slice] Pearl int8 + BF16 scales buffer with ZERO extra weight copy!
__global__ void k_prequant_mia_l1_fp8_catk(
    const uint8_t* __restrict__ l1_fp8_base, const uint8_t* __restrict__ ue8m0_base,
    int k_slice, int k_slices,
    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out, int n, int k) {
  int row = blockIdx.x;
  if (row >= n) return;
  int tid = threadIdx.x;
  int nblocks = k >> 3;
  int k_slice64 = k_slice >> 6;
  int k_slice32 = k_slice >> 5;
  size_t w_slice_bytes = (size_t)n * (size_t)k_slice;
  size_t s_slice_bytes = (size_t)(n >> 5) * (size_t)k_slice32;
  int8_t* c_row = codes + (size_t)row * k;
  uint16_t* s_row = scales + (size_t)row * nblocks;

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

  float ssq = 0.0f;
  float rmax = 0.0f;
  for (int b = tid; b < nblocks; b += blockDim.x) {
    int col0 = b << 3;
    int s_idx = col0 / k_slice;
    if (s_idx >= k_slices) s_idx = k_slices - 1;
    int c_loc = col0 - s_idx * k_slice;
    const uint8_t* l1_fp8 = l1_fp8_base + (size_t)s_idx * w_slice_bytes;
    const uint8_t* ue8m0 = ue8m0_base + (size_t)s_idx * s_slice_bytes;
    uint8_t s_byte = __ldg(ue8m0 + (size_t)(row >> 5) * k_slice32 + (c_loc >> 5));
    float w_scale = __uint_as_float(uint32_t(s_byte) << 23);
    size_t tile_off = (((size_t)(row >> 3) * k_slice64 + (c_loc >> 6)) << 9) + ((row & 7) << 6) + (c_loc & 63);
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
    float inv_sc = ptx_rcp_newton_bf16_scale(sc);

    uint32_t p_lo, p_hi, b_ssq;
    ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
    reinterpret_cast<uint2*>(c_row)[b] = make_uint2(p_lo, p_hi);
    uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);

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
                                   float* __restrict__ sumsq_out, float* __restrict__ amax_out, int rows, int k,
                                   size_t slice_stride_rows = 0) {
  int wid = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 4 + wid;
  if (row >= rows) return;
  int nblocks = k >> 3;
  int k32 = k >> 5;
  const bool strided = (slice_stride_rows > 0ull);
  const size_t slice_stride_q = slice_stride_rows * 2048ull;
  const size_t slice_stride_s = slice_stride_rows * 64ull;
  const uint2* x_row = reinterpret_cast<const uint2*>(row_fp8 + (size_t)row * (strided ? 2048ull : (size_t)k));
  const uint8_t* sc_row = ue8m0_row + (size_t)row * (strided ? 64ull : (size_t)k32);
  uint2* c_row = reinterpret_cast<uint2*>(codes + (size_t)row * k);
  uint16_t* s_row = scales + (size_t)row * nblocks;

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;

  float ssq = 0.0f;
  float rmax = 0.0f;
  for (int b = lane; b < nblocks; b += 32) {
    uint2 raw;
    uint8_t s_byte;
    if (strided) {
      const int s_idx = b >> 8;
      const int b_loc = b & 255;
      raw = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(x_row) + (size_t)s_idx * slice_stride_q) + b_loc);
      s_byte = __ldg(sc_row + (size_t)s_idx * slice_stride_s + (b_loc >> 2));
    } else {
      raw = __ldg(x_row + b);
      s_byte = __ldg(sc_row + (b >> 2));
    }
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
    float inv_sc = ptx_rcp_newton_bf16_scale(sc);

    uint32_t p_lo, p_hi, b_ssq;
    ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
    c_row[b] = make_uint2(p_lo, p_hi);
    uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);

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
  const uint2* c_row = reinterpret_cast<const uint2*>(codes + (size_t)row * k);
  const uint16_t* s_row = scales + (size_t)row * nblocks;
  float ssq = 0.0f, rmax = 0.0f;
  for (int b = tid; b < nblocks; b += blockDim.x) {
    uint2 packed = __ldg(c_row + b);
    float sc = bf16_to_f32(__ldg(s_row + b));
    int s = __dp4a(int(packed.x), int(packed.x), 0);
    s = __dp4a(int(packed.y), int(packed.y), s);
    uint32_t b_amax = ptx_group_absmax_q(packed.x, packed.y);
    ssq += float(s) * (sc * sc);
    rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
  }
  rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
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
    uint32_t res_lo = 0u, res_hi = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      blake3_compress_quad(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res_lo, res_hi);
    }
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
        uint32_t res_lo = 0u, res_hi = 0u;
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
          blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
        }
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
    uint32_t res_lo = 0u, res_hi = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      blake3_compress_quad(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, res_lo, res_hi);
    }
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
      uint32_t res_lo = 0u, res_hi = 0u;
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
      }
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
        uint32_t res_lo = 0u, res_hi = 0u;
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
          blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, B3F_KEYED_HASH | B3F_PARENT, rot12, res_lo, res_hi);
        }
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
    uint32_t res_lo = 0u, res_hi = 0u;
    if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      blake3_compress_quad(key_lo, key_hi, m, 0ull, 64u, flags, res_lo, res_hi);
    }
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
      uint32_t res_lo = 0u, res_hi = 0u;
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
        blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
      }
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
        uint32_t res_lo = 0u, res_hi = 0u;
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
          blake3_compress_quad_r12(key_lo, key_hi, m, 0ull, 64u, flags, rot12, res_lo, res_hi);
        }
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

// Fused dual-array Merkle leaf hashing in 1 grid for any Cert-V4 LEAF_BYTES in {128, 256, 512, 1024}.
template <int LEAF_BYTES = 1024>
__global__ void k_merkle_leaves_pair(const uint8_t* __restrict__ data_a, size_t bytes_a, size_t leaves_a,
                                     uint32_t* __restrict__ out_a,
                                     const uint8_t* __restrict__ data_b, size_t bytes_b, size_t leaves_b,
                                     uint32_t* __restrict__ out_b,
                                     const uint32_t* __restrict__ key8) {
  constexpr int NBLKS = LEAF_BYTES / 64;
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

  size_t base = leaf * (size_t)LEAF_BYTES;
  bool single_leaf = (num_leaves == 1);

#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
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
    if (blk == NBLKS - 1) {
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
// When QUAD_B3=true:
//   - All Merkle levels with cur <= 64 use quad-lane BLAKE3 with __any_sync(0xFFFFFFFFu, do_hash) guard
//   - Exits the 256-thread __syncthreads() loop once cur_a <= 8 && cur_b <= 8 and finishes BOTH trees
//     in Warp 0 with __syncwarp(0xFFFFFFFFu) (zero __syncthreads()!)
//   - Runs register-chained 4-step finalize_a_keys_quad_reg (0 SMEM round-trips, stamps hash_id_a!)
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
      uint32_t res_lo = 0u, res_hi = 0u;
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
        blake3_compress_quad_r12(key_lo, key_hi, msg, 0ull, 64u, flags, rot12, res_lo, res_hi);
      }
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
  constexpr int kWarpTailCutoff = QUAD_B3 ? 8 : 1;

  // Uniform-barrier loop exits as soon as cur_a <= 8 && cur_b <= 8 (when QUAD_B3=true)!
  while (cur_a > kWarpTailCutoff || cur_b > kWarpTailCutoff) {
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
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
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
      }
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
  }

  // 1-Warp __syncwarp() tail for cur_a <= 8 && cur_b <= 8 (QUAD_B3=true):
  // Quads 0..3 reduce tree A while Quads 4..7 reduce tree B simultaneously, zero __syncthreads()!
  if constexpr (QUAD_B3) {
    if (tid < 32) {
      const bool w_is_b = (qid >= 4);
      const int w_qid = qid & 3;  // 0..3
      uint32_t (*w_sh)[9] = w_is_b ? sh_b : sh_a;
      while (cur_a > 1 || cur_b > 1) {
        const int my_cur = w_is_b ? cur_b : cur_a;
        const int my_next = (my_cur + 1) >> 1;
        const bool do_work = (my_cur > 1) && (w_qid < my_next);
        const int l = w_qid * 2, r = l + 1;
        const bool do_hash = do_work && (r < my_cur);
        uint32_t res_lo = 0u, res_hi = 0u;
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
          uint32_t msg[16];
          if (do_hash) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              msg[i] = w_sh[l][i];
              msg[8 + i] = w_sh[r][i];
            }
          } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) msg[i] = 0u;
          }
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((my_cur == 2) ? B3F_ROOT : 0u);
          blake3_compress_quad_r12(key_lo, key_hi, msg, 0ull, 64u, flags, rot12, res_lo, res_hi);
        }
        if (do_work && !do_hash) {
          res_lo = w_sh[l][lane4];
          res_hi = w_sh[l][lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (do_work) {
          w_sh[w_qid][lane4] = res_lo;
          w_sh[w_qid][lane4 + 4u] = res_hi;
        }
        __syncwarp(0xFFFFFFFFu);
        if (cur_a > 1) cur_a = (cur_a + 1) >> 1;
        if (cur_b > 1) cur_b = (cur_b + 1) >> 1;
      }

      if (na > 1 && tid < 8) root_a[tid] = sh_a[0][tid];
      if (nb > 1 && tid >= 8 && tid < 16) root_b[tid - 8] = sh_b[0][tid - 8];

      if (a_keys_out != nullptr) {
        uint32_t rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          rc[i] = sh_a[0][i];
          rs[i] = sh_b[0][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, m_rows, hash_id_a, h, a_keys_out);
      }
    }
    return;
  }

  // Scalar path (!QUAD_B3): write both roots & finalize_a_keys
  if (!is_b && na > 1 && ltid < 8) root_a[ltid] = sh_a[0][ltid];
  if (is_b && nb > 1 && ltid < 8) root_b[ltid] = sh_b[0][ltid];

  if (a_keys_out != nullptr && tid < 32) {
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
      a_keys_out->hash_id_a = uint32_t(hash_id_a);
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
    out->hash_id_a = uint32_t(hash_id_a);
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
// Rolled BLAKE3 + dp4a + branchless isqrt + bf16x2 (0 local xs[32], -9.5 KB SASS!)
// ============================================================================

__device__ __forceinline__ void generate_noise_line_32(
    const uint32_t noise_key[8], uint8_t side, uint8_t factor, uint32_t line_idx, uint8_t out_e4m3[32]) {
  uint32_t m[16] = {};
  m[0] = uint32_t(side) | (uint32_t(factor) << 8) | ((line_idx & 0xFFFFu) << 16);
  m[1] = line_idx >> 16;
  uint32_t w[8];
  blake3_compress_rolled(noise_key, m, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, w);
  ptx_generate_noise_line_32_fast(w, out_e4m3);
}

__global__ void k_generate_noise_lines(const uint32_t* __restrict__ noise_key8, uint8_t side, uint8_t factor,
                                       uint8_t* __restrict__ out, int num_lines) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_lines) return;
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) key[i] = noise_key8[i];
  alignas(16) uint8_t line[32];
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
  alignas(16) uint8_t line[32];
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

__device__ __forceinline__ uint4 ldg_cs_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void stg_cs_u4(void* dst, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :
               : "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void prequant_block8_u2(
    uint2 raw, float a_scale, float inv_127, float min_amax,
    uint16_t& sc_h_out, uint32_t& p_lo_out, uint32_t& p_hi_out,
    float& ssq_acc, float& rmax_acc) {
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
  sc_h_out = sc_h;
  float sc = bf16_to_f32(sc_h);
  float inv_sc = ptx_rcp_newton_bf16_scale(sc);

  uint32_t p_lo, p_hi, b_ssq;
  ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
  uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);

  p_lo_out = p_lo;
  p_hi_out = p_hi;
  ssq_acc += float(b_ssq) * (sc * sc);
  rmax_acc = fmaxf(rmax_acc, float(b_amax) * fabsf(sc));
}

// Paired 16-element prequant: 1x ptx_prequant_scale_pair + 2x ptx_quant8_magic_f32x2 + 2x ptx_group_absmax_q!
__device__ __forceinline__ void prequant_block16_u4(
    uint4 raw, float a_scale,
    uint16_t& sc_h0_out, uint16_t& sc_h1_out,
    uint4& packed_out, float& ssq_acc, float& rmax_acc) {
  float f0[8], f1[8];
  e4m3x2_to_f32x2(uint16_t(raw.x), f0[0], f0[1]);
  e4m3x2_to_f32x2(uint16_t(raw.x >> 16), f0[2], f0[3]);
  e4m3x2_to_f32x2(uint16_t(raw.y), f0[4], f0[5]);
  e4m3x2_to_f32x2(uint16_t(raw.y >> 16), f0[6], f0[7]);
  e4m3x2_to_f32x2(uint16_t(raw.z), f1[0], f1[1]);
  e4m3x2_to_f32x2(uint16_t(raw.z >> 16), f1[2], f1[3]);
  e4m3x2_to_f32x2(uint16_t(raw.w), f1[4], f1[5]);
  e4m3x2_to_f32x2(uint16_t(raw.w >> 16), f1[6], f1[7]);

  float v0[8], v1[8];
  prequant_f32x2_mul_rn(v0[0], v0[1], f0[0], f0[1], a_scale);
  prequant_f32x2_mul_rn(v0[2], v0[3], f0[2], f0[3], a_scale);
  prequant_f32x2_mul_rn(v0[4], v0[5], f0[4], f0[5], a_scale);
  prequant_f32x2_mul_rn(v0[6], v0[7], f0[6], f0[7], a_scale);
  prequant_f32x2_mul_rn(v1[0], v1[1], f1[0], f1[1], a_scale);
  prequant_f32x2_mul_rn(v1[2], v1[3], f1[2], f1[3], a_scale);
  prequant_f32x2_mul_rn(v1[4], v1[5], f1[4], f1[5], a_scale);
  prequant_f32x2_mul_rn(v1[6], v1[7], f1[6], f1[7], a_scale);

  float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    amax0 = fmaxf(amax0, fabsf(v0[j]));
    amax1 = fmaxf(amax1, fabsf(v1[j]));
  }

  uint16_t sc_h0, sc_h1;
  float inv_sc0, inv_sc1;
  ptx_prequant_scale_pair(amax0, amax1, sc_h0, sc_h1, inv_sc0, inv_sc1);
  sc_h0_out = sc_h0;
  sc_h1_out = sc_h1;

  uint32_t p0_lo, p0_hi, b_ssq0;
  uint32_t p1_lo, p1_hi, b_ssq1;
  ptx_quant8_magic_f32x2(v0, inv_sc0, p0_lo, p0_hi, b_ssq0);
  ptx_quant8_magic_f32x2(v1, inv_sc1, p1_lo, p1_hi, b_ssq1);
  packed_out = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);

  const float sc0 = bf16_to_f32(sc_h0);
  const float sc1 = bf16_to_f32(sc_h1);
  const uint32_t b_amax0 = ptx_group_absmax_q(p0_lo, p0_hi);
  const uint32_t b_amax1 = ptx_group_absmax_q(p1_lo, p1_hi);
  ssq_acc += float(b_ssq0) * (sc0 * sc0) + float(b_ssq1) * (sc1 * sc1);
  rmax_acc = fmaxf(rmax_acc, fmaxf(float(b_amax0) * fabsf(sc0), float(b_amax1) * fabsf(sc1)));
}

// Paired 16-element prequant (no stats): 100% bit-exact codes & BF16 scales vs prequant_block16_u4,
// used in zero-materialization launch_noisy_quant_from_fp8!
__device__ __forceinline__ void prequant_block16_u4_nostats(
    uint4 raw, float a_scale,
    uint32_t& sc_pair_out, uint4& packed_out) {
  float f0[8], f1[8];
  e4m3x2_to_f32x2(uint16_t(raw.x), f0[0], f0[1]);
  e4m3x2_to_f32x2(uint16_t(raw.x >> 16), f0[2], f0[3]);
  e4m3x2_to_f32x2(uint16_t(raw.y), f0[4], f0[5]);
  e4m3x2_to_f32x2(uint16_t(raw.y >> 16), f0[6], f0[7]);
  e4m3x2_to_f32x2(uint16_t(raw.z), f1[0], f1[1]);
  e4m3x2_to_f32x2(uint16_t(raw.z >> 16), f1[2], f1[3]);
  e4m3x2_to_f32x2(uint16_t(raw.w), f1[4], f1[5]);
  e4m3x2_to_f32x2(uint16_t(raw.w >> 16), f1[6], f1[7]);

  float v0[8], v1[8];
  prequant_f32x2_mul_rn(v0[0], v0[1], f0[0], f0[1], a_scale);
  prequant_f32x2_mul_rn(v0[2], v0[3], f0[2], f0[3], a_scale);
  prequant_f32x2_mul_rn(v0[4], v0[5], f0[4], f0[5], a_scale);
  prequant_f32x2_mul_rn(v0[6], v0[7], f0[6], f0[7], a_scale);
  prequant_f32x2_mul_rn(v1[0], v1[1], f1[0], f1[1], a_scale);
  prequant_f32x2_mul_rn(v1[2], v1[3], f1[2], f1[3], a_scale);
  prequant_f32x2_mul_rn(v1[4], v1[5], f1[4], f1[5], a_scale);
  prequant_f32x2_mul_rn(v1[6], v1[7], f1[6], f1[7], a_scale);

  float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    amax0 = fmaxf(amax0, fabsf(v0[j]));
    amax1 = fmaxf(amax1, fabsf(v1[j]));
  }

  uint16_t sc_h0, sc_h1;
  float inv_sc0, inv_sc1;
  ptx_prequant_scale_pair(amax0, amax1, sc_h0, sc_h1, inv_sc0, inv_sc1);
  sc_pair_out = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);

  uint32_t p0_lo = ptx_quant4_magic_f32x2(v0[0], v0[1], v0[2], v0[3], inv_sc0);
  uint32_t p0_hi = ptx_quant4_magic_f32x2(v0[4], v0[5], v0[6], v0[7], inv_sc0);
  uint32_t p1_lo = ptx_quant4_magic_f32x2(v1[0], v1[1], v1[2], v1[3], inv_sc1);
  uint32_t p1_hi = ptx_quant4_magic_f32x2(v1[4], v1[5], v1[6], v1[7], inv_sc1);
  packed_out = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);
}

// Fast half2-absmax + hoisted UE8M0 a_scale paired 16-element prequant (with stats).
// For all normal UE8M0 scales (10 <= s_byte <= 246), a_scale = 2^(s_byte-127) is an exact power of 2
// with no subnormal/overflow intermediates, so max(|e*a_scale|) == max(|e|)*a_scale and
// (e*a_scale)*inv_sc == e*(inv_sc*a_scale) are 100% IEEE-754 bit-exact while cutting 24+ ALU insns!
__device__ __forceinline__ void prequant_block16_u4_ue(
    uint4 raw, uint8_t s_byte,
    uint16_t& sc_h0_out, uint16_t& sc_h1_out,
    uint4& packed_out, float& ssq_acc, float& rmax_acc) {
  const float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
  if ((uint32_t(s_byte) - 10u) > 236u) {
    prequant_block16_u4(raw, a_scale, sc_h0_out, sc_h1_out, packed_out, ssq_acc, rmax_acc);
    return;
  }
  uint32_t h0[4], h1[4];
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[0]) : "h"(uint16_t(raw.x)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[1]) : "h"(uint16_t(raw.x >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[2]) : "h"(uint16_t(raw.y)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[3]) : "h"(uint16_t(raw.y >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[0]) : "h"(uint16_t(raw.z)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[1]) : "h"(uint16_t(raw.z >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[2]) : "h"(uint16_t(raw.w)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[3]) : "h"(uint16_t(raw.w >> 16)));

  float amax_e0, amax_e1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  {
    uint32_t m01, m23, m03, mf0;
    asm("max.f16x2 %0, %1, %2;" : "=r"(m01) : "r"(h0[0] & 0x7FFF7FFFu), "r"(h0[1] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m23) : "r"(h0[2] & 0x7FFF7FFFu), "r"(h0[3] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
    asm("max.f16x2 %0, %1, %2;" : "=r"(mf0) : "r"(m03), "r"(m03 >> 16));
    amax_e0 = __half2float(*reinterpret_cast<const __half*>(&mf0));
  }
  {
    uint32_t m01, m23, m03, mf1;
    asm("max.f16x2 %0, %1, %2;" : "=r"(m01) : "r"(h1[0] & 0x7FFF7FFFu), "r"(h1[1] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m23) : "r"(h1[2] & 0x7FFF7FFFu), "r"(h1[3] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
    asm("max.f16x2 %0, %1, %2;" : "=r"(mf1) : "r"(m03), "r"(m03 >> 16));
    amax_e1 = __half2float(*reinterpret_cast<const __half*>(&mf1));
  }
#else
  float2 t00 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
  float2 t01 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
  float2 t02 = __half22float2(*reinterpret_cast<const __half2*>(&h0[2]));
  float2 t03 = __half22float2(*reinterpret_cast<const __half2*>(&h0[3]));
  amax_e0 = fmaxf(fmaxf(fmaxf(fabsf(t00.x), fabsf(t00.y)), fmaxf(fabsf(t01.x), fabsf(t01.y))),
                  fmaxf(fmaxf(fabsf(t02.x), fabsf(t02.y)), fmaxf(fabsf(t03.x), fabsf(t03.y))));
  float2 t10 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
  float2 t11 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
  float2 t12 = __half22float2(*reinterpret_cast<const __half2*>(&h1[2]));
  float2 t13 = __half22float2(*reinterpret_cast<const __half2*>(&h1[3]));
  amax_e1 = fmaxf(fmaxf(fmaxf(fabsf(t10.x), fabsf(t10.y)), fmaxf(fabsf(t11.x), fabsf(t11.y))),
                  fmaxf(fmaxf(fabsf(t12.x), fabsf(t12.y)), fmaxf(fabsf(t13.x), fabsf(t13.y))));
#endif

  float amax0, amax1;
  prequant_f32x2_mul_rn(amax0, amax1, amax_e0, amax_e1, a_scale);

  uint16_t sc_h0, sc_h1;
  float inv_sc0, inv_sc1;
  ptx_prequant_scale_pair(amax0, amax1, sc_h0, sc_h1, inv_sc0, inv_sc1);
  sc_h0_out = sc_h0;
  sc_h1_out = sc_h1;

  float eff_inv0, eff_inv1;
  prequant_f32x2_mul_rn(eff_inv0, eff_inv1, (amax_e0 > 0.0f) ? inv_sc0 : 0.0f,
                        (amax_e1 > 0.0f) ? inv_sc1 : 0.0f, a_scale);

  float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
  float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
  float2 f02 = __half22float2(*reinterpret_cast<const __half2*>(&h0[2]));
  float2 f03 = __half22float2(*reinterpret_cast<const __half2*>(&h0[3]));
  float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
  float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
  float2 f12 = __half22float2(*reinterpret_cast<const __half2*>(&h1[2]));
  float2 f13 = __half22float2(*reinterpret_cast<const __half2*>(&h1[3]));

  uint32_t p0_lo = ptx_quant4_magic_f32x2(f00.x, f00.y, f01.x, f01.y, eff_inv0);
  uint32_t p0_hi = ptx_quant4_magic_f32x2(f02.x, f02.y, f03.x, f03.y, eff_inv0);
  uint32_t p1_lo = ptx_quant4_magic_f32x2(f10.x, f10.y, f11.x, f11.y, eff_inv1);
  uint32_t p1_hi = ptx_quant4_magic_f32x2(f12.x, f12.y, f13.x, f13.y, eff_inv1);
  packed_out = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);

  int s0 = __dp4a(static_cast<int>(p0_lo), static_cast<int>(p0_lo), 0);
  s0 = __dp4a(static_cast<int>(p0_hi), static_cast<int>(p0_hi), s0);
  int s1 = __dp4a(static_cast<int>(p1_lo), static_cast<int>(p1_lo), 0);
  s1 = __dp4a(static_cast<int>(p1_hi), static_cast<int>(p1_hi), s1);
  const float sc0 = bf16_to_f32(sc_h0);
  const float sc1 = bf16_to_f32(sc_h1);
  const uint32_t b_amax0 = ptx_group_absmax_q(p0_lo, p0_hi);
  const uint32_t b_amax1 = ptx_group_absmax_q(p1_lo, p1_hi);
  ssq_acc += float(static_cast<uint32_t>(s0)) * (sc0 * sc0) + float(static_cast<uint32_t>(s1)) * (sc1 * sc1);
  rmax_acc = fmaxf(rmax_acc, fmaxf(float(b_amax0) * fabsf(sc0), float(b_amax1) * fabsf(sc1)));
}

// Fast half2-absmax + hoisted UE8M0 a_scale paired 16-element prequant (no stats),
// 100% bit-exact with prequant_block16_u4_nostats for noisyq_from_fp8!
__device__ __forceinline__ void prequant_block16_u4_nostats_ue(
    uint4 raw, uint8_t s_byte,
    uint32_t& sc_pair_out, uint4& packed_out) {
  const float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
  if ((uint32_t(s_byte) - 10u) > 236u) {
    prequant_block16_u4_nostats(raw, a_scale, sc_pair_out, packed_out);
    return;
  }
  uint32_t h0[4], h1[4];
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[0]) : "h"(uint16_t(raw.x)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[1]) : "h"(uint16_t(raw.x >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[2]) : "h"(uint16_t(raw.y)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0[3]) : "h"(uint16_t(raw.y >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[0]) : "h"(uint16_t(raw.z)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[1]) : "h"(uint16_t(raw.z >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[2]) : "h"(uint16_t(raw.w)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1[3]) : "h"(uint16_t(raw.w >> 16)));

  float amax_e0, amax_e1;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  {
    uint32_t m01, m23, m03, mf0;
    asm("max.f16x2 %0, %1, %2;" : "=r"(m01) : "r"(h0[0] & 0x7FFF7FFFu), "r"(h0[1] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m23) : "r"(h0[2] & 0x7FFF7FFFu), "r"(h0[3] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
    asm("max.f16x2 %0, %1, %2;" : "=r"(mf0) : "r"(m03), "r"(m03 >> 16));
    amax_e0 = __half2float(*reinterpret_cast<const __half*>(&mf0));
  }
  {
    uint32_t m01, m23, m03, mf1;
    asm("max.f16x2 %0, %1, %2;" : "=r"(m01) : "r"(h1[0] & 0x7FFF7FFFu), "r"(h1[1] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m23) : "r"(h1[2] & 0x7FFF7FFFu), "r"(h1[3] & 0x7FFF7FFFu));
    asm("max.f16x2 %0, %1, %2;" : "=r"(m03) : "r"(m01), "r"(m23));
    asm("max.f16x2 %0, %1, %2;" : "=r"(mf1) : "r"(m03), "r"(m03 >> 16));
    amax_e1 = __half2float(*reinterpret_cast<const __half*>(&mf1));
  }
#else
  float2 t00 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
  float2 t01 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
  float2 t02 = __half22float2(*reinterpret_cast<const __half2*>(&h0[2]));
  float2 t03 = __half22float2(*reinterpret_cast<const __half2*>(&h0[3]));
  amax_e0 = fmaxf(fmaxf(fmaxf(fabsf(t00.x), fabsf(t00.y)), fmaxf(fabsf(t01.x), fabsf(t01.y))),
                  fmaxf(fmaxf(fabsf(t02.x), fabsf(t02.y)), fmaxf(fabsf(t03.x), fabsf(t03.y))));
  float2 t10 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
  float2 t11 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
  float2 t12 = __half22float2(*reinterpret_cast<const __half2*>(&h1[2]));
  float2 t13 = __half22float2(*reinterpret_cast<const __half2*>(&h1[3]));
  amax_e1 = fmaxf(fmaxf(fmaxf(fabsf(t10.x), fabsf(t10.y)), fmaxf(fabsf(t11.x), fabsf(t11.y))),
                  fmaxf(fmaxf(fabsf(t12.x), fabsf(t12.y)), fmaxf(fabsf(t13.x), fabsf(t13.y))));
#endif

  float amax0, amax1;
  prequant_f32x2_mul_rn(amax0, amax1, amax_e0, amax_e1, a_scale);

  uint16_t sc_h0, sc_h1;
  float inv_sc0, inv_sc1;
  ptx_prequant_scale_pair(amax0, amax1, sc_h0, sc_h1, inv_sc0, inv_sc1);
  sc_pair_out = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);

  float eff_inv0, eff_inv1;
  prequant_f32x2_mul_rn(eff_inv0, eff_inv1, (amax_e0 > 0.0f) ? inv_sc0 : 0.0f,
                        (amax_e1 > 0.0f) ? inv_sc1 : 0.0f, a_scale);

  float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&h0[0]));
  float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0[1]));
  float2 f02 = __half22float2(*reinterpret_cast<const __half2*>(&h0[2]));
  float2 f03 = __half22float2(*reinterpret_cast<const __half2*>(&h0[3]));
  float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&h1[0]));
  float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&h1[1]));
  float2 f12 = __half22float2(*reinterpret_cast<const __half2*>(&h1[2]));
  float2 f13 = __half22float2(*reinterpret_cast<const __half2*>(&h1[3]));

  uint32_t p0_lo = ptx_quant4_magic_f32x2(f00.x, f00.y, f01.x, f01.y, eff_inv0);
  uint32_t p0_hi = ptx_quant4_magic_f32x2(f02.x, f02.y, f03.x, f03.y, eff_inv0);
  uint32_t p1_lo = ptx_quant4_magic_f32x2(f10.x, f10.y, f11.x, f11.y, eff_inv1);
  uint32_t p1_hi = ptx_quant4_magic_f32x2(f12.x, f12.y, f13.x, f13.y, eff_inv1);
  packed_out = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);
}

__device__ __forceinline__ void load_scale_block64_coherent(
    const uint8_t* __restrict__ sc_bytes, size_t bytes_s, size_t off, uint32_t w[16]) {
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
#pragma unroll
    for (int i = 0; i < 16; ++i) w[i] = 0u;
    const volatile uint8_t* vsc = reinterpret_cast<const volatile uint8_t*>(sc_bytes);
    for (size_t j = 0; j < 64ull && off + j < bytes_s; ++j) {
      w[j >> 2] |= uint32_t(vsc[off + j]) << ((j & 3u) * 8u);
    }
  }
}

template <int LEAF_BYTES = 1024>
__device__ __forceinline__ void hash_scale_leaf_coherent_scalar_reg(
    const uint16_t* __restrict__ scales, size_t bytes_s,
    size_t g_s_leaf, size_t total_s_leaves,
    const uint32_t sKey[8], uint32_t cv_out[8]) {
  constexpr int NBLKS = LEAF_BYTES / 64;
  const bool single_s = (total_s_leaves == 1ull);
  const size_t base = g_s_leaf * (size_t)LEAF_BYTES;
  const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(scales);

  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = sKey[i];

  uint32_t cur_w[16];
  load_scale_block64_coherent(sc_bytes, bytes_s, base, cur_w);

#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
    uint32_t next_w[16];
    if (blk + 1 < NBLKS) {
      load_scale_block64_coherent(sc_bytes, bytes_s, base + (size_t)(blk + 1) * 64ull, next_w);
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == NBLKS - 1) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress(cv, cur_w, (uint64_t)g_s_leaf, 64u, flags, cv);
    if (blk + 1 < NBLKS) {
#pragma unroll
      for (int i = 0; i < 16; ++i) cur_w[i] = next_w[i];
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) cv_out[i] = cv[i];
}

// Double-buffered quad-lane coherent scale-leaf hash (prefetches blk+1 into next_w[16] before compression!).
template <int LEAF_BYTES = 1024>
__device__ __forceinline__ void hash_scale_leaf_coherent_quad_reg(
    const uint16_t* __restrict__ scales, size_t bytes_s,
    size_t g_s_leaf, size_t total_s_leaves, bool active,
    uint32_t key_lo, uint32_t key_hi, uint32_t rot12,
    uint32_t& cv_lo_out, uint32_t& cv_hi_out) {
  constexpr int NBLKS = LEAF_BYTES / 64;
  const bool single_s = (total_s_leaves == 1ull);
  const size_t base = g_s_leaf * (size_t)LEAF_BYTES;
  const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(scales);

  uint32_t cv_lo = key_lo;
  uint32_t cv_hi = key_hi;

  uint32_t cur_w[16] = {};
  if (active) load_scale_block64_coherent(sc_bytes, bytes_s, base, cur_w);

#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
    uint32_t next_w[16] = {};
    if (blk + 1 < NBLKS && active) {
      load_scale_block64_coherent(sc_bytes, bytes_s, base + (size_t)(blk + 1) * 64ull, next_w);
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == NBLKS - 1) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress_quad_r12(cv_lo, cv_hi, cur_w, (uint64_t)g_s_leaf, 64u, flags, rot12, cv_lo, cv_hi);
    if (blk + 1 < NBLKS) {
#pragma unroll
      for (int i = 0; i < 16; ++i) cur_w[i] = next_w[i];
    }
  }
  cv_lo_out = cv_lo;
  cv_hi_out = cv_hi;
}

// Double-buffered 2-lane cooperative Duo coherent scale-leaf hash.
template <int LEAF_BYTES = 1024>
__device__ __forceinline__ void hash_scale_leaf_coherent_duo_reg(
    const uint16_t* __restrict__ scales, size_t bytes_s,
    size_t g_s_leaf, size_t total_s_leaves, bool active,
    uint32_t dkey0, uint32_t dkey1, uint32_t dkey2, uint32_t dkey3, uint32_t rot12,
    uint32_t& cv0_out, uint32_t& cv1_out, uint32_t& cv2_out, uint32_t& cv3_out) {
  constexpr int NBLKS = LEAF_BYTES / 64;
  const bool single_s = (total_s_leaves == 1ull);
  const size_t base = g_s_leaf * (size_t)LEAF_BYTES;
  const uint8_t* sc_bytes = reinterpret_cast<const uint8_t*>(scales);

  uint32_t cv0 = dkey0, cv1 = dkey1, cv2 = dkey2, cv3 = dkey3;

  uint32_t cur_w[16] = {};
  if (active) load_scale_block64_coherent(sc_bytes, bytes_s, base, cur_w);

#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
    uint32_t next_w[16] = {};
    if (blk + 1 < NBLKS && active) {
      load_scale_block64_coherent(sc_bytes, bytes_s, base + (size_t)(blk + 1) * 64ull, next_w);
    }
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == NBLKS - 1) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress_duo_r12(cv0, cv1, cv2, cv3, cur_w, uint32_t(g_s_leaf), uint32_t(g_s_leaf >> 32),
                            64u, flags, rot12, cv0, cv1, cv2, cv3);
    if (blk + 1 < NBLKS) {
#pragma unroll
      for (int i = 0; i < 16; ++i) cur_w[i] = next_w[i];
    }
  }
  cv0_out = cv0;
  cv1_out = cv1;
  cv2_out = cv2;
  cv3_out = cv3;
}

// Zero-DRAM-materialization SMEM scale-leaf hashers (reads XOR-swizzled sScales_u32, 0 bank conflicts!).
template <int LEAF_BYTES = 1024>
__device__ __forceinline__ void hash_scale_leaf_smem_scalar_reg(
    const uint32_t* sScales_u32, int s_local, size_t g_s_leaf, size_t total_s_leaves,
    const uint32_t sKey[8], uint32_t cv_out[8]) {
  constexpr int NBLKS = LEAF_BYTES / 64;
  constexpr int LEAF_U4 = LEAF_BYTES >> 4;
  const bool single_s = (total_s_leaves == 1ull);
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sScales_u32) + s_local * LEAF_U4;
  const int swiz = s_local & 7;
  uint32_t cv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) cv[i] = sKey[i];
#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
    const int qbase = blk << 2;
    uint4 v0 = src_u4[(qbase + 0) ^ swiz];
    uint4 v1 = src_u4[(qbase + 1) ^ swiz];
    uint4 v2 = src_u4[(qbase + 2) ^ swiz];
    uint4 v3 = src_u4[(qbase + 3) ^ swiz];
    uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                      v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == NBLKS - 1) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress(cv, m, (uint64_t)g_s_leaf, 64u, flags, cv);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) cv_out[i] = cv[i];
}

template <int LEAF_BYTES = 1024>
__device__ __forceinline__ void hash_scale_leaf_smem_quad_reg(
    const uint32_t* sScales_u32, int s_local, size_t g_s_leaf, size_t total_s_leaves, bool active,
    uint32_t key_lo, uint32_t key_hi, uint32_t rot12,
    uint32_t& cv_lo_out, uint32_t& cv_hi_out) {
  constexpr int NBLKS = LEAF_BYTES / 64;
  constexpr int LEAF_U4 = LEAF_BYTES >> 4;
  const bool single_s = (total_s_leaves == 1ull);
  const int safe_s = active ? s_local : 0;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sScales_u32) + safe_s * LEAF_U4;
  const int swiz = safe_s & 7;
  uint32_t cv_lo = key_lo, cv_hi = key_hi;
#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
    const int qbase = blk << 2;
    uint4 v0 = src_u4[(qbase + 0) ^ swiz];
    uint4 v1 = src_u4[(qbase + 1) ^ swiz];
    uint4 v2 = src_u4[(qbase + 2) ^ swiz];
    uint4 v3 = src_u4[(qbase + 3) ^ swiz];
    uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                      v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == NBLKS - 1) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress_quad_r12(cv_lo, cv_hi, m, (uint64_t)g_s_leaf, 64u, flags, rot12, cv_lo, cv_hi);
  }
  cv_lo_out = cv_lo;
  cv_hi_out = cv_hi;
}

template <int LEAF_BYTES = 1024>
__device__ __forceinline__ void hash_scale_leaf_smem_duo_reg(
    const uint32_t* sScales_u32, int s_local, size_t g_s_leaf, size_t total_s_leaves, bool active,
    uint32_t dkey0, uint32_t dkey1, uint32_t dkey2, uint32_t dkey3, uint32_t rot12,
    uint32_t& cv0_out, uint32_t& cv1_out, uint32_t& cv2_out, uint32_t& cv3_out) {
  constexpr int NBLKS = LEAF_BYTES / 64;
  constexpr int LEAF_U4 = LEAF_BYTES >> 4;
  const bool single_s = (total_s_leaves == 1ull);
  const int safe_s = active ? s_local : 0;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(sScales_u32) + safe_s * LEAF_U4;
  const int swiz = safe_s & 7;
  uint32_t cv0 = dkey0, cv1 = dkey1, cv2 = dkey2, cv3 = dkey3;
#pragma unroll 1
  for (int blk = 0; blk < NBLKS; ++blk) {
    const int qbase = blk << 2;
    uint4 v0 = src_u4[(qbase + 0) ^ swiz];
    uint4 v1 = src_u4[(qbase + 1) ^ swiz];
    uint4 v2 = src_u4[(qbase + 2) ^ swiz];
    uint4 v3 = src_u4[(qbase + 3) ^ swiz];
    uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                      v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    uint32_t flags = B3F_KEYED_HASH;
    if (blk == 0) flags |= B3F_CHUNK_START;
    if (blk == NBLKS - 1) {
      flags |= B3F_CHUNK_END;
      if (single_s) flags |= B3F_ROOT;
    }
    blake3_compress_duo_r12(cv0, cv1, cv2, cv3, m, uint32_t(g_s_leaf), uint32_t(g_s_leaf >> 32),
                            64u, flags, rot12, cv0, cv1, cv2, cv3);
  }
  cv0_out = cv0;
  cv1_out = cv1;
  cv2_out = cv2;
  cv3_out = cv3;
}

// Streaming chunk fused prequant + dual 1024B Merkle leaves + in-CTA aligned subtree reduction
// + optional self-resetting last-CTA closer (collapsing 3 launches -> 1 launch for <= 1024 CTA roots!).
// B3_MODE: 0 = scalar, 1 = quad (4 lanes/leaf), 2 = duo (2 lanes/leaf, 1 pass for <32,2048>!)
// WRITE_CODES: true = materialize codes+scales to DRAM; false = zero-DRAM-materialization (sScales in SMEM)!
template <int RTILE, int K, int B3_MODE = 2, bool WRITE_CODES = true>
__global__ __launch_bounds__(128, (WRITE_CODES || ((RTILE * (K / 1024)) * 256 + ((RTILE * (K / 4)) / 1024) * 1024 <= 24576)) ? 4 : 3)
void k_prequant_row_fp8_merkle_stream(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out,
    const uint32_t* __restrict__ key8,
    uint32_t* __restrict__ out_c_cvs, size_t total_c_leaves,
    uint32_t* __restrict__ out_s_cvs, size_t total_s_leaves,
    int rows,
    int32_t* __restrict__ d_merkle_cnt,
    uint32_t* __restrict__ root_codes_out, uint32_t* __restrict__ root_scales_out,
    const uint32_t* __restrict__ seed_b8, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* __restrict__ a_keys_out, bool dual_close = true,
    size_t slice_stride_rows = 0) {
  static_assert((K % 1024) == 0, "K must be multiple of 1024 for streaming leaf kernel");
  static_assert((RTILE % 16) == 0, "RTILE must be multiple of 16");
  constexpr int LEAVES_PER_ROW = K / 1024;
  constexpr int C_LEAVES = RTILE * LEAVES_PER_ROW;
  constexpr int S_LEAVES = (RTILE * (K / 4)) / 1024;
  constexpr int SUB_C = C_LEAVES & -C_LEAVES;
  constexpr int NSUB_C = C_LEAVES / SUB_C;
  constexpr int SUB_S = S_LEAVES & -S_LEAVES;
  constexpr int NSUB_S = S_LEAVES / SUB_S;
  static_assert(C_LEAVES <= 96, "C_LEAVES must fit in Warps 0..2");
  static_assert(S_LEAVES <= 32, "S_LEAVES must fit in Warp 3");
  constexpr int K32 = K >> 5;
  constexpr int R_ITERS = RTILE / 16;
  constexpr int NCHUNKS = (!WRITE_CODES && (C_LEAVES * 256 + S_LEAVES * 1024 > 24576)) ? 8 : 4;
  constexpr int CHUNK_U4 = 64 / NCHUNKS;  // 16 (256B, 4 blks) or 8 (128B, 2 blks)
  constexpr int CHUNK_BLKS = CHUNK_U4 >> 2;
  constexpr int H_ITERS = CHUNK_U4 >> 3;
  static_assert(C_LEAVES * CHUNK_U4 * 16 >= 128 * 9 * 4, "sCodes_u4 must cover sCvs[128][9]");
  constexpr int C_Q_ITERS = (C_LEAVES + 31) / 32;
  constexpr int C_D_ITERS = (C_LEAVES + 63) / 64;
  constexpr int C_LAST_BASE_D = (C_D_ITERS - 1) * 64;
  constexpr int C_LAST_WARPS_D = ((C_LEAVES - C_LAST_BASE_D) + 15) / 16;
  constexpr int S_WARPS_D = (S_LEAVES + 15) / 16;
  constexpr bool OVERLAP_SCALES_DUO = (C_LAST_WARPS_D + S_WARPS_D <= 4);

  __shared__ alignas(16) uint4 sCodes_u4[C_LEAVES * CHUNK_U4];
  __shared__ alignas(16) uint32_t sScales_u32[WRITE_CODES ? 1 : (S_LEAVES * 256)];
  __shared__ uint32_t sKey[8];
  __shared__ uint32_t sRootC[8];
  __shared__ uint32_t sIsLast;

  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3
  const int qid = tid >> 2;     // 0..31
  const int duo_id = tid >> 1;  // 0..63
  const uint32_t lane4 = uint32_t(tid) & 3u;
  const uint32_t lane2 = uint32_t(tid) & 1u;
  const int row_base = blockIdx.x * RTILE;
  if (tid < 8) sKey[tid] = __ldg(key8 + tid);
  if constexpr (!WRITE_CODES) {
    if (row_base + RTILE > rows) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      uint4* s4 = reinterpret_cast<uint4*>(sScales_u32);
      for (int i = tid; i < S_LEAVES * 64; i += 128) s4[i] = z4;
    }
  }
  __syncthreads();
  ops_pdl_wait();

  const size_t my_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)tid;
  const bool c_active = (tid < C_LEAVES) && (my_c_leaf < total_c_leaves);
  const bool single_c = (total_c_leaves == 1ull);

  const uint32_t rot12 = b3_opaque_rot12();
  const uint32_t key_lo = (B3_MODE == 1) ? sKey[lane4] : 0u;
  const uint32_t key_hi = (B3_MODE == 1) ? sKey[lane4 + 4u] : 0u;
  const uint32_t dkey0 = (B3_MODE == 2) ? sKey[lane2 * 2u + 0u] : 0u;
  const uint32_t dkey1 = (B3_MODE == 2) ? sKey[lane2 * 2u + 1u] : 0u;
  const uint32_t dkey2 = (B3_MODE == 2) ? sKey[lane2 * 2u + 4u] : 0u;
  const uint32_t dkey3 = (B3_MODE == 2) ? sKey[lane2 * 2u + 5u] : 0u;

  uint32_t c_cv[(B3_MODE == 0) ? 8 : 1];
  uint32_t c_cv_lo[(B3_MODE == 1) ? C_Q_ITERS : 1];
  uint32_t c_cv_hi[(B3_MODE == 1) ? C_Q_ITERS : 1];
  uint32_t c_d0[(B3_MODE == 2) ? C_D_ITERS : 1];
  uint32_t c_d1[(B3_MODE == 2) ? C_D_ITERS : 1];
  uint32_t c_d2[(B3_MODE == 2) ? C_D_ITERS : 1];
  uint32_t c_d3[(B3_MODE == 2) ? C_D_ITERS : 1];

  if constexpr (B3_MODE == 2) {
#pragma unroll
    for (int ci = 0; ci < C_D_ITERS; ++ci) {
      c_d0[ci] = dkey0; c_d1[ci] = dkey1; c_d2[ci] = dkey2; c_d3[ci] = dkey3;
    }
  } else if constexpr (B3_MODE == 1) {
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

  const int lrow_base = tid >> 3;  // 0..15 (16 rows concurrently, 8 lanes/row = 128B full L2 line!)
  const int lane8 = tid & 7;       // 0..7

  // Scale leaf CVs kept in registers across final chunk until dead sCodes_u4 is aliased as sCvs!
  uint32_t s_cv_sc[(B3_MODE == 0) ? 8 : 1];
  uint32_t s_cv_lo = 0u, s_cv_hi = 0u;
  uint32_t s_d0 = 0u, s_d1 = 0u, s_d2 = 0u, s_d3 = 0u;
  int my_s_local = -1;
  bool my_s_act = false;

  const size_t la_red = (total_c_leaves + (size_t)SUB_C - 1ull) / (size_t)SUB_C;
  const size_t lb_red = (total_s_leaves + (size_t)SUB_S - 1ull) / (size_t)SUB_S;
  const bool self_close = (d_merkle_cnt != nullptr && la_red <= 2048ull && lb_red <= 2048ull);
  const uint64_t l2_pol = WRITE_CODES ? 0ull : l2_policy_evict_last();
  const bool strided = (slice_stride_rows > 0ull);
  const size_t slice_stride_q = slice_stride_rows * 2048ull;
  const size_t slice_stride_s = slice_stride_rows * 64ull;

#pragma unroll 1
  for (int ch = 0; ch < NCHUNKS; ++ch) {
#pragma unroll
    for (int rs = 0; rs < R_ITERS; ++rs) {
      const int lrow = rs * 16 + lrow_base;
      const int grow = row_base + lrow;
      if (grow < rows) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)grow * (strided ? 2048ull : (size_t)K));
        const uint8_t* sc_row = ue8m0_row + (size_t)grow * (strided ? 64ull : (size_t)K32);
        uint4* gc_row4 = WRITE_CODES ? reinterpret_cast<uint4*>(codes + (size_t)grow * K) : nullptr;
        uint32_t* gs_row2 = WRITE_CODES ? reinterpret_cast<uint32_t*>(scales + (size_t)grow * (K >> 3)) : nullptr;

#pragma unroll
        for (int lir = 0; lir < LEAVES_PER_ROW; ++lir) {
          const int c_leaf = lrow * LEAVES_PER_ROW + lir;
          const int swiz = c_leaf & 7;
          const uint4* x_slice4 = strided
              ? reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(x_row4) + (size_t)(lir >> 1) * slice_stride_q)
              : x_row4;
          const uint8_t* sc_slice = strided ? (sc_row + (size_t)(lir >> 1) * slice_stride_s) : sc_row;
          const int u4_src_base = (strided ? (lir & 1) : lir) * 64 + ch * CHUNK_U4;
#pragma unroll
          for (int h_i = 0; h_i < H_ITERS; ++h_i) {
            const int q = h_i * 8 + lane8;
            const int u4_idx = lir * 64 + ch * CHUNK_U4 + q;
            const int u4_src = u4_src_base + q;
            uint4 raw = WRITE_CODES ? __ldg(x_slice4 + u4_src) : ldg_l2_evict_last_u4(x_slice4 + u4_src, l2_pol);
            uint8_t s_byte = __ldg(sc_slice + (u4_src >> 1));

            uint16_t sc_h0, sc_h1;
            uint4 packed_u4;
            prequant_block16_u4_ue(raw, s_byte, sc_h0, sc_h1, packed_u4, r_ssq[rs], r_amax[rs]);

            const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
            if constexpr (WRITE_CODES) {
              gc_row4[u4_idx] = packed_u4;
              gs_row2[u4_idx] = sc_pair;
            } else {
              const int flat_s = lrow * (K >> 4) + u4_idx;
              const int s_leaf = flat_s >> 8;
              const int s_in = flat_s & 255;
              const int s_swiz = (((s_in >> 2) ^ (s_leaf & 7)) << 2) | (s_in & 3);
              sScales_u32[s_leaf * 256 + s_swiz] = sc_pair;
            }
            sCodes_u4[c_leaf * CHUNK_U4 + (q ^ swiz)] = packed_u4;
          }
        }
      }
    }

    if (ch == NCHUNKS - 1) {
      // Flush row (sumsq, amax) immediately after prequant finishes (frees regs & guarantees visibility before closer!)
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
      if constexpr (WRITE_CODES) __threadfence_block();
    }
    __syncthreads();
    if (ch == NCHUNKS - 1 && !self_close) ops_pdl_launch_dependents();

    if constexpr (B3_MODE == 2) {
      // Duo BLAKE3 (2 lanes/leaf, 64 duos/CTA -> 1 single pass for <32,2048> and <16,2048>,
      // and overlaps S_LEAVES onto idle warps during final ci pass for <16,5120> and <16,2048>!)
#pragma unroll
      for (int ci = 0; ci < C_D_ITERS; ++ci) {
        if (ci * 64 + (wid << 4) < C_LEAVES) {
          const int c_local = ci * 64 + duo_id;
          const size_t d_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
          const bool c_act = (c_local < C_LEAVES) && (d_c_leaf < total_c_leaves);
          const int safe_local = c_act ? c_local : 0;
          const uint4* src_u4 = sCodes_u4 + safe_local * CHUNK_U4;
          const int swiz = safe_local & 7;
#pragma unroll
          for (int b = 0; b < CHUNK_BLKS; ++b) {
            const int qbase = b << 2;
            uint4 v0 = src_u4[(qbase + 0) ^ swiz];
            uint4 v1 = src_u4[(qbase + 1) ^ swiz];
            uint4 v2 = src_u4[(qbase + 2) ^ swiz];
            uint4 v3 = src_u4[(qbase + 3) ^ swiz];
            uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                              v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
            const int blk = ch * CHUNK_BLKS + b;
            uint32_t flags = B3F_KEYED_HASH;
            if (blk == 0) flags |= B3F_CHUNK_START;
            if (blk == 15) {
              flags |= B3F_CHUNK_END;
              if (single_c) flags |= B3F_ROOT;
            }
            blake3_compress_duo_r12(c_d0[ci], c_d1[ci], c_d2[ci], c_d3[ci], m,
                                    uint32_t(d_c_leaf), uint32_t(d_c_leaf >> 32), 64u, flags, rot12,
                                    c_d0[ci], c_d1[ci], c_d2[ci], c_d3[ci]);
          }
        } else if constexpr (OVERLAP_SCALES_DUO) {
          if (ci == C_D_ITERS - 1 && ch == NCHUNKS - 1) {
            const int r_wid = 3 - wid;
            if ((r_wid << 4) < S_LEAVES) {
              my_s_local = (r_wid << 4) + (duo_id & 15);
              const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
              my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
              if constexpr (WRITE_CODES) {
                const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
                hash_scale_leaf_coherent_duo_reg<1024>(
                    scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act,
                    dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
              } else {
                hash_scale_leaf_smem_duo_reg<1024>(
                    sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
                    dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
              }
            }
          }
        }
      }
      if constexpr (!OVERLAP_SCALES_DUO) {
        if (ch == NCHUNKS - 1) {
          const int r_wid = 3 - wid;
          if ((r_wid << 4) < S_LEAVES) {
            my_s_local = (r_wid << 4) + (duo_id & 15);
            const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
            my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
            if constexpr (WRITE_CODES) {
              const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
              hash_scale_leaf_coherent_duo_reg<1024>(
                  scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act,
                  dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
            } else {
              hash_scale_leaf_smem_duo_reg<1024>(
                  sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
                  dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
            }
          }
        }
      }
    } else if constexpr (B3_MODE == 1) {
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
          for (int b = 0; b < CHUNK_BLKS; ++b) {
            const int qbase = b << 2;
            uint4 v0 = src_u4[(qbase + 0) ^ swiz];
            uint4 v1 = src_u4[(qbase + 1) ^ swiz];
            uint4 v2 = src_u4[(qbase + 2) ^ swiz];
            uint4 v3 = src_u4[(qbase + 3) ^ swiz];
            uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                              v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
            const int blk = ch * CHUNK_BLKS + b;
            uint32_t flags = B3F_KEYED_HASH;
            if (blk == 0) flags |= B3F_CHUNK_START;
            if (blk == 15) {
              flags |= B3F_CHUNK_END;
              if (single_c) flags |= B3F_ROOT;
            }
            blake3_compress_quad_r12(c_cv_lo[ci], c_cv_hi[ci], m, (uint64_t)q_c_leaf, 64u, flags, rot12,
                                     c_cv_lo[ci], c_cv_hi[ci]);
          }
        }
      }
      if (ch == NCHUNKS - 1) {
        const int r_wid = 3 - wid;
        if ((r_wid << 3) < S_LEAVES) {
          my_s_local = (r_wid << 3) + (qid & 7);
          const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
          my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
          if constexpr (WRITE_CODES) {
            const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
            hash_scale_leaf_coherent_quad_reg<1024>(
                scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act,
                key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
          } else {
            hash_scale_leaf_smem_quad_reg<1024>(
                sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
                key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
          }
        }
      }
    } else {
      if (c_active) {
        const uint4* src_u4 = sCodes_u4 + tid * CHUNK_U4;
        const int swiz = tid & 7;
#pragma unroll
        for (int b = 0; b < CHUNK_BLKS; ++b) {
          const int qbase = b << 2;
          uint4 v0 = src_u4[(qbase + 0) ^ swiz];
          uint4 v1 = src_u4[(qbase + 1) ^ swiz];
          uint4 v2 = src_u4[(qbase + 2) ^ swiz];
          uint4 v3 = src_u4[(qbase + 3) ^ swiz];
          uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
          const int blk = ch * CHUNK_BLKS + b;
          uint32_t flags = B3F_KEYED_HASH;
          if (blk == 0) flags |= B3F_CHUNK_START;
          if (blk == 15) {
            flags |= B3F_CHUNK_END;
            if (single_c) flags |= B3F_ROOT;
          }
          blake3_compress(c_cv, m, (uint64_t)my_c_leaf, 64u, flags, c_cv);
        }
      } else if (ch == NCHUNKS - 1 && tid >= 96 && tid < 96 + S_LEAVES) {
        my_s_local = tid - 96;
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
        my_s_act = (g_s_leaf < total_s_leaves);
        if (my_s_act) {
          if constexpr (WRITE_CODES) {
            const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);
            hash_scale_leaf_coherent_scalar_reg<1024>(scales, bytes_s, g_s_leaf, total_s_leaves, sKey, s_cv_sc);
          } else {
            hash_scale_leaf_smem_scalar_reg<1024>(sScales_u32, my_s_local, g_s_leaf, total_s_leaves, sKey, s_cv_sc);
          }
        }
      }
    }

    __syncthreads();
  }

  // sCodes_u4 is now 100% dead -> alias as sCvs[128][9] (0 extra SMEM!) for in-CTA aligned subtree reduction!
  uint32_t (*sCvs)[9] = reinterpret_cast<uint32_t (*)[9]>(sCodes_u4);

  if constexpr (B3_MODE == 2) {
#pragma unroll
    for (int ci = 0; ci < C_D_ITERS; ++ci) {
      const int c_local = ci * 64 + duo_id;
      const size_t d_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
      if (c_local < C_LEAVES && d_c_leaf < total_c_leaves) {
        sCvs[c_local][lane2 * 2u + 0u] = c_d0[ci];
        sCvs[c_local][lane2 * 2u + 1u] = c_d1[ci];
        sCvs[c_local][lane2 * 2u + 4u] = c_d2[ci];
        sCvs[c_local][lane2 * 2u + 5u] = c_d3[ci];
      }
    }
  } else if constexpr (B3_MODE == 1) {
#pragma unroll
    for (int ci = 0; ci < C_Q_ITERS; ++ci) {
      const int c_local = ci * 32 + qid;
      const size_t q_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
      if (c_local < C_LEAVES && q_c_leaf < total_c_leaves) {
        sCvs[c_local][lane4] = c_cv_lo[ci];
        sCvs[c_local][lane4 + 4u] = c_cv_hi[ci];
      }
    }
  } else {
    if (c_active) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sCvs[tid][i] = c_cv[i];
    }
  }
  __syncthreads();

  const size_t c_base = (size_t)blockIdx.x * (size_t)C_LEAVES;
  const int valid_c = (c_base < total_c_leaves)
                          ? (int)((total_c_leaves - c_base < (size_t)C_LEAVES) ? (total_c_leaves - c_base)
                                                                               : (size_t)C_LEAVES)
                          : 0;
  merkle_reduce_smem_subtrees_cta<NSUB_C, SUB_C>(
      sCvs, sKey, valid_c, (la_red == 1ull), out_c_cvs);
  __syncthreads();

  if (my_s_act) {
    if constexpr (B3_MODE == 2) {
      sCvs[my_s_local][lane2 * 2u + 0u] = s_d0;
      sCvs[my_s_local][lane2 * 2u + 1u] = s_d1;
      sCvs[my_s_local][lane2 * 2u + 4u] = s_d2;
      sCvs[my_s_local][lane2 * 2u + 5u] = s_d3;
    } else if constexpr (B3_MODE == 1) {
      sCvs[my_s_local][lane4] = s_cv_lo;
      sCvs[my_s_local][lane4 + 4u] = s_cv_hi;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) sCvs[my_s_local][i] = s_cv_sc[i];
    }
  }
  __syncthreads();

  const size_t s_base = (size_t)blockIdx.x * (size_t)S_LEAVES;
  const int valid_s = (s_base < total_s_leaves)
                          ? (int)((total_s_leaves - s_base < (size_t)S_LEAVES) ? (total_s_leaves - s_base)
                                                                               : (size_t)S_LEAVES)
                          : 0;
  merkle_reduce_smem_subtrees_cta<NSUB_S, SUB_S>(
      sCvs, sKey, valid_s, (lb_red == 1ull), out_s_cvs);

  // Self-resetting last-CTA closer: collapses 3 launches -> 1 launch when CTA roots fit <= 2048!
  if (self_close) {
    __syncthreads();
    if (tid == 0) {
      uint32_t old = ptx_atom_add_acq_rel_u32(reinterpret_cast<uint32_t*>(d_merkle_cnt), 1u);
      uint32_t last = (old + 1u == gridDim.x) ? 1u : 0u;
      sIsLast = last;
      if (last) {
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(d_merkle_cnt) : "memory");
      }
    }
    __syncthreads();
    if (!sIsLast) return;

    if (dual_close) {
      merkle_close_2trees_cta(out_c_cvs, (int)la_red, root_codes_out,
                              out_s_cvs, (int)lb_red, root_scales_out, sKey, sCvs);
      ops_pdl_launch_dependents();
      if (a_keys_out != nullptr && tid < 32) {
        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKey[i];
          rc[i] = sCvs[0][i];
          rs[i] = sCvs[64][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
      }
    } else {
      merkle_close_1tree_cta(out_c_cvs, (int)la_red, sKey, sCvs, root_codes_out);
      if (tid < 8) sRootC[tid] = sCvs[0][tid];
      __syncthreads();
      merkle_close_1tree_cta(out_s_cvs, (int)lb_red, sKey, sCvs, root_scales_out);
      ops_pdl_launch_dependents();
      if (a_keys_out != nullptr && tid < 32) {
        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKey[i];
          rc[i] = sRootC[i];
          rs[i] = sCvs[0][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
      }
    }
  }
}

// ============================================================================
// v0.10.0 Pillar 2 #8: Zero-sCodes Zero-Barrier Quad K=5120 pq_merkle (L2::evict_last)
//   - ZERO sCodes SMEM (eliminates 80 KB SMEM write+read round-trip & ALL code-loop barriers!)
//   - SMEM = sScales_u32 (20,480 B) + sLeafSsq/Amax (640 B) + sKey (32 B) = 21,156 B (~20.7 KB -> 4 CTAs/SM!)
//   - 128 threads = 4 warps = 32 quads: each quad prequants 64B (16B/lane) + 4-lane shuffle -> Quad BLAKE3!
//   - Software-pipelined blk+1 L2::evict_last prefetch hides DRAM latency behind BLAKE3 ALU + keeps x_fp8 L2-hot!
//   - 4-warp Dual-Tree Parallel Self-Closer (Warps 0-1 Tree A || Warps 2-3 Tree B, up to 2048 CTA roots)!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_prequant_row_fp8_merkle_5120_quad_zsc(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out,
    const uint32_t* __restrict__ key8,
    uint32_t* __restrict__ out_c_cvs, size_t total_c_leaves,
    uint32_t* __restrict__ out_s_cvs, size_t total_s_leaves,
    int rows,
    int32_t* __restrict__ d_merkle_cnt,
    uint32_t* __restrict__ root_codes_out, uint32_t* __restrict__ root_scales_out,
    const uint32_t* __restrict__ seed_b8, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* __restrict__ a_keys_out, bool dual_close = true) {
  constexpr int RTILE = 16;
  constexpr int K = 5120;
  constexpr int LEAVES_PER_ROW = 5;
  constexpr int C_LEAVES = 80;
  constexpr int S_LEAVES = 20;
  constexpr int SUB_C = 16;
  constexpr int NSUB_C = 5;
  constexpr int SUB_S = 4;
  constexpr int NSUB_S = 5;
  constexpr int K32 = 160;

  __shared__ alignas(16) uint32_t sScales_u32[S_LEAVES * 256];  // 20,480 B (aliased post-scales as sCvs[128][9]!)
  __shared__ float sLeafSsq[16][5];                              // 320 B
  __shared__ float sLeafAmax[16][5];                             // 320 B
  __shared__ uint32_t sKey[8];                                   // 32 B
  __shared__ uint32_t sRootC[8];                                 // 32 B
  __shared__ uint32_t sIsLast;                                   // 4 B

  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3
  const int qid = tid >> 2;     // 0..31
  const uint32_t lane4 = uint32_t(tid) & 3u;
  const int row_base = blockIdx.x * RTILE;

  if (tid < 8) sKey[tid] = __ldg(key8 + tid);
  if (row_base + RTILE > rows) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4* s4 = reinterpret_cast<uint4*>(sScales_u32);
    for (int i = tid; i < S_LEAVES * 64; i += 128) s4[i] = z4;
  }
  __syncthreads();
  ops_pdl_wait();

  const uint32_t rot12 = b3_opaque_rot12();
  const uint32_t key_lo = sKey[lane4];
  const uint32_t key_hi = sKey[lane4 + 4u];
  const bool single_c = (total_c_leaves == 1ull);
  const uint64_t l2_pol = l2_policy_evict_last();

  const size_t la_red = (total_c_leaves + (size_t)SUB_C - 1ull) / (size_t)SUB_C;
  const size_t lb_red = (total_s_leaves + (size_t)SUB_S - 1ull) / (size_t)SUB_S;
  const bool self_close = (d_merkle_cnt != nullptr && la_red <= 2048ull && lb_red <= 2048ull);

  uint32_t c_cv_lo[3], c_cv_hi[3];

  // Zero-sCodes Zero-Barrier 3-pass Quad code-leaf hashing (32 + 32 + 16 = 80 leaves, 0 barriers!)
#pragma unroll
  for (int ci = 0; ci < 3; ++ci) {
    if (ci * 32 + (wid << 3) < C_LEAVES) {
      const int c_local = ci * 32 + qid;
      const int lrow = c_local / LEAVES_PER_ROW;
      const int lir = c_local - lrow * LEAVES_PER_ROW;
      const int grow = row_base + lrow;
      const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
      const bool active = (grow < rows);

      const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)grow * (size_t)K);
      const uint8_t* sc_row = ue8m0_row + (size_t)grow * (size_t)K32;

      uint32_t cv_lo = key_lo;
      uint32_t cv_hi = key_hi;
      float leaf_ssq = 0.0f;
      float leaf_amax = 0.0f;

      uint4 cur_raw = make_uint4(0u, 0u, 0u, 0u);
      uint8_t cur_sb = 0x7Fu;
      if (active) {
        const int u4_0 = lir * 64 + int(lane4);
        cur_raw = ldg_l2_evict_last_u4(x_row4 + u4_0, l2_pol);
        cur_sb = __ldg(sc_row + (u4_0 >> 1));
      }

#pragma unroll 1
      for (int blk = 0; blk < 16; ++blk) {
        uint4 next_raw = make_uint4(0u, 0u, 0u, 0u);
        uint8_t next_sb = 0x7Fu;
        if (blk < 15 && active) {
          const int u4_nxt = lir * 64 + (blk + 1) * 4 + int(lane4);
          next_raw = ldg_l2_evict_last_u4(x_row4 + u4_nxt, l2_pol);
          next_sb = __ldg(sc_row + (u4_nxt >> 1));
        }

        uint4 packed_u4 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
          uint16_t sc_h0, sc_h1;
          prequant_block16_u4_ue(cur_raw, cur_sb, sc_h0, sc_h1, packed_u4, leaf_ssq, leaf_amax);
          const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
          const int u4_idx = lir * 64 + blk * 4 + int(lane4);
          const int flat_s = lrow * (K >> 4) + u4_idx;
          const int s_leaf = flat_s >> 8;
          const int s_in = flat_s & 255;
          const int s_swiz = (((s_in >> 2) ^ (s_leaf & 7)) << 2) | (s_in & 3);
          sScales_u32[s_leaf * 256 + s_swiz] = sc_pair;
        }

        uint32_t m[16];
#pragma unroll
        for (int src = 0; src < 4; ++src) {
          m[src * 4 + 0] = __shfl_sync(0xFFFFFFFFu, packed_u4.x, src, 4);
          m[src * 4 + 1] = __shfl_sync(0xFFFFFFFFu, packed_u4.y, src, 4);
          m[src * 4 + 2] = __shfl_sync(0xFFFFFFFFu, packed_u4.z, src, 4);
          m[src * 4 + 3] = __shfl_sync(0xFFFFFFFFu, packed_u4.w, src, 4);
        }

        uint32_t flags = B3F_KEYED_HASH;
        if (blk == 0) flags |= B3F_CHUNK_START;
        if (blk == 15) {
          flags |= B3F_CHUNK_END;
          if (single_c) flags |= B3F_ROOT;
        }
        blake3_compress_quad_r12(cv_lo, cv_hi, m, (uint64_t)g_leaf, 64u, flags, rot12, cv_lo, cv_hi);

        cur_raw = next_raw;
        cur_sb = next_sb;
      }

      leaf_ssq += __shfl_down_sync(0xFFFFFFFFu, leaf_ssq, 2, 4);
      leaf_ssq += __shfl_down_sync(0xFFFFFFFFu, leaf_ssq, 1, 4);
      leaf_amax = fmaxf(leaf_amax, __shfl_down_sync(0xFFFFFFFFu, leaf_amax, 2, 4));
      leaf_amax = fmaxf(leaf_amax, __shfl_down_sync(0xFFFFFFFFu, leaf_amax, 1, 4));
      if (active && lane4 == 0u) {
        sLeafSsq[lrow][lir] = leaf_ssq;
        sLeafAmax[lrow][lir] = leaf_amax;
      }
      c_cv_lo[ci] = cv_lo;
      c_cv_hi[ci] = cv_hi;
    }
  }

  // Single barrier separating code prequant+hash from row-stat flush & scale-leaf hashing!
  __syncthreads();

  if (tid < RTILE) {
    const int grow = row_base + tid;
    if (grow < rows) {
      float ssq = sLeafSsq[tid][0] + sLeafSsq[tid][1] + sLeafSsq[tid][2] + sLeafSsq[tid][3] + sLeafSsq[tid][4];
      float rmax = fmaxf(fmaxf(fmaxf(sLeafAmax[tid][0], sLeafAmax[tid][1]),
                               fmaxf(sLeafAmax[tid][2], sLeafAmax[tid][3])),
                         sLeafAmax[tid][4]);
      sumsq_out[grow] = ssq;
      amax_out[grow] = rmax;
    }
  }
  if (!self_close) ops_pdl_launch_dependents();

  // Hash all 20 scale leaves in 1 single Quad wave (Warps 0..2, 20 quads)!
  uint32_t s_cv_lo = 0u, s_cv_hi = 0u;
  int my_s_local = -1;
  bool my_s_act = false;
  if ((wid << 3) < S_LEAVES) {
    my_s_local = qid;
    const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
    my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
    hash_scale_leaf_smem_quad_reg<1024>(
        sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
        key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
  }
  __syncthreads();

  // sScales_u32 (20,480 B) is now 100% dead -> alias as sCvs[128][9] (4,608 B)!
  uint32_t (*sCvs)[9] = reinterpret_cast<uint32_t (*)[9]>(sScales_u32);
#pragma unroll
  for (int ci = 0; ci < 3; ++ci) {
    const int c_local = ci * 32 + qid;
    const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
    if (c_local < C_LEAVES && g_leaf < total_c_leaves) {
      sCvs[c_local][lane4] = c_cv_lo[ci];
      sCvs[c_local][lane4 + 4u] = c_cv_hi[ci];
    }
  }
  __syncthreads();

  const size_t c_base = (size_t)blockIdx.x * (size_t)C_LEAVES;
  const int valid_c = (c_base < total_c_leaves)
                          ? (int)((total_c_leaves - c_base < (size_t)C_LEAVES) ? (total_c_leaves - c_base)
                                                                               : (size_t)C_LEAVES)
                          : 0;
  merkle_reduce_smem_subtrees_cta<NSUB_C, SUB_C>(sCvs, sKey, valid_c, (la_red == 1ull), out_c_cvs);
  __syncthreads();

  if (my_s_act) {
    sCvs[my_s_local][lane4] = s_cv_lo;
    sCvs[my_s_local][lane4 + 4u] = s_cv_hi;
  }
  __syncthreads();

  const size_t s_base = (size_t)blockIdx.x * (size_t)S_LEAVES;
  const int valid_s = (s_base < total_s_leaves)
                          ? (int)((total_s_leaves - s_base < (size_t)S_LEAVES) ? (total_s_leaves - s_base)
                                                                               : (size_t)S_LEAVES)
                          : 0;
  merkle_reduce_smem_subtrees_cta<NSUB_S, SUB_S>(sCvs, sKey, valid_s, (lb_red == 1ull), out_s_cvs);

  if (self_close) {
    __syncthreads();
    if (tid == 0) {
      uint32_t old = ptx_atom_add_acq_rel_u32(reinterpret_cast<uint32_t*>(d_merkle_cnt), 1u);
      uint32_t last = (old + 1u == gridDim.x) ? 1u : 0u;
      sIsLast = last;
      if (last) {
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(d_merkle_cnt) : "memory");
      }
    }
    __syncthreads();
    if (!sIsLast) return;

    if (dual_close) {
      merkle_close_2trees_cta(out_c_cvs, (int)la_red, root_codes_out,
                              out_s_cvs, (int)lb_red, root_scales_out, sKey, sCvs);
      ops_pdl_launch_dependents();
      if (a_keys_out != nullptr && tid < 32) {
        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKey[i];
          rc[i] = sCvs[0][i];
          rs[i] = sCvs[64][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
      }
    } else {
      merkle_close_1tree_cta(out_c_cvs, (int)la_red, sKey, sCvs, root_codes_out);
      if (tid < 8) sRootC[tid] = sCvs[0][tid];
      __syncthreads();
      merkle_close_1tree_cta(out_s_cvs, (int)lb_red, sKey, sCvs, root_scales_out);
      ops_pdl_launch_dependents();
      if (a_keys_out != nullptr && tid < 32) {
        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKey[i];
          rc[i] = sRootC[i];
          rs[i] = sCvs[0][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
      }
    }
  }
}

// Dedicated 5-warp (160-thread, 80-duo) 1-pass zero-materialization prequant+Merkle kernel for K=5120, RTILE=16:
//   - NCHUNKS=4 (256B chunks -> HALF the __syncthreads() barriers vs 128-thread NCHUNKS=8!)
//   - 80 duos = 100.0% 1-to-1 utilization on C_LEAVES=80 (C_D_ITERS=1, zero Pass-2 tail!)
//   - SMEM = 80*256B + 20*1024B = 40,960 B (~40.1 KB -> fits 2 CTAs/SM = 10 warps/SM on GB10!)
//   - Self-closed (la_red = 960 <= 1024 at M=3072, shares __noinline__ merkle_close_1tree_cta!)
__global__ __launch_bounds__(160, 2)
void k_prequant_row_fp8_merkle_5120_1pass(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out,
    const uint32_t* __restrict__ key8,
    uint32_t* __restrict__ out_c_cvs, size_t total_c_leaves,
    uint32_t* __restrict__ out_s_cvs, size_t total_s_leaves,
    int rows,
    int32_t* __restrict__ d_merkle_cnt,
    uint32_t* __restrict__ root_codes_out, uint32_t* __restrict__ root_scales_out,
    const uint32_t* __restrict__ seed_b8, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* __restrict__ a_keys_out) {
  constexpr int RTILE = 16;
  constexpr int K = 5120;
  constexpr int LEAVES_PER_ROW = K / 1024;            // 5
  constexpr int C_LEAVES = RTILE * LEAVES_PER_ROW;    // 80
  constexpr int S_LEAVES = (RTILE * (K / 4)) / 1024;  // 20
  constexpr int SUB_C = C_LEAVES & -C_LEAVES;         // 16
  constexpr int NSUB_C = C_LEAVES / SUB_C;            // 5
  constexpr int SUB_S = S_LEAVES & -S_LEAVES;         // 4
  constexpr int NSUB_S = S_LEAVES / SUB_S;            // 5
  constexpr int K32 = K >> 5;                         // 160
  constexpr int NCHUNKS = 4;
  constexpr int CHUNK_U4 = 16;   // 256B = 4 BLAKE3 blocks
  constexpr int CHUNK_BLKS = 4;
  constexpr int H_ITERS = 2;

  __shared__ alignas(16) uint4 sCodes_u4[C_LEAVES * CHUNK_U4];  // 20,480 B
  __shared__ alignas(16) uint32_t sScales_u32[S_LEAVES * 256];  // 20,480 B
  __shared__ uint32_t sKey[8];
  __shared__ uint32_t sRootC[8];
  __shared__ uint32_t sIsLast;

  const int tid = threadIdx.x;  // 0..159
  const int wid = tid >> 5;     // 0..4
  const int duo_id = tid >> 1;  // 0..79 (1-to-1 with C_LEAVES=80!)
  const uint32_t lane2 = uint32_t(tid) & 1u;
  const int row_base = blockIdx.x * RTILE;
  if (tid < 8) sKey[tid] = __ldg(key8 + tid);
  if (row_base + RTILE > rows) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    uint4* s4 = reinterpret_cast<uint4*>(sScales_u32);
    for (int i = tid; i < S_LEAVES * 64; i += 160) s4[i] = z4;
  }
  __syncthreads();
  ops_pdl_wait();

  const bool single_c = (total_c_leaves == 1ull);
  const uint32_t rot12 = b3_opaque_rot12();
  const uint32_t dkey0 = sKey[lane2 * 2u + 0u];
  const uint32_t dkey1 = sKey[lane2 * 2u + 1u];
  const uint32_t dkey2 = sKey[lane2 * 2u + 4u];
  const uint32_t dkey3 = sKey[lane2 * 2u + 5u];

  uint32_t c_d0 = dkey0, c_d1 = dkey1, c_d2 = dkey2, c_d3 = dkey3;
  float r_ssq = 0.0f;
  float r_amax = 0.0f;

  const int lrow = tid >> 3;  // 0..15 for tid < 128 (8 lanes/row = 128B full L2 line!)
  const int lane8 = tid & 7;  // 0..7

  uint32_t s_d0 = 0u, s_d1 = 0u, s_d2 = 0u, s_d3 = 0u;
  int my_s_local = -1;
  bool my_s_act = false;

  const size_t la_red = (total_c_leaves + (size_t)SUB_C - 1ull) / (size_t)SUB_C;
  const size_t lb_red = (total_s_leaves + (size_t)SUB_S - 1ull) / (size_t)SUB_S;
  const bool self_close = (d_merkle_cnt != nullptr && la_red <= 2048ull && lb_red <= 2048ull);

  const size_t d_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)duo_id;
  const bool c_act = (d_c_leaf < total_c_leaves);
  const int safe_local = c_act ? duo_id : 0;
  const uint4* c_src_u4 = sCodes_u4 + safe_local * CHUNK_U4;
  const int c_swiz = safe_local & 7;

#pragma unroll 1
  for (int ch = 0; ch < NCHUNKS; ++ch) {
    if (tid < 128) {
      const int grow = row_base + lrow;
      if (grow < rows) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)grow * K);
        const uint8_t* sc_row = ue8m0_row + (size_t)grow * K32;
#pragma unroll
        for (int lir = 0; lir < LEAVES_PER_ROW; ++lir) {
          const int c_leaf = lrow * LEAVES_PER_ROW + lir;
          const int swiz = c_leaf & 7;
#pragma unroll
          for (int h_i = 0; h_i < H_ITERS; ++h_i) {
            const int q = h_i * 8 + lane8;
            const int u4_idx = lir * 64 + ch * CHUNK_U4 + q;
            uint4 raw = __ldg(x_row4 + u4_idx);
            uint8_t s_byte = __ldg(sc_row + (u4_idx >> 1));
            float a_scale = __uint_as_float(uint32_t(s_byte) << 23);

            uint16_t sc_h0, sc_h1;
            uint4 packed_u4;
            prequant_block16_u4(raw, a_scale, sc_h0, sc_h1, packed_u4, r_ssq, r_amax);

            const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
            const int flat_s = lrow * (K >> 4) + u4_idx;
            const int s_leaf = flat_s >> 8;
            const int s_in = flat_s & 255;
            const int s_swiz = (((s_in >> 2) ^ (s_leaf & 7)) << 2) | (s_in & 3);
            sScales_u32[s_leaf * 256 + s_swiz] = sc_pair;
            sCodes_u4[c_leaf * CHUNK_U4 + (q ^ swiz)] = packed_u4;
          }
        }
      }
      if (ch == NCHUNKS - 1) {
        float ssq = r_ssq;
        float rmax = r_amax;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off, 8);
          rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off, 8));
        }
        if (lane8 == 0 && grow < rows) {
          sumsq_out[grow] = ssq;
          amax_out[grow] = rmax;
        }
      }
    }
    __syncthreads();
    if (ch == NCHUNKS - 1 && !self_close) ops_pdl_launch_dependents();

    // All 5 warps (80 duos = 100% active!) hash all 80 code leaves in 1 single pass!
#pragma unroll
    for (int b = 0; b < CHUNK_BLKS; ++b) {
      const int qbase = b << 2;
      uint4 v0 = c_src_u4[(qbase + 0) ^ c_swiz];
      uint4 v1 = c_src_u4[(qbase + 1) ^ c_swiz];
      uint4 v2 = c_src_u4[(qbase + 2) ^ c_swiz];
      uint4 v3 = c_src_u4[(qbase + 3) ^ c_swiz];
      uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                        v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
      const int blk = ch * CHUNK_BLKS + b;
      uint32_t flags = B3F_KEYED_HASH;
      if (blk == 0) flags |= B3F_CHUNK_START;
      if (blk == 15) {
        flags |= B3F_CHUNK_END;
        if (single_c) flags |= B3F_ROOT;
      }
      blake3_compress_duo_r12(c_d0, c_d1, c_d2, c_d3, m,
                              uint32_t(d_c_leaf), uint32_t(d_c_leaf >> 32), 64u, flags, rot12,
                              c_d0, c_d1, c_d2, c_d3);
    }

    // Final chunk: hash all 20 scale leaves from sScales_u32 in 1 single 20-duo pass (warps 0..1)!
    if (ch == NCHUNKS - 1 && wid < 2) {
      my_s_local = duo_id;
      const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
      my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
      hash_scale_leaf_smem_duo_reg<1024>(
          sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
          dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
    }
    __syncthreads();
  }

  // sCodes_u4 is now 100% dead -> alias as sCvs[128][9] for aligned subtree reduction + self-close!
  uint32_t (*sCvs)[9] = reinterpret_cast<uint32_t (*)[9]>(sCodes_u4);

  if (c_act) {
    sCvs[duo_id][lane2 * 2u + 0u] = c_d0;
    sCvs[duo_id][lane2 * 2u + 1u] = c_d1;
    sCvs[duo_id][lane2 * 2u + 4u] = c_d2;
    sCvs[duo_id][lane2 * 2u + 5u] = c_d3;
  }
  __syncthreads();

  const size_t c_base = (size_t)blockIdx.x * (size_t)C_LEAVES;
  const int valid_c = (c_base < total_c_leaves)
                          ? (int)((total_c_leaves - c_base < (size_t)C_LEAVES) ? (total_c_leaves - c_base)
                                                                               : (size_t)C_LEAVES)
                          : 0;
  merkle_reduce_smem_subtrees_cta<NSUB_C, SUB_C>(
      sCvs, sKey, valid_c, (la_red == 1ull), out_c_cvs);
  __syncthreads();

  if (my_s_act) {
    sCvs[my_s_local][lane2 * 2u + 0u] = s_d0;
    sCvs[my_s_local][lane2 * 2u + 1u] = s_d1;
    sCvs[my_s_local][lane2 * 2u + 4u] = s_d2;
    sCvs[my_s_local][lane2 * 2u + 5u] = s_d3;
  }
  __syncthreads();

  const size_t s_base = (size_t)blockIdx.x * (size_t)S_LEAVES;
  const int valid_s = (s_base < total_s_leaves)
                          ? (int)((total_s_leaves - s_base < (size_t)S_LEAVES) ? (total_s_leaves - s_base)
                                                                               : (size_t)S_LEAVES)
                          : 0;
  merkle_reduce_smem_subtrees_cta<NSUB_S, SUB_S>(
      sCvs, sKey, valid_s, (lb_red == 1ull), out_s_cvs);

  if (self_close) {
    __syncthreads();
    if (tid == 0) {
      uint32_t old = ptx_atom_add_acq_rel_u32(reinterpret_cast<uint32_t*>(d_merkle_cnt), 1u);
      uint32_t last = (old + 1u == gridDim.x) ? 1u : 0u;
      sIsLast = last;
      if (last) {
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(d_merkle_cnt) : "memory");
      }
    }
    __syncthreads();
    if (!sIsLast) return;

    merkle_close_1tree_cta(out_c_cvs, (int)la_red, sKey, sCvs, root_codes_out);
    if (tid < 8) sRootC[tid] = sCvs[0][tid];
    __syncthreads();
    merkle_close_1tree_cta(out_s_cvs, (int)lb_red, sKey, sCvs, root_scales_out);
    ops_pdl_launch_dependents();
    if (a_keys_out != nullptr && tid < 32) {
      uint32_t key[8], rc[8], rs[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        key[i] = sKey[i];
        rc[i] = sRootC[i];
        rs[i] = sCvs[0][i];
      }
      finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
    }
  }
}

// Non-streaming fused prequant + dual Merkle leaves for any Cert-V4 LEAF_BYTES in {128, 256, 512, 1024}
// + Duo/Quad/Scalar BLAKE3 + in-CTA aligned subtree reduction + optional self-resetting last-CTA closer (<= 1024)!
// B3_MODE: 0 = scalar, 1 = quad, 2 = duo (1 single pass for <32,1280> = 40+10=50 leaves!)
// WRITE_CODES: true = materialize codes+scales to DRAM; false = zero-DRAM-materialization (sScales in SMEM)!
template <int RTILE, int K, int LEAF_BYTES = 1024, int B3_MODE = 2, bool WRITE_CODES = true>
__global__ __launch_bounds__(128,
    (((WRITE_CODES ? ((RTILE * K >= 4608 ? RTILE * K : 4608) + 64)
                   : ((RTILE * K >= 4608 ? RTILE * K : 4608) + (RTILE * (K / 4)) + 64)) <= 24576)
         ? 4
         : (((WRITE_CODES ? ((RTILE * K >= 4608 ? RTILE * K : 4608) + 64)
                          : ((RTILE * K >= 4608 ? RTILE * K : 4608) + (RTILE * (K / 4)) + 64)) <= 33792)
                ? 3
                : 2)))
void k_prequant_row_fp8_merkle_leaves(
    const uint8_t* __restrict__ row_fp8, const uint8_t* __restrict__ ue8m0_row,
    int8_t* __restrict__ codes, uint16_t* __restrict__ scales,
    float* __restrict__ sumsq_out, float* __restrict__ amax_out,
    const uint32_t* __restrict__ key8,
    uint32_t* __restrict__ out_c_cvs, size_t total_c_leaves,
    uint32_t* __restrict__ out_s_cvs, size_t total_s_leaves,
    int rows,
    int32_t* __restrict__ d_merkle_cnt,
    uint32_t* __restrict__ root_codes_out, uint32_t* __restrict__ root_scales_out,
    const uint32_t* __restrict__ seed_b8, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* __restrict__ a_keys_out, bool dual_close = true,
    size_t slice_stride_rows = 0) {
  static_assert(RTILE >= 1 && (RTILE == 1 || RTILE == 2 || (RTILE % 4) == 0),
                "RTILE must be 1, 2, or multiple of 4");
  static_assert((K % 256) == 0, "K must be multiple of 256 (16 uint4s)");
  static_assert((RTILE * K) % LEAF_BYTES == 0, "RTILE*K must be multiple of LEAF_BYTES");
  static_assert((RTILE * (K / 4)) % LEAF_BYTES == 0, "RTILE*(K/4) must be multiple of LEAF_BYTES");
  constexpr int NBLOCKS16 = K >> 4;
  constexpr int K32 = K >> 5;
  constexpr int LEAF_U4 = LEAF_BYTES >> 4;
  constexpr int LEAF_U4_SHIFT = (LEAF_BYTES == 128) ? 3 : (LEAF_BYTES == 256) ? 4 : (LEAF_BYTES == 512) ? 5 : 6;
  constexpr int LEAF_U32 = LEAF_BYTES >> 2;
  constexpr int LEAF_U32_SHIFT = LEAF_U4_SHIFT + 2;
  constexpr int LEAF_NBLKS = LEAF_BYTES >> 6;
  constexpr int C_LEAVES = (RTILE * K) / LEAF_BYTES;
  constexpr int S_LEAVES = (RTILE * (K / 4)) / LEAF_BYTES;
  constexpr int SUB_C = C_LEAVES & -C_LEAVES;
  constexpr int NSUB_C = C_LEAVES / SUB_C;
  constexpr int SUB_S = S_LEAVES & -S_LEAVES;
  constexpr int NSUB_S = S_LEAVES / SUB_S;
  static_assert(C_LEAVES <= 64, "C_LEAVES must fit in <= 64");
  static_assert(S_LEAVES <= 32, "S_LEAVES must fit in <= 32");
  constexpr int SCODES_U4 = (C_LEAVES * LEAF_U4 >= 288) ? (C_LEAVES * LEAF_U4) : 288;  // >= 4608 B for sCvs[128][9]
  static_assert(WRITE_CODES || (SCODES_U4 * 16 + S_LEAVES * LEAF_BYTES <= 45056),
                "sCodes+sScales must fit in 48KB static SMEM");

  __shared__ alignas(16) uint4 sCodes_u4[SCODES_U4];
  __shared__ alignas(16) uint32_t sScales_u32[WRITE_CODES ? 1 : (S_LEAVES * LEAF_U32)];
  __shared__ uint32_t sKey[8];
  __shared__ uint32_t sRootC[8];
  __shared__ uint32_t sIsLast;

  const int tid = threadIdx.x;  // 0..127
  if (tid < 8) sKey[tid] = __ldg(key8 + tid);

  const int row_base = blockIdx.x * RTILE;
  if (row_base + RTILE > rows) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < C_LEAVES * LEAF_U4; i += 128) sCodes_u4[i] = z4;
    if constexpr (!WRITE_CODES) {
      uint4* s4 = reinterpret_cast<uint4*>(sScales_u32);
      for (int i = tid; i < S_LEAVES * LEAF_U4; i += 128) s4[i] = z4;
    }
    __syncthreads();
  }
  ops_pdl_wait();

  constexpr int ROWS_CONC = (RTILE < 8) ? RTILE : 8;
  constexpr int LANES_PER_ROW = (RTILE <= 4) ? 32 : 16;  // 32 (RTILE<=4) or 16 (RTILE>=8)
  const int lrow_base = tid / LANES_PER_ROW;
  const int lane_r = tid & (LANES_PER_ROW - 1);

  if (lrow_base < ROWS_CONC) {
#pragma unroll
    for (int rs = 0; rs < RTILE / ROWS_CONC; ++rs) {
      const int lrow = rs * ROWS_CONC + lrow_base;
      const int grow = row_base + lrow;
      float ssq = 0.0f;
      float rmax = 0.0f;
      if (grow < rows) {
        const bool strided = (slice_stride_rows > 0ull);
        const size_t slice_stride_q = slice_stride_rows * 2048ull;
        const size_t slice_stride_s = slice_stride_rows * 64ull;
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)grow * (strided ? 2048ull : (size_t)K));
        const uint8_t* sc_row = ue8m0_row + (size_t)grow * (strided ? 64ull : (size_t)K32);
        uint4* gc_row4 = WRITE_CODES ? reinterpret_cast<uint4*>(codes + (size_t)grow * K) : nullptr;
        uint32_t* gs_row2 = WRITE_CODES ? reinterpret_cast<uint32_t*>(scales + (size_t)grow * (K >> 3)) : nullptr;

        const uint64_t l2_pol = WRITE_CODES ? 0ull : l2_policy_evict_last();
        for (int u4_idx = lane_r; u4_idx < NBLOCKS16; u4_idx += LANES_PER_ROW) {
          uint4 raw;
          uint8_t s_byte;
          if (strided) {
            const int s_idx = u4_idx >> 7;
            const int u4_loc = u4_idx & 127;
            const uint4* xs4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(x_row4) + (size_t)s_idx * slice_stride_q);
            raw = WRITE_CODES ? __ldg(xs4 + u4_loc) : ldg_l2_evict_last_u4(xs4 + u4_loc, l2_pol);
            s_byte = __ldg(sc_row + (size_t)s_idx * slice_stride_s + (u4_loc >> 1));
          } else {
            raw = WRITE_CODES ? __ldg(x_row4 + u4_idx) : ldg_l2_evict_last_u4(x_row4 + u4_idx, l2_pol);
            s_byte = __ldg(sc_row + (u4_idx >> 1));
          }

          uint16_t sc_h0, sc_h1;
          uint4 packed_u4;
          prequant_block16_u4_ue(raw, s_byte, sc_h0, sc_h1, packed_u4, ssq, rmax);

          const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
          const int u4_global = lrow * NBLOCKS16 + u4_idx;
          if constexpr (WRITE_CODES) {
            gc_row4[u4_idx] = packed_u4;
            gs_row2[u4_idx] = sc_pair;
          } else {
            const int s_leaf = u4_global >> LEAF_U32_SHIFT;
            const int s_in = u4_global & (LEAF_U32 - 1);
            const int s_swiz = (((s_in >> 2) ^ (s_leaf & 7)) << 2) | (s_in & 3);
            sScales_u32[s_leaf * LEAF_U32 + s_swiz] = sc_pair;
          }

          const int c_leaf = u4_global >> LEAF_U4_SHIFT;
          const int c_in = u4_global & (LEAF_U4 - 1);
          const int cq = c_in ^ (c_leaf & 7);
          sCodes_u4[c_leaf * LEAF_U4 + cq] = packed_u4;
        }
      }

#pragma unroll
      for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
        ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off, LANES_PER_ROW);
        rmax = fmaxf(rmax, __shfl_down_sync(0xFFFFFFFFu, rmax, off, LANES_PER_ROW));
      }
      if (lane_r == 0 && grow < rows) {
        sumsq_out[grow] = ssq;
        amax_out[grow] = rmax;
      }
    }
  }

  if constexpr (WRITE_CODES) __threadfence_block();
  __syncthreads();

  const size_t la_red = (total_c_leaves + (size_t)SUB_C - 1ull) / (size_t)SUB_C;
  const size_t lb_red = (total_s_leaves + (size_t)SUB_S - 1ull) / (size_t)SUB_S;
  const bool self_close = (d_merkle_cnt != nullptr && la_red <= 2048ull && lb_red <= 2048ull);
  if (!self_close) ops_pdl_launch_dependents();

  const int wid = tid >> 5;
  const int qid = tid >> 2;
  const int duo_id = tid >> 1;
  const uint32_t lane4 = uint32_t(tid) & 3u;
  const uint32_t lane2 = uint32_t(tid) & 1u;
  const uint32_t rot12 = b3_opaque_rot12();
  const bool single_c = (total_c_leaves == 1ull);
  const size_t bytes_s = (size_t)rows * (size_t)(K >> 2);

  uint32_t (*sCvs)[9] = reinterpret_cast<uint32_t (*)[9]>(sCodes_u4);

  if constexpr (B3_MODE == 2) {
    const uint32_t dkey0 = sKey[lane2 * 2u + 0u];
    const uint32_t dkey1 = sKey[lane2 * 2u + 1u];
    const uint32_t dkey2 = sKey[lane2 * 2u + 4u];
    const uint32_t dkey3 = sKey[lane2 * 2u + 5u];

    constexpr int C_WARPS_DUO = (C_LEAVES + 15) / 16;
    constexpr bool DUO_PAR_SCALES = ((4 - C_WARPS_DUO) * 16 >= S_LEAVES);

    uint32_t c_d0 = 0u, c_d1 = 0u, c_d2 = 0u, c_d3 = 0u;
    int my_c_local = -1;
    bool my_c_act = false;
    uint32_t s_d0 = 0u, s_d1 = 0u, s_d2 = 0u, s_d3 = 0u;
    int my_s_local = -1;
    bool my_s_act = false;

    if (wid < C_WARPS_DUO) {
      my_c_local = duo_id;
      const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)my_c_local;
      my_c_act = (my_c_local < C_LEAVES) && (g_leaf < total_c_leaves);
      const int safe_local = my_c_act ? my_c_local : 0;
      const uint4* src_u4 = sCodes_u4 + safe_local * LEAF_U4;
      const int swiz = safe_local & 7;
      c_d0 = dkey0; c_d1 = dkey1; c_d2 = dkey2; c_d3 = dkey3;
#pragma unroll 1
      for (int blk = 0; blk < LEAF_NBLKS; ++blk) {
        const int qbase = blk << 2;
        uint4 v0 = src_u4[(qbase + 0) ^ swiz];
        uint4 v1 = src_u4[(qbase + 1) ^ swiz];
        uint4 v2 = src_u4[(qbase + 2) ^ swiz];
        uint4 v3 = src_u4[(qbase + 3) ^ swiz];
        uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                          v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        uint32_t flags = B3F_KEYED_HASH;
        if (blk == 0) flags |= B3F_CHUNK_START;
        if (blk == LEAF_NBLKS - 1) {
          flags |= B3F_CHUNK_END;
          if (single_c) flags |= B3F_ROOT;
        }
        blake3_compress_duo_r12(c_d0, c_d1, c_d2, c_d3, m,
                                uint32_t(g_leaf), uint32_t(g_leaf >> 32), 64u, flags, rot12,
                                c_d0, c_d1, c_d2, c_d3);
      }
    } else if constexpr (DUO_PAR_SCALES) {
      const int s_wid = wid - C_WARPS_DUO;
      if ((s_wid << 4) < S_LEAVES) {
        my_s_local = (s_wid << 4) + (duo_id & 15);
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
        my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
        if constexpr (WRITE_CODES) {
          hash_scale_leaf_coherent_duo_reg<LEAF_BYTES>(
              scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act,
              dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
        } else {
          hash_scale_leaf_smem_duo_reg<LEAF_BYTES>(
              sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
              dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
        }
      }
    }
    if constexpr (!DUO_PAR_SCALES) {
      if ((wid << 4) < S_LEAVES) {
        my_s_local = duo_id;
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
        my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
        if constexpr (WRITE_CODES) {
          hash_scale_leaf_coherent_duo_reg<LEAF_BYTES>(
              scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act,
              dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
        } else {
          hash_scale_leaf_smem_duo_reg<LEAF_BYTES>(
              sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act,
              dkey0, dkey1, dkey2, dkey3, rot12, s_d0, s_d1, s_d2, s_d3);
        }
      }
    }
    __syncthreads();
    if (my_c_act) {
      sCvs[my_c_local][lane2 * 2u + 0u] = c_d0;
      sCvs[my_c_local][lane2 * 2u + 1u] = c_d1;
      sCvs[my_c_local][lane2 * 2u + 4u] = c_d2;
      sCvs[my_c_local][lane2 * 2u + 5u] = c_d3;
    }
    __syncthreads();
    const size_t c_base = (size_t)blockIdx.x * (size_t)C_LEAVES;
    const int valid_c = (c_base < total_c_leaves)
                            ? (int)((total_c_leaves - c_base < (size_t)C_LEAVES) ? (total_c_leaves - c_base)
                                                                                 : (size_t)C_LEAVES)
                            : 0;
    merkle_reduce_smem_subtrees_cta<NSUB_C, SUB_C>(sCvs, sKey, valid_c, (la_red == 1ull), out_c_cvs);
    __syncthreads();
    if (my_s_act) {
      sCvs[my_s_local][lane2 * 2u + 0u] = s_d0;
      sCvs[my_s_local][lane2 * 2u + 1u] = s_d1;
      sCvs[my_s_local][lane2 * 2u + 4u] = s_d2;
      sCvs[my_s_local][lane2 * 2u + 5u] = s_d3;
    }
    __syncthreads();
    const size_t s_base = (size_t)blockIdx.x * (size_t)S_LEAVES;
    const int valid_s = (s_base < total_s_leaves)
                            ? (int)((total_s_leaves - s_base < (size_t)S_LEAVES) ? (total_s_leaves - s_base)
                                                                                 : (size_t)S_LEAVES)
                            : 0;
    merkle_reduce_smem_subtrees_cta<NSUB_S, SUB_S>(sCvs, sKey, valid_s, (lb_red == 1ull), out_s_cvs);
  } else if constexpr (B3_MODE == 1) {
    const uint32_t key_lo = sKey[lane4];
    const uint32_t key_hi = sKey[lane4 + 4u];
    constexpr int C_Q_ITERS = (C_LEAVES + 31) / 32;
    uint32_t c_cv_lo[C_Q_ITERS], c_cv_hi[C_Q_ITERS];
    uint32_t s_cv_lo = 0u, s_cv_hi = 0u;
    int my_s_local = -1;
    bool my_s_act = false;

    auto hash_code_leaf_quad = [&](int c_local, uint32_t& out_lo, uint32_t& out_hi) {
      const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
      const bool active = (c_local < C_LEAVES) && (g_leaf < total_c_leaves);
      const int safe_local = active ? c_local : 0;
      const uint4* src_u4 = sCodes_u4 + safe_local * LEAF_U4;
      const int swiz = safe_local & 7;
      uint32_t cv_lo = key_lo;
      uint32_t cv_hi = key_hi;
#pragma unroll 1
      for (int blk = 0; blk < LEAF_NBLKS; ++blk) {
        const int qbase = blk << 2;
        uint4 v0 = src_u4[(qbase + 0) ^ swiz];
        uint4 v1 = src_u4[(qbase + 1) ^ swiz];
        uint4 v2 = src_u4[(qbase + 2) ^ swiz];
        uint4 v3 = src_u4[(qbase + 3) ^ swiz];
        uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                          v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        uint32_t flags = B3F_KEYED_HASH;
        if (blk == 0) flags |= B3F_CHUNK_START;
        if (blk == LEAF_NBLKS - 1) {
          flags |= B3F_CHUNK_END;
          if (single_c) flags |= B3F_ROOT;
        }
        blake3_compress_quad_r12(cv_lo, cv_hi, m, (uint64_t)g_leaf, 64u, flags, rot12, cv_lo, cv_hi);
      }
      out_lo = cv_lo;
      out_hi = cv_hi;
    };

    constexpr int C_LAST_BASE = ((C_LEAVES - 1) / 32) * 32;
    constexpr int C_LAST_WARPS = ((C_LEAVES - C_LAST_BASE) + 7) / 8;
    constexpr bool PARALLEL_SCALES = ((4 - C_LAST_WARPS) * 8 >= S_LEAVES);

#pragma unroll
    for (int ci = 0; ci < C_Q_ITERS - 1; ++ci) {
      hash_code_leaf_quad(ci * 32 + qid, c_cv_lo[ci], c_cv_hi[ci]);
    }
    if (wid < C_LAST_WARPS) {
      hash_code_leaf_quad(C_LAST_BASE + qid, c_cv_lo[C_Q_ITERS - 1], c_cv_hi[C_Q_ITERS - 1]);
    } else if constexpr (PARALLEL_SCALES) {
      const int s_wid = wid - C_LAST_WARPS;
      if ((s_wid << 3) < S_LEAVES) {
        my_s_local = (s_wid << 3) + (qid & 7);
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
        my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
        if constexpr (WRITE_CODES) {
          hash_scale_leaf_coherent_quad_reg<LEAF_BYTES>(
              scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act, key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
        } else {
          hash_scale_leaf_smem_quad_reg<LEAF_BYTES>(
              sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act, key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
        }
      }
    }
    if constexpr (!PARALLEL_SCALES) {
      if ((wid << 3) < S_LEAVES) {
        my_s_local = qid;
        const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
        my_s_act = (my_s_local < S_LEAVES) && (g_s_leaf < total_s_leaves);
        if constexpr (WRITE_CODES) {
          hash_scale_leaf_coherent_quad_reg<LEAF_BYTES>(
              scales, bytes_s, g_s_leaf, total_s_leaves, my_s_act, key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
        } else {
          hash_scale_leaf_smem_quad_reg<LEAF_BYTES>(
              sScales_u32, my_s_local, g_s_leaf, total_s_leaves, my_s_act, key_lo, key_hi, rot12, s_cv_lo, s_cv_hi);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int ci = 0; ci < C_Q_ITERS; ++ci) {
      const int c_local = ci * 32 + qid;
      const size_t g_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)c_local;
      if (c_local < C_LEAVES && g_leaf < total_c_leaves) {
        sCvs[c_local][lane4] = c_cv_lo[ci];
        sCvs[c_local][lane4 + 4u] = c_cv_hi[ci];
      }
    }
    __syncthreads();
    const size_t c_base = (size_t)blockIdx.x * (size_t)C_LEAVES;
    const int valid_c = (c_base < total_c_leaves)
                            ? (int)((total_c_leaves - c_base < (size_t)C_LEAVES) ? (total_c_leaves - c_base)
                                                                                 : (size_t)C_LEAVES)
                            : 0;
    merkle_reduce_smem_subtrees_cta<NSUB_C, SUB_C>(sCvs, sKey, valid_c, (la_red == 1ull), out_c_cvs);
    __syncthreads();
    if (my_s_act) {
      sCvs[my_s_local][lane4] = s_cv_lo;
      sCvs[my_s_local][lane4 + 4u] = s_cv_hi;
    }
    __syncthreads();
    const size_t s_base = (size_t)blockIdx.x * (size_t)S_LEAVES;
    const int valid_s = (s_base < total_s_leaves)
                            ? (int)((total_s_leaves - s_base < (size_t)S_LEAVES) ? (total_s_leaves - s_base)
                                                                                 : (size_t)S_LEAVES)
                            : 0;
    merkle_reduce_smem_subtrees_cta<NSUB_S, SUB_S>(sCvs, sKey, valid_s, (lb_red == 1ull), out_s_cvs);
  } else {
    uint32_t c_cv[8];
    uint32_t s_cv_sc[8];
    const size_t g_c_leaf = (size_t)blockIdx.x * (size_t)C_LEAVES + (size_t)tid;
    const bool c_act = (tid < C_LEAVES) && (g_c_leaf < total_c_leaves);
    bool s_act = false;
    int my_s_local = -1;
    if (c_act) {
      const uint4* src_u4 = sCodes_u4 + tid * LEAF_U4;
      const int swiz = tid & 7;
#pragma unroll
      for (int i = 0; i < 8; ++i) c_cv[i] = sKey[i];
#pragma unroll 1
      for (int blk = 0; blk < LEAF_NBLKS; ++blk) {
        const int qbase = blk << 2;
        uint4 v0 = src_u4[(qbase + 0) ^ swiz];
        uint4 v1 = src_u4[(qbase + 1) ^ swiz];
        uint4 v2 = src_u4[(qbase + 2) ^ swiz];
        uint4 v3 = src_u4[(qbase + 3) ^ swiz];
        uint32_t m[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                          v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
        uint32_t flags = B3F_KEYED_HASH;
        if (blk == 0) flags |= B3F_CHUNK_START;
        if (blk == LEAF_NBLKS - 1) {
          flags |= B3F_CHUNK_END;
          if (single_c) flags |= B3F_ROOT;
        }
        blake3_compress(c_cv, m, (uint64_t)g_c_leaf, 64u, flags, c_cv);
      }
    } else if (tid >= 64 && tid < 64 + S_LEAVES) {
      my_s_local = tid - 64;
      const size_t g_s_leaf = (size_t)blockIdx.x * (size_t)S_LEAVES + (size_t)my_s_local;
      s_act = (g_s_leaf < total_s_leaves);
      if (s_act) {
        if constexpr (WRITE_CODES) {
          hash_scale_leaf_coherent_scalar_reg<LEAF_BYTES>(scales, bytes_s, g_s_leaf, total_s_leaves, sKey, s_cv_sc);
        } else {
          hash_scale_leaf_smem_scalar_reg<LEAF_BYTES>(sScales_u32, my_s_local, g_s_leaf, total_s_leaves, sKey, s_cv_sc);
        }
      }
    }
    __syncthreads();
    if (c_act) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sCvs[tid][i] = c_cv[i];
    }
    __syncthreads();
    const size_t c_base = (size_t)blockIdx.x * (size_t)C_LEAVES;
    const int valid_c = (c_base < total_c_leaves)
                            ? (int)((total_c_leaves - c_base < (size_t)C_LEAVES) ? (total_c_leaves - c_base)
                                                                                 : (size_t)C_LEAVES)
                            : 0;
    merkle_reduce_smem_subtrees_cta<NSUB_C, SUB_C>(sCvs, sKey, valid_c, (la_red == 1ull), out_c_cvs);
    __syncthreads();
    if (s_act) {
#pragma unroll
      for (int i = 0; i < 8; ++i) sCvs[my_s_local][i] = s_cv_sc[i];
    }
    __syncthreads();
    const size_t s_base = (size_t)blockIdx.x * (size_t)S_LEAVES;
    const int valid_s = (s_base < total_s_leaves)
                            ? (int)((total_s_leaves - s_base < (size_t)S_LEAVES) ? (total_s_leaves - s_base)
                                                                                 : (size_t)S_LEAVES)
                            : 0;
    merkle_reduce_smem_subtrees_cta<NSUB_S, SUB_S>(sCvs, sKey, valid_s, (lb_red == 1ull), out_s_cvs);
  }

  // Self-resetting last-CTA closer: collapses 3 launches -> 1 launch when CTA roots fit <= 2048!
  if (self_close) {
    __syncthreads();
    if (tid == 0) {
      uint32_t old = ptx_atom_add_acq_rel_u32(reinterpret_cast<uint32_t*>(d_merkle_cnt), 1u);
      uint32_t last = (old + 1u == gridDim.x) ? 1u : 0u;
      sIsLast = last;
      if (last) {
        asm volatile("st.relaxed.gpu.global.s32 [%0], 0;\n" :: "l"(d_merkle_cnt) : "memory");
      }
    }
    __syncthreads();
    if (!sIsLast) return;

    if (dual_close) {
      merkle_close_2trees_cta(out_c_cvs, (int)la_red, root_codes_out,
                              out_s_cvs, (int)lb_red, root_scales_out, sKey, sCvs);
      ops_pdl_launch_dependents();
      if (a_keys_out != nullptr && tid < 32) {
        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKey[i];
          rc[i] = sCvs[0][i];
          rs[i] = sCvs[64][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
      }
    } else {
      merkle_close_1tree_cta(out_c_cvs, (int)la_red, sKey, sCvs, root_codes_out);
      if (tid < 8) sRootC[tid] = sCvs[0][tid];
      __syncthreads();
      merkle_close_1tree_cta(out_s_cvs, (int)lb_red, sKey, sCvs, root_scales_out);
      ops_pdl_launch_dependents();
      if (a_keys_out != nullptr && tid < 32) {
        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKey[i];
          rc[i] = sRootC[i];
          rs[i] = sCvs[0][i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(rows), hash_id_a, h, a_keys_out);
      }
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

[[maybe_unused]] __device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t pair) {
  uint32_t f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f16x2) : "h"(pair));
  return f16x2;
}

[[maybe_unused]] __device__ __forceinline__ void mma_m16n8k16_f16(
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

struct alignas(16) NqStageSmem {
  uint8_t f[128][32];       // 4096 B
  uint8_t f_o[2][32][64];   // 4096 B
};  // 8192 B exact per BK=128 stage

__device__ __forceinline__ int8_t f32_to_i8_sym_rn(float v, float inv_s) {
  int q = __float2int_rn(v * inv_s);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint16_t f32x2_to_i8x2_rn(float v0, float v1, float inv_s) {
  const uint8_t b0 = static_cast<uint8_t>(f32_to_i8_sym_rn(v0, inv_s));
  const uint8_t b1 = static_cast<uint8_t>(f32_to_i8_sym_rn(v1, inv_s));
  return uint16_t(b0) | (uint16_t(b1) << 8);
}

template <int WARPS, bool FO_TILED_T, bool SIDE_B = false, bool SPLIT_K = false, bool FROM_FP8 = false, bool RESIDENT = false>
__global__ __launch_bounds__(WARPS * 32, RESIDENT ? ((WARPS == 1) ? 4 : 2) : ((WARPS == 4) ? 3 : 4))
void k_noisy_quant_tc_peel_a_bk128(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    const float* __restrict__ sumsq, const float* __restrict__ amax,
    const uint32_t* __restrict__ noise_key8, uint8_t side,
    const uint8_t* __restrict__ f_self,   // K x 32 FP8 E4M3
    const uint8_t* __restrict__ f_other,  // K x 32 or [K/64][32][64] FP8 E4M3
    uint8_t* __restrict__ prime_out,      // rows x K FP8 E4M3
    uint8_t* __restrict__ e_out,          // rows x 32 FP8 E4M3 (nullable)
    float* __restrict__ inv_alpha_out,    // rows (nullable)
    __nv_bfloat16* __restrict__ peel_out, // rows x 64 bf16 (or packed MXFP8 / INT8)
    int rows, int k,
    float* __restrict__ splitk_partials,  // [ksplit][rows][32] FP32 (nullable unless SPLIT_K)
    uint32_t* __restrict__ splitk_cnt,    // [blocks_m] uint32 (nullable unless SPLIT_K)
    const float* __restrict__ gram_g32,   // [32][32] FP32 G = F_B^T @ F_A (nullable unless SIDE_B)
    bool alloc_aprime,                    // true = L2-allocating STG.E.128 on A' (!SIDE_B)
    const uint8_t* __restrict__ row_fp8 = nullptr,
    const uint8_t* __restrict__ ue8m0_row = nullptr,
    int peel_mode = 0,
    size_t slice_stride_rows = 0) {
  static_assert(!(SIDE_B && SPLIT_K), "SIDE_B and SPLIT_K are mutually exclusive");
  static_assert(!(SIDE_B && FROM_FP8), "SIDE_B and FROM_FP8 are mutually exclusive");
  static_assert(!(SIDE_B && RESIDENT), "SIDE_B and RESIDENT are mutually exclusive");
  constexpr int NTHREADS = WARPS * 32;
  constexpr int BM = WARPS * 16;

  const int cta_row0 = blockIdx.x * BM;
  if (cta_row0 >= rows) return;

  const int tid = threadIdx.x;  // 0 .. NTHREADS-1
  const int wid = tid >> 5;     // 0 .. WARPS-1
  const int lane = tid & 31;    // 0 .. 31
  const int g = lane >> 2;      // 0 .. 7
  const int t = lane & 3;       // 0 .. 3

  __shared__ alignas(16) uint8_t sE[BM][32];
  __shared__ float sAlpha[BM];
  __shared__ float sBeta[BM];
  __shared__ uint32_t sStripState[BM];
  __shared__ uint32_t sIsLastSplit;
  __shared__ alignas(16) uint8_t sStages_stat_raw[RESIDENT ? 16 : (2 * sizeof(NqStageSmem))];
  extern __shared__ __align__(16) uint8_t sDyn[];
  NqStageSmem* sStages = reinterpret_cast<NqStageSmem*>(RESIDENT ? sDyn : sStages_stat_raw);

  const int n_k128 = k >> 7;
  const int nblocks = k >> 3;
  const int pid_k = SPLIT_K ? int(blockIdx.y) : 0;
  const int ksplit = SPLIT_K ? int(gridDim.y) : 1;
  const int kt_beg = SPLIT_K ? ((pid_k * n_k128) / ksplit) : 0;
  const int kt_end = SPLIT_K ? (((pid_k + 1) * n_k128) / ksplit) : n_k128;
  const bool is_k0_cta = (!SPLIT_K || pid_k == 0);
  const bool has_kt = (kt_beg < kt_end);
  const size_t k_beg_off = (size_t)kt_beg << 7;

  // Pair-interleaved F_self N-permutation (nq_perm_f_row) loaded on the fly via cp.async:
  // Atom 0 gives lane (g, t) cols {4t, 4t+1}, Atom 1 gives {4t+2, 4t+3} (4 contiguous cols/lane -> 0 coin shuffles!).
  auto load_f_stage = [&](int stage, int k0) {
#pragma unroll
    for (int idx = tid; idx < 256; idx += NTHREADS) {
      const int fr = idx >> 1;   // 0..127 (permuted slot in sStages[stage].f)
      const int fc16 = idx & 1;  // 0..1
      const int fc16_swiz = fc16 ^ ((fr >> 2) & 1);
      const int src_fr = nq_perm_f_row(fr);
      ops_cp_async16(ops_smem_u32(&sStages[stage].f[fr][fc16_swiz * 16]),
                     f_self + (size_t)(k0 + src_fr) * 32ull + fc16 * 16, true);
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
          ops_cp_async16(ops_smem_u32(&sStages[stage].f_o[kh][fo_p][fo_c16_swiz * 16]),
                         f_other + (kt_base + (size_t)kh) * 2048ull + (size_t)fo_p * 64ull + fo_c16 * 16, true);
        }
      }
    }
    ops_cp_async_commit();
    if constexpr (!FO_TILED_T) {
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
            *reinterpret_cast<uint32_t*>(&sStages[stage].f_o[kh][p][c16_swiz * 16 + (r_base & 15)]) = z;
          }
        }
      }
    }
  };

  const int lr0 = wid * 16 + g;
  const int lr1 = wid * 16 + g + 8;
  const int r0 = cta_row0 + lr0;
  const int r1 = cta_row0 + lr1;
  const bool v0 = (r0 < rows);
  const bool v1 = (r1 < rows);

  const int8_t* c_ptr0 = FROM_FP8 ? nullptr : (codes + (size_t)r0 * (size_t)k + 16 * t);
  const int8_t* c_ptr1 = FROM_FP8 ? nullptr : (codes + (size_t)r1 * (size_t)k + 16 * t);
  const uint16_t* s_ptr0 = (!FROM_FP8 && scales != nullptr) ? (scales + (size_t)r0 * (size_t)nblocks + 4 * t) : nullptr;
  const uint16_t* s_ptr1 = (!FROM_FP8 && scales != nullptr) ? (scales + (size_t)r1 * (size_t)nblocks + 4 * t) : nullptr;
  const int k32 = k >> 5;
  const bool fp8_strided = FROM_FP8 && (slice_stride_rows > 0ull);
  const size_t slice_stride_q = slice_stride_rows * 2048ull;
  const size_t slice_stride_s = slice_stride_rows * 64ull;
  const uint8_t* fp8_ptr0 = FROM_FP8 ? (row_fp8 + (size_t)r0 * (fp8_strided ? 2048ull : (size_t)k) + 16 * t) : nullptr;
  const uint8_t* fp8_ptr1 = FROM_FP8 ? (row_fp8 + (size_t)r1 * (fp8_strided ? 2048ull : (size_t)k) + 16 * t) : nullptr;
  const uint8_t* ue_ptr0 = FROM_FP8 ? (ue8m0_row + (size_t)r0 * (fp8_strided ? 64ull : (size_t)k32)) : nullptr;
  const uint8_t* ue_ptr1 = FROM_FP8 ? (ue8m0_row + (size_t)r1 * (fp8_strided ? 64ull : (size_t)k32)) : nullptr;
  auto fp8_addr = [&](const uint8_t* base, size_t koff) -> const uint8_t* {
    if (fp8_strided) {
      return base + (koff >> 11) * slice_stride_q + (koff & 2047ull);
    }
    return base + koff;
  };
  auto ue_addr = [&](const uint8_t* base, size_t koff) -> const uint8_t* {
    if (fp8_strided) {
      return base + (koff >> 11) * slice_stride_s + ((koff & 2047ull) >> 5);
    }
    return base + (koff >> 5);
  };
  uint8_t* p_ptr0 = prime_out + (size_t)r0 * (size_t)k + 16 * t;
  uint8_t* p_ptr1 = prime_out + (size_t)r1 * (size_t)k + 16 * t;

  // 1. Pre-PDL phase: prefetch immutable F_self/F_other into SMEM (ALL stages when RESIDENT, else stage-0) + L2 prefetch!
  if (has_kt) {
    if constexpr (RESIDENT) {
      for (int s = 0; s < (kt_end - kt_beg); ++s) {
        load_f_stage(s, int((size_t)(kt_beg + s) << 7));
      }
    } else {
      load_f_stage(0, int(k_beg_off));
    }
    if constexpr (FROM_FP8) {
      if (v0) ops_prefetch_l2(fp8_addr(fp8_ptr0, k_beg_off));
      if (v1) ops_prefetch_l2(fp8_addr(fp8_ptr1, k_beg_off));
    } else {
      if (v0) ops_prefetch_l2(c_ptr0 + k_beg_off);
      if (v1) ops_prefetch_l2(c_ptr1 + k_beg_off);
      if (v0 && s_ptr0) ops_prefetch_l2(s_ptr0 + (k_beg_off >> 3));
      if (v1 && s_ptr1) ops_prefetch_l2(s_ptr1 + (k_beg_off >> 3));
    }
  }

  // Wait for upstream (prequant+Merkle closer or finalize_a_keys) before reading sumsq/amax/codes/scales/noise_key8!
  ops_pdl_wait();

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
      sStripState[lr] = nq_pack_strip_state(alpha, l2);
      if (inv_alpha_out && is_k0_cta) inv_alpha_out[r] = __frcp_rn(alpha);

      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = __ldg(noise_key8 + i);
      generate_noise_line_32(key, side, 0u, uint32_t(r), sE[lr]);
      if (e_out && is_k0_cta) {
        const uint4* src = reinterpret_cast<const uint4*>(sE[lr]);
        uint4* dst = reinterpret_cast<uint4*>(e_out + (size_t)r * 32ull);
        dst[0] = src[0];
        dst[1] = src[1];
      }

      // Early beta * E peel store (before ops_cp_async_wait<0>()!) hides epilogue latency:
      //   - side == 0: peel_out[r, 0..31]  =  beta * E
      //   - SIDE_B:    peel_out[r, 32..63] = -beta * E
      if (is_k0_cta && peel_out != nullptr) {
        const float b_sign = SIDE_B ? -beta : beta;
        const uint16_t* se16 = reinterpret_cast<const uint16_t*>(sE[lr]);
        if (peel_mode == kPeelModeInt8) {
          float amax_e = 0.0f;
#pragma unroll
          for (int p2 = 0; p2 < 16; ++p2) {
            float e0_f, e1_f;
            e4m3x2_to_f32x2(se16[p2], e0_f, e1_f);
            amax_e = fmaxf(amax_e, fmaxf(fabsf(b_sign * e0_f), fabsf(b_sign * e1_f)));
          }
          const float sc = (amax_e > 0.0f) ? (amax_e * (1.0f / 127.0f)) : 0.0f;
          const float inv_s = (amax_e > 0.0f) ? (127.0f / amax_e) : 0.0f;
          const float scale_b = b_sign * inv_s;
          uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(peel_out);
          uint32_t q_words[8];
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            float e0_f, e1_f, e2_f, e3_f;
            e4m3x2_to_f32x2(se16[2 * w + 0], e0_f, e1_f);
            e4m3x2_to_f32x2(se16[2 * w + 1], e2_f, e3_f);
            uint16_t lo16 = f32x2_to_i8x2_rn(e0_f, e1_f, scale_b);
            uint16_t hi16 = f32x2_to_i8x2_rn(e2_f, e3_f, scale_b);
            q_words[w] = uint32_t(lo16) | (uint32_t(hi16) << 16);
          }
          uint4* dst4 = reinterpret_cast<uint4*>(dst_i8 + (size_t)r * 64ull + (SIDE_B ? 32 : 0));
          dst4[0] = make_uint4(q_words[0], q_words[1], q_words[2], q_words[3]);
          dst4[1] = make_uint4(q_words[4], q_words[5], q_words[6], q_words[7]);
          float* dst_sc_f = reinterpret_cast<float*>(dst_i8 + peel_i8_scale_offset(rows));
          dst_sc_f[(size_t)r * 2ull + (SIDE_B ? 1ull : 0ull)] = sc;
        } else if (peel_mode == kPeelModeMxfp8) {
          float amax_e = 0.0f;
#pragma unroll
          for (int p2 = 0; p2 < 16; ++p2) {
            float e0_f, e1_f;
            e4m3x2_to_f32x2(se16[p2], e0_f, e1_f);
            amax_e = fmaxf(amax_e, fmaxf(fabsf(b_sign * e0_f), fabsf(b_sign * e1_f)));
          }
          const uint8_t ue = f32_amax_to_ue8m0_e4m3(amax_e);
          const float inv_s = ue8m0_inv_f32(ue);
          const float scale_b = b_sign * inv_s;
          uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(peel_out);
          uint32_t q_words[8];
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            float e0_f, e1_f, e2_f, e3_f;
            e4m3x2_to_f32x2(se16[2 * w + 0], e0_f, e1_f);
            e4m3x2_to_f32x2(se16[2 * w + 1], e2_f, e3_f);
            uint16_t lo16 = f32x2_to_e4m3x2_rn(scale_b * e0_f, scale_b * e1_f);
            uint16_t hi16 = f32x2_to_e4m3x2_rn(scale_b * e2_f, scale_b * e3_f);
            q_words[w] = uint32_t(lo16) | (uint32_t(hi16) << 16);
          }
          uint4* dst4 = reinterpret_cast<uint4*>(dst_fp8 + (size_t)r * 64ull + (SIDE_B ? 32 : 0));
          dst4[0] = make_uint4(q_words[0], q_words[1], q_words[2], q_words[3]);
          dst4[1] = make_uint4(q_words[4], q_words[5], q_words[6], q_words[7]);
          uint8_t* dst_ue_b = dst_fp8 + peel_ue_offset(rows);
          dst_ue_b[(size_t)r * 2ull + (SIDE_B ? 1ull : 0ull)] = ue;
        } else {
          __nv_bfloat16* dst_be = peel_out + (size_t)r * 64ull + (SIDE_B ? 32 : 0);
          __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst_be);
#pragma unroll
          for (int p2 = 0; p2 < 16; ++p2) {
            float e0_f, e1_f;
            e4m3x2_to_f32x2(se16[p2], e0_f, e1_f);
            dst2[p2] = __floats2bfloat162_rn(b_sign * e0_f, b_sign * e1_f);
          }
        }
      }
    } else {
      sAlpha[lr] = 1.0f;
      sBeta[lr] = 0.0f;
      sStripState[lr] = 0x00010000u;  // bound=0, exp_or_1=1
      uint4* se4 = reinterpret_cast<uint4*>(sE[lr]);
      se4[0] = make_uint4(0u, 0u, 0u, 0u);
      se4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // Issue initial DRAM/L2 loads for kt_beg
  uint4 c0_h0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 c1_h0 = make_uint4(0u, 0u, 0u, 0u);
  uint2 sc0 = make_uint2(0x3F803F80u, 0x3F803F80u);
  uint2 sc1 = make_uint2(0x3F803F80u, 0x3F803F80u);
  uint32_t ue0_4 = 0x7F7F7F7Fu;
  uint32_t ue1_4 = 0x7F7F7F7Fu;
  if constexpr (FROM_FP8) {
    if (has_kt && v0) {
      c0_h0 = ldg_cs_u4(fp8_addr(fp8_ptr0, k_beg_off));
      ue0_4 = __ldg(reinterpret_cast<const uint32_t*>(ue_addr(ue_ptr0, k_beg_off)));
    }
    if (has_kt && v1) {
      c1_h0 = ldg_cs_u4(fp8_addr(fp8_ptr1, k_beg_off));
      ue1_4 = __ldg(reinterpret_cast<const uint32_t*>(ue_addr(ue_ptr1, k_beg_off)));
    }
  } else {
    if (has_kt && v0) c0_h0 = __ldg(reinterpret_cast<const uint4*>(c_ptr0 + k_beg_off));
    if (has_kt && v1) c1_h0 = __ldg(reinterpret_cast<const uint4*>(c_ptr1 + k_beg_off));
    if (has_kt && v0 && s_ptr0) sc0 = __ldg(reinterpret_cast<const uint2*>(s_ptr0 + (k_beg_off >> 3)));
    if (has_kt && v1 && s_ptr1) sc1 = __ldg(reinterpret_cast<const uint2*>(s_ptr1 + (k_beg_off >> 3)));
  }

  if (has_kt) ops_cp_async_wait<0>();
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
  uint32_t sb0_x4, se0_x4, sb1_x4, se1_x4;
  nq_unpack_strip_words(sStripState[lr0], sb0_x4, se0_x4);
  nq_unpack_strip_words(sStripState[lr1], sb1_x4, se1_x4);
  const bool hi_sc = (t >= 2);
  const int ldm_f_off = ((lane & 16) >> 1) + (lane & 7);
  const int ldm_f_h = (lane >> 3) & 1;

  // Each warp accumulates all 32 peel columns (4 tiles of 8 cols) in exact K-order!
  float p_d[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  auto process_half64 = [&](int cur, int kh, size_t k_off, uint4 c0_in, uint4 c1_in,
                            uint2 sc0_in, uint2 sc1_in, uint32_t ue0_in, uint32_t ue1_in) {
    uint32_t sc0_fp8_pair = 0x3F803F80u, sc1_fp8_pair = 0x3F803F80u;
    if constexpr (FROM_FP8) {
      // Zero-materialization: recompute exact block-16 (int8 codes, bf16 scales) in registers with half2 a_scale hoist!
      const int ue_sh = ((kh << 1) + (t >> 1)) << 3;
      if (v0) {
        prequant_block16_u4_nostats_ue(c0_in, uint8_t((ue0_in >> ue_sh) & 0xFFu), sc0_fp8_pair, c0_in);
      }
      if (v1) {
        prequant_block16_u4_nostats_ue(c1_in, uint8_t((ue1_in >> ue_sh) & 0xFFu), sc1_fp8_pair, c1_in);
      }
    }

    // 1. In-register 4x4 lane transpose (ZERO __byte_perm!):
    //    q0_arr[grp] = 4 contiguous int8 codes [16*grp + 4*t .. 16*grp + 4*t + 3]!
    uint32_t q0_0 = c0_in.x, q0_1 = c0_in.y, q0_2 = c0_in.z, q0_3 = c0_in.w;
    transpose4x4_u32_lanes(q0_0, q0_1, q0_2, q0_3, t);

    uint32_t q1_0 = c1_in.x, q1_1 = c1_in.y, q1_2 = c1_in.z, q1_3 = c1_in.w;
    transpose4x4_u32_lanes(q1_0, q1_1, q1_2, q1_3, t);

    uint32_t q0_arr[4] = {q0_0, q0_1, q0_2, q0_3};
    uint32_t q1_arr[4] = {q1_0, q1_1, q1_2, q1_3};

    const int sc_lane_base = (g << 2) + (kh << 1);

    // 2. Pair-interleaved E @ F_self^T via ldmatrix.x4 + halved alpha*sc + branchless 4-way SWAR strip!
    uint32_t ep0[4], ep1[4];
#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      uint32_t s0_pair, s1_pair;
      if constexpr (FROM_FP8) {
        const int sc_src = (g << 2) + grp;
        s0_pair = __shfl_sync(0xFFFFFFFFu, sc0_fp8_pair, sc_src);
        s1_pair = __shfl_sync(0xFFFFFFFFu, sc1_fp8_pair, sc_src);
      } else {
        const int sc_src = sc_lane_base + (grp >> 1);
        s0_pair = __shfl_sync(0xFFFFFFFFu, (grp & 1) ? sc0_in.y : sc0_in.x, sc_src);
        s1_pair = __shfl_sync(0xFFFFFFFFu, (grp & 1) ? sc1_in.y : sc1_in.x, sc_src);
      }

      // 1 BF16 scale per row per lane (t<2 -> low 8-col block, t>=2 -> high 8-col block) -> 1 mul.rn.f32x2!
      const float sc0_f = hi_sc ? __uint_as_float(s0_pair & 0xFFFF0000u) : __uint_as_float(s0_pair << 16);
      const float sc1_f = hi_sc ? __uint_as_float(s1_pair & 0xFFFF0000u) : __uint_as_float(s1_pair << 16);
      float coeff0, coeff1;
      nq_f32x2_mul_rn(coeff0, coeff1, alpha0, alpha1, sc0_f, sc1_f);

      const int col_even = kh * 64 + grp * 16;
      const int ldm_r = col_even + ldm_f_off;
      const int ldm_sw = (ldm_r >> 2) & 1;
      uint32_t b0_e, b1_e, b0_o, b1_o;
      ops_ldmatrix_x4(b0_e, b1_e, b0_o, b1_o, ops_smem_u32(&sStages[cur].f[ldm_r][(ldm_f_h ^ ldm_sw) * 16]));

      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0_e, b1_e, d0, d1, d2, d3);
      float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
      mma_m16n8k32_mxf8_unit(d4, d5, d6, d7, a0, a1, a2, a3, b0_o, b1_o, d4, d5, d6, d7);

      // Row 0: 4 contiguous cols {4t, 4t+1, 4t+2, 4t+3} -> coin col 4t is local x0 (0 coin shuffles, 0 branches!)
      const uint32_t qb0 = q0_arr[grp] ^ 0x80808080u;
      float x0, x1, x2, x3;
      nq_dequant_scale_noise_f32x2(x0, x1,
                                   __byte_perm(qb0, 0x4B000000u, 0x7650u),
                                   __byte_perm(qb0, 0x4B000000u, 0x7651u), coeff0, beta0, d0, d1);
      nq_dequant_scale_noise_f32x2(x2, x3,
                                   __byte_perm(qb0, 0x4B000000u, 0x7652u),
                                   __byte_perm(qb0, 0x4B000000u, 0x7653u), coeff0, beta0, d4, d5);
      ep0[grp] = v0 ? nq_round_and_strip_x4(x0, x1, x2, x3, sb0_x4, se0_x4) : 0u;

      // Row 1: 4 contiguous cols {4t, 4t+1, 4t+2, 4t+3}
      const uint32_t qb1 = q1_arr[grp] ^ 0x80808080u;
      float y0, y1, y2, y3;
      nq_dequant_scale_noise_f32x2(y0, y1,
                                   __byte_perm(qb1, 0x4B000000u, 0x7650u),
                                   __byte_perm(qb1, 0x4B000000u, 0x7651u), coeff1, beta1, d2, d3);
      nq_dequant_scale_noise_f32x2(y2, y3,
                                   __byte_perm(qb1, 0x4B000000u, 0x7652u),
                                   __byte_perm(qb1, 0x4B000000u, 0x7653u), coeff1, beta1, d6, d7);
      ep1[grp] = v1 ? nq_round_and_strip_x4(y0, y1, y2, y3, sb1_x4, se1_x4) : 0u;
    }

    // 3. ZERO-TRANSPOSE MXFP8 Peel directly on ep0/ep1 + ldmatrix.x4 on sF_o!
    //    ep0[0..3]/ep1[0..3] are ALREADY in exact m16n8k32 A-fragment layout!
#pragma unroll
    for (int ks_idx = 0; ks_idx < 2; ++ks_idx) {
      const int c16_base = ks_idx * 2;
      const uint32_t pa0 = ep0[ks_idx * 2 + 0];
      const uint32_t pa1 = ep1[ks_idx * 2 + 0];
      const uint32_t pa2 = ep0[ks_idx * 2 + 1];
      const uint32_t pa3 = ep1[ks_idx * 2 + 1];
#pragma unroll
      for (int pt_pair = 0; pt_pair < 4; pt_pair += 2) {
        const int ldm_p = pt_pair * 8 + ldm_f_off;
        const int ldm_c16 = c16_base + ldm_f_h;
        const int ldm_swiz = ldm_c16 ^ ((ldm_p >> 1) & 3);
        uint32_t pb0_a, pb1_a, pb0_b, pb1_b;
        ops_ldmatrix_x4(pb0_a, pb1_a, pb0_b, pb1_b,
                        ops_smem_u32(&sStages[cur].f_o[kh][ldm_p][ldm_swiz * 16]));
        mma_m16n8k32_mxf8_unit(p_d[pt_pair + 0][0], p_d[pt_pair + 0][1],
                               p_d[pt_pair + 0][2], p_d[pt_pair + 0][3],
                               pa0, pa1, pa2, pa3, pb0_a, pb1_a,
                               p_d[pt_pair + 0][0], p_d[pt_pair + 0][1],
                               p_d[pt_pair + 0][2], p_d[pt_pair + 0][3]);
        mma_m16n8k32_mxf8_unit(p_d[pt_pair + 1][0], p_d[pt_pair + 1][1],
                               p_d[pt_pair + 1][2], p_d[pt_pair + 1][3],
                               pa0, pa1, pa2, pa3, pb0_b, pb1_b,
                               p_d[pt_pair + 1][0], p_d[pt_pair + 1][1],
                               p_d[pt_pair + 1][2], p_d[pt_pair + 1][3]);
      }
    }

    // 4. Single 4x4 lane transpose (ZERO __byte_perm!) -> L2-allocating STG.E.128 for A' (!SIDE_B), streaming .cs for B'!
    transpose4x4_u32_lanes(ep0[0], ep0[1], ep0[2], ep0[3], t);
    if (v0) {
      const uint4 out0 = make_uint4(ep0[0], ep0[1], ep0[2], ep0[3]);
      if constexpr (SIDE_B) {
        stg_cs_u4(p_ptr0 + k_off, out0);
      } else if (alloc_aprime) {
        *reinterpret_cast<uint4*>(p_ptr0 + k_off) = out0;
      } else {
        stg_cs_u4(p_ptr0 + k_off, out0);
      }
    }

    transpose4x4_u32_lanes(ep1[0], ep1[1], ep1[2], ep1[3], t);
    if (v1) {
      const uint4 out1 = make_uint4(ep1[0], ep1[1], ep1[2], ep1[3]);
      if constexpr (SIDE_B) {
        stg_cs_u4(p_ptr1 + k_off, out1);
      } else if (alloc_aprime) {
        *reinterpret_cast<uint4*>(p_ptr1 + k_off) = out1;
      } else {
        stg_cs_u4(p_ptr1 + k_off, out1);
      }
    }
  };

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int step = kt - kt_beg;
    const int cur = RESIDENT ? step : (step & 1);
    const int nxt = cur ^ 1;
    const size_t k0 = (size_t)kt << 7;
    if constexpr (!RESIDENT) {
      if (kt + 1 < kt_end) load_f_stage(nxt, int(k0 + 128ull));
    }

    // Prefetch second 64 cols (same 128B cache line!) while computing first 64 cols
    uint4 c0_h1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 c1_h1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (FROM_FP8) {
      if (v0) c0_h1 = ldg_cs_u4(fp8_addr(fp8_ptr0, k0) + 64ull);
      if (v1) c1_h1 = ldg_cs_u4(fp8_addr(fp8_ptr1, k0) + 64ull);
    } else {
      if (v0) c0_h1 = __ldg(reinterpret_cast<const uint4*>(c_ptr0 + k0 + 64ull));
      if (v1) c1_h1 = __ldg(reinterpret_cast<const uint4*>(c_ptr1 + k0 + 64ull));
    }

    process_half64(cur, 0, k0, c0_h0, c1_h0, sc0, sc1, ue0_4, ue1_4);

    // Prefetch next BK=128 tile while computing second 64 cols
    uint4 c0_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 c1_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint2 sc0_nxt = make_uint2(0x3F803F80u, 0x3F803F80u);
    uint2 sc1_nxt = make_uint2(0x3F803F80u, 0x3F803F80u);
    uint32_t ue0_nxt = 0x7F7F7F7Fu;
    uint32_t ue1_nxt = 0x7F7F7F7Fu;
    if (kt + 1 < kt_end) {
      const size_t k_nxt = k0 + 128ull;
      if constexpr (FROM_FP8) {
        if (v0) {
          c0_nxt = ldg_cs_u4(fp8_addr(fp8_ptr0, k_nxt));
          ue0_nxt = __ldg(reinterpret_cast<const uint32_t*>(ue_addr(ue_ptr0, k_nxt)));
        }
        if (v1) {
          c1_nxt = ldg_cs_u4(fp8_addr(fp8_ptr1, k_nxt));
          ue1_nxt = __ldg(reinterpret_cast<const uint32_t*>(ue_addr(ue_ptr1, k_nxt)));
        }
      } else {
        if (v0) c0_nxt = __ldg(reinterpret_cast<const uint4*>(c_ptr0 + k_nxt));
        if (v1) c1_nxt = __ldg(reinterpret_cast<const uint4*>(c_ptr1 + k_nxt));
        if (v0 && s_ptr0) sc0_nxt = __ldg(reinterpret_cast<const uint2*>(s_ptr0 + (k_nxt >> 3)));
        if (v1 && s_ptr1) sc1_nxt = __ldg(reinterpret_cast<const uint2*>(s_ptr1 + (k_nxt >> 3)));
      }
    }

    process_half64(cur, 1, k0 + 64ull, c0_h1, c1_h1, sc0, sc1, ue0_4, ue1_4);

    c0_h0 = c0_nxt;
    c1_h0 = c1_nxt;
    sc0 = sc0_nxt;
    sc1 = sc1_nxt;
    ue0_4 = ue0_nxt;
    ue1_4 = ue1_nxt;

    if constexpr (!RESIDENT) {
      if (kt + 1 < kt_end) {
        ops_cp_async_wait<0>();
        __syncthreads();
      }
    }
  }

  if constexpr (SPLIT_K) {
    // Write FP32 [BM, 32] partial into splitk_partials[pid_k], arrive via acq_rel atomic,
    // and let the last CTA sum 0..ksplit-1 in deterministic order (__ldcg) + self-reset counter!
    const size_t part_stride = (size_t)rows * 32ull;
    float* part_base = splitk_partials + (size_t)pid_k * part_stride;
    if (v0) {
      float* dst = part_base + (size_t)r0 * 32ull;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<float2*>(dst + col_p) = make_float2(p_d[pt][0], p_d[pt][1]);
      }
    }
    if (v1) {
      float* dst = part_base + (size_t)r1 * 32ull;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<float2*>(dst + col_p) = make_float2(p_d[pt][2], p_d[pt][3]);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t old = ptx_atom_add_acq_rel_u32(&splitk_cnt[blockIdx.x], 1u);
      uint32_t last = (old + 1u == uint32_t(ksplit)) ? 1u : 0u;
      sIsLastSplit = last;
      if (last) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(&splitk_cnt[blockIdx.x]) : "memory");
      }
    }
    __syncthreads();
    if (!sIsLastSplit) return;

    // Sum both rows' splitk_partials into registers BEFORE releasing PDL dependents (race-free under tight PDL loops!).
    float s0[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    if (v0) {
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int sp = 0; sp < ksplit; ++sp) {
          const float* src = splitk_partials + (size_t)sp * part_stride + (size_t)r0 * 32ull + col_p;
          sum0 += __ldcg(src + 0);
          sum1 += __ldcg(src + 1);
        }
        s0[pt][0] = sum0;
        s0[pt][1] = sum1;
      }
    }
    float s1[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
    if (v1) {
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int sp = 0; sp < ksplit; ++sp) {
          const float* src = splitk_partials + (size_t)sp * part_stride + (size_t)r1 * 32ull + col_p;
          sum0 += __ldcg(src + 0);
          sum1 += __ldcg(src + 1);
        }
        s1[pt][0] = sum0;
        s1[pt][1] = sum1;
      }
    }
    ops_pdl_launch_dependents();
    {
      if (peel_mode == kPeelModeInt8) {
        uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(peel_out);
        float* dst_sc_f = reinterpret_cast<float*>(dst_i8 + peel_i8_scale_offset(rows));
        float mx0 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx0 = fmaxf(mx0, fmaxf(fabsf(s0[pt][0]), fabsf(s0[pt][1])));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        if (v0) {
          const float sc1 = (mx0 > 0.0f) ? (mx0 * (1.0f / 127.0f)) : 0.0f;
          const float inv1 = (mx0 > 0.0f) ? (127.0f / mx0) : 0.0f;
          uint8_t* dst = dst_i8 + (size_t)r0 * 64ull + 32;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) = f32x2_to_i8x2_rn(s0[pt][0], s0[pt][1], inv1);
          }
          if (t == 0) dst_sc_f[(size_t)r0 * 2ull + 1ull] = sc1;
        }
      } else if (peel_mode == kPeelModeMxfp8) {
        uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(peel_out);
        uint8_t* dst_ue_b = dst_fp8 + peel_ue_offset(rows);
        float mx0 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx0 = fmaxf(mx0, fmaxf(fabsf(s0[pt][0]), fabsf(s0[pt][1])));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        if (v0) {
          const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(mx0);
          const float inv1 = ue8m0_inv_f32(ue1);
          uint8_t* dst = dst_fp8 + (size_t)r0 * 64ull + 32;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) =
                f32x2_to_e4m3x2_rn(s0[pt][0] * inv1, s0[pt][1] * inv1);
          }
          if (t == 0) dst_ue_b[(size_t)r0 * 2ull + 1ull] = ue1;
        }
      } else if (v0) {
        __nv_bfloat16* dst = peel_out + (size_t)r0 * 64ull + 32;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          const int col_p = pt * 8 + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(s0[pt][0], s0[pt][1]);
        }
      }
    }
    {
      if (peel_mode == kPeelModeInt8) {
        uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(peel_out);
        float* dst_sc_f = reinterpret_cast<float*>(dst_i8 + peel_i8_scale_offset(rows));
        float mx1 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx1 = fmaxf(mx1, fmaxf(fabsf(s1[pt][0]), fabsf(s1[pt][1])));
        }
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (v1) {
          const float sc1 = (mx1 > 0.0f) ? (mx1 * (1.0f / 127.0f)) : 0.0f;
          const float inv1 = (mx1 > 0.0f) ? (127.0f / mx1) : 0.0f;
          uint8_t* dst = dst_i8 + (size_t)r1 * 64ull + 32;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) = f32x2_to_i8x2_rn(s1[pt][0], s1[pt][1], inv1);
          }
          if (t == 0) dst_sc_f[(size_t)r1 * 2ull + 1ull] = sc1;
        }
      } else if (peel_mode == kPeelModeMxfp8) {
        uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(peel_out);
        uint8_t* dst_ue_b = dst_fp8 + peel_ue_offset(rows);
        float mx1 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx1 = fmaxf(mx1, fmaxf(fabsf(s1[pt][0]), fabsf(s1[pt][1])));
        }
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (v1) {
          const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(mx1);
          const float inv1 = ue8m0_inv_f32(ue1);
          uint8_t* dst = dst_fp8 + (size_t)r1 * 64ull + 32;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) =
                f32x2_to_e4m3x2_rn(s1[pt][0] * inv1, s1[pt][1] * inv1);
          }
          if (t == 0) dst_ue_b[(size_t)r1 * 2ull + 1ull] = ue1;
        }
      } else if (v1) {
        __nv_bfloat16* dst = peel_out + (size_t)r1 * 64ull + 32;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          const int col_p = pt * 8 + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(s1[pt][0], s1[pt][1]);
        }
      }
    }
    return;
  }

  if constexpr (SIDE_B) {
    // Algebraic Gram-factor B-side peel:
    //   peel_out[r, 0..31]  = bf16((beta_B * E_B) @ G - (B' @ F_A))  (or MXFP8 half 0)
    //   peel_out[r, 32..63] = bf16(-(beta_B * E_B))                  (already written early above!)
    __syncthreads();
    float (*sG)[32] = reinterpret_cast<float (*)[32]>(&sStages[0].f[0][0]);  // 4096 B <= dead sStages[0].f
    for (int idx = tid; idx < 1024; idx += NTHREADS) {
      sG[idx >> 5][idx & 31] = __ldg(gram_g32 + idx);
    }
    __syncthreads();

    {
      float out0[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
      if (v0) {
        float mid[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
        const uint16_t* se16 = reinterpret_cast<const uint16_t*>(sE[lr0]);
#pragma unroll 4
        for (int j = 0; j < 32; j += 2) {
          float ej0, ej1;
          e4m3x2_to_f32x2(se16[j >> 1], ej0, ej1);
          const float be0 = rndb(beta0 * ej0);
          const float be1 = rndb(beta0 * ej1);
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            mid[pt][0] = __fmaf_rn(be0, sG[j + 0][col_p + 0], mid[pt][0]);
            mid[pt][1] = __fmaf_rn(be0, sG[j + 0][col_p + 1], mid[pt][1]);
            mid[pt][0] = __fmaf_rn(be1, sG[j + 1][col_p + 0], mid[pt][0]);
            mid[pt][1] = __fmaf_rn(be1, sG[j + 1][col_p + 1], mid[pt][1]);
          }
        }
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          out0[pt][0] = mid[pt][0] - p_d[pt][0];
          out0[pt][1] = mid[pt][1] - p_d[pt][1];
        }
      }
      if (peel_mode == kPeelModeInt8) {
        uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(peel_out);
        float* dst_sc_f = reinterpret_cast<float*>(dst_i8 + peel_i8_scale_offset(rows));
        float mx0 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx0 = fmaxf(mx0, fmaxf(fabsf(out0[pt][0]), fabsf(out0[pt][1])));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        if (v0) {
          const float sc0 = (mx0 > 0.0f) ? (mx0 * (1.0f / 127.0f)) : 0.0f;
          const float inv0 = (mx0 > 0.0f) ? (127.0f / mx0) : 0.0f;
          uint8_t* dst = dst_i8 + (size_t)r0 * 64ull;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) = f32x2_to_i8x2_rn(out0[pt][0], out0[pt][1], inv0);
          }
          if (t == 0) dst_sc_f[(size_t)r0 * 2ull + 0ull] = sc0;
        }
      } else if (peel_mode == kPeelModeMxfp8) {
        uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(peel_out);
        uint8_t* dst_ue_b = dst_fp8 + peel_ue_offset(rows);
        float mx0 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx0 = fmaxf(mx0, fmaxf(fabsf(out0[pt][0]), fabsf(out0[pt][1])));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        if (v0) {
          const uint8_t ue0 = f32_amax_to_ue8m0_e4m3(mx0);
          const float inv0 = ue8m0_inv_f32(ue0);
          uint8_t* dst = dst_fp8 + (size_t)r0 * 64ull;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) =
                f32x2_to_e4m3x2_rn(out0[pt][0] * inv0, out0[pt][1] * inv0);
          }
          if (t == 0) dst_ue_b[(size_t)r0 * 2ull + 0ull] = ue0;
        }
      } else if (v0) {
        __nv_bfloat16* dst = peel_out + (size_t)r0 * 64ull;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          const int col_p = pt * 8 + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(out0[pt][0], out0[pt][1]);
        }
      }
    }
    {
      float out1[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
      if (v1) {
        float mid[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
        const uint16_t* se16 = reinterpret_cast<const uint16_t*>(sE[lr1]);
#pragma unroll 4
        for (int j = 0; j < 32; j += 2) {
          float ej0, ej1;
          e4m3x2_to_f32x2(se16[j >> 1], ej0, ej1);
          const float be0 = rndb(beta1 * ej0);
          const float be1 = rndb(beta1 * ej1);
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            mid[pt][0] = __fmaf_rn(be0, sG[j + 0][col_p + 0], mid[pt][0]);
            mid[pt][1] = __fmaf_rn(be0, sG[j + 0][col_p + 1], mid[pt][1]);
            mid[pt][0] = __fmaf_rn(be1, sG[j + 1][col_p + 0], mid[pt][0]);
            mid[pt][1] = __fmaf_rn(be1, sG[j + 1][col_p + 1], mid[pt][1]);
          }
        }
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          out1[pt][0] = mid[pt][0] - p_d[pt][2];
          out1[pt][1] = mid[pt][1] - p_d[pt][3];
        }
      }
      if (peel_mode == kPeelModeInt8) {
        uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(peel_out);
        float* dst_sc_f = reinterpret_cast<float*>(dst_i8 + peel_i8_scale_offset(rows));
        float mx1 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx1 = fmaxf(mx1, fmaxf(fabsf(out1[pt][0]), fabsf(out1[pt][1])));
        }
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (v1) {
          const float sc0 = (mx1 > 0.0f) ? (mx1 * (1.0f / 127.0f)) : 0.0f;
          const float inv0 = (mx1 > 0.0f) ? (127.0f / mx1) : 0.0f;
          uint8_t* dst = dst_i8 + (size_t)r1 * 64ull;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) = f32x2_to_i8x2_rn(out1[pt][0], out1[pt][1], inv0);
          }
          if (t == 0) dst_sc_f[(size_t)r1 * 2ull + 0ull] = sc0;
        }
      } else if (peel_mode == kPeelModeMxfp8) {
        uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(peel_out);
        uint8_t* dst_ue_b = dst_fp8 + peel_ue_offset(rows);
        float mx1 = 0.0f;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          mx1 = fmaxf(mx1, fmaxf(fabsf(out1[pt][0]), fabsf(out1[pt][1])));
        }
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (v1) {
          const uint8_t ue0 = f32_amax_to_ue8m0_e4m3(mx1);
          const float inv0 = ue8m0_inv_f32(ue0);
          uint8_t* dst = dst_fp8 + (size_t)r1 * 64ull;
#pragma unroll
          for (int pt = 0; pt < 4; ++pt) {
            const int col_p = pt * 8 + 2 * t;
            *reinterpret_cast<uint16_t*>(dst + col_p) =
                f32x2_to_e4m3x2_rn(out1[pt][0] * inv0, out1[pt][1] * inv0);
          }
          if (t == 0) dst_ue_b[(size_t)r1 * 2ull + 0ull] = ue0;
        }
      } else if (v1) {
        __nv_bfloat16* dst = peel_out + (size_t)r1 * 64ull;
#pragma unroll
        for (int pt = 0; pt < 4; ++pt) {
          const int col_p = pt * 8 + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(out1[pt][0], out1[pt][1]);
        }
      }
    }
    return;
  }

  // Release downstream TMA GEMM to launch & initialize mbarriers while peel_out[:, 32:64] drains!
  // (peel_out[:, 0:32] = beta * E was already written early before ops_cp_async_wait<0>()!)
  ops_pdl_launch_dependents();

  if (peel_mode == kPeelModeInt8) {
    uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(peel_out);
    float* dst_sc_f = reinterpret_cast<float*>(dst_i8 + peel_i8_scale_offset(rows));

    float mx0 = 0.0f;
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      mx0 = fmaxf(mx0, fmaxf(fabsf(p_d[pt][0]), fabsf(p_d[pt][1])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
    if (v0) {
      const float sc1 = (mx0 > 0.0f) ? (mx0 * (1.0f / 127.0f)) : 0.0f;
      const float inv1 = (mx0 > 0.0f) ? (127.0f / mx0) : 0.0f;
      uint8_t* dst = dst_i8 + (size_t)r0 * 64ull + 32;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<uint16_t*>(dst + col_p) = f32x2_to_i8x2_rn(p_d[pt][0], p_d[pt][1], inv1);
      }
      if (t == 0) dst_sc_f[(size_t)r0 * 2ull + 1ull] = sc1;
    }

    float mx1 = 0.0f;
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      mx1 = fmaxf(mx1, fmaxf(fabsf(p_d[pt][2]), fabsf(p_d[pt][3])));
    }
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
    if (v1) {
      const float sc1 = (mx1 > 0.0f) ? (mx1 * (1.0f / 127.0f)) : 0.0f;
      const float inv1 = (mx1 > 0.0f) ? (127.0f / mx1) : 0.0f;
      uint8_t* dst = dst_i8 + (size_t)r1 * 64ull + 32;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<uint16_t*>(dst + col_p) = f32x2_to_i8x2_rn(p_d[pt][2], p_d[pt][3], inv1);
      }
      if (t == 0) dst_sc_f[(size_t)r1 * 2ull + 1ull] = sc1;
    }
  } else if (peel_mode == kPeelModeMxfp8) {
    uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(peel_out);
    uint8_t* dst_ue_b = dst_fp8 + peel_ue_offset(rows);

    float mx0 = 0.0f;
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      mx0 = fmaxf(mx0, fmaxf(fabsf(p_d[pt][0]), fabsf(p_d[pt][1])));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
    if (v0) {
      const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(mx0);
      const float inv1 = ue8m0_inv_f32(ue1);
      uint8_t* dst = dst_fp8 + (size_t)r0 * 64ull + 32;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<uint16_t*>(dst + col_p) =
            f32x2_to_e4m3x2_rn(p_d[pt][0] * inv1, p_d[pt][1] * inv1);
      }
      if (t == 0) dst_ue_b[(size_t)r0 * 2ull + 1ull] = ue1;
    }

    float mx1 = 0.0f;
#pragma unroll
    for (int pt = 0; pt < 4; ++pt) {
      mx1 = fmaxf(mx1, fmaxf(fabsf(p_d[pt][2]), fabsf(p_d[pt][3])));
    }
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
    if (v1) {
      const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(mx1);
      const float inv1 = ue8m0_inv_f32(ue1);
      uint8_t* dst = dst_fp8 + (size_t)r1 * 64ull + 32;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<uint16_t*>(dst + col_p) =
            f32x2_to_e4m3x2_rn(p_d[pt][2] * inv1, p_d[pt][3] * inv1);
      }
      if (t == 0) dst_ue_b[(size_t)r1 * 2ull + 1ull] = ue1;
    }
  } else {
    if (v0) {
      __nv_bfloat16* dst = peel_out + (size_t)r0 * 64ull + 32;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(p_d[pt][0], p_d[pt][1]);
      }
    }
    if (v1) {
      __nv_bfloat16* dst = peel_out + (size_t)r1 * 64ull + 32;
#pragma unroll
      for (int pt = 0; pt < 4; ++pt) {
        const int col_p = pt * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(p_d[pt][2], p_d[pt][3]);
      }
    }
  }
}

// ============================================================================
// v0.10.0 Pillar 3 #12: Zero-Read V4 Idle NoisyQuant (`NOWRITE_IDLE_A`)
//   - Regenerates exact bit-identical centered triangular int8 codes in registers from 64-bit `seed`
//     (matching k_fill_idle_a / k_fill_idle_a_merkle_leaves with 0-bit diff!)
//   - Eliminates 16 MB DRAM write + 16 MB DRAM read per idle iteration (~128 us/iter saved!)
//   - WARPS=4, BM=64, BK=128, SMEM=11.0 KB -> 4 CTAs/SM = 16 warps/SM, 0 input transpose shuffles!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_noisy_quant_idle_from_seed(
    uint64_t seed,
    const float* __restrict__ sumsq, const float* __restrict__ amax,
    const uint32_t* __restrict__ noise_key8,
    const uint8_t* __restrict__ f_self,   // K x 32 FP8 E4M3
    uint8_t* __restrict__ prime_out,      // rows x K FP8 E4M3
    uint8_t* __restrict__ e_out,          // rows x 32 FP8 E4M3 (nullable)
    float* __restrict__ inv_alpha_out,    // rows (nullable)
    int rows, int k, bool alloc_aprime) {
  constexpr int NTHREADS = 128;
  constexpr int BM = 64;

  const int cta_row0 = blockIdx.x * BM;
  if (cta_row0 >= rows) return;

  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;    // 0..31
  const int g = lane >> 2;      // 0..7
  const int t = lane & 3;       // 0..3

  __shared__ alignas(16) uint8_t sE[BM][32];        // 2,048 B
  __shared__ float sAlpha[BM];                      //   256 B
  __shared__ float sBeta[BM];                       //   256 B
  __shared__ uint32_t sStripState[BM];              //   256 B
  __shared__ alignas(16) uint8_t sF[2][128][32];    // 8,192 B (total 11,008 B -> 4 CTAs/SM!)

  const int n_k128 = k >> 7;
  auto load_f_stage = [&](int stage, int k0) {
#pragma unroll
    for (int idx = tid; idx < 256; idx += NTHREADS) {
      const int fr = idx >> 1;
      const int fc16 = idx & 1;
      const int fc16_swiz = fc16 ^ ((fr >> 2) & 1);
      const int src_fr = nq_perm_f_row(fr);
      ops_cp_async16(ops_smem_u32(&sF[stage][fr][fc16_swiz * 16]),
                     f_self + (size_t)(k0 + src_fr) * 32ull + fc16 * 16, true);
    }
    ops_cp_async_commit();
  };

  if (n_k128 > 0) load_f_stage(0, 0);
  ops_pdl_wait();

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
      sStripState[lr] = nq_pack_strip_state(alpha, l2);
      if (inv_alpha_out) inv_alpha_out[r] = __frcp_rn(alpha);

      uint32_t key[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) key[i] = __ldg(noise_key8 + i);
      generate_noise_line_32(key, 0u, 0u, uint32_t(r), sE[lr]);
      if (e_out) {
        const uint4* src = reinterpret_cast<const uint4*>(sE[lr]);
        uint4* dst = reinterpret_cast<uint4*>(e_out + (size_t)r * 32ull);
        dst[0] = src[0];
        dst[1] = src[1];
      }
    } else {
      sAlpha[lr] = 1.0f;
      sBeta[lr] = 0.0f;
      sStripState[lr] = 0x00010000u;
      uint4* se4 = reinterpret_cast<uint4*>(sE[lr]);
      se4[0] = make_uint4(0u, 0u, 0u, 0u);
      se4[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  if (n_k128 > 0) ops_cp_async_wait<0>();
  __syncthreads();

  const int lr0 = wid * 16 + g;
  const int lr1 = wid * 16 + g + 8;
  const int r0 = cta_row0 + lr0;
  const int r1 = cta_row0 + lr1;
  const bool v0 = (r0 < rows);
  const bool v1 = (r1 < rows);
  const uint64_t rseed0 = seed ^ ((uint64_t)r0 * 0x9e3779b97f4a7c15ull);
  const uint64_t rseed1 = seed ^ ((uint64_t)r1 * 0x9e3779b97f4a7c15ull);

  auto load4 = [](const uint8_t* p) -> uint32_t {
    return *reinterpret_cast<const uint32_t*>(p);
  };
  const uint32_t a0 = load4(&sE[lr0][4 * t]);
  const uint32_t a1 = load4(&sE[lr1][4 * t]);
  const uint32_t a2 = load4(&sE[lr0][16 + 4 * t]);
  const uint32_t a3 = load4(&sE[lr1][16 + 4 * t]);

  const float alpha0 = sAlpha[lr0], beta0 = sBeta[lr0];
  const float alpha1 = sAlpha[lr1], beta1 = sBeta[lr1];
  uint32_t sb0_x4, se0_x4, sb1_x4, se1_x4;
  nq_unpack_strip_words(sStripState[lr0], sb0_x4, se0_x4);
  nq_unpack_strip_words(sStripState[lr1], sb1_x4, se1_x4);

  const int ldm_f_off = ((lane & 16) >> 1) + (lane & 7);
  const int ldm_f_h = (lane >> 3) & 1;
  uint8_t* p_ptr0 = prime_out + (size_t)r0 * (size_t)k + 16 * t;
  uint8_t* p_ptr1 = prime_out + (size_t)r1 * (size_t)k + 16 * t;

  for (int kt = 0; kt < n_k128; ++kt) {
    const int cur = kt & 1;
    const int nxt = cur ^ 1;
    const size_t k0 = (size_t)kt << 7;
    if (kt + 1 < n_k128) load_f_stage(nxt, int(k0 + 128ull));

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      const size_t k_off = k0 + (size_t)(kh * 64);
      const int u32_base = int(k_off >> 2);
      uint32_t ep0[4], ep1[4];
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const int col_even = kh * 64 + grp * 16;
        const int ldm_r = col_even + ldm_f_off;
        const int ldm_sw = (ldm_r >> 2) & 1;
        uint32_t b0_e, b1_e, b0_o, b1_o;
        ops_ldmatrix_x4(b0_e, b1_e, b0_o, b1_o, ops_smem_u32(&sF[cur][ldm_r][(ldm_f_h ^ ldm_sw) * 16]));

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0_e, b1_e, d0, d1, d2, d3);
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
        mma_m16n8k32_mxf8_unit(d4, d5, d6, d7, a0, a1, a2, a3, b0_o, b1_o, d4, d5, d6, d7);

        const int u32_col = u32_base + grp * 4 + t;
        const uint32_t qb0 = (v0 ? idle_a_gen_u32(rseed0, u32_col) : 0u) ^ 0x80808080u;
        float x0, x1, x2, x3;
        nq_dequant_scale_noise_f32x2(x0, x1,
                                     __byte_perm(qb0, 0x4B000000u, 0x7650u),
                                     __byte_perm(qb0, 0x4B000000u, 0x7651u), alpha0, beta0, d0, d1);
        nq_dequant_scale_noise_f32x2(x2, x3,
                                     __byte_perm(qb0, 0x4B000000u, 0x7652u),
                                     __byte_perm(qb0, 0x4B000000u, 0x7653u), alpha0, beta0, d4, d5);
        ep0[grp] = v0 ? nq_round_and_strip_x4(x0, x1, x2, x3, sb0_x4, se0_x4) : 0u;

        const uint32_t qb1 = (v1 ? idle_a_gen_u32(rseed1, u32_col) : 0u) ^ 0x80808080u;
        float y0, y1, y2, y3;
        nq_dequant_scale_noise_f32x2(y0, y1,
                                     __byte_perm(qb1, 0x4B000000u, 0x7650u),
                                     __byte_perm(qb1, 0x4B000000u, 0x7651u), alpha1, beta1, d2, d3);
        nq_dequant_scale_noise_f32x2(y2, y3,
                                     __byte_perm(qb1, 0x4B000000u, 0x7652u),
                                     __byte_perm(qb1, 0x4B000000u, 0x7653u), alpha1, beta1, d6, d7);
        ep1[grp] = v1 ? nq_round_and_strip_x4(y0, y1, y2, y3, sb1_x4, se1_x4) : 0u;
      }

      transpose4x4_u32_lanes(ep0[0], ep0[1], ep0[2], ep0[3], t);
      if (v0) {
        const uint4 out0 = make_uint4(ep0[0], ep0[1], ep0[2], ep0[3]);
        if (alloc_aprime) {
          *reinterpret_cast<uint4*>(p_ptr0 + k_off) = out0;
        } else {
          stg_cs_u4(p_ptr0 + k_off, out0);
        }
      }
      transpose4x4_u32_lanes(ep1[0], ep1[1], ep1[2], ep1[3], t);
      if (v1) {
        const uint4 out1 = make_uint4(ep1[0], ep1[1], ep1[2], ep1[3]);
        if (alloc_aprime) {
          *reinterpret_cast<uint4*>(p_ptr1 + k_off) = out1;
        } else {
          stg_cs_u4(p_ptr1 + k_off, out1);
        }
      }
    }

    if (kt + 1 < n_k128) {
      ops_cp_async_wait<0>();
      __syncthreads();
    }
  }
  ops_pdl_launch_dependents();
}

// ============================================================================
// Bit-Exact NoisyQuant (E @ F^T via Blackwell m16n8k32 FP8 MMA + strip rewrite)
// Legacy/B-side/idle/non-128-K fallback path (side == 1 SCALAR_PEEL_B, idle, or k % 128 != 0)
// ============================================================================
template <bool TC_PEEL_A, bool SCALAR_PEEL_B, bool FO_TILED_T, bool USE_F32X2 = true, bool FROM_FP8 = false>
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
    int rows, int k,
    const uint8_t* __restrict__ row_fp8 = nullptr,
    const uint8_t* __restrict__ ue8m0_row = nullptr,
    int peel_mode = 0,
    size_t slice_stride_rows = 0) {
  const int row0 = blockIdx.x * 16;
  if (row0 >= rows) return;
  const int tid = threadIdx.x;  // 0..127
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;    // 0..31

  __shared__ alignas(16) uint8_t sE[16][32];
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

  // 1. Pre-PDL phase: init sPeel (if SCALAR_PEEL_B) & prefetch immutable stage-0 F_self/F_other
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
  const int k32 = k >> 5;

  auto load_f_only_stage = [&](int stage, int k0) {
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

  auto load_fp8_codes_stage = [&](int stage, int k0) {
    if (tid < 64) {
      int gr = row0 + io_r;
      uint4 packed_u4 = make_uint4(0u, 0u, 0u, 0u);
      uint32_t sc_pair = 0x3F803F80u;
      if (gr < rows) {
        uint4 raw;
        uint8_t s_byte;
        const int col = k0 + io_c16 * 16;
        if (slice_stride_rows > 0ull) {
          const int s_idx = col >> 11;
          const int c_loc = col & 2047;
          raw = ldg_cs_u4(row_fp8 + (size_t)s_idx * (slice_stride_rows * 2048ull) + (size_t)gr * 2048ull + c_loc);
          s_byte = __ldg(ue8m0_row + (size_t)s_idx * (slice_stride_rows * 64ull) + (size_t)gr * 64ull + (c_loc >> 5));
        } else {
          raw = ldg_cs_u4(row_fp8 + (size_t)gr * k + col);
          s_byte = __ldg(ue8m0_row + (size_t)gr * k32 + (col >> 5));
        }
        prequant_block16_u4_nostats_ue(raw, s_byte, sc_pair, packed_u4);
      }
      *reinterpret_cast<uint4*>(&sCodes[stage][io_r][io_c16_swiz * 16]) = packed_u4;
      reinterpret_cast<uint32_t*>(sScales[stage][io_r])[io_c16] = sc_pair;
    }
  };

  auto load_stage = [&](int stage, int k0) {
    if constexpr (FROM_FP8) {
      load_f_only_stage(stage, k0);
      load_fp8_codes_stage(stage, k0);
    } else {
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
      load_f_only_stage(stage, k0);
    }
  };

  if constexpr (FROM_FP8 || TC_PEEL_A) {
    if (n_k64 > 0) load_f_only_stage(0, 0);
    ops_pdl_wait();
    if (n_k64 > 0) {
      if constexpr (FROM_FP8) {
        load_fp8_codes_stage(0, 0);
      } else {
        if (tid < 64) {
          int gr = row0 + io_r;
          ops_cp_async16(ops_smem_u32(&sCodes[0][io_r][io_c16_swiz * 16]),
                         codes + (size_t)gr * k + io_c16 * 16, gr < rows);
        }
        if (tid < 16) {
          int gr = row0 + tid;
          ops_cp_async16(ops_smem_u32(sScales[0][tid]),
                         scales + (size_t)gr * nblocks, (gr < rows) && (scales != nullptr));
        }
        ops_cp_async_commit();
      }
    }
  } else {
    if (n_k64 > 0) load_stage(0, 0);
  }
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
      sAlpha[tid] = 1.0f;
      sBeta[tid] = 0.0f;
      sStripBound[tid] = 0;
      sStripExpOr1[tid] = 1;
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

      const float sc0 = (r0 < rows && (FROM_FP8 || scales != nullptr)) ? bf16_to_f32(sScales[cur][g][local_blk]) : 1.0f;
      const float sc1 = (r1 < rows && (FROM_FP8 || scales != nullptr)) ? bf16_to_f32(sScales[cur][g + 8][local_blk]) : 1.0f;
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
    if (peel_mode == kPeelModeInt8 || peel_mode == kPeelModeMxfp8) {
      float (*sP)[32] = reinterpret_cast<float (*)[32]>(&sCodes[0][0][0]);  // 2048 B dead sCodes
      sP[g][col_p + 0] = p_d0;
      sP[g][col_p + 1] = p_d1;
      sP[g + 8][col_p + 0] = p_d2;
      sP[g + 8][col_p + 1] = p_d3;
      __syncthreads();
      uint8_t* dst_b = reinterpret_cast<uint8_t*>(peel_out);
      for (int lr = wid; lr < 16; lr += 4) {
        const int r = row0 + lr;
        if (r >= rows) continue;
        float v0 = sBeta[lr] * e4m3_to_f32(sE[lr][lane]);
        float amax0 = fabsf(v0);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, off));
        }
        float v1 = sP[lr][lane];
        float amax1 = fabsf(v1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, off));
        }
        if (peel_mode == kPeelModeInt8) {
          const float sc0 = (amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
          const float inv0 = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
          const float sc1 = (amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
          const float inv1 = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;
          dst_b[(size_t)r * 64ull + lane] = static_cast<uint8_t>(f32_to_i8_sym_rn(v0, inv0));
          dst_b[(size_t)r * 64ull + 32 + lane] = static_cast<uint8_t>(f32_to_i8_sym_rn(v1, inv1));
          if (lane == 0) {
            float2* dst_sc = reinterpret_cast<float2*>(dst_b + peel_i8_scale_offset(rows));
            dst_sc[r] = make_float2(sc0, sc1);
          }
        } else {
          const uint8_t ue0 = f32_amax_to_ue8m0_e4m3(amax0);
          const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(amax1);
          dst_b[(size_t)r * 64ull + lane] = f32_to_e4m3_rn(v0 * ue8m0_inv_f32(ue0));
          dst_b[(size_t)r * 64ull + 32 + lane] = f32_to_e4m3_rn(v1 * ue8m0_inv_f32(ue1));
          if (lane == 0) {
            uint16_t* dst_ue = reinterpret_cast<uint16_t*>(dst_b + peel_ue_offset(rows));
            dst_ue[r] = uint16_t(ue0) | (uint16_t(ue1) << 8);
          }
        }
      }
    } else {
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
    }
  } else if constexpr (SCALAR_PEEL_B) {
    if (peel_mode == kPeelModeInt8 || peel_mode == kPeelModeMxfp8) {
      uint8_t* dst_b = reinterpret_cast<uint8_t*>(peel_out);
      for (int lr = wid; lr < 16; lr += 4) {
        const int r = row0 + lr;
        if (r >= rows) continue;
        float v0 = sPeel[lr][lane];
        float amax0 = fabsf(v0);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, off));
        }
        float v1 = -sBeta[lr] * e4m3_to_f32(sE[lr][lane]);
        float amax1 = fabsf(v1);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, off));
        }
        if (peel_mode == kPeelModeInt8) {
          const float sc0 = (amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
          const float inv0 = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
          const float sc1 = (amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
          const float inv1 = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;
          dst_b[(size_t)r * 64ull + lane] = static_cast<uint8_t>(f32_to_i8_sym_rn(v0, inv0));
          dst_b[(size_t)r * 64ull + 32 + lane] = static_cast<uint8_t>(f32_to_i8_sym_rn(v1, inv1));
          if (lane == 0) {
            float2* dst_sc = reinterpret_cast<float2*>(dst_b + peel_i8_scale_offset(rows));
            dst_sc[r] = make_float2(sc0, sc1);
          }
        } else {
          const uint8_t ue0 = f32_amax_to_ue8m0_e4m3(amax0);
          const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(amax1);
          dst_b[(size_t)r * 64ull + lane] = f32_to_e4m3_rn(v0 * ue8m0_inv_f32(ue0));
          dst_b[(size_t)r * 64ull + 32 + lane] = f32_to_e4m3_rn(v1 * ue8m0_inv_f32(ue1));
          if (lane == 0) {
            uint16_t* dst_ue = reinterpret_cast<uint16_t*>(dst_b + peel_ue_offset(rows));
            dst_ue[r] = uint16_t(ue0) | (uint16_t(ue1) << 8);
          }
        }
      }
    } else {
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
}

// Fast 1-warp-per-row (4 warps/CTA) BF16 [rows, 64] -> Packed MXFP8 peel converter:
//   - dst_fp8[rows][64] E4M3 (0..31 = half 0, 32..63 = half 1)
//   - dst_ue[rows]      uint16_t(ue0 | (ue1 << 8)) at byte offset peel_ue_offset(rows)
__global__ __launch_bounds__(128, 8)
void k_quantize_peel_mxfp8(const __nv_bfloat16* __restrict__ src_bf16,
                           void* __restrict__ dst_mxfp8, int rows) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  if (r >= rows) return;

  const __nv_bfloat16* row_in = src_bf16 + (size_t)r * 64ull;
  uint8_t* dst_fp8 = reinterpret_cast<uint8_t*>(dst_mxfp8);
  uint16_t* dst_ue = reinterpret_cast<uint16_t*>(dst_fp8 + peel_ue_offset(rows));

  // Half 0: cols 0..31
  float v0 = __bfloat162float(__ldg(row_in + lane));
  float amax0 = fabsf(v0);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, off));
  }
  const uint8_t ue0 = f32_amax_to_ue8m0_e4m3(amax0);
  const float inv0 = ue8m0_inv_f32(ue0);
  dst_fp8[(size_t)r * 64ull + lane] = f32_to_e4m3_rn(v0 * inv0);

  // Half 1: cols 32..63
  float v1 = __bfloat162float(__ldg(row_in + 32 + lane));
  float amax1 = fabsf(v1);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, off));
  }
  const uint8_t ue1 = f32_amax_to_ue8m0_e4m3(amax1);
  const float inv1 = ue8m0_inv_f32(ue1);
  dst_fp8[(size_t)r * 64ull + 32 + lane] = f32_to_e4m3_rn(v1 * inv1);

  if (lane == 0) {
    dst_ue[r] = uint16_t(ue0) | (uint16_t(ue1) << 8);
  }
}

// Fast 1-warp-per-row (4 warps/CTA) BF16 [rows, 64] -> Packed INT8 peel converter:
//   - dst_i8[rows][64]  int8_t (0..31 = half 0, 32..63 = half 1)
//   - dst_sc[rows]      float2(max_abs0/127, max_abs1/127) at byte offset peel_i8_scale_offset(rows)
__global__ __launch_bounds__(128, 8)
void k_quantize_peel_int8(const __nv_bfloat16* __restrict__ src_bf16,
                          void* __restrict__ dst_i8_out, int rows) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + wid;
  if (r >= rows) return;

  const __nv_bfloat16* row_in = src_bf16 + (size_t)r * 64ull;
  uint8_t* dst_i8 = reinterpret_cast<uint8_t*>(dst_i8_out);
  float2* dst_sc = reinterpret_cast<float2*>(dst_i8 + peel_i8_scale_offset(rows));

  float v0 = __bfloat162float(__ldg(row_in + lane));
  float amax0 = fabsf(v0);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, off));
  }
  const float sc0 = (amax0 > 0.0f) ? (amax0 * (1.0f / 127.0f)) : 0.0f;
  const float inv0 = (amax0 > 0.0f) ? (127.0f / amax0) : 0.0f;
  dst_i8[(size_t)r * 64ull + lane] = static_cast<uint8_t>(f32_to_i8_sym_rn(v0, inv0));

  float v1 = __bfloat162float(__ldg(row_in + 32 + lane));
  float amax1 = fabsf(v1);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, off));
  }
  const float sc1 = (amax1 > 0.0f) ? (amax1 * (1.0f / 127.0f)) : 0.0f;
  const float inv1 = (amax1 > 0.0f) ? (127.0f / amax1) : 0.0f;
  dst_i8[(size_t)r * 64ull + 32 + lane] = static_cast<uint8_t>(f32_to_i8_sym_rn(v1, inv1));

  if (lane == 0) {
    dst_sc[r] = make_float2(sc0, sc1);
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
  ptx_generate_noise_line_32_fast(w, dst32);
}

// 4-lane cooperative noise-line decode from quad-lane BLAKE3 outputs with predicated store.
// Caller MUST enter with all 32 warp lanes converged (width-4 butterfly shuffles).
__device__ __forceinline__ void decode_prep_e_from_b3_words_quad_pred(
    uint32_t out_lo, uint32_t out_hi, uint8_t* dst32, bool active) {
  const uint32_t lane4 = uint32_t(threadIdx.x) & 3u;
  uint32_t ssq = ptx_noise_ssq_dp4a(out_lo, 0u);
  ssq = ptx_noise_ssq_dp4a(out_hi, ssq);
  ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, 1, 4);
  ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, 2, 4);
  const uint32_t s_bf16x2 = ptx_noise_line_scale_bf16x2(ssq);
  const uint32_t e_lo = ptx_noise_word_to_e4m3x4(out_lo, s_bf16x2);
  const uint32_t e_hi = ptx_noise_word_to_e4m3x4(out_hi, s_bf16x2);
  if (active) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(dst32);
    dst[lane4] = e_lo;
    dst[lane4 + 4u] = e_hi;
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

// Single shared L0I-resident 2-lane cooperative Duo BLAKE3 engine for decode-prep Stage 2 when total_leaves > 64:
// 256 threads = 128 duos across 8 warps -> hashes up to 80 leaves (wo_b M=4,8,16) in 1 single pass (4x fewer shuffles!).
__noinline__ __device__ void b3_compress_blocks_smem_duo(
    uint32_t cv_saddr, uint32_t msg_saddr, uint32_t out_saddr,
    uint32_t ctr_lo, uint32_t block_len, uint32_t flags, uint32_t n_blocks, bool write_out) {
  const uint32_t lane2 = uint32_t(threadIdx.x) & 1u;
  uint32_t cv0, cv1, cv2, cv3;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(cv0), "=r"(cv1) : "r"(cv_saddr + (lane2 << 3)));
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(cv2), "=r"(cv3) : "r"(cv_saddr + 16u + (lane2 << 3)));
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
    blake3_compress_duo_r12(cv0, cv1, cv2, cv3, msg, ctr_lo, 0u, block_len, bf, rot12, cv0, cv1, cv2, cv3);
  }

  if (write_out) {
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" :: "r"(out_saddr + (lane2 << 3)), "r"(cv0), "r"(cv1) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" :: "r"(out_saddr + 16u + (lane2 << 3)), "r"(cv2), "r"(cv3) : "memory");
  }
}

struct alignas(16) DecPrepScratch {
  float alpha[16];          //   64 B (offset 0)
  float beta[16];           //   64 B (offset 64)
  uint32_t strip_state[16]; //   64 B (offset 128) -- packed via nq_pack_strip_state(alpha, l2)
  uint8_t e_lines[16][32];  //  512 B (offset 192)
  uint32_t peel_done;       //    4 B (offset 704) -- self-reset on last CTA & reset by Stage123!
  uint32_t mine_on;         //    4 B (offset 708) -- 1=active PoUW mining, 0=fast bypass!
  uint32_t pad[2];          //    8 B (offset 712)
  float peel_accum[16][32]; // 2048 B (offset 720) -- zeroed by Stage123 kernel every launch!
};
static_assert(sizeof(DecPrepScratch) <= 4096, "DecPrepScratch must fit in 4 KB");

__device__ __forceinline__ bool decode_prep_mine_active(const DecodeStats* d_dec_stats) {
  if (d_dec_stats == nullptr) return true;
  uint32_t dis;
  asm volatile("ld.global.cv.u32 %0, [%1];\n" : "=r"(dis) : "l"(&d_dec_stats->mine_disabled));
  return dis == 0u;
}

template <int LEAF_BYTES>
constexpr size_t dec_prep_smem_stage123_bytes() {
  constexpr size_t leaf_stride = size_t(LEAF_BYTES) + 16ull;
  constexpr size_t max_lc = (LEAF_BYTES == 1024) ? 32ull : 64ull;
  constexpr size_t max_ls = (LEAF_BYTES == 1024) ? 8ull : 16ull;
  constexpr size_t raw_sz = max_lc * leaf_stride + max_ls * leaf_stride +
                            (max_lc + max_lc / 2ull + max_ls + max_ls / 2ull) * 32ull + 1024ull;
  return (raw_sz + 255ull) & ~255ull;
}

template <int LEAF_BYTES, bool FO_TILED_T>
constexpr size_t dec_prep_smem_1cta_bytes() {
  constexpr size_t leaf_stride = size_t(LEAF_BYTES) + 16ull;
  constexpr size_t max_lc = (LEAF_BYTES == 1024) ? 32ull : 64ull;
  constexpr size_t max_ls = (LEAF_BYTES == 1024) ? 8ull : 16ull;
  constexpr size_t raw_sz = max_lc * leaf_stride + max_ls * leaf_stride +
                            (max_lc + max_lc / 2ull + max_ls + max_ls / 2ull) * 32ull +
                            512ull + 1024ull + 4096ull + (FO_TILED_T ? 4096ull : 6144ull);
  return (raw_sz + 255ull) & ~255ull;
}

static_assert(dec_prep_smem_stage123_bytes<128>() <= 48128, "stage123<128> must fit in 48 KB");
static_assert(dec_prep_smem_stage123_bytes<256>() <= 48128, "stage123<256> must fit in 48 KB");
static_assert(dec_prep_smem_stage123_bytes<512>() <= 48128, "stage123<512> must fit in 48 KB");
static_assert(dec_prep_smem_stage123_bytes<1024>() <= 48128, "stage123<1024> must fit in 48 KB");

template <bool FUSE_RMSNORM, bool FO_TILED_T, bool QUAD_B3 = false, int LEAF_BYTES = 1024>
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
  static_assert(LEAF_BYTES == 128 || LEAF_BYTES == 256 || LEAF_BYTES == 512 || LEAF_BYTES == 1024,
                "LEAF_BYTES must be a Cert-V4 HashId leaf size");
  constexpr int LEAF_STRIDE = LEAF_BYTES + 16;
  constexpr int LEAF_SHIFT = (LEAF_BYTES == 128) ? 7 : (LEAF_BYTES == 256) ? 8 : (LEAF_BYTES == 512) ? 9 : 10;
  constexpr uint32_t LEAF_NBLKS = uint32_t(LEAF_BYTES >> 6);
  constexpr uint8_t HASH_ID_A = (LEAF_BYTES == 128) ? kHashId128
                              : (LEAF_BYTES == 256) ? kHashId256
                              : (LEAF_BYTES == 512) ? kHashId512
                                                    : kHashId1024;
  constexpr int MAX_LC = (LEAF_BYTES == 1024) ? 32 : 64;
  constexpr int MAX_LS = (LEAF_BYTES == 1024) ? 8 : 16;
  constexpr size_t OFF_SCALES = size_t(MAX_LC) * size_t(LEAF_STRIDE);
  constexpr size_t OFF_CV_C0 = OFF_SCALES + size_t(MAX_LS) * size_t(LEAF_STRIDE);
  constexpr size_t OFF_CV_C1 = OFF_CV_C0 + size_t(MAX_LC) * 32ull;
  constexpr size_t OFF_CV_S0 = OFF_CV_C1 + size_t(MAX_LC / 2) * 32ull;
  constexpr size_t OFF_CV_S1 = OFF_CV_S0 + size_t(MAX_LS) * 32ull;
  constexpr size_t OFF_SE = OFF_CV_S1 + size_t(MAX_LS / 2) * 32ull;
  constexpr size_t OFF_SPRIME = OFF_SE + 512ull;
  constexpr size_t OFF_SF = OFF_SPRIME + 1024ull;
  constexpr size_t OFF_SFO = OFF_SF + 4096ull;

  extern __shared__ __align__(16) uint8_t dsmem[];
  uint8_t* sCodes_raw = dsmem;
  uint8_t* sScales_raw = dsmem + OFF_SCALES;
  uint32_t* sCvsC_0 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_C0);
  uint32_t* sCvsC_1 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_C1);
  uint32_t* sCvsS_0 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_S0);
  uint32_t* sCvsS_1 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_S1);
  uint8_t* sE_raw = dsmem + OFF_SE;
  uint8_t* sPrime_raw = dsmem + OFF_SPRIME;
  uint8_t* sF_raw = dsmem + OFF_SF;
  uint8_t* sFo_raw = dsmem + OFF_SFO;

  __shared__ alignas(16) uint32_t sKeyA[8];
  __shared__ alignas(16) uint32_t sNka[8];
  __shared__ alignas(16) uint32_t sSeedASubkey[8];
  __shared__ float sAlpha[16];
  __shared__ float sBeta[16];
  __shared__ uint32_t sStripState[16];
  __shared__ float sRowSsq[4][2];
  __shared__ float sRowAmax[4][2];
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

  auto load_f_stage = [&](int stg, int k0, bool load_fa) {
    if (tid < 128) {
      if (load_fa) {
        ops_cp_async16(ops_smem_u32(&sF(stg, f_r, f_c16_swiz * 16)),
                       f_a + (size_t)(k0 + f_r) * 32ull + f_c16 * 16, true);
      }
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
  if (n_k64 > 0) load_f_stage(0, 0, true);
  ops_pdl_launch_dependents();
  ops_pdl_wait();
  if (tid == 0) sMineOn = decode_prep_mine_active(d_dec_stats) ? 1u : 0u;
  __syncthreads();
  const bool mine_on = (sMineOn != 0u);

  auto sCodePtr = [&](int byte_off) -> uint8_t* {
    return sCodes_raw + byte_off + ((byte_off >> LEAF_SHIFT) << 4);
  };
  auto sScalePtr = [&](int elem_idx) -> uint16_t* {
    int boff = elem_idx << 1;
    return reinterpret_cast<uint16_t*>(sScales_raw + boff + ((boff >> LEAF_SHIFT) << 4));
  };

  // Stage 1 (8 warps): Paired 16-elem prequant_block16_u4 (+ 2 warps/row when m<=4 for !FUSE_RMSNORM!)
  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;
  const float inv_k = 1.0f / float(k);

  auto store_row_alpha_1cta = [&](int r, float ssq_tot, float rmax_tot) {
    const float delta_r = bf16_to_f32(0x4035u);
    const float delta_over_std = bf16_to_f32(0x3835u);
    float l2 = fmaxf(round_l2_grid(sqrtf(ssq_tot * inv_k)), kNormFloor);
    float linf = fmaxf(rndb(rmax_tot), kNormFloor);
    float nb = bf16_fma_f32(delta_r, l2, linf);
    float alpha = rndb(kQuantMax / nb);
    sAlpha[r] = alpha;
    inv_alpha_out[r] = __frcp_rn(alpha);
    if (mine_on) {
      sBeta[r] = rndb(rndb(alpha * l2) * delta_over_std);
      sStripState[r] = nq_pack_strip_state(alpha, l2);
    } else {
      sBeta[r] = 0.0f;
      sStripState[r] = 0x00010000u;
    }
  };

  if constexpr (!FUSE_RMSNORM) {
    const int nblocks16 = k >> 4;
    if (m <= 4) {
      const int r = wid & 3;
      const int half = wid >> 2;
      if (r < m) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)r * k);
        const uint8_t* sc_row = ue8m0_row + (size_t)r * k32;
        uint4* gc_row4 = reinterpret_cast<uint4*>(codes_out + (size_t)r * k);
        uint32_t* gs_row2 = reinterpret_cast<uint32_t*>(scales_out + (size_t)r * nblocks);
        const int c_row_off = r * k;
        const int s_row_off = r * nblocks;
        float ssq = 0.0f, rmax = 0.0f;
        for (int b16 = half * 32 + lane; b16 < nblocks16; b16 += 64) {
          uint4 raw = __ldg(x_row4 + b16);
          uint8_t s_byte = __ldg(sc_row + (b16 >> 1));
          float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
          uint16_t sc_h0, sc_h1;
          uint4 packed_u4;
          prequant_block16_u4(raw, a_scale, sc_h0, sc_h1, packed_u4, ssq, rmax);
          const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
          if (mine_on) {
            gs_row2[b16] = sc_pair;
            gc_row4[b16] = packed_u4;
          }
          *reinterpret_cast<uint32_t*>(sScalePtr(s_row_off + (b16 << 1))) = sc_pair;
          *reinterpret_cast<uint4*>(sCodePtr(c_row_off + (b16 << 4))) = packed_u4;
        }
        rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
        if (lane == 0) {
          sRowSsq[r][half] = ssq;
          sRowAmax[r][half] = rmax;
        }
      }
      __syncthreads();
      if (wid < m && lane == 0) {
        store_row_alpha_1cta(wid, sRowSsq[wid][0] + sRowSsq[wid][1], fmaxf(sRowAmax[wid][0], sRowAmax[wid][1]));
      }
    } else {
      for (int r = wid; r < m; r += 8) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)r * k);
        const uint8_t* sc_row = ue8m0_row + (size_t)r * k32;
        uint4* gc_row4 = reinterpret_cast<uint4*>(codes_out + (size_t)r * k);
        uint32_t* gs_row2 = reinterpret_cast<uint32_t*>(scales_out + (size_t)r * nblocks);
        const int c_row_off = r * k;
        const int s_row_off = r * nblocks;
        float ssq = 0.0f, rmax = 0.0f;
        for (int b16 = lane; b16 < nblocks16; b16 += 32) {
          uint4 raw = __ldg(x_row4 + b16);
          uint8_t s_byte = __ldg(sc_row + (b16 >> 1));
          float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
          uint16_t sc_h0, sc_h1;
          uint4 packed_u4;
          prequant_block16_u4(raw, a_scale, sc_h0, sc_h1, packed_u4, ssq, rmax);
          const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
          if (mine_on) {
            gs_row2[b16] = sc_pair;
            gc_row4[b16] = packed_u4;
          }
          *reinterpret_cast<uint32_t*>(sScalePtr(s_row_off + (b16 << 1))) = sc_pair;
          *reinterpret_cast<uint4*>(sCodePtr(c_row_off + (b16 << 4))) = packed_u4;
        }
        rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
        if (lane == 0) store_row_alpha_1cta(r, ssq, rmax);
      }
    }
  } else {
    for (int r = wid; r < m; r += 8) {
      uint64_t* gc_row = reinterpret_cast<uint64_t*>(codes_out + (size_t)r * k);
      uint16_t* gs_row = scales_out + (size_t)r * nblocks;
      const int c_row_off = r * k;
      const int s_row_off = r * nblocks;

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
      const float rms_inv = rsqrtf(sq * inv_k + eps);

      const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
      float ssq = 0.0f, rmax = 0.0f;
      for (int b = lane; b < nblocks; b += 32) {
        float v[8];
        float bmax = min_amax;
        uint4 raw = x4[b];
        uint4 wv = w4[b];
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&raw);
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = rndb(bf16_to_f32(wh[j]) * (bf16_to_f32(xh[j]) * rms_inv));
          bmax = fmaxf(bmax, fabsf(v[j]));
        }
        uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
        if (mine_on) gs_row[b] = sc_h;
        *sScalePtr(s_row_off + b) = sc_h;
        float sc = bf16_to_f32(sc_h);
        float inv_sc = ptx_rcp_newton_bf16_scale(sc);

        uint32_t p_lo, p_hi, b_ssq;
        ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
        uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);
        uint64_t packed = uint64_t(p_lo) | (uint64_t(p_hi) << 32);
        if (mine_on) gc_row[b] = packed;
        *reinterpret_cast<uint64_t*>(sCodePtr(c_row_off + (b << 3))) = packed;
        ssq += float(b_ssq) * (sc * sc);
        rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
      }
      rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
      if (lane == 0) store_row_alpha_1cta(r, ssq, rmax);
    }
  }

  auto sE = [&](int r, int c) -> uint8_t& { return sE_raw[r * 32 + c]; };
  auto sPrime = [&](int r, int c) -> uint8_t& { return sPrime_raw[r * 64 + c]; };

  if (mine_on) {
    // Zero unused tail of the final code/scale Merkle leaf (disjoint from Stage 1 writes, 0 extra syncs!)
    const size_t bytes_c = (size_t)m * (size_t)k;
    const size_t bytes_s = (size_t)m * (size_t)nblocks * 2ull;
    const int lc = (int)((bytes_c + size_t(LEAF_BYTES) - 1ull) >> LEAF_SHIFT);
    const int ls = (int)((bytes_s + size_t(LEAF_BYTES) - 1ull) >> LEAF_SHIFT);
    const int leaf_u4 = LEAF_BYTES >> 4;
    const int c_tail_start = int(bytes_c - (size_t)(lc - 1) * size_t(LEAF_BYTES));
    if (c_tail_start < LEAF_BYTES) {
      uint4* tail_c = reinterpret_cast<uint4*>(sCodes_raw + (size_t)(lc - 1) * size_t(LEAF_STRIDE));
      int q = (c_tail_start >> 4) + tid;
      if (q < leaf_u4) tail_c[q] = make_uint4(0u, 0u, 0u, 0u);
    }
    const int s_tail_start = int(bytes_s - (size_t)(ls - 1) * size_t(LEAF_BYTES));
    if (s_tail_start < LEAF_BYTES) {
      uint4* tail_s = reinterpret_cast<uint4*>(sScales_raw + (size_t)(ls - 1) * size_t(LEAF_STRIDE));
      int q = (s_tail_start >> 4) + tid;
      if (q < leaf_u4) tail_s[q] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    if constexpr (QUAD_B3) {
      const int qid = lane >> 2;
      const uint32_t lane4 = uint32_t(lane) & 3u;

      // Stage 2: 1-pass Duo (total_leaves > 64 -> wo_b 80 leaves across all 8 warps) or 1-pass Quad (<= 64)
      const int total_leaves = lc + ls;
      if (total_leaves > 64) {
        const int dpw = (total_leaves + 7) >> 3;
        const int dl = lane >> 1;
        const int lidx = wid * dpw + dl;
        const bool active = (dl < dpw) && (lidx < total_leaves);
        if (__any_sync(0xFFFFFFFFu, active)) {
          const int safe_lidx = active ? lidx : 0;
          const bool is_s = (safe_lidx >= lc);
          const int leaf = is_s ? (safe_lidx - lc) : safe_lidx;
          const bool single_leaf = ((is_s ? ls : lc) == 1);
          const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * size_t(LEAF_STRIDE);
          uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
          uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
          b3_compress_blocks_smem_duo(
              ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
              uint32_t(leaf), 64u, flags, LEAF_NBLKS, active);
        }
      } else {
        const int n_leaf_warps = (total_leaves <= 32) ? 4 : 8;
        const int qpw = (total_leaves + n_leaf_warps - 1) / n_leaf_warps;
        if (wid < n_leaf_warps) {
          const int lidx = wid * qpw + qid;
          const bool active = (qid < qpw) && (lidx < total_leaves);
          if (__any_sync(0xFFFFFFFFu, active)) {
            const int safe_lidx = active ? lidx : 0;
            const bool is_s = (safe_lidx >= lc);
            const int leaf = is_s ? (safe_lidx - lc) : safe_lidx;
            const bool single_leaf = ((is_s ? ls : lc) == 1);
            const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * size_t(LEAF_STRIDE);
            uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
            uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
            b3_compress_blocks_smem_quad(
                ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
                uint32_t(leaf), 64u, flags, LEAF_NBLKS, active);
          }
        }
      }
      __syncthreads();

      // Stage 2b (multi-warp pre-pass across all 8 warps = 64 quads when total_p > 8)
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
        int pidx = wid * 8 + qid;
        bool active = (pidx < total_p);
        bool do_s = active && (pidx >= next_c);
        int idx = do_s ? (pidx - next_c) : (active ? pidx : 0);
        uint32_t* src = do_s ? src_s : src_c;
        uint32_t* dst = do_s ? dst_s : dst_c;
        int cur = do_s ? cur_s : cur_c;
        int l = idx * 2, r = l + 1;
        bool do_hash = active && (r < cur);
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
          b3_compress_blocks_smem_quad(
              ops_smem_u32(sKeyA),
              ops_smem_u32(do_hash ? (src + l * 8) : src_c),
              ops_smem_u32(dst + idx * 8),
              0u, 64u, flags, 1u, do_hash);
        }
        if (active && !do_hash) {
          dst[idx * 8 + lane4] = src[l * 8 + lane4];
          dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
        }
        __syncthreads();
        if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
        if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
      }

      // Stage 2b (<= 8 parents) + register-chained Stage 3 in Warp 0, while Warp 1 zeroes unused rows!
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
          if (__any_sync(0xFFFFFFFFu, do_hash)) {
            uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
            b3_compress_blocks_smem_quad(
                ops_smem_u32(sKeyA),
                ops_smem_u32(do_hash ? (src + l * 8) : src_c),
                ops_smem_u32(dst + idx * 8),
                0u, 64u, flags, 1u, do_hash);
          }
          if (active && !do_hash) {
            dst[idx * 8 + lane4] = src[l * 8 + lane4];
            dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
          }
          __syncwarp(0xFFFFFFFFu);
          if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
          if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
        }

        uint32_t key[8], rc[8], rs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          key[i] = sKeyA[i];
          rc[i] = src_c[i];
          rs[i] = src_s[i];
        }
        finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(m), HASH_ID_A, 4u, a_keys_out, sNka);
        if (m <= 8) {
          // Fast path: Warp 0 immediately computes all m <= 8 E_A lines with 0 __syncthreads()!
          __syncwarp(0xFFFFFFFFu);
          const bool active = (qid < m);
          if (__any_sync(0xFFFFFFFFu, active)) {
            const uint32_t nka_lo = sNka[lane4];
            const uint32_t nka_hi = sNka[lane4 + 4u];
            const uint32_t m0 = active ? (uint32_t(qid) << 16) : 0u;
            uint32_t out_lo, out_hi;
            blake3_compress_quad_zero15(nka_lo, nka_hi, m0, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, out_lo, out_hi);
            decode_prep_e_from_b3_words_quad_pred(out_lo, out_hi, &sE(active ? qid : 0, 0), active);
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
          sStripState[lane] = 0x00010000u;
        }
      }
      if (m > 8) {
        __syncthreads();
        // Stage 4a (4-Lane Parallel E_A via blake3_compress_quad_zero15 + quad E decode: zero SMEM staging!)
        const int rpw = (m + 3) >> 2;
        if (wid < 4) {
          const int r = wid * rpw + qid;
          const bool active = (qid < rpw) && (r < m);
          if (__any_sync(0xFFFFFFFFu, active)) {
            const uint32_t nka_lo = sNka[lane4];
            const uint32_t nka_hi = sNka[lane4 + 4u];
            const uint32_t m0 = active ? (uint32_t(r) << 16) : 0u;
            uint32_t out_lo, out_hi;
            blake3_compress_quad_zero15(nka_lo, nka_hi, m0, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, out_lo, out_hi);
            decode_prep_e_from_b3_words_quad_pred(out_lo, out_hi, &sE(active ? r : 0, 0), active);
          }
        }
      }
    } else {
      // Scalar fallback (!QUAD_B3)
      const int total_leaves = lc + ls;
      const int lpw = (total_leaves + 3) >> 2;
      if (wid < 4 && lane < lpw) {
        const int lidx = wid * lpw + lane;
        if (lidx < total_leaves) {
          const bool is_s = (lidx >= lc);
          const int leaf = is_s ? (lidx - lc) : lidx;
          const bool single_leaf = ((is_s ? ls : lc) == 1);
          const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * size_t(LEAF_STRIDE);
          uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
          uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
          b3_compress_blocks_smem(
              ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
              uint32_t(leaf), 64u, flags, LEAF_NBLKS);
        }
      }
      __syncthreads();

      int cur_c = lc;
      int cur_s = ls;
      uint32_t* src_c = sCvsC_0;
      uint32_t* dst_c = sCvsC_1;
      uint32_t* src_s = sCvsS_0;
      uint32_t* dst_s = sCvsS_1;
      if (cur_c > 32) {
        // 1-level pre-pass when lc > 32 (next_c <= 32 on Warp 0, next_s <= 8 on Warp 1)
        const int next_c = (cur_c + 1) >> 1;
        const int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
        if (wid == 0 && lane < next_c) {
          int l = lane * 2, r = l + 1;
          if (r >= cur_c) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_c + l * 8);
            uint4* d4 = reinterpret_cast<uint4*>(dst_c + lane * 8);
            d4[0] = s4[0]; d4[1] = s4[1];
          } else {
            b3_compress_blocks_smem(ops_smem_u32(sKeyA), ops_smem_u32(src_c + l * 8),
                                    ops_smem_u32(dst_c + lane * 8), 0u, 64u, B3F_KEYED_HASH | B3F_PARENT, 1u);
          }
        } else if (wid == 1 && lane < next_s) {
          int l = lane * 2, r = l + 1;
          if (r >= cur_s) {
            const uint4* s4 = reinterpret_cast<const uint4*>(src_s + l * 8);
            uint4* d4 = reinterpret_cast<uint4*>(dst_s + lane * 8);
            d4[0] = s4[0]; d4[1] = s4[1];
          } else {
            uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur_s == 2) ? B3F_ROOT : 0u);
            b3_compress_blocks_smem(ops_smem_u32(sKeyA), ops_smem_u32(src_s + l * 8),
                                    ops_smem_u32(dst_s + lane * 8), 0u, 64u, flags, 1u);
          }
        }
        __syncthreads();
        cur_c = next_c; { uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
        if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
      }

      if (wid == 0) {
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

        uint32_t* sTmp3 = reinterpret_cast<uint32_t*>(sPrime_raw);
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
          msg1[9] = uint32_t(HASH_ID_A) | (4u << 8);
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
            a_keys_out->hash_id_a = uint32_t(HASH_ID_A);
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
          sStripState[lane] = 0x00010000u;
        }
      }
      __syncthreads();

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
      sStripState[tid] = 0x00010000u;
    }
  }
  if (n_k64 > 0) ops_cp_async_wait<0>();
  __syncthreads();

  // Stage 4b (8 warps, 0 sub/ks loops, XOR-swizzled sF/sPrime/sFo_t -> 0 bank conflicts!)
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
  const uint32_t a0 = mine_on ? load4(&sE(g, 4 * t)) : 0u;
  const uint32_t a1 = (mine_on && hi_rows) ? load4(&sE(g + 8, 4 * t)) : 0u;
  const uint32_t a2 = mine_on ? load4(&sE(g, 16 + 4 * t)) : 0u;
  const uint32_t a3 = (mine_on && hi_rows) ? load4(&sE(g + 8, 16 + 4 * t)) : 0u;

  const float alpha0 = sAlpha[g], beta0 = sBeta[g];
  const float alpha1 = sAlpha[g + 8], beta1 = sBeta[g + 8];
  const uint32_t st0 = sStripState[g], st1 = sStripState[g + 8];
  const uint8_t sb0 = uint8_t(st0 & 0xFFu), se0 = uint8_t((st0 >> 16) & 0xFFu);
  const uint8_t sb1 = uint8_t(st1 & 0xFFu), se1 = uint8_t((st1 >> 16) & 0xFFu);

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
    if (kt + 1 < n_k64) load_f_stage(nxt, k0 + 64, mine_on);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (mine_on) {
      uint32_t b0 = load4(&sF(cur, row_f, (0 ^ swiz_f) * 16 + 4 * t));
      uint32_t b1 = load4(&sF(cur, row_f, (1 ^ swiz_f) * 16 + 4 * t));
      mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
    }

    auto process_row = [&](int r, int c_off, int s_off, float alpha, float beta, uint8_t sb, uint8_t se,
                           float n0, float n1) {
      const bool valid = (r < m);
      float sc = valid ? bf16_to_f32(*sScalePtr(s_off)) : 1.0f;
      float coeff = __fmul_rn(alpha, sc);
      uint16_t qpair = valid ? *reinterpret_cast<const uint16_t*>(sCodePtr(c_off)) : 0u;
      const uint32_t qb = uint32_t(qpair) ^ 0x00008080u;
      float x0, x1;
      nq_dequant_scale_noise_f32x2(x0, x1,
                                   __byte_perm(qb, 0x4B000000u, 0x7650u),
                                   __byte_perm(qb, 0x4B000000u, 0x7651u),
                                   coeff, beta, n0, n1);
      if (!mine_on) {
        *reinterpret_cast<uint16_t*>(&sPrime(r, lc0_swiz)) = valid ? f32x2_to_e4m3x2_rn(x0, x1) : 0u;
        return;
      }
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
      if (mine_on) {
        float e0, e1;
        e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE(g, col_p)), e0, e1);
        *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta0 * e0, beta0 * e1);
      } else {
        *reinterpret_cast<uint32_t*>(dst + col_p) = 0u;
      }
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) =
          __floats2bfloat162_rn(p_d0 + sPeelHalf[g][col_p + 0], p_d1 + sPeelHalf[g][col_p + 1]);
    }
    if (hi_rows && g + 8 < m) {
      __nv_bfloat16* dst = peel_out + (size_t)(g + 8) * 64ull;
      if (mine_on) {
        float e0, e1;
        e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE(g + 8, col_p)), e0, e1);
        *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta1 * e0, beta1 * e1);
      } else {
        *reinterpret_cast<uint32_t*>(dst + col_p) = 0u;
      }
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) =
          __floats2bfloat162_rn(p_d2 + sPeelHalf[g + 8][col_p + 0], p_d3 + sPeelHalf[g + 8][col_p + 1]);
    }
  }
}

// ============================================================================
// Option B (2-Kernel PDL Multi-CTA Split-K Decode A-Prep):
//   Kernel 1 (1 CTA, 256T): Stage 1 (Magic-Bias f32x2 Prequant/RMSNorm) + Stage 2 (Adaptive LEAF_BYTES Merkle)
//     + Stage 2b/3 (register-chained finalize_a_keys) + Stage 4a (zero15 quad E lines) -> writes DecPrepScratch
//   Kernel 2 (4-8 CTAs, 128T): Pair-interleaved F_self perm + ldmatrix.x4 + branchless 4-way SWAR strip
//     + acq_rel self-resetting split-K peel -> chains PDL straight into k_pearl_decode_16x128x64!
// ============================================================================
template <bool FUSE_RMSNORM, bool QUAD_B3 = false, int LEAF_BYTES = 1024>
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
  static_assert(LEAF_BYTES == 128 || LEAF_BYTES == 256 || LEAF_BYTES == 512 || LEAF_BYTES == 1024,
                "LEAF_BYTES must be a Cert-V4 HashId leaf size");
  constexpr int LEAF_STRIDE = LEAF_BYTES + 16;
  constexpr int LEAF_SHIFT = (LEAF_BYTES == 128) ? 7 : (LEAF_BYTES == 256) ? 8 : (LEAF_BYTES == 512) ? 9 : 10;
  constexpr uint32_t LEAF_NBLKS = uint32_t(LEAF_BYTES >> 6);
  constexpr uint8_t HASH_ID_A = (LEAF_BYTES == 128) ? kHashId128
                              : (LEAF_BYTES == 256) ? kHashId256
                              : (LEAF_BYTES == 512) ? kHashId512
                                                    : kHashId1024;
  constexpr int MAX_LC = (LEAF_BYTES == 1024) ? 32 : 64;
  constexpr int MAX_LS = (LEAF_BYTES == 1024) ? 8 : 16;
  constexpr size_t OFF_SCALES = size_t(MAX_LC) * size_t(LEAF_STRIDE);
  constexpr size_t OFF_CV_C0 = OFF_SCALES + size_t(MAX_LS) * size_t(LEAF_STRIDE);
  constexpr size_t OFF_CV_C1 = OFF_CV_C0 + size_t(MAX_LC) * 32ull;
  constexpr size_t OFF_CV_S0 = OFF_CV_C1 + size_t(MAX_LC / 2) * 32ull;
  constexpr size_t OFF_CV_S1 = OFF_CV_S0 + size_t(MAX_LS) * 32ull;
  constexpr size_t OFF_STMP = OFF_CV_S1 + size_t(MAX_LS / 2) * 32ull;

  extern __shared__ __align__(16) uint8_t dsmem[];
  uint8_t* sCodes_raw = dsmem;
  uint8_t* sScales_raw = dsmem + OFF_SCALES;
  uint32_t* sCvsC_0 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_C0);
  uint32_t* sCvsC_1 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_C1);
  uint32_t* sCvsS_0 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_S0);
  uint32_t* sCvsS_1 = reinterpret_cast<uint32_t*>(dsmem + OFF_CV_S1);
  uint8_t* sTmp_raw = dsmem + OFF_STMP;

  __shared__ alignas(16) uint32_t sKeyA[8];
  __shared__ alignas(16) uint32_t sNka[8];
  __shared__ alignas(16) uint32_t sSeedASubkey[8];
  __shared__ float sRowSsq[4][2];
  __shared__ float sRowAmax[4][2];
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
  if (tid == 0) {
    uint32_t on = decode_prep_mine_active(d_dec_stats) ? 1u : 0u;
    sMineOn = on;
    scratch->mine_on = on;
  }
  __syncthreads();
  const bool mine_on = (sMineOn != 0u);

  auto sCodePtr = [&](int byte_off) -> uint8_t* {
    return sCodes_raw + byte_off + ((byte_off >> LEAF_SHIFT) << 4);
  };
  auto sScalePtr = [&](int elem_idx) -> uint16_t* {
    int boff = elem_idx << 1;
    return reinterpret_cast<uint16_t*>(sScales_raw + boff + ((boff >> LEAF_SHIFT) << 4));
  };

  const float inv_127 = __frcp_rn(127.0f);
  const float min_amax = 7.888609052210118e-31f;
  const float inv_k = 1.0f / float(k);

  auto store_row_alpha_s123 = [&](int r, float ssq_tot, float rmax_tot) {
    const float delta_r = bf16_to_f32(0x4035u);
    const float delta_over_std = bf16_to_f32(0x3835u);
    float l2 = fmaxf(round_l2_grid(sqrtf(ssq_tot * inv_k)), kNormFloor);
    float linf = fmaxf(rndb(rmax_tot), kNormFloor);
    float nb = bf16_fma_f32(delta_r, l2, linf);
    float alpha = rndb(kQuantMax / nb);
    scratch->alpha[r] = alpha;
    inv_alpha_out[r] = __frcp_rn(alpha);
    if (mine_on) {
      scratch->beta[r] = rndb(rndb(alpha * l2) * delta_over_std);
      scratch->strip_state[r] = nq_pack_strip_state(alpha, l2);
    } else {
      scratch->beta[r] = 0.0f;
      scratch->strip_state[r] = 0x00010000u;
    }
  };

  if constexpr (!FUSE_RMSNORM) {
    const int nblocks16 = k >> 4;
    if (m <= 4) {
      const int r = wid & 3;
      const int half = wid >> 2;
      if (r < m) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)r * k);
        const uint8_t* sc_row = ue8m0_row + (size_t)r * k32;
        uint4* gc_row4 = reinterpret_cast<uint4*>(codes_out + (size_t)r * k);
        uint32_t* gs_row2 = reinterpret_cast<uint32_t*>(scales_out + (size_t)r * nblocks);
        const int c_row_off = r * k;
        const int s_row_off = r * nblocks;
        float ssq = 0.0f, rmax = 0.0f;
        for (int b16 = half * 32 + lane; b16 < nblocks16; b16 += 64) {
          uint4 raw = __ldg(x_row4 + b16);
          uint8_t s_byte = __ldg(sc_row + (b16 >> 1));
          float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
          uint16_t sc_h0, sc_h1;
          uint4 packed_u4;
          prequant_block16_u4(raw, a_scale, sc_h0, sc_h1, packed_u4, ssq, rmax);
          const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
          gs_row2[b16] = sc_pair;
          gc_row4[b16] = packed_u4;
          if (mine_on) {
            *reinterpret_cast<uint32_t*>(sScalePtr(s_row_off + (b16 << 1))) = sc_pair;
            *reinterpret_cast<uint4*>(sCodePtr(c_row_off + (b16 << 4))) = packed_u4;
          }
        }
        rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
        if (lane == 0) {
          sRowSsq[r][half] = ssq;
          sRowAmax[r][half] = rmax;
        }
      }
      __syncthreads();
      if (wid < m && lane == 0) {
        store_row_alpha_s123(wid, sRowSsq[wid][0] + sRowSsq[wid][1], fmaxf(sRowAmax[wid][0], sRowAmax[wid][1]));
      }
    } else {
      for (int r = wid; r < m; r += 8) {
        const uint4* x_row4 = reinterpret_cast<const uint4*>(row_fp8 + (size_t)r * k);
        const uint8_t* sc_row = ue8m0_row + (size_t)r * k32;
        uint4* gc_row4 = reinterpret_cast<uint4*>(codes_out + (size_t)r * k);
        uint32_t* gs_row2 = reinterpret_cast<uint32_t*>(scales_out + (size_t)r * nblocks);
        const int c_row_off = r * k;
        const int s_row_off = r * nblocks;
        float ssq = 0.0f, rmax = 0.0f;
        for (int b16 = lane; b16 < nblocks16; b16 += 32) {
          uint4 raw = __ldg(x_row4 + b16);
          uint8_t s_byte = __ldg(sc_row + (b16 >> 1));
          float a_scale = __uint_as_float(uint32_t(s_byte) << 23);
          uint16_t sc_h0, sc_h1;
          uint4 packed_u4;
          prequant_block16_u4(raw, a_scale, sc_h0, sc_h1, packed_u4, ssq, rmax);
          const uint32_t sc_pair = uint32_t(sc_h0) | (uint32_t(sc_h1) << 16);
          gs_row2[b16] = sc_pair;
          gc_row4[b16] = packed_u4;
          if (mine_on) {
            *reinterpret_cast<uint32_t*>(sScalePtr(s_row_off + (b16 << 1))) = sc_pair;
            *reinterpret_cast<uint4*>(sCodePtr(c_row_off + (b16 << 4))) = packed_u4;
          }
        }
        rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
        if (lane == 0) store_row_alpha_s123(r, ssq, rmax);
      }
    }
  } else {
    for (int r = wid; r < m; r += 8) {
      uint64_t* gc_row = reinterpret_cast<uint64_t*>(codes_out + (size_t)r * k);
      uint16_t* gs_row = scales_out + (size_t)r * nblocks;
      const int c_row_off = r * k;
      const int s_row_off = r * nblocks;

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
      const float rms_inv = rsqrtf(sq * inv_k + eps);

      const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
      float ssq = 0.0f, rmax = 0.0f;
      for (int b = lane; b < nblocks; b += 32) {
        float v[8];
        float bmax = min_amax;
        uint4 raw = x4[b];
        uint4 wv = w4[b];
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&raw);
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = rndb(bf16_to_f32(wh[j]) * (bf16_to_f32(xh[j]) * rms_inv));
          bmax = fmaxf(bmax, fabsf(v[j]));
        }
        uint16_t sc_h = f32_to_bf16_rn(__fmul_rn(bmax, inv_127));
        gs_row[b] = sc_h;
        if (mine_on) *sScalePtr(s_row_off + b) = sc_h;
        float sc = bf16_to_f32(sc_h);
        float inv_sc = ptx_rcp_newton_bf16_scale(sc);

        uint32_t p_lo, p_hi, b_ssq;
        ptx_quant8_magic_f32x2(v, inv_sc, p_lo, p_hi, b_ssq);
        uint32_t b_amax = ptx_group_absmax_q(p_lo, p_hi);
        uint64_t packed = uint64_t(p_lo) | (uint64_t(p_hi) << 32);
        gc_row[b] = packed;
        if (mine_on) *reinterpret_cast<uint64_t*>(sCodePtr(c_row_off + (b << 3))) = packed;
        ssq += float(b_ssq) * (sc * sc);
        rmax = fmaxf(rmax, float(b_amax) * fabsf(sc));
      }
      rmax = prequant_warp_max_nonneg_f32(rmax);
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ssq += __shfl_down_sync(0xFFFFFFFFu, ssq, off);
      if (lane == 0) store_row_alpha_s123(r, ssq, rmax);
    }
  }

  if (!mine_on) {
    // Live inference mining OFF: skip BLAKE3 Merkle, finalize_a_keys, and E-line generation;
    // reset DecPrepScratch accumulators & unused rows for split-K kernel!
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < 128) {
      reinterpret_cast<uint4*>(&scratch->peel_accum[0][0])[tid] = z4;
    }
    if (tid == 0) scratch->peel_done = 0u;
    if (tid < 16 && tid >= m) {
      scratch->alpha[tid] = 1.0f;
      scratch->beta[tid] = 0.0f;
      scratch->strip_state[tid] = 0x00010000u;
    }
    return;
  }

  const size_t bytes_c = (size_t)m * (size_t)k;
  const size_t bytes_s = (size_t)m * (size_t)nblocks * 2ull;
  const int lc = (int)((bytes_c + size_t(LEAF_BYTES) - 1ull) >> LEAF_SHIFT);
  const int ls = (int)((bytes_s + size_t(LEAF_BYTES) - 1ull) >> LEAF_SHIFT);
  const int leaf_u4 = LEAF_BYTES >> 4;
  const int c_tail_start = int(bytes_c - (size_t)(lc - 1) * size_t(LEAF_BYTES));
  if (c_tail_start < LEAF_BYTES) {
    uint4* tail_c = reinterpret_cast<uint4*>(sCodes_raw + (size_t)(lc - 1) * size_t(LEAF_STRIDE));
    int q = (c_tail_start >> 4) + tid;
    if (q < leaf_u4) tail_c[q] = make_uint4(0u, 0u, 0u, 0u);
  }
  const int s_tail_start = int(bytes_s - (size_t)(ls - 1) * size_t(LEAF_BYTES));
  if (s_tail_start < LEAF_BYTES) {
    uint4* tail_s = reinterpret_cast<uint4*>(sScales_raw + (size_t)(ls - 1) * size_t(LEAF_STRIDE));
    int q = (s_tail_start >> 4) + tid;
    if (q < leaf_u4) tail_s[q] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  if constexpr (QUAD_B3) {
    const int qid = lane >> 2;
    const uint32_t lane4 = uint32_t(lane) & 3u;

    const int total_leaves = lc + ls;
    if (total_leaves > 64) {
      const int dpw = (total_leaves + 7) >> 3;
      const int dl = lane >> 1;
      const int lidx = wid * dpw + dl;
      const bool active = (dl < dpw) && (lidx < total_leaves);
      if (__any_sync(0xFFFFFFFFu, active)) {
        const int safe_lidx = active ? lidx : 0;
        const bool is_s = (safe_lidx >= lc);
        const int leaf = is_s ? (safe_lidx - lc) : safe_lidx;
        const bool single_leaf = ((is_s ? ls : lc) == 1);
        const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * size_t(LEAF_STRIDE);
        uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
        uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
        b3_compress_blocks_smem_duo(
            ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
            uint32_t(leaf), 64u, flags, LEAF_NBLKS, active);
      }
    } else {
      const int n_leaf_warps = (total_leaves <= 32) ? 4 : 8;
      const int qpw = (total_leaves + n_leaf_warps - 1) / n_leaf_warps;
      if (wid < n_leaf_warps) {
        const int lidx = wid * qpw + qid;
        const bool active = (qid < qpw) && (lidx < total_leaves);
        if (__any_sync(0xFFFFFFFFu, active)) {
          const int safe_lidx = active ? lidx : 0;
          const bool is_s = (safe_lidx >= lc);
          const int leaf = is_s ? (safe_lidx - lc) : safe_lidx;
          const bool single_leaf = ((is_s ? ls : lc) == 1);
          const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * size_t(LEAF_STRIDE);
          uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
          uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
          b3_compress_blocks_smem_quad(
              ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
              uint32_t(leaf), 64u, flags, LEAF_NBLKS, active);
        }
      }
    }
    __syncthreads();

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
      int pidx = wid * 8 + qid;
      bool active = (pidx < total_p);
      bool do_s = active && (pidx >= next_c);
      int idx = do_s ? (pidx - next_c) : (active ? pidx : 0);
      uint32_t* src = do_s ? src_s : src_c;
      uint32_t* dst = do_s ? dst_s : dst_c;
      int cur = do_s ? cur_s : cur_c;
      int l = idx * 2, r = l + 1;
      bool do_hash = active && (r < cur);
      if (__any_sync(0xFFFFFFFFu, do_hash)) {
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
        b3_compress_blocks_smem_quad(
            ops_smem_u32(sKeyA),
            ops_smem_u32(do_hash ? (src + l * 8) : src_c),
            ops_smem_u32(dst + idx * 8),
            0u, 64u, flags, 1u, do_hash);
      }
      if (active && !do_hash) {
        dst[idx * 8 + lane4] = src[l * 8 + lane4];
        dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
      }
      __syncthreads();
      if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
      if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
    }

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
        if (__any_sync(0xFFFFFFFFu, do_hash)) {
          uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur == 2) ? B3F_ROOT : 0u);
          b3_compress_blocks_smem_quad(
              ops_smem_u32(sKeyA),
              ops_smem_u32(do_hash ? (src + l * 8) : src_c),
              ops_smem_u32(dst + idx * 8),
              0u, 64u, flags, 1u, do_hash);
        }
        if (active && !do_hash) {
          dst[idx * 8 + lane4] = src[l * 8 + lane4];
          dst[idx * 8 + lane4 + 4u] = src[l * 8 + lane4 + 4u];
        }
        __syncwarp(0xFFFFFFFFu);
        if (cur_c > 1) { cur_c = next_c; uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
        if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
      }

      uint32_t key[8], rc[8], rs[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        key[i] = sKeyA[i];
        rc[i] = src_c[i];
        rs[i] = src_s[i];
      }
      finalize_a_keys_quad_reg(key, rc, rs, seed_b8, uint32_t(m), HASH_ID_A, 4u, a_keys_out, sNka);
      if (m <= 8) {
        // Fast path: Warp 0 computes all m <= 8 E_A lines immediately with 0 __syncthreads()!
        __syncwarp(0xFFFFFFFFu);
        const bool active = (qid < m);
        if (__any_sync(0xFFFFFFFFu, active)) {
          const uint32_t nka_lo = sNka[lane4];
          const uint32_t nka_hi = sNka[lane4 + 4u];
          const uint32_t m0 = active ? (uint32_t(qid) << 16) : 0u;
          uint32_t out_lo, out_hi;
          blake3_compress_quad_zero15(nka_lo, nka_hi, m0, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, out_lo, out_hi);
          decode_prep_e_from_b3_words_quad_pred(out_lo, out_hi, &scratch->e_lines[active ? qid : 0][0], active);
        }
      }
    } else if (wid == 1) {
      uint4* pa4 = reinterpret_cast<uint4*>(&scratch->peel_accum[0][0]);
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int i = 0; i < 4; ++i) pa4[i * 32 + lane] = z4;
      if (lane == 0) scratch->peel_done = 0u;
      if (lane < 16 && lane >= m) {
        scratch->alpha[lane] = 1.0f;
        scratch->beta[lane] = 0.0f;
        scratch->strip_state[lane] = 0x00010000u;
        uint4* e4 = reinterpret_cast<uint4*>(&scratch->e_lines[lane][0]);
        e4[0] = z4;
        e4[1] = z4;
      }
    }
    if (m <= 8) return;
    __syncthreads();

    // Stage 4a (m > 8: 4-Lane Parallel E_A across Warps 0..3 -> scratch->e_lines!)
    const int rpw = (m + 3) >> 2;
    if (wid < 4) {
      const int r = wid * rpw + qid;
      const bool active = (qid < rpw) && (r < m);
      if (__any_sync(0xFFFFFFFFu, active)) {
        const uint32_t nka_lo = sNka[lane4];
        const uint32_t nka_hi = sNka[lane4 + 4u];
        const uint32_t m0 = active ? (uint32_t(r) << 16) : 0u;
        uint32_t out_lo, out_hi;
        blake3_compress_quad_zero15(nka_lo, nka_hi, m0, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, out_lo, out_hi);
        decode_prep_e_from_b3_words_quad_pred(out_lo, out_hi, &scratch->e_lines[active ? r : 0][0], active);
      }
    }
    return;
  }

  // Scalar fallback (!QUAD_B3)
  const int total_leaves = lc + ls;
  const int lpw = (total_leaves + 3) >> 2;
  if (wid < 4 && lane < lpw) {
    const int lidx = wid * lpw + lane;
    if (lidx < total_leaves) {
      const bool is_s = (lidx >= lc);
      const int leaf = is_s ? (lidx - lc) : lidx;
      const bool single_leaf = ((is_s ? ls : lc) == 1);
      const uint8_t* leaf_data = (is_s ? sScales_raw : sCodes_raw) + (size_t)leaf * size_t(LEAF_STRIDE);
      uint32_t* dst = (is_s ? sCvsS_0 : sCvsC_0) + leaf * 8;
      uint32_t flags = B3F_KEYED_HASH | (single_leaf ? B3F_ROOT : 0u);
      b3_compress_blocks_smem(
          ops_smem_u32(sKeyA), ops_smem_u32(leaf_data), ops_smem_u32(dst),
          uint32_t(leaf), 64u, flags, LEAF_NBLKS);
    }
  }
  __syncthreads();

  int cur_c = lc;
  int cur_s = ls;
  uint32_t* src_c = sCvsC_0;
  uint32_t* dst_c = sCvsC_1;
  uint32_t* src_s = sCvsS_0;
  uint32_t* dst_s = sCvsS_1;
  if (cur_c > 32) {
    const int next_c = (cur_c + 1) >> 1;
    const int next_s = (cur_s > 1) ? ((cur_s + 1) >> 1) : 0;
    if (wid == 0 && lane < next_c) {
      int l = lane * 2, r = l + 1;
      if (r >= cur_c) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_c + l * 8);
        uint4* d4 = reinterpret_cast<uint4*>(dst_c + lane * 8);
        d4[0] = s4[0]; d4[1] = s4[1];
      } else {
        b3_compress_blocks_smem(ops_smem_u32(sKeyA), ops_smem_u32(src_c + l * 8),
                                ops_smem_u32(dst_c + lane * 8), 0u, 64u, B3F_KEYED_HASH | B3F_PARENT, 1u);
      }
    } else if (wid == 1 && lane < next_s) {
      int l = lane * 2, r = l + 1;
      if (r >= cur_s) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src_s + l * 8);
        uint4* d4 = reinterpret_cast<uint4*>(dst_s + lane * 8);
        d4[0] = s4[0]; d4[1] = s4[1];
      } else {
        uint32_t flags = B3F_KEYED_HASH | B3F_PARENT | ((cur_s == 2) ? B3F_ROOT : 0u);
        b3_compress_blocks_smem(ops_smem_u32(sKeyA), ops_smem_u32(src_s + l * 8),
                                ops_smem_u32(dst_s + lane * 8), 0u, 64u, flags, 1u);
      }
    }
    __syncthreads();
    cur_c = next_c; { uint32_t* t = src_c; src_c = dst_c; dst_c = t; }
    if (cur_s > 1) { cur_s = next_s; uint32_t* t = src_s; src_s = dst_s; dst_s = t; }
  }

  if (wid == 0) {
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
      msg1[9] = uint32_t(HASH_ID_A) | (4u << 8);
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
        a_keys_out->hash_id_a = uint32_t(HASH_ID_A);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a_keys_out->jackpot_key[i] = cv_sub1[i];
        }
      }
    }
  } else if (wid == 1) {
    uint4* pa4 = reinterpret_cast<uint4*>(&scratch->peel_accum[0][0]);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < 4; ++i) pa4[i * 32 + lane] = z4;
    if (lane == 0) scratch->peel_done = 0u;
    if (lane < 16 && lane >= m) {
      scratch->alpha[lane] = 1.0f;
      scratch->beta[lane] = 0.0f;
      scratch->strip_state[lane] = 0x00010000u;
      uint4* e4 = reinterpret_cast<uint4*>(&scratch->e_lines[lane][0]);
      e4[0] = z4;
      e4[1] = z4;
    }
  }
  __syncthreads();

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

// 4-warp (128T) PDL Multi-CTA Split-K Decode NoisyQuant + Peel:
//   - Pair-interleaved F_self perm (nq_perm_f_row) + ldmatrix.x4 + branchless 4-way SWAR strip (0 coin shuffles!)
//   - Zero sPeelHalf cross-warp SMEM reduction (each warp owns 8 of 32 peel cols across ks=0,32)
//   - ptx_atom_add_acq_rel_u32 + self-reset (eliminates 2x __threadfence()!)
//   - Fast mine_disabled bypass (skips F_A cp.async, sE loads, E@F_A MMA, and strip!)
template <bool FO_TILED_T>
__global__ __launch_bounds__(128, 4) void k_decode_prep_nq_splitk_impl(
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
  __shared__ uint32_t sStripState[16];
  __shared__ uint32_t sMineOn;
  __shared__ uint32_t sIsLast;

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;    // 0..31
  const int nblocks = k >> 3;
  const int n_k64 = k >> 6;
  const int kt_beg = (int(blockIdx.x) * n_k64) / int(gridDim.x);
  const int kt_end = (int(blockIdx.x + 1) * n_k64) / int(gridDim.x);

  const int f_r = tid >> 1;            // 0..63
  const int f_c16 = tid & 1;           // 0..1
  const int f_c16_swiz = f_c16 ^ ((f_r >> 2) & 1);
  const int f_src_r = nq_perm_f_row(f_r);
  const int fo_p = tid >> 2;           // 0..31 (for FO_TILED_T)
  const int fo_c16 = tid & 3;          // 0..3
  const int fo_c16_swiz = fo_c16 ^ ((fo_p >> 1) & 3);

  auto load_f_stage = [&](int stg, int k0, bool load_fa) {
    if (load_fa) {
      ops_cp_async16(ops_smem_u32(&sF[stg][f_r][f_c16_swiz * 16]),
                     f_a + (size_t)(k0 + f_src_r) * 32ull + f_c16 * 16, true);
    }
    if constexpr (FO_TILED_T) {
      const size_t kt_idx = (size_t)(k0 >> 6);
      ops_cp_async16(ops_smem_u32(&sFo[stg][fo_p][fo_c16_swiz * 16]),
                     f_b + kt_idx * 2048ull + (size_t)fo_p * 64ull + fo_c16 * 16, true);
    } else {
      ops_cp_async16(ops_smem_u32(&sFo[stg][f_r][f_c16 * 16]),
                     f_b + (size_t)(k0 + f_r) * 32ull + f_c16 * 16, true);
    }
    ops_cp_async_commit();
  };

  // Pre-PDL: immediately chain k_pearl_decode onto remaining SMs & prefetch kt_beg F_A/F_B!
  ops_pdl_launch_dependents();
  if (kt_beg < kt_end) load_f_stage(0, kt_beg << 6, true);
  ops_pdl_wait();

  if (tid == 0) sMineOn = __ldcg(&scratch->mine_on);
  __syncthreads();
  const bool mine_on = (sMineOn != 0u);

  if (mine_on && tid < 32) {
    reinterpret_cast<uint4*>(&sE[0][0])[tid] = reinterpret_cast<const uint4*>(&scratch->e_lines[0][0])[tid];
  }
  if (tid < 16) {
    sAlpha[tid] = scratch->alpha[tid];
    sBeta[tid] = scratch->beta[tid];
    sStripState[tid] = scratch->strip_state[tid];
  }
  if (kt_beg < kt_end) ops_cp_async_wait<0>();
  __syncthreads();

  const int io_r = tid >> 2;
  const int io_c16 = tid & 3;
  const int io_c16_swiz = io_c16 ^ ((io_r >> 1) & 3);
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int g_swiz = (g >> 1) & 3;
  const bool hi_rows = (m > 8);
  const int local_col = wid * 16;  // each warp owns 16 K-cols (4 contiguous cols/lane!)
  const int lc4 = local_col + 4 * t;
  const int lc4_swiz = lc4 ^ (g_swiz << 4);
  const int s_blk = (local_col >> 3) + (t >> 1);
  const int ldm_f_r = local_col + ((lane & 16) >> 1) + (lane & 7);
  const int ldm_f_h = (lane >> 3) & 1;
  const int ldm_f_sw = (ldm_f_r >> 2) & 1;

  auto load4 = [](const uint8_t* p) -> uint32_t { return *reinterpret_cast<const uint32_t*>(p); };
  const uint32_t a0 = mine_on ? load4(&sE[g][4 * t]) : 0u;
  const uint32_t a1 = (mine_on && hi_rows) ? load4(&sE[g + 8][4 * t]) : 0u;
  const uint32_t a2 = mine_on ? load4(&sE[g][16 + 4 * t]) : 0u;
  const uint32_t a3 = (mine_on && hi_rows) ? load4(&sE[g + 8][16 + 4 * t]) : 0u;

  const float alpha0 = sAlpha[g], beta0 = sBeta[g];
  const float alpha1 = sAlpha[g + 8], beta1 = sBeta[g + 8];
  uint32_t sb0_x4, se0_x4, sb1_x4, se1_x4;
  nq_unpack_strip_words(sStripState[g], sb0_x4, se0_x4);
  nq_unpack_strip_words(sStripState[g + 8], sb1_x4, se1_x4);

  const int8_t* c_row0 = codes + (size_t)g * k + lc4;
  const int8_t* c_row1 = codes + (size_t)(g + 8) * k + lc4;
  const uint16_t* s_row0 = scales + (size_t)g * nblocks + s_blk;
  const uint16_t* s_row1 = scales + (size_t)(g + 8) * nblocks + s_blk;

  const int p_col = wid * 8 + g;
  const int p_swiz = (p_col >> 1) & 3;
  float p_d0 = 0.0f, p_d1 = 0.0f, p_d2 = 0.0f, p_d3 = 0.0f;

  // Early beta * E peel store by CTA 0 hides it off the sIsLast epilogue critical path!
  const int col_p = wid * 8 + 2 * t;
  if (blockIdx.x == 0) {
    if (g < m) {
      __nv_bfloat16* dst = peel_out + (size_t)g * 64ull;
      if (mine_on) {
        float e0, e1;
        e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[g][col_p]), e0, e1);
        *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta0 * e0, beta0 * e1);
      } else {
        *reinterpret_cast<uint32_t*>(dst + col_p) = 0u;
      }
    }
    if (hi_rows && g + 8 < m) {
      __nv_bfloat16* dst = peel_out + (size_t)(g + 8) * 64ull;
      if (mine_on) {
        float e0, e1;
        e4m3x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sE[g + 8][col_p]), e0, e1);
        *reinterpret_cast<__nv_bfloat162*>(dst + col_p) = __floats2bfloat162_rn(beta1 * e0, beta1 * e1);
      } else {
        *reinterpret_cast<uint32_t*>(dst + col_p) = 0u;
      }
    }
  }

  for (int kt = kt_beg; kt < kt_end; ++kt) {
    const int step = kt - kt_beg;
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    const int k0 = kt << 6;
    if (kt + 1 < kt_end) load_f_stage(nxt, k0 + 64, mine_on);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    if (mine_on) {
      uint32_t b0_e, b1_e, b0_o, b1_o;
      ops_ldmatrix_x4(b0_e, b1_e, b0_o, b1_o, ops_smem_u32(&sF[cur][ldm_f_r][(ldm_f_h ^ ldm_f_sw) * 16]));
      mma_m16n8k32_mxf8_unit(d0, d1, d2, d3, a0, a1, a2, a3, b0_e, b1_e, d0, d1, d2, d3);
      mma_m16n8k32_mxf8_unit(d4, d5, d6, d7, a0, a1, a2, a3, b0_o, b1_o, d4, d5, d6, d7);
    }

    auto process_row4 = [&](int r, const int8_t* c_ptr, const uint16_t* s_ptr,
                            float alpha, float beta, uint32_t sb_x4, uint32_t se_x4,
                            float n0, float n1, float n2, float n3) {
      const bool valid = (r < m);
      if (!valid) {
        *reinterpret_cast<uint32_t*>(&sPrime[r][lc4_swiz]) = 0u;
        return;
      }
      const float sc = bf16_to_f32(__ldg(s_ptr));
      const float coeff = __fmul_rn(alpha, sc);
      const uint32_t qb = __ldg(reinterpret_cast<const uint32_t*>(c_ptr)) ^ 0x80808080u;
      float x0, x1, x2, x3;
      nq_dequant_scale_noise_f32x2(x0, x1,
                                   __byte_perm(qb, 0x4B000000u, 0x7650u),
                                   __byte_perm(qb, 0x4B000000u, 0x7651u), coeff, beta, n0, n1);
      nq_dequant_scale_noise_f32x2(x2, x3,
                                   __byte_perm(qb, 0x4B000000u, 0x7652u),
                                   __byte_perm(qb, 0x4B000000u, 0x7653u), coeff, beta, n2, n3);
      uint32_t e4;
      if (mine_on) {
        e4 = nq_round_and_strip_x4(x0, x1, x2, x3, sb_x4, se_x4);
      } else {
        e4 = uint32_t(f32x2_to_e4m3x2_rn(x0, x1)) | (uint32_t(f32x2_to_e4m3x2_rn(x2, x3)) << 16);
      }
      *reinterpret_cast<uint32_t*>(&sPrime[r][lc4_swiz]) = e4;
    };
    process_row4(g, c_row0 + k0, s_row0 + (kt << 3), alpha0, beta0, sb0_x4, se0_x4, d0, d1, d4, d5);
    if (hi_rows) {
      process_row4(g + 8, c_row1 + k0, s_row1 + (kt << 3), alpha1, beta1, sb1_x4, se1_x4, d2, d3, d6, d7);
    }

    __syncthreads();
    if (tid < 64 && io_r < m) {
      *reinterpret_cast<uint4*>(prime_out + (size_t)io_r * k + k0 + io_c16 * 16) =
          reinterpret_cast<const uint4*>(&sPrime[io_r][0])[io_c16_swiz];
    }

#pragma unroll
    for (int ks_idx = 0; ks_idx < 2; ++ks_idx) {
      const int c16_base = ks_idx << 1;
      const int ca0 = (c16_base ^ g_swiz) * 16 + 4 * t;
      const int ca1 = ((c16_base + 1) ^ g_swiz) * 16 + 4 * t;
      uint32_t pa0 = load4(&sPrime[g][ca0]);
      uint32_t pa1 = hi_rows ? load4(&sPrime[g + 8][ca0]) : 0u;
      uint32_t pa2 = load4(&sPrime[g][ca1]);
      uint32_t pa3 = hi_rows ? load4(&sPrime[g + 8][ca1]) : 0u;
      uint32_t pb0, pb1;
      if constexpr (FO_TILED_T) {
        pb0 = load4(&sFo[cur][p_col][(c16_base ^ p_swiz) * 16 + 4 * t]);
        pb1 = load4(&sFo[cur][p_col][((c16_base + 1) ^ p_swiz) * 16 + 4 * t]);
      } else {
        const int fo_c4 = wid * 8 + (g & 4);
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
        const int ks = ks_idx << 5;
        pb0 = load_fo_col4(ks + 4 * t);
        pb1 = load_fo_col4(ks + 16 + 4 * t);
      }
      mma_m16n8k32_mxf8_unit(p_d0, p_d1, p_d2, p_d3, pa0, pa1, pa2, pa3, pb0, pb1, p_d0, p_d1, p_d2, p_d3);
    }

    if (kt + 1 < kt_end) ops_cp_async_wait<0>();
    __syncthreads();
  }

  // Zero sPeelHalf SMEM reduction: every warp directly accumulates its 8 peel cols into L2 scratch->peel_accum!
  if (g < m) {
    atomicAdd(&scratch->peel_accum[g][col_p + 0], p_d0);
    atomicAdd(&scratch->peel_accum[g][col_p + 1], p_d1);
  }
  if (hi_rows && g + 8 < m) {
    atomicAdd(&scratch->peel_accum[g + 8][col_p + 0], p_d2);
    atomicAdd(&scratch->peel_accum[g + 8][col_p + 1], p_d3);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t old = ptx_atom_add_acq_rel_u32(&scratch->peel_done, 1u);
    uint32_t last = (old + 1u == gridDim.x) ? 1u : 0u;
    sIsLast = last;
    if (last) {
      asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(&scratch->peel_done) : "memory");
    }
  }
  __syncthreads();

  if (sIsLast) {
    if (g < m) {
      __nv_bfloat16* dst = peel_out + (size_t)g * 64ull;
      float pa0 = __ldcg(&scratch->peel_accum[g][col_p + 0]);
      float pa1 = __ldcg(&scratch->peel_accum[g][col_p + 1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(pa0, pa1);
    }
    if (hi_rows && g + 8 < m) {
      __nv_bfloat16* dst = peel_out + (size_t)(g + 8) * 64ull;
      float pa2 = __ldcg(&scratch->peel_accum[g + 8][col_p + 0]);
      float pa3 = __ldcg(&scratch->peel_accum[g + 8][col_p + 1]);
      *reinterpret_cast<__nv_bfloat162*>(dst + 32 + col_p) = __floats2bfloat162_rn(pa2, pa3);
    }
  }
}

// Per-[ridx][fo_tiled][quad][hid_idx] dynamic SMEM attribute cache (warmed at startup!)
static bool g_attr_dp_all[2][2][2][4] = {};

// PEARL_DEC_PREP_MODE:
//   0 = force 1-CTA 256-thread slim-L1I
//   1 = force 2-kernel PDL Multi-CTA split-K (when d_scratch_u32 != nullptr)
//  -1 = auto (default: 2-kernel split-K when d_scratch_u32 != nullptr, else 1-CTA)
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

template <bool FUSE_RMSNORM, int LEAF_BYTES>
inline void launch_decode_prep_leaf_dispatch(
    const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
    const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
    int8_t* d_codes, uint16_t* d_scales,
    const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
    const uint8_t* d_f_a, const uint8_t* d_f_b,
    DeviceAKeys* d_a_keys_out,
    uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
    int m, int k, cudaStream_t st, bool f_b_tiled_t, uint32_t* d_scratch_u32,
    const DecodeStats* d_dec_stats, bool use_splitk, bool quad_b3) {
  constexpr int ridx = FUSE_RMSNORM ? 1 : 0;
  constexpr int hid_idx = (LEAF_BYTES == 128) ? 0 : (LEAF_BYTES == 256) ? 1 : (LEAF_BYTES == 512) ? 2 : 3;
  if (use_splitk) {
    auto* scratch = reinterpret_cast<DecPrepScratch*>(d_scratch_u32);
    constexpr size_t smem_s123 = dec_prep_smem_stage123_bytes<LEAF_BYTES>();
    if (quad_b3) {
      launch_pdl_ops(k_decode_prep_stage123_impl<FUSE_RMSNORM, true, LEAF_BYTES>,
                     dim3(1), dim3(256), smem_s123, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8, d_a_keys_out, d_inv_alpha_out, scratch, m, k,
                     d_dec_stats);
    } else {
      launch_pdl_ops(k_decode_prep_stage123_impl<FUSE_RMSNORM, false, LEAF_BYTES>,
                     dim3(1), dim3(256), smem_s123, st,
                     d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                     d_codes, d_scales, d_key_a8, d_seed_b8, d_a_keys_out, d_inv_alpha_out, scratch, m, k,
                     d_dec_stats);
    }
    const int n_k64 = k >> 6;
    const int g_ctas = std::min(n_k64, std::max(4, std::min(16, n_k64 >> 1)));
    if (f_b_tiled_t) {
      launch_pdl_ops(k_decode_prep_nq_splitk_impl<true>, dim3(g_ctas), dim3(128), 0, st,
                     d_codes, d_scales, d_f_a, d_f_b, scratch, d_prime_out, d_peel_out, m, k);
    } else {
      launch_pdl_ops(k_decode_prep_nq_splitk_impl<false>, dim3(g_ctas), dim3(128), 0, st,
                     d_codes, d_scales, d_f_a, d_f_b, scratch, d_prime_out, d_peel_out, m, k);
    }
    return;
  }

  auto launch_1cta = [&](auto kernel_fn, size_t smem_sz, int fo_i, int q_i) {
    if (smem_sz > 48128ull && !g_attr_dp_all[ridx][fo_i][q_i][hid_idx]) {
      cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_sz);
      g_attr_dp_all[ridx][fo_i][q_i][hid_idx] = true;
    }
    launch_pdl_ops(kernel_fn, dim3(1), dim3(256), smem_sz, st,
                   d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps,
                   d_codes, d_scales, d_key_a8, d_seed_b8,
                   d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, d_dec_stats);
  };
  if (f_b_tiled_t) {
    constexpr size_t smem_t = dec_prep_smem_1cta_bytes<LEAF_BYTES, true>();
    if (quad_b3) launch_1cta(k_decode_prep_a_impl<FUSE_RMSNORM, true, true, LEAF_BYTES>, smem_t, 1, 1);
    else         launch_1cta(k_decode_prep_a_impl<FUSE_RMSNORM, true, false, LEAF_BYTES>, smem_t, 1, 0);
  } else {
    constexpr size_t smem_l = dec_prep_smem_1cta_bytes<LEAF_BYTES, false>();
    if (quad_b3) launch_1cta(k_decode_prep_a_impl<FUSE_RMSNORM, false, true, LEAF_BYTES>, smem_l, 0, 1);
    else         launch_1cta(k_decode_prep_a_impl<FUSE_RMSNORM, false, false, LEAF_BYTES>, smem_l, 0, 0);
  }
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
    const DecodeStats* d_dec_stats, uint8_t hash_id_a) {
  if (m <= 0 || k <= 0) return;
  const int n_k64 = k >> 6;
  const int mode = dec_prep_mode();
  const bool quad_b3 = dec_quad_b3_enabled();
  const bool use_splitk = (d_scratch_u32 != nullptr && n_k64 >= 4) && (mode != 0);

  // Promote hash_id_a only if bytes_c exceeds the 64-leaf SMEM cap for that leaf size;
  // the actual HashId used is ALWAYS stamped into seed_A and d_a_keys_out->hash_id_a!
  const size_t bytes_c = (size_t)m * (size_t)k;
  uint8_t eff_hid = (hash_id_a <= 3u) ? hash_id_a : kHashId1024;
  while (eff_hid < kHashId1024 && bytes_c > 64ull * (size_t)leaf_bytes_from_hash_id(eff_hid)) {
    ++eff_hid;
  }

  switch (eff_hid) {
    case kHashId128:
      launch_decode_prep_leaf_dispatch<FUSE_RMSNORM, 128>(
          d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps, d_codes, d_scales, d_key_a8, d_seed_b8,
          d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, st,
          f_b_tiled_t, d_scratch_u32, d_dec_stats, use_splitk, quad_b3);
      break;
    case kHashId256:
      launch_decode_prep_leaf_dispatch<FUSE_RMSNORM, 256>(
          d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps, d_codes, d_scales, d_key_a8, d_seed_b8,
          d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, st,
          f_b_tiled_t, d_scratch_u32, d_dec_stats, use_splitk, quad_b3);
      break;
    case kHashId512:
      launch_decode_prep_leaf_dispatch<FUSE_RMSNORM, 512>(
          d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps, d_codes, d_scales, d_key_a8, d_seed_b8,
          d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, st,
          f_b_tiled_t, d_scratch_u32, d_dec_stats, use_splitk, quad_b3);
      break;
    default:
      launch_decode_prep_leaf_dispatch<FUSE_RMSNORM, 1024>(
          d_row_fp8, d_ue8m0_row, d_x_bf16, d_norm_w, eps, d_codes, d_scales, d_key_a8, d_seed_b8,
          d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out, m, k, st,
          f_b_tiled_t, d_scratch_u32, d_dec_stats, use_splitk, quad_b3);
      break;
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
                               uint32_t* d_root8, cudaStream_t st,
                               int32_t* d_merkle_cnt) {
  if (m > 0 && (k % 1024) == 0) {
    int lpr = k / 1024;
    size_t num_leaves = (size_t)m * (size_t)lpr;
    int blocks = (int)((num_leaves + 127ull) / 128ull);
    const bool write_codes = (d_a_codes != nullptr);
    bool fused = true;
    if (write_codes) {
      if (lpr == 4) {
        k_fill_idle_a_merkle_leaves<4, true><<<blocks, 128, 0, st>>>(
            reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else if (lpr == 2) {
        k_fill_idle_a_merkle_leaves<2, true><<<blocks, 128, 0, st>>>(
            reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else if (lpr == 8) {
        k_fill_idle_a_merkle_leaves<8, true><<<blocks, 128, 0, st>>>(
            reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else if (lpr == 1) {
        k_fill_idle_a_merkle_leaves<1, true><<<blocks, 128, 0, st>>>(
            reinterpret_cast<uint4*>(d_a_codes), d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else {
        fused = false;
      }
    } else {
      if (lpr == 4) {
        k_fill_idle_a_merkle_leaves<4, false><<<blocks, 128, 0, st>>>(
            nullptr, d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else if (lpr == 2) {
        k_fill_idle_a_merkle_leaves<2, false><<<blocks, 128, 0, st>>>(
            nullptr, d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else if (lpr == 8) {
        k_fill_idle_a_merkle_leaves<8, false><<<blocks, 128, 0, st>>>(
            nullptr, d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else if (lpr == 1) {
        k_fill_idle_a_merkle_leaves<1, false><<<blocks, 128, 0, st>>>(
            nullptr, d_sumsq, d_amax, m, seed, d_key8,
            d_scratch_u32, d_root8, d_merkle_cnt);
      } else {
        fused = false;
      }
    }
    if (fused) {
      // Each CTA already reduced 128 leaves -> 1 CTA root in-CTA; when d_merkle_cnt != nullptr and blocks <= 2048,
      // the last CTA self-closed directly into d_root8 (1 launch total!).
      if (blocks > 1 && !(d_merkle_cnt != nullptr && blocks <= 2048)) {
        launch_merkle_reduce_leaves(d_scratch_u32, (size_t)blocks, d_key8, d_root8, st);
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

void launch_prequant_mia_l1_fp8_catk(const uint8_t* d_l1_fp8_base, const uint8_t* d_ue8m0_base,
                                     int k_slice, int k_slices,
                                     int8_t* d_codes, uint16_t* d_scales,
                                     float* d_sumsq, float* d_amax, int n, int k, cudaStream_t st) {
  k_prequant_mia_l1_fp8_catk<<<n, 256, 0, st>>>(
      d_l1_fp8_base, d_ue8m0_base, k_slice, k_slices, d_codes, d_scales, d_sumsq, d_amax, n, k);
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
                             float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st,
                             size_t slice_stride_rows) {
  int blocks = (rows + 3) / 4;
  k_prequant_row_fp8<<<blocks, 128, 0, st>>>(
      d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, rows, k, slice_stride_rows);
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

template <int LEAF_BYTES>
static void launch_merkle_roots_pair_leaf(const void* d_data_a, size_t bytes_a,
                                          const void* d_data_b, size_t bytes_b,
                                          const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                          uint32_t* d_root_a8, uint32_t* d_root_b8, cudaStream_t st,
                                          const uint32_t* d_seed_b8, uint32_t m_rows,
                                          uint8_t hash_id_a, uint32_t h,
                                          DeviceAKeys* d_a_keys_out) {
  constexpr size_t LB = (size_t)LEAF_BYTES;
  size_t la = std::max<size_t>(1ull, (bytes_a + LB - 1ull) / LB);
  size_t lb = std::max<size_t>(1ull, (bytes_b + LB - 1ull) / LB);
  uint32_t* buf_a0 = d_scratch_u32;
  uint32_t* buf_a1 = buf_a0 + la * 8ull;
  uint32_t* buf_b0 = buf_a1 + la * 8ull;
  uint32_t* buf_b1 = buf_b0 + lb * 8ull;
  uint32_t* out_a = (la == 1ull) ? d_root_a8 : buf_a0;
  uint32_t* out_b = (lb == 1ull) ? d_root_b8 : buf_b0;

  int blocks = (int)((la + lb + 127ull) / 128ull);
  k_merkle_leaves_pair<LEAF_BYTES><<<blocks, 128, 0, st>>>(
      reinterpret_cast<const uint8_t*>(d_data_a), bytes_a, la, out_a,
      reinterpret_cast<const uint8_t*>(d_data_b), bytes_b, lb, out_b,
      d_key8);

  launch_merkle_reduce_and_finish_pair(
      out_a, buf_a1, la, d_root_a8, out_b, buf_b1, lb, d_root_b8, d_key8, st,
      d_seed_b8, m_rows, hash_id_a, h, d_a_keys_out);
}

void launch_merkle_roots_pair_1024(const void* d_data_a, size_t bytes_a,
                                   const void* d_data_b, size_t bytes_b,
                                   const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                   uint32_t* d_root_a8, uint32_t* d_root_b8, cudaStream_t st,
                                   const uint32_t* d_seed_b8, uint32_t m_rows,
                                   uint8_t hash_id_a, uint32_t h,
                                   DeviceAKeys* d_a_keys_out) {
  launch_merkle_roots_pair_leaf<1024>(
      d_data_a, bytes_a, d_data_b, bytes_b, d_key8, d_scratch_u32,
      d_root_a8, d_root_b8, st, d_seed_b8, m_rows, hash_id_a, h, d_a_keys_out);
}

template <int RTILE, int K, bool WRITE_CODES = true>
static void dispatch_pf_merkle_stream(
    int b3_mode, int blocks,
    const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
    int8_t* d_codes, uint16_t* d_scales,
    float* d_sumsq, float* d_amax,
    const uint32_t* d_key8, uint32_t* d_scratch_u32,
    uint32_t* d_root_codes8, uint32_t* d_root_scales8,
    size_t la, size_t lb, int rows, cudaStream_t st,
    const uint32_t* d_seed_b8, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* d_a_keys_out, int32_t* d_merkle_cnt,
    size_t slice_stride_rows = 0) {
  constexpr int C_LEAVES = RTILE * (K / 1024);
  constexpr int S_LEAVES = (RTILE * (K / 4)) / 1024;
  constexpr size_t SUB_C = (size_t)(C_LEAVES & -C_LEAVES);
  constexpr size_t SUB_S = (size_t)(S_LEAVES & -S_LEAVES);
  const size_t la_red = (la + SUB_C - 1ull) / SUB_C;
  const size_t lb_red = (lb + SUB_S - 1ull) / SUB_S;
  uint32_t* buf_a0 = d_scratch_u32;
  uint32_t* buf_a1 = buf_a0 + la_red * 8ull;
  uint32_t* buf_b0 = buf_a1 + la_red * 8ull;
  uint32_t* buf_b1 = buf_b0 + lb_red * 8ull;
  uint32_t* out_a = (la_red == 1ull) ? d_root_codes8 : buf_a0;
  uint32_t* out_b = (lb_red == 1ull) ? d_root_scales8 : buf_b0;
  const bool dual_close = pf_dual_closer_enabled();

  if constexpr (!WRITE_CODES) {
    // Zero-materialization path: Zero-sCodes Zero-Barrier Quad for K=5120 (contiguous), else Duo BLAKE3.
    (void)b3_mode;
    if constexpr (RTILE == 16 && K == 5120) {
      if (slice_stride_rows == 0ull && pf_5120_zsc_enabled() && (rows & 3) == 0) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_5120_quad_zsc, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_sumsq, d_amax, d_key8,
                       out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                       d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close);
      } else if (slice_stride_rows == 0ull && pf_5120_1pass_enabled()) {
        launch_pdl_ops(k_prequant_row_fp8_merkle_5120_1pass, dim3(blocks), dim3(160), 0, st,
                       d_row_fp8, d_ue8m0_row, d_sumsq, d_amax, d_key8,
                       out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                       d_seed_b8, hash_id_a, h, d_a_keys_out);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_stream<RTILE, K, 2, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                       out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                       d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
      }
    } else {
      launch_pdl_ops(k_prequant_row_fp8_merkle_stream<RTILE, K, 2, false>, dim3(blocks), dim3(128), 0, st,
                     d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                     out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                     d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
    }
  } else if (b3_mode == 2) {
    launch_pdl_ops(k_prequant_row_fp8_merkle_stream<RTILE, K, 2, WRITE_CODES>, dim3(blocks), dim3(128), 0, st,
                   d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                   out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                   d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
  } else if (b3_mode == 1) {
    launch_pdl_ops(k_prequant_row_fp8_merkle_stream<RTILE, K, 1, WRITE_CODES>, dim3(blocks), dim3(128), 0, st,
                   d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                   out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                   d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
  } else {
    launch_pdl_ops(k_prequant_row_fp8_merkle_stream<RTILE, K, 0, WRITE_CODES>, dim3(blocks), dim3(128), 0, st,
                   d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                   out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                   d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
  }

  if (d_merkle_cnt != nullptr && la_red <= 2048ull && lb_red <= 2048ull) {
    return;  // Self-closed in 1 single launch by the last CTA!
  }
  launch_merkle_reduce_and_finish_pair(
      out_a, buf_a1, la_red, d_root_codes8, out_b, buf_b1, lb_red, d_root_scales8, d_key8, st,
      d_seed_b8, (uint32_t)rows, hash_id_a, h, d_a_keys_out);
}

template <int RTILE, int K, int LEAF_BYTES, bool WRITE_CODES = true>
static void dispatch_pf_merkle_leaves(
    int b3_mode, int blocks,
    const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
    int8_t* d_codes, uint16_t* d_scales,
    float* d_sumsq, float* d_amax,
    const uint32_t* d_key8, uint32_t* d_scratch_u32,
    uint32_t* d_root_codes8, uint32_t* d_root_scales8,
    size_t la, size_t lb, int rows, cudaStream_t st,
    const uint32_t* d_seed_b8, uint8_t hash_id_a, uint32_t h,
    DeviceAKeys* d_a_keys_out, int32_t* d_merkle_cnt,
    size_t slice_stride_rows = 0) {
  constexpr int C_LEAVES = (RTILE * K) / LEAF_BYTES;
  constexpr int S_LEAVES = (RTILE * (K / 4)) / LEAF_BYTES;
  constexpr size_t SUB_C = (size_t)(C_LEAVES & -C_LEAVES);
  constexpr size_t SUB_S = (size_t)(S_LEAVES & -S_LEAVES);
  constexpr bool FITS_QUAD_1PASS = (((C_LEAVES + 7) / 8) + ((S_LEAVES + 7) / 8) <= 4);
  const size_t la_red = (la + SUB_C - 1ull) / SUB_C;
  const size_t lb_red = (lb + SUB_S - 1ull) / SUB_S;
  uint32_t* buf_a0 = d_scratch_u32;
  uint32_t* buf_a1 = buf_a0 + la_red * 8ull;
  uint32_t* buf_b0 = buf_a1 + la_red * 8ull;
  uint32_t* buf_b1 = buf_b0 + lb_red * 8ull;
  uint32_t* out_a = (la_red == 1ull) ? d_root_codes8 : buf_a0;
  uint32_t* out_b = (lb_red == 1ull) ? d_root_scales8 : buf_b0;
  const bool dual_close = pf_dual_closer_enabled();

  if constexpr (!WRITE_CODES) {
    (void)b3_mode;
    if constexpr (FITS_QUAD_1PASS) {
      if (pf_quad_1pass_enabled()) {
        // 1-pass Quad BLAKE3 (all code || scale leaves fit in 4 warps -> 2x faster ALU than Duo!)
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<RTILE, K, LEAF_BYTES, 1, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                       out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                       d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
      } else {
        launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<RTILE, K, LEAF_BYTES, 2, false>, dim3(blocks), dim3(128), 0, st,
                       d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                       out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                       d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
      }
    } else {
      launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<RTILE, K, LEAF_BYTES, 2, false>, dim3(blocks), dim3(128), 0, st,
                     d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                     out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                     d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
    }
  } else {
    const int eff_mode = (FITS_QUAD_1PASS && b3_mode == 2 && pf_quad_1pass_enabled()) ? 1 : b3_mode;
    if (eff_mode == 2) {
      launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<RTILE, K, LEAF_BYTES, 2, WRITE_CODES>, dim3(blocks), dim3(128), 0, st,
                     d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                     out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                     d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
    } else if (eff_mode == 1) {
      launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<RTILE, K, LEAF_BYTES, 1, WRITE_CODES>, dim3(blocks), dim3(128), 0, st,
                     d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                     out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                     d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
    } else {
      launch_pdl_ops(k_prequant_row_fp8_merkle_leaves<RTILE, K, LEAF_BYTES, 0, WRITE_CODES>, dim3(blocks), dim3(128), 0, st,
                     d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, d_key8,
                     out_a, la, out_b, lb, rows, d_merkle_cnt, d_root_codes8, d_root_scales8,
                     d_seed_b8, hash_id_a, h, d_a_keys_out, dual_close, slice_stride_rows);
    }
  }

  if (d_merkle_cnt != nullptr && la_red <= 2048ull && lb_red <= 2048ull) {
    return;  // Self-closed in 1 single launch by the last CTA!
  }
  launch_merkle_reduce_and_finish_pair(
      out_a, buf_a1, la_red, d_root_codes8, out_b, buf_b1, lb_red, d_root_scales8, d_key8, st,
      d_seed_b8, (uint32_t)rows, hash_id_a, h, d_a_keys_out);
}

template <bool WRITE_CODES>
static bool launch_prequant_row_fp8_merkle_fast(
    int b3_mode, uint8_t eff_hid,
    const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
    int8_t* d_codes, uint16_t* d_scales,
    float* d_sumsq, float* d_amax,
    const uint32_t* d_key8, uint32_t* d_scratch_u32,
    uint32_t* d_root_codes8, uint32_t* d_root_scales8,
    size_t la, size_t lb, int rows, int k, cudaStream_t st,
    const uint32_t* d_seed_b8, uint32_t h,
    DeviceAKeys* d_a_keys_out, int32_t* d_merkle_cnt,
    size_t slice_stride_rows = 0) {
  if (rows <= 0) return false;
  if (eff_hid == kHashId1024) {
    if (k == 1280) {
      if constexpr (WRITE_CODES) {
        if (rows >= 2560) {
          dispatch_pf_merkle_leaves<32, 1280, 1024, true>(
              b3_mode, (rows + 31) / 32, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
              d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
              d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
          return true;
        }
      }
      dispatch_pf_merkle_leaves<16, 1280, 1024, WRITE_CODES>(
          b3_mode, (rows + 15) / 16, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 2048) {
      if (rows >= 2560) {
        dispatch_pf_merkle_stream<32, 2048, WRITE_CODES>(
            b3_mode, (rows + 31) / 32, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      } else if (rows > 1536 || (rows >= 1024 && !pf_wob_leaves8_enabled())) {
        // rows in [1537..2559] (e.g. Qh=1707/2048 on 92K): stream<16,2048> beats leaves<8> by -32 ms on 92K!
        dispatch_pf_merkle_stream<16, 2048, WRITE_CODES>(
            b3_mode, (rows + 15) / 16, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      } else if (rows >= 256) {
        // Covers 256..1536 (including wo_b 1024/1536x2048!): 4 CTAs/SM, 16 code || 4 scale leaves!
        dispatch_pf_merkle_leaves<8, 2048, 1024, WRITE_CODES>(
            b3_mode, (rows + 7) / 8, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      } else {
        // Low-M (e.g. M=128 with explicit 1024B): RTILE=4 -> 32 CTAs, 4 CTAs/SM!
        dispatch_pf_merkle_leaves<4, 2048, 1024, WRITE_CODES>(
            b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      }
      return true;
    }
    if (k == 5120) {
      if constexpr (WRITE_CODES) {
        if (rows >= 2048) {
          dispatch_pf_merkle_stream<16, 5120, true>(
              b3_mode, (rows + 15) / 16, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
              d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
              d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
        } else {
          dispatch_pf_merkle_leaves<8, 5120, 1024, true>(
              b3_mode, (rows + 7) / 8, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
              d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
              d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
        }
      } else {
        const int zsc_min_rows = (pf_5120_zsc_enabled() && (rows & 3) == 0) ? 512 : 1024;
        if (rows >= zsc_min_rows) {
          dispatch_pf_merkle_stream<16, 5120, false>(
              b3_mode, (rows + 15) / 16, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
              d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
              d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
        } else {
          dispatch_pf_merkle_leaves<4, 5120, 1024, false>(
              b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
              d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
              d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
        }
      }
      return true;
    }
    if (k == 6144) {
      // wo_b cat3_K (3 x 2048): RTILE=16 stream for large M (Qh=1024..2048 -> 64..128 CTAs, 1-launch self-closing!),
      // RTILE=4 leaves (1-pass Quad BLAKE3!) for smaller M (M=128..512 -> 32..128 CTAs!).
      if (rows >= 1024) {
        dispatch_pf_merkle_stream<16, 6144, WRITE_CODES>(
            b3_mode, (rows + 15) / 16, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
      } else {
        dispatch_pf_merkle_leaves<4, 6144, 1024, WRITE_CODES>(
            b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
      }
      return true;
    }
    if (k == 8192) {
      // wo_b cat4_K (4 x 2048): RTILE=4 leaves for M >= 512 (128..512 CTAs, 1-launch self-closing!),
      // RTILE=2 leaves (20 KB SMEM, 4 CTAs/SM, 1-pass Quad BLAKE3!) for M=64..511 (32..256 CTAs!).
      if (rows >= 512) {
        dispatch_pf_merkle_leaves<4, 8192, 1024, WRITE_CODES>(
            b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
      } else {
        dispatch_pf_merkle_leaves<2, 8192, 1024, WRITE_CODES>(
            b3_mode, (rows + 1) / 2, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
            d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
      }
      return true;
    }
  } else if (eff_hid == kHashId512) {
    if (k == 1280) {
      // RTILE=8 -> 32 CTAs @ M=256, 64 CTAs @ M=512 (was RTILE=16 -> 8-16 CTAs!)
      dispatch_pf_merkle_leaves<8, 1280, 512, WRITE_CODES>(
          b3_mode, (rows + 7) / 8, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 2048) {
      // RTILE=4 -> 32 CTAs @ M=128, 64 CTAs @ M=256 (saturates all 48 SMs!)
      dispatch_pf_merkle_leaves<4, 2048, 512, WRITE_CODES>(
          b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 5120) {
      // RTILE=2 -> 64 CTAs @ M=128 (saturates all 48 SMs! 12.8 KB SMEM, 4 CTAs/SM, 1-pass Quad!)
      dispatch_pf_merkle_leaves<2, 5120, 512, WRITE_CODES>(
          b3_mode, (rows + 1) / 2, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 6144) {
      dispatch_pf_merkle_leaves<2, 6144, 512, WRITE_CODES>(
          b3_mode, (rows + 1) / 2, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
      return true;
    }
    if (k == 8192) {
      dispatch_pf_merkle_leaves<2, 8192, 512, WRITE_CODES>(
          b3_mode, (rows + 1) / 2, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows);
      return true;
    }
  } else if (eff_hid == kHashId256) {
    if (k == 1280) {
      // RTILE=4 -> 32 CTAs @ M=128 (4x more CTAs vs RTILE=16 512B!)
      dispatch_pf_merkle_leaves<4, 1280, 256, WRITE_CODES>(
          b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 2048) {
      // RTILE=2 -> 64 CTAs @ M=128 (saturates all 48 SMs! 5.6 KB SMEM, 4 CTAs/SM, 1-pass Quad!)
      dispatch_pf_merkle_leaves<2, 2048, 256, WRITE_CODES>(
          b3_mode, (rows + 1) / 2, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 5120) {
      dispatch_pf_merkle_leaves<2, 5120, 256, WRITE_CODES>(
          b3_mode, (rows + 1) / 2, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
  } else if (eff_hid == kHashId128) {
    if (k == 1280) {
      dispatch_pf_merkle_leaves<4, 1280, 128, WRITE_CODES>(
          b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 2048) {
      dispatch_pf_merkle_leaves<4, 2048, 128, WRITE_CODES>(
          b3_mode, (rows + 3) / 4, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
    if (k == 5120) {
      dispatch_pf_merkle_leaves<1, 5120, 128, WRITE_CODES>(
          b3_mode, rows, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
          d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, st,
          d_seed_b8, eff_hid, h, d_a_keys_out, d_merkle_cnt);
      return true;
    }
  }
  return false;
}

void launch_prequant_row_fp8_merkle(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                                    int8_t* d_codes, uint16_t* d_scales,
                                    float* d_sumsq, float* d_amax,
                                    const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                    uint32_t* d_root_codes8, uint32_t* d_root_scales8,
                                    int rows, int k, cudaStream_t st,
                                    const uint32_t* d_seed_b8,
                                    uint8_t hash_id_a, uint32_t h,
                                    DeviceAKeys* d_a_keys_out,
                                    int32_t* d_merkle_cnt,
                                    bool write_codes,
                                    size_t slice_stride_rows) {
  const uint8_t eff_hid = (hash_id_a <= 3u) ? hash_id_a : kHashId1024;
  const size_t leaf_bytes = (size_t)leaf_bytes_from_hash_id(eff_hid);
  const size_t bytes_a = (size_t)rows * (size_t)k;
  const size_t bytes_b = (size_t)rows * (size_t)(k >> 3) * 2ull;
  const size_t la = std::max<size_t>(1ull, (bytes_a + leaf_bytes - 1ull) / leaf_bytes);
  const size_t lb = std::max<size_t>(1ull, (bytes_b + leaf_bytes - 1ull) / leaf_bytes);

  const int b3_mode = pf_duo_b3_enabled() ? 2 : (pf_quad_b3_enabled() ? 1 : 0);

  if (write_codes) {
    if (launch_prequant_row_fp8_merkle_fast<true>(
            b3_mode, eff_hid, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, k, st,
            d_seed_b8, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows)) {
      return;
    }
  } else {
    if (launch_prequant_row_fp8_merkle_fast<false>(
            b3_mode, eff_hid, d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax,
            d_key8, d_scratch_u32, d_root_codes8, d_root_scales8, la, lb, rows, k, st,
            d_seed_b8, h, d_a_keys_out, d_merkle_cnt, slice_stride_rows)) {
      return;
    }
  }

  // Fallback for any other (rows, k, eff_hid): honors exact requested eff_hid (requires non-null d_codes/d_scales).
  launch_prequant_row_fp8(d_row_fp8, d_ue8m0_row, d_codes, d_scales, d_sumsq, d_amax, rows, k, st, slice_stride_rows);
  switch (eff_hid) {
    case kHashId128:
      launch_merkle_roots_pair_leaf<128>(d_codes, bytes_a, d_scales, bytes_b, d_key8, d_scratch_u32,
                                         d_root_codes8, d_root_scales8, st,
                                         d_seed_b8, (uint32_t)rows, eff_hid, h, d_a_keys_out);
      break;
    case kHashId256:
      launch_merkle_roots_pair_leaf<256>(d_codes, bytes_a, d_scales, bytes_b, d_key8, d_scratch_u32,
                                         d_root_codes8, d_root_scales8, st,
                                         d_seed_b8, (uint32_t)rows, eff_hid, h, d_a_keys_out);
      break;
    case kHashId512:
      launch_merkle_roots_pair_leaf<512>(d_codes, bytes_a, d_scales, bytes_b, d_key8, d_scratch_u32,
                                         d_root_codes8, d_root_scales8, st,
                                         d_seed_b8, (uint32_t)rows, eff_hid, h, d_a_keys_out);
      break;
    default:
      launch_merkle_roots_pair_leaf<1024>(d_codes, bytes_a, d_scales, bytes_b, d_key8, d_scratch_u32,
                                          d_root_codes8, d_root_scales8, st,
                                          d_seed_b8, (uint32_t)rows, eff_hid, h, d_a_keys_out);
      break;
  }
}

void launch_decode_prep_a_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                              int8_t* d_codes, uint16_t* d_scales,
                              const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                              const uint8_t* d_f_a, const uint8_t* d_f_b,
                              DeviceAKeys* d_a_keys_out,
                              uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                              int m, int k, cudaStream_t st,
                              bool f_b_tiled_t, uint32_t* d_scratch_u32,
                              const DecodeStats* d_dec_stats, uint8_t hash_id_a) {
  launch_decode_prep_dispatch<false>(
      d_row_fp8, d_ue8m0_row, static_cast<const __nv_bfloat16*>(nullptr),
      static_cast<const __nv_bfloat16*>(nullptr), 0.0f,
      d_codes, d_scales, d_key_a8, d_seed_b8,
      d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out,
      m, k, st, f_b_tiled_t, d_scratch_u32, d_dec_stats, hash_id_a);
}

void launch_decode_prep_a_rmsnorm(const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
                                  int8_t* d_codes, uint16_t* d_scales,
                                  const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                                  const uint8_t* d_f_a, const uint8_t* d_f_b,
                                  DeviceAKeys* d_a_keys_out,
                                  uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                                  int m, int k, cudaStream_t st,
                                  bool f_b_tiled_t, uint32_t* d_scratch_u32,
                                  const DecodeStats* d_dec_stats, uint8_t hash_id_a) {
  launch_decode_prep_dispatch<true>(
      static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
      d_x_bf16, d_norm_w, eps,
      d_codes, d_scales, d_key_a8, d_seed_b8,
      d_f_a, d_f_b, d_a_keys_out, d_prime_out, d_inv_alpha_out, d_peel_out,
      m, k, st, f_b_tiled_t, d_scratch_u32, d_dec_stats, hash_id_a);
}

void launch_finalize_a_keys(const uint32_t* d_root_codes8, const uint32_t* d_root_scales8,
                            const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                            uint32_t m, uint8_t hash_id_a, uint32_t h,
                            DeviceAKeys* d_out, cudaStream_t st) {
  launch_pdl_ops(k_finalize_a_keys, dim3(1), dim3(2), 0, st,
                 d_root_codes8, d_root_scales8, d_key_a8, d_seed_b8, m, hash_id_a, h, d_out);
}

void launch_finalize_b_keys(const uint32_t* d_root_codes8, const uint32_t* d_root_scales8,
                            const uint32_t* d_key_b8, uint32_t k, uint32_t r, uint32_t n,
                            uint8_t hash_id_b, uint32_t w,
                            uint32_t* d_hb8, uint32_t* d_seed_b8, uint32_t* d_noise_key_b8,
                            cudaStream_t st) {
  launch_pdl_ops(k_finalize_b_keys, dim3(1), dim3(1), 0, st,
                 d_root_codes8, d_root_scales8, d_key_b8, k, r, n, hash_id_b, w,
                 d_hb8, d_seed_b8, d_noise_key_b8);
}

void launch_reset_hit_signal(HitRecord* d_hit, uint32_t* d_hit_lock, cudaStream_t st) {
  if (d_hit == nullptr) return;
  k_reset_hit_signal<<<1, 1, 0, st>>>(d_hit, d_hit_lock);
}

void launch_gram_factor_32x32(const uint8_t* d_f_b, const uint8_t* d_f_a,
                              float* d_gram_out, int k, cudaStream_t st) {
  if (k <= 0) return;
  k_gram_factor_32x32<<<1, 1024, 0, st>>>(d_f_b, d_f_a, d_gram_out, k);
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

static constexpr size_t kNqInternalSplitKRowsCap = 8192ull;  // 8192 * 32 floats = 1 MiB
static constexpr size_t kNqInternalSplitKBlocksCap = 128ull; // 128 uint32 counters = 512 B

struct NqSplitKStreamSlot {
  cudaStream_t st = nullptr;
  float* d_partials[2] = {nullptr, nullptr};
  uint32_t* d_cnt[2] = {nullptr, nullptr};
  int parity = 0;
};

static std::mutex g_nq_sk_mu;
static NqSplitKStreamSlot g_nq_sk_slots[8];
static int g_nq_sk_num = 0;

// Resolves Split-K partial & counter buffers safely with zero mutex/CUDA-API overhead when caller provides
// 1 MiB d_fnq_partials (8192 rows x 32 floats) + 128 uint32 counters (PearlRuntime allocates 1 MiB per slot).
// Falls back to a per-stream ping-pong 1 MiB internal workspace when caller passes nullptr (e.g. microbenches).
static bool resolve_nq_splitk_ws(int rows, int ksplit, int blocks_m,
                                 float* caller_partials, uint32_t* caller_cnt,
                                 cudaStream_t st,
                                 float*& out_partials, uint32_t*& out_cnt) {
  const size_t need_rows = (size_t)ksplit * (size_t)rows;
  if (caller_partials != nullptr && caller_cnt != nullptr &&
      need_rows <= kNqInternalSplitKRowsCap && blocks_m <= int(kNqInternalSplitKBlocksCap)) {
    out_partials = caller_partials;
    out_cnt = caller_cnt;
    return true;
  }
  if (need_rows > kNqInternalSplitKRowsCap || blocks_m > int(kNqInternalSplitKBlocksCap)) {
    return false;
  }
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(st, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  std::lock_guard<std::mutex> lk(g_nq_sk_mu);
  int idx = -1;
  for (int i = 0; i < g_nq_sk_num; ++i) {
    if (g_nq_sk_slots[i].st == st) {
      idx = i;
      break;
    }
  }
  if (idx < 0) {
    if (g_nq_sk_num >= 8) return false;
    idx = g_nq_sk_num++;
    g_nq_sk_slots[idx].st = st;
    for (int p = 0; p < 2; ++p) {
      if (cudaMalloc(&g_nq_sk_slots[idx].d_partials[p], kNqInternalSplitKRowsCap * 32ull * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&g_nq_sk_slots[idx].d_cnt[p], kNqInternalSplitKBlocksCap * sizeof(uint32_t)) != cudaSuccess) {
        for (int q = 0; q <= p; ++q) {
          if (g_nq_sk_slots[idx].d_partials[q]) cudaFree(g_nq_sk_slots[idx].d_partials[q]);
          if (g_nq_sk_slots[idx].d_cnt[q]) cudaFree(g_nq_sk_slots[idx].d_cnt[q]);
          g_nq_sk_slots[idx].d_partials[q] = nullptr;
          g_nq_sk_slots[idx].d_cnt[q] = nullptr;
        }
        --g_nq_sk_num;
        return false;
      }
      cudaMemsetAsync(g_nq_sk_slots[idx].d_cnt[p], 0, kNqInternalSplitKBlocksCap * sizeof(uint32_t), st);
    }
  }
  const int par = g_nq_sk_slots[idx].parity;
  g_nq_sk_slots[idx].parity = par ^ 1;
  out_partials = g_nq_sk_slots[idx].d_partials[par];
  out_cnt = g_nq_sk_slots[idx].d_cnt[par];
  return true;
}

template <int WARPS, bool SIDE_B = false, bool SPLIT_K = false, bool FROM_FP8 = false>
static inline void dispatch_nq_bk128(
    const int8_t* d_codes, const uint16_t* d_scales,
    const float* d_sumsq, const float* d_amax,
    const uint32_t* d_noise_key8, uint8_t side,
    const uint8_t* d_f_self, const uint8_t* d_f_other,
    uint8_t* d_prime_out, uint8_t* d_e_out,
    float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
    int rows, int k, dim3 grid, cudaStream_t st,
    bool f_other_tiled_t,
    float* d_splitk_partials, uint32_t* d_splitk_cnt, const float* d_gram_g32,
    const uint8_t* d_row_fp8 = nullptr, const uint8_t* d_ue8m0_row = nullptr,
    int peel_mode = 0, bool resident = false, size_t dyn_smem = 0,
    size_t slice_stride_rows = 0) {
  constexpr int NTHREADS = WARPS * 32;
  const bool alloc_aprime = nq_alloc_aprime_enabled();
  if constexpr (SIDE_B) {
    (void)resident; (void)dyn_smem; (void)slice_stride_rows;
    launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, false, true, false, false, false>,
                   grid, dim3(NTHREADS), 0, st,
                   d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                   d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                   d_splitk_partials, d_splitk_cnt, d_gram_g32, false,
                   static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr), peel_mode, size_t(0));
  } else if (f_other_tiled_t) {
    if constexpr (SPLIT_K) {
      if (resident && dyn_smem > 0) {
        launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, true, false, true, FROM_FP8, true>,
                       grid, dim3(NTHREADS), dyn_smem, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                       d_splitk_partials, d_splitk_cnt, d_gram_g32, alloc_aprime, d_row_fp8, d_ue8m0_row,
                       peel_mode, slice_stride_rows);
        return;
      }
    }
    launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, true, false, SPLIT_K, FROM_FP8, false>,
                   grid, dim3(NTHREADS), 0, st,
                   d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                   d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                   d_splitk_partials, d_splitk_cnt, d_gram_g32, alloc_aprime, d_row_fp8, d_ue8m0_row,
                   peel_mode, slice_stride_rows);
  } else {
    (void)resident; (void)dyn_smem;
    launch_pdl_ops(k_noisy_quant_tc_peel_a_bk128<WARPS, false, false, SPLIT_K, FROM_FP8, false>,
                   grid, dim3(NTHREADS), 0, st,
                   d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                   d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                   d_splitk_partials, d_splitk_cnt, d_gram_g32, alloc_aprime, d_row_fp8, d_ue8m0_row,
                   peel_mode, slice_stride_rows);
  }
}

// Unified A-side TC_PEEL_A BK=128 dispatcher shared IDENTICALLY by launch_noisy_quant and launch_noisy_quant_from_fp8
// (guarantees identical K-splitting & deterministic peel accumulation -> 0 bit diffs between FROM_FP8=false & true!).
template <bool FROM_FP8>
static inline bool dispatch_nq_tc_peel_a_bk128_unified(
    const int8_t* d_codes, const uint16_t* d_scales,
    const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
    const float* d_sumsq, const float* d_amax,
    const uint32_t* d_noise_key8,
    const uint8_t* d_f_self, const uint8_t* d_f_other,
    uint8_t* d_prime_out, uint8_t* d_e_out,
    float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
    int rows, int k, cudaStream_t st,
    bool f_other_tiled_t,
    float* d_splitk_partials, uint32_t* d_splitk_cnt,
    int peel_mode,
    size_t slice_stride_rows = 0) {
  if ((k & 127) != 0 || k <= 0) return false;
  const int n_k128 = k >> 7;
  const bool bm32_large = nq_bm32_enabled();
  const bool use_res = f_other_tiled_t && nq_resident_enabled();

  if (nq_splitk_enabled() && k >= 256) {
    // 1. Small-M (rows <= 256): BM=16 (WARPS=1) + uncapped ksplit up to 16 -> 64-128 CTAs, fits in 256 KB buffer!
    if (rows <= 256 && nq_lowm_bm16_enabled()) {
      const int blocks_m = (rows + 15) / 16;
      const int max_ks_buf = std::max(1, 2048 / rows);
      const int max_ks_cta = std::max(2, 144 / blocks_m);
      const int ksplit = std::min({16, n_k128, max_ks_buf, max_ks_cta});
      if (ksplit >= 2) {
        float* sk_p = nullptr;
        uint32_t* sk_c = nullptr;
        if (resolve_nq_splitk_ws(rows, ksplit, blocks_m, d_splitk_partials, d_splitk_cnt, st, sk_p, sk_c)) {
          const int max_kt = (n_k128 + ksplit - 1) / ksplit;
          const bool res = use_res && (max_kt <= 5);
          dispatch_nq_bk128<1, false, true, FROM_FP8>(
              d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, 0u,
              d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
              rows, k, dim3(blocks_m, ksplit), st, f_other_tiled_t,
              sk_p, sk_c, nullptr, d_row_fp8, d_ue8m0_row, peel_mode,
              res, res ? (size_t(max_kt) * sizeof(NqStageSmem)) : 0ull, slice_stride_rows);
          return true;
        }
      }
    }
    // 2. Medium-M (rows <= 512): BM=32 (WARPS=2) + ksplit up to 4 (+ RESIDENT when max_kt <= 5)!
    if (rows <= 512) {
      const int blocks_m = (rows + 31) / 32;
      const int ksplit = std::min({4, n_k128, std::max(1, 2048 / rows)});
      if (ksplit >= 2) {
        float* sk_p = nullptr;
        uint32_t* sk_c = nullptr;
        if (resolve_nq_splitk_ws(rows, ksplit, blocks_m, d_splitk_partials, d_splitk_cnt, st, sk_p, sk_c)) {
          const int max_kt = (n_k128 + ksplit - 1) / ksplit;
          const bool res = use_res && (max_kt <= 5);
          dispatch_nq_bk128<2, false, true, FROM_FP8>(
              d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, 0u,
              d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
              rows, k, dim3(blocks_m, ksplit), st, f_other_tiled_t,
              sk_p, sk_c, nullptr, d_row_fp8, d_ue8m0_row, peel_mode,
              res, res ? (size_t(max_kt) * sizeof(NqStageSmem)) : 0ull, slice_stride_rows);
          return true;
        }
      }
    }
    // 3. Mid-Large-M (513 <= rows <= 1536): WARPS=4 (BM=64) SPLIT_K -> <=96 CTAs (8 warps/SM)!
    if (rows > 512 && rows <= 1536 && nq_large_splitk_enabled() && !bm32_large) {
      const int blocks_m = (rows + 63) / 64;
      const int desired_ks = std::max(2, (96 + blocks_m - 1) / blocks_m);
      const int max_ks_buf = int(kNqInternalSplitKRowsCap / (size_t)rows);
      const int ksplit = std::min({desired_ks, n_k128, 4, max_ks_buf});
      if (ksplit >= 2) {
        float* sk_p = nullptr;
        uint32_t* sk_c = nullptr;
        if (resolve_nq_splitk_ws(rows, ksplit, blocks_m, d_splitk_partials, d_splitk_cnt, st, sk_p, sk_c)) {
          const int max_kt = (n_k128 + ksplit - 1) / ksplit;
          const bool res = use_res && (max_kt <= 5);
          dispatch_nq_bk128<4, false, true, FROM_FP8>(
              d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, 0u,
              d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
              rows, k, dim3(blocks_m, ksplit), st, f_other_tiled_t,
              sk_p, sk_c, nullptr, d_row_fp8, d_ue8m0_row, peel_mode,
              res, res ? (size_t(max_kt) * sizeof(NqStageSmem)) : 0ull, slice_stride_rows);
          return true;
        }
      }
    }
  }

  // 4. Non-Split-K Large-M BK=128 WARPS=4 (64 rows/CTA) unless PEARL_NQ_BM32=1
  if (rows >= 2304 && !bm32_large) {
    int blocks = (rows + 63) / 64;
    dispatch_nq_bk128<4, false, false, FROM_FP8>(
        d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, 0u,
        d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
        rows, k, dim3(blocks), st, f_other_tiled_t, nullptr, nullptr, nullptr,
        d_row_fp8, d_ue8m0_row, peel_mode, false, 0ull, slice_stride_rows);
    return true;
  }

  // 5. Non-Split-K Mid/Small-M (or PEARL_NQ_BM32=1) BK=128 WARPS=2
  if (FROM_FP8 || (rows >= 513 && nq_bk128_mid_enabled()) || (rows >= 2304 && bm32_large) || peel_mode != kPeelModeBf16) {
    int blocks = (rows + 31) / 32;
    dispatch_nq_bk128<2, false, false, FROM_FP8>(
        d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, 0u,
        d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
        rows, k, dim3(blocks), st, f_other_tiled_t, nullptr, nullptr, nullptr,
        d_row_fp8, d_ue8m0_row, peel_mode, false, 0ull, slice_stride_rows);
    return true;
  }
  return false;
}

void launch_quantize_peel_mxfp8(const __nv_bfloat16* d_peel_bf16, void* d_peel_mxfp8_out,
                                int rows, cudaStream_t st) {
  if (rows <= 0 || d_peel_bf16 == nullptr || d_peel_mxfp8_out == nullptr) return;
  const int blocks = (rows + 3) / 4;
  k_quantize_peel_mxfp8<<<blocks, 128, 0, st>>>(d_peel_bf16, d_peel_mxfp8_out, rows);
}

void launch_quantize_peel_int8(const __nv_bfloat16* d_peel_bf16, void* d_peel_i8_out,
                               int rows, cudaStream_t st) {
  if (rows <= 0 || d_peel_bf16 == nullptr || d_peel_i8_out == nullptr) return;
  const int blocks = (rows + 3) / 4;
  k_quantize_peel_int8<<<blocks, 128, 0, st>>>(d_peel_bf16, d_peel_i8_out, rows);
}

void launch_noisy_quant(const int8_t* d_codes, const uint16_t* d_scales,
                        const float* d_sumsq, const float* d_amax,
                        const uint32_t* d_noise_key8, uint8_t side,
                        const uint8_t* d_f_self, const uint8_t* d_f_other,
                        uint8_t* d_prime_out, uint8_t* d_e_out,
                        float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                        int rows, int k, cudaStream_t st,
                        bool f_other_tiled_t,
                        float* d_splitk_partials,
                        uint32_t* d_splitk_cnt,
                        const float* d_gram_g32,
                        int peel_mode_arg) {
  if (rows <= 0 || k <= 0) return;
  const bool tc_peel_a = (d_peel_out != nullptr && d_f_other != nullptr && side == 0);
  const bool peel_b = (d_peel_out != nullptr && d_f_other != nullptr && side != 0);
  const bool use_f32x2 = nq_f32x2_enabled();
  const int peel_mode = resolve_peel_mode(peel_mode_arg, k);
  if (tc_peel_a) {
    if (dispatch_nq_tc_peel_a_bk128_unified<false>(
            d_codes, d_scales, nullptr, nullptr, d_sumsq, d_amax, d_noise_key8,
            d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
            rows, k, st, f_other_tiled_t, d_splitk_partials, d_splitk_cnt, peel_mode)) {
      return;
    }
    int blocks = (rows + 15) / 16;
    const uint8_t* null_u8 = nullptr;
    if (use_f32x2) {
      if (f_other_tiled_t) {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, true, true, false>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                       null_u8, null_u8, peel_mode, size_t(0));
      } else {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, false, true, false>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                       null_u8, null_u8, peel_mode, size_t(0));
      }
    } else {
      if (f_other_tiled_t) {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, true, false, false>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                       null_u8, null_u8, peel_mode, size_t(0));
      } else {
        launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, false, false, false>, dim3(blocks), dim3(128), 0, st,
                       d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
                       d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                       null_u8, null_u8, peel_mode, size_t(0));
      }
    }
  } else if (peel_b) {
    // Fast Algebraic Gram-Factor Tensor-Core B-side peel (15-30x faster than scalar SCALAR_PEEL_B!):
    // Computes B' + B'@F_A via mxf8f6f4 Tensor Cores, then B_peel = [rndb(beta_B*E_B)@G - B'@F_A || -beta_B*E_B]!
    if (d_gram_g32 != nullptr && !f_other_tiled_t && (k % 128) == 0 && k > 0 && ((rows % 32) == 0 || peel_mode != kPeelModeBf16)) {
      if (rows >= 64) {
        dispatch_nq_bk128<4, true, false, false>(
            d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
            d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
            rows, k, dim3((rows + 63) / 64), st, false, nullptr, nullptr, d_gram_g32,
            nullptr, nullptr, peel_mode);
      } else {
        dispatch_nq_bk128<2, true, false, false>(
            d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
            d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
            rows, k, dim3((rows + 31) / 32), st, false, nullptr, nullptr, d_gram_g32,
            nullptr, nullptr, peel_mode);
      }
      return;
    }
    int blocks = (rows + 15) / 16;
    const uint8_t* null_u8 = nullptr;
    if (use_f32x2) {
      k_noisy_quant_sm121_impl<false, true, false, true, false><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
          null_u8, null_u8, peel_mode, size_t(0));
    } else {
      k_noisy_quant_sm121_impl<false, true, false, false, false><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
          null_u8, null_u8, peel_mode, size_t(0));
    }
  } else {
    int blocks = (rows + 15) / 16;
    if (use_f32x2) {
      k_noisy_quant_sm121_impl<false, false, false, true, false><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    } else {
      k_noisy_quant_sm121_impl<false, false, false, false, false><<<blocks, 128, 0, st>>>(
          d_codes, d_scales, d_sumsq, d_amax, d_noise_key8, side,
          d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k);
    }
  }
}

void launch_noisy_quant_from_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                                 const float* d_sumsq, const float* d_amax,
                                 const uint32_t* d_noise_key8,
                                 const uint8_t* d_f_self, const uint8_t* d_f_other,
                                 uint8_t* d_prime_out, uint8_t* d_e_out,
                                 float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                                 int rows, int k, cudaStream_t st,
                                 bool f_other_tiled_t,
                                 float* d_splitk_partials,
                                 uint32_t* d_splitk_cnt,
                                 int peel_mode_arg,
                                 size_t slice_stride_rows) {
  if (rows <= 0 || k <= 0) return;
  const bool tc_peel_a = (d_peel_out != nullptr && d_f_other != nullptr);
  const int peel_mode = resolve_peel_mode(peel_mode_arg, k);
  const int8_t* null_codes = nullptr;
  const uint16_t* null_scales = nullptr;

  if (tc_peel_a) {
    if (dispatch_nq_tc_peel_a_bk128_unified<true>(
            null_codes, null_scales, d_row_fp8, d_ue8m0_row, d_sumsq, d_amax, d_noise_key8,
            d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out,
            rows, k, st, f_other_tiled_t, d_splitk_partials, d_splitk_cnt, peel_mode, slice_stride_rows)) {
      return;
    }
  }

  // Fallback for non-128-K (k % 64 == 0) or non-peel A-side calls
  int blocks = (rows + 15) / 16;
  if (tc_peel_a) {
    if (f_other_tiled_t) {
      launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, true, true, true>, dim3(blocks), dim3(128), 0, st,
                     null_codes, null_scales, d_sumsq, d_amax, d_noise_key8, uint8_t(0),
                     d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                     d_row_fp8, d_ue8m0_row, peel_mode, slice_stride_rows);
    } else {
      launch_pdl_ops(k_noisy_quant_sm121_impl<true, false, false, true, true>, dim3(blocks), dim3(128), 0, st,
                     null_codes, null_scales, d_sumsq, d_amax, d_noise_key8, uint8_t(0),
                     d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                     d_row_fp8, d_ue8m0_row, peel_mode, slice_stride_rows);
    }
  } else {
    launch_pdl_ops(k_noisy_quant_sm121_impl<false, false, false, true, true>, dim3(blocks), dim3(128), 0, st,
                   null_codes, null_scales, d_sumsq, d_amax, d_noise_key8, uint8_t(0),
                   d_f_self, d_f_other, d_prime_out, d_e_out, d_inv_alpha_out, d_peel_out, rows, k,
                   d_row_fp8, d_ue8m0_row, kPeelModeBf16, slice_stride_rows);
  }
}

void launch_noisy_quant_idle_from_seed(uint64_t seed,
                                       const float* d_sumsq, const float* d_amax,
                                       const uint32_t* d_noise_key8,
                                       const uint8_t* d_f_self,
                                       uint8_t* d_prime_out,
                                       int rows, int k, cudaStream_t st,
                                       uint8_t* d_e_out,
                                       float* d_inv_alpha_out) {
  if (rows <= 0 || k <= 0 || (k & 127) != 0) return;
  const int blocks = (rows + 63) / 64;
  const bool alloc_aprime = nq_alloc_aprime_enabled();
  launch_pdl_ops(k_noisy_quant_idle_from_seed, dim3(blocks), dim3(128), 0, st,
                 seed, d_sumsq, d_amax, d_noise_key8, d_f_self,
                 d_prime_out, d_e_out, d_inv_alpha_out, rows, k, alloc_aprime);
}

template <bool FUSE_RMSNORM, bool FO_TILED_T, bool QUAD_B3, int LEAF_BYTES>
static void warm_dec_prep_1cta_one() {
  constexpr size_t smem_sz = dec_prep_smem_1cta_bytes<LEAF_BYTES, FO_TILED_T>();
  constexpr int ridx = FUSE_RMSNORM ? 1 : 0;
  constexpr int fo_i = FO_TILED_T ? 1 : 0;
  constexpr int q_i = QUAD_B3 ? 1 : 0;
  constexpr int hid_idx = (LEAF_BYTES == 128) ? 0 : (LEAF_BYTES == 256) ? 1 : (LEAF_BYTES == 512) ? 2 : 3;
  if constexpr (smem_sz > 48128ull) {
    cudaFuncSetAttribute(k_decode_prep_a_impl<FUSE_RMSNORM, FO_TILED_T, QUAD_B3, LEAF_BYTES>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_sz);
  }
  g_attr_dp_all[ridx][fo_i][q_i][hid_idx] = true;
}

template <int LEAF_BYTES>
static void warm_dec_prep_1cta_leaf() {
  warm_dec_prep_1cta_one<false, false, false, LEAF_BYTES>();
  warm_dec_prep_1cta_one<false, false, true,  LEAF_BYTES>();
  warm_dec_prep_1cta_one<false, true,  false, LEAF_BYTES>();
  warm_dec_prep_1cta_one<false, true,  true,  LEAF_BYTES>();
  warm_dec_prep_1cta_one<true,  false, false, LEAF_BYTES>();
  warm_dec_prep_1cta_one<true,  false, true,  LEAF_BYTES>();
  warm_dec_prep_1cta_one<true,  true,  false, LEAF_BYTES>();
  warm_dec_prep_1cta_one<true,  true,  true,  LEAF_BYTES>();
}

void warm_ops_smem_attributes() {
  (void)ops_pdl_enabled();
  (void)nq_bk128_mid_enabled();
  (void)nq_alloc_aprime_enabled();
  (void)nq_f32x2_enabled();
  (void)nq_splitk_enabled();
  (void)nq_bm32_enabled();
  (void)mxfp8_peel_env_enabled();
  (void)int8_peel_env_mode();
  (void)dec_prep_mode();
  (void)dec_quad_b3_enabled();
  (void)merkle_quad_b3_enabled();
  (void)pf_quad_b3_enabled();
  (void)pf_duo_b3_enabled();
  (void)pf_5120_1pass_enabled();
  (void)pf_5120_zsc_enabled();
  (void)pf_dual_closer_enabled();
  (void)pf_wob_leaves8_enabled();
  (void)pf_quad_1pass_enabled();
  (void)nq_resident_enabled();
  (void)nq_large_splitk_enabled();
  (void)nq_lowm_bm16_enabled();
  (void)lowm_fine_leaf_env_enabled();
  (void)nowrite_idle_a_env_enabled();
  warm_dec_prep_1cta_leaf<128>();
  warm_dec_prep_1cta_leaf<256>();
  warm_dec_prep_1cta_leaf<512>();
  warm_dec_prep_1cta_leaf<1024>();
}

}  // namespace pearl
