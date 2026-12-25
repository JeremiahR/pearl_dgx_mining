#include "pearl_blake3.cuh"
#include "pearl_tma.cuh"
#include "pearl_v4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace pearl {

namespace {

constexpr uint32_t kFoldMul = 0x9E3779B1u;
constexpr int kSextPad = 17;  // padded u32 stride: gcd(17, 32) == 1 -> zero SMEM bank conflicts!

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_async4_ca(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 4 : 0) : "memory");
}

__device__ __forceinline__ void cp_async8_ca(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const void* src) {
  uint32_t v;
  asm("ld.global.cs.b32 %0, [%1];\n" : "=r"(v) : "l"(src));
  return v;
}

__device__ __forceinline__ uint4 ld_global_cs_l2_256_u4(const void* src) {
  uint4 v;
  asm("ld.global.cs.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(src));
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* dst, uint32_t val) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(dst), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* src) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(src) : "memory");
  return v;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* dst, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
               : "=r"(old)
               : "l"(dst), "r"(val)
               : "memory");
  return old;
}

__device__ __forceinline__ void st_global_cs_u4(void* dst, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

struct InferOut4 {
  __nv_bfloat16* p[4];
};

__device__ __forceinline__ uint32_t sum4_bf162_u32(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t yu) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 a0, a1, b0, b1, c0, c1, d0, d1;\n\t"
      ".reg .f32 s0, s1;\n\t"
      ".reg .b64 pa, pb, pc, pd;\n\t"
      "shl.b32 a0, %1, 16;\n\t"
      "and.b32 a1, %1, 0xFFFF0000;\n\t"
      "shl.b32 b0, %2, 16;\n\t"
      "and.b32 b1, %2, 0xFFFF0000;\n\t"
      "shl.b32 c0, %3, 16;\n\t"
      "and.b32 c1, %3, 0xFFFF0000;\n\t"
      "shl.b32 d0, %4, 16;\n\t"
      "and.b32 d1, %4, 0xFFFF0000;\n\t"
      "mov.b64 pa, {a0, a1};\n\t"
      "mov.b64 pb, {b0, b1};\n\t"
      "mov.b64 pc, {c0, c1};\n\t"
      "mov.b64 pd, {d0, d1};\n\t"
      "add.rn.f32x2 pa, pa, pb;\n\t"
      "add.rn.f32x2 pa, pa, pc;\n\t"
      "add.rn.f32x2 pa, pa, pd;\n\t"
      "mov.b64 {s0, s1}, pa;\n\t"
      "cvt.rn.bf16x2.f32 %0, s1, s0;\n\t"
      "}"
      : "=r"(out)
      : "r"(p0), "r"(p1), "r"(p2), "r"(yu));
  return out;
#else
  float s0 = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(p0 << 16), __uint_as_float(p1 << 16)),
                                 __uint_as_float(p2 << 16)), __uint_as_float(yu << 16));
  float s1 = __fadd_rn(__fadd_rn(__fadd_rn(__uint_as_float(p0 & 0xFFFF0000u), __uint_as_float(p1 & 0xFFFF0000u)),
                                 __uint_as_float(p2 & 0xFFFF0000u)), __uint_as_float(yu & 0xFFFF0000u));
  __nv_bfloat162 r = __floats2bfloat162_rn(s0, s1);
  return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ uint4 sum4_bf162_u4(uint4 p0, uint4 p1, uint4 p2, uint4 y) {
  uint4 out;
  out.x = sum4_bf162_u32(p0.x, p1.x, p2.x, y.x);
  out.y = sum4_bf162_u32(p0.y, p1.y, p2.y, y.y);
  out.z = sum4_bf162_u32(p0.z, p1.z, p2.z, y.z);
  out.w = sum4_bf162_u32(p0.w, p1.w, p2.w, y.w);
  return out;
}

__device__ __forceinline__ uint32_t sum2_bf162_u32(uint32_t p0, uint32_t yu) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 a0, a1, d0, d1;\n\t"
      ".reg .f32 s0, s1;\n\t"
      ".reg .b64 pa, pd;\n\t"
      "shl.b32 a0, %1, 16;\n\t"
      "and.b32 a1, %1, 0xFFFF0000;\n\t"
      "shl.b32 d0, %2, 16;\n\t"
      "and.b32 d1, %2, 0xFFFF0000;\n\t"
      "mov.b64 pa, {a0, a1};\n\t"
      "mov.b64 pd, {d0, d1};\n\t"
      "add.rn.f32x2 pa, pa, pd;\n\t"
      "mov.b64 {s0, s1}, pa;\n\t"
      "cvt.rn.bf16x2.f32 %0, s1, s0;\n\t"
      "}"
      : "=r"(out)
      : "r"(p0), "r"(yu));
  return out;
#else
  float s0 = __fadd_rn(__uint_as_float(p0 << 16), __uint_as_float(yu << 16));
  float s1 = __fadd_rn(__uint_as_float(p0 & 0xFFFF0000u), __uint_as_float(yu & 0xFFFF0000u));
  __nv_bfloat162 r = __floats2bfloat162_rn(s0, s1);
  return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ uint4 sum2_bf162_u4(uint4 p0, uint4 y) {
  uint4 out;
  out.x = sum2_bf162_u32(p0.x, y.x);
  out.y = sum2_bf162_u32(p0.y, y.y);
  out.z = sum2_bf162_u32(p0.z, y.z);
  out.w = sum2_bf162_u32(p0.w, y.w);
  return out;
}

constexpr uint32_t kInferFlagAlongM = 1u;
constexpr uint32_t kInferFlagEvictB = 2u;
constexpr uint32_t kInferFlagMxfp8Peel = 4u;
constexpr uint32_t kInferFlagSum4Prefetch = 8u;
constexpr uint32_t kInferFlagInt8Peel = 16u;

// Adaptive L2-friendly CTA grid swizzle for GB10 (48 SMs = 96 concurrent CTAs, 24 MB L2):
//   - AlongM serpentine (wide-N e.g. cat4 3072x32768x1280, grid_n >= 128 && grid_n > grid_m * 2):
//     Column-major serpentine along M -> all grid_m CTAs for each B' column launch in the same wave
//     (maximum concurrent B' reuse while B' uses L2 evict_first, and A' stays 100% hot in 24 MB L2!).
//   - Wide-N (grid_n > grid_m, e.g. TOA wq_b 24x64, wo_b 24x40, w13 8x32):
//     M-major strips of GROUP N-tiles with snake-ordered M -> each B tile is read once from DRAM
//     while the smaller A matrix stays hot in 24 MB L2 across strip reversals!
//   - Tall-M / square (grid_m >= grid_n, e.g. wq_a 24x10, fused wq_a+wkv 24x14, wkv 24x4):
//     N-major strips of GROUP M-tiles with snake-ordered N -> each A tile is read once from DRAM
//     while the smaller B matrix stays hot in 24 MB L2 across strip reversals!
template <int GROUP>
__device__ __forceinline__ void swizzle_cta_l2(
    int linear_cta, int grid_m, int grid_n, int& tile_m, int& tile_n, bool along_m = false) {
  if (along_m) {
    const int tn = linear_cta / grid_m;
    const int tm_raw = linear_cta - tn * grid_m;
    tile_n = tn;
    tile_m = (tn & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
    return;
  }
  if (grid_n > grid_m) {
    const int ctas_per_strip = grid_m * GROUP;
    const int strip_idx = linear_cta / ctas_per_strip;
    const int strip_n0 = strip_idx * GROUP;
    const int strip_w = min(GROUP, grid_n - strip_n0);
    const int rem = linear_cta - strip_idx * ctas_per_strip;
    const int tm_raw = rem / strip_w;
    tile_m = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
    tile_n = strip_n0 + (rem - tm_raw * strip_w);
  } else {
    const int ctas_per_strip = GROUP * grid_n;
    const int strip_idx = linear_cta / ctas_per_strip;
    const int strip_m0 = strip_idx * GROUP;
    const int strip_h = min(GROUP, grid_m - strip_m0);
    const int rem = linear_cta - strip_idx * ctas_per_strip;
    const int tn_raw = rem / strip_h;
    tile_n = (strip_idx & 1) ? (grid_n - 1 - tn_raw) : tn_raw;
    tile_m = strip_m0 + (rem - tn_raw * strip_h);
  }
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void cp_async16_l2_256(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
}

__device__ __forceinline__ void gemm_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void gemm_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

inline bool gemm_pdl_enabled() {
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

inline bool epilogue_cs_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_EPILOGUE_CS")) {
      return std::atoi(v) != 0;
    }
    return true;  // .cs >= threshold keeps cat4 128 MiB output from thrashing 24 MB L2 on C=8 64K
  }();
  return on;
}

// Minimum BF16 output size to use streaming st.global.cs.v4.u32 (default 16 MiB:
// keeps .wb for Qh=1536 wo_b p.part [15.0 MiB] and fused [wq_a; wkv] [10.5 MiB] so downstream L2 reads hit,
// while streaming TOA wq_b [16..192 MiB] & wo_b Q>=2056 [20..30 MiB] past 24 MB L2!).
inline size_t epilogue_cs_threshold_bytes() {
  static const size_t thresh = []() -> size_t {
    if (const char* v = std::getenv("PEARL_EPILOGUE_CS_MB")) {
      int mb = std::atoi(v);
      return (mb > 0) ? (size_t(mb) * 1024ull * 1024ull) : 0ull;
    }
    return 16ull * 1024ull * 1024ull;
  }();
  return thresh;
}

inline bool tail_bm64_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_TAIL_BM64")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline bool swizzle_alongm_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_SWIZZLE_ALONGM")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

inline bool tma_evict_b_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_TMA_EVICT_B")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

inline bool sum4_prefetch_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_SUM4_PREFETCH")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline int idle_group_n() {
  static const int g = []() -> int {
    if (const char* v = std::getenv("PEARL_IDLE_GROUP_N")) {
      int x = std::atoi(v);
      if (x == 2 || x == 4 || x == 8 || x == 16) return x;
    }
    return 4;
  }();
  return g;
}

inline int tma_l2_256_mode() {
  static const int mode = []() -> int {
    if (const char* v = std::getenv("PEARL_TMA_L2_256")) {
      return std::atoi(v);
    }
    return 0;  // 0=off on infer TMA (fastest in i1 sweep -53 ms & i5 thermally-fair probe!), 1=A'+hot B', 2=A' only
  }();
  return mode;
}

// Lock-free thread_local 2-way set-associative TMA 2D U8 SWIZZLE_64B descriptor cache
// with selective L2 promotion (force_256=true for idle WS 128x256, infer respects PEARL_TMA_L2_256).
inline bool get_tmap_2d_u8_sw64_l2_256(const void* ptr, int rows, int cols,
                                       uint32_t box_k, uint32_t box_rows,
                                       CUtensorMap& out,
                                       bool promote_256 = true,
                                       bool force_256 = false) {
  if (ptr == nullptr || rows <= 0 || cols <= 0) return false;
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
  if (box_k != 64u || box_rows == 0u || box_rows > 256u) return false;
  if (cols < 64 || (cols & 63) != 0) return false;
  const uint8_t prom_flag = (force_256 || promote_256) ? 1u : 0u;

  struct Slot {
    const void* ptr;
    int rows;
    int cols;
    uint32_t box_k;
    uint32_t box_rows;
    uint8_t prom_flag;
    CUtensorMap tm;
  };
  struct Set {
    Slot ways[2];
    uint8_t valid_mask;
    uint8_t rr;
  };
  static constexpr size_t kNumSets = 512;
  thread_local Set cache[kNumSets] = {};

  size_t h = reinterpret_cast<uintptr_t>(ptr) >> 4;
  h ^= static_cast<size_t>(rows) * 0x9E3779B97F4A7C15ull;
  h ^= (static_cast<size_t>(cols) << 17) ^ (static_cast<size_t>(box_k) << 3);
  h ^= static_cast<size_t>(box_rows) * 2654435761u;
  h ^= static_cast<size_t>(prom_flag) * 0x517CC1B727220A95ull;
  h ^= (h >> 16);
  Set& set = cache[h & (kNumSets - 1)];

  for (int w = 0; w < 2; ++w) {
    if ((set.valid_mask & (1u << w)) &&
        set.ways[w].ptr == ptr && set.ways[w].rows == rows && set.ways[w].cols == cols &&
        set.ways[w].box_k == box_k && set.ways[w].box_rows == box_rows &&
        set.ways[w].prom_flag == prom_flag) {
      out = set.ways[w].tm;
      return true;
    }
  }

  tma::EncodeTiledFn encode_fn = tma::resolve_encode_tiled_fn();
  if (!encode_fn) return false;

  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(cols)};
  const cuuint32_t bdim[2] = {static_cast<cuuint32_t>(box_k), static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t estrides[2] = {1u, 1u};

  CUtensorMap tm{};
  CUresult rc = encode_fn(
      &tm,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      2u,
      const_cast<void*>(ptr),
      gdim,
      gstride,
      bdim,
      estrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_64B,
      prom_flag ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;

  int dst_w = (set.valid_mask == 0u) ? 0 : ((set.valid_mask == 1u) ? 1 : int(set.rr & 1u));
  if (set.valid_mask == 3u) set.rr ^= 1u;
  set.ways[dst_w] = Slot{ptr, rows, cols, box_k, box_rows, prom_flag, tm};
  set.valid_mask |= uint8_t(1u << dst_w);
  out = tm;
  return true;
}

inline bool dec_bn32_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_DEC_BN32")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

// Runtime toggle for Warp-Specialized Persistent TMA + Async BLAKE3 SM121 GEMM kernels:
// - `PEARL_WS_MINE` (default ON = 1 in v0.8.0): enables `k_pearl_mine_ws_tma` for V4 idle mining
//   (+8.5% to +9.7% faster GEMM+Lottery, up to 198.5 TF/s / 634 TF/s 4x E2E).
// - `PEARL_WS_GEMM` (default OFF = 0 in v0.8.0): opt-in `k_pearl_infer_ws_tma` for V4 inference
//   (2-CTA/SM `k_pearl_infer_2x2_tma` remains faster on Q=2056/3072 prefill shapes).
inline bool ws_gemm_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_WS_GEMM")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

inline bool ws_mine_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_WS_MINE")) {
      return std::atoi(v) != 0;
    }
    if (const char* v = std::getenv("PEARL_WS_GEMM")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline bool ws_mine_n256_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_WS_MINE_N256")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

inline bool ws_gemm_n256_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_WS_GEMM_N256")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

inline bool resolve_ws_gemm_n256(int mode) {
  return (mode < 0) ? ws_gemm_n256_enabled() : (mode != 0);
}

inline int gemm_sm_count() {
  static const int sms = []() -> int {
    int dev = 0;
    int count = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      int attr = 0;
      if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
        count = attr;
      }
    }
    return count;
  }();
  return sms;
}

// Blackwell sm_121a / Hopper sm_90a warp-specialization PTX primitives.
// CRITICAL HARDWARE INVARIANT: Total CTA registers after setmaxnreg reallocation MUST be
// <= 64512 (never 65536, or setmaxnreg.inc spin-waits forever!).
template <uint32_t REGS>
__device__ __forceinline__ void warpgroup_reg_alloc() {
  static_assert((REGS >= 24u) && (REGS <= 256u) && ((REGS & 7u) == 0u),
                "setmaxnreg.inc requires multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REGS));
#endif
}

template <uint32_t REGS>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
  static_assert((REGS >= 24u) && (REGS <= 256u) && ((REGS & 7u) == 0u),
                "setmaxnreg.dec requires multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REGS));
#endif
}

__device__ __forceinline__ void ws_mbarrier_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t addr = smem_u32(bar);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(addr) : "memory");
#else
  (void)bar;
#endif
}

// Named hardware barrier (ID=1) synchronizing ONLY the MMA consumer group (128 or 256 threads).
template <int NTHREADS>
__device__ __forceinline__ void bar_sync_mma() {
  asm volatile("bar.sync 1, %0;\n" ::"n"(NTHREADS) : "memory");
}

[[maybe_unused]] __device__ __forceinline__ void bar_sync_mma_256() {
  bar_sync_mma<256>();
}

template <typename... KArgs, typename... Args>
inline void launch_pdl_gemm(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st,
                            Args... args) {
  if (gemm_pdl_enabled()) {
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

// 2x-rate Blackwell FP8 MMA with unit ue8m0 scales (0x7f = 1.0): bit-exact with zk-pow Device::B200!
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

// 2x-rate Blackwell block-scaled FP8 MMA with hardware ue8m0 byte_id selector (BID in {0, 1}, tid_sel = 0):
// Used for post-lottery MXFP8 rank-64 peel (4x fewer peel TC cycles & 2x less peel SMEM/DRAM vs BF16!).
//   - sfa: uint32_t packed [ue_k0 | (ue_k1 << 8)] for A row (r_base + g + 8 * (lane & 1))
//   - sfb: uint32_t packed [ue_k0 | (ue_k1 << 8)] for B col (c_base + g)
template <uint16_t BID>
__device__ __forceinline__ void mma_m16n8k32_mxf8_scaled(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},{%14},{%15,%16},{%17},{%15,%16};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3),
        "r"(sfa), "h"(BID), "h"((uint16_t)0), "r"(sfb));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// 2x-rate INT8 MMA (m16n8k32, s32 = s8 * s8 + 0) for Tiled INT8 Rank-64 Peel (4x fewer TC cycles & 2x less DRAM!).
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}

__device__ __forceinline__ uint32_t fold_word(uint32_t folded, uint32_t word) {
  return rotr32(folded * kFoldMul + word, 19u);
}

__device__ __forceinline__ void quad_transpose(
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int q,
    uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3) {
  bool hi = (q & 2) != 0;
  bool lo = (q & 1) != 0;
  uint32_t t0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x0 : x2, 2);
  uint32_t t1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? x1 : x3, 2);
  uint32_t z00 = hi ? t0 : x0;
  uint32_t z01 = hi ? t1 : x1;
  uint32_t z10 = hi ? x2 : t0;
  uint32_t z11 = hi ? x3 : t1;
  uint32_t u0 = __shfl_xor_sync(0xFFFFFFFFu, lo ? z00 : z01, 1);
  uint32_t u1 = __shfl_xor_sync(0xFFFFFFFFu, lo ? z10 : z11, 1);
  y0 = lo ? u0 : z00;
  y1 = lo ? z01 : u0;
  y2 = lo ? u1 : z10;
  y3 = lo ? z11 : u1;
}

__device__ __forceinline__ void quad_transpose_3shfl(
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int q,
    uint32_t& y0, uint32_t& y1, uint32_t& y2, uint32_t& y3) {
  // Minimum-SHFL 4x4 in-quad transpose: 3 independent parallel SHFL.BFLY(1,2,3) (1 MIO latency!)
  // Lane q receives x_q from lanes {0,1,2,3} into {y0,y1,y2,y3}.
  const bool hi = (q & 2) != 0;
  const bool lo = (q & 1) != 0;
  uint32_t a0 = hi ? x2 : x0;
  uint32_t a1 = hi ? x3 : x1;
  uint32_t a2 = hi ? x0 : x2;
  uint32_t a3 = hi ? x1 : x3;
  uint32_t s0 = lo ? a1 : a0;  // x_q (stays local!)
  uint32_t s1 = lo ? a0 : a1;  // x_{q^1}
  uint32_t s2 = lo ? a3 : a2;  // x_{q^2}
  uint32_t s3 = lo ? a2 : a3;  // x_{q^3}
  uint32_t r1 = __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
  uint32_t r2 = __shfl_xor_sync(0xFFFFFFFFu, s2, 2);
  uint32_t r3 = __shfl_xor_sync(0xFFFFFFFFu, s3, 3);
  uint32_t b0 = lo ? r1 : s0;
  uint32_t b1 = lo ? s0 : r1;
  uint32_t b2 = lo ? r3 : r2;
  uint32_t b3 = lo ? r2 : r3;
  y0 = hi ? b2 : b0;
  y1 = hi ? b3 : b1;
  y2 = hi ? b0 : b2;
  y3 = hi ? b1 : b3;
}

__device__ __forceinline__ void fold_lottery_2x2_step(
    const float acc_mi[8][4], int k_step, int q, uint32_t& folded) {
  uint32_t y0[4], y1[4];
  quad_transpose_3shfl(
      __float_as_uint(acc_mi[0 + k_step][0]), __float_as_uint(acc_mi[4 + k_step][0]),
      __float_as_uint(acc_mi[0 + k_step][2]), __float_as_uint(acc_mi[4 + k_step][2]),
      q, y0[0], y0[1], y0[2], y0[3]);
  quad_transpose_3shfl(
      __float_as_uint(acc_mi[0 + k_step][1]), __float_as_uint(acc_mi[4 + k_step][1]),
      __float_as_uint(acc_mi[0 + k_step][3]), __float_as_uint(acc_mi[4 + k_step][3]),
      q, y1[0], y1[1], y1[2], y1[3]);
#pragma unroll
  for (int ql = 0; ql < 4; ++ql) {
    folded = fold_word(folded, y0[ql]);
    folded = fold_word(folded, y1[ql]);
  }
}

__device__ __forceinline__ void fold_lottery_2x2_mi(
    const float acc_mi[8][4], uint32_t* sMsg,
    int mi, int wm, int warp_n, int g, int q) {
  const int rh = q >> 1;
  const int hw = q & 1;
  const int base_row = wm + rh * 8 + g;
  const int r_in_lt = base_row & 3;
  const int word_idx = r_in_lt * 4 + warp_n * 2 + hw;
  uint32_t folded = 0u;
#pragma unroll
  for (int k_step = 0; k_step < 4; ++k_step) {
    fold_lottery_2x2_step(acc_mi, k_step, q, folded);
  }
  const int lt_id = (base_row + mi * 16) >> 2;
  sMsg[lt_id * kSextPad + word_idx] = folded;
}

// Half-round quad-lane BLAKE3 primitives for interleaving 14 half-rounds inside BF16 peel MMAs
// (exact bit-for-bit match with blake3_compress_quad_r12 in pearl_blake3.cuh).
template <int I0, int I1, int I2, int I3, int I4, int I5, int I6, int I7>
__device__ __forceinline__ void b3_quad_half_col(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
    const uint32_t w[16],
    uint32_t m0, uint32_t m1, uint32_t src_m1, uint32_t src_p1, uint32_t rot12) {
  const uint32_t cx = b3_quad_pick(w[I0], w[I2], w[I4], w[I6], m0, m1);
  const uint32_t cy = b3_quad_pick(w[I1], w[I3], w[I5], w[I7], m0, m1);
  const uint32_t t = b3_g_core_dev(a, b, c, d, cx, cy, rot12);
  a = __shfl_sync(0xFFFFFFFFu, a, src_m1, 4);
  c = __shfl_sync(0xFFFFFFFFu, c, src_p1, 4);
  d = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));
}

template <int I8, int I9, int I10, int I11, int I12, int I13, int I14, int I15>
__device__ __forceinline__ void b3_quad_half_diag(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
    const uint32_t w[16],
    uint32_t m0, uint32_t m1, uint32_t src_m1, uint32_t src_p1, uint32_t rot12) {
  const uint32_t dx = b3_quad_pick(w[I14], w[I8], w[I10], w[I12], m0, m1);
  const uint32_t dy = b3_quad_pick(w[I15], w[I9], w[I11], w[I13], m0, m1);
  const uint32_t t = b3_g_core_dev(a, b, c, d, dx, dy, rot12);
  a = __shfl_sync(0xFFFFFFFFu, a, src_p1, 4);
  c = __shfl_sync(0xFFFFFFFFu, c, src_m1, 4);
  d = b3_prmt_rotr8(__shfl_xor_sync(0xFFFFFFFFu, t, 2, 4));
}

template <int STEP>
__device__ __forceinline__ void b3_quad_half_step(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
    const uint32_t w[16],
    uint32_t m0, uint32_t m1, uint32_t src_m1, uint32_t src_p1, uint32_t rot12) {
  if constexpr (STEP == 0)       b3_quad_half_col < 0,  1,  2,  3,  4,  5,  6,  7>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 1)  b3_quad_half_diag< 8,  9, 10, 11, 12, 13, 14, 15>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 2)  b3_quad_half_col < 2,  6,  3, 10,  7,  0,  4, 13>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 3)  b3_quad_half_diag< 1, 11, 12,  5,  9, 14, 15,  8>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 4)  b3_quad_half_col < 3,  4, 10, 12, 13,  2,  7, 14>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 5)  b3_quad_half_diag< 6,  5,  9,  0, 11, 15,  8,  1>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 6)  b3_quad_half_col <10,  7, 12,  9, 14,  3, 13, 15>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 7)  b3_quad_half_diag< 4,  0, 11,  2,  5,  8,  1,  6>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 8)  b3_quad_half_col <12, 13,  9, 11, 15, 10, 14,  8>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 9)  b3_quad_half_diag< 7,  2,  5,  3,  0,  1,  6,  4>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 10) b3_quad_half_col < 9, 14, 11,  5,  8, 12, 15,  1>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 11) b3_quad_half_diag<13,  3,  0, 10,  2,  6,  4,  7>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 12) b3_quad_half_col <11, 15,  5,  0,  1,  9,  8,  6>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
  else if constexpr (STEP == 13) b3_quad_half_diag<14, 10,  2, 12,  3,  4,  7, 13>(a, b, c, d, w, m0, m1, src_m1, src_p1, rot12);
}

template <int KS, int NP, int WARP_M_TILES>
__device__ __forceinline__ void bf16_peel_np_interleaved_db(
    float acc[WARP_M_TILES][8][4],
    const uint32_t pa[WARP_M_TILES][4],
    uint32_t pb_cur[4], uint32_t pb_nxt[4],
    const uint4* sPb, int wn, int lb_n, int lb_r, int lb_k,
    bool b3_active,
    uint32_t& b3_a, uint32_t& b3_b, uint32_t& b3_c, uint32_t& b3_d,
    const uint32_t b3_msg[16],
    uint32_t b3_m0, uint32_t b3_m1, uint32_t b3_src_m1, uint32_t b3_src_p1, uint32_t b3_rot12) {
  if constexpr (NP + 1 < 4) {
    const int pb_rn = wn + (NP + 1) * 16 + lb_n + lb_r;
    const int pb_swn = (KS * 2 + lb_k) ^ (pb_rn & 7);
    ldmatrix_x4(pb_nxt[0], pb_nxt[1], pb_nxt[2], pb_nxt[3], smem_u32(&sPb[pb_rn * 8 + pb_swn]));
  }
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi) {
    mma_m16n8k16_bf16(acc[mi][NP * 2 + 0][0], acc[mi][NP * 2 + 0][1],
                      acc[mi][NP * 2 + 0][2], acc[mi][NP * 2 + 0][3],
                      pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb_cur[0], pb_cur[1],
                      acc[mi][NP * 2 + 0][0], acc[mi][NP * 2 + 0][1],
                      acc[mi][NP * 2 + 0][2], acc[mi][NP * 2 + 0][3]);
    mma_m16n8k16_bf16(acc[mi][NP * 2 + 1][0], acc[mi][NP * 2 + 1][1],
                      acc[mi][NP * 2 + 1][2], acc[mi][NP * 2 + 1][3],
                      pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb_cur[2], pb_cur[3],
                      acc[mi][NP * 2 + 1][0], acc[mi][NP * 2 + 1][1],
                      acc[mi][NP * 2 + 1][2], acc[mi][NP * 2 + 1][3]);
  }
  constexpr int STEP = KS * 4 + NP;
  if constexpr (STEP < 14) {
    if (b3_active) {
      b3_quad_half_step<STEP>(b3_a, b3_b, b3_c, b3_d, b3_msg,
                              b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
    }
  }
  if constexpr (NP + 1 < 4) {
    pb_cur[0] = pb_nxt[0]; pb_cur[1] = pb_nxt[1]; pb_cur[2] = pb_nxt[2]; pb_cur[3] = pb_nxt[3];
  }
}

// Double-buffered pb_cur/pb_nxt BF16 peel interleaved with 32-lane quad BLAKE3 half-rounds:
// Hides ALL 16 sPb ldmatrix SMEM latencies behind MMAs + BLAKE3 INT32 ALU!
template <int KS, int WARP_M_TILES>
__device__ __forceinline__ void bf16_peel_ks_interleaved(
    float acc[WARP_M_TILES][8][4],
    const uint4* sPa, const uint4* sPb,
    int wm, int wn, int la_r, int la_k, int lb_n, int lb_r, int lb_k,
    bool b3_active,
    uint32_t& b3_a, uint32_t& b3_b, uint32_t& b3_c, uint32_t& b3_d,
    const uint32_t b3_msg[16],
    uint32_t b3_m0, uint32_t b3_m1, uint32_t b3_src_m1, uint32_t b3_src_p1, uint32_t b3_rot12) {
  uint32_t pa[WARP_M_TILES][4];
  const int pa_sw = (KS * 2 + la_k) ^ (la_r & 7);
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi) {
    const int pa_r = wm + mi * 16 + la_r;
    ldmatrix_x4(pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], smem_u32(&sPa[pa_r * 8 + pa_sw]));
  }
  uint32_t pb_cur[4], pb_nxt[4];
  {
    const int pb_r0 = wn + lb_n + lb_r;
    const int pb_sw0 = (KS * 2 + lb_k) ^ (pb_r0 & 7);
    ldmatrix_x4(pb_cur[0], pb_cur[1], pb_cur[2], pb_cur[3], smem_u32(&sPb[pb_r0 * 8 + pb_sw0]));
  }
  bf16_peel_np_interleaved_db<KS, 0, WARP_M_TILES>(
      acc, pa, pb_cur, pb_nxt, sPb, wn, lb_n, lb_r, lb_k, b3_active,
      b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
  bf16_peel_np_interleaved_db<KS, 1, WARP_M_TILES>(
      acc, pa, pb_cur, pb_nxt, sPb, wn, lb_n, lb_r, lb_k, b3_active,
      b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
  bf16_peel_np_interleaved_db<KS, 2, WARP_M_TILES>(
      acc, pa, pb_cur, pb_nxt, sPb, wn, lb_n, lb_r, lb_k, b3_active,
      b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
  bf16_peel_np_interleaved_db<KS, 3, WARP_M_TILES>(
      acc, pa, pb_cur, pb_nxt, sPb, wn, lb_n, lb_r, lb_k, b3_active,
      b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
}

// Non-interleaved Tiled INT8 rank-64 peel helper (reads sw64-swizzled sPa/sPb + SMEM float2 scales;
// zero BLAKE3 live registers -> 0 spills on BM=128 and double-buffered pb_cur/pb_nxt!).
__device__ __forceinline__ float lds_f32(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr));
  return v;
}

template <int KS, int WARP_M_TILES>
__device__ __forceinline__ void apply_peel_int8_ks(
    float acc[WARP_M_TILES][8][4],
    uint32_t spa_ks, uint32_t spb_ks,
    uint32_t sPaSc_u32, uint32_t sPbSc_u32,
    int wm, int wn, int g, int q) {
  constexpr uint32_t SC_OFF = (KS == 0) ? 0u : 4u;
  const uint32_t sb_base = sPbSc_u32 + uint32_t(wn + 2 * q) * 8u + SC_OFF;
  const uint32_t sa_base = sPaSc_u32 + uint32_t(wm + g) * 8u + SC_OFF;

  uint32_t pa[WARP_M_TILES][4];
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi) {
    ldmatrix_x4(pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], spa_ks + uint32_t(mi * 1024));
  }
  uint32_t pb[4];
#pragma unroll
  for (int np = 0; np < 4; ++np) {
    ldmatrix_x4(pb[0], pb[1], pb[2], pb[3], spb_ks + uint32_t(np * 1024));
    const uint32_t sb_a = sb_base + uint32_t(np * 16) * 8u;
    const float sb0_a = lds_f32(sb_a);
    const float sb1_a = lds_f32(sb_a + 8u);
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      const float sa0 = lds_f32(sa_base + uint32_t(mi * 16) * 8u);
      const float sa1 = lds_f32(sa_base + uint32_t(mi * 16 + 8) * 8u);
      int32_t d0, d1, d2, d3;
      mma_m16n8k32_s8(d0, d1, d2, d3, pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb[0], pb[1]);
      acc[mi][np * 2 + 0][0] = __fmaf_rn(float(d0), sa0 * sb0_a, acc[mi][np * 2 + 0][0]);
      acc[mi][np * 2 + 0][1] = __fmaf_rn(float(d1), sa0 * sb1_a, acc[mi][np * 2 + 0][1]);
      acc[mi][np * 2 + 0][2] = __fmaf_rn(float(d2), sa1 * sb0_a, acc[mi][np * 2 + 0][2]);
      acc[mi][np * 2 + 0][3] = __fmaf_rn(float(d3), sa1 * sb1_a, acc[mi][np * 2 + 0][3]);
    }
    const float sb0_b = lds_f32(sb_a + 64u);
    const float sb1_b = lds_f32(sb_a + 72u);
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      const float sa0 = lds_f32(sa_base + uint32_t(mi * 16) * 8u);
      const float sa1 = lds_f32(sa_base + uint32_t(mi * 16 + 8) * 8u);
      int32_t d0, d1, d2, d3;
      mma_m16n8k32_s8(d0, d1, d2, d3, pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb[2], pb[3]);
      acc[mi][np * 2 + 1][0] = __fmaf_rn(float(d0), sa0 * sb0_b, acc[mi][np * 2 + 1][0]);
      acc[mi][np * 2 + 1][1] = __fmaf_rn(float(d1), sa0 * sb1_b, acc[mi][np * 2 + 1][1]);
      acc[mi][np * 2 + 1][2] = __fmaf_rn(float(d2), sa1 * sb0_b, acc[mi][np * 2 + 1][2]);
      acc[mi][np * 2 + 1][3] = __fmaf_rn(float(d3), sa1 * sb1_b, acc[mi][np * 2 + 1][3]);
    }
  }
}

// Parallel 4-lane-per-quad lottery fold for 2x2-warp (WARP_M_TILES*16 x 64) accumulator:
// Lane q = (rh << 1) | hw computes word (rh, hw) in parallel across all 4 lanes ->
// 4x fewer fold_word ops, 6.7x fewer SHFLs, zero q==0 divergence, 100% bit-exact with zk-pow!
template <int WARP_M_TILES>
__device__ __forceinline__ void fold_lottery_2x2_parallel(
    const float acc[WARP_M_TILES][8][4], uint32_t* sMsg,
    int wm, int warp_n, int g, int q) {
  const int rh = q >> 1;
  const int hw = q & 1;
  const int base_row = wm + rh * 8 + g;
  const int r_in_lt = base_row & 3;
  const int word_idx = r_in_lt * 4 + warp_n * 2 + hw;
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi) {
    uint32_t folded = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      fold_lottery_2x2_step(acc[mi], k, q, folded);
    }
    int lt_id = (base_row + mi * 16) >> 2;
    sMsg[lt_id * kSextPad + word_idx] = folded;
  }
}

// Overlap rank-64 peel + inv_alpha async copies directly into disjoint SMEM [sMsg_bytes ..]
template <int BM>
__device__ __forceinline__ void issue_peel_cp_async(
    uint8_t* peel_smem_base,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    int row_cta, int col_cta, int m, int n, int tid) {
  uint4* sPa = reinterpret_cast<uint4*>(peel_smem_base);
  uint4* sPb = reinterpret_cast<uint4*>(peel_smem_base + BM * 128);
  float* sInvA = reinterpret_cast<float*>(peel_smem_base + BM * 128 + 16384);
  float* sInvB = reinterpret_cast<float*>(peel_smem_base + BM * 128 + 16384 + BM * 4);

  const int p_r0 = tid >> 3;        // 0..15
  const int p_c8 = tid & 7;         // 0..7
  const int p_sw = p_c8 ^ (p_r0 & 7);
  uint4* dst_pa = &sPa[p_r0 * 8 + p_sw];
  uint4* dst_pb = &sPb[p_r0 * 8 + p_sw];
  const __nv_bfloat16* src_pa = A_peel + (size_t)(row_cta + p_r0) * 64ull + p_c8 * 8;
  const __nv_bfloat16* src_pb = B_peel + (size_t)(col_cta + p_r0) * 64ull + p_c8 * 8;

  constexpr int PA_ITERS = BM / 16;  // 4 (BM=64) or 8 (BM=128)
#pragma unroll
  for (int it = 0; it < PA_ITERS; ++it) {
    int ga = row_cta + p_r0 + it * 16;
    cp_async16(smem_u32(dst_pa + it * 128), src_pa + (size_t)it * 1024ull, ga < m);
  }
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    int gb = col_cta + p_r0 + it * 16;
    cp_async16(smem_u32(dst_pb + it * 128), src_pb + (size_t)it * 1024ull, gb < n);
  }
  if (tid < BM) {
    int ga = row_cta + tid;
    cp_async4_ca(smem_u32(&sInvA[tid]), inv_alpha_a + ga, ga < m);
  }
  {
    int gb = col_cta + tid;
    cp_async4_ca(smem_u32(&sInvB[tid]), inv_alpha_b + gb, gb < n);
  }
  cp_async_commit();
}

// MXFP8 rank-64 peel + inv_alpha async copy into disjoint SMEM [SMSG_BYTES ..]:
//   - sPa_fp8: [BM, 64] E4M3 (4 KB or 8 KB) using sw64 (half the bytes of BF16 peel!)
//   - sPb_fp8: [128, 64] E4M3 (8 KB) using sw64
//   - sInvA/sInvB stay at peel_smem_base + BM*128 + 16384 so sOut in store_bf162_epilogue never overlaps!
template <int BM>
__device__ __forceinline__ void issue_peel_mxfp8_cp_async(
    uint8_t* peel_smem_base,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    int row_cta, int col_cta, int m, int n, int tid) {
  static_assert(BM == 64 || BM == 128, "issue_peel_mxfp8_cp_async requires BM=64 or BM=128");
  uint8_t* sPa = peel_smem_base;
  uint8_t* sPb = peel_smem_base + BM * 64;
  float* sInvA = reinterpret_cast<float*>(peel_smem_base + BM * 128 + 16384);
  float* sInvB = reinterpret_cast<float*>(peel_smem_base + BM * 128 + 16384 + BM * 4);

  const uint8_t* ap_fp8 = reinterpret_cast<const uint8_t*>(A_peel);
  const uint8_t* bp_fp8 = reinterpret_cast<const uint8_t*>(B_peel);

  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };
  const int cp_r0 = tid >> 2;   // 0..31
  const int cp_c16 = tid & 3;   // 0..3
  const int c_off = cp_c16 << 4;

  constexpr int PA_ITERS = BM / 32;  // 2 (BM=64) or 4 (BM=128)
#pragma unroll
  for (int it = 0; it < PA_ITERS; ++it) {
    const int r_l = cp_r0 + it * 32;
    const int ga = row_cta + r_l;
    cp_async16(smem_u32(sPa + sw64(r_l, cp_c16)), ap_fp8 + (size_t)ga * 64ull + c_off, ga < m);
  }
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r_l = cp_r0 + it * 32;
    const int gb = col_cta + r_l;
    cp_async16(smem_u32(sPb + sw64(r_l, cp_c16)), bp_fp8 + (size_t)gb * 64ull + c_off, gb < n);
  }
  if (tid < BM) {
    const int ga = row_cta + tid;
    cp_async4_ca(smem_u32(&sInvA[tid]), inv_alpha_a + ga, ga < m);
  }
  {
    const int gb = col_cta + tid;
    cp_async4_ca(smem_u32(&sInvB[tid]), inv_alpha_b + gb, gb < n);
  }
  cp_async_commit();
}

// Tiled INT8 rank-64 peel + float2 scales + inv_alpha async copy into disjoint SMEM [SMSG_BYTES ..]:
//   - sPa_i8: [BM, 64] int8 (4 KB or 8 KB) using sw64 (half the bytes of BF16 peel!)
//   - sPb_i8: [128, 64] int8 (8 KB) using sw64
//   - sPaSc:  [BM] float2 (512 B or 1 KB) at peel_base + BM*64 + 8192
//   - sPbSc:  [128] float2 (1 KB) at peel_base + BM*64 + 8192 + BM*8
//   - sInvA/sInvB stay at peel_base + BM*128 + 16384 so sOut in store_bf162_epilogue never overlaps!
template <int BM>
__device__ __forceinline__ void issue_peel_int8_cp_async(
    uint8_t* peel_smem_base,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    int row_cta, int col_cta, int m, int n, int tid) {
  static_assert(BM == 64 || BM == 128, "issue_peel_int8_cp_async requires BM=64 or BM=128");
  static_assert(BM * 64 + 8192 + BM * 8 + 1024 <= BM * 128 + 16384, "sPaSc/sPbSc must stay below sInvA");
  uint8_t* sPa = peel_smem_base;
  uint8_t* sPb = peel_smem_base + BM * 64;
  float2* sPaSc = reinterpret_cast<float2*>(peel_smem_base + BM * 64 + 8192);
  float2* sPbSc = reinterpret_cast<float2*>(peel_smem_base + BM * 64 + 8192 + BM * 8);
  float* sInvA = reinterpret_cast<float*>(peel_smem_base + BM * 128 + 16384);
  float* sInvB = reinterpret_cast<float*>(peel_smem_base + BM * 128 + 16384 + BM * 4);

  const uint8_t* ap_i8 = reinterpret_cast<const uint8_t*>(A_peel);
  const uint8_t* bp_i8 = reinterpret_cast<const uint8_t*>(B_peel);
  const float2* ap_sc = reinterpret_cast<const float2*>(ap_i8 + peel_i8_scale_offset(m));
  const float2* bp_sc = reinterpret_cast<const float2*>(bp_i8 + peel_i8_scale_offset(n));

  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };
  const int cp_r0 = tid >> 2;   // 0..31
  const int cp_c16 = tid & 3;   // 0..3
  const int c_off = cp_c16 << 4;

  constexpr int PA_ITERS = BM / 32;  // 2 (BM=64) or 4 (BM=128)
#pragma unroll
  for (int it = 0; it < PA_ITERS; ++it) {
    const int r_l = cp_r0 + it * 32;
    const int ga = row_cta + r_l;
    cp_async16(smem_u32(sPa + sw64(r_l, cp_c16)), ap_i8 + (size_t)ga * 64ull + c_off, ga < m);
  }
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r_l = cp_r0 + it * 32;
    const int gb = col_cta + r_l;
    cp_async16(smem_u32(sPb + sw64(r_l, cp_c16)), bp_i8 + (size_t)gb * 64ull + c_off, gb < n);
  }
  if (tid < BM) {
    const int ga = row_cta + tid;
    cp_async8_ca(smem_u32(&sPaSc[tid]), ap_sc + ga, ga < m);
    cp_async4_ca(smem_u32(&sInvA[tid]), inv_alpha_a + ga, ga < m);
  }
  {
    const int gb = col_cta + tid;
    cp_async8_ca(smem_u32(&sPbSc[tid]), bp_sc + gb, gb < n);
    cp_async4_ca(smem_u32(&sInvB[tid]), inv_alpha_b + gb, gb < n);
  }
  cp_async_commit();
}

// Non-interleaved Tiled INT8 rank-64 peel helper (for non-TMA k_pearl_infer_2x2 fallback).
template <int WARP_M_TILES>
__device__ __forceinline__ void apply_peel_int8_mma(
    float acc[WARP_M_TILES][8][4],
    const uint8_t* peel_base,
    int wm, int wn, int lane) {
  constexpr int BM = WARP_M_TILES * 32;
  const uint8_t* sPa = peel_base;
  const uint8_t* sPb = peel_base + BM * 64;
  const float2* sPaSc = reinterpret_cast<const float2*>(peel_base + BM * 64 + 8192);
  const float2* sPbSc = reinterpret_cast<const float2*>(peel_base + BM * 64 + 8192 + BM * 8);
  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };
  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;
  const int g = lane >> 2;
  const int q = lane & 3;
  const uint32_t spa_0 = smem_u32(sPa) + uint32_t(sw64(wm + la_r, la_k));
  const uint32_t spb_0 = smem_u32(sPb) + uint32_t(sw64(wn + lb_n + lb_r, lb_k));
  const uint32_t sPaSc_u32 = smem_u32(sPaSc);
  const uint32_t sPbSc_u32 = smem_u32(sPbSc);
  apply_peel_int8_ks<0, WARP_M_TILES>(acc, spa_0, spb_0, sPaSc_u32, sPbSc_u32, wm, wn, g, q);
  apply_peel_int8_ks<1, WARP_M_TILES>(acc, spa_0 ^ 32u, spb_0 ^ 32u, sPaSc_u32, sPbSc_u32, wm, wn, g, q);
}

// MXFP8 rank-64 peel MMA for 2x2-warp kernels (reads sw64-swizzled sPa/sPb + L1-cached uint16 ue8m0 scales).
template <int WARP_M_TILES>
__device__ __forceinline__ void apply_peel_mxfp8_mma(
    float acc[WARP_M_TILES][8][4],
    const uint8_t* sPa, const uint8_t* sPb,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    int row_cta, int col_cta, int m, int n, int wm, int wn, int lane) {
  const uint16_t* ap_ue =
      reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(A_peel) + peel_ue_offset(m));
  const uint16_t* bp_ue =
      reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(B_peel) + peel_ue_offset(n));

  const int g = lane >> 2;
  uint32_t sfa[WARP_M_TILES];
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi) {
    const int ra = row_cta + wm + mi * 16 + g + 8 * (lane & 1);
    sfa[mi] = (ra < m) ? uint32_t(__ldg(ap_ue + ra)) : 0x7F7Fu;
  }
  uint32_t sfb[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int rb = col_cta + wn + ni * 8 + g;
    sfb[ni] = (rb < n) ? uint32_t(__ldg(bp_ue + rb)) : 0x7F7Fu;
  }

  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };
  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  const uint32_t spa_0 = smem_u32(sPa) + uint32_t(sw64(wm + la_r, la_k));
  const uint32_t spb_0 = smem_u32(sPb) + uint32_t(sw64(wn + lb_n + lb_r, lb_k));
  const uint32_t spa_1 = spa_0 ^ 32u;
  const uint32_t spb_1 = spb_0 ^ 32u;

  // k_sub = 0 (cols 0..31, BID = 0)
  {
    uint32_t pa[WARP_M_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      ldmatrix_x4(pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], spa_0 + mi * 1024u);
    }
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t pb0, pb1, pb2, pb3;
      ldmatrix_x4(pb0, pb1, pb2, pb3, spb_0 + np * 1024u);
#pragma unroll
      for (int mi = 0; mi < WARP_M_TILES; ++mi) {
        mma_m16n8k32_mxf8_scaled<0>(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                    acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                    pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb0, pb1,
                                    acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                    acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                    sfa[mi], sfb[np * 2 + 0]);
        mma_m16n8k32_mxf8_scaled<0>(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                    acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                    pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb2, pb3,
                                    acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                    acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                    sfa[mi], sfb[np * 2 + 1]);
      }
    }
  }
  // k_sub = 1 (cols 32..63, BID = 1)
  {
    uint32_t pa[WARP_M_TILES][4];
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      ldmatrix_x4(pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], spa_1 + mi * 1024u);
    }
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      uint32_t pb0, pb1, pb2, pb3;
      ldmatrix_x4(pb0, pb1, pb2, pb3, spb_1 + np * 1024u);
#pragma unroll
      for (int mi = 0; mi < WARP_M_TILES; ++mi) {
        mma_m16n8k32_mxf8_scaled<1>(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                    acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                    pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb0, pb1,
                                    acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                    acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                    sfa[mi], sfb[np * 2 + 0]);
        mma_m16n8k32_mxf8_scaled<1>(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                    acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                    pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb2, pb3,
                                    acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                    acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                    sfa[mi], sfb[np * 2 + 1]);
      }
    }
  }
}

// SMEM-staged 128-bit (uint4 / STG.E.128) coalesced BF162 + DO_SUM4 + streaming .cs + split2/split4 epilogue:
//   - Reuses dead sMsg/sPa/sPb SMEM [0 .. BM*272-1] with padded row stride 136 bf16 (68 u32 = 17 uint4 = 272 B):
//       * BM=64:  17,408 B <= 25,600 B (sInvA offset) -> strictly disjoint from sInvA/sInvB!
//       * BM=128: 34,816 B <= 34,816 B (sInvA offset) -> strictly disjoint from sInvA/sInvB!
//       * Zero SMEM bank conflicts on both STS.32 (Phase 1) and LDS.128 (Phase 2)!
//   - Phase 2 flushes 256 contiguous bytes (2 full 128B cache lines) per half-warp via STG.E.128 (or
//     st.global.cs.v4.u32 when USE_CS_STORE && !DO_SUM4 to avoid polluting GB10's 24 MB L2 on large outputs!),
//     and turns DO_SUM4 into 100%-coalesced 2-row-pipelined LDG.E.128.EF + STG.E.128 after acc[] are dead!
//   - SPLIT_MODE: 0 = single output (d_out4.p[0]), 1 = split2 at split_n = split_param,
//                 2 = split4 at split_stride = split_param (e.g. 8192) into d_out4.p[col_cta / split_param]
//                 with row stride out_ld_per_slice (100% CTA-uniform, zero warp divergence!).
// SUM_PARTS: 0 = none, 1 = sum2 (add sum3_part[0]), 3 = sum4 (add sum3_part[0..2]).
template <int WARP_M_TILES, int SUM_PARTS, bool USE_CS_STORE = false, int SPLIT_MODE = 0>
__device__ __forceinline__ void store_bf162_epilogue(
    const float acc[WARP_M_TILES][8][4],
    uint8_t* smem_out,
    const float* sInvA, const float* sInvB,
    InferOut4 d_out4, int split_param, int out_ld_per_slice,
    const __nv_bfloat16* __restrict__ sum3_part, size_t sum3_slot,
    int m, int n, int row_cta, int col_cta, int wm, int wn, int g, int t, int tid) {
  static_assert(SUM_PARTS == 0 || SUM_PARTS == 1 || SUM_PARTS == 3, "SUM_PARTS must be 0, 1, or 3");
  constexpr int BM = WARP_M_TILES * 32;
  constexpr int NUM_LT = BM / 4;
  constexpr int SMSG_BYTES = NUM_LT * kSextPad * 4;
  constexpr int ROW_STRIDE_U32 = 68;   // 136 bf16 = 272 B (68 % 32 == 4 -> 0 bank conflicts on STS.32 & LDS.128)
  constexpr int ROW_STRIDE_U4 = 17;    // 272 / 16
  constexpr int FLUSH_ITERS = BM / 8;  // 8 (BM=64) or 16 (BM=128)
  static_assert(BM == 64 || BM == 128, "store_bf162_epilogue requires BM=64 or BM=128");
  static_assert(FLUSH_ITERS % 2 == 0, "FLUSH_ITERS must be even for 2-row sum pipelining");
  static_assert(BM * ROW_STRIDE_U32 * 4 <= SMSG_BYTES + BM * 128 + 16384,
                "sOut must stay strictly below sInvA/sInvB");
  static_assert(SPLIT_MODE >= 0 && SPLIT_MODE <= 2, "SPLIT_MODE must be 0, 1, or 2");

  // Ensure all 4 warps finished peel ldmatrix from sPa/sPb before reusing [0 .. BM*272-1] as sOut.
  __syncthreads();

  // Phase 1: Unscale + round to BF162 + stage into bank-conflict-free SMEM sOut (zero branches).
  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(smem_out);
  const int col_u32_base = (wn >> 1) + t;
  const int cl_base = wn + 2 * t;
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi) {
    const int r0_l = wm + mi * 16 + g;
    const int r1_l = r0_l + 8;
    const float ia0 = sInvA[r0_l];
    const float ia1 = sInvA[r1_l];
    uint32_t* dst0 = sOut_u32 + r0_l * ROW_STRIDE_U32 + col_u32_base;
    uint32_t* dst1 = dst0 + 8 * ROW_STRIDE_U32;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int cl = cl_base + nb * 8;
      const float2 ib = *reinterpret_cast<const float2*>(sInvB + cl);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[mi][nb][0] * ia0 * ib.x, acc[mi][nb][1] * ia0 * ib.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[mi][nb][2] * ia1 * ib.x, acc[mi][nb][3] * ia1 * ib.y);
      dst0[nb * 4] = *reinterpret_cast<const uint32_t*>(&b0);
      dst1[nb * 4] = *reinterpret_cast<const uint32_t*>(&b1);
    }
  }
  __syncthreads();

  // CTA-uniform output routing (SPLIT_MODE 0=single, 1=split2, 2=split4; zero warp divergence!).
  __nv_bfloat16* dst_ptr = d_out4.p[0];
  int ld_out = n;
  int slice_n = n;
  int col_dst = col_cta;
  if constexpr (SPLIT_MODE == 1) {
    if (d_out4.p[1] != nullptr && split_param > 0 && split_param < n) {
      if (col_cta < split_param) {
        ld_out = split_param;
        slice_n = split_param;
      } else {
        dst_ptr = d_out4.p[1];
        ld_out = n - split_param;
        slice_n = n - split_param;
        col_dst = col_cta - split_param;
      }
    }
  } else if constexpr (SPLIT_MODE == 2) {
    // Zero-division 3-compare + constant-indexed branchless ternary (keeps d_out4 in c[0x0], zero .local spills!)
    const int s1 = split_param;
    const int s2 = s1 + s1;
    const int s3 = s2 + s1;
    const int slice = (col_cta >= s3) ? 3 : ((col_cta >= s2) ? 2 : ((col_cta >= s1) ? 1 : 0));
    col_dst = col_cta - ((slice == 3) ? s3 : ((slice == 2) ? s2 : ((slice == 1) ? s1 : 0)));
    dst_ptr = (slice == 0) ? d_out4.p[0]
            : (slice == 1) ? d_out4.p[1]
            : (slice == 2) ? d_out4.p[2]
                           : d_out4.p[3];
    slice_n = split_param;
    ld_out = (out_ld_per_slice > 0) ? out_ld_per_slice : split_param;
  }

  // Phase 2: Coalesced 128-bit uint4 (STG.E.128 / STG.E.128.CS) global flush from sOut.
  bool u4_ok = (col_dst + 128 <= slice_n) && (col_dst + 128 <= ld_out) && (col_cta + 128 <= n) &&
               ((ld_out & 7) == 0) && ((col_dst & 7) == 0) &&
               ((reinterpret_cast<unsigned long long>(dst_ptr) & 15ull) == 0ull);
  if constexpr (SUM_PARTS > 0) {
    u4_ok = u4_ok && ((n & 7) == 0) &&
            (SUM_PARTS == 1 || ((sum3_slot & 7ull) == 0ull)) &&
            ((reinterpret_cast<unsigned long long>(sum3_part) & 15ull) == 0ull);
  }

  if (u4_ok) {
    const int c16 = tid & 15;    // 0..15 -> 16 uint4s = 256 B = 2 full 128B cache lines per row
    const int r_tid = tid >> 4;  // 0..7  -> 8 rows/iter across 128 threads (2 rows/warp)
    const uint4* src_base = reinterpret_cast<const uint4*>(smem_out) + r_tid * ROW_STRIDE_U4 + c16;
    __nv_bfloat16* dst_base = dst_ptr + (size_t)(row_cta + r_tid) * (size_t)ld_out + (size_t)(col_dst + c16 * 8);
    const size_t dst_step = (size_t)8 * (size_t)ld_out;

    if (row_cta + BM <= m) {
      if constexpr (SUM_PARTS == 3) {
        const __nv_bfloat16* s3_base = sum3_part + (size_t)(row_cta + r_tid) * (size_t)n + (size_t)(col_cta + c16 * 8);
        const size_t s3_step = (size_t)8 * (size_t)n;
#pragma unroll
        for (int it = 0; it < FLUSH_ITERS; it += 2) {
          const __nv_bfloat16* sp0 = s3_base + (size_t)it * s3_step;
          const __nv_bfloat16* sp1 = sp0 + s3_step;
          const uint4 p00 = ld_global_cs_l2_256_u4(sp0);
          const uint4 p01 = ld_global_cs_l2_256_u4(sp0 + sum3_slot);
          const uint4 p02 = ld_global_cs_l2_256_u4(sp0 + 2 * sum3_slot);
          const uint4 p10 = ld_global_cs_l2_256_u4(sp1);
          const uint4 p11 = ld_global_cs_l2_256_u4(sp1 + sum3_slot);
          const uint4 p12 = ld_global_cs_l2_256_u4(sp1 + 2 * sum3_slot);
          const uint4 y0 = src_base[it * (8 * ROW_STRIDE_U4)];
          const uint4 y1 = src_base[(it + 1) * (8 * ROW_STRIDE_U4)];
          __nv_bfloat16* dp0 = dst_base + (size_t)it * dst_step;
          *reinterpret_cast<uint4*>(dp0) = sum4_bf162_u4(p00, p01, p02, y0);
          *reinterpret_cast<uint4*>(dp0 + dst_step) = sum4_bf162_u4(p10, p11, p12, y1);
        }
      } else if constexpr (SUM_PARTS == 1) {
        const __nv_bfloat16* s1_base = sum3_part + (size_t)(row_cta + r_tid) * (size_t)n + (size_t)(col_cta + c16 * 8);
        const size_t s1_step = (size_t)8 * (size_t)n;
#pragma unroll
        for (int it = 0; it < FLUSH_ITERS; it += 2) {
          const __nv_bfloat16* sp0 = s1_base + (size_t)it * s1_step;
          const __nv_bfloat16* sp1 = sp0 + s1_step;
          const uint4 p00 = ld_global_cs_l2_256_u4(sp0);
          const uint4 p10 = ld_global_cs_l2_256_u4(sp1);
          const uint4 y0 = src_base[it * (8 * ROW_STRIDE_U4)];
          const uint4 y1 = src_base[(it + 1) * (8 * ROW_STRIDE_U4)];
          __nv_bfloat16* dp0 = dst_base + (size_t)it * dst_step;
          *reinterpret_cast<uint4*>(dp0) = sum2_bf162_u4(p00, y0);
          *reinterpret_cast<uint4*>(dp0 + dst_step) = sum2_bf162_u4(p10, y1);
        }
      } else {
#pragma unroll
        for (int it = 0; it < FLUSH_ITERS; ++it) {
          const uint4 v = src_base[it * (8 * ROW_STRIDE_U4)];
          if constexpr (USE_CS_STORE) {
            st_global_cs_u4(dst_base + (size_t)it * dst_step, v);
          } else {
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          }
        }
      }
    } else {
      // Partial M-tail CTA: still 100%-coalesced STG.E.128 / STG.E.128.CS / LDG.E.128.EF on all in-bounds rows.
#pragma unroll
      for (int it = 0; it < FLUSH_ITERS; ++it) {
        const int r_g = row_cta + r_tid + it * 8;
        if (r_g < m) {
          uint4 v = src_base[it * (8 * ROW_STRIDE_U4)];
          if constexpr (SUM_PARTS == 3) {
            const __nv_bfloat16* sp = sum3_part + (size_t)r_g * (size_t)n + (size_t)(col_cta + c16 * 8);
            const uint4 p0 = ld_global_cs_l2_256_u4(sp);
            const uint4 p1 = ld_global_cs_l2_256_u4(sp + sum3_slot);
            const uint4 p2 = ld_global_cs_l2_256_u4(sp + 2 * sum3_slot);
            v = sum4_bf162_u4(p0, p1, p2, v);
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          } else if constexpr (SUM_PARTS == 1) {
            const __nv_bfloat16* sp = sum3_part + (size_t)r_g * (size_t)n + (size_t)(col_cta + c16 * 8);
            const uint4 p0 = ld_global_cs_l2_256_u4(sp);
            v = sum2_bf162_u4(p0, v);
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          } else if constexpr (USE_CS_STORE) {
            st_global_cs_u4(dst_base + (size_t)it * dst_step, v);
          } else {
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          }
        }
      }
    }
  } else {
    // Partial N-tail or unaligned stride fallback: coalesced 32-bit bf162 stores from sOut.
    const int c2 = tid & 63;      // 0..63 -> bf16 cols [2*c2, 2*c2+1]
    const int r2_tid = tid >> 6;  // 0..1  -> 2 rows/iter
    const int col_in_cta = c2 * 2;
    if (col_dst + col_in_cta + 1 < slice_n && col_dst + col_in_cta + 1 < ld_out && col_cta + col_in_cta + 1 < n) {
#pragma unroll 4
      for (int it = 0; it < BM / 2; ++it) {
        const int r_l = r2_tid + it * 2;
        const int r_g = row_cta + r_l;
        if (r_g < m) {
          uint32_t yu = sOut_u32[r_l * ROW_STRIDE_U32 + c2];
          if constexpr (SUM_PARTS == 3) {
            const __nv_bfloat16* sp = sum3_part + (size_t)r_g * (size_t)n + (size_t)(col_cta + col_in_cta);
            const uint32_t p0 = ld_global_cs_u32(sp);
            const uint32_t p1 = ld_global_cs_u32(sp + sum3_slot);
            const uint32_t p2 = ld_global_cs_u32(sp + 2 * sum3_slot);
            yu = sum4_bf162_u32(p0, p1, p2, yu);
          } else if constexpr (SUM_PARTS == 1) {
            const __nv_bfloat16* sp = sum3_part + (size_t)r_g * (size_t)n + (size_t)(col_cta + col_in_cta);
            const uint32_t p0 = ld_global_cs_u32(sp);
            yu = sum2_bf162_u32(p0, yu);
          }
          *reinterpret_cast<uint32_t*>(dst_ptr + (size_t)r_g * (size_t)ld_out + (size_t)(col_dst + col_in_cta)) = yu;
        }
      }
    }
  }
}

// MMA-group (128-thread for BM=64, 256-thread for BM=128) SMEM-staged STG.E.128(.CS) + DO_SUM4 + split2/split4
// epilogue for warp-specialized `k_pearl_infer_ws_tma`. Uses named `bar.sync 1, MMA_THREADS` (never `__syncthreads()`!)
// so TMA producer & async BLAKE3 warps run concurrently without blocking!
template <int BM, bool DO_SUM4, bool USE_CS_STORE = false, int SPLIT_MODE = 0>
__device__ __forceinline__ void store_bf162_epilogue_ws(
    const float acc[2][8][4],
    uint8_t* smem_out,
    const float* sInvA, const float* sInvB,
    InferOut4 d_out4, int split_param, int out_ld_per_slice,
    const __nv_bfloat16* __restrict__ sum3_part, size_t sum3_slot,
    int m, int n, int row_cta, int col_cta, int wm, int wn, int g, int t, int tid) {
  static_assert(BM == 64 || BM == 128, "store_bf162_epilogue_ws requires BM=64 or BM=128");
  constexpr int MMA_THREADS = (BM == 128) ? 256 : 128;
  constexpr int ROWS_PER_U4_ITER = MMA_THREADS / 16;   // 8 (BM=64) or 16 (BM=128)
  constexpr int ROWS_PER_U32_ITER = MMA_THREADS / 64;  // 2 (BM=64) or 4 (BM=128)
  constexpr int ROW_STRIDE_U32 = 68;     // 136 bf16 = 272 B (0 SMEM bank conflicts on STS.32 & LDS.128)
  constexpr int ROW_STRIDE_U4 = 17;      // 272 / 16
  constexpr int FLUSH_ITERS = BM / ROWS_PER_U4_ITER;   // 8 for both BM=64 and BM=128
  static_assert(FLUSH_ITERS % 2 == 0, "FLUSH_ITERS must be even for 2-row DO_SUM4 pipelining");
  static_assert(SPLIT_MODE >= 0 && SPLIT_MODE <= 2, "SPLIT_MODE must be 0, 1, or 2");

  // Wait for cp.async on sInvA/sInvB and ensure all MMA warps finished previous tile's sOut read.
  cp_async_wait<0>();
  bar_sync_mma<MMA_THREADS>();

  // Phase 1: Unscale + round to BF162 + stage into bank-conflict-free SMEM sOut.
  uint32_t* sOut_u32 = reinterpret_cast<uint32_t*>(smem_out);
  const int col_u32_base = (wn >> 1) + t;
  const int cl_base = wn + 2 * t;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0_l = wm + mi * 16 + g;
    const int r1_l = r0_l + 8;
    const float ia0 = sInvA[r0_l];
    const float ia1 = sInvA[r1_l];
    uint32_t* dst0 = sOut_u32 + r0_l * ROW_STRIDE_U32 + col_u32_base;
    uint32_t* dst1 = dst0 + 8 * ROW_STRIDE_U32;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const int cl = cl_base + nb * 8;
      const float2 ib = *reinterpret_cast<const float2*>(sInvB + cl);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[mi][nb][0] * ia0 * ib.x, acc[mi][nb][1] * ia0 * ib.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[mi][nb][2] * ia1 * ib.x, acc[mi][nb][3] * ia1 * ib.y);
      dst0[nb * 4] = *reinterpret_cast<const uint32_t*>(&b0);
      dst1[nb * 4] = *reinterpret_cast<const uint32_t*>(&b1);
    }
  }
  bar_sync_mma<MMA_THREADS>();

  // CTA-uniform output routing (SPLIT_MODE 0=single, 1=split2, 2=split4; zero warp divergence!).
  __nv_bfloat16* dst_ptr = d_out4.p[0];
  int ld_out = n;
  int slice_n = n;
  int col_dst = col_cta;
  if constexpr (SPLIT_MODE == 1) {
    if (d_out4.p[1] != nullptr && split_param > 0 && split_param < n) {
      if (col_cta < split_param) {
        ld_out = split_param;
        slice_n = split_param;
      } else {
        dst_ptr = d_out4.p[1];
        ld_out = n - split_param;
        slice_n = n - split_param;
        col_dst = col_cta - split_param;
      }
    }
  } else if constexpr (SPLIT_MODE == 2) {
    const int s1 = split_param;
    const int s2 = s1 + s1;
    const int s3 = s2 + s1;
    const int slice = (col_cta >= s3) ? 3 : ((col_cta >= s2) ? 2 : ((col_cta >= s1) ? 1 : 0));
    col_dst = col_cta - ((slice == 3) ? s3 : ((slice == 2) ? s2 : ((slice == 1) ? s1 : 0)));
    dst_ptr = (slice == 0) ? d_out4.p[0]
            : (slice == 1) ? d_out4.p[1]
            : (slice == 2) ? d_out4.p[2]
                           : d_out4.p[3];
    slice_n = split_param;
    ld_out = (out_ld_per_slice > 0) ? out_ld_per_slice : split_param;
  }

  // Phase 2: Coalesced 128-bit uint4 (STG.E.128 / STG.E.128.CS) global flush from sOut.
  bool u4_ok = (col_dst + 128 <= slice_n) && (col_dst + 128 <= ld_out) && (col_cta + 128 <= n) &&
               ((ld_out & 7) == 0) && ((col_dst & 7) == 0) &&
               ((reinterpret_cast<unsigned long long>(dst_ptr) & 15ull) == 0ull);
  if constexpr (DO_SUM4) {
    u4_ok = u4_ok && ((n & 7) == 0) && ((sum3_slot & 7ull) == 0ull) &&
            ((reinterpret_cast<unsigned long long>(sum3_part) & 15ull) == 0ull);
  }

  if (u4_ok) {
    const int c16 = tid & 15;    // 0..15 -> 16 uint4s = 256 B = 2 full 128B cache lines per row
    const int r_tid = tid >> 4;  // 0..ROWS_PER_U4_ITER-1
    const uint4* src_base = reinterpret_cast<const uint4*>(smem_out) + r_tid * ROW_STRIDE_U4 + c16;
    __nv_bfloat16* dst_base = dst_ptr + (size_t)(row_cta + r_tid) * (size_t)ld_out + (size_t)(col_dst + c16 * 8);
    const size_t dst_step = (size_t)ROWS_PER_U4_ITER * (size_t)ld_out;

    if (row_cta + BM <= m) {
      if constexpr (DO_SUM4) {
        const __nv_bfloat16* s3_base = sum3_part + (size_t)(row_cta + r_tid) * (size_t)n + (size_t)(col_cta + c16 * 8);
        const size_t s3_step = (size_t)ROWS_PER_U4_ITER * (size_t)n;
#pragma unroll
        for (int it = 0; it < FLUSH_ITERS; it += 2) {
          const __nv_bfloat16* sp0 = s3_base + (size_t)it * s3_step;
          const __nv_bfloat16* sp1 = sp0 + s3_step;
          const uint4 p00 = ld_global_cs_l2_256_u4(sp0);
          const uint4 p01 = ld_global_cs_l2_256_u4(sp0 + sum3_slot);
          const uint4 p02 = ld_global_cs_l2_256_u4(sp0 + 2 * sum3_slot);
          const uint4 p10 = ld_global_cs_l2_256_u4(sp1);
          const uint4 p11 = ld_global_cs_l2_256_u4(sp1 + sum3_slot);
          const uint4 p12 = ld_global_cs_l2_256_u4(sp1 + 2 * sum3_slot);
          const uint4 y0 = src_base[it * (ROWS_PER_U4_ITER * ROW_STRIDE_U4)];
          const uint4 y1 = src_base[(it + 1) * (ROWS_PER_U4_ITER * ROW_STRIDE_U4)];
          __nv_bfloat16* dp0 = dst_base + (size_t)it * dst_step;
          *reinterpret_cast<uint4*>(dp0) = sum4_bf162_u4(p00, p01, p02, y0);
          *reinterpret_cast<uint4*>(dp0 + dst_step) = sum4_bf162_u4(p10, p11, p12, y1);
        }
      } else {
#pragma unroll
        for (int it = 0; it < FLUSH_ITERS; ++it) {
          const uint4 v = src_base[it * (ROWS_PER_U4_ITER * ROW_STRIDE_U4)];
          if constexpr (USE_CS_STORE) {
            st_global_cs_u4(dst_base + (size_t)it * dst_step, v);
          } else {
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          }
        }
      }
    } else {
#pragma unroll
      for (int it = 0; it < FLUSH_ITERS; ++it) {
        const int r_g = row_cta + r_tid + it * ROWS_PER_U4_ITER;
        if (r_g < m) {
          uint4 v = src_base[it * (ROWS_PER_U4_ITER * ROW_STRIDE_U4)];
          if constexpr (DO_SUM4) {
            const __nv_bfloat16* sp = sum3_part + (size_t)r_g * (size_t)n + (size_t)(col_cta + c16 * 8);
            const uint4 p0 = ld_global_cs_l2_256_u4(sp);
            const uint4 p1 = ld_global_cs_l2_256_u4(sp + sum3_slot);
            const uint4 p2 = ld_global_cs_l2_256_u4(sp + 2 * sum3_slot);
            v = sum4_bf162_u4(p0, p1, p2, v);
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          } else if constexpr (USE_CS_STORE) {
            st_global_cs_u4(dst_base + (size_t)it * dst_step, v);
          } else {
            *reinterpret_cast<uint4*>(dst_base + (size_t)it * dst_step) = v;
          }
        }
      }
    }
  } else {
    const int c2 = tid & 63;      // 0..63 -> bf16 cols [2*c2, 2*c2+1]
    const int r2_tid = tid >> 6;  // 0..ROWS_PER_U32_ITER-1
    const int col_in_cta = c2 * 2;
    if (col_dst + col_in_cta + 1 < slice_n && col_dst + col_in_cta + 1 < ld_out && col_cta + col_in_cta + 1 < n) {
#pragma unroll 4
      for (int it = 0; it < BM / ROWS_PER_U32_ITER; ++it) {
        const int r_l = r2_tid + it * ROWS_PER_U32_ITER;
        const int r_g = row_cta + r_l;
        if (r_g < m) {
          uint32_t yu = sOut_u32[r_l * ROW_STRIDE_U32 + c2];
          if constexpr (DO_SUM4) {
            const __nv_bfloat16* sp = sum3_part + (size_t)r_g * (size_t)n + (size_t)(col_cta + col_in_cta);
            const uint32_t p0 = ld_global_cs_u32(sp);
            const uint32_t p1 = ld_global_cs_u32(sp + sum3_slot);
            const uint32_t p2 = ld_global_cs_u32(sp + 2 * sum3_slot);
            yu = sum4_bf162_u32(p0, p1, p2, yu);
          }
          *reinterpret_cast<uint32_t*>(dst_ptr + (size_t)r_g * (size_t)ld_out + (size_t)(col_dst + col_in_cta)) = yu;
        }
      }
    }
  }
}

// 2-stage subtiled TMA-store epilogue for `k_pearl_infer_ws_tma` (`DO_SUM4 == false`):
//   - Uses 2 x BM x 64 B (`sD[0..1]`, 4096B-aligned for CU_TENSOR_MAP_SWIZZLE_64B).
//   - 4 passes of 32 BF16 cols (64 B): every STS.32 hits 32 distinct SMEM banks (0 bank conflicts!).
//   - Overlaps pass k's TMA store with pass k+1's BF162 unscale+store, and drains pass 3 during tile t+1!
template <int BM, bool USE_CS_STORE, int SPLIT_MODE>
__device__ __forceinline__ void store_tma_epilogue_ws(
    const float acc[2][8][4],
    uint8_t* sD_base,
    const float* sInvA, const float* sInvB,
    const CUtensorMap* tmap_d0, const CUtensorMap* tmap_d1,
    const CUtensorMap* tmap_d2, const CUtensorMap* tmap_d3,
    int split_param,
    int row_cta, int col_cta,
    int wm, int warp_n, int g, int t, int wid, int lane, int iter) {
  static_assert(BM == 64 || BM == 128, "store_tma_epilogue_ws requires BM=64 or BM=128");
  constexpr int MMA_THREADS = (BM == 128) ? 256 : 128;
  constexpr int SD_STAGE_BYTES = BM * 64;  // 4096 (BM=64) or 8192 (BM=128)

  const CUtensorMap* tmap_d = tmap_d0;
  int col_dst = col_cta;
  if constexpr (SPLIT_MODE == 1) {
    if (col_cta >= split_param) {
      tmap_d = tmap_d1;
      col_dst = col_cta - split_param;
    }
  } else if constexpr (SPLIT_MODE == 2) {
    const int s1 = split_param;
    const int s2 = s1 + s1;
    const int s3 = s2 + s1;
    const int slice = (col_cta >= s3) ? 3 : ((col_cta >= s2) ? 2 : ((col_cta >= s1) ? 1 : 0));
    col_dst = col_cta - ((slice == 3) ? s3 : ((slice == 2) ? s2 : ((slice == 1) ? s1 : 0)));
    tmap_d = (slice == 0) ? tmap_d0
           : (slice == 1) ? tmap_d1
           : (slice == 2) ? tmap_d2
                          : tmap_d3;
  }

  // Wait for cp.async on sInvA/sInvB AND drain previous tile's TMA store SMEM reads (already done during K-loop!).
  cp_async_wait<0>();
  if (iter > 0 && wid == 0 && lane == 0) {
    tma::cp_async_bulk_wait_group_read<0>();
  }
  bar_sync_mma<MMA_THREADS>();

  const int r0_m0 = wm + g;
  const int r1_m0 = r0_m0 + 8;
  const int r0_m1 = wm + 16 + g;
  const int r1_m1 = r0_m1 + 8;
  const float ia00 = sInvA[r0_m0];
  const float ia01 = sInvA[r1_m0];
  const float ia10 = sInvA[r0_m1];
  const float ia11 = sInvA[r1_m1];

  auto write_subtile = [&](uint8_t* dst_stage, int sub_idx, int nb_base) {
    if (warp_n == (sub_idx >> 1)) {
      const int col_base_cta = sub_idx * 32;
#pragma unroll
      for (int nb_l = 0; nb_l < 4; ++nb_l) {
        const int nb = nb_base + nb_l;
        const int cl = col_base_cta + nb_l * 8 + 2 * t;
        const float2 ib = *reinterpret_cast<const float2*>(sInvB + cl);
        const int off_m0 = tma::sw64_tma(r0_m0, nb_l) + (t << 2);
        const int off_m1 = tma::sw64_tma(r0_m1, nb_l) + (t << 2);
        const __nv_bfloat162 b00 = __floats2bfloat162_rn(acc[0][nb][0] * ia00 * ib.x, acc[0][nb][1] * ia00 * ib.y);
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(acc[0][nb][2] * ia01 * ib.x, acc[0][nb][3] * ia01 * ib.y);
        const __nv_bfloat162 b10 = __floats2bfloat162_rn(acc[1][nb][0] * ia10 * ib.x, acc[1][nb][1] * ia10 * ib.y);
        const __nv_bfloat162 b11 = __floats2bfloat162_rn(acc[1][nb][2] * ia11 * ib.x, acc[1][nb][3] * ia11 * ib.y);
        *reinterpret_cast<uint32_t*>(dst_stage + off_m0) = *reinterpret_cast<const uint32_t*>(&b00);
        *reinterpret_cast<uint32_t*>(dst_stage + off_m0 + 512) = *reinterpret_cast<const uint32_t*>(&b01);
        *reinterpret_cast<uint32_t*>(dst_stage + off_m1) = *reinterpret_cast<const uint32_t*>(&b10);
        *reinterpret_cast<uint32_t*>(dst_stage + off_m1 + 512) = *reinterpret_cast<const uint32_t*>(&b11);
      }
    }
  };

  auto issue_tma_store = [&](const uint8_t* src_stage, int x_col) {
    if constexpr (USE_CS_STORE) {
      tma::store_2d_evict_first(tmap_d, src_stage, x_col, row_cta);
    } else {
      tma::store_2d(tmap_d, src_stage, x_col, row_cta);
    }
    tma::cp_async_bulk_commit_group();
  };

  uint8_t* sD0 = sD_base;
  uint8_t* sD1 = sD_base + SD_STAGE_BYTES;

  // Pass 0: cols [0..31] -> sD[0]
  write_subtile(sD0, 0, 0);
  tma::fence_proxy_async_shared();
  bar_sync_mma<MMA_THREADS>();
  if (wid == 0 && lane == 0) {
    issue_tma_store(sD0, col_dst + 0);
  }

  // Pass 1: cols [32..63] -> sD[1] (overlaps Pass 0 TMA store)
  write_subtile(sD1, 1, 4);
  tma::fence_proxy_async_shared();
  bar_sync_mma<MMA_THREADS>();
  if (wid == 0 && lane == 0) {
    issue_tma_store(sD1, col_dst + 32);
    tma::cp_async_bulk_wait_group_read<1>();  // ensure Pass 0 finished reading sD[0]
  }
  bar_sync_mma<MMA_THREADS>();

  // Pass 2: cols [64..95] -> sD[0] (overlaps Pass 1 TMA store)
  write_subtile(sD0, 2, 0);
  tma::fence_proxy_async_shared();
  bar_sync_mma<MMA_THREADS>();
  if (wid == 0 && lane == 0) {
    issue_tma_store(sD0, col_dst + 64);
    tma::cp_async_bulk_wait_group_read<1>();  // ensure Pass 1 finished reading sD[1]
  }
  bar_sync_mma<MMA_THREADS>();

  // Pass 3: cols [96..127] -> sD[1] (overlaps Pass 2 TMA store; drains behind tile iter+1!)
  write_subtile(sD1, 3, 4);
  tma::fence_proxy_async_shared();
  bar_sync_mma<MMA_THREADS>();
  if (wid == 0 && lane == 0) {
    issue_tma_store(sD1, col_dst + 96);
  }
}

// Per-warp 2-stage ping-pong 8x32 BF16 TMA-store epilogue for `k_pearl_infer_ws_tma_128x256` (`!DO_SUM4`):
//   - Uses 8 warps * 2 stages * 512 B = 8,192 B total SMEM (every buffer 512B-aligned for SWIZZLE_64B!).
//   - ALL 8 MMA warps convert, stage, and issue TMA stores 100% concurrently with ZERO inter-warp bar.sync!
//   - Zero bank conflicts on STS.32, zero TMA-read stalls via wait_group_read<1>(), final 2 passes drain behind tile iter+1!
template <bool USE_CS_STORE, int SPLIT_MODE>
__device__ __forceinline__ void store_tma_epilogue_ws256(
    const float acc[4][8][4],
    uint8_t* sEpi_base,
    const float* sInvA, const float* sInvB,
    const CUtensorMap* tmap_d0, const CUtensorMap* tmap_d1,
    const CUtensorMap* tmap_d2, const CUtensorMap* tmap_d3,
    int split_param,
    int row_cta, int col_cta,
    int wm, int wn_cta, int g, int t, int wid, int lane, int iter) {
  const CUtensorMap* tmap_d = tmap_d0;
  int col_dst = col_cta;
  if constexpr (SPLIT_MODE == 1) {
    if (col_cta >= split_param) {
      tmap_d = tmap_d1;
      col_dst = col_cta - split_param;
    }
  } else if constexpr (SPLIT_MODE == 2) {
    const int s1 = split_param;
    const int s2 = s1 + s1;
    const int s3 = s2 + s1;
    const int slice = (col_cta >= s3) ? 3 : ((col_cta >= s2) ? 2 : ((col_cta >= s1) ? 1 : 0));
    col_dst = col_cta - ((slice == 3) ? s3 : ((slice == 2) ? s2 : ((slice == 1) ? s1 : 0)));
    tmap_d = (slice == 0) ? tmap_d0
           : (slice == 1) ? tmap_d1
           : (slice == 2) ? tmap_d2
                          : tmap_d3;
  }

  // Wait for cp.async on sInvA/sInvB AND drain previous tile's TMA store SMEM reads (already done during K-loop!).
  cp_async_wait<0>();
  if (iter > 0 && lane == 0) {
    tma::cp_async_bulk_wait_group_read<0>();
  }
  bar_sync_mma<256>();

  uint8_t* sD0 = sEpi_base + wid * 1024;
  uint8_t* sD1 = sD0 + 512;

  auto issue_tma_store = [&](const uint8_t* src_buf, int x_col, int y_row) {
    if constexpr (USE_CS_STORE) {
      tma::store_2d_evict_first(tmap_d, src_buf, x_col, y_row);
    } else {
      tma::store_2d(tmap_d, src_buf, x_col, y_row);
    }
    tma::cp_async_bulk_commit_group();
  };

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0_l = wm + mi * 16 + g;
    const int r1_l = r0_l + 8;
    const float ia0 = sInvA[r0_l];
    const float ia1 = sInvA[r1_l];
    const int y0 = row_cta + wm + mi * 16;
    const int y1 = y0 + 8;

#pragma unroll
    for (int cs = 0; cs < 2; ++cs) {
      const int nb_base = cs * 4;
      const int col_sub_cta = wn_cta + cs * 32;
      const int x_col = col_dst + col_sub_cta;

      // rh = 0 -> sD0 (even passes: 0, 2, 4, 6, 8, 10, 12, 14)
      if (mi > 0 || cs > 0) {
        if (lane == 0) tma::cp_async_bulk_wait_group_read<1>();
        __syncwarp();
      }
#pragma unroll
      for (int nb_l = 0; nb_l < 4; ++nb_l) {
        const int nb = nb_base + nb_l;
        const float2 ib = *reinterpret_cast<const float2*>(sInvB + col_sub_cta + nb_l * 8 + 2 * t);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[mi][nb][0] * ia0 * ib.x, acc[mi][nb][1] * ia0 * ib.y);
        *reinterpret_cast<uint32_t*>(sD0 + tma::sw64_tma(g, nb_l) + (t << 2)) = *reinterpret_cast<const uint32_t*>(&b0);
      }
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) issue_tma_store(sD0, x_col, y0);

      // rh = 1 -> sD1 (odd passes: 1, 3, 5, 7, 9, 11, 13, 15)
      if (mi > 0 || cs > 0) {
        if (lane == 0) tma::cp_async_bulk_wait_group_read<1>();
        __syncwarp();
      }
#pragma unroll
      for (int nb_l = 0; nb_l < 4; ++nb_l) {
        const int nb = nb_base + nb_l;
        const float2 ib = *reinterpret_cast<const float2*>(sInvB + col_sub_cta + nb_l * 8 + 2 * t);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[mi][nb][2] * ia1 * ib.x, acc[mi][nb][3] * ia1 * ib.y);
        *reinterpret_cast<uint32_t*>(sD1 + tma::sw64_tma(g, nb_l) + (t << 2)) = *reinterpret_cast<const uint32_t*>(&b1);
      }
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) issue_tma_store(sD1, x_col, y1);
    }
  }
}

// Register-only quad_transpose_3shfl + coalesced LDG.E.128.CS + STG.E.128 DO_SUM4 epilogue for
// `k_pearl_infer_ws_tma_128x256` (ZERO sEpi SMEM, ZERO inter-warp barriers after sInv sync!).
__device__ __forceinline__ void store_sum4_epilogue_ws256(
    const float acc[4][8][4],
    const float* sInvA, const float* sInvB,
    __nv_bfloat16* __restrict__ dst_ptr,
    const __nv_bfloat16* __restrict__ sum3_part, size_t sum3_slot,
    int m, int n, int row_cta, int col_cta, int wm, int wn_cta, int g, int q) {
  cp_async_wait<0>();
  bar_sync_mma<256>();

  const bool u4_ok = ((reinterpret_cast<unsigned long long>(dst_ptr) & 15ull) == 0ull) &&
                     ((reinterpret_cast<unsigned long long>(sum3_part) & 15ull) == 0ull) &&
                     ((sum3_slot & 7ull) == 0ull);

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0_l = wm + mi * 16 + g;
    const int r1_l = r0_l + 8;
    const int r0_g = row_cta + r0_l;
    const int r1_g = row_cta + r1_l;
    const float ia0 = sInvA[r0_l];
    const float ia1 = sInvA[r1_l];

#pragma unroll
    for (int cs = 0; cs < 2; ++cs) {
      const int nb_base = cs * 4;
      const int col_sub_cta = wn_cta + cs * 32;
      const int col_sub = col_cta + col_sub_cta;

      uint32_t out0[4], out1[4];
#pragma unroll
      for (int nb_l = 0; nb_l < 4; ++nb_l) {
        const int nb = nb_base + nb_l;
        const float2 ib = *reinterpret_cast<const float2*>(sInvB + col_sub_cta + nb_l * 8 + 2 * q);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc[mi][nb][0] * ia0 * ib.x, acc[mi][nb][1] * ia0 * ib.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc[mi][nb][2] * ia1 * ib.x, acc[mi][nb][3] * ia1 * ib.y);
        out0[nb_l] = *reinterpret_cast<const uint32_t*>(&b0);
        out1[nb_l] = *reinterpret_cast<const uint32_t*>(&b1);
      }

      if (u4_ok) {
        uint32_t t0, t1, t2, t3;
        quad_transpose_3shfl(out0[0], out0[1], out0[2], out0[3], q, t0, t1, t2, t3);
        uint32_t u0, u1, u2, u3;
        quad_transpose_3shfl(out1[0], out1[1], out1[2], out1[3], q, u0, u1, u2, u3);
        const int c_u4 = col_sub + q * 8;
        if (r0_g < m) {
          const size_t off = (size_t)r0_g * (size_t)n + (size_t)c_u4;
          const __nv_bfloat16* sp = sum3_part + off;
          const uint4 p0 = ld_global_cs_l2_256_u4(sp);
          const uint4 p1 = ld_global_cs_l2_256_u4(sp + sum3_slot);
          const uint4 p2 = ld_global_cs_l2_256_u4(sp + 2 * sum3_slot);
          *reinterpret_cast<uint4*>(dst_ptr + off) = sum4_bf162_u4(p0, p1, p2, make_uint4(t0, t1, t2, t3));
        }
        if (r1_g < m) {
          const size_t off = (size_t)r1_g * (size_t)n + (size_t)c_u4;
          const __nv_bfloat16* sp = sum3_part + off;
          const uint4 p0 = ld_global_cs_l2_256_u4(sp);
          const uint4 p1 = ld_global_cs_l2_256_u4(sp + sum3_slot);
          const uint4 p2 = ld_global_cs_l2_256_u4(sp + 2 * sum3_slot);
          *reinterpret_cast<uint4*>(dst_ptr + off) = sum4_bf162_u4(p0, p1, p2, make_uint4(u0, u1, u2, u3));
        }
      } else {
#pragma unroll
        for (int nb_l = 0; nb_l < 4; ++nb_l) {
          const int c2 = col_sub + nb_l * 8 + 2 * q;
          if (r0_g < m) {
            const size_t off = (size_t)r0_g * (size_t)n + (size_t)c2;
            const __nv_bfloat16* sp = sum3_part + off;
            *reinterpret_cast<uint32_t*>(dst_ptr + off) = sum4_bf162_u32(
                ld_global_cs_u32(sp), ld_global_cs_u32(sp + sum3_slot),
                ld_global_cs_u32(sp + 2 * sum3_slot), out0[nb_l]);
          }
          if (r1_g < m) {
            const size_t off = (size_t)r1_g * (size_t)n + (size_t)c2;
            const __nv_bfloat16* sp = sum3_part + off;
            *reinterpret_cast<uint32_t*>(dst_ptr + off) = sum4_bf162_u32(
                ld_global_cs_u32(sp), ld_global_cs_u32(sp + sum3_slot),
                ld_global_cs_u32(sp + 2 * sum3_slot), out1[nb_l]);
          }
        }
      }
    }
  }
}

__device__ __forceinline__ bool digest_le_bound(const uint32_t digest[8], const uint32_t bound[8]) {
#pragma unroll
  for (int i = 7; i >= 0; --i) {
    if (digest[i] != bound[i]) return digest[i] < bound[i];
  }
  return true;
}

__device__ __forceinline__ bool decode_mine_active(const DecodeStats* d_dec_stats) {
  if (d_dec_stats == nullptr) return true;
  uint32_t dis;
  asm volatile("ld.global.cv.u32 %0, [%1];\n" : "=r"(dis) : "l"(&d_dec_stats->mine_disabled));
  return dis == 0u;
}

// 8-way unrolled register-staged uint4 warp copy (saturates LPDDR5X DRAM bandwidth on hit snapshot!)
__device__ __noinline__ void warp_copy_bytes(void* dst, const void* src, size_t nbytes, int lane) {
  const size_t n16 = nbytes >> 4;
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  const uint4* s4 = reinterpret_cast<const uint4*>(src);
  constexpr size_t kUnroll = 8;
  constexpr size_t kStride = 32 * kUnroll;  // 256 uint4s = 4096 B/iter
  const size_t full_iters = n16 / kStride;
#pragma unroll 1
  for (size_t it = 0; it < full_iters; ++it) {
    const size_t base = it * kStride + (size_t)lane;
    uint4 tmp[kUnroll];
#pragma unroll
    for (size_t u = 0; u < kUnroll; ++u) {
      tmp[u] = s4[base + u * 32];
    }
#pragma unroll
    for (size_t u = 0; u < kUnroll; ++u) {
      d4[base + u * 32] = tmp[u];
    }
  }
#pragma unroll 1
  for (size_t i = full_iters * kStride + (size_t)lane; i < n16; i += 32) {
    d4[i] = s4[i];
  }
  const size_t rem_off = n16 << 4;
  if (rem_off + (size_t)lane < nbytes) {
    reinterpret_cast<uint8_t*>(dst)[rem_off + (size_t)lane] =
        reinterpret_cast<const uint8_t*>(src)[rem_off + (size_t)lane];
  }
}

// Unified hardened V4 hit-record publisher (whole warp calls converged):
//   - Claims persistent device lock via `atom.acq_rel.gpu.global.cas.b32` (0 -> 1)
//   - Warp-cooperative 8-way unrolled payload snapshot (A codes + A scales)
//   - Stamps all HitRecord fields + hash_id_a + magic + bound + jackpot_key + seed_b
//   - System fence + explicit `st.release.sys.global.u32` on `d_hit->found = 1` LAST!
__device__ __forceinline__ void publish_v4_hit(
    bool local_hit,
    const uint32_t digest[8],
    int lt_row_base,
    int tile_col_idx,
    int m, int n, int k,
    const DeviceAKeys* d_a_keys,
    const uint32_t* d_hash_b8,
    const uint32_t* d_bound8,
    const uint32_t* d_seed_b8,
    uint32_t nonce_id,
    uint32_t layer_id,
    HitRecord* d_hit,
    uint32_t* d_hit_lock,
    int8_t* d_snap_a_codes, const int8_t* d_a_codes_src,
    uint16_t* d_snap_a_scales, const uint16_t* d_a_scales_src,
    int lane,
    DecodeStats* d_dec_stats_nonce = nullptr,
    uint32_t a_slice_stride_rows = 0u) {
  const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, local_hit);
  if (hit_mask == 0u || d_hit == nullptr) return;
  const int leader = __ffs(hit_mask) - 1;
  int claimed = 0;
  if (lane == leader) {
    uint32_t* lock_ptr = (d_hit_lock != nullptr) ? d_hit_lock : &d_hit->lock;
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;\n"
                 : "=r"(prev)
                 : "l"(lock_ptr), "r"(0u), "r"(1u)
                 : "memory");
    claimed = (prev == 0u) ? 1 : 0;
  }
  claimed = __shfl_sync(0xFFFFFFFFu, claimed, leader);
  if (!claimed) return;
  const bool strided_raw = (a_slice_stride_rows > 0u) && ((nonce_id & 0x80000000u) != 0u);
  if (d_snap_a_codes && d_a_codes_src) {
    if (strided_raw) {
      // Pack horizontal 2048-col slices into contiguous [m][k] so drain_infer_hit_bg() reconstructs bit-exact A!
      const int nslices = k >> 11;
      const size_t stride_q = (size_t)a_slice_stride_rows * 2048ull;
      const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(d_a_codes_src);
      uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(d_snap_a_codes);
      for (int r = 0; r < m; ++r) {
        for (int s = 0; s < nslices; ++s) {
          warp_copy_bytes(dst_u8 + (size_t)r * (size_t)k + (size_t)s * 2048ull,
                          src_u8 + (size_t)s * stride_q + (size_t)r * 2048ull, 2048ull, lane);
        }
      }
    } else {
      warp_copy_bytes(d_snap_a_codes, d_a_codes_src, (size_t)m * (size_t)k, lane);
    }
  }
  if (d_snap_a_scales && d_a_scales_src) {
    if (strided_raw) {
      const int nslices = k >> 11;
      const size_t stride_s = (size_t)a_slice_stride_rows * 64ull;
      const uint8_t* src_u8 = reinterpret_cast<const uint8_t*>(d_a_scales_src);
      uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(d_snap_a_scales);
      for (int r = 0; r < m; ++r) {
        for (int s = 0; s < nslices; ++s) {
          warp_copy_bytes(dst_u8 + (size_t)r * (size_t)(k >> 5) + (size_t)s * 64ull,
                          src_u8 + (size_t)s * stride_s + (size_t)r * 64ull, 64ull, lane);
        }
      }
    } else {
      const size_t sc_bytes = (nonce_id & 0x80000000u)
          ? ((size_t)m * (size_t)(k >> 5))
          : ((size_t)m * (size_t)(k >> 3) * 2ull);
      warp_copy_bytes(d_snap_a_scales, d_a_scales_src, sc_bytes, lane);
    }
  }
  __threadfence_system();
  __syncwarp();
  if (lane == leader) {
    const uint32_t nid = (d_dec_stats_nonce != nullptr) ? atomicAdd(&d_dec_stats_nonce->nonce, 1u) : nonce_id;
    d_hit->m = (uint32_t)m;
    d_hit->n = (uint32_t)n;
    d_hit->k = (uint32_t)k;
    d_hit->tile_row = (uint32_t)(lt_row_base / 4);
    d_hit->tile_col = (uint32_t)tile_col_idx;
    d_hit->ltile_rows = 4u;
    d_hit->ltile_cols = 128u;
    d_hit->nonce_id = nid;
    d_hit->layer_id = layer_id;
    d_hit->hash_id_a = d_a_keys->hash_id_a;
    d_hit->magic[0] = kHitMagic0;
    d_hit->magic[1] = kHitMagic1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      d_hit->jackpot[i] = digest[i];
      d_hit->hash_a[i] = d_a_keys->ha[i];
      d_hit->hash_b[i] = d_hash_b8[i];
      d_hit->bound[i] = d_bound8[i];
      d_hit->jackpot_key[i] = d_a_keys->jackpot_key[i];
      d_hit->seed_b[i] = (d_seed_b8 != nullptr) ? d_seed_b8[i] : 0u;
    }
    __threadfence_system();
    asm volatile("st.release.sys.global.u32 [%0], %1;\n"
                 :: "l"(&d_hit->found), "r"(1u)
                 : "memory");
  }
}

// Quad-lane cooperative BLAKE3 lottery check for 1..8 lottery tiles per warp (4 converged lanes per tile!).
// Replaces scalar 4/8-active-lane blake3_compress with 4x-faster blake3_compress_quad_r12 (all 32 lanes active,
// zero digest[8]/jp_key[8]/bound[8] register arrays on the 99.99999% miss path, 100% bit-exact with zk-pow!).
template <int LT_PER_WARP, int STRIDE_U32, bool COHERENT_GLOBAL_MSG = false>
__device__ __forceinline__ void hash_and_publish_quad_lt(
    const uint32_t* __restrict__ msg_base,
    int lt_id_base, int row_cta, int tile_col_idx,
    int m, int n, int k,
    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
    const uint32_t* d_bound8, const uint32_t* d_seed_b8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* d_hit, uint32_t* d_hit_lock,
    int8_t* d_snap_a_codes, const int8_t* d_a_codes_src,
    uint16_t* d_snap_a_scales, const uint16_t* d_a_scales_src,
    int lane,
    DecodeStats* d_dec_stats_nonce = nullptr,
    uint32_t a_slice_stride_rows = 0u) {
  static_assert(LT_PER_WARP >= 1 && LT_PER_WARP <= 8, "LT_PER_WARP must be in 1..8");
  const int quad_id = lane >> 2;    // 0..7
  const int q = lane & 3;           // 0..3
  const int quad_base = lane & ~3;  // 0, 4, ..., 28
  const int lt_id = lt_id_base + quad_id;
  const int lt_row_base = row_cta + lt_id * 4;
  const bool in_bounds = (quad_id < LT_PER_WARP) && (lt_row_base + 4 <= m) && ((tile_col_idx * 128 + 128) <= n);
  if (!__any_sync(0xFFFFFFFFu, in_bounds)) return;

  const uint32_t key_lo = d_a_keys->jackpot_key[q];
  const uint32_t key_hi = d_a_keys->jackpot_key[q + 4];
  const uint32_t bnd_lo = d_bound8[q];
  const uint32_t bnd_hi = d_bound8[q + 4];
  const int lt_safe = (quad_id < LT_PER_WARP) ? lt_id : lt_id_base;
  const uint32_t* mptr = msg_base + lt_safe * STRIDE_U32;
  uint32_t msg[16];
#pragma unroll
  for (int w = 0; w < 16; ++w) {
    if constexpr (COHERENT_GLOBAL_MSG) {
      msg[w] = ld_relaxed_gpu_u32(mptr + w);
    } else {
      msg[w] = mptr[w];
    }
  }

  uint32_t out_lo, out_hi;
  blake3_compress_quad_r12(key_lo, key_hi, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED,
                           b3_opaque_rot12(), out_lo, out_hi);

  // Exact 256-bit unsigned LE comparison (digest[7..0] <= bound[7..0]) across the 4 quad lanes.
  const uint32_t ne_lo_m = (__ballot_sync(0xFFFFFFFFu, out_lo != bnd_lo) >> quad_base) & 0xFu;
  const uint32_t ne_hi_m = (__ballot_sync(0xFFFFFFFFu, out_hi != bnd_hi) >> quad_base) & 0xFu;
  const uint32_t lt_lo_m = (__ballot_sync(0xFFFFFFFFu, out_lo <  bnd_lo) >> quad_base) & 0xFu;
  const uint32_t lt_hi_m = (__ballot_sync(0xFFFFFFFFu, out_hi <  bnd_hi) >> quad_base) & 0xFu;
  const uint32_t ne_mask = ne_lo_m | (ne_hi_m << 4);
  const uint32_t lt_mask = lt_lo_m | (lt_hi_m << 4);
  const bool le = (ne_mask == 0u) || (((lt_mask >> (31 - __clz(ne_mask))) & 1u) != 0u);
  const bool quad_hit = in_bounds && (q == 0) && le;

  if (__builtin_expect(__any_sync(0xFFFFFFFFu, quad_hit), 0)) {
    uint32_t digest[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      digest[i]     = __shfl_sync(0xFFFFFFFFu, out_lo, quad_base + i);
      digest[i + 4] = __shfl_sync(0xFFFFFFFFu, out_hi, quad_base + i);
    }
    publish_v4_hit(quad_hit, digest, lt_row_base, tile_col_idx, m, n, k,
                   d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
                   nonce_id, layer_id, d_hit, d_hit_lock,
                   d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src,
                   lane, d_dec_stats_nonce, a_slice_stride_rows);
  }
}

__device__ __forceinline__ void fold_hash_and_publish_16x128(
    const float acc[16][4], int warp_row0, int tile_col_idx, int m, int n, int k,
    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8, const uint32_t* d_bound8,
    const uint32_t* d_seed_b8,
    uint32_t nonce_id, uint32_t layer_id, HitRecord* d_hit, uint32_t* d_hit_lock,
    int8_t* d_snap_a_codes, const int8_t* d_a_codes_src,
    uint16_t* d_snap_a_scales, const uint16_t* d_a_scales_src,
    int lane) {
  const int q = lane & 3;
  uint32_t jp_key[8], bound[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    jp_key[i] = d_a_keys->jackpot_key[i];
    bound[i] = d_bound8[i];
  }

#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    uint32_t folded = 0u;
    const int c0_idx = rh * 2 + 0;
    const int c1_idx = rh * 2 + 1;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      uint32_t y0[4], y1[4];
      quad_transpose(__float_as_uint(acc[0 + blk][c0_idx]), __float_as_uint(acc[4 + blk][c0_idx]),
                     __float_as_uint(acc[8 + blk][c0_idx]), __float_as_uint(acc[12 + blk][c0_idx]),
                     q, y0[0], y0[1], y0[2], y0[3]);
      quad_transpose(__float_as_uint(acc[0 + blk][c1_idx]), __float_as_uint(acc[4 + blk][c1_idx]),
                     __float_as_uint(acc[8 + blk][c1_idx]), __float_as_uint(acc[12 + blk][c1_idx]),
                     q, y1[0], y1[1], y1[2], y1[3]);
#pragma unroll
      for (int ql = 0; ql < 4; ++ql) {
        folded = fold_word(folded, y0[ql]);
        folded = fold_word(folded, y1[ql]);
      }
    }

    uint32_t msg[16];
    const int half_base = lane & 16;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
      msg[w] = __shfl_sync(0xFFFFFFFFu, folded, half_base + w);
    }

    bool local_hit = false;
    uint32_t digest[8] = {};
    int lt_row_base = warp_row0 + rh * 8 + (half_base ? 4 : 0);
    bool is_hasher = (lane == 0 || lane == 16);
    bool in_bounds = (lt_row_base + 4 <= m) && ((tile_col_idx * 128 + 128) <= n);
    if (is_hasher && in_bounds) {
      blake3_compress(jp_key, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
      local_hit = digest_le_bound(digest, bound);
    }

    publish_v4_hit(local_hit, digest, lt_row_base, tile_col_idx, m, n, k,
                   d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
                   nonce_id, layer_id, d_hit, d_hit_lock,
                   d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane);
  }
}

// Helper: execute one 16x128x32 warp step with software-pipelined B ldmatrix
__device__ __forceinline__ void warp_mma_16x128x32_pipelined(
    float acc[16][4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    const uint4* curB, int b_row_base, int b_sw, int row_stride_u4) {
  uint32_t b0e, b0o, b1e, b1o;
  uint32_t nb0e, nb0o, nb1e, nb1o;
  ldmatrix_x4(b0e, b0o, b1e, b1o, smem_u32(&curB[b_row_base * row_stride_u4 + b_sw]));
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < 7) {
      int rb_next = (j + 1) * 16 + b_row_base;
      ldmatrix_x4(nb0e, nb0o, nb1e, nb1o, smem_u32(&curB[rb_next * row_stride_u4 + b_sw]));
    }
    mma_m16n8k32_mxf8_unit(acc[2 * j][0], acc[2 * j][1], acc[2 * j][2], acc[2 * j][3],
                           a0, a1, a2, a3, b0e, b1e,
                           acc[2 * j][0], acc[2 * j][1], acc[2 * j][2], acc[2 * j][3]);
    mma_m16n8k32_mxf8_unit(acc[2 * j + 1][0], acc[2 * j + 1][1], acc[2 * j + 1][2], acc[2 * j + 1][3],
                           a0, a1, a2, a3, b0o, b1o,
                           acc[2 * j + 1][0], acc[2 * j + 1][1], acc[2 * j + 1][2], acc[2 * j + 1][3]);
    if (j < 7) {
      b0e = nb0e; b0o = nb0o; b1e = nb1e; b1o = nb1o;
    }
  }
}

// ============================================================================
// Kernel Variant 1: 128x256x64 (16 warps = 512 threads, 8x2 warp layout, 3 stages = 72 KB SMEM)
// Highest arithmetic intensity (170.7 FLOP/B) & 2x A reuse across warps!
// ============================================================================
template <int STAGES>
__global__ void __launch_bounds__(512, 1) k_pearl_mine_128x256x64(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  constexpr int BM = 128;
  constexpr int BN = 256;
  constexpr int BK = 64;

  extern __shared__ uint8_t smem[];
  uint4* sA = reinterpret_cast<uint4*>(smem);                     // [STAGES][128][4] (24 KB)
  uint4* sB = reinterpret_cast<uint4*>(smem + STAGES * BM * BK);  // [STAGES][256][4] (48 KB)

  const int tiles_m = (m + BM - 1) / BM;
  const int tiles_n = (n + BN - 1) / BN;
  int linear = blockIdx.x;
  constexpr int kGroupM = 8;
  int group_size = kGroupM * tiles_n;
  int group_id = linear / group_size;
  int first_m = group_id * kGroupM;
  int group_m = min(tiles_m - first_m, kGroupM);
  int in_group = linear - group_id * group_size;
  int tile_m = first_m + (in_group % group_m);
  int tile_n = in_group / group_m;
  if (tile_m >= tiles_m || tile_n >= tiles_n) return;

  const int row_cta = tile_m * BM;
  const int col_cta = tile_n * BN;

  const int tid = threadIdx.x;  // 0..511
  const int wid = tid >> 5;     // 0..15
  const int lane = tid & 31;    // 0..31
  const int warp_m = wid >> 1;  // 0..7
  const int warp_n = wid & 1;   // 0..1

  float acc[16][4];
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
  }

  const int k_tiles = k / BK;
  const int ld_r = tid >> 2;       // 0..127
  const int ld_c16 = tid & 3;      // 0..3
  const int sw_c = ld_c16 ^ (ld_r & 3);

  auto load_stage = [&](int stage, int kt) {
    const int k_off = kt * BK + ld_c16 * 16;
    uint4* dstA = sA + stage * (BM * 4);
    uint4* dstB = sB + stage * (BN * 4);

    int ra = row_cta + ld_r;
    cp_async16(smem_u32(&dstA[ld_r * 4 + sw_c]), A + (size_t)ra * k + k_off, ra < m);

    int rb0 = col_cta + ld_r;
    int rb1 = rb0 + 128;
    cp_async16(smem_u32(&dstB[ld_r * 4 + sw_c]), B + (size_t)rb0 * k + k_off, rb0 < n);
    cp_async16(smem_u32(&dstB[(ld_r + 128) * 4 + sw_c]), B + (size_t)rb1 * k + k_off, rb1 < n);
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(s, s);
    else cp_async_commit();
  }

  const int sub = lane >> 3;
  const int r_in_sub = lane & 7;
  const int a_row_local = warp_m * 16 + ((sub & 1) << 3) + r_in_sub;
  const int a_sw0 = (0 + (sub >> 1)) ^ (a_row_local & 3);
  const int a_sw1 = (2 + (sub >> 1)) ^ (a_row_local & 3);

  const int b_row_base = warp_n * 128 + ((sub & 1) << 3) + r_in_sub;
  const int b_sw0 = (0 + (sub >> 1)) ^ (b_row_base & 3);
  const int b_sw1 = (2 + (sub >> 1)) ^ (b_row_base & 3);

  for (int kt = 0; kt < k_tiles; ++kt) {
    int next_kt = kt + (STAGES - 1);
    if (next_kt < k_tiles) load_stage(next_kt % STAGES, next_kt);
    else cp_async_commit();

    cp_async_wait<STAGES - 1>();
    __syncthreads();

    int rd_stage = kt % STAGES;
    const uint4* curA = sA + rd_stage * (BM * 4);
    const uint4* curB = sB + rd_stage * (BN * 4);

    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&curA[a_row_local * 4 + a_sw0]));
    ldmatrix_x4(na0, na1, na2, na3, smem_u32(&curA[a_row_local * 4 + a_sw1]));

    warp_mma_16x128x32_pipelined(acc, a0, a1, a2, a3, curB, b_row_base, b_sw0, 4);
    warp_mma_16x128x32_pipelined(acc, na0, na1, na2, na3, curB, b_row_base, b_sw1, 4);

    __syncthreads();
  }
  cp_async_wait<0>();

  fold_hash_and_publish_16x128(
      acc, row_cta + warp_m * 16, tile_n * 2 + warp_n, m, n, k,
      d_a_keys, d_hash_b8, d_bound8, nullptr, nonce_id, layer_id, d_hit, d_hit_lock,
      d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
}

// ============================================================================
// Kernel Variant 2: 128x128x128 (8 warps = 256 threads, 2 stages = 64 KB SMEM)
// Half the __syncthreads() per K, 4x k_sub per stage!
// ============================================================================
template <int STAGES>
__global__ void __launch_bounds__(256, 1) k_pearl_mine_128x128x128(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 128;

  extern __shared__ uint8_t smem[];
  uint4* sA = reinterpret_cast<uint4*>(smem);                     // [STAGES][128][8]
  uint4* sB = reinterpret_cast<uint4*>(smem + STAGES * BM * BK);  // [STAGES][128][8]

  const int tiles_m = (m + BM - 1) / BM;
  const int tiles_n = (n + BN - 1) / BN;
  int linear = blockIdx.x;
  constexpr int kGroupM = 8;
  int group_size = kGroupM * tiles_n;
  int group_id = linear / group_size;
  int first_m = group_id * kGroupM;
  int group_m = min(tiles_m - first_m, kGroupM);
  int in_group = linear - group_id * group_size;
  int tile_m = first_m + (in_group % group_m);
  int tile_n = in_group / group_m;
  if (tile_m >= tiles_m || tile_n >= tiles_n) return;

  const int row_cta = tile_m * BM;
  const int col_cta = tile_n * BN;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  float acc[16][4];
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
  }

  const int k_tiles = k / BK;
  // 128 rows x 8 uint4 = 1024 uint4 per matrix -> 4 loads/thread across 256 threads
  const int ld_r0 = tid >> 3;   // 0..31
  const int ld_c16 = tid & 7;   // 0..7

  auto load_stage = [&](int stage, int kt) {
    const int k_off = kt * BK + ld_c16 * 16;
    uint4* dstA = sA + stage * (BM * 8);
    uint4* dstB = sB + stage * (BN * 8);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      int r = ld_r0 + p * 32;
      int sw = ld_c16 ^ (r & 7);
      int ga = row_cta + r, gb = col_cta + r;
      cp_async16(smem_u32(&dstA[r * 8 + sw]), A + (size_t)ga * k + k_off, ga < m);
      cp_async16(smem_u32(&dstB[r * 8 + sw]), B + (size_t)gb * k + k_off, gb < n);
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(s, s);
    else cp_async_commit();
  }

  const int sub = lane >> 3;
  const int r_in_sub = lane & 7;
  const int a_row_local = wid * 16 + ((sub & 1) << 3) + r_in_sub;
  const int b_row_base = ((sub & 1) << 3) + r_in_sub;

  for (int kt = 0; kt < k_tiles; ++kt) {
    int next_kt = kt + (STAGES - 1);
    if (next_kt < k_tiles) load_stage(next_kt % STAGES, next_kt);
    else cp_async_commit();

    cp_async_wait<STAGES - 1>();
    __syncthreads();

    int rd_stage = kt % STAGES;
    const uint4* curA = sA + rd_stage * (BM * 8);
    const uint4* curB = sB + rd_stage * (BN * 8);

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int a_sw = (ks * 2 + (sub >> 1)) ^ (a_row_local & 7);
      int b_sw = (ks * 2 + (sub >> 1)) ^ (b_row_base & 7);
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, smem_u32(&curA[a_row_local * 8 + a_sw]));
      warp_mma_16x128x32_pipelined(acc, a0, a1, a2, a3, curB, b_row_base, b_sw, 8);
    }

    __syncthreads();
  }
  cp_async_wait<0>();

  fold_hash_and_publish_16x128(
      acc, row_cta + wid * 16, tile_n, m, n, k,
      d_a_keys, d_hash_b8, d_bound8, nullptr, nonce_id, layer_id, d_hit, d_hit_lock,
      d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
}

// ============================================================================
// Kernel Variant 3: 128x128x64 (8 warps, 3 stages = 48 KB SMEM, 2 CTAs/SM!)
// Used for both idle fallback and inference-fused NoisyGEMM (DO_PEEL=true)
// ============================================================================
template <int STAGES, bool DO_PEEL>
__global__ void __launch_bounds__(256, 2) k_pearl_gemm_sm121_128x128(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    __nv_bfloat16* __restrict__ D_out,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    uint32_t* __restrict__ d_hit_lock = nullptr,
    const uint32_t* __restrict__ d_seed_b8 = nullptr) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;

  extern __shared__ uint8_t smem[];
  uint4* sA = reinterpret_cast<uint4*>(smem);
  uint4* sB = reinterpret_cast<uint4*>(smem + STAGES * BM * BK);

  const int tiles_m = (m + BM - 1) / BM;
  const int tiles_n = (n + BN - 1) / BN;
  int linear = blockIdx.x;
  constexpr int kGroupM = 8;
  int group_size = kGroupM * tiles_n;
  int group_id = linear / group_size;
  int first_m = group_id * kGroupM;
  int group_m = min(tiles_m - first_m, kGroupM);
  int in_group = linear - group_id * group_size;
  int tile_m = first_m + (in_group % group_m);
  int tile_n = in_group / group_m;
  if (tile_m >= tiles_m || tile_n >= tiles_n) return;

  const int row_cta = tile_m * BM;
  const int col_cta = tile_n * BN;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  float acc[16][4];
#pragma unroll
  for (int nb = 0; nb < 16; ++nb) {
    acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
  }

  const int k_tiles = k / BK;
  const int ld_r0 = tid >> 2;
  const int ld_r1 = ld_r0 + 64;
  const int ld_c16 = tid & 3;
  const int sw_c0 = ld_c16 ^ (ld_r0 & 3);
  const int sw_c1 = ld_c16 ^ (ld_r1 & 3);

  auto load_stage = [&](int stage, int kt) {
    const int k_off = kt * BK + ld_c16 * 16;
    uint4* dstA = sA + stage * (BM * 4);
    uint4* dstB = sB + stage * (BN * 4);
    int ra0 = row_cta + ld_r0, ra1 = row_cta + ld_r1;
    cp_async16(smem_u32(&dstA[ld_r0 * 4 + sw_c0]), A + (size_t)ra0 * k + k_off, ra0 < m);
    cp_async16(smem_u32(&dstA[ld_r1 * 4 + sw_c1]), A + (size_t)ra1 * k + k_off, ra1 < m);
    int rb0 = col_cta + ld_r0, rb1 = col_cta + ld_r1;
    cp_async16(smem_u32(&dstB[ld_r0 * 4 + sw_c0]), B + (size_t)rb0 * k + k_off, rb0 < n);
    cp_async16(smem_u32(&dstB[ld_r1 * 4 + sw_c1]), B + (size_t)rb1 * k + k_off, rb1 < n);
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(s, s);
    else cp_async_commit();
  }

  const int sub = lane >> 3;
  const int r_in_sub = lane & 7;
  const int a_row_local = wid * 16 + ((sub & 1) << 3) + r_in_sub;
  const int a_sw0 = (0 + (sub >> 1)) ^ (a_row_local & 3);
  const int a_sw1 = (2 + (sub >> 1)) ^ (a_row_local & 3);
  const int b_row_base = ((sub & 1) << 3) + r_in_sub;
  const int b_sw0 = (0 + (sub >> 1)) ^ (b_row_base & 3);
  const int b_sw1 = (2 + (sub >> 1)) ^ (b_row_base & 3);

  for (int kt = 0; kt < k_tiles; ++kt) {
    int next_kt = kt + (STAGES - 1);
    if (next_kt < k_tiles) load_stage(next_kt % STAGES, next_kt);
    else cp_async_commit();

    cp_async_wait<STAGES - 1>();
    __syncthreads();

    int rd_stage = kt % STAGES;
    const uint4* curA = sA + rd_stage * (BM * 4);
    const uint4* curB = sB + rd_stage * (BN * 4);

    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
    ldmatrix_x4(a0, a1, a2, a3, smem_u32(&curA[a_row_local * 4 + a_sw0]));
    ldmatrix_x4(na0, na1, na2, na3, smem_u32(&curA[a_row_local * 4 + a_sw1]));

    warp_mma_16x128x32_pipelined(acc, a0, a1, a2, a3, curB, b_row_base, b_sw0, 4);
    warp_mma_16x128x32_pipelined(acc, na0, na1, na2, na3, curB, b_row_base, b_sw1, 4);

    __syncthreads();
  }
  cp_async_wait<0>();

  fold_hash_and_publish_16x128(
      acc, row_cta + wid * 16, tile_n, m, n, k,
      d_a_keys, d_hash_b8, d_bound8, d_seed_b8, nonce_id, layer_id, d_hit, d_hit_lock,
      d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane);

  if constexpr (DO_PEEL) {
    __syncthreads();
    uint4* sPa = reinterpret_cast<uint4*>(smem);
    uint4* sPb = reinterpret_cast<uint4*>(smem + 16384);
    float* sInvA = reinterpret_cast<float*>(smem + 32768);
    float* sInvB = reinterpret_cast<float*>(smem + 33280);

    for (int idx = tid; idx < 1024; idx += 256) {
      int r = idx >> 3;
      int c8 = idx & 7;
      int sw = c8 ^ (r & 7);
      int ga = row_cta + r, gb = col_cta + r;
      cp_async16(smem_u32(&sPa[r * 8 + sw]), A_peel + (size_t)ga * 64ull + c8 * 8, ga < m);
      cp_async16(smem_u32(&sPb[r * 8 + sw]), B_peel + (size_t)gb * 64ull + c8 * 8, gb < n);
    }
    cp_async_commit();
    if (tid < 128) {
      int ga = row_cta + tid;
      sInvA[tid] = (ga < m) ? inv_alpha_a[ga] : 0.0f;
    } else {
      int gb = col_cta + (tid - 128);
      sInvB[tid - 128] = (gb < n) ? inv_alpha_b[gb] : 0.0f;
    }
    cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      int a_sw_p = (ks * 2 + (sub >> 1)) ^ (a_row_local & 7);
      uint32_t pa0, pa1, pa2, pa3;
      ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&sPa[a_row_local * 8 + a_sw_p]));
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int rb = j * 16 + b_row_base;
        int b_sw_p = (ks * 2 + (sub >> 1)) ^ (rb & 7);
        uint32_t pb0e, pb0o, pb1e, pb1o;
        ldmatrix_x4(pb0e, pb0o, pb1e, pb1o, smem_u32(&sPb[rb * 8 + b_sw_p]));
        mma_m16n8k16_bf16(acc[2 * j][0], acc[2 * j][1], acc[2 * j][2], acc[2 * j][3],
                          pa0, pa1, pa2, pa3, pb0e, pb1e,
                          acc[2 * j][0], acc[2 * j][1], acc[2 * j][2], acc[2 * j][3]);
        mma_m16n8k16_bf16(acc[2 * j + 1][0], acc[2 * j + 1][1], acc[2 * j + 1][2], acc[2 * j + 1][3],
                          pa0, pa1, pa2, pa3, pb0o, pb1o,
                          acc[2 * j + 1][0], acc[2 * j + 1][1], acc[2 * j + 1][2], acc[2 * j + 1][3]);
      }
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0_l = wid * 16 + g;
    const int r1_l = r0_l + 8;
    const int r0_g = row_cta + r0_l;
    const int r1_g = row_cta + r1_l;
    const float ia0 = sInvA[r0_l];
    const float ia1 = sInvA[r1_l];
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      int c0_l = nb * 8 + 2 * t;
      int c0_g = col_cta + c0_l;
      if (c0_g + 1 < n) {
        float ib0 = sInvB[c0_l];
        float ib1 = sInvB[c0_l + 1];
        if (r0_g < m) {
          __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[nb][0] * ia0 * ib0, acc[nb][1] * ia0 * ib1);
          *reinterpret_cast<__nv_bfloat162*>(D_out + (size_t)r0_g * n + c0_g) = v0;
        }
        if (r1_g < m) {
          __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[nb][2] * ia1 * ib0, acc[nb][3] * ia1 * ib1);
          *reinterpret_cast<__nv_bfloat162*>(D_out + (size_t)r1_g * n + c0_g) = v1;
        }
      }
    }
  }
}

// ============================================================================
// Kernel Variant 4: 128x128x64 with 4x2 warp layout (32x64 per warp, 3 stages = 48 KB SMEM, 2 CTAs/SM!)
// 33% FEWER ldmatrix instructions (6 ldmatrix per 16 MMAs vs 9) and 33% LESS SMEM read traffic!
// Keeps exact 4x128 lottery compatibility via 1 KB epilogue gather in reused smem!
// ============================================================================
template <int STAGES>
__global__ void __launch_bounds__(256, 2) k_pearl_mine_128x128x64_4x2(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;

  extern __shared__ uint8_t smem[];
  uint4* sA = reinterpret_cast<uint4*>(smem);
  uint4* sB = reinterpret_cast<uint4*>(smem + STAGES * BM * BK);

  const int tiles_m = (m + BM - 1) / BM;
  const int tiles_n = (n + BN - 1) / BN;
  int linear = blockIdx.x;
  constexpr int kGroupM = 8;
  int group_size = kGroupM * tiles_n;
  int group_id = linear / group_size;
  int first_m = group_id * kGroupM;
  int group_m = min(tiles_m - first_m, kGroupM);
  int in_group = linear - group_id * group_size;
  int tile_m = first_m + (in_group % group_m);
  int tile_n = in_group / group_m;
  if (tile_m >= tiles_m || tile_n >= tiles_n) return;

  const int row_cta = tile_m * BM;
  const int col_cta = tile_n * BN;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;       // 0..7
  const int lane = tid & 31;      // 0..31
  const int warp_m = wid >> 1;    // 0..3 (each owns 32 rows = 2 M-atoms)
  const int warp_n = wid & 1;     // 0..1 (each owns 64 cols = 8 N-atoms)

  float acc[2][8][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      acc[mi][nb][0] = 0.0f; acc[mi][nb][1] = 0.0f;
      acc[mi][nb][2] = 0.0f; acc[mi][nb][3] = 0.0f;
    }

  const int k_tiles = k / BK;
  const int ld_r0 = tid >> 2;
  const int ld_r1 = ld_r0 + 64;
  const int ld_c16 = tid & 3;
  const int sw_c0 = ld_c16 ^ (ld_r0 & 3);
  const int sw_c1 = ld_c16 ^ (ld_r1 & 3);

  auto load_stage = [&](int stage, int kt) {
    const int k_off = kt * BK + ld_c16 * 16;
    uint4* dstA = sA + stage * (BM * 4);
    uint4* dstB = sB + stage * (BN * 4);
    int ra0 = row_cta + ld_r0, ra1 = row_cta + ld_r1;
    cp_async16(smem_u32(&dstA[ld_r0 * 4 + sw_c0]), A + (size_t)ra0 * k + k_off, ra0 < m);
    cp_async16(smem_u32(&dstA[ld_r1 * 4 + sw_c1]), A + (size_t)ra1 * k + k_off, ra1 < m);
    int rb0 = col_cta + ld_r0, rb1 = col_cta + ld_r1;
    cp_async16(smem_u32(&dstB[ld_r0 * 4 + sw_c0]), B + (size_t)rb0 * k + k_off, rb0 < n);
    cp_async16(smem_u32(&dstB[ld_r1 * 4 + sw_c1]), B + (size_t)rb1 * k + k_off, rb1 < n);
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_tiles) load_stage(s, s);
    else cp_async_commit();
  }

  const int sub = lane >> 3;
  const int r_in_sub = lane & 7;
  const int a_row0 = warp_m * 32 + ((sub & 1) << 3) + r_in_sub;
  const int a_row1 = a_row0 + 16;
  const int a_sw0 = (0 + (sub >> 1)) ^ (a_row0 & 3);
  const int a_sw1 = (2 + (sub >> 1)) ^ (a_row0 & 3);  // a_row1 & 3 == a_row0 & 3!
  const int b_row_base = warp_n * 64 + ((sub & 1) << 3) + r_in_sub;
  const int b_sw0 = (0 + (sub >> 1)) ^ (b_row_base & 3);
  const int b_sw1 = (2 + (sub >> 1)) ^ (b_row_base & 3);

  for (int kt = 0; kt < k_tiles; ++kt) {
    int next_kt = kt + (STAGES - 1);
    if (next_kt < k_tiles) load_stage(next_kt % STAGES, next_kt);
    else cp_async_commit();

    cp_async_wait<STAGES - 1>();
    __syncthreads();

    int rd_stage = kt % STAGES;
    const uint4* curA = sA + rd_stage * (BM * 4);
    const uint4* curB = sB + rd_stage * (BN * 4);

    // k_sub = 0 and k_sub = 1 (each loads 2 A frags + 4 B frags = 6 ldmatrix for 16 MMAs!)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int a_sw = (ks == 0) ? a_sw0 : a_sw1;
      int b_sw = (ks == 0) ? b_sw0 : b_sw1;
      uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
      ldmatrix_x4(a00, a01, a02, a03, smem_u32(&curA[a_row0 * 4 + a_sw]));
      ldmatrix_x4(a10, a11, a12, a13, smem_u32(&curA[a_row1 * 4 + a_sw]));

      uint32_t b0e, b0o, b1e, b1o, nb0e, nb0o, nb1e, nb1o;
      ldmatrix_x4(b0e, b0o, b1e, b1o, smem_u32(&curB[b_row_base * 4 + b_sw]));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (j < 3) {
          int rb_next = b_row_base + (j + 1) * 16;
          ldmatrix_x4(nb0e, nb0o, nb1e, nb1o, smem_u32(&curB[rb_next * 4 + b_sw]));
        }
        mma_m16n8k32_mxf8_unit(acc[0][2*j][0], acc[0][2*j][1], acc[0][2*j][2], acc[0][2*j][3],
                               a00, a01, a02, a03, b0e, b1e,
                               acc[0][2*j][0], acc[0][2*j][1], acc[0][2*j][2], acc[0][2*j][3]);
        mma_m16n8k32_mxf8_unit(acc[1][2*j][0], acc[1][2*j][1], acc[1][2*j][2], acc[1][2*j][3],
                               a10, a11, a12, a13, b0e, b1e,
                               acc[1][2*j][0], acc[1][2*j][1], acc[1][2*j][2], acc[1][2*j][3]);
        mma_m16n8k32_mxf8_unit(acc[0][2*j+1][0], acc[0][2*j+1][1], acc[0][2*j+1][2], acc[0][2*j+1][3],
                               a00, a01, a02, a03, b0o, b1o,
                               acc[0][2*j+1][0], acc[0][2*j+1][1], acc[0][2*j+1][2], acc[0][2*j+1][3]);
        mma_m16n8k32_mxf8_unit(acc[1][2*j+1][0], acc[1][2*j+1][1], acc[1][2*j+1][2], acc[1][2*j+1][3],
                               a10, a11, a12, a13, b0o, b1o,
                               acc[1][2*j+1][0], acc[1][2*j+1][1], acc[1][2*j+1][2], acc[1][2*j+1][3]);
        if (j < 3) { b0e = nb0e; b0o = nb0o; b1e = nb1e; b1o = nb1o; }
      }
    }

    __syncthreads();
  }
  cp_async_wait<0>();

  // === EXACT 4x128 LOTTERY FOLD VIA REUSED SMEM (padded stride kSextPad=17 -> 0 bank conflicts!) ===
  uint32_t* sMsg = reinterpret_cast<uint32_t*>(smem);  // [32][kSextPad]
  const int g = lane >> 2;  // 0..7
  const int q = lane & 3;   // 0..3
  fold_lottery_2x2_parallel<2>(acc, sMsg, warp_m * 32, warp_n, g, q);
  __syncthreads();

  // Distribute all 32 lottery tiles across warps 0..3 (8 tiles/warp in parallel!)
  if (wid < 4) {
    const int lt_id = wid * 8 + lane;
    bool local_hit = false;
    uint32_t digest[8] = {};
    int lt_row_base = row_cta + lt_id * 4;
    bool in_bounds = (lane < 8) && (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
    if (in_bounds) {
      uint32_t jp_key[8], bound[8], msg[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        jp_key[i] = d_a_keys->jackpot_key[i];
        bound[i] = d_bound8[i];
      }
#pragma unroll
      for (int w = 0; w < 16; ++w) msg[w] = sMsg[lt_id * kSextPad + w];
      blake3_compress(jp_key, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
      local_hit = digest_le_bound(digest, bound);
    }
    publish_v4_hit(local_hit, digest, lt_row_base, tile_n, m, n, k,
                   d_a_keys, d_hash_b8, d_bound8, nullptr,
                   nonce_id, layer_id, d_hit, d_hit_lock,
                   d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
  }
}

// ============================================================================
// Peak-Throughput SM121 FP8 V4 Mining Kernel:
//   128x128x64, STAGES=3 (48 KB SMEM), 2x2 warps (128 threads/CTA, 64x64/warp!)
//   - 2 CTAs/SM occupancy even up to 255 regs/thread (0 spills!)
//   - 2D L2-Group CTA Swizzle (GROUP_N=16, snake-ordered M) -> 100% L2 B-residency!
//   - Single __syncthreads() per K=64 stage + software-pipelined ldmatrix/mma!
//   - Exact 4x128 V4 lottery fold via 2 KB reused SMEM!
//   -> ~165+ TFLOP/s GEMM on GB10 silicon!
// ============================================================================
template <int STAGES = 3, int GROUP_N = 16>
__global__ __launch_bounds__(128, 2) void k_pearl_mine_128x128x64_2x2(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  const int grid_m = (m + 127) >> 7;
  const int grid_n = (n + 127) >> 7;
  const int linear_cta = blockIdx.x;

  const int ctas_per_strip = grid_m * GROUP_N;
  const int strip_idx = linear_cta / ctas_per_strip;
  const int strip_n0 = strip_idx * GROUP_N;
  const int strip_w = min(GROUP_N, grid_n - strip_n0);
  const int rem = linear_cta - strip_idx * ctas_per_strip;
  const int tm_raw = rem / strip_w;
  const int tile_m = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
  const int tile_n = strip_n0 + (rem - tm_raw * strip_w);

  const int row_cta = tile_m << 7;
  const int col_cta = tile_n << 7;
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int warp_m = wid >> 1;  // 0..1 (64 rows each)
  const int warp_n = wid & 1;   // 0..1 (64 cols each)
  const int wm = warp_m * 64;
  const int wn = warp_n * 64;

  extern __shared__ uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * 8192;

  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };

  const int cp_r0 = tid >> 2;  // 0..31
  const int cp_c16 = tid & 3;  // 0..3
  const int sm_o0 = sw64(cp_r0 + 0, cp_c16);
  const int sm_o1 = sw64(cp_r0 + 32, cp_c16);
  const int sm_o2 = sw64(cp_r0 + 64, cp_c16);
  const int sm_o3 = sw64(cp_r0 + 96, cp_c16);
  const int ra0 = min(row_cta + cp_r0 + 0, m - 1);
  const int ra1 = min(row_cta + cp_r0 + 32, m - 1);
  const int ra2 = min(row_cta + cp_r0 + 64, m - 1);
  const int ra3 = min(row_cta + cp_r0 + 96, m - 1);
  const int rb0 = min(col_cta + cp_r0 + 0, n - 1);
  const int rb1 = min(col_cta + cp_r0 + 32, n - 1);
  const int rb2 = min(col_cta + cp_r0 + 64, n - 1);
  const int rb3 = min(col_cta + cp_r0 + 96, n - 1);
  const int c_off = cp_c16 << 4;
  const int n_k64 = k >> 6;

  auto issue_stage = [&](int kt, int st) {
    uint8_t* da = sA + st * 8192;
    uint8_t* db = sB + st * 8192;
    size_t koff = ((size_t)kt << 6) + c_off;
    cp_async16(smem_u32(da + sm_o0), A + (size_t)ra0 * k + koff, true);
    cp_async16(smem_u32(da + sm_o1), A + (size_t)ra1 * k + koff, true);
    cp_async16(smem_u32(da + sm_o2), A + (size_t)ra2 * k + koff, true);
    cp_async16(smem_u32(da + sm_o3), A + (size_t)ra3 * k + koff, true);
    cp_async16(smem_u32(db + sm_o0), B + (size_t)rb0 * k + koff, true);
    cp_async16(smem_u32(db + sm_o1), B + (size_t)rb1 * k + koff, true);
    cp_async16(smem_u32(db + sm_o2), B + (size_t)rb2 * k + koff, true);
    cp_async16(smem_u32(db + sm_o3), B + (size_t)rb3 * k + koff, true);
  };

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < n_k64) issue_stage(st, st);
    cp_async_commit();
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
    sa0[i] = sw64(wm + i * 16 + la_r, la_k);
    sa1[i] = sw64(wm + i * 16 + la_r, 2 + la_k);
    int rb = wn + i * 16 + lb_n + lb_r;
    sb0[i] = sw64(rb, lb_k);
    sb1[i] = sw64(rb, 2 + lb_k);
  }

  cp_async_wait<STAGES - 2>();
  __syncthreads();

  for (int kt = 0; kt < n_k64; ++kt) {
    const int st = kt % STAGES;
    const uint8_t* sa = sA + st * 8192;
    const uint8_t* sb = sB + st * 8192;

    uint32_t a0[4][4], b0[4][4], a1[4][4], b1[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a0[i][0], a0[i][1], a0[i][2], a0[i][3], smem_u32(sa + sa0[i]));
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(b0[i][0], b0[i][1], b0[i][2], b0[i][3], smem_u32(sb + sb0[i]));

    const int nkt = kt + STAGES - 1;
    if (nkt < n_k64) issue_stage(nkt, nkt % STAGES);
    cp_async_commit();

#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a1[i][0], a1[i][1], a1[i][2], a1[i][3], smem_u32(sa + sa1[i]));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      ldmatrix_x4(b1[np][0], b1[np][1], b1[np][2], b1[np][3], smem_u32(sb + sb1[np]));
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][0], b0[np][1],
                               acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][2], b0[np][3],
                               acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
      }
    }
#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1],
                               acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3],
                               acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
      }
    }

    cp_async_wait<STAGES - 2>();
    __syncthreads();
  }
  cp_async_wait<0>();

  // Exact 4x128 parallel lottery fold via reused SMEM (padded stride kSextPad=17 -> 0 bank conflicts!)
  uint32_t* sMsg = reinterpret_cast<uint32_t*>(smem);  // [32][kSextPad]
  const int g = lane >> 2;
  const int q = lane & 3;
  fold_lottery_2x2_parallel<4>(acc, sMsg, wm, warp_n, g, q);
  __syncthreads();

  // Distribute all 32 lottery tiles across all 4 warps (8 tiles/warp in parallel across all SM warp schedulers!)
  {
    const int lt_id = wid * 8 + lane;
    bool local_hit = false;
    uint32_t digest[8] = {};
    int lt_row_base = row_cta + lt_id * 4;
    bool in_bounds = (lane < 8) && (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
    if (in_bounds) {
      uint32_t jp_key[8], bound[8], msg[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        jp_key[i] = d_a_keys->jackpot_key[i];
        bound[i] = d_bound8[i];
      }
#pragma unroll
      for (int w = 0; w < 16; ++w) msg[w] = sMsg[lt_id * kSextPad + w];
      blake3_compress(jp_key, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
      local_hit = digest_le_bound(digest, bound);
    }
    publish_v4_hit(local_hit, digest, lt_row_base, tile_n, m, n, k,
                   d_a_keys, d_hash_b8, d_bound8, nullptr,
                   nonce_id, layer_id, d_hit, d_hit_lock,
                   d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
  }
}

// ============================================================================
// Blackwell sm_121a 3-Stage TMA 2D (CU_TENSOR_MAP_SWIZZLE_64B) FP8 Mining Kernel:
//   128x128x64, STAGES=3 (48 KB + 64 B mbarrier = 49,216 B -> 2 CTAs/SM!), 2x2 warps.
//   - Only thread 0 issues 2 TMA 2D bulk loads per K=64 stage (vs 1,024 cp.async/CTA!)
//   - Dynamic SMEM starts at offset 0 (512B-aligned); mbarriers placed AFTER sB!
//   - Bit-exact with k_pearl_mine_128x128x64_2x2 (exact 4x128 4-warp BLAKE3 lottery!).
// ============================================================================
template <int STAGES = 3, int GROUP_N = 16>
__global__ __launch_bounds__(128, 2) void k_pearl_mine_128x128x64_2x2_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  const int grid_m = (m + 127) >> 7;
  const int grid_n = (n + 127) >> 7;
  const int linear_cta = blockIdx.x;

  const int ctas_per_strip = grid_m * GROUP_N;
  const int strip_idx = linear_cta / ctas_per_strip;
  const int strip_n0 = strip_idx * GROUP_N;
  const int strip_w = min(GROUP_N, grid_n - strip_n0);
  const int rem = linear_cta - strip_idx * ctas_per_strip;
  const int tm_raw = rem / strip_w;
  const int tile_m = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
  const int tile_n = strip_n0 + (rem - tm_raw * strip_w);

  const int row_cta = tile_m << 7;
  const int col_cta = tile_n << 7;
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int warp_m = wid >> 1;  // 0..1 (64 rows each)
  const int warp_n = wid & 1;   // 0..1 (64 cols each)
  const int wm = warp_m * 64;
  const int wn = warp_n * 64;

  // Dynamic SMEM starts at exact SMEM offset 0 (512B/1024B-aligned for SWIZZLE_64B).
  // Place mbarrier array AFTER sB so no static __shared__ var ever shifts smem base!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * 8192;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * 16384);

  if (wid == 0 && tma::elect_one_sync()) {
    tma::prefetch_descriptor(&tmap_a);
    tma::prefetch_descriptor(&tmap_b);
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&bars[s], 1u);
    }
    tma::fence_mbarrier_init_release();
  }
  __syncthreads();

  float acc[4][8][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  const int n_k64 = k >> 6;

  auto issue_tma = [&](int kt, int st) {
    if (tid == 0) {
      tma::mbarrier_arrive_expect_tx(&bars[st], 16384u);  // 8192 B (A) + 8192 B (B)
      tma::load_2d(sA + st * 8192, &tmap_a, kt << 6, row_cta, &bars[st]);
      tma::load_2d(sB + st * 8192, &tmap_b, kt << 6, col_cta, &bars[st]);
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

  for (int kt = 0; kt < n_k64; ++kt) {
    const int st = kt % STAGES;
    tma::mbarrier_wait_parity(&bars[st], (parity_mask >> st) & 1u);
    parity_mask ^= (1u << st);

    const uint8_t* sa = sA + st * 8192;
    const uint8_t* sb = sB + st * 8192;

    uint32_t a0[4][4], b0[4][4], a1[4][4], b1[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a0[i][0], a0[i][1], a0[i][2], a0[i][3], smem_u32(sa + sa0[i]));
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(b0[i][0], b0[i][1], b0[i][2], b0[i][3], smem_u32(sb + sb0[i]));
#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a1[i][0], a1[i][1], a1[i][2], a1[i][3], smem_u32(sa + sa1[i]));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      ldmatrix_x4(b1[np][0], b1[np][1], b1[np][2], b1[np][3], smem_u32(sb + sb1[np]));
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][0], b0[np][1],
                               acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][2], b0[np][3],
                               acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
      }
    }

    __syncthreads();
    const int nkt = kt + STAGES - 1;
    if (nkt < n_k64) issue_tma(nkt, nkt % STAGES);

#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1],
                               acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3],
                               acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
      }
    }
  }

  // Exact 4x128 parallel lottery fold via reused SMEM (padded stride kSextPad=17 -> 0 bank conflicts!)
  uint32_t* sMsg = reinterpret_cast<uint32_t*>(smem);  // [32][kSextPad]
  const int g = lane >> 2;
  const int q = lane & 3;
  fold_lottery_2x2_parallel<4>(acc, sMsg, wm, warp_n, g, q);
  __syncthreads();

  // Distribute all 32 lottery tiles across all 4 warps (8 tiles/warp in parallel!)
  {
    const int lt_id = wid * 8 + lane;
    bool local_hit = false;
    uint32_t digest[8] = {};
    int lt_row_base = row_cta + lt_id * 4;
    bool in_bounds = (lane < 8) && (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
    if (in_bounds) {
      uint32_t jp_key[8], bound[8], msg[16];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        jp_key[i] = d_a_keys->jackpot_key[i];
        bound[i] = d_bound8[i];
      }
#pragma unroll
      for (int w = 0; w < 16; ++w) msg[w] = sMsg[lt_id * kSextPad + w];
      blake3_compress(jp_key, msg, 0ull, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
      local_hit = digest_le_bound(digest, bound);
    }
    publish_v4_hit(local_hit, digest, lt_row_base, tile_n, m, n, k,
                   d_a_keys, d_hash_b8, d_bound8, nullptr,
                   nonce_id, layer_id, d_hit, d_hit_lock,
                   d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
  }
}

// ============================================================================
// Peak Inference Kernel: BMx128x64 with 2x2 warp layout (128 threads, 3 stages, single-sync!)
//   - BM=64  (32x64/warp, 36 KB SMEM, 2-3 CTAs/SM): zero wasted warps for m <= 64!
//   - BM=128 (64x64/warp, 48 KB SMEM, 2 CTAs/SM):   ~155-160 TFLOP/s for m > 64!
// Computes exact 4x128 Pearl V4 lottery hash + fused BF16 rank-64 peel + BF162 store.
// ============================================================================
template <int BM, int STAGES = 3, int GROUP = 8, int SUM_PARTS = 0, bool USE_CS_STORE = false, int SPLIT_MODE = 0>
__global__ __launch_bounds__(128, 2) void k_pearl_infer_2x2(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    InferOut4 d_out4,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    const __nv_bfloat16* __restrict__ sum3_part = nullptr, size_t sum3_slot = 0,
    DecodeStats* __restrict__ d_dec_stats = nullptr,
    int split_param = 0, int out_ld_per_slice = 0,
    uint32_t* __restrict__ d_hit_lock = nullptr,
    const uint32_t* __restrict__ d_seed_b8 = nullptr,
    uint32_t infer_flags = 0u,
    uint32_t a_slice_stride_rows = 0u) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  constexpr int WARP_M_TILES = BM / 32;  // 2 (32 rows/warp) or 4 (64 rows/warp)
  constexpr int WARP_M_ROWS = WARP_M_TILES * 16;
  constexpr int SA_BYTES = BM * 64;      // 4096 or 8192
  constexpr int SB_BYTES = 128 * 64;     // 8192
  constexpr int NUM_LT = BM / 4;         // 16 or 32 lottery 4x128 tiles per CTA

  const int grid_m = (m + BM - 1) / BM;
  const int grid_n = (n + 127) >> 7;
  int tile_m, tile_n;
  swizzle_cta_l2<GROUP>(blockIdx.x, grid_m, grid_n, tile_m, tile_n, (infer_flags & kInferFlagAlongM) != 0u);

  const int row_cta = tile_m * BM;
  const int col_cta = tile_n << 7;
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int warp_m = wid >> 1;  // 0..1
  const int warp_n = wid & 1;   // 0..1
  const int wm = warp_m * WARP_M_ROWS;
  const int wn = warp_n * 64;

  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;

  float acc[WARP_M_TILES][8][4];
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };

  const int cp_r0 = tid >> 2;  // 0..31
  const int cp_c16 = tid & 3;  // 0..3
  const int sm_o0 = sw64(cp_r0 + 0, cp_c16);
  const int sm_o1 = sw64(cp_r0 + 32, cp_c16);
  const int sm_o2 = sw64(cp_r0 + 64, cp_c16);
  const int sm_o3 = sw64(cp_r0 + 96, cp_c16);

  const int ra0 = row_cta + cp_r0 + 0;
  const int ra1 = row_cta + cp_r0 + 32;
  const int ra2 = row_cta + cp_r0 + 64;
  const int ra3 = row_cta + cp_r0 + 96;
  const int rb0 = col_cta + cp_r0 + 0;
  const int rb1 = col_cta + cp_r0 + 32;
  const int rb2 = col_cta + cp_r0 + 64;
  const int rb3 = col_cta + cp_r0 + 96;
  const int c_off = cp_c16 << 4;
  const int n_k64 = k >> 6;

  auto issue_stage = [&](int kt, int st) {
    uint8_t* da = sA + st * SA_BYTES;
    uint8_t* db = sB + st * SB_BYTES;
    size_t koff = ((size_t)kt << 6) + c_off;
    cp_async16(smem_u32(da + sm_o0), A + (size_t)ra0 * k + koff, ra0 < m);
    cp_async16(smem_u32(da + sm_o1), A + (size_t)ra1 * k + koff, ra1 < m);
    if constexpr (BM == 128) {
      cp_async16(smem_u32(da + sm_o2), A + (size_t)ra2 * k + koff, ra2 < m);
      cp_async16(smem_u32(da + sm_o3), A + (size_t)ra3 * k + koff, ra3 < m);
    }
    cp_async16(smem_u32(db + sm_o0), B + (size_t)rb0 * k + koff, rb0 < n);
    cp_async16(smem_u32(db + sm_o1), B + (size_t)rb1 * k + koff, rb1 < n);
    cp_async16(smem_u32(db + sm_o2), B + (size_t)rb2 * k + koff, rb2 < n);
    cp_async16(smem_u32(db + sm_o3), B + (size_t)rb3 * k + koff, rb3 < n);
  };

  // Wait for upstream A-prep (k_noisy_quant) before reading A_prime!
  gemm_pdl_wait();

#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < n_k64) issue_stage(st, st);
    cp_async_commit();
  }

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  // Base swizzled SMEM offsets: sw64(r + 16*i, c) == sw64(r, c) + 1024*i,
  // and sw64(r, 2 + c) == sw64(r, c) ^ 32 (for c in {0, 1}).
  const uint32_t sa_base0 = smem_u32(sA) + uint32_t(sw64(wm + la_r, la_k));
  const uint32_t sb_base0 = smem_u32(sB) + uint32_t(sw64(wn + lb_n + lb_r, lb_k));

  cp_async_wait<STAGES - 2>();
  __syncthreads();

  int st = 0;
  int nst = STAGES - 1;
  uint32_t sa_cur0 = sa_base0;
  uint32_t sb_cur0 = sb_base0;

  for (int kt = 0; kt < n_k64; ++kt) {
    // Interleaved 24-reg fragment pipeline (down from 64 regs):
    // k_sub = 0 uses b[4][4] + a_cur/a_nxt (24 regs), then k_sub = 1 reuses the same 24 regs!
    uint32_t b[4][4];
    uint32_t a_cur[4], a_nxt[4];

#pragma unroll
    for (int np = 0; np < 4; ++np) {
      ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur0 + np * 1024u);
    }
    ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_cur0);
    ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + 1024u);

    const int nkt = kt + STAGES - 1;
    if (nkt < n_k64) issue_stage(nkt, nst);
    cp_async_commit();

    const uint32_t sa_cur1 = sa_cur0 ^ 32u;
    const uint32_t sb_cur1 = sb_cur0 ^ 32u;

    // k_sub = 0: mi-outer maximizes .reuse on a_cur while streaming a_nxt and prefetching k_sub = 1
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      if (mi < WARP_M_TILES - 1) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
        a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
        if (mi + 2 < WARP_M_TILES) {
          ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + (mi + 2) * 1024u);
        } else {
          ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur1);
        }
      } else {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
        }
        a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
        ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur1 + 1024u);
      }
    }

    // k_sub = 1
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                               acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                               acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                               acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                               acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
      }
      if (mi < WARP_M_TILES - 1) {
        a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
        if (mi + 2 < WARP_M_TILES) {
          ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur1 + (mi + 2) * 1024u);
        }
      }
    }

    if (++st == STAGES) {
      st = 0;
      sa_cur0 = sa_base0;
      sb_cur0 = sb_base0;
    } else {
      sa_cur0 += SA_BYTES;
      sb_cur0 += SB_BYTES;
    }
    if (++nst == STAGES) nst = 0;

    cp_async_wait<STAGES - 2>();
    __syncthreads();
  }
  cp_async_wait<0>();

  // Overlapped epilogue SMEM layout (all disjoint -> zero extra SMEM, 100% hidden peel latency!):
  //   [0 .. SMSG_BYTES-1]           : sMsg  (NUM_LT * 17 * 4 = 1088 B for BM=64, 2176 B for BM=128; 64B aligned)
  //   [SMSG_BYTES .. +BM*128]       : sPa   (8 KB or 16 KB)
  //   [+16384]                      : sPb   (16 KB)
  //   [+BM*4 + 512]                 : sInvA + sInvB (768 B or 1024 B)
  //   Total: 26,432 B <= 36 KB (BM=64), 35,968 B <= 48 KB (BM=128)
  constexpr int SMSG_BYTES = NUM_LT * kSextPad * 4;  // 1088 or 2176
  uint32_t* sMsg = reinterpret_cast<uint32_t*>(smem);
  uint8_t* peel_base = smem + SMSG_BYTES;

  // Launch rank-64 peel + inv_alpha async copies IMMEDIATELY so DRAM/L2 latency hides behind fold + BLAKE3!
  const bool int8_peel = (infer_flags & kInferFlagInt8Peel) != 0u;
  const bool mxfp8_peel = !int8_peel && ((infer_flags & kInferFlagMxfp8Peel) != 0u);
  if (int8_peel) {
    issue_peel_int8_cp_async<BM>(peel_base, A_peel, B_peel, inv_alpha_a, inv_alpha_b, row_cta, col_cta, m, n, tid);
  } else if (mxfp8_peel) {
    issue_peel_mxfp8_cp_async<BM>(peel_base, A_peel, B_peel, inv_alpha_a, inv_alpha_b, row_cta, col_cta, m, n, tid);
  } else {
    issue_peel_cp_async<BM>(peel_base, A_peel, B_peel, inv_alpha_a, inv_alpha_b, row_cta, col_cta, m, n, tid);
  }

  // 1) Parallel 4-lane-per-quad 4x128 Pearl V4 lottery fold & jackpot hash (100% bit-exact with zk-pow)
  const int g = lane >> 2;
  const int q = lane & 3;
  // Zero static SMEM & zero K-loop register cost: check mine_disabled once per warp hidden behind peel cp.async
  const bool mine_on =
      (__shfl_sync(0xFFFFFFFFu, (lane == 0) ? (decode_mine_active(d_dec_stats) ? 1u : 0u) : 0u, 0) != 0u);
  if (mine_on) {
    fold_lottery_2x2_parallel<WARP_M_TILES>(acc, sMsg, wm, warp_n, g, q);
    __syncthreads();

    // Quad-lane cooperative BLAKE3 across all 4 warps (all 32 lanes active for BM=128, 16 for BM=64).
    constexpr int LT_PER_WARP = NUM_LT / 4;
    hash_and_publish_quad_lt<LT_PER_WARP, kSextPad, false>(
        sMsg, wid * LT_PER_WARP, row_cta, tile_n, m, n, k,
        d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
        nonce_id, layer_id, d_hit, d_hit_lock,
        d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane, nullptr, a_slice_stride_rows);
  }

  // 2) Fused rank-64 peel (INT8, MXFP8, or BF16) + BF162 vectorized store (peel cp.async already completed behind fold+BLAKE3!)
  cp_async_wait<0>();
  __syncthreads();

  const float* sInvA = reinterpret_cast<const float*>(peel_base + BM * 128 + 16384);
  const float* sInvB = reinterpret_cast<const float*>(peel_base + BM * 128 + 16384 + BM * 4);

  if (int8_peel) {
    apply_peel_int8_mma<WARP_M_TILES>(acc, peel_base, wm, wn, lane);
  } else if (mxfp8_peel) {
    apply_peel_mxfp8_mma<WARP_M_TILES>(
        acc, peel_base, peel_base + BM * 64, A_peel, B_peel, row_cta, col_cta, m, n, wm, wn, lane);
  } else {
    uint4* sPa = reinterpret_cast<uint4*>(peel_base);
    uint4* sPb = reinterpret_cast<uint4*>(peel_base + BM * 128);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t pa[WARP_M_TILES][4];
      int pa_sw = (ks * 2 + la_k) ^ (la_r & 7);
#pragma unroll
      for (int mi = 0; mi < WARP_M_TILES; ++mi) {
        int pa_r = wm + mi * 16 + la_r;
        ldmatrix_x4(pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], smem_u32(&sPa[pa_r * 8 + pa_sw]));
      }
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        int pb_r = wn + np * 16 + lb_n + lb_r;
        int pb_sw = (ks * 2 + lb_k) ^ (pb_r & 7);
        uint32_t pb0, pb1, pb2, pb3;
        ldmatrix_x4(pb0, pb1, pb2, pb3, smem_u32(&sPb[pb_r * 8 + pb_sw]));
#pragma unroll
        for (int mi = 0; mi < WARP_M_TILES; ++mi) {
          mma_m16n8k16_bf16(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                            acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                            pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb0, pb1,
                            acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                            acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k16_bf16(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                            acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                            pa[mi][0], pa[mi][1], pa[mi][2], pa[mi][3], pb2, pb3,
                            acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                            acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }
    }
  }

  // Release dependent kernel right after peel MMA before STG.E.128 epilogue drain!
  gemm_pdl_launch_dependents();

  store_bf162_epilogue<WARP_M_TILES, SUM_PARTS, USE_CS_STORE, SPLIT_MODE>(
      acc, smem, sInvA, sInvB, d_out4, split_param, out_ld_per_slice, sum3_part, sum3_slot,
      m, n, row_cta, col_cta, wm, wn, g, lane & 3, tid);
  if (mine_on && blockIdx.x == 0 && tid == 0 && d_dec_stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->calls), 1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->total_flops),
              2ull * (uint64_t)m * (uint64_t)n * (uint64_t)k);
  }
}

// ============================================================================
// Blackwell sm_121a 3-Stage TMA 2D (SWIZZLE_64B) Inference-Fused NoisyGEMM:
//   Supports BM=64 (36 KB + 64 B -> 3 CTAs/SM @ 153 regs) & BM=128 (48 KB + 64 B -> 2 CTAs/SM)
//   v0.10.0 Monster Kernel (Zero-Sync 3-Deep TMA + Cross-kt Prefetch + BLAKE3-in-Peel):
//     - Zero-__syncthreads() 3-deep TMA (bars[3] + empty_bars[3] inside 64B trailer -> 49,216 B!)
//     - Rotating-warp TMA issue (wid == (kt & 3)), a1[last] hoist, cross-kt ldmatrix prefetch (0 extra regs!)
//     - Peeled final K-iter + hoisted peel cp.async + k_sub=1 fold interleave + SINGLE __syncthreads()
//     - Double-buffered pb_cur/pb_nxt BF16 Peel MMA interleaved with 32-lane quad BLAKE3!
//     - Single-tile-per-CTA (dead persistent loop stripped) + template-gated MXFP8_PEEL=false!
//     - DO_SUM4 K-loop prefetch.global.L2 (PEARL_SUM4_PREFETCH=1) + ld.global.cs.L2::256B + add.rn.f32x2
// ============================================================================
// SUM_PARTS: 0 = none, 1 = sum2 (p.part[0]), 3 = sum4 (p.part[0..2])
// PEEL_MODE: 0 = BF16 (lossless), 1 = MXFP8, 2 = Tiled INT8 (interleaved with 32-lane quad BLAKE3!)
template <int BM = 128, int STAGES = 3, int GROUP = 8, int SUM_PARTS = 0, bool USE_CS_STORE = false, int SPLIT_MODE = 0, int PEEL_MODE = 0>
__global__ __launch_bounds__(128, 2) void k_pearl_infer_2x2_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    InferOut4 d_out4,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    const __nv_bfloat16* __restrict__ sum3_part = nullptr, size_t sum3_slot = 0,
    DecodeStats* __restrict__ d_dec_stats = nullptr,
    int split_param = 0, int out_ld_per_slice = 0,
    uint32_t* __restrict__ d_hit_lock = nullptr,
    const uint32_t* __restrict__ d_seed_b8 = nullptr,
    uint32_t infer_flags = 0u,
    uint32_t a_slice_stride_rows = 0u) {
  static_assert(BM == 64 || BM == 128, "k_pearl_infer_2x2_tma requires BM=64 or BM=128");
  static_assert(STAGES == 3, "k_pearl_infer_2x2_tma requires STAGES=3");
  constexpr int WARP_M_TILES = BM / 32;  // 2 (32 rows/warp) or 4 (64 rows/warp)
  constexpr int WARP_M_ROWS = WARP_M_TILES * 16;
  constexpr int SA_BYTES = BM * 64;      // 4096 or 8192
  constexpr int SB_BYTES = 128 * 64;     // 8192
  constexpr int NUM_LT = BM / 4;         // 16 or 32 lottery 4x128 tiles per CTA
  constexpr int SMSG_BYTES = NUM_LT * kSextPad * 4;  // 1088 (BM=64) or 2176 (BM=128)
  constexpr int LT_PER_WARP = NUM_LT / 4;            // 4 (BM=64) or 8 (BM=128)
  static_assert(2 * STAGES * sizeof(uint64_t) <= 64, "bars + empty_bars must fit in 64B trailer");
  static_assert(SMSG_BYTES + BM * 128 + 16384 + BM * 4 + 128 * 4 <= STAGES * (SA_BYTES + SB_BYTES),
                "sMsg + peel + sInv must stay strictly below mbarriers");

  const int n_k64 = k >> 6;
  if (n_k64 <= 0) return;

  const int grid_m = (m + BM - 1) / BM;
  const int grid_n = (n + 127) >> 7;
  int tile_m, tile_n;
  swizzle_cta_l2<GROUP>(blockIdx.x, grid_m, grid_n, tile_m, tile_n, (infer_flags & kInferFlagAlongM) != 0u);
  const int row_cta = tile_m * BM;
  const int col_cta = tile_n << 7;

  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int warp_m = wid >> 1;  // 0..1
  const int warp_n = wid & 1;   // 0..1
  const int wm = warp_m * WARP_M_ROWS;
  const int wn = warp_n * 64;
  const int g = lane >> 2;
  const int q = lane & 3;

  // Dynamic SMEM starts at exact SMEM offset 0 (512B/1024B-aligned for SWIZZLE_64B).
  // Place bars[3] + empty_bars[3] AFTER sB (48 B inside 64B trailer -> 49,216 B <= 50,688 B -> 2 CTAs/SM!).
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * (SA_BYTES + SB_BYTES));
  uint64_t* empty_bars = bars + STAGES;

  if (wid == 0 && tma::elect_one_sync()) {
    tma::prefetch_descriptor(&tmap_a);
    tma::prefetch_descriptor(&tmap_b);
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&bars[s], 1u);
      tma::mbarrier_init(&empty_bars[s], 4u);
    }
    tma::fence_mbarrier_init_release();
  }
  __syncthreads();

  const bool evict_b = (infer_flags & kInferFlagEvictB) != 0u;
  const bool sum4_pf = (infer_flags & kInferFlagSum4Prefetch) != 0u;
  constexpr int PF_TOTAL_STEPS = (SUM_PARTS == 3) ? 12 : ((SUM_PARTS == 1) ? 4 : 0);
  const int pf_start = (n_k64 > PF_TOTAL_STEPS) ? (n_k64 - PF_TOTAL_STEPS) : 0;

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  // Base SWIZZLE_64B SMEM offsets: sw64_tma(r + 16*i, c) == sw64_tma(r, c) + 1024*i,
  // and sw64_tma(r, 2 + c) == sw64_tma(r, c) ^ 32 (for c in {0, 1}).
  const uint32_t sa_base0 = smem_u32(sA) + uint32_t(tma::sw64_tma(wm + la_r, la_k));
  const uint32_t sb_base0 = smem_u32(sB) + uint32_t(tma::sw64_tma(wn + lb_n + lb_r, lb_k));

  auto issue_tma_elected = [&](int kt_i, int stage_i) {
    tma::mbarrier_arrive_expect_tx(&bars[stage_i], uint32_t(SA_BYTES + SB_BYTES));
    tma::load_2d(sA + stage_i * SA_BYTES, &tmap_a, kt_i << 6, row_cta, &bars[stage_i]);
    if (evict_b) {
      tma::load_2d_evict_first(sB + stage_i * SB_BYTES, &tmap_b, kt_i << 6, col_cta, &bars[stage_i]);
    } else {
      tma::load_2d(sB + stage_i * SB_BYTES, &tmap_b, kt_i << 6, col_cta, &bars[stage_i]);
    }
  };

  auto prefetch_sum4_step = [&](int step) {
    if constexpr (SUM_PARTS > 0) {
      if (sum4_pf && step >= 0 && step < PF_TOTAL_STEPS) {
        constexpr int PF_ROWS = BM / 4;  // 16 (BM=64) or 32 (BM=128)
        const int p_idx = (SUM_PARTS == 1) ? 0 : (step >> 2);  // 0 (sum2) or 0,1,2 (sum4)
        const int r_blk = step & 3;                            // 0, 1, 2, 3
        bool do_pf = false;
        int pf_tid = 0;
        if constexpr (BM == 128) {
          do_pf = ((wid ^ (step & 2)) < 2);
          pf_tid = (wid & 1) * 32 + lane;
        } else {
          do_pf = (wid == (step & 3));
          pf_tid = lane;
        }
        if (do_pf) {
          const int r_g = row_cta + r_blk * PF_ROWS + (pf_tid >> 1);
          const int c_g = col_cta + ((pf_tid & 1) << 6);  // 0 or 64 bf16 (128 B cache line)
          if (r_g < m && c_g < n) {
            prefetch_l2(sum3_part + (size_t)p_idx * sum3_slot + (size_t)r_g * (size_t)n + (size_t)c_g);
          }
        }
      }
    }
  };

  // Wait for upstream A-prep (k_noisy_quant) once before issuing TMA reads on A_prime!
  gemm_pdl_wait();

  // True 3-deep TMA prologue: issue kt = 0, 1, 2 into stages 0, 1, 2.
  if (wid == 0 && tma::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      if (s < n_k64) issue_tma_elected(s, s);
    }
  }

  float acc[WARP_M_TILES][8][4];
#pragma unroll
  for (int mi = 0; mi < WARP_M_TILES; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

  uint32_t full_parity_mask = 0u;
  uint32_t empty_parity_mask = 0u;
  int st = 0;
  uint32_t sa_cur0 = sa_base0;
  uint32_t sb_cur0 = sb_base0;

  // Wait stage 0 and pre-load kt=0 initial fragments (a_cur, a_nxt, b[0], b[1])
  tma::mbarrier_wait_parity(&bars[0], 0u);
  full_parity_mask ^= 1u;

  uint32_t b[4][4];
  uint32_t a_cur[4], a_nxt[4];
  uint32_t a1[WARP_M_TILES][4];

  ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], sb_cur0);
  ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sb_cur0 + 1024u);
  ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_cur0);
  ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + 1024u);

  // Main K-loop (kt = 0 .. n_k64 - 2): ZERO __syncthreads(), hoisted a1[last], cross-kt ldmatrix prefetch!
  for (int kt = 0; kt < n_k64 - 1; ++kt) {
    if constexpr (SUM_PARTS > 0) {
      if (kt >= pf_start) prefetch_sum4_step(kt - pf_start);
    }

    ldmatrix_x4(b[2][0], b[2][1], b[2][2], b[2][3], sb_cur0 + 2048u);
    ldmatrix_x4(b[3][0], b[3][1], b[3][2], b[3][3], sb_cur0 + 3072u);

    const uint32_t sa_cur1 = sa_cur0 ^ 32u;
    const uint32_t sb_cur1 = sb_cur0 ^ 32u;

    // k_sub = 0
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      if (mi < WARP_M_TILES - 1) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
        ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sa_cur1 + mi * 1024u);
        a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
        if (mi + 2 < WARP_M_TILES) {
          ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + (mi + 2) * 1024u);
        }
      } else {
        ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sa_cur1 + mi * 1024u);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
        }
      }
    }

    // Non-blocking per-warp stage release (CRITICAL Blackwell WAR fence before async-proxy TMA!)
    tma::fence_proxy_async_shared();
    __syncwarp();
    if (lane == 0) ws_mbarrier_arrive(&empty_bars[st]);

    const int st_nxt = (st + 1 == STAGES) ? 0 : (st + 1);
    const uint32_t sa_nxt0 = (st_nxt == 0) ? sa_base0 : (sa_cur0 + SA_BYTES);
    const uint32_t sb_nxt0 = (st_nxt == 0) ? sb_base0 : (sb_cur0 + SB_BYTES);

    // k_sub = 1 + Cross-kt ldmatrix prefetch into dead registers (0 extra regs!)
    if constexpr (WARP_M_TILES == 4) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }

      // a_cur, a_nxt, a1[0], a1[1] are all dead -> wait bars[st_nxt] & prefetch kt+1!
      tma::mbarrier_wait_parity(&bars[st_nxt], (full_parity_mask >> st_nxt) & 1u);
      full_parity_mask ^= (1u << st_nxt);
      ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_nxt0);
      ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_nxt0 + 1024u);
      ldmatrix_x4(a1[0][0], a1[0][1], a1[0][2], a1[0][3], sb_nxt0);
      ldmatrix_x4(a1[1][0], a1[1][1], a1[1][2], a1[1][3], sb_nxt0 + 1024u);

#pragma unroll
      for (int mi = 2; mi < 4; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }

      b[0][0] = a1[0][0]; b[0][1] = a1[0][1]; b[0][2] = a1[0][2]; b[0][3] = a1[0][3];
      b[1][0] = a1[1][0]; b[1][1] = a1[1][1]; b[1][2] = a1[1][2]; b[1][3] = a1[1][3];
    } else {
      // BM=64 (WARP_M_TILES == 2): prefetch next a_cur, a_nxt, b[0] into dead regs between mi=0 and mi=1!
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                               acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                               a1[0][0], a1[0][1], a1[0][2], a1[0][3], b[np][0], b[np][1],
                               acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                               acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                               acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                               a1[0][0], a1[0][1], a1[0][2], a1[0][3], b[np][2], b[np][3],
                               acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                               acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3]);
      }

      tma::mbarrier_wait_parity(&bars[st_nxt], (full_parity_mask >> st_nxt) & 1u);
      full_parity_mask ^= (1u << st_nxt);
      ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_nxt0);
      ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_nxt0 + 1024u);
      ldmatrix_x4(a1[0][0], a1[0][1], a1[0][2], a1[0][3], sb_nxt0);

#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                               acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                               a1[1][0], a1[1][1], a1[1][2], a1[1][3], b[np][0], b[np][1],
                               acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                               acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                               acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                               a1[1][0], a1[1][1], a1[1][2], a1[1][3], b[np][2], b[np][3],
                               acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                               acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3]);
      }

      b[0][0] = a1[0][0]; b[0][1] = a1[0][1]; b[0][2] = a1[0][2]; b[0][3] = a1[0][3];
      ldmatrix_x4(b[1][0], b[1][1], b[1][2], b[1][3], sb_nxt0 + 1024u);
    }

    // Rotating warp waits empty_bars[st] (already satisfied behind k_sub=1 MMAs!) and issues TMA(kt + 3 -> st).
    const int nkt = kt + STAGES;
    if (nkt < n_k64 && wid == (kt & 3) && tma::elect_one_sync()) {
      tma::mbarrier_wait_parity(&empty_bars[st], (empty_parity_mask >> st) & 1u);
      issue_tma_elected(nkt, st);
    }
    empty_parity_mask ^= (1u << st);

    st = st_nxt;
    sa_cur0 = sa_nxt0;
    sb_cur0 = sb_nxt0;
  }

  // === Peeled Final K-Iteration (kt = n_k64 - 1) ===
  {
    if constexpr (SUM_PARTS > 0) {
      const int last_kt = n_k64 - 1;
      if (last_kt >= pf_start) prefetch_sum4_step(last_kt - pf_start);
    }

    ldmatrix_x4(b[2][0], b[2][1], b[2][2], b[2][3], sb_cur0 + 2048u);
    ldmatrix_x4(b[3][0], b[3][1], b[3][2], b[3][3], sb_cur0 + 3072u);

    const uint32_t sa_cur1 = sa_cur0 ^ 32u;
    const uint32_t sb_cur1 = sb_cur0 ^ 32u;

    // Final k_sub = 0
#pragma unroll
    for (int mi = 0; mi < WARP_M_TILES; ++mi) {
      if (mi < WARP_M_TILES - 1) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
        ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sa_cur1 + mi * 1024u);
        a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
        if (mi + 2 < WARP_M_TILES) {
          ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + (mi + 2) * 1024u);
        }
      } else {
        ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sa_cur1 + mi * 1024u);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
        }
      }
    }

    // All 4 warps finished final sA/sB ldmatrix; zero TMA left -> sync CTA before reusing SMEM!
    __syncthreads();
  }

  // Entire SMEM [0 .. STAGES*(SA_BYTES+SB_BYTES)-1] is now 100% free (zero TMA in flight, all ldmatrix done).
  // Immediately hoist rank-64 peel cp.async into peel_base = smem + SMSG_BYTES (disjoint from sMsg & mbarriers)!
  uint32_t* sMsg = reinterpret_cast<uint32_t*>(smem);
  uint8_t* peel_base = smem + SMSG_BYTES;

  if constexpr (PEEL_MODE == kPeelModeInt8) {
    issue_peel_int8_cp_async<BM>(peel_base, A_peel, B_peel, inv_alpha_a, inv_alpha_b, row_cta, col_cta, m, n, tid);
  } else if constexpr (PEEL_MODE == kPeelModeMxfp8) {
    issue_peel_mxfp8_cp_async<BM>(peel_base, A_peel, B_peel, inv_alpha_a, inv_alpha_b, row_cta, col_cta, m, n, tid);
  } else {
    issue_peel_cp_async<BM>(peel_base, A_peel, B_peel, inv_alpha_a, inv_alpha_b, row_cta, col_cta, m, n, tid);
  }

  // Zero K-loop register cost: check mine_disabled once per warp hidden behind peel cp.async!
  const bool mine_on =
      (__shfl_sync(0xFFFFFFFFu, (lane == 0) ? (decode_mine_active(d_dec_stats) ? 1u : 0u) : 0u, 0) != 0u);

  // Final k_sub = 1 interleaved with parallel lottery fold:
  //   mi=0 QMMAs -> interleave fold(mi-1) with mi QMMAs (mi=1..WARP_M_TILES-1) -> fold(WARP_M_TILES-1)!
  const int rh = q >> 1;
  const int hw = q & 1;
  const int base_row = wm + rh * 8 + g;
  const int r_in_lt = base_row & 3;
  const int word_idx = r_in_lt * 4 + warp_n * 2 + hw;

#pragma unroll
  for (int np = 0; np < 4; ++np) {
    mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                           acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                           a1[0][0], a1[0][1], a1[0][2], a1[0][3], b[np][0], b[np][1],
                           acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                           acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3]);
    mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                           acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                           a1[0][0], a1[0][1], a1[0][2], a1[0][3], b[np][2], b[np][3],
                           acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                           acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3]);
  }

#pragma unroll
  for (int mi = 1; mi < WARP_M_TILES; ++mi) {
    uint32_t folded = 0u;
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                             acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                             a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                             acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                             acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
      mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                             acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                             a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                             acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                             acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
      if (mine_on) {
        fold_lottery_2x2_step(acc[mi - 1], np, q, folded);
      }
    }
    if (mine_on) {
      const int lt_id = (base_row + (mi - 1) * 16) >> 2;
      sMsg[lt_id * kSextPad + word_idx] = folded;
    }
  }

  if (mine_on) {
    fold_lottery_2x2_mi(acc[WARP_M_TILES - 1], sMsg, WARP_M_TILES - 1, wm, warp_n, g, q);
  }

  // SINGLE __syncthreads(): BOTH sMsg[0..NUM_LT-1] AND sPa/sPb/sInvA/sInvB are now 100% ready!
  cp_async_wait<0>();
  __syncthreads();

  const float* sInvA = reinterpret_cast<const float*>(peel_base + BM * 128 + 16384);
  const float* sInvB = reinterpret_cast<const float*>(peel_base + BM * 128 + 16384 + BM * 4);

  if constexpr (PEEL_MODE == kPeelModeMxfp8 || PEEL_MODE == kPeelModeInt8) {
    if (mine_on) {
      hash_and_publish_quad_lt<LT_PER_WARP, kSextPad, false>(
          sMsg, wid * LT_PER_WARP, row_cta, tile_n, m, n, k,
          d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
          nonce_id, layer_id, d_hit, d_hit_lock,
          d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane, nullptr, a_slice_stride_rows);
    }
    if constexpr (PEEL_MODE == kPeelModeMxfp8) {
      apply_peel_mxfp8_mma<WARP_M_TILES>(
          acc, peel_base, peel_base + BM * 64, A_peel, B_peel, row_cta, col_cta, m, n, wm, wn, lane);
    } else {
      apply_peel_int8_mma<WARP_M_TILES>(acc, peel_base, wm, wn, lane);
    }
  } else {
    // Interleave 32-lane quad BLAKE3 (14 half-rounds, 8 LTs/warp for BM=128) inside double-buffered BF16 peel MMAs!
    const int quad_id = lane >> 2;    // 0..7
    const int quad_base = lane & ~3;  // 0, 4, ..., 28
    const int lt_id = wid * LT_PER_WARP + quad_id;
    const int lt_row_base = row_cta + lt_id * 4;
    const bool lt_in_bounds = (quad_id < LT_PER_WARP) && (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
    const bool b3_active = mine_on && __any_sync(0xFFFFFFFFu, lt_in_bounds);

    const uint32_t lane4 = uint32_t(q);
    const uint32_t b3_m0 = 0u - (lane4 & 1u);
    const uint32_t b3_m1 = 0u - (lane4 >> 1);
    const uint32_t b3_src_m1 = (lane4 + 3u) & 3u;
    const uint32_t b3_src_p1 = (lane4 + 1u) & 3u;
    const uint32_t b3_rot12 = b3_opaque_rot12();

    uint32_t b3_a = 0u, b3_b = 0u, b3_c = 0u, b3_d = 0u;
    uint32_t b3_msg[16];
    if (b3_active) {
      const int lt_safe = (quad_id < LT_PER_WARP) ? lt_id : (wid * LT_PER_WARP);
      const uint32_t* mptr = sMsg + lt_safe * kSextPad;
#pragma unroll
      for (int w = 0; w < 16; ++w) b3_msg[w] = mptr[w];
      b3_a = d_a_keys->jackpot_key[q];
      b3_b = d_a_keys->jackpot_key[q + 4];
      b3_c = b3_quad_pick(0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, b3_m0, b3_m1);
      b3_d = b3_quad_pick(0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, b3_m0, b3_m1);
    }

    const uint4* sPa = reinterpret_cast<const uint4*>(peel_base);
    const uint4* sPb = reinterpret_cast<const uint4*>(peel_base + BM * 128);
    bf16_peel_ks_interleaved<0, WARP_M_TILES>(
        acc, sPa, sPb, wm, wn, la_r, la_k, lb_n, lb_r, lb_k, b3_active,
        b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
    bf16_peel_ks_interleaved<1, WARP_M_TILES>(
        acc, sPa, sPb, wm, wn, la_r, la_k, lb_n, lb_r, lb_k, b3_active,
        b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
    bf16_peel_ks_interleaved<2, WARP_M_TILES>(
        acc, sPa, sPb, wm, wn, la_r, la_k, lb_n, lb_r, lb_k, b3_active,
        b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);
    bf16_peel_ks_interleaved<3, WARP_M_TILES>(
        acc, sPa, sPb, wm, wn, la_r, la_k, lb_n, lb_r, lb_k, b3_active,
        b3_a, b3_b, b3_c, b3_d, b3_msg, b3_m0, b3_m1, b3_src_m1, b3_src_p1, b3_rot12);

    if (b3_active) {
      const uint32_t out_lo = b3_a ^ b3_c;
      const uint32_t out_hi = b3_b ^ b3_d;
      const uint32_t bnd_lo = d_bound8[q];
      const uint32_t bnd_hi = d_bound8[q + 4];
      const uint32_t ne_lo_m = (__ballot_sync(0xFFFFFFFFu, out_lo != bnd_lo) >> quad_base) & 0xFu;
      const uint32_t ne_hi_m = (__ballot_sync(0xFFFFFFFFu, out_hi != bnd_hi) >> quad_base) & 0xFu;
      const uint32_t lt_lo_m = (__ballot_sync(0xFFFFFFFFu, out_lo <  bnd_lo) >> quad_base) & 0xFu;
      const uint32_t lt_hi_m = (__ballot_sync(0xFFFFFFFFu, out_hi <  bnd_hi) >> quad_base) & 0xFu;
      const uint32_t ne_mask = ne_lo_m | (ne_hi_m << 4);
      const uint32_t lt_mask = lt_lo_m | (lt_hi_m << 4);
      const bool le = (ne_mask == 0u) || (((lt_mask >> (31 - __clz(ne_mask))) & 1u) != 0u);
      const bool quad_hit = lt_in_bounds && (q == 0) && le;
      if (__builtin_expect(__any_sync(0xFFFFFFFFu, quad_hit), 0)) {
        uint32_t digest[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          digest[i]     = __shfl_sync(0xFFFFFFFFu, out_lo, quad_base + i);
          digest[i + 4] = __shfl_sync(0xFFFFFFFFu, out_hi, quad_base + i);
        }
        publish_v4_hit(quad_hit, digest, lt_row_base, tile_n, m, n, k,
                       d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
                       nonce_id, layer_id, d_hit, d_hit_lock,
                       d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src,
                       lane, nullptr, a_slice_stride_rows);
      }
    }
  }

  // Release dependent kernel right after peel MMA before STG.E.128(.CS) epilogue drain!
  gemm_pdl_launch_dependents();

  store_bf162_epilogue<WARP_M_TILES, SUM_PARTS, USE_CS_STORE, SPLIT_MODE>(
      acc, smem, sInvA, sInvB, d_out4, split_param, out_ld_per_slice, sum3_part, sum3_slot,
      m, n, row_cta, col_cta, wm, wn, g, q, tid);

  if (mine_on && blockIdx.x == 0 && tid == 0 && d_dec_stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->calls), 1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->total_flops),
              2ull * (uint64_t)m * (uint64_t)n * (uint64_t)k);
  }
}

// ============================================================================
// Warp-Specialized Persistent TMA + Async BLAKE3 SM121 FP8 Mining Kernels (Idle V4):
//   1) `k_pearl_mine_ws_tma` (128x128x64, STAGES=4, 68.75 KB SMEM): fallback when n%256 != 0
//   2) `k_pearl_mine_ws_tma_128x256` (128x256x64, STAGES=3, 81.0 KB SMEM): primary V4 idle kernel!
//      - 2x A-reuse, 2x4 warps (64x64/warp, 8 ldmatrix / 32 MMAs!), 2 async BLAKE3 warps (64 msgs/tile)
//      - setmaxnreg 224/56 (256*224 + 128*56 = 64,512 exact!), rolled BLAKE3, stride-17 sExt (0 bank conflicts!)
//      - Blackwell WAR fix: fence.proxy.async.shared::cta before tma_empty release!
// ============================================================================
struct alignas(64) WsMineMeta {
  uint64_t tma_full[4];
  uint64_t tma_empty[4];
  uint64_t fold_full[2];
  uint64_t fold_empty[2];
  uint32_t jp_key[8];
  uint32_t bound[8];
  int32_t tile_row_cta[2];
  int32_t tile_col_idx[2];
  uint32_t pad[4];
};
static_assert(sizeof(WsMineMeta) <= 512, "WsMineMeta must fit within 512B budget");

constexpr size_t ws_mine_128_smem_bytes() {
  return 4ull * (128ull * 64ull + 128ull * 64ull) + 2ull * 32ull * size_t(kSextPad) * 4ull + 512ull;  // 70,400 B
}

template <int STAGES = 4, int GROUP_N = 16>
__global__ __launch_bounds__(384, 1) void k_pearl_mine_ws_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  static_assert(STAGES == 4, "k_pearl_mine_ws_tma requires STAGES=4");
  constexpr int SA_BYTES = 128 * 64;                    // 8192 B
  constexpr int SB_BYTES = 128 * 64;                    // 8192 B
  constexpr int NUM_LT = 32;                            // 32 x (4x128) lottery tiles per 128x128 CTA tile
  constexpr int EXT_SLOT_BYTES = NUM_LT * kSextPad * 4; // 2176 B (64B aligned, 0 bank conflicts!)

  const int grid_m = (m + 127) >> 7;
  const int grid_n = (n + 127) >> 7;
  const int total_tiles = grid_m * grid_n;
  const int n_k64 = k >> 6;
  if (blockIdx.x >= total_tiles || n_k64 <= 0) return;

  const int tid = threadIdx.x;  // 0..383 (12 warps = 3 aligned 128-thread warpgroups)
  const int wid = tid >> 5;     // 0..11
  const int lane = tid & 31;

  // Dynamic SMEM starts at exact offset 0 (512B/1024B-aligned for SWIZZLE_64B). Zero static SMEM!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;                                                                   // [0 .. 32767]
  uint8_t* sB = smem + STAGES * SA_BYTES;                                               // [32768 .. 65535]
  uint32_t* sExt = reinterpret_cast<uint32_t*>(smem + STAGES * (SA_BYTES + SB_BYTES));  // [65536 .. 69887]
  WsMineMeta* meta = reinterpret_cast<WsMineMeta*>(
      smem + STAGES * (SA_BYTES + SB_BYTES) + 2 * EXT_SLOT_BYTES);                      // [69888 .. 70399]

  if (wid == 8 && tma::elect_one_sync()) {
    tma::prefetch_descriptor(&tmap_a);
    tma::prefetch_descriptor(&tmap_b);
  }
  if (wid == 0 && tma::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&meta->tma_full[s], 1u);
      tma::mbarrier_init(&meta->tma_empty[s], 8u);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      tma::mbarrier_init(&meta->fold_full[e], 8u);
      tma::mbarrier_init(&meta->fold_empty[e], 1u);
    }
    tma::fence_mbarrier_init_release();
  }
  if (tid < 8) {
    meta->jp_key[tid] = d_a_keys->jackpot_key[tid];
    meta->bound[tid] = d_bound8[tid];
  }
  __syncthreads();

  auto decode_tile = [&](int linear_cta, int& tile_m, int& tile_n) {
    const int ctas_per_strip = grid_m * GROUP_N;
    const int strip_idx = linear_cta / ctas_per_strip;
    const int strip_n0 = strip_idx * GROUP_N;
    const int strip_w = min(GROUP_N, grid_n - strip_n0);
    const int rem = linear_cta - strip_idx * ctas_per_strip;
    const int tm_raw = rem / strip_w;
    tile_m = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
    tile_n = strip_n0 + (rem - tm_raw * strip_w);
  };

  if (wid >= 8) {
    // Warpgroup 2 (warps 8..11 = 128 threads): uniform setmaxnreg.dec across all 4 warps!
    warpgroup_reg_dealloc<80u>();
    if (wid == 8) {
      // === WARP 8: Dedicated TMA 2D Producer ===
      if (lane == 0) {
        int prod_st = 0;
        uint32_t prod_empty_parity = 0u;
        uint32_t prod_step = 0u;
        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
          int tile_m, tile_n;
          decode_tile(tile_idx, tile_m, tile_n);
          const int row_cta = tile_m << 7;
          const int col_cta = tile_n << 7;
          for (int kt = 0; kt < n_k64; ++kt) {
            if (prod_step >= uint32_t(STAGES)) {
              tma::mbarrier_wait_parity(&meta->tma_empty[prod_st], prod_empty_parity);
            }
            tma::mbarrier_arrive_expect_tx(&meta->tma_full[prod_st], uint32_t(SA_BYTES + SB_BYTES));
            tma::load_2d(sA + prod_st * SA_BYTES, &tmap_a, kt << 6, row_cta, &meta->tma_full[prod_st]);
            tma::load_2d(sB + prod_st * SB_BYTES, &tmap_b, kt << 6, col_cta, &meta->tma_full[prod_st]);
            ++prod_step;
            if (++prod_st == STAGES) {
              prod_st = 0;
              if (prod_step > uint32_t(STAGES)) prod_empty_parity ^= 1u;
            }
          }
        }
      }
      return;
    }

    if (wid == 9) {
      // === WARP 9: Dedicated Async BLAKE3 Lottery Consumer (32/32 full-warp SIMD!) ===
      for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
        const int ext_slot = iter & 1;
        const uint32_t full_phase = (iter >> 1) & 1u;
        tma::mbarrier_wait_parity(&meta->fold_full[ext_slot], full_phase);

        const int row_cta = meta->tile_row_cta[ext_slot];
        const int tile_n = meta->tile_col_idx[ext_slot];
        const uint32_t* sExt_slot = sExt + ext_slot * (NUM_LT * kSextPad);
        uint32_t msg[16];
#pragma unroll
        for (int w = 0; w < 16; ++w) msg[w] = sExt_slot[lane * kSextPad + w];

        // Release ping-pong slot BEFORE BLAKE3 compression so MMA warps never wait on BLAKE3!
        __syncwarp();
        if (lane == 0) ws_mbarrier_arrive(&meta->fold_empty[ext_slot]);

        const int lt_row_base = row_cta + lane * 4;
        const bool in_bounds = (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
        bool local_hit = false;
        uint32_t digest[8] = {};
        if (in_bounds) {
          uint32_t jp_key[8], bound[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            jp_key[i] = meta->jp_key[i];
            bound[i] = meta->bound[i];
          }
          blake3_compress_rolled(jp_key, msg, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
          local_hit = digest_le_bound(digest, bound);
        }
        publish_v4_hit(local_hit, digest, lt_row_base, tile_n, m, n, k,
                       d_a_keys, d_hash_b8, d_bound8, nullptr,
                       nonce_id, layer_id, d_hit, d_hit_lock,
                       d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
      }
    }
    return;
  }

  // === WARPS 0..7: 8 FP8 MMA Consumer Warps (4x2 layout = 32x64/warp, 64 acc regs/thread) ===
  warpgroup_reg_alloc<208u>();
  const int warp_m = wid >> 1;  // 0..3
  const int warp_n = wid & 1;   // 0..1
  const int wm = warp_m * 32;
  const int wn = warp_n * 64;
  const int g = lane >> 2;
  const int q = lane & 3;

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  const uint32_t sa_base0 = smem_u32(sA) + uint32_t(tma::sw64_tma(wm + la_r, la_k));
  const uint32_t sb_base0 = smem_u32(sB) + uint32_t(tma::sw64_tma(wn + lb_n + lb_r, lb_k));

  int cons_st = 0;
  uint32_t cons_parity = 0u;
  uint32_t sa_cur0 = sa_base0;
  uint32_t sb_cur0 = sb_base0;

  for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
    int tile_m, tile_n;
    decode_tile(tile_idx, tile_m, tile_n);
    const int row_cta = tile_m << 7;

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int kt = 0; kt < n_k64; ++kt) {
      tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

      uint32_t b[4][4];
      uint32_t a0[2][4], a1[2][4];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur0 + np * 1024u);
      }
      ldmatrix_x4(a0[0][0], a0[0][1], a0[0][2], a0[0][3], sa_cur0);
      ldmatrix_x4(a0[1][0], a0[1][1], a0[1][2], a0[1][3], sa_cur0 + 1024u);

      const uint32_t sa_cur1 = sa_cur0 ^ 32u;
      const uint32_t sb_cur1 = sb_cur0 ^ 32u;

      // k_sub = 0, mi = 0
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                               acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                               a0[0][0], a0[0][1], a0[0][2], a0[0][3], b[np][0], b[np][1],
                               acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                               acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                               acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                               a0[0][0], a0[0][1], a0[0][2], a0[0][3], b[np][2], b[np][3],
                               acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                               acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3]);
      }
      // Hoist BOTH a1[0] and a1[1] before mi=1 MMAs so ldmatrix overlaps with MMAs!
      ldmatrix_x4(a1[0][0], a1[0][1], a1[0][2], a1[0][3], sa_cur1);
      ldmatrix_x4(a1[1][0], a1[1][1], a1[1][2], a1[1][3], sa_cur1 + 1024u);

      // k_sub = 0, mi = 1 + prefetch b1 into dead b[np] slots
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                               acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                               a0[1][0], a0[1][1], a0[1][2], a0[1][3], b[np][0], b[np][1],
                               acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                               acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                               acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                               a0[1][0], a0[1][1], a0[1][2], a0[1][3], b[np][2], b[np][3],
                               acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                               acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3]);
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
      }

      // CRITICAL Blackwell WAR fence: order generic-proxy ldmatrix reads before async-proxy TMA writes!
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

      // k_sub = 1: 100% register-resident QMMAs overlapping TMA producer!
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }

      if (++cons_st == STAGES) {
        cons_st = 0;
        cons_parity ^= 1u;
        sa_cur0 = sa_base0;
        sb_cur0 = sb_base0;
      } else {
        sa_cur0 += SA_BYTES;
        sb_cur0 += SB_BYTES;
      }
    }

    // Fold 4x128 lottery messages into ping-pong sExt[ext_slot] and signal BLAKE3 warp!
    const int ext_slot = iter & 1;
    if (iter >= 2) {
      tma::mbarrier_wait_parity(&meta->fold_empty[ext_slot], ((iter >> 1) - 1) & 1u);
    }
    fold_lottery_2x2_parallel<2>(acc, sExt + ext_slot * (NUM_LT * kSextPad), wm, warp_n, g, q);
    if (wid == 0 && lane == 0) {
      meta->tile_row_cta[ext_slot] = row_cta;
      meta->tile_col_idx[ext_slot] = tile_n;
    }
    __syncwarp();
    if (lane == 0) ws_mbarrier_arrive(&meta->fold_full[ext_slot]);
  }
}

struct alignas(64) WsMine256Meta {
  uint64_t tma_full[3];
  uint64_t tma_empty[3];
  uint64_t fold_full[2][2];   // [half_n][ext_slot]
  uint64_t fold_empty[2][2];  // [half_n][ext_slot]
  uint32_t jp_key[8];
  uint32_t bound[8];
  int32_t tile_row_cta[2][2]; // [half_n][ext_slot]
  int32_t tile_col_idx[2][2]; // [half_n][ext_slot] (in 128-col lottery tile units)
  uint32_t pad[12];
};
static_assert(sizeof(WsMine256Meta) <= 512, "WsMine256Meta must fit within 512B budget");

constexpr size_t ws_mine_256_smem_bytes() {
  return 3ull * (8192ull + 16384ull) + 2ull * 64ull * size_t(kSextPad) * 4ull + 512ull;  // 82,944 B (81.0 KB)
}

template <int STAGES = 3, int GROUP_N = 4>
__global__ __launch_bounds__(384, 1) void k_pearl_mine_ws_tma_128x256(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint32_t* __restrict__ d_hit_lock = nullptr) {
  static_assert(STAGES == 3, "k_pearl_mine_ws_tma_128x256 requires STAGES=3");
  constexpr int SA_BYTES = 128 * 64;                    // 8192 B
  constexpr int SB_BYTES = 256 * 64;                    // 16384 B (left 128x64 + right 128x64)
  constexpr int NUM_LT_HALF = 32;                       // 32 lottery tiles per 128x128 half
  constexpr int NUM_LT = 64;                            // 64 lottery tiles per 128x256 CTA
  constexpr int EXT_SLOT_BYTES = NUM_LT * kSextPad * 4; // 4352 B (128B aligned, 0 bank conflicts!)
  static_assert(size_t(STAGES * (SA_BYTES + SB_BYTES) + 2 * EXT_SLOT_BYTES + 512) == ws_mine_256_smem_bytes(),
                "WsMine256 SMEM layout mismatch");

  const int grid_m = (m + 127) >> 7;
  const int grid_n = n >> 8;
  const int total_tiles = grid_m * grid_n;
  const int n_k64 = k >> 6;
  if (blockIdx.x >= total_tiles || n_k64 <= 0) return;

  const int tid = threadIdx.x;  // 0..383 (12 warps = 3 aligned 128-thread warpgroups)
  const int wid = tid >> 5;     // 0..11
  const int lane = tid & 31;

  // Dynamic SMEM starts at exact offset 0 (512B/1024B-aligned for SWIZZLE_64B). Zero static SMEM!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;                                                                   // [0 .. 24575]
  uint8_t* sB = smem + STAGES * SA_BYTES;                                               // [24576 .. 73727]
  uint32_t* sExt = reinterpret_cast<uint32_t*>(smem + STAGES * (SA_BYTES + SB_BYTES));  // [73728 .. 82431]
  WsMine256Meta* meta = reinterpret_cast<WsMine256Meta*>(
      smem + STAGES * (SA_BYTES + SB_BYTES) + 2 * EXT_SLOT_BYTES);                      // [82432 .. 82943]

  if (wid == 8 && tma::elect_one_sync()) {
    tma::prefetch_descriptor(&tmap_a);
    tma::prefetch_descriptor(&tmap_b);
  }
  if (wid == 0 && tma::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&meta->tma_full[s], 1u);
      tma::mbarrier_init(&meta->tma_empty[s], 8u);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        tma::mbarrier_init(&meta->fold_full[h][e], 4u);
        tma::mbarrier_init(&meta->fold_empty[h][e], 1u);
      }
    }
    tma::fence_mbarrier_init_release();
  }
  if (tid < 8) {
    meta->jp_key[tid] = d_a_keys->jackpot_key[tid];
    meta->bound[tid] = d_bound8[tid];
  }
  __syncthreads();

  auto decode_tile = [&](int linear_cta, int& tile_m, int& tile_n) {
    const int ctas_per_strip = grid_m * GROUP_N;
    const int strip_idx = linear_cta / ctas_per_strip;
    const int strip_n0 = strip_idx * GROUP_N;
    const int strip_w = min(GROUP_N, grid_n - strip_n0);
    const int rem = linear_cta - strip_idx * ctas_per_strip;
    const int tm_raw = rem / strip_w;
    tile_m = (strip_idx & 1) ? (grid_m - 1 - tm_raw) : tm_raw;
    tile_n = strip_n0 + (rem - tm_raw * strip_w);
  };

  if (wid >= 8) {
    // Warpgroup 2 (warps 8..11 = 128 threads): UNIFORM setmaxnreg.dec<56> BEFORE branching on wid!
    // Total CTA regs = 256 * 224 + 128 * 56 = 57,344 + 7,168 = 64,512 (exact sm_121a limit!).
    warpgroup_reg_dealloc<56u>();
    if (wid == 8) {
      // === WARP 8: Dedicated TMA 2D Producer (1x A + 2x B per K-tile) ===
      if (lane == 0) {
        int prod_st = 0;
        uint32_t prod_empty_parity = 0u;
        uint32_t prod_step = 0u;
        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
          int tile_m, tile_n;
          decode_tile(tile_idx, tile_m, tile_n);
          const int row_cta = tile_m << 7;
          const int col_cta = tile_n << 8;
          for (int kt = 0; kt < n_k64; ++kt) {
            if (prod_step >= uint32_t(STAGES)) {
              tma::mbarrier_wait_parity(&meta->tma_empty[prod_st], prod_empty_parity);
            }
            tma::mbarrier_arrive_expect_tx(&meta->tma_full[prod_st], uint32_t(SA_BYTES + SB_BYTES));
            tma::load_2d(sA + prod_st * SA_BYTES, &tmap_a, kt << 6, row_cta, &meta->tma_full[prod_st]);
            tma::load_2d_evict_first(sB + prod_st * SB_BYTES, &tmap_b, kt << 6, col_cta, &meta->tma_full[prod_st]);
            tma::load_2d_evict_first(sB + prod_st * SB_BYTES + 8192, &tmap_b, kt << 6, col_cta + 128, &meta->tma_full[prod_st]);
            ++prod_step;
            if (++prod_st == STAGES) {
              prod_st = 0;
              if (prod_step > uint32_t(STAGES)) prod_empty_parity ^= 1u;
            }
          }
        }
      }
      return;
    }

    if (wid == 9 || wid == 10) {
      // === WARPS 9 & 10: 2 Async BLAKE3 Consumer Warps (each 32/32 full-warp SIMD, rolled BLAKE3!) ===
      const int h = wid - 9;  // 0 = left 128 cols (sExt[0..31]), 1 = right 128 cols (sExt[32..63])
      for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
        const int ext_slot = iter & 1;
        const uint32_t full_phase = (iter >> 1) & 1u;
        tma::mbarrier_wait_parity(&meta->fold_full[h][ext_slot], full_phase);

        const int row_cta = meta->tile_row_cta[h][ext_slot];
        const int col_tile_128 = meta->tile_col_idx[h][ext_slot];
        const uint32_t* sExt_h = sExt + ext_slot * (NUM_LT * kSextPad) + h * (NUM_LT_HALF * kSextPad);
        uint32_t msg[16];
#pragma unroll
        for (int w = 0; w < 16; ++w) msg[w] = sExt_h[lane * kSextPad + w];

        // Release ping-pong slot BEFORE BLAKE3 compression so MMA warps never stall!
        __syncwarp();
        if (lane == 0) ws_mbarrier_arrive(&meta->fold_empty[h][ext_slot]);

        const int lt_row_base = row_cta + lane * 4;
        const bool in_bounds = (lt_row_base + 4 <= m) && ((col_tile_128 * 128 + 128) <= n);
        bool local_hit = false;
        uint32_t digest[8] = {};
        if (in_bounds) {
          uint32_t jp_key[8], bound[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            jp_key[i] = meta->jp_key[i];
            bound[i] = meta->bound[i];
          }
          blake3_compress_rolled(jp_key, msg, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
          local_hit = digest_le_bound(digest, bound);
        }
        publish_v4_hit(local_hit, digest, lt_row_base, col_tile_128, m, n, k,
                       d_a_keys, d_hash_b8, d_bound8, nullptr,
                       nonce_id, layer_id, d_hit, d_hit_lock,
                       d_snap_a_codes, d_a_codes_src, nullptr, nullptr, lane);
      }
    }
    return;
  }

  // === WARPS 0..7: 8 FP8 MMA Consumer Warps (2x4 layout = 64x64/warp, 128 acc regs, 8 ldmatrix / 32 MMAs!) ===
  warpgroup_reg_alloc<224u>();
  const int half_n = wid >> 2;      // 0 (cols 0..127) or 1 (cols 128..255)
  const int sub_wid = wid & 3;      // 0..3 (exact 2x2 layout per 128x128 half)
  const int warp_m = sub_wid >> 1;  // 0..1
  const int warp_n = sub_wid & 1;   // 0..1
  const int wm = warp_m * 64;
  const int wn_local = warp_n * 64;
  const int g = lane >> 2;
  const int q = lane & 3;

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  const uint32_t sa_base0 = smem_u32(sA) + uint32_t(tma::sw64_tma(wm + la_r, la_k));
  const uint32_t sb_base0 = smem_u32(sB + half_n * 8192) + uint32_t(tma::sw64_tma(wn_local + lb_n + lb_r, lb_k));

  int cons_st = 0;
  uint32_t cons_parity = 0u;
  uint32_t sa_cur0 = sa_base0;
  uint32_t sb_cur0 = sb_base0;

  for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
    int tile_m, tile_n;
    decode_tile(tile_idx, tile_m, tile_n);
    const int row_cta = tile_m << 7;

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int kt = 0; kt < n_k64; ++kt) {
      tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

      uint32_t b[4][4];
      uint32_t a_cur[4], a_nxt[4];
      uint32_t a1[4][4];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur0 + np * 1024u);
      }
      ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_cur0);
      ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + 1024u);

      const uint32_t sa_cur1 = sa_cur0 ^ 32u;
      const uint32_t sb_cur1 = sb_cur0 ^ 32u;

#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3) {
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                   acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                   acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                   acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
            mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                   acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                   acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                   acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          }
          ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sa_cur1 + mi * 1024u);
          a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
          if (mi + 2 < 4) {
            ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + (mi + 2) * 1024u);
          }
        } else {
          // Hoist a1[3] before mi=3 MMA loop to overlap with MMAs + b1 loads!
          ldmatrix_x4(a1[3][0], a1[3][1], a1[3][2], a1[3][3], sa_cur1 + 3u * 1024u);
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k32_mxf8_unit(acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                   acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                   acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                   acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3]);
            mma_m16n8k32_mxf8_unit(acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                   acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                   acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                   acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3]);
            ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
          }
        }
      }

      // CRITICAL Blackwell WAR fence: order generic-proxy ldmatrix reads before async-proxy TMA writes!
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

      // k_sub = 1: 100% register-resident QMMAs overlapping TMA producer!
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }

      if (++cons_st == STAGES) {
        cons_st = 0;
        cons_parity ^= 1u;
        sa_cur0 = sa_base0;
        sb_cur0 = sb_base0;
      } else {
        sa_cur0 += SA_BYTES;
        sb_cur0 += SB_BYTES;
      }
    }

    // Fold 4x128 lottery messages into half_n's ping-pong sExt[ext_slot][half_n] and signal BLAKE3 warp 9+half_n!
    const int ext_slot = iter & 1;
    if (iter >= 2) {
      tma::mbarrier_wait_parity(&meta->fold_empty[half_n][ext_slot], ((iter >> 1) - 1) & 1u);
    }
    fold_lottery_2x2_parallel<4>(
        acc, sExt + ext_slot * (NUM_LT * kSextPad) + half_n * (NUM_LT_HALF * kSextPad),
        wm, warp_n, g, q);
    if (sub_wid == 0 && lane == 0) {
      meta->tile_row_cta[half_n][ext_slot] = row_cta;
      meta->tile_col_idx[half_n][ext_slot] = tile_n * 2 + half_n;
    }
    __syncwarp();
    if (lane == 0) ws_mbarrier_arrive(&meta->fold_full[half_n][ext_slot]);
  }
}

// ============================================================================
// Warp-Specialized Persistent TMA + Peel-on-AB-Ring + Overlapped cp.async Alphas +
// 2-Stage Subtiled TMA-Store sD + Async Rolled BLAKE3 Inference NoisyGEMM:
//   - BM=128: 384 threads (8 MMA warps 4x2 = 32x64/warp, WG2 = Producer W8 + BLAKE3 W9),
//             setmaxnreg 224/56 (64,512 exact!), STAGES=4 (!DO_SUM4, 86.75 KB) / STAGES=3 (DO_SUM4, 88.75 KB)
//   - BM=64:  256 threads (4 MMA warps 2x2 = 32x64/warp, WG1 = Producer W4 + BLAKE3 W5),
//             setmaxnreg 232/80 (39,936 <= 64,512!), STAGES=4 (!DO_SUM4, 60.1 KB) / STAGES=3 (DO_SUM4, 57.1 KB)
//   - Zero dedicated sPeel SMEM, zero peel_empty stall, zero Warp 8 global memory touch!
//   - Blackwell WAR fix: fence.proxy.async.shared::cta before EVERY tma_empty release!
// ============================================================================
struct alignas(64) WsInferMeta {
  uint64_t tma_full[4];
  uint64_t tma_empty[4];
  uint64_t fold_full[2];
  uint64_t fold_empty[2];
  uint32_t jp_key[8];
  uint32_t bound[8];
  int32_t tile_row_cta[2];
  int32_t tile_col_idx[2];
  uint32_t mine_on;
  uint32_t pad[3];
};
static_assert(sizeof(WsInferMeta) <= 512, "WsInferMeta must fit within 512B budget");

constexpr size_t ws_infer_smem_bytes(int bm, bool do_sum4) {
  constexpr size_t kPad = size_t(kSextPad);
  if (do_sum4) {
    return (bm == 64)
        ? (3ull * (64ull * 64ull + 128ull * 64ull) + 17408ull + 2ull * 16ull * kPad * 4ull +
           2ull * (64ull + 128ull) * 4ull + 512ull)
        : (3ull * (128ull * 64ull + 128ull * 64ull) + 34816ull + 2ull * 32ull * kPad * 4ull +
           2ull * (128ull + 128ull) * 4ull + 512ull);
  }
  return (bm == 64)
      ? (4ull * (64ull * 64ull + 128ull * 64ull) + 2ull * 64ull * 64ull + 2ull * 16ull * kPad * 4ull +
         2ull * (64ull + 128ull) * 4ull + 512ull)
      : (4ull * (128ull * 64ull + 128ull * 64ull) + 2ull * 128ull * 64ull + 2ull * 32ull * kPad * 4ull +
         2ull * (128ull + 128ull) * 4ull + 512ull);
}

template <int BM = 128, int STAGES = 4, int GROUP = 8, bool DO_SUM4 = false, bool USE_CS_STORE = false, int SPLIT_MODE = 0>
__global__ __launch_bounds__((BM == 128 ? 384 : 256), 1) void k_pearl_infer_ws_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const __grid_constant__ CUtensorMap tmap_ap,
    const __grid_constant__ CUtensorMap tmap_bp,
    const __grid_constant__ CUtensorMap tmap_d0,
    const __grid_constant__ CUtensorMap tmap_d1,
    const __grid_constant__ CUtensorMap tmap_d2,
    const __grid_constant__ CUtensorMap tmap_d3,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    InferOut4 d_out4,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    const __nv_bfloat16* __restrict__ sum3_part = nullptr, size_t sum3_slot = 0,
    DecodeStats* __restrict__ d_dec_stats = nullptr,
    int split_param = 0, int out_ld_per_slice = 0,
    uint32_t* __restrict__ d_hit_lock = nullptr,
    const uint32_t* __restrict__ d_seed_b8 = nullptr,
    uint32_t infer_flags = 0u,
    const uint16_t* __restrict__ ap_ue = nullptr,
    const uint16_t* __restrict__ bp_ue = nullptr) {
  static_assert(BM == 64 || BM == 128, "k_pearl_infer_ws_tma requires BM=64 or BM=128");
  static_assert((!DO_SUM4 && STAGES == 4) || (DO_SUM4 && STAGES == 3),
                "k_pearl_infer_ws_tma requires STAGES=4 (!DO_SUM4) or STAGES=3 (DO_SUM4)");
  constexpr int NUM_MMA_WARPS = (BM == 128) ? 8 : 4;
  constexpr int PROD_WID = NUM_MMA_WARPS;          // 8 (BM=128) or 4 (BM=64)
  constexpr int B3_WID = PROD_WID + 1;             // 9 (BM=128) or 5 (BM=64)
  constexpr uint32_t MMA_REGS = (BM == 128) ? 224u : 232u;
  constexpr uint32_t PROD_REGS = (BM == 128) ? 56u : 80u;
  constexpr int SA_BYTES = BM * 64;                // 4096 or 8192
  constexpr int SB_BYTES = 128 * 64;               // 8192
  constexpr int NUM_LT = BM / 4;                   // 16 or 32 lottery 4x128 tiles per CTA
  constexpr int EPI_OFF = STAGES * (SA_BYTES + SB_BYTES);
  constexpr int EPI_BYTES = DO_SUM4 ? (BM * 272) : (2 * BM * 64);  // sOut or 2-stage sD
  constexpr int EXT_SLOT_BYTES = NUM_LT * kSextPad * 4;            // 1088 or 2176 (64B aligned)
  constexpr int EXT_OFF = EPI_OFF + EPI_BYTES;
  constexpr int INV_SLOT_BYTES = (BM + 128) * 4;                   // 768 or 1024 (256B aligned)
  constexpr int INV_OFF = EXT_OFF + 2 * EXT_SLOT_BYTES;
  constexpr int META_OFF = INV_OFF + 2 * INV_SLOT_BYTES;
  static_assert((EPI_OFF & 511) == 0, "sD/sOut must be 512B aligned for TMA SWIZZLE_64B");
  static_assert((META_OFF & 63) == 0, "WsInferMeta must be 64B aligned");
  static_assert(size_t(META_OFF + 512) == ws_infer_smem_bytes(BM, DO_SUM4), "SMEM layout size mismatch");

  const int grid_m = (m + BM - 1) / BM;
  const int grid_n = (n + 127) >> 7;
  const int total_tiles = grid_m * grid_n;
  const int n_k64 = k >> 6;
  if (blockIdx.x >= total_tiles || n_k64 <= 0) return;

  const int tid = threadIdx.x;  // 0..383 (BM=128) or 0..255 (BM=64)
  const int wid = tid >> 5;
  const int lane = tid & 31;

  // Dynamic SMEM starts at exact offset 0 (512B/1024B-aligned for SWIZZLE_64B). Zero static SMEM!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;
  uint8_t* sEpi = smem + EPI_OFF;
  uint32_t* sExt = reinterpret_cast<uint32_t*>(smem + EXT_OFF);
  float* sInv = reinterpret_cast<float*>(smem + INV_OFF);
  WsInferMeta* meta = reinterpret_cast<WsInferMeta*>(smem + META_OFF);

  if (wid == PROD_WID && tma::elect_one_sync()) {
    tma::prefetch_descriptor(&tmap_a);
    tma::prefetch_descriptor(&tmap_b);
    tma::prefetch_descriptor(&tmap_ap);
    tma::prefetch_descriptor(&tmap_bp);
    if constexpr (!DO_SUM4) {
      tma::prefetch_descriptor(&tmap_d0);
      if constexpr (SPLIT_MODE >= 1) tma::prefetch_descriptor(&tmap_d1);
      if constexpr (SPLIT_MODE == 2) {
        tma::prefetch_descriptor(&tmap_d2);
        tma::prefetch_descriptor(&tmap_d3);
      }
    }
  }
  if (wid == 0 && tma::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&meta->tma_full[s], 1u);
      tma::mbarrier_init(&meta->tma_empty[s], uint32_t(NUM_MMA_WARPS));
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      tma::mbarrier_init(&meta->fold_full[e], uint32_t(NUM_MMA_WARPS));
      tma::mbarrier_init(&meta->fold_empty[e], 1u);
    }
    tma::fence_mbarrier_init_release();
  }

  // Wait for upstream A-prep (k_noisy_quant) before reading A_prime, A_peel, inv_alpha_a, d_a_keys!
  gemm_pdl_wait();

  if (tid == 0) {
    meta->mine_on = decode_mine_active(d_dec_stats) ? 1u : 0u;
  }
  if (tid < 8 && d_a_keys != nullptr && d_bound8 != nullptr) {
    meta->jp_key[tid] = d_a_keys->jackpot_key[tid];
    meta->bound[tid] = d_bound8[tid];
  }
  __syncthreads();
  const bool mine_on = (meta->mine_on != 0u);

  if (wid >= PROD_WID) {
    // Producer Warpgroup (128 threads): UNIFORM setmaxnreg.dec BEFORE branching on wid!
    warpgroup_reg_dealloc<PROD_REGS>();
    if (wid == PROD_WID) {
      // === TMA 2D Producer (FP8 A/B K-tiles + aliased BF16 Peel on the SAME AB ring, ZERO stall!) ===
      if (lane == 0) {
        const bool along_m = (infer_flags & kInferFlagAlongM) != 0u;
        const bool evict_b = (infer_flags & kInferFlagEvictB) != 0u;
        const bool mxfp8_peel = (infer_flags & kInferFlagMxfp8Peel) != 0u;
        int prod_st = 0;
        uint32_t prod_empty_parity = 0u;
        uint32_t prod_step = 0u;

        auto fill_ring_slot = [&](const CUtensorMap* tm_a, const CUtensorMap* tm_b,
                                  int32_t x_coord, int32_t y_a, int32_t y_b) {
          if (prod_step >= uint32_t(STAGES)) {
            tma::mbarrier_wait_parity(&meta->tma_empty[prod_st], prod_empty_parity);
          }
          tma::mbarrier_arrive_expect_tx(&meta->tma_full[prod_st], uint32_t(SA_BYTES + SB_BYTES));
          tma::load_2d(sA + prod_st * SA_BYTES, tm_a, x_coord, y_a, &meta->tma_full[prod_st]);
          if (evict_b) {
            tma::load_2d_evict_first(sB + prod_st * SB_BYTES, tm_b, x_coord, y_b, &meta->tma_full[prod_st]);
          } else {
            tma::load_2d(sB + prod_st * SB_BYTES, tm_b, x_coord, y_b, &meta->tma_full[prod_st]);
          }
          ++prod_step;
          if (++prod_st == STAGES) {
            prod_st = 0;
            if (prod_step > uint32_t(STAGES)) prod_empty_parity ^= 1u;
          }
        };

        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
          int tile_m, tile_n;
          swizzle_cta_l2<GROUP>(tile_idx, grid_m, grid_n, tile_m, tile_n, along_m);
          const int row_cta = tile_m * BM;
          const int col_cta = tile_n << 7;

          for (int kt = 0; kt < n_k64; ++kt) {
            fill_ring_slot(&tmap_a, &tmap_b, kt << 6, row_cta, col_cta);
          }
          if (mxfp8_peel) {
            // Alias 1 MXFP8 peel slot (x=0, 64 E4M3 bytes) directly onto the AB ring!
            fill_ring_slot(&tmap_ap, &tmap_bp, 0, row_cta, col_cta);
          } else {
            // Alias 2 BF16 peel halves (x=0, x=64 bytes = 32 BF16 cols each) directly onto the AB ring!
            fill_ring_slot(&tmap_ap, &tmap_bp, 0, row_cta, col_cta);
            fill_ring_slot(&tmap_ap, &tmap_bp, 64, row_cta, col_cta);
          }
        }

        if (mine_on && blockIdx.x == 0 && d_dec_stats != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->calls), 1ull);
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->total_flops),
                    2ull * (uint64_t)m * (uint64_t)n * (uint64_t)k);
        }
      }
      return;
    }

    if (wid == B3_WID) {
      // === Dedicated Async BLAKE3 Lottery Consumer (rolled BLAKE3, stride-17 sExt!) ===
      if (!mine_on) return;

      for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
        const int ext_slot = iter & 1;
        const uint32_t full_phase = (iter >> 1) & 1u;
        tma::mbarrier_wait_parity(&meta->fold_full[ext_slot], full_phase);

        const int row_cta = meta->tile_row_cta[ext_slot];
        const int tile_n = meta->tile_col_idx[ext_slot];
        const uint32_t* sExt_slot = sExt + ext_slot * (NUM_LT * kSextPad);
        uint32_t msg[16];
        if (lane < NUM_LT) {
#pragma unroll
          for (int w = 0; w < 16; ++w) msg[w] = sExt_slot[lane * kSextPad + w];
        }

        // Immediately free ping-pong slot BEFORE running BLAKE3 so MMA warps never stall!
        __syncwarp();
        if (lane == 0) ws_mbarrier_arrive(&meta->fold_empty[ext_slot]);

        const int lt_row_base = row_cta + lane * 4;
        const bool in_bounds = (lane < NUM_LT) && (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
        bool local_hit = false;
        uint32_t digest[8] = {};
        if (in_bounds) {
          uint32_t jp_key[8], bound[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            jp_key[i] = meta->jp_key[i];
            bound[i] = meta->bound[i];
          }
          blake3_compress_rolled(jp_key, msg, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
          local_hit = digest_le_bound(digest, bound);
        }
        publish_v4_hit(local_hit, digest, lt_row_base, tile_n, m, n, k,
                       d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
                       nonce_id, layer_id, d_hit, d_hit_lock,
                       d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane);
      }
    }
    return;
  }

  // === MMA Consumer Warps (BM=128: 4x2 warps; BM=64: 2x2 warps -> BOTH 32x64/warp, WARP_M_TILES=2!) ===
  warpgroup_reg_alloc<MMA_REGS>();
  const int warp_m = wid >> 1;  // 0..3 (BM=128) or 0..1 (BM=64)
  const int warp_n = wid & 1;   // 0..1
  const int wm = warp_m * 32;
  const int wn = warp_n * 64;
  const int g = lane >> 2;
  const int q = lane & 3;

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  const uint32_t sa_base0 = smem_u32(sA) + uint32_t(tma::sw64_tma(wm + la_r, la_k));
  const uint32_t sb_base0 = smem_u32(sB) + uint32_t(tma::sw64_tma(wn + lb_n + lb_r, lb_k));

  int cons_st = 0;
  uint32_t cons_parity = 0u;
  uint32_t sa_cur0 = sa_base0;
  uint32_t sb_cur0 = sb_base0;

  auto advance_cons = [&]() {
    if (++cons_st == STAGES) {
      cons_st = 0;
      cons_parity ^= 1u;
      sa_cur0 = sa_base0;
      sb_cur0 = sb_base0;
    } else {
      sa_cur0 += SA_BYTES;
      sb_cur0 += SB_BYTES;
    }
  };

  const bool along_m = (infer_flags & kInferFlagAlongM) != 0u;
  for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
    int tile_m, tile_n;
    swizzle_cta_l2<GROUP>(tile_idx, grid_m, grid_n, tile_m, tile_n, along_m);
    const int row_cta = tile_m * BM;
    const int col_cta = tile_n << 7;

    // 0) Stage inv_alpha_a & inv_alpha_b asynchronously via cp.async.ca into ping-pong sInv[iter & 1]
    //    BEFORE the K-loop (100% hidden behind FP8 K-loop + fold + BF16 peel MMA; zero Warp 8 touch!).
    const int inv_slot = iter & 1;
    float* sInvA = sInv + inv_slot * (BM + 128);
    float* sInvB = sInvA + BM;
    if constexpr (BM == 128) {
      if (tid < 128) {
        const int ga = row_cta + tid;
        cp_async4_ca(smem_u32(&sInvA[tid]), inv_alpha_a + ga, ga < m);
      } else {
        const int cb = tid - 128;
        const int gb = col_cta + cb;
        cp_async4_ca(smem_u32(&sInvB[cb]), inv_alpha_b + gb, gb < n);
      }
    } else {
      if (tid < 64) {
        const int ga = row_cta + tid;
        cp_async4_ca(smem_u32(&sInvA[tid]), inv_alpha_a + ga, ga < m);
      }
      {
        const int gb = col_cta + tid;
        cp_async4_ca(smem_u32(&sInvB[tid]), inv_alpha_b + gb, gb < n);
      }
    }
    cp_async_commit();

    float acc[2][8][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    // 1) FP8 mainloop (ZERO __syncthreads(), continuous 4-stage TMA ring across persistent tiles!)
    for (int kt = 0; kt < n_k64; ++kt) {
      tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

      uint32_t b[4][4];
      uint32_t a0[2][4], a1[2][4];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur0 + np * 1024u);
      }
      ldmatrix_x4(a0[0][0], a0[0][1], a0[0][2], a0[0][3], sa_cur0);
      ldmatrix_x4(a0[1][0], a0[1][1], a0[1][2], a0[1][3], sa_cur0 + 1024u);

      const uint32_t sa_cur1 = sa_cur0 ^ 32u;
      const uint32_t sb_cur1 = sb_cur0 ^ 32u;

      // k_sub = 0, mi = 0
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                               acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                               a0[0][0], a0[0][1], a0[0][2], a0[0][3], b[np][0], b[np][1],
                               acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                               acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                               acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                               a0[0][0], a0[0][1], a0[0][2], a0[0][3], b[np][2], b[np][3],
                               acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                               acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3]);
      }
      // Hoist BOTH a1[0] and a1[1] before mi=1 MMAs so ldmatrix overlaps with MMAs!
      ldmatrix_x4(a1[0][0], a1[0][1], a1[0][2], a1[0][3], sa_cur1);
      ldmatrix_x4(a1[1][0], a1[1][1], a1[1][2], a1[1][3], sa_cur1 + 1024u);

      // k_sub = 0, mi = 1 + prefetch b1 into dead b[np] slots
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_unit(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                               acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                               a0[1][0], a0[1][1], a0[1][2], a0[1][3], b[np][0], b[np][1],
                               acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                               acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3]);
        mma_m16n8k32_mxf8_unit(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                               acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                               a0[1][0], a0[1][1], a0[1][2], a0[1][3], b[np][2], b[np][3],
                               acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                               acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3]);
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
      }

      // CRITICAL Blackwell WAR fence: order generic-proxy ldmatrix reads before async-proxy TMA writes!
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

      // k_sub = 1: 100% register-resident QMMAs overlapping TMA producer!
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }

      advance_cons();
    }

    // 2) Parallel lottery fold -> hand off to Async BLAKE3 warp and IMMEDIATELY proceed to peel!
    if (mine_on) {
      const int ext_slot = iter & 1;
      if (iter >= 2) {
        tma::mbarrier_wait_parity(&meta->fold_empty[ext_slot], ((iter >> 1) - 1) & 1u);
      }
      fold_lottery_2x2_parallel<2>(acc, sExt + ext_slot * (NUM_LT * kSextPad), wm, warp_n, g, q);
      if (wid == 0 && lane == 0) {
        meta->tile_row_cta[ext_slot] = row_cta;
        meta->tile_col_idx[ext_slot] = tile_n;
      }
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->fold_full[ext_slot]);
    }

    // 3) Fused rank-64 peel MMA (MXFP8 1-slot OR BF16 2-slot) directly from AB-ring (ZERO extra sPeel SMEM!)
    if ((infer_flags & kInferFlagMxfp8Peel) != 0u) {
      uint32_t sfa[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ra = row_cta + wm + mi * 16 + g + 8 * (lane & 1);
        sfa[mi] = (ra < m) ? uint32_t(__ldg(ap_ue + ra)) : 0x7F7Fu;
      }
      uint32_t sfb[8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int rb = col_cta + wn + ni * 8 + g;
        sfb[ni] = (rb < n) ? uint32_t(__ldg(bp_ue + rb)) : 0x7F7Fu;
      }

      tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);
      uint32_t pb[4][4];
      uint32_t pa0[2][4], pa1[2][4];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur0 + np * 1024u);
      }
      ldmatrix_x4(pa0[0][0], pa0[0][1], pa0[0][2], pa0[0][3], sa_cur0);
      ldmatrix_x4(pa0[1][0], pa0[1][1], pa0[1][2], pa0[1][3], sa_cur0 + 1024u);

      const uint32_t sa_cur1 = sa_cur0 ^ 32u;
      const uint32_t sb_cur1 = sb_cur0 ^ 32u;

#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_scaled<0>(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                                    acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                                    pa0[0][0], pa0[0][1], pa0[0][2], pa0[0][3], pb[np][0], pb[np][1],
                                    acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                                    acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                                    sfa[0], sfb[np * 2 + 0]);
        mma_m16n8k32_mxf8_scaled<0>(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                                    acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                                    pa0[0][0], pa0[0][1], pa0[0][2], pa0[0][3], pb[np][2], pb[np][3],
                                    acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                                    acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                                    sfa[0], sfb[np * 2 + 1]);
      }
      ldmatrix_x4(pa1[0][0], pa1[0][1], pa1[0][2], pa1[0][3], sa_cur1);
      ldmatrix_x4(pa1[1][0], pa1[1][1], pa1[1][2], pa1[1][3], sa_cur1 + 1024u);

#pragma unroll
      for (int np = 0; np < 4; ++np) {
        mma_m16n8k32_mxf8_scaled<0>(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                                    acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                    pa0[1][0], pa0[1][1], pa0[1][2], pa0[1][3], pb[np][0], pb[np][1],
                                    acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                                    acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                    sfa[1], sfb[np * 2 + 0]);
        mma_m16n8k32_mxf8_scaled<0>(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                                    acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                    pa0[1][0], pa0[1][1], pa0[1][2], pa0[1][3], pb[np][2], pb[np][3],
                                    acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                                    acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                    sfa[1], sfb[np * 2 + 1]);
        ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur1 + np * 1024u);
      }

      // CRITICAL Blackwell WAR fence before releasing AB-ring peel slot back to Producer!
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_scaled<1>(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                      acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                      pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][0], pb[np][1],
                                      acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                      acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                      sfa[mi], sfb[np * 2 + 0]);
          mma_m16n8k32_mxf8_scaled<1>(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                      acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                      pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][2], pb[np][3],
                                      acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                      acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                      sfa[mi], sfb[np * 2 + 1]);
        }
      }
      advance_cons();
    } else {
#pragma unroll
      for (int ph = 0; ph < 2; ++ph) {
        tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

        uint32_t pb[4][4];
        uint32_t pa0[2][4], pa1[2][4];
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur0 + np * 1024u);
        }
        ldmatrix_x4(pa0[0][0], pa0[0][1], pa0[0][2], pa0[0][3], sa_cur0);
        ldmatrix_x4(pa0[1][0], pa0[1][1], pa0[1][2], pa0[1][3], sa_cur0 + 1024u);

        const uint32_t sa_cur1 = sa_cur0 ^ 32u;
        const uint32_t sb_cur1 = sb_cur0 ^ 32u;

#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k16_bf16(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                            acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                            pa0[0][0], pa0[0][1], pa0[0][2], pa0[0][3], pb[np][0], pb[np][1],
                            acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                            acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3]);
          mma_m16n8k16_bf16(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                            acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                            pa0[0][0], pa0[0][1], pa0[0][2], pa0[0][3], pb[np][2], pb[np][3],
                            acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                            acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3]);
        }
        ldmatrix_x4(pa1[0][0], pa1[0][1], pa1[0][2], pa1[0][3], sa_cur1);
        ldmatrix_x4(pa1[1][0], pa1[1][1], pa1[1][2], pa1[1][3], sa_cur1 + 1024u);

#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k16_bf16(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                            acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                            pa0[1][0], pa0[1][1], pa0[1][2], pa0[1][3], pb[np][0], pb[np][1],
                            acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1],
                            acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3]);
          mma_m16n8k16_bf16(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                            acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                            pa0[1][0], pa0[1][1], pa0[1][2], pa0[1][3], pb[np][2], pb[np][3],
                            acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1],
                            acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3]);
          ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur1 + np * 1024u);
        }

        // CRITICAL Blackwell WAR fence before releasing AB-ring peel slot back to Producer!
        tma::fence_proxy_async_shared();
        __syncwarp();
        if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k16_bf16(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                              acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                              pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][0], pb[np][1],
                              acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                              acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
            mma_m16n8k16_bf16(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                              acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                              pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][2], pb[np][3],
                              acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                              acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          }
        }

        advance_cons();
      }
    }

    // On this CTA's final tile, release dependent kernel right after peel MMA before epilogue drain!
    if (tile_idx + gridDim.x >= total_tiles) {
      gemm_pdl_launch_dependents();
    }

    // 4) Epilogue: 2-stage subtiled TMA store (!DO_SUM4) or SMEM-staged STG.E.128 DO_SUM4!
    if constexpr (!DO_SUM4) {
      store_tma_epilogue_ws<BM, USE_CS_STORE, SPLIT_MODE>(
          acc, sEpi, sInvA, sInvB, &tmap_d0, &tmap_d1, &tmap_d2, &tmap_d3,
          split_param, row_cta, col_cta, wm, warp_n, g, q, wid, lane, iter);
    } else {
      store_bf162_epilogue_ws<BM, DO_SUM4, USE_CS_STORE, SPLIT_MODE>(
          acc, sEpi, sInvA, sInvB, d_out4, split_param, out_ld_per_slice, sum3_part, sum3_slot,
          m, n, row_cta, col_cta, wm, wn, g, q, tid);
    }
  }

  // Drain final pending TMA store reads before exiting CTA!
  if constexpr (!DO_SUM4) {
    if (wid == 0 && lane == 0) {
      tma::cp_async_bulk_wait_group_read<0>();
    }
  }
}

// ============================================================================
// Warp-Specialized Persistent 128x256 TMA + Peel-on-AB-Ring (MXFP8 & BF16) +
// Per-Warp 2-Stage 8x32 TMA-Store / Reg-Only DO_SUM4 + 2x Async Rolled BLAKE3 Infer GEMM:
//   - Mirrors k_pearl_mine_ws_tma_128x256: STAGES=3, 384 threads (12 warps = 3 aligned WGs),
//     Warps 0..7 = 2x4 MMA warps (64x64/warp, 128 acc regs, setmaxnreg<224>!),
//     Warps 8..11 = setmaxnreg<56> (256*224 + 128*56 = 64,512 exact!):
//       Warp 8 = TMA 2D producer (1x A + 2x B + aliased 1-slot MXFP8 or 2-slot BF16 peel),
//       Warps 9 & 10 = 2 async rolled BLAKE3 warps (left 128 cols & right 128 cols).
//   - SMEM budget:
//       !DO_SUM4: 73,728 (sA+sB) + 8,192 (8*2*512B sEpi) + 8,704 (sExt) + 3,072 (sInv) + 512 (meta) = 94,208 B (92.0 KB)
//        DO_SUM4: 73,728 (sA+sB) +     0 (reg-only sum4) + 8,704 (sExt) + 3,072 (sInv) + 512 (meta) = 86,016 B (84.0 KB)
//   - Handles all N % 256 == 0 prefill projections (wq_a, wkv, fused wq_a+wkv, TOA wq_b, cat4 wq_b, wo_b + sum4!).
// ============================================================================
struct alignas(64) WsInfer256Meta {
  uint64_t tma_full[3];
  uint64_t tma_empty[3];
  uint64_t fold_full[2][2];   // [half_n][ext_slot]
  uint64_t fold_empty[2][2];  // [half_n][ext_slot]
  uint32_t jp_key[8];
  uint32_t bound[8];
  int32_t tile_row_cta[2][2]; // [half_n][ext_slot]
  int32_t tile_col_idx[2][2]; // [half_n][ext_slot] (in 128-col lottery tile units = tile_n * 2 + half_n)
  uint32_t mine_on;
  uint32_t pad[11];
};
static_assert(sizeof(WsInfer256Meta) <= 512, "WsInfer256Meta must fit within 512B budget");

constexpr size_t ws_infer_256_smem_bytes(bool do_sum4) {
  constexpr size_t kPad = size_t(kSextPad);
  constexpr size_t kAB = 3ull * (128ull * 64ull + 256ull * 64ull);     // 73,728 B
  constexpr size_t kExt = 2ull * 64ull * kPad * 4ull;                  //  8,704 B
  constexpr size_t kInv = 2ull * (128ull + 256ull) * 4ull;             //  3,072 B
  constexpr size_t kMeta = 512ull;                                     //    512 B
  const size_t kEpi = do_sum4 ? 0ull : (8ull * 2ull * 8ull * 64ull);   // 0 B or 8,192 B
  return kAB + kEpi + kExt + kInv + kMeta;  // 86,016 B (DO_SUM4) or 94,208 B (!DO_SUM4)
}

template <int STAGES = 3, int GROUP = 8, bool DO_SUM4 = false, bool USE_CS_STORE = false, int SPLIT_MODE = 0>
__global__ __launch_bounds__(384, 1) void k_pearl_infer_ws_tma_128x256(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    const __grid_constant__ CUtensorMap tmap_ap,
    const __grid_constant__ CUtensorMap tmap_bp,
    const __grid_constant__ CUtensorMap tmap_d0,
    const __grid_constant__ CUtensorMap tmap_d1,
    const __grid_constant__ CUtensorMap tmap_d2,
    const __grid_constant__ CUtensorMap tmap_d3,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    InferOut4 d_out4,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t nonce_id, uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    const __nv_bfloat16* __restrict__ sum3_part = nullptr, size_t sum3_slot = 0,
    DecodeStats* __restrict__ d_dec_stats = nullptr,
    int split_param = 0,
    uint32_t* __restrict__ d_hit_lock = nullptr,
    const uint32_t* __restrict__ d_seed_b8 = nullptr,
    uint32_t infer_flags = 0u,
    const uint16_t* __restrict__ ap_ue = nullptr,
    const uint16_t* __restrict__ bp_ue = nullptr) {
  static_assert(STAGES == 3, "k_pearl_infer_ws_tma_128x256 requires STAGES=3");
  static_assert(!DO_SUM4 || SPLIT_MODE == 0, "DO_SUM4 only supports SPLIT_MODE=0");
  constexpr int SA_BYTES = 128 * 64;                      // 8,192 B
  constexpr int SB_BYTES = 256 * 64;                      // 16,384 B (left 128x64 + right 128x64)
  constexpr int NUM_LT_HALF = 32;                         // 32 lottery tiles per 128x128 half
  constexpr int NUM_LT = 64;                              // 64 lottery tiles per 128x256 CTA
  constexpr int EPI_OFF = STAGES * (SA_BYTES + SB_BYTES); // 73,728 B (4096B aligned!)
  constexpr int EPI_BYTES = DO_SUM4 ? 0 : (8 * 2 * 512);  // 0 B or 8,192 B (per-warp 2-stage 8x32)
  constexpr int EXT_SLOT_BYTES = NUM_LT * kSextPad * 4;   // 4,352 B (128B aligned, 0 bank conflicts!)
  constexpr int EXT_OFF = EPI_OFF + EPI_BYTES;
  constexpr int INV_SLOT_BYTES = (128 + 256) * 4;         // 1,536 B (256B aligned)
  constexpr int INV_OFF = EXT_OFF + 2 * EXT_SLOT_BYTES;
  constexpr int META_OFF = INV_OFF + 2 * INV_SLOT_BYTES;
  static_assert((EPI_OFF & 511) == 0, "sEpi must be 512B aligned for TMA SWIZZLE_64B");
  static_assert((META_OFF & 63) == 0, "WsInfer256Meta must be 64B aligned");
  static_assert(size_t(META_OFF + 512) == ws_infer_256_smem_bytes(DO_SUM4), "WsInfer256 SMEM layout mismatch");
  static_assert(size_t(META_OFF + 512) <= 98304ull, "WsInfer256 SMEM must stay <= 96 KiB");

  const int grid_m = (m + 127) >> 7;
  const int grid_n = n >> 8;
  const int total_tiles = grid_m * grid_n;
  const int n_k64 = k >> 6;
  if (blockIdx.x >= total_tiles || n_k64 <= 0) return;

  const int tid = threadIdx.x;  // 0..383 (12 warps = 3 aligned 128-thread warpgroups)
  const int wid = tid >> 5;     // 0..11
  const int lane = tid & 31;

  // Dynamic SMEM starts at exact offset 0 (512B/1024B-aligned for SWIZZLE_64B). Zero static SMEM!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;
  uint8_t* sEpi = smem + EPI_OFF;
  uint32_t* sExt = reinterpret_cast<uint32_t*>(smem + EXT_OFF);
  float* sInv = reinterpret_cast<float*>(smem + INV_OFF);
  WsInfer256Meta* meta = reinterpret_cast<WsInfer256Meta*>(smem + META_OFF);

  if (wid == 8 && tma::elect_one_sync()) {
    tma::prefetch_descriptor(&tmap_a);
    tma::prefetch_descriptor(&tmap_b);
    tma::prefetch_descriptor(&tmap_ap);
    tma::prefetch_descriptor(&tmap_bp);
    if constexpr (!DO_SUM4) {
      tma::prefetch_descriptor(&tmap_d0);
      if constexpr (SPLIT_MODE >= 1) tma::prefetch_descriptor(&tmap_d1);
      if constexpr (SPLIT_MODE == 2) {
        tma::prefetch_descriptor(&tmap_d2);
        tma::prefetch_descriptor(&tmap_d3);
      }
    }
  }
  if (wid == 0 && tma::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      tma::mbarrier_init(&meta->tma_full[s], 1u);
      tma::mbarrier_init(&meta->tma_empty[s], 8u);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        tma::mbarrier_init(&meta->fold_full[h][e], 4u);
        tma::mbarrier_init(&meta->fold_empty[h][e], 1u);
      }
    }
    tma::fence_mbarrier_init_release();
  }

  // Wait for upstream A-prep (k_noisy_quant) before reading A_prime, A_peel, inv_alpha_a, d_a_keys!
  gemm_pdl_wait();

  if (tid == 0) {
    meta->mine_on = decode_mine_active(d_dec_stats) ? 1u : 0u;
  }
  if (tid < 8 && d_a_keys != nullptr && d_bound8 != nullptr) {
    meta->jp_key[tid] = d_a_keys->jackpot_key[tid];
    meta->bound[tid] = d_bound8[tid];
  }
  __syncthreads();
  const bool mine_on = (meta->mine_on != 0u);

  if (wid >= 8) {
    // Warpgroup 2 (warps 8..11 = 128 threads): UNIFORM setmaxnreg.dec<56> BEFORE branching on wid!
    // Total CTA regs = 256 * 224 + 128 * 56 = 57,344 + 7,168 = 64,512 (exact sm_121a limit!).
    warpgroup_reg_dealloc<56u>();
    if (wid == 8) {
      // === WARP 8: Dedicated TMA 2D Producer (1x A + 2x B + aliased MXFP8 or BF16 peel!) ===
      if (lane == 0) {
        const bool along_m = (infer_flags & kInferFlagAlongM) != 0u;
        const bool evict_b = (infer_flags & kInferFlagEvictB) != 0u;
        const bool mxfp8_peel = (infer_flags & kInferFlagMxfp8Peel) != 0u;
        int prod_st = 0;
        uint32_t prod_empty_parity = 0u;
        uint32_t prod_step = 0u;

        auto fill_ring_slot = [&](const CUtensorMap* tm_a, const CUtensorMap* tm_b,
                                  int32_t x_coord, int32_t y_a, int32_t y_b) {
          if (prod_step >= uint32_t(STAGES)) {
            tma::mbarrier_wait_parity(&meta->tma_empty[prod_st], prod_empty_parity);
          }
          tma::mbarrier_arrive_expect_tx(&meta->tma_full[prod_st], uint32_t(SA_BYTES + SB_BYTES));
          tma::load_2d(sA + prod_st * SA_BYTES, tm_a, x_coord, y_a, &meta->tma_full[prod_st]);
          if (evict_b) {
            tma::load_2d_evict_first(sB + prod_st * SB_BYTES, tm_b, x_coord, y_b, &meta->tma_full[prod_st]);
            tma::load_2d_evict_first(sB + prod_st * SB_BYTES + 8192, tm_b, x_coord, y_b + 128, &meta->tma_full[prod_st]);
          } else {
            tma::load_2d(sB + prod_st * SB_BYTES, tm_b, x_coord, y_b, &meta->tma_full[prod_st]);
            tma::load_2d(sB + prod_st * SB_BYTES + 8192, tm_b, x_coord, y_b + 128, &meta->tma_full[prod_st]);
          }
          ++prod_step;
          if (++prod_st == STAGES) {
            prod_st = 0;
            if (prod_step > uint32_t(STAGES)) prod_empty_parity ^= 1u;
          }
        };

        for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
          int tile_m, tile_n;
          swizzle_cta_l2<GROUP>(tile_idx, grid_m, grid_n, tile_m, tile_n, along_m);
          const int row_cta = tile_m << 7;
          const int col_cta = tile_n << 8;

          for (int kt = 0; kt < n_k64; ++kt) {
            fill_ring_slot(&tmap_a, &tmap_b, kt << 6, row_cta, col_cta);
          }
          if (mxfp8_peel) {
            // 1 single AB-ring slot for MXFP8 rank-64 peel (64 E4M3 bytes)!
            fill_ring_slot(&tmap_ap, &tmap_bp, 0, row_cta, col_cta);
          } else {
            // 2 AB-ring slots for BF16 rank-64 peel (x=0, x=64 bytes = 32 BF16 cols each)!
            fill_ring_slot(&tmap_ap, &tmap_bp, 0, row_cta, col_cta);
            fill_ring_slot(&tmap_ap, &tmap_bp, 64, row_cta, col_cta);
          }
        }

        if (mine_on && blockIdx.x == 0 && d_dec_stats != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->calls), 1ull);
          atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->total_flops),
                    2ull * (uint64_t)m * (uint64_t)n * (uint64_t)k);
        }
      }
      return;
    }

    if (wid == 9 || wid == 10) {
      // === WARPS 9 & 10: 2 Async BLAKE3 Consumer Warps (left 128 cols & right 128 cols, rolled BLAKE3!) ===
      if (!mine_on) return;
      const int h = wid - 9;  // 0 = left 128 cols (sExt[0..31]), 1 = right 128 cols (sExt[32..63])
      for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
        const int ext_slot = iter & 1;
        const uint32_t full_phase = (iter >> 1) & 1u;
        tma::mbarrier_wait_parity(&meta->fold_full[h][ext_slot], full_phase);

        const int row_cta = meta->tile_row_cta[h][ext_slot];
        const int col_tile_128 = meta->tile_col_idx[h][ext_slot];
        const uint32_t* sExt_h = sExt + ext_slot * (NUM_LT * kSextPad) + h * (NUM_LT_HALF * kSextPad);
        uint32_t msg[16];
#pragma unroll
        for (int w = 0; w < 16; ++w) msg[w] = sExt_h[lane * kSextPad + w];

        // Release ping-pong slot BEFORE BLAKE3 compression so MMA warps never stall!
        __syncwarp();
        if (lane == 0) ws_mbarrier_arrive(&meta->fold_empty[h][ext_slot]);

        const int lt_row_base = row_cta + lane * 4;
        const bool in_bounds = (lt_row_base + 4 <= m) && ((col_tile_128 * 128 + 128) <= n);
        bool local_hit = false;
        uint32_t digest[8] = {};
        if (in_bounds) {
          uint32_t jp_key[8], bound[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            jp_key[i] = meta->jp_key[i];
            bound[i] = meta->bound[i];
          }
          blake3_compress_rolled(jp_key, msg, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
          local_hit = digest_le_bound(digest, bound);
        }
        publish_v4_hit(local_hit, digest, lt_row_base, col_tile_128, m, n, k,
                       d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
                       nonce_id, layer_id, d_hit, d_hit_lock,
                       d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane);
      }
    }
    return;
  }

  // === WARPS 0..7: 8 FP8 MMA Consumer Warps (2x4 layout = 64x64/warp, 128 acc regs!) ===
  warpgroup_reg_alloc<224u>();
  const int half_n = wid >> 2;      // 0 (cols 0..127) or 1 (cols 128..255)
  const int sub_wid = wid & 3;      // 0..3 (exact 2x2 layout per 128x128 half)
  const int warp_m = sub_wid >> 1;  // 0..1
  const int warp_n = sub_wid & 1;   // 0..1
  const int wm = warp_m * 64;
  const int wn_local = warp_n * 64;
  const int wn_cta = half_n * 128 + wn_local;
  const int g = lane >> 2;
  const int q = lane & 3;

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  const uint32_t sa_base0 = smem_u32(sA) + uint32_t(tma::sw64_tma(wm + la_r, la_k));
  const uint32_t sb_base0 = smem_u32(sB + half_n * 8192) + uint32_t(tma::sw64_tma(wn_local + lb_n + lb_r, lb_k));

  int cons_st = 0;
  uint32_t cons_parity = 0u;
  uint32_t sa_cur0 = sa_base0;
  uint32_t sb_cur0 = sb_base0;

  auto advance_cons = [&]() {
    if (++cons_st == STAGES) {
      cons_st = 0;
      cons_parity ^= 1u;
      sa_cur0 = sa_base0;
      sb_cur0 = sb_base0;
    } else {
      sa_cur0 += SA_BYTES;
      sb_cur0 += SB_BYTES;
    }
  };

  const bool along_m = (infer_flags & kInferFlagAlongM) != 0u;
  const bool mxfp8_peel = (infer_flags & kInferFlagMxfp8Peel) != 0u;

  for (int tile_idx = blockIdx.x, iter = 0; tile_idx < total_tiles; tile_idx += gridDim.x, ++iter) {
    int tile_m, tile_n;
    swizzle_cta_l2<GROUP>(tile_idx, grid_m, grid_n, tile_m, tile_n, along_m);
    const int row_cta = tile_m << 7;
    const int col_cta = tile_n << 8;

    // 0) Stage inv_alpha_a (128 floats) & inv_alpha_b (256 floats) via cp.async.ca into ping-pong sInv[iter & 1]
    //    BEFORE the K-loop (100% hidden behind FP8 K-loop + fold + peel MMA!).
    const int inv_slot = iter & 1;
    float* sInvA = sInv + inv_slot * (128 + 256);
    float* sInvB = sInvA + 128;
    if (tid < 128) {
      const int ga = row_cta + tid;
      cp_async4_ca(smem_u32(&sInvA[tid]), inv_alpha_a + ga, ga < m);
    }
    {
      const int gb = col_cta + tid;
      cp_async4_ca(smem_u32(&sInvB[tid]), inv_alpha_b + gb, gb < n);
    }
    cp_async_commit();

    float acc[4][8][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int ni = 0; ni < 8; ++ni)
        acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    // 1) FP8 mainloop (ZERO __syncthreads(), 2x A-reuse, continuous 3-stage TMA ring across persistent tiles!)
    for (int kt = 0; kt < n_k64; ++kt) {
      tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

      uint32_t b[4][4];
      uint32_t a_cur[4], a_nxt[4];
      uint32_t a1[4][4];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur0 + np * 1024u);
      }
      ldmatrix_x4(a_cur[0], a_cur[1], a_cur[2], a_cur[3], sa_cur0);
      ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + 1024u);

      const uint32_t sa_cur1 = sa_cur0 ^ 32u;
      const uint32_t sb_cur1 = sb_cur0 ^ 32u;

#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3) {
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                   acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                   acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                   acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
            mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                   acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                   acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                   acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          }
          ldmatrix_x4(a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], sa_cur1 + mi * 1024u);
          a_cur[0] = a_nxt[0]; a_cur[1] = a_nxt[1]; a_cur[2] = a_nxt[2]; a_cur[3] = a_nxt[3];
          if (mi + 2 < 4) {
            ldmatrix_x4(a_nxt[0], a_nxt[1], a_nxt[2], a_nxt[3], sa_cur0 + (mi + 2) * 1024u);
          }
        } else {
          ldmatrix_x4(a1[3][0], a1[3][1], a1[3][2], a1[3][3], sa_cur1 + 3u * 1024u);
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k32_mxf8_unit(acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                   acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][0], b[np][1],
                                   acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                   acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3]);
            mma_m16n8k32_mxf8_unit(acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                   acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3],
                                   a_cur[0], a_cur[1], a_cur[2], a_cur[3], b[np][2], b[np][3],
                                   acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                   acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3]);
            ldmatrix_x4(b[np][0], b[np][1], b[np][2], b[np][3], sb_cur1 + np * 1024u);
          }
        }
      }

      // CRITICAL Blackwell WAR fence: order generic-proxy ldmatrix reads before async-proxy TMA writes!
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

      // k_sub = 1: 100% register-resident QMMAs overlapping TMA producer!
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][0], b[np][1],
                                 acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                 acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
          mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                 a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b[np][2], b[np][3],
                                 acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                 acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
        }
      }

      advance_cons();
    }

    // 2) Parallel lottery fold -> hand off to Async BLAKE3 warps 9 & 10 (bit-exact with k_pearl_mine_ws_tma_128x256!)
    if (mine_on) {
      const int ext_slot = iter & 1;
      if (iter >= 2) {
        tma::mbarrier_wait_parity(&meta->fold_empty[half_n][ext_slot], ((iter >> 1) - 1) & 1u);
      }
      fold_lottery_2x2_parallel<4>(
          acc, sExt + ext_slot * (NUM_LT * kSextPad) + half_n * (NUM_LT_HALF * kSextPad),
          wm, warp_n, g, q);
      if (sub_wid == 0 && lane == 0) {
        meta->tile_row_cta[half_n][ext_slot] = row_cta;
        meta->tile_col_idx[half_n][ext_slot] = tile_n * 2 + half_n;
      }
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->fold_full[half_n][ext_slot]);
    }

    // 3) Fused rank-64 peel MMA directly from AB-ring (1 slot for MXFP8, 2 slots for BF16; ZERO extra sPeel SMEM!)
    if (mxfp8_peel) {
      uint32_t sfa[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const int ra = row_cta + wm + mi * 16 + g + 8 * (lane & 1);
        sfa[mi] = (ra < m) ? uint32_t(__ldg(ap_ue + ra)) : 0x7F7Fu;
      }
      uint32_t sfb[8];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) {
        const int rb = col_cta + wn_cta + ni * 8 + g;
        sfb[ni] = (rb < n) ? uint32_t(__ldg(bp_ue + rb)) : 0x7F7Fu;
      }

      tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

      uint32_t pb[4][4];
      uint32_t pa_cur[4], pa_nxt[4];
      uint32_t pa1[4][4];
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur0 + np * 1024u);
      }
      ldmatrix_x4(pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], sa_cur0);
      ldmatrix_x4(pa_nxt[0], pa_nxt[1], pa_nxt[2], pa_nxt[3], sa_cur0 + 1024u);

      const uint32_t sa_cur1 = sa_cur0 ^ 32u;
      const uint32_t sb_cur1 = sb_cur0 ^ 32u;

#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3) {
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k32_mxf8_scaled<0>(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                        pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][0], pb[np][1],
                                        acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                        acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                        sfa[mi], sfb[np * 2 + 0]);
            mma_m16n8k32_mxf8_scaled<0>(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                        pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][2], pb[np][3],
                                        acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                        acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                        sfa[mi], sfb[np * 2 + 1]);
          }
          ldmatrix_x4(pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], sa_cur1 + mi * 1024u);
          pa_cur[0] = pa_nxt[0]; pa_cur[1] = pa_nxt[1]; pa_cur[2] = pa_nxt[2]; pa_cur[3] = pa_nxt[3];
          if (mi + 2 < 4) {
            ldmatrix_x4(pa_nxt[0], pa_nxt[1], pa_nxt[2], pa_nxt[3], sa_cur0 + (mi + 2) * 1024u);
          }
        } else {
          ldmatrix_x4(pa1[3][0], pa1[3][1], pa1[3][2], pa1[3][3], sa_cur1 + 3u * 1024u);
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k32_mxf8_scaled<0>(acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                        acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3],
                                        pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][0], pb[np][1],
                                        acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                        acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3],
                                        sfa[3], sfb[np * 2 + 0]);
            mma_m16n8k32_mxf8_scaled<0>(acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                        acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3],
                                        pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][2], pb[np][3],
                                        acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                        acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3],
                                        sfa[3], sfb[np * 2 + 1]);
            ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur1 + np * 1024u);
          }
        }
      }

      // CRITICAL Blackwell WAR fence before releasing AB-ring peel slot back to Producer!
      tma::fence_proxy_async_shared();
      __syncwarp();
      if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          mma_m16n8k32_mxf8_scaled<1>(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                      acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                      pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][0], pb[np][1],
                                      acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                      acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                      sfa[mi], sfb[np * 2 + 0]);
          mma_m16n8k32_mxf8_scaled<1>(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                      acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                      pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][2], pb[np][3],
                                      acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                      acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                      sfa[mi], sfb[np * 2 + 1]);
        }
      }

      advance_cons();
    } else {
#pragma unroll
      for (int ph = 0; ph < 2; ++ph) {
        tma::mbarrier_wait_parity(&meta->tma_full[cons_st], cons_parity);

        uint32_t pb[4][4];
        uint32_t pa_cur[4], pa_nxt[4];
        uint32_t pa1[4][4];
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur0 + np * 1024u);
        }
        ldmatrix_x4(pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], sa_cur0);
        ldmatrix_x4(pa_nxt[0], pa_nxt[1], pa_nxt[2], pa_nxt[3], sa_cur0 + 1024u);

        const uint32_t sa_cur1 = sa_cur0 ^ 32u;
        const uint32_t sb_cur1 = sb_cur0 ^ 32u;

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi < 3) {
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              mma_m16n8k16_bf16(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                                pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][0], pb[np][1],
                                acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                                acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
              mma_m16n8k16_bf16(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                                pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][2], pb[np][3],
                                acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                                acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
            }
            ldmatrix_x4(pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], sa_cur1 + mi * 1024u);
            pa_cur[0] = pa_nxt[0]; pa_cur[1] = pa_nxt[1]; pa_cur[2] = pa_nxt[2]; pa_cur[3] = pa_nxt[3];
            if (mi + 2 < 4) {
              ldmatrix_x4(pa_nxt[0], pa_nxt[1], pa_nxt[2], pa_nxt[3], sa_cur0 + (mi + 2) * 1024u);
            }
          } else {
            ldmatrix_x4(pa1[3][0], pa1[3][1], pa1[3][2], pa1[3][3], sa_cur1 + 3u * 1024u);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
              mma_m16n8k16_bf16(acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3],
                                pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][0], pb[np][1],
                                acc[3][np * 2 + 0][0], acc[3][np * 2 + 0][1],
                                acc[3][np * 2 + 0][2], acc[3][np * 2 + 0][3]);
              mma_m16n8k16_bf16(acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3],
                                pa_cur[0], pa_cur[1], pa_cur[2], pa_cur[3], pb[np][2], pb[np][3],
                                acc[3][np * 2 + 1][0], acc[3][np * 2 + 1][1],
                                acc[3][np * 2 + 1][2], acc[3][np * 2 + 1][3]);
              ldmatrix_x4(pb[np][0], pb[np][1], pb[np][2], pb[np][3], sb_cur1 + np * 1024u);
            }
          }
        }

        // CRITICAL Blackwell WAR fence before releasing AB-ring peel slot back to Producer!
        tma::fence_proxy_async_shared();
        __syncwarp();
        if (lane == 0) ws_mbarrier_arrive(&meta->tma_empty[cons_st]);

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int np = 0; np < 4; ++np) {
            mma_m16n8k16_bf16(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                              acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                              pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][0], pb[np][1],
                              acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1],
                              acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3]);
            mma_m16n8k16_bf16(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                              acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                              pa1[mi][0], pa1[mi][1], pa1[mi][2], pa1[mi][3], pb[np][2], pb[np][3],
                              acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1],
                              acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3]);
          }
        }

        advance_cons();
      }
    }

    // On this CTA's final tile, release dependent kernel right after peel MMA before epilogue drain!
    if (tile_idx + gridDim.x >= total_tiles) {
      gemm_pdl_launch_dependents();
    }

    // 4) Epilogue: per-warp 2-stage 8x32 TMA store (!DO_SUM4) or reg-only quad_transpose STG.E.128 DO_SUM4!
    if constexpr (!DO_SUM4) {
      store_tma_epilogue_ws256<USE_CS_STORE, SPLIT_MODE>(
          acc, sEpi, sInvA, sInvB, &tmap_d0, &tmap_d1, &tmap_d2, &tmap_d3,
          split_param, row_cta, col_cta, wm, wn_cta, g, q, wid, lane, iter);
    } else {
      store_sum4_epilogue_ws256(
          acc, sInvA, sInvB, d_out4.p[0], sum3_part, sum3_slot,
          m, n, row_cta, col_cta, wm, wn_cta, g, q);
    }
  }

  // Drain final pending TMA store reads on EVERY MMA warp before exiting CTA!
  if constexpr (!DO_SUM4) {
    if (lane == 0) {
      tma::cp_async_bulk_wait_group_read<0>();
    }
  }
}

// ============================================================================
// Track T3: Optimized Small-M Decode Mining GEMM (BM=16, BN=128, BK=64, 1x4 warps, STAGES=4)
//   - Blackwell PDL: streams first 3 stages of B (24 KB/CTA!) + inv_alpha_b + B_peel L2 prefetch
//     on 47 SMs CONCURRENTLY while k_decode_prep_a_impl finishes on 1 SM!
//   - STAGES=4 (36 KB SMEM -> 2 CTAs/SM = max needed for 40-64 CTAs on 48 SMs, +50% more B in flight!)
//   - cp.async.cg.shared.global.L2::256B for full 256B LPDDR5X burst fetches on B & B_peel
//   - Overlaps A_peel + B_peel (18.6 KB) cp.async into smem+256 BEFORE lottery fold + BLAKE3!
//   - Eliminates 75%-wasted quad_transpose in lottery fold + skips rh=1 when m<=8
//   - 100% consensus bit-exact with zk-pow & 100% CUDA-graph-safe!
// ============================================================================
template <int STAGES = 4>
__global__ __launch_bounds__(128, 2) void k_pearl_decode_16x128x64(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    __nv_bfloat16* __restrict__ D_out,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    DecodeStats* __restrict__ d_dec_stats,
    uint32_t* __restrict__ d_hit_lock = nullptr,
    const uint32_t* __restrict__ d_seed_b8 = nullptr) {
  constexpr int SA_BYTES = 16 * 64;   // 1024 B
  constexpr int SB_BYTES = 128 * 64;  // 8192 B

  const int tile_n = blockIdx.x;
  const int col_cta = tile_n << 7;
  const int tid = threadIdx.x;  // 0..127 (4 warps)
  const int wid = tid >> 5;     // 0..3 (each owns 16 rows x 32 cols!)
  const int lane = tid & 31;
  const int wn = wid * 32;

  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * SA_BYTES;

  auto sw64 = [](int r, int c16) -> int { return (r << 6) | ((c16 ^ (r & 3)) << 4); };

  const int cp_r0 = tid >> 2;  // 0..31
  const int cp_c16 = tid & 3;  // 0..3
  const int sm_o0 = sw64(cp_r0 + 0, cp_c16);
  const int sm_o1 = sw64(cp_r0 + 32, cp_c16);
  const int sm_o2 = sw64(cp_r0 + 64, cp_c16);
  const int sm_o3 = sw64(cp_r0 + 96, cp_c16);

  const int rb0 = col_cta + cp_r0 + 0;
  const int rb1 = col_cta + cp_r0 + 32;
  const int rb2 = col_cta + cp_r0 + 64;
  const int rb3 = col_cta + cp_r0 + 96;
  const int c_off = cp_c16 << 4;
  const int n_k64 = k >> 6;

  auto issue_b_stage = [&](int kt, int st) {
    uint8_t* db = sB + st * SB_BYTES;
    size_t koff = ((size_t)kt << 6) + c_off;
    cp_async16_l2_256(smem_u32(db + sm_o0), B + (size_t)rb0 * k + koff, rb0 < n);
    cp_async16_l2_256(smem_u32(db + sm_o1), B + (size_t)rb1 * k + koff, rb1 < n);
    cp_async16_l2_256(smem_u32(db + sm_o2), B + (size_t)rb2 * k + koff, rb2 < n);
    cp_async16_l2_256(smem_u32(db + sm_o3), B + (size_t)rb3 * k + koff, rb3 < n);
  };

  auto issue_a_stage = [&](int kt, int st) {
    if (tid < 64) {
      uint8_t* da = sA + st * SA_BYTES;
      size_t koff = ((size_t)kt << 6) + c_off;
      cp_async16(smem_u32(da + sm_o0), A + (size_t)cp_r0 * k + koff, cp_r0 < m);
    }
  };

  // PRE-PDL PHASE: executes on 47 SMs CONCURRENTLY while k_decode_prep_a_impl finishes on 1 SM!
  // 1) Stream first (STAGES - 1) = 3 K-tiles of B (24 KB/CTA!) into SMEM via L2::256B
#pragma unroll
  for (int st = 0; st < STAGES - 1; ++st) {
    if (st < n_k64) issue_b_stage(st, st);
    cp_async_commit();
  }
  // 2) Fire-and-forget L2 prefetch of B_peel (cp_c16==0) AND B[kt=3..6] (cp_c16=1,2,3 -> 384B/row = ~3 MB!)
  //    Streams ~5.5 MB of B + B_peel into SMEM + L2 CONCURRENTLY while k_decode_prep_a_impl runs on 1 SM!
  if (cp_c16 == 0) {
    if (rb0 < n) prefetch_l2(B_peel + (size_t)rb0 * 64ull);
    if (rb1 < n) prefetch_l2(B_peel + (size_t)rb1 * 64ull);
    if (rb2 < n) prefetch_l2(B_peel + (size_t)rb2 * 64ull);
    if (rb3 < n) prefetch_l2(B_peel + (size_t)rb3 * 64ull);
  } else {
    int pf_k = 256 + ((cp_c16 - 1) << 7);  // 256, 384, 512 (non-overlapping 128B L2 lines after sB[0..2])
    if (pf_k < k) {
      if (rb0 < n) prefetch_l2(B + (size_t)rb0 * k + pf_k);
      if (rb1 < n) prefetch_l2(B + (size_t)rb1 * k + pf_k);
      if (rb2 < n) prefetch_l2(B + (size_t)rb2 * k + pf_k);
      if (rb3 < n) prefetch_l2(B + (size_t)rb3 * k + pf_k);
    }
  }
  // 3) Pre-load inv_alpha_b into registers (each lane owns 4 pairs of columns -> 8 floats)
  const int g = lane >> 2;
  const int t = lane & 3;
  float ib[4][2];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    int c0_g = col_cta + wn + nb * 8 + 2 * t;
    ib[nb][0] = (c0_g < n) ? __ldg(inv_alpha_b + c0_g) : 0.0f;
    ib[nb][1] = (c0_g + 1 < n) ? __ldg(inv_alpha_b + c0_g + 1) : 0.0f;
  }

  float acc[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni)
    acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;

  const int la_r = lane & 15;
  const int la_k = (lane >> 4) & 1;
  const int lb_r = lane & 7;
  const int lb_sub = lane >> 3;
  const int lb_n = (lb_sub >> 1) * 8;
  const int lb_k = lb_sub & 1;

  const int sa0 = sw64(la_r, la_k);
  const int sa1 = sw64(la_r, 2 + la_k);
  int sb0[2], sb1[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int rb = wn + i * 16 + lb_n + lb_r;
    sb0[i] = sw64(rb, lb_k);
    sb1[i] = sw64(rb, 2 + lb_k);
  }

  // Wait for k_decode_prep_a_impl to finish writing A, A_peel, inv_alpha_a, d_a_keys
  gemm_pdl_wait();

  // Load initial A stages (3 KB total, 100% L2-hot from k_decode_prep_a_impl!) directly into SMEM
  // WITHOUT adding a cp.async group so B[1..STAGES-2] keep streaming asynchronously in flight!
  if (tid < 64) {
    const bool valid_a = (cp_r0 < m);
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
      if (st < n_k64) {
        uint8_t* da = sA + st * SA_BYTES;
        size_t koff = ((size_t)st << 6) + c_off;
        uint4 v = valid_a ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)cp_r0 * k + koff))
                          : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(da + sm_o0) = v;
      }
    }
  }
  // Wait ONLY for stage-0 B (oldest of STAGES-1 pending groups), leaving B[1..STAGES-2] in flight!
  cp_async_wait<STAGES - 2>();
  __syncthreads();

  for (int kt = 0; kt < n_k64; ++kt) {
    const int st = kt % STAGES;
    const uint8_t* sa = sA + st * SA_BYTES;
    const uint8_t* sb = sB + st * SB_BYTES;

    uint32_t a0[4], a1[4], b0[2][4], b1[2][4];
    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32(sa + sa0));
    ldmatrix_x4(b0[0][0], b0[0][1], b0[0][2], b0[0][3], smem_u32(sb + sb0[0]));
    ldmatrix_x4(b0[1][0], b0[1][1], b0[1][2], b0[1][3], smem_u32(sb + sb0[1]));

    const int nkt = kt + STAGES - 1;
    if (nkt < n_k64) {
      issue_a_stage(nkt, nkt % STAGES);
      issue_b_stage(nkt, nkt % STAGES);
    }
    cp_async_commit();

    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32(sa + sa1));
    ldmatrix_x4(b1[0][0], b1[0][1], b1[0][2], b1[0][3], smem_u32(sb + sb1[0]));
    ldmatrix_x4(b1[1][0], b1[1][1], b1[1][2], b1[1][3], smem_u32(sb + sb1[1]));

#pragma unroll
    for (int np = 0; np < 2; ++np) {
      mma_m16n8k32_mxf8_unit(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                             a0[0], a0[1], a0[2], a0[3], b0[np][0], b0[np][1],
                             acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3]);
      mma_m16n8k32_mxf8_unit(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                             a0[0], a0[1], a0[2], a0[3], b0[np][2], b0[np][3],
                             acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3]);
    }
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      mma_m16n8k32_mxf8_unit(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                             a1[0], a1[1], a1[2], a1[3], b1[np][0], b1[np][1],
                             acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3]);
      mma_m16n8k32_mxf8_unit(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                             a1[0], a1[1], a1[2], a1[3], b1[np][2], b1[np][3],
                             acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3]);
    }

    cp_async_wait<STAGES - 2>();
    __syncthreads();
  }
  cp_async_wait<0>();

  // Release downstream kernel to launch/prefetch during epilogue!
  gemm_pdl_launch_dependents();

  // Epilogue SMEM layout (total 18,752 B <= 36,864 B, ZERO overlap with sMsg!):
  //   [0..255]:       sMsg [4][16] uint32 (256 B)
  //   [256..2303]:    sPa  [16][8] uint4  (2,048 B)
  //   [2304..18687]:  sPb  [128][8] uint4 (16,384 B)
  //   [18688..18751]: sInvA [16] float    (64 B)
  uint32_t* sMsg = reinterpret_cast<uint32_t*>(smem);
  uint4* sPa = reinterpret_cast<uint4*>(smem + 256);
  uint4* sPb = reinterpret_cast<uint4*>(smem + 2304);
  float* sInvA = reinterpret_cast<float*>(smem + 18688);

  // IMMEDIATELY issue A_peel + B_peel cp.async (18.4 KB) BEFORE lottery fold + BLAKE3!
  // Completely hides B_peel (1.05 MB) DRAM/L2 latency behind fold + 4-thread BLAKE3!
  {
    int r = tid >> 3;
    int c8 = tid & 7;
    int sw = c8 ^ (r & 7);
    cp_async16(smem_u32(&sPa[r * 8 + sw]), A_peel + (size_t)r * 64ull + c8 * 8, r < m);
  }
  for (int idx = tid; idx < 1024; idx += 128) {
    int r = idx >> 3;
    int c8 = idx & 7;
    int sw = c8 ^ (r & 7);
    int gb = col_cta + r;
    cp_async16_l2_256(smem_u32(&sPb[r * 8 + sw]), B_peel + (size_t)gb * 64ull + c8 * 8, gb < n);
  }
  cp_async_commit();
  if (tid < 16) sInvA[tid] = (tid < m) ? inv_alpha_a[tid] : 0.0f;

  // 1) Exact 4x128 Pearl V4 lottery fold — ZERO quad_transpose, skips rh=1 when m<=8!
  const int quad_base = lane & ~3;
  const bool hi_rows = (m > 8);
  // Zero static SMEM & zero K-loop register cost: check mine_disabled once per warp hidden behind peel cp.async
  const bool mine_on =
      (__shfl_sync(0xFFFFFFFFu, (lane == 0) ? (decode_mine_active(d_dec_stats) ? 1u : 0u) : 0u, 0) != 0u);
  if (mine_on) {
    auto fold_32 = [&](int c0_idx, int c1_idx) -> uint32_t {
      uint32_t folded = 0u;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t a0 = __float_as_uint(acc[ni][c0_idx]);
        uint32_t a1 = __float_as_uint(acc[ni][c1_idx]);
#pragma unroll
        for (int ql = 0; ql < 4; ++ql) {
          uint32_t v0 = __shfl_sync(0xFFFFFFFFu, a0, quad_base + ql);
          uint32_t v1 = __shfl_sync(0xFFFFFFFFu, a1, quad_base + ql);
          folded = fold_word(folded, v0);
          folded = fold_word(folded, v1);
        }
      }
      return folded;
    };
    {
      uint32_t f0 = fold_32(0, 1);
      if (t == 0) sMsg[(g >> 2) * 16 + (g & 3) * 4 + wid] = f0;
      if (hi_rows) {
        uint32_t f1 = fold_32(2, 3);
        if (t == 0) sMsg[(2 + (g >> 2)) * 16 + (g & 3) * 4 + wid] = f1;
      }
    }
    __syncthreads();

    if (wid == 0) {
      uint32_t jp_key[8], bound[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        jp_key[i] = d_a_keys->jackpot_key[i];
        bound[i] = d_bound8[i];
      }
      bool local_hit = false;
      uint32_t digest[8] = {};
      int lt_row_base = lane * 4;
      bool in_bounds = (lane < 4) && (lt_row_base + 4 <= m) && ((tile_n * 128 + 128) <= n);
      if (in_bounds) {
        uint32_t msg[16];
#pragma unroll
        for (int w = 0; w < 16; ++w) msg[w] = sMsg[lane * 16 + w];
        blake3_compress_rolled(jp_key, msg, 0u, 0u, 64u, B3F_SINGLE_BLOCK_KEYED, digest);
        local_hit = digest_le_bound(digest, bound);
      }
      publish_v4_hit(local_hit, digest, lt_row_base, tile_n, m, n, k,
                     d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
                     0u, layer_id, d_hit, d_hit_lock,
                     d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src, lane, d_dec_stats);
    }
  }

  // 2) Wait for overlapped A_peel + B_peel cp.async (already completed during fold + BLAKE3!)
  cp_async_wait<0>();
  __syncthreads();

#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    int pa_sw = (ks * 2 + la_k) ^ (la_r & 7);
    uint32_t pa0, pa1, pa2, pa3;
    ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&sPa[la_r * 8 + pa_sw]));
#pragma unroll
    for (int np = 0; np < 2; ++np) {
      int pb_r = wn + np * 16 + lb_n + lb_r;
      int pb_sw = (ks * 2 + lb_k) ^ (pb_r & 7);
      uint32_t pb0, pb1, pb2, pb3;
      ldmatrix_x4(pb0, pb1, pb2, pb3, smem_u32(&sPb[pb_r * 8 + pb_sw]));
      mma_m16n8k16_bf16(acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                        pa0, pa1, pa2, pa3, pb0, pb1,
                        acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3]);
      mma_m16n8k16_bf16(acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                        pa0, pa1, pa2, pa3, pb2, pb3,
                        acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3]);
    }
  }

  const int r0_g = g;
  const int r1_g = g + 8;
  const float ia0 = sInvA[r0_g];
  const float ia1 = hi_rows ? sInvA[r1_g] : 0.0f;
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    int c0_g = col_cta + wn + nb * 8 + 2 * t;
    if (c0_g + 1 < n) {
      if (r0_g < m) {
        *reinterpret_cast<__nv_bfloat162*>(D_out + (size_t)r0_g * n + c0_g) =
            __floats2bfloat162_rn(acc[nb][0] * ia0 * ib[nb][0], acc[nb][1] * ia0 * ib[nb][1]);
      }
      if (hi_rows && r1_g < m) {
        *reinterpret_cast<__nv_bfloat162*>(D_out + (size_t)r1_g * n + c0_g) =
            __floats2bfloat162_rn(acc[nb][2] * ia1 * ib[nb][0], acc[nb][3] * ia1 * ib[nb][1]);
      }
    }
  }

  if (mine_on && blockIdx.x == 0 && tid == 0 && d_dec_stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->calls), 1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->total_flops),
              2ull * (uint64_t)m * (uint64_t)n * (uint64_t)k);
  }
}

// ============================================================================
// Register-Direct BN=32 Small-M Decode Mining GEMM (BM=16, BN=32, BK=64, 1 warp/CTA, 0 SMEM!)
//   - Grid = N/32 CTAs (256 CTAs for wq_b 8192, 160 for wo_b 5120 -> 3.3-5.3 CTAs/SM, 1 wave, zero tail!)
//   - 3-deep register-pipelined B' streaming via ld.global.cs.L2::256B.v4.b32 (evict_first in L1+L2 ->
//     protects Mia's 24 MiB L2 and keeps A' 100% L1/L2-resident!) + quad_transpose_3shfl (0 SMEM, 0 syncthreads!)
//   - Pre-PDL streams first 3 K-tiles of B' (6 KB/CTA = 1.5 MB across wq_b!) straight into registers
//     while k_decode_prep_a_impl finishes on 1 SM!
//   - Exact serial K-order m16n8k32 FP8 + m16n8k16 BF16 peel -> 100% bit-exact with zk-pow & 16x128x64!
//   - 4-CTA acq_rel L2 scratch handoff with self-resetting counter + quad-lane BLAKE3 -> 100% CUDA-graph-safe!
// ============================================================================
constexpr int kMaxDecodeBn32Tiles128 = 512;  // covers N <= 65536 (128 KB msgs + 2 KB counters)

struct DecodeBn32Scratch {
  uint32_t* msgs = nullptr;      // kMaxDecodeBn32Tiles128 * 64 uint32_t (128 KB)
  uint32_t* counters = nullptr;  // kMaxDecodeBn32Tiles128 uint32_t (2 KB, self-resetting)
  int max_tiles128 = 0;
};

inline DecodeBn32Scratch& get_decode_bn32_scratch(cudaStream_t st, bool allow_alloc = true) {
  static std::mutex mu;
  static DecodeBn32Scratch per_dev[16];
  static DecodeBn32Scratch empty{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return empty;
  DecodeBn32Scratch& s = per_dev[dev];
  if (s.msgs != nullptr && s.counters != nullptr) return s;
  if (!allow_alloc) return empty;
  if (st != nullptr) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
      return empty;  // NEVER allocate during CUDA graph capture!
    }
  }
  std::lock_guard<std::mutex> lk(mu);
  if (s.msgs != nullptr && s.counters != nullptr) return s;
  constexpr size_t kMsgBytes = size_t(kMaxDecodeBn32Tiles128) * 64ull * sizeof(uint32_t);
  constexpr size_t kCntBytes = size_t(kMaxDecodeBn32Tiles128) * sizeof(uint32_t);
  uint32_t* msgs = nullptr;
  uint32_t* cnts = nullptr;
  if (cudaMalloc(&msgs, kMsgBytes) != cudaSuccess) return empty;
  if (cudaMalloc(&cnts, kCntBytes) != cudaSuccess) {
    cudaFree(msgs);
    return empty;
  }
  if (cudaMemset(cnts, 0, kCntBytes) != cudaSuccess) {
    cudaFree(msgs);
    cudaFree(cnts);
    return empty;
  }
  s.msgs = msgs;
  s.counters = cnts;
  s.max_tiles128 = kMaxDecodeBn32Tiles128;
  return s;
}

template <bool HI_ROWS>
__global__ __launch_bounds__(32, 16) void k_pearl_decode_16x32x64(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    const __nv_bfloat16* __restrict__ A_peel, const __nv_bfloat16* __restrict__ B_peel,
    const float* __restrict__ inv_alpha_a, const float* __restrict__ inv_alpha_b,
    __nv_bfloat16* __restrict__ D_out,
    int m, int n, int k,
    const DeviceAKeys* __restrict__ d_a_keys, const uint32_t* __restrict__ d_hash_b8,
    const uint32_t* __restrict__ d_bound8,
    uint32_t layer_id,
    HitRecord* __restrict__ d_hit,
    int8_t* __restrict__ d_snap_a_codes, const int8_t* __restrict__ d_a_codes_src,
    uint16_t* __restrict__ d_snap_a_scales, const uint16_t* __restrict__ d_a_scales_src,
    DecodeStats* __restrict__ d_dec_stats,
    uint32_t* __restrict__ d_hit_lock,
    const uint32_t* __restrict__ d_seed_b8,
    uint32_t* __restrict__ scratch_msg,
    uint32_t* __restrict__ scratch_cnt) {
  const int tile32_idx = blockIdx.x;
  const int tile128_idx = tile32_idx >> 2;
  const int sub32 = tile32_idx & 3;
  const int col_cta = tile32_idx << 5;
  const int lane = threadIdx.x;  // 0..31 (single warp -> zero __syncthreads()!)
  const int g = lane >> 2;       // 0..7
  const int q = lane & 3;        // 0..3
  const int quad_base = lane & ~3;
  const int n_k64 = k >> 6;

  const uint8_t* b_ptr0 = B + (size_t)(col_cta + g) * (size_t)k + (size_t)(q << 4);
  const size_t b_row8 = (size_t)8 * (size_t)k;

  auto load_b_stage = [&](int kt, uint4 dst[4]) {
    const uint8_t* bp = b_ptr0 + ((size_t)kt << 6);
    dst[0] = ld_global_cs_l2_256_u4(bp);
    dst[1] = ld_global_cs_l2_256_u4(bp + b_row8);
    dst[2] = ld_global_cs_l2_256_u4(bp + b_row8 * 2);
    dst[3] = ld_global_cs_l2_256_u4(bp + b_row8 * 3);
  };

  // PRE-PDL PHASE: stream first 3 K-tiles of B' (6 KB/CTA) straight into registers with evict_first
  // while k_decode_prep_a_impl finishes on 1 SM!
  uint4 b0[4], b1[4], b2[4];
  if (0 < n_k64) load_b_stage(0, b0);
  if (1 < n_k64) load_b_stage(1, b1);
  if (2 < n_k64) load_b_stage(2, b2);

  float acc[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
  }

  float ib[4][2];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const int cg = col_cta + nb * 8 + 2 * q;
    ib[nb][0] = __ldg(inv_alpha_b + cg);
    ib[nb][1] = __ldg(inv_alpha_b + cg + 1);
  }

  // Wait for k_decode_prep_a_impl to finish writing A', A_peel, inv_alpha_a, d_a_keys!
  gemm_pdl_wait();

  auto consume_and_refill = [&](int kt, uint4 b_buf[4], int next_kt) {
    const size_t a_koff = ((size_t)kt << 6) + (size_t)(q << 4);
    const uint4 va0 = (g < m) ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)g * (size_t)k + a_koff))
                              : make_uint4(0u, 0u, 0u, 0u);
    uint32_t a0_k0, a2_k0, a0_k1, a2_k1;
    quad_transpose_3shfl(va0.x, va0.y, va0.z, va0.w, q, a0_k0, a2_k0, a0_k1, a2_k1);
    uint32_t a1_k0 = 0u, a3_k0 = 0u, a1_k1 = 0u, a3_k1 = 0u;
    if constexpr (HI_ROWS) {
      const uint4 va1 = (g + 8 < m) ? __ldg(reinterpret_cast<const uint4*>(A + (size_t)(g + 8) * (size_t)k + a_koff))
                                    : make_uint4(0u, 0u, 0u, 0u);
      quad_transpose_3shfl(va1.x, va1.y, va1.z, va1.w, q, a1_k0, a3_k0, a1_k1, a3_k1);
    }
    const bool do_refill = (next_kt < n_k64);
    const uint8_t* bp_next = b_ptr0 + ((size_t)next_kt << 6);
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      uint32_t b0_k0, b1_k0, b0_k1, b1_k1;
      quad_transpose_3shfl(b_buf[ni].x, b_buf[ni].y, b_buf[ni].z, b_buf[ni].w, q,
                           b0_k0, b1_k0, b0_k1, b1_k1);
      if (do_refill) {
        b_buf[ni] = ld_global_cs_l2_256_u4(bp_next + b_row8 * ni);
      }
      mma_m16n8k32_mxf8_unit(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                             a0_k0, a1_k0, a2_k0, a3_k0, b0_k0, b1_k0,
                             acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
      mma_m16n8k32_mxf8_unit(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                             a0_k1, a1_k1, a2_k1, a3_k1, b0_k1, b1_k1,
                             acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
    }
  };

  // Exact serial K-order FP8 mainloop (kt = 0, 1, ..., n_k64-1): 100% bit-exact with zk-pow!
  for (int kt = 0; kt < n_k64; kt += 3) {
    consume_and_refill(kt, b0, kt + 3);
    if (kt + 1 < n_k64) consume_and_refill(kt + 1, b1, kt + 4);
    if (kt + 2 < n_k64) consume_and_refill(kt + 2, b2, kt + 5);
  }

  // Immediately issue both B_peel halves (evict_first) into registers BEFORE lottery fold + BLAKE3!
  const uint8_t* bp_base = reinterpret_cast<const uint8_t*>(B_peel) +
                           (size_t)(col_cta + g) * 128ull + (size_t)(q << 4);
  uint4 bp0[4], bp1[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    bp0[ni] = ld_global_cs_l2_256_u4(bp_base + (size_t)ni * 1024ull);
    bp1[ni] = ld_global_cs_l2_256_u4(bp_base + (size_t)ni * 1024ull + 64ull);
  }

  // Release downstream kernel to launch/prefetch during epilogue (blocks at its gemm_pdl_wait() until we exit!).
  gemm_pdl_launch_dependents();

  // 1) Exact 4x128 Pearl V4 lottery fold across 4 adjacent BN=32 CTAs (self-resetting L2 scratch + quad BLAKE3!)
  const bool mine_on =
      (__shfl_sync(0xFFFFFFFFu, (lane == 0) ? (decode_mine_active(d_dec_stats) ? 1u : 0u) : 0u, 0) != 0u);
  if (mine_on) {
    auto fold_32 = [&](int c0_idx, int c1_idx) -> uint32_t {
      uint32_t folded = 0u;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        uint32_t a0 = __float_as_uint(acc[ni][c0_idx]);
        uint32_t a1 = __float_as_uint(acc[ni][c1_idx]);
#pragma unroll
        for (int ql = 0; ql < 4; ++ql) {
          uint32_t v0 = __shfl_sync(0xFFFFFFFFu, a0, quad_base + ql);
          uint32_t v1 = __shfl_sync(0xFFFFFFFFu, a1, quad_base + ql);
          folded = fold_word(folded, v0);
          folded = fold_word(folded, v1);
        }
      }
      return folded;
    };

    uint32_t* tile_msg = scratch_msg + (size_t)tile128_idx * 64ull;
    const uint32_t f0 = fold_32(0, 1);
    if (q == 0) {
      st_relaxed_gpu_u32(tile_msg + (g >> 2) * 16 + (g & 3) * 4 + sub32, f0);
    }
    if constexpr (HI_ROWS) {
      const uint32_t f1 = fold_32(2, 3);
      if (q == 0) {
        st_relaxed_gpu_u32(tile_msg + (2 + (g >> 2)) * 16 + (g & 3) * 4 + sub32, f1);
      }
    }

    // Order all writing lanes' partial fold stores to GPU L2 before lane 0's atomic arrival.
    fence_acq_rel_gpu();
    __syncwarp();
    uint32_t arrived = 0u;
    if (lane == 0) {
      arrived = atomic_add_acq_rel_gpu_u32(&scratch_cnt[tile128_idx], 1u);
      if (arrived == 3u) {
        // 4th and final CTA for this 4x128 tile: self-reset counter to 0 (zero cudaMemset needed!).
        st_relaxed_gpu_u32(&scratch_cnt[tile128_idx], 0u);
      }
    }
    arrived = __shfl_sync(0xFFFFFFFFu, arrived, 0);
    if (arrived == 3u) {
      fence_acq_rel_gpu();
      hash_and_publish_quad_lt<(HI_ROWS ? 4 : 2), 16, true>(
          tile_msg, 0, 0, tile128_idx, m, n, k,
          d_a_keys, d_hash_b8, d_bound8, d_seed_b8,
          0u, layer_id, d_hit, d_hit_lock,
          d_snap_a_codes, d_a_codes_src, d_snap_a_scales, d_a_scales_src,
          lane, d_dec_stats);
    }
  }

  // 2) Register-direct rank-64 BF16 peel (exact ks = 0, 1, 2, 3 K-order; B_peel already loaded in bp0/bp1!)
  const uint8_t* ap_u8 = reinterpret_cast<const uint8_t*>(A_peel);
  auto run_peel_half = [&](int ph, const uint4 bp[4]) {
    const size_t ap_off = ((size_t)ph << 6) + (size_t)(q << 4);
    const uint4 pa0_raw = (g < m) ? __ldg(reinterpret_cast<const uint4*>(ap_u8 + (size_t)g * 128ull + ap_off))
                                  : make_uint4(0u, 0u, 0u, 0u);
    uint32_t pa0_k0, pa2_k0, pa0_k1, pa2_k1;
    quad_transpose_3shfl(pa0_raw.x, pa0_raw.y, pa0_raw.z, pa0_raw.w, q, pa0_k0, pa2_k0, pa0_k1, pa2_k1);
    uint32_t pa1_k0 = 0u, pa3_k0 = 0u, pa1_k1 = 0u, pa3_k1 = 0u;
    if constexpr (HI_ROWS) {
      const uint4 pa1_raw = (g + 8 < m)
                                ? __ldg(reinterpret_cast<const uint4*>(ap_u8 + (size_t)(g + 8) * 128ull + ap_off))
                                : make_uint4(0u, 0u, 0u, 0u);
      quad_transpose_3shfl(pa1_raw.x, pa1_raw.y, pa1_raw.z, pa1_raw.w, q, pa1_k0, pa3_k0, pa1_k1, pa3_k1);
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      uint32_t pb0_k0, pb1_k0, pb0_k1, pb1_k1;
      quad_transpose_3shfl(bp[ni].x, bp[ni].y, bp[ni].z, bp[ni].w, q, pb0_k0, pb1_k0, pb0_k1, pb1_k1);
      mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                        pa0_k0, pa1_k0, pa2_k0, pa3_k0, pb0_k0, pb1_k0,
                        acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
      mma_m16n8k16_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                        pa0_k1, pa1_k1, pa2_k1, pa3_k1, pb0_k1, pb1_k1,
                        acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3]);
    }
  };
  run_peel_half(0, bp0);
  run_peel_half(1, bp1);

  // 3) Unscale + in-warp quad_transpose_3shfl -> 100%-coalesced 128-bit STG.E.128 (0 SMEM!)
  const float ia0 = (g < m) ? __ldg(inv_alpha_a + g) : 0.0f;
  uint32_t out0[4];
#pragma unroll
  for (int nb = 0; nb < 4; ++nb) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(acc[nb][0] * ia0 * ib[nb][0],
                                                   acc[nb][1] * ia0 * ib[nb][1]);
    out0[nb] = *reinterpret_cast<const uint32_t*>(&b);
  }
  uint32_t s0, s1, s2, s3;
  quad_transpose_3shfl(out0[0], out0[1], out0[2], out0[3], q, s0, s1, s2, s3);
  if (g < m) {
    *reinterpret_cast<uint4*>(D_out + (size_t)g * (size_t)n + (size_t)(col_cta + q * 8)) =
        make_uint4(s0, s1, s2, s3);
  }
  if constexpr (HI_ROWS) {
    const float ia1 = (g + 8 < m) ? __ldg(inv_alpha_a + g + 8) : 0.0f;
    uint32_t out1[4];
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      const __nv_bfloat162 b = __floats2bfloat162_rn(acc[nb][2] * ia1 * ib[nb][0],
                                                     acc[nb][3] * ia1 * ib[nb][1]);
      out1[nb] = *reinterpret_cast<const uint32_t*>(&b);
    }
    uint32_t t0, t1, t2, t3;
    quad_transpose_3shfl(out1[0], out1[1], out1[2], out1[3], q, t0, t1, t2, t3);
    if (g + 8 < m) {
      *reinterpret_cast<uint4*>(D_out + (size_t)(g + 8) * (size_t)n + (size_t)(col_cta + q * 8)) =
          make_uint4(t0, t1, t2, t3);
    }
  }

  if (mine_on && blockIdx.x == 0 && lane == 0 && d_dec_stats != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->calls), 1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_dec_stats->total_flops),
              2ull * (uint64_t)m * (uint64_t)n * (uint64_t)k);
  }
}

// File-scope SMEM attribute flags shared with warm_gemm_smem_attributes()
// so CUDA graph capture never calls cudaFuncSetAttribute.
static bool g_attr_mine_v4 = false;
static bool g_attr_mine_v4_tma = false;
static bool g_attr_mine_v4_ws = false;
static bool g_attr_decode = false;

template <int BM, int SUM_PARTS, bool USE_CS_STORE, int SPLIT_MODE, int KIND>
inline bool& infer_attr_ready() {
  static bool ready = false;
  return ready;
}

template <int BM, int SUM_PARTS, bool USE_CS_STORE, int SPLIT_MODE>
inline void warm_infer_gemm_attr() {
  constexpr int kStages = 3;
  constexpr bool kDoSum4 = (SUM_PARTS == 3);
  constexpr int kWsStages = kDoSum4 ? 3 : 4;
  constexpr int kGroup = 8;
  constexpr size_t kSmem = kStages * (BM * 64 + 128 * 64);
  constexpr size_t kSmemTma = kSmem + 64;
  cudaFuncSetAttribute(k_pearl_infer_2x2<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
  infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 0>() = true;
  cudaFuncSetAttribute(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeBf16>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemTma);
  infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 1>() = true;
  cudaFuncSetAttribute(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeInt8>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemTma);
  infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 5>() = true;
  if constexpr (SUM_PARTS != 1) {
    constexpr size_t kSmemWs = ws_infer_smem_bytes(BM, kDoSum4);
    cudaFuncSetAttribute(k_pearl_infer_ws_tma<BM, kWsStages, kGroup, kDoSum4, USE_CS_STORE, SPLIT_MODE>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemWs);
    infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 2>() = true;
    if constexpr (BM == 128 && (!kDoSum4 || SPLIT_MODE == 0)) {
      constexpr size_t kSmemWs256 = ws_infer_256_smem_bytes(kDoSum4);
      cudaFuncSetAttribute(k_pearl_infer_ws_tma_128x256<kStages, kGroup, kDoSum4, USE_CS_STORE, SPLIT_MODE>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemWs256);
      infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 3>() = true;
    }
  }
}

template <int BM, int SUM_PARTS, bool USE_CS_STORE, int SPLIT_MODE>
inline void dispatch_infer_gemm_t(
    const uint8_t* d_a_prime, const uint8_t* d_b_prime,
    const __nv_bfloat16* d_a_peel, const __nv_bfloat16* d_b_peel,
    const float* d_inv_alpha_a, const float* d_inv_alpha_b,
    InferOut4 d_out4, int split_param, int out_ld_per_slice,
    int m, int n, int k,
    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8, const uint32_t* d_bound8,
    uint32_t nonce_id, uint32_t layer_id, HitRecord* d_hit,
    int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
    uint16_t* d_snapshot_a_scales, const uint16_t* d_a_scales_src,
    cudaStream_t st, const __nv_bfloat16* d_sum3_part, size_t sum3_slot,
    DecodeStats* d_dec_stats,
    uint32_t* d_hit_lock, const uint32_t* d_seed_b8,
    int peel_mode_arg = -1, int ws_n256_mode = -1,
    uint32_t a_slice_stride_rows = 0u) {
  constexpr int kStages = 3;
  constexpr bool kDoSum4 = (SUM_PARTS == 3);
  constexpr int kWsStages = kDoSum4 ? 3 : 4;
  constexpr int kGroup = 8;
  const int grid_m = (m + BM - 1) / BM;
  const int grid_n = (n + 127) / 128;
  const int grid = grid_m * grid_n;
  if (grid <= 0) return;
  const int peel_mode = resolve_peel_mode(peel_mode_arg, k);
  const bool mxfp8_peel = (peel_mode == kPeelModeMxfp8);
  const bool int8_peel = (peel_mode == kPeelModeInt8);
  const uint16_t* d_ap_ue = mxfp8_peel
      ? reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(d_a_peel) + peel_ue_offset(m))
      : nullptr;
  const uint16_t* d_bp_ue = mxfp8_peel
      ? reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(d_b_peel) + peel_ue_offset(n))
      : nullptr;
  const int peel_cols_bytes = mxfp8_peel ? 64 : 128;

  uint32_t infer_flags = 0u;
  if (swizzle_alongm_enabled() && (grid_n >= 128) && (grid_n > grid_m * 2)) {
    infer_flags |= kInferFlagAlongM;
  }
  if (tma_evict_b_enabled() &&
      (((size_t)n * (size_t)k > (16ull << 20)) || (SPLIT_MODE == 2) || (n >= 16384))) {
    infer_flags |= kInferFlagEvictB;
  }
  if (mxfp8_peel) {
    infer_flags |= kInferFlagMxfp8Peel;
  }
  if (int8_peel) {
    infer_flags |= kInferFlagInt8Peel;
  }
  if constexpr (SUM_PARTS > 0) {
    if (sum4_prefetch_enabled()) {
      infer_flags |= kInferFlagSum4Prefetch;
    }
  }
  if (tma::enabled()) {
    CUtensorMap tmap_a, tmap_b;
    const int l2m = tma_l2_256_mode();
    const bool promote_a = (l2m == 1 || l2m == 2);
    const bool promote_b = (l2m == 1) && ((infer_flags & kInferFlagEvictB) == 0u);
    if (get_tmap_2d_u8_sw64_l2_256(d_a_prime, m, k, 64u, uint32_t(BM), tmap_a, promote_a) &&
        get_tmap_2d_u8_sw64_l2_256(d_b_prime, n, k, 64u, 128u, tmap_b, promote_b)) {
      if constexpr (SUM_PARTS != 1 && BM == 128 && (!kDoSum4 || SPLIT_MODE == 0)) {
        if (!int8_peel && a_slice_stride_rows == 0u && resolve_ws_gemm_n256(ws_n256_mode) && (m >= 128) && ((n & 255) == 0)) {
          CUtensorMap tmap_ap, tmap_bp;
          CUtensorMap tmap_d0{}, tmap_d1{}, tmap_d2{}, tmap_d3{};
          bool tmap_d_ok = true;
          if constexpr (!kDoSum4) {
            if constexpr (SPLIT_MODE == 0) {
              tmap_d_ok = tma::get_tmap_2d_bf16_sw64(
                  d_out4.p[0], uint64_t(m), uint64_t(n), 8u, 32u, tmap_d0);
            } else if constexpr (SPLIT_MODE == 1) {
              tmap_d_ok = (split_param > 0 && split_param < n && (split_param & 255) == 0 &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[0], uint64_t(m), uint64_t(split_param), 8u, 32u, tmap_d0) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[1], uint64_t(m), uint64_t(n - split_param), 8u, 32u, tmap_d1));
            } else if constexpr (SPLIT_MODE == 2) {
              const uint64_t ld_slice = (out_ld_per_slice > 0) ? uint64_t(out_ld_per_slice) : uint64_t(split_param);
              tmap_d_ok = (split_param > 0 && (split_param & 255) == 0 &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[0], uint64_t(m), uint64_t(split_param), 8u, 32u, tmap_d0, ld_slice) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[1], uint64_t(m), uint64_t(split_param), 8u, 32u, tmap_d1, ld_slice) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[2], uint64_t(m), uint64_t(split_param), 8u, 32u, tmap_d2, ld_slice) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[3], uint64_t(m), uint64_t(split_param), 8u, 32u, tmap_d3, ld_slice));
            }
          }
          const int ws256_tiles = grid_m * (n >> 8);
          if (ws256_tiles > 0 && tmap_d_ok &&
              get_tmap_2d_u8_sw64_l2_256(d_a_peel, m, peel_cols_bytes, 64u, 128u, tmap_ap) &&
              get_tmap_2d_u8_sw64_l2_256(d_b_peel, n, peel_cols_bytes, 64u, 128u, tmap_bp)) {
            constexpr size_t kSmemWs256 = ws_infer_256_smem_bytes(kDoSum4);
            bool& attr_ws256 = infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 3>();
            if (!attr_ws256) {
              cudaFuncSetAttribute(k_pearl_infer_ws_tma_128x256<kStages, kGroup, kDoSum4, USE_CS_STORE, SPLIT_MODE>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemWs256);
              attr_ws256 = true;
            }
            const int sm_cnt = gemm_sm_count();
            const int ws256_grid = (ws256_tiles < sm_cnt) ? ws256_tiles : sm_cnt;
            launch_pdl_gemm(k_pearl_infer_ws_tma_128x256<kStages, kGroup, kDoSum4, USE_CS_STORE, SPLIT_MODE>,
                            dim3(ws256_grid), dim3(384), kSmemWs256, st,
                            tmap_a, tmap_b, tmap_ap, tmap_bp,
                            tmap_d0, tmap_d1, tmap_d2, tmap_d3,
                            d_inv_alpha_a, d_inv_alpha_b, d_out4,
                            m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                            d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
                            d_sum3_part, sum3_slot, d_dec_stats, split_param,
                            d_hit_lock, d_seed_b8, infer_flags, d_ap_ue, d_bp_ue);
            return;
          }
        }
      }
      if constexpr (SUM_PARTS != 1) {
        if (!int8_peel && a_slice_stride_rows == 0u && ws_gemm_enabled()) {
          CUtensorMap tmap_ap, tmap_bp;
          CUtensorMap tmap_d0{}, tmap_d1{}, tmap_d2{}, tmap_d3{};
          bool tmap_d_ok = true;
          if constexpr (!kDoSum4) {
            if constexpr (SPLIT_MODE == 0) {
              tmap_d_ok = tma::get_tmap_2d_bf16_sw64(
                  d_out4.p[0], uint64_t(m), uint64_t(n), uint32_t(BM), 32u, tmap_d0);
            } else if constexpr (SPLIT_MODE == 1) {
              tmap_d_ok = (split_param > 0 && split_param < n && (split_param & 127) == 0 &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[0], uint64_t(m), uint64_t(split_param), uint32_t(BM), 32u, tmap_d0) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[1], uint64_t(m), uint64_t(n - split_param), uint32_t(BM), 32u, tmap_d1));
            } else if constexpr (SPLIT_MODE == 2) {
              const uint64_t ld_slice = (out_ld_per_slice > 0) ? uint64_t(out_ld_per_slice) : uint64_t(split_param);
              tmap_d_ok = (split_param > 0 && (split_param & 127) == 0 &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[0], uint64_t(m), uint64_t(split_param), uint32_t(BM), 32u, tmap_d0, ld_slice) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[1], uint64_t(m), uint64_t(split_param), uint32_t(BM), 32u, tmap_d1, ld_slice) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[2], uint64_t(m), uint64_t(split_param), uint32_t(BM), 32u, tmap_d2, ld_slice) &&
                           tma::get_tmap_2d_bf16_sw64(
                               d_out4.p[3], uint64_t(m), uint64_t(split_param), uint32_t(BM), 32u, tmap_d3, ld_slice));
            }
          }
          if (tmap_d_ok &&
              get_tmap_2d_u8_sw64_l2_256(d_a_peel, m, peel_cols_bytes, 64u, uint32_t(BM), tmap_ap) &&
              get_tmap_2d_u8_sw64_l2_256(d_b_peel, n, peel_cols_bytes, 64u, 128u, tmap_bp)) {
            constexpr size_t kSmemWs = ws_infer_smem_bytes(BM, kDoSum4);
            constexpr int kWsThreads = (BM == 128) ? 384 : 256;
            bool& attr_ws = infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 2>();
            if (!attr_ws) {
              cudaFuncSetAttribute(k_pearl_infer_ws_tma<BM, kWsStages, kGroup, kDoSum4, USE_CS_STORE, SPLIT_MODE>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemWs);
              attr_ws = true;
            }
            const int sm_cnt = gemm_sm_count();
            const int ws_grid = (grid < sm_cnt) ? grid : sm_cnt;
            launch_pdl_gemm(k_pearl_infer_ws_tma<BM, kWsStages, kGroup, kDoSum4, USE_CS_STORE, SPLIT_MODE>,
                            dim3(ws_grid), dim3(kWsThreads), kSmemWs, st,
                            tmap_a, tmap_b, tmap_ap, tmap_bp,
                            tmap_d0, tmap_d1, tmap_d2, tmap_d3,
                            d_inv_alpha_a, d_inv_alpha_b, d_out4,
                            m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                            d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
                            d_sum3_part, sum3_slot, d_dec_stats, split_param, out_ld_per_slice,
                            d_hit_lock, d_seed_b8, infer_flags, d_ap_ue, d_bp_ue);
            return;
          }
        }
      }
      constexpr size_t kSmemTma = kStages * (BM * 64 + 128 * 64) + 64;
      if (int8_peel) {
        bool& attr_i8 = infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 5>();
        if (!attr_i8) {
          cudaFuncSetAttribute(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeInt8>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemTma);
          attr_i8 = true;
        }
        launch_pdl_gemm(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeInt8>,
                        dim3(grid), dim3(128), kSmemTma, st,
                        tmap_a, tmap_b, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out4,
                        m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
                        d_sum3_part, sum3_slot, d_dec_stats, split_param, out_ld_per_slice,
                        d_hit_lock, d_seed_b8, infer_flags, a_slice_stride_rows);
        return;
      }
      if (mxfp8_peel) {
        bool& attr_mx = infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 4>();
        if (!attr_mx) {
          cudaFuncSetAttribute(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeMxfp8>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemTma);
          attr_mx = true;
        }
        launch_pdl_gemm(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeMxfp8>,
                        dim3(grid), dim3(128), kSmemTma, st,
                        tmap_a, tmap_b, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out4,
                        m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
                        d_sum3_part, sum3_slot, d_dec_stats, split_param, out_ld_per_slice,
                        d_hit_lock, d_seed_b8, infer_flags, a_slice_stride_rows);
        return;
      }
      bool& attr = infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 1>();
      if (!attr) {
        cudaFuncSetAttribute(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeBf16>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemTma);
        attr = true;
      }
      launch_pdl_gemm(k_pearl_infer_2x2_tma<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, kPeelModeBf16>,
                      dim3(grid), dim3(128), kSmemTma, st,
                      tmap_a, tmap_b, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out4,
                      m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                      d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
                      d_sum3_part, sum3_slot, d_dec_stats, split_param, out_ld_per_slice,
                      d_hit_lock, d_seed_b8, infer_flags, a_slice_stride_rows);
      return;
    }
  }
  constexpr size_t kSmem = kStages * (BM * 64 + 128 * 64);
  bool& attr = infer_attr_ready<BM, SUM_PARTS, USE_CS_STORE, SPLIT_MODE, 0>();
  if (!attr) {
    cudaFuncSetAttribute(k_pearl_infer_2x2<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
    attr = true;
  }
  launch_pdl_gemm(k_pearl_infer_2x2<BM, kStages, kGroup, SUM_PARTS, USE_CS_STORE, SPLIT_MODE>,
                  dim3(grid), dim3(128), kSmem, st,
                  d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out4,
                  m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                  d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
                  d_sum3_part, sum3_slot, d_dec_stats, split_param, out_ld_per_slice,
                  d_hit_lock, d_seed_b8, infer_flags, a_slice_stride_rows);
}

inline bool select_infer_bm64(int m, int n) {
  // Use BM=64 for:
  //   1) small-M (m <= 64)
  //   2) m <= 128 with mid-N (4096 <= n <= 8192): doubles CTA count (e.g. 80 vs 40 CTAs on M=128 wo_b N=5120),
  //      while keeping BM=128 on cat4 N=32768 (already 256 CTAs -> avoids doubling 40 MB B' DRAM reads!)
  //   3) narrow-N 512-row interleaved prefill chunks (wq_a N=1280, wkv N=512)
  //   4) tail-heavy M restricted to m <= 768 && n <= 2048 so large prompts (Q=1028/2052/4100, m%128==4)
  //      never double B' DRAM traffic!
  const int m_rem128 = m & 127;
  const bool tail_heavy =
      tail_bm64_enabled() && (m > 512) && (m <= 768) && (n <= 2048) && (m_rem128 > 0) && (m_rem128 <= 32);
  return (m <= 64) || (m <= 128 && n >= 4096 && n <= 8192) || (m <= 512 && n <= 2048) || tail_heavy;
}

template <int GROUP_N>
inline bool& mine_ws256_attr_ready() {
  static bool ready = false;
  return ready;
}

template <int GROUP_N>
inline void launch_mine_ws_tma_128x256_g(
    int ws256_grid, cudaStream_t st,
    const CUtensorMap& tmap_a, const CUtensorMap& tmap_b,
    int m, int n, int k,
    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8, const uint32_t* d_bound8,
    uint32_t nonce_id, uint32_t layer_id, HitRecord* d_hit,
    int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src, uint32_t* d_hit_lock) {
  constexpr int kWs256Stages = 3;
  constexpr size_t kSmemWs256 = ws_mine_256_smem_bytes();  // 82,944 B (81.0 KB)
  bool& attr_set = mine_ws256_attr_ready<GROUP_N>();
  if (!attr_set) {
    cudaFuncSetAttribute(k_pearl_mine_ws_tma_128x256<kWs256Stages, GROUP_N>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemWs256);
    attr_set = true;
  }
  k_pearl_mine_ws_tma_128x256<kWs256Stages, GROUP_N><<<ws256_grid, 384, kSmemWs256, st>>>(
      tmap_a, tmap_b, m, n, k, d_a_keys, d_hash_b8, d_bound8,
      nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
}

inline bool select_epilogue_cs(bool do_sum4, int m, int n) {
  if (do_sum4 || !epilogue_cs_enabled()) return false;
  const size_t out_bytes = (size_t)m * (size_t)n * 2ull;
  const size_t thresh = epilogue_cs_threshold_bytes();
  return (thresh == 0ull) ? true : (out_bytes >= thresh);
}

}  // namespace

// Explicit variant launcher: 0=128x128x64(s3), 1=128x256x64(s3), 2=128x128x128(s2), 3=4x2(s3), 4=2x2(s3,peak TMA/cp.async)
void launch_mine_gemm_sm121_variant(int variant, const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                                    int m, int n, int k,
                                    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                                    const uint32_t* d_bound8,
                                    uint32_t nonce_id, uint32_t layer_id,
                                    HitRecord* d_hit,
                                    int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                                    cudaStream_t st,
                                    uint32_t* d_hit_lock) {
  if (variant == 4) {
    constexpr int kStages = 3;
    int grid = ((m + 127) / 128) * ((n + 127) / 128);
    if (tma::enabled()) {
      CUtensorMap tmap_a, tmap_b;
      if (get_tmap_2d_u8_sw64_l2_256(d_a_prime, m, k, 64u, 128u, tmap_a, true, /*force_256=*/true) &&
          get_tmap_2d_u8_sw64_l2_256(d_b_prime, n, k, 64u, 128u, tmap_b, true, /*force_256=*/true)) {
        if (ws_mine_enabled() && grid > 0) {
          const int sm_cnt = gemm_sm_count();
          if (ws_mine_n256_enabled() && n >= 256 && (n & 255) == 0) {
            const int ws256_tiles = ((m + 127) / 128) * (n / 256);
            if (ws256_tiles > 0) {
              const int ws256_grid = (ws256_tiles < sm_cnt) ? ws256_tiles : sm_cnt;
              const int gn = idle_group_n();
              if (gn == 2) {
                launch_mine_ws_tma_128x256_g<2>(ws256_grid, st, tmap_a, tmap_b, m, n, k,
                    d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                    d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
              } else if (gn == 8) {
                launch_mine_ws_tma_128x256_g<8>(ws256_grid, st, tmap_a, tmap_b, m, n, k,
                    d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                    d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
              } else if (gn == 16) {
                launch_mine_ws_tma_128x256_g<16>(ws256_grid, st, tmap_a, tmap_b, m, n, k,
                    d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                    d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
              } else {
                launch_mine_ws_tma_128x256_g<4>(ws256_grid, st, tmap_a, tmap_b, m, n, k,
                    d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                    d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
              }
              return;
            }
          }
          constexpr int kWsStages = 4;
          constexpr size_t kSmemWs = ws_mine_128_smem_bytes();  // 70,400 B (68.75 KB)
          if (!g_attr_mine_v4_ws) {
            cudaFuncSetAttribute(k_pearl_mine_ws_tma<kWsStages, 16>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemWs);
            g_attr_mine_v4_ws = true;
          }
          const int ws_grid = (grid < sm_cnt) ? grid : sm_cnt;
          k_pearl_mine_ws_tma<kWsStages, 16><<<ws_grid, 384, kSmemWs, st>>>(
              tmap_a, tmap_b, m, n, k, d_a_keys, d_hash_b8, d_bound8,
              nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
          return;
        }
        constexpr size_t kSmemTma = kStages * (128 * 64 + 128 * 64) + 64;  // 49,216 B (2 CTAs/SM!)
        if (!g_attr_mine_v4_tma) {
          cudaFuncSetAttribute(k_pearl_mine_128x128x64_2x2_tma<kStages, 16>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemTma);
          g_attr_mine_v4_tma = true;
        }
        k_pearl_mine_128x128x64_2x2_tma<kStages, 16><<<grid, 128, kSmemTma, st>>>(
            tmap_a, tmap_b, m, n, k, d_a_keys, d_hash_b8, d_bound8,
            nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
        return;
      }
    }
    constexpr size_t kSmem = kStages * (128 * 64 + 128 * 64);  // 48 KB (2 CTAs/SM!)
    if (!g_attr_mine_v4) {
      cudaFuncSetAttribute(k_pearl_mine_128x128x64_2x2<kStages, 16>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
      g_attr_mine_v4 = true;
    }
    k_pearl_mine_128x128x64_2x2<kStages, 16><<<grid, 128, kSmem, st>>>(
        d_a_prime, d_b_prime, m, n, k, d_a_keys, d_hash_b8, d_bound8,
        nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
    return;
  }
  if (variant == 3) {
    constexpr int kStages = 3;
    constexpr size_t kSmem = kStages * (128 * 64 + 128 * 64);  // 48 KB (2 CTAs/SM!)
    static bool attr3 = false;
    if (!attr3) {
      cudaFuncSetAttribute(k_pearl_mine_128x128x64_4x2<kStages>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
      attr3 = true;
    }
    int grid = ((m + 127) / 128) * ((n + 127) / 128);
    k_pearl_mine_128x128x64_4x2<kStages><<<grid, 256, kSmem, st>>>(
        d_a_prime, d_b_prime, m, n, k, d_a_keys, d_hash_b8, d_bound8,
        nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
    return;
  }
  if (variant == 1 && (n % 256 == 0)) {
    constexpr int kStages = 3;
    constexpr size_t kSmem = kStages * (128 * 64 + 256 * 64);  // 72 KB
    static bool attr1 = false;
    if (!attr1) {
      cudaFuncSetAttribute(k_pearl_mine_128x256x64<kStages>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
      attr1 = true;
    }
    int grid = ((m + 127) / 128) * ((n + 255) / 256);
    k_pearl_mine_128x256x64<kStages><<<grid, 512, kSmem, st>>>(
        d_a_prime, d_b_prime, m, n, k, d_a_keys, d_hash_b8, d_bound8,
        nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
    return;
  }
  if (variant == 2 && (k % 128 == 0)) {
    constexpr int kStages = 2;
    constexpr size_t kSmem = kStages * (128 * 128 + 128 * 128);  // 64 KB
    static bool attr2 = false;
    if (!attr2) {
      cudaFuncSetAttribute(k_pearl_mine_128x128x128<kStages>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
      attr2 = true;
    }
    int grid = ((m + 127) / 128) * ((n + 127) / 128);
    k_pearl_mine_128x128x128<kStages><<<grid, 256, kSmem, st>>>(
        d_a_prime, d_b_prime, m, n, k, d_a_keys, d_hash_b8, d_bound8,
        nonce_id, layer_id, d_hit, d_snapshot_a_codes, d_a_codes_src, d_hit_lock);
    return;
  }
  constexpr int kStages = 3;
  constexpr size_t kSmem = kStages * (128 * 64 + 128 * 64);  // 48 KB
  static bool attr0 = false;
  if (!attr0) {
    cudaFuncSetAttribute(k_pearl_gemm_sm121_128x128<kStages, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem);
    attr0 = true;
  }
  int grid = ((m + 127) / 128) * ((n + 127) / 128);
  k_pearl_gemm_sm121_128x128<kStages, false><<<grid, 256, kSmem, st>>>(
      d_a_prime, d_b_prime, nullptr, nullptr, nullptr, nullptr, nullptr,
      m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
      d_snapshot_a_codes, d_a_codes_src, nullptr, nullptr, d_hit_lock, nullptr);
}

void launch_mine_gemm_sm121(const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                            int m, int n, int k,
                            const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                            const uint32_t* d_bound8,
                            uint32_t nonce_id, uint32_t layer_id,
                            HitRecord* d_hit,
                            int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                            cudaStream_t st,
                            uint32_t* d_hit_lock) {
  // Default to peak-throughput WS 128x256 / 128x128 TMA / 2x2 fallback
  launch_mine_gemm_sm121_variant(4, d_a_prime, d_b_prime, m, n, k,
                                 d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
                                 d_snapshot_a_codes, d_a_codes_src, st, d_hit_lock);
}

void launch_infer_gemm_sm121(const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                             const __nv_bfloat16* d_a_peel, const __nv_bfloat16* d_b_peel,
                             const float* d_inv_alpha_a, const float* d_inv_alpha_b,
                             __nv_bfloat16* d_out,
                             int m, int n, int k,
                             const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                             const uint32_t* d_bound8,
                             uint32_t nonce_id, uint32_t layer_id,
                             HitRecord* d_hit,
                             int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                             uint16_t* d_snapshot_a_scales, const uint16_t* d_a_scales_src,
                             cudaStream_t st,
                             const __nv_bfloat16* d_sum3_part,
                             size_t sum3_slot,
                             DecodeStats* d_dec_stats,
                             __nv_bfloat16* d_out_1,
                             int split_n,
                             uint32_t* d_hit_lock,
                             const uint32_t* d_seed_b8,
                             int peel_mode,
                             int ws_n256_mode,
                             int sum_parts,
                             uint32_t a_slice_stride_rows) {
  const InferOut4 out4 = {{d_out, d_out_1, nullptr, nullptr}};
  const int eff_sum = (d_sum3_part != nullptr) ? ((sum_parts == 1) ? 1 : 3) : 0;
  const bool do_sum = (eff_sum > 0);
  const bool is_split2 = (!do_sum && d_out_1 != nullptr && split_n > 0 && split_n < n);
  const bool ws_n256_req = (eff_sum != 1) && (a_slice_stride_rows == 0u) &&
                           resolve_ws_gemm_n256(ws_n256_mode) && (m >= 128) && ((n & 255) == 0) &&
                           (!is_split2 || ((split_n & 255) == 0));
  const bool use_bm64 = !ws_n256_req && select_infer_bm64(m, n);
  const bool use_cs = select_epilogue_cs(do_sum, m, n);

  if (use_bm64) {
    if (eff_sum == 3) {
      dispatch_infer_gemm_t<64, 3, false, 0>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, d_sum3_part, sum3_slot, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode, a_slice_stride_rows);
    } else if (eff_sum == 1) {
      dispatch_infer_gemm_t<64, 1, false, 0>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, d_sum3_part, sum3_slot, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode, a_slice_stride_rows);
    } else if (is_split2) {
      if (use_cs) {
        dispatch_infer_gemm_t<64, 0, true, 1>(
            d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, split_n, 0,
            m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
            d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
            st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
            peel_mode, ws_n256_mode, a_slice_stride_rows);
      } else {
        dispatch_infer_gemm_t<64, 0, false, 1>(
            d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, split_n, 0,
            m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
            d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
            st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
            peel_mode, ws_n256_mode, a_slice_stride_rows);
      }
    } else {
      if (use_cs) {
        dispatch_infer_gemm_t<64, 0, true, 0>(
            d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
            m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
            d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
            st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
            peel_mode, ws_n256_mode, a_slice_stride_rows);
      } else {
        dispatch_infer_gemm_t<64, 0, false, 0>(
            d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
            m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
            d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
            st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
            peel_mode, ws_n256_mode, a_slice_stride_rows);
      }
    }
    return;
  }

  if (eff_sum == 3) {
    dispatch_infer_gemm_t<128, 3, false, 0>(
        d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
        m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
        st, d_sum3_part, sum3_slot, d_dec_stats, d_hit_lock, d_seed_b8,
        peel_mode, ws_n256_mode, a_slice_stride_rows);
  } else if (eff_sum == 1) {
    dispatch_infer_gemm_t<128, 1, false, 0>(
        d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
        m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
        st, d_sum3_part, sum3_slot, d_dec_stats, d_hit_lock, d_seed_b8,
        peel_mode, ws_n256_mode, a_slice_stride_rows);
  } else if (is_split2) {
    if (use_cs) {
      dispatch_infer_gemm_t<128, 0, true, 1>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, split_n, 0,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode, a_slice_stride_rows);
    } else {
      dispatch_infer_gemm_t<128, 0, false, 1>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, split_n, 0,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode, a_slice_stride_rows);
    }
  } else {
    if (use_cs) {
      dispatch_infer_gemm_t<128, 0, true, 0>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode, a_slice_stride_rows);
    } else {
      dispatch_infer_gemm_t<128, 0, false, 0>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4, 0, 0,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode, a_slice_stride_rows);
    }
  }
}

void launch_infer_gemm_sm121_split4(const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                                    const __nv_bfloat16* d_a_peel, const __nv_bfloat16* d_b_peel,
                                    const float* d_inv_alpha_a, const float* d_inv_alpha_b,
                                    __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                    __nv_bfloat16* d_out_2, __nv_bfloat16* d_out_3,
                                    int split_stride, int out_ld_per_slice,
                                    int m, int n, int k,
                                    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                                    const uint32_t* d_bound8,
                                    uint32_t nonce_id, uint32_t layer_id,
                                    HitRecord* d_hit,
                                    int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                                    uint16_t* d_snapshot_a_scales, const uint16_t* d_a_scales_src,
                                    cudaStream_t st,
                                    DecodeStats* d_dec_stats,
                                    uint32_t* d_hit_lock,
                                    const uint32_t* d_seed_b8,
                                    int peel_mode,
                                    int ws_n256_mode) {
  const InferOut4 out4 = {{d_out_0, d_out_1, d_out_2, d_out_3}};
  const bool ws_n256_req = resolve_ws_gemm_n256(ws_n256_mode) && (m >= 128) && ((n & 255) == 0) &&
                           (split_stride > 0) && ((split_stride & 255) == 0);
  const bool use_bm64 = !ws_n256_req && select_infer_bm64(m, n);
  const bool use_cs = select_epilogue_cs(false, m, n);
  if (use_bm64) {
    if (use_cs) {
      dispatch_infer_gemm_t<64, 0, true, 2>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4,
          split_stride, out_ld_per_slice,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode);
    } else {
      dispatch_infer_gemm_t<64, 0, false, 2>(
          d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4,
          split_stride, out_ld_per_slice,
          m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
          d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
          st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
          peel_mode, ws_n256_mode);
    }
    return;
  }
  if (use_cs) {
    dispatch_infer_gemm_t<128, 0, true, 2>(
        d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4,
        split_stride, out_ld_per_slice,
        m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
        st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
        peel_mode, ws_n256_mode);
  } else {
    dispatch_infer_gemm_t<128, 0, false, 2>(
        d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, out4,
        split_stride, out_ld_per_slice,
        m, n, k, d_a_keys, d_hash_b8, d_bound8, nonce_id, layer_id, d_hit,
        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src,
        st, nullptr, 0, d_dec_stats, d_hit_lock, d_seed_b8,
        peel_mode, ws_n256_mode);
  }
}

void launch_decode_gemm_sm121(const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                              const __nv_bfloat16* d_a_peel, const __nv_bfloat16* d_b_peel,
                              const float* d_inv_alpha_a, const float* d_inv_alpha_b,
                              __nv_bfloat16* d_out,
                              int m, int n, int k,
                              const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                              const uint32_t* d_bound8,
                              uint32_t layer_id,
                              HitRecord* d_hit,
                              int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                              uint16_t* d_snapshot_a_scales, const uint16_t* d_a_scales_src,
                              DecodeStats* d_dec_stats,
                              cudaStream_t st,
                              uint32_t* d_hit_lock,
                              const uint32_t* d_seed_b8) {
  const bool bn32_eligible =
      dec_bn32_enabled() &&
      (m > 0 && m <= 16 && (m & 3) == 0) &&
      (n > 0 && (n & 127) == 0) &&
      (k > 0 && (k & 63) == 0) &&
      ((reinterpret_cast<uintptr_t>(d_a_prime) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_b_prime) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_a_peel) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_b_peel) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(d_out) & 15u) == 0u);
  if (bn32_eligible) {
    DecodeBn32Scratch& scratch = get_decode_bn32_scratch(st, true);
    if (scratch.msgs != nullptr && scratch.counters != nullptr && (n >> 7) <= scratch.max_tiles128) {
      const int grid32 = n >> 5;
      if (m <= 8) {
        launch_pdl_gemm(k_pearl_decode_16x32x64<false>, dim3(grid32), dim3(32), 0, st,
                        d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out,
                        m, n, k, d_a_keys, d_hash_b8, d_bound8, layer_id, d_hit,
                        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src, d_dec_stats,
                        d_hit_lock, d_seed_b8, scratch.msgs, scratch.counters);
      } else {
        launch_pdl_gemm(k_pearl_decode_16x32x64<true>, dim3(grid32), dim3(32), 0, st,
                        d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out,
                        m, n, k, d_a_keys, d_hash_b8, d_bound8, layer_id, d_hit,
                        d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src, d_dec_stats,
                        d_hit_lock, d_seed_b8, scratch.msgs, scratch.counters);
      }
      return;
    }
  }
  constexpr int kStages = 4;
  constexpr size_t kSmemDec = kStages * (16 * 64 + 128 * 64);  // 36 KB (2 CTAs/SM, 3 stages in flight!)
  if (!g_attr_decode) {
    cudaFuncSetAttribute(k_pearl_decode_16x128x64<kStages>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemDec);
    g_attr_decode = true;
  }
  int grid = (n + 127) / 128;
  launch_pdl_gemm(k_pearl_decode_16x128x64<kStages>, dim3(grid), dim3(128), kSmemDec, st,
                  d_a_prime, d_b_prime, d_a_peel, d_b_peel, d_inv_alpha_a, d_inv_alpha_b, d_out,
                  m, n, k, d_a_keys, d_hash_b8, d_bound8, layer_id, d_hit,
                  d_snapshot_a_codes, d_a_codes_src, d_snapshot_a_scales, d_a_scales_src, d_dec_stats,
                  d_hit_lock, d_seed_b8);
}

void warm_gemm_smem_attributes() {
  constexpr int kStages = 3;
  constexpr int kWsMineStages = 4;
  constexpr int kWsMine256Stages = 3;
  constexpr int kDecStages = 4;
  constexpr size_t kSmem128 = kStages * (128 * 64 + 128 * 64);
  constexpr size_t kSmem128Tma = kSmem128 + 64;
  constexpr size_t kSmemMineWs = ws_mine_128_smem_bytes();
  constexpr size_t kSmemMineWs256 = ws_mine_256_smem_bytes();
  constexpr size_t kSmemDec = kDecStages * (16 * 64 + 128 * 64);
  (void)tma::enabled();
  (void)gemm_pdl_enabled();
  (void)epilogue_cs_enabled();
  (void)epilogue_cs_threshold_bytes();
  (void)tail_bm64_enabled();
  (void)swizzle_alongm_enabled();
  (void)tma_evict_b_enabled();
  (void)tma_l2_256_mode();
  (void)sum4_prefetch_enabled();
  (void)idle_group_n();
  (void)dec_bn32_enabled();
  (void)ws_gemm_enabled();
  (void)ws_gemm_n256_enabled();
  (void)mxfp8_peel_env_enabled();
  (void)int8_peel_env_mode();
  (void)ws_mine_enabled();
  (void)ws_mine_n256_enabled();
  (void)gemm_sm_count();
  // Pre-allocate & zero BN=32 decode scratch buffer before any CUDA graph capture!
  if (dec_bn32_enabled()) {
    (void)get_decode_bn32_scratch(nullptr, true);
  }
  cudaFuncSetAttribute(k_pearl_mine_128x128x64_2x2<kStages, 16>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem128);
  g_attr_mine_v4 = true;
  cudaFuncSetAttribute(k_pearl_mine_128x128x64_2x2_tma<kStages, 16>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem128Tma);
  g_attr_mine_v4_tma = true;
  cudaFuncSetAttribute(k_pearl_mine_ws_tma<kWsMineStages, 16>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemMineWs);
  g_attr_mine_v4_ws = true;
  cudaFuncSetAttribute(k_pearl_mine_ws_tma_128x256<kWsMine256Stages, 2>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemMineWs256);
  mine_ws256_attr_ready<2>() = true;
  cudaFuncSetAttribute(k_pearl_mine_ws_tma_128x256<kWsMine256Stages, 4>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemMineWs256);
  mine_ws256_attr_ready<4>() = true;
  cudaFuncSetAttribute(k_pearl_mine_ws_tma_128x256<kWsMine256Stages, 8>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemMineWs256);
  mine_ws256_attr_ready<8>() = true;
  cudaFuncSetAttribute(k_pearl_mine_ws_tma_128x256<kWsMine256Stages, 16>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemMineWs256);
  mine_ws256_attr_ready<16>() = true;
  // Warm all (BM in {64,128}) x (SPLIT_MODE in {0,1,2}) x (SUM_PARTS in {0,1,3} / USE_CS_STORE) variants
  warm_infer_gemm_attr<64, 0, false, 0>();
  warm_infer_gemm_attr<64, 0, true, 0>();
  warm_infer_gemm_attr<64, 1, false, 0>();
  warm_infer_gemm_attr<64, 3, false, 0>();
  warm_infer_gemm_attr<64, 0, false, 1>();
  warm_infer_gemm_attr<64, 0, true, 1>();
  warm_infer_gemm_attr<64, 0, false, 2>();
  warm_infer_gemm_attr<64, 0, true, 2>();
  warm_infer_gemm_attr<128, 0, false, 0>();
  warm_infer_gemm_attr<128, 0, true, 0>();
  warm_infer_gemm_attr<128, 1, false, 0>();
  warm_infer_gemm_attr<128, 3, false, 0>();
  warm_infer_gemm_attr<128, 0, false, 1>();
  warm_infer_gemm_attr<128, 0, true, 1>();
  warm_infer_gemm_attr<128, 0, false, 2>();
  warm_infer_gemm_attr<128, 0, true, 2>();
  cudaFuncSetAttribute(k_pearl_decode_16x128x64<kDecStages>,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemDec);
  g_attr_decode = true;
}

}  // namespace pearl
