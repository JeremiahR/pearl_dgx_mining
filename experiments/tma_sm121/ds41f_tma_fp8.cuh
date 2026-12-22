#pragma once

// Blackwell (sm_120+/sm_121a) TMA 2D/4D Runtime, Bounded LRU CUtensorMap Cache,
// and Device Primitives for ds41f-engine Prefill & Wide-64 C=8 Decode GEMMs.
//
// Design invariants (empirically verified 0-ULP bit-exact on NVIDIA GB10 sm_121a):
//   1. Zero -lcuda link dependency: dynamically resolves cuTensorMapEncodeTiled via
//      cudaGetDriverEntryPointByVersion (with RTLD_NOLOAD libcuda.so.1 fallback).
//   2. 100% CUDA-Graph capture safe: CUtensorMap descriptors are pure host-side metadata
//      passed by value as __grid_constant__ kernel arguments (never enqueue GPU work).
//   3. Zero-OOB small-M fast path: when M < BM (single M-tile, wide-64 C=8 decode),
//      box_rows = M eliminates Blackwell TMA out-of-bounds zero-fill stalls (up to 2.37x
//      faster on unaligned M=40/48/56 vs padded box_rows=BM).
//   4. SMEM alignment for hardware swizzle:
//      - CU_TENSOR_MAP_SWIZZLE_64B requires 512B-aligned stage bases (sA, sB).
//      - CU_TENSOR_MAP_SWIZZLE_128B requires 1024B-aligned stage bases (wo_a sA).
//      Dynamic `extern __shared__ __align__(128) uint8_t smem[]` starts at offset 0;
//      place mbarriers AFTER all STAGES buffers and never declare static __shared__ vars.
//   5. Runtime opt-in gate: DSGB10_PF_TMA=0 (default OFF) -> 0 overhead, bit-identical
//      to upstream cp.async kernels.
//      DSGB10_PF_TMA=1 -> enables all verified lossless TMA + wide-64 tile paths
//                         (gemm_fp8_p, gemm_fp8_swiglu_p, gemm_fp8_sum4_p, gemm_woa_p, gemm_bf16_p).
//      DSGB10_PF_TMA=2 -> enables FP8 GEMM TMA paths only (gemm_fp8_p/swiglu/sum4).

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace dsk {
namespace tma_pf {

// ============================================================================
// Device TMA & Block-Scaled MMA Primitives (sm_90+ / sm_121a)
// ============================================================================

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t addr = smem_ptr_u32(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(arrive_count) : "memory");
#else
  (void)bar;
  (void)arrive_count;
#endif
}

__device__ __forceinline__ void fence_mbarrier_init_release() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t addr = smem_ptr_u32(bar);
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes)
               : "memory");
#else
  (void)bar;
  (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t addr = smem_ptr_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_DS41F_TMA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_DS41F_TMA_WAIT_%=;\n"
      "}\n" ::"r"(addr), "r"(parity) : "memory");
#else
  (void)bar;
  (void)parity;
#endif
}

__device__ __forceinline__ void load_2d(uint32_t smem_dst, const CUtensorMap* tmap,
                                        int32_t c0, int32_t c1, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t bar_addr = smem_ptr_u32(bar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(bar_addr) : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)bar;
#endif
}

__device__ __forceinline__ void load_4d(uint32_t smem_dst, const CUtensorMap* tmap,
                                        int32_t c0, int32_t c1, int32_t c2, int32_t c3, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t bar_addr = smem_ptr_u32(bar);
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5}], [%6];\n" ::"r"(smem_dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3),
      "r"(bar_addr) : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)c0;
  (void)c1;
  (void)c2;
  (void)c3;
  (void)bar;
#endif
}

// Block-scaled e4m3 x e4m3 MMA with hardware byte_id selector (zero shift/mask per MMA, 0-ULP bit-exact).
template <uint16_t BID>
__device__ __forceinline__ void mma_e4m3_e4m3_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"(BID), "h"((uint16_t)0),
        "r"(sfb), "h"(BID), "h"((uint16_t)0));
#else
  (void)d; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// Multi-segment descriptor pack passed by value as __grid_constant__ kernel parameter.
// Inherits natural CUtensorMap alignment (64/128 bytes) without alignment-reduction warnings.
struct TmaBPack {
  CUtensorMap m[4];
};

// ============================================================================
// Host Dynamic Driver Entry Point & Runtime Gate (DSGB10_PF_TMA)
// ============================================================================

using EncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                   const cuuint64_t*, const cuuint64_t*,
                                   const cuuint32_t*, const cuuint32_t*,
                                   CUtensorMapInterleave, CUtensorMapSwizzle,
                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeTiledFn resolve_encode_tiled_fn() {
  static const EncodeTiledFn fn = []() -> EncodeTiledFn {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult st{};
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12050)
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000u, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && fp != nullptr) {
      return reinterpret_cast<EncodeTiledFn>(fp);
    }
#else
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && fp != nullptr) {
      return reinterpret_cast<EncodeTiledFn>(fp);
    }
#endif
    void* handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!handle) handle = dlopen("libcuda.so.1", RTLD_LAZY);
    if (handle) {
      fp = dlsym(handle, "cuTensorMapEncodeTiled");
      if (fp != nullptr) return reinterpret_cast<EncodeTiledFn>(fp);
    }
    return nullptr;
  }();
  return fn;
}

// Returns DSGB10_PF_TMA mode:
//   0 = disabled (default)
//   1 = full (FP8 prefill + wide-64 TMA, SwiGLU TMA, sum4 TMA, wo_a TMA/small-M, bf16 gate 32x16)
//   2 = FP8 GEMMs TMA only (gemm_fp8_p, gemm_fp8_swiglu_p, gemm_fp8_sum4_p)
inline int mode() {
  static const int m = []() -> int {
    const char* v = std::getenv("DSGB10_PF_TMA");
    if (!v) return 0;
    const int req = std::atoi(v);
    if (req <= 0) return 0;
    if (!resolve_encode_tiled_fn()) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return (major >= 12) ? req : 0;
  }();
  return m;
}

inline bool enabled() { return mode() >= 1; }
inline bool enabled_woa_bf16() { return mode() == 1; }

// ============================================================================
// Thread-Safe Bounded LRU CUtensorMap Cache (2D A and 4D L1-Tiled B)
// ============================================================================

struct Key2D {
  const void* ptr;
  int rows;
  int stride_bytes;
  uint32_t box_bytes;
  uint32_t box_rows;
  uint32_t swizzle;
  uint32_t l2_promo;

  bool operator==(const Key2D& o) const {
    return ptr == o.ptr && rows == o.rows && stride_bytes == o.stride_bytes &&
           box_bytes == o.box_bytes && box_rows == o.box_rows &&
           swizzle == o.swizzle && l2_promo == o.l2_promo;
  }
};

struct Key2DHash {
  size_t operator()(const Key2D& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.ptr) >> 4;
    h ^= static_cast<size_t>(k.rows) * 0x9E3779B97F4A7C15ull;
    h ^= static_cast<size_t>(k.stride_bytes) * 0xBF58476D1CE4E5B9ull;
    h ^= (static_cast<size_t>(k.box_bytes) << 16) ^ (static_cast<size_t>(k.box_rows) << 4) ^
         (static_cast<size_t>(k.swizzle) << 2) ^ static_cast<size_t>(k.l2_promo);
    return h;
  }
};

struct Key4DL1 {
  const void* ptr;
  int N;
  int K;
  uint32_t bn_rows;
  uint32_t l2_promo;

  bool operator==(const Key4DL1& o) const {
    return ptr == o.ptr && N == o.N && K == o.K && bn_rows == o.bn_rows && l2_promo == o.l2_promo;
  }
};

struct Key4DL1Hash {
  size_t operator()(const Key4DL1& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.ptr) >> 4;
    h ^= static_cast<size_t>(k.N) * 0x9E3779B97F4A7C15ull;
    h ^= static_cast<size_t>(k.K) * 0x94D049BB133111EBull;
    h ^= (static_cast<size_t>(k.bn_rows) << 8) ^ static_cast<size_t>(k.l2_promo);
    return h;
  }
};

inline bool get_tmap_a_2d_raw(const void* ptr, int M, int stride_bytes,
                              uint32_t box_bytes, uint32_t bm,
                              CUtensorMapSwizzle swizzle,
                              CUtensorMapL2promotion l2_promo,
                              CUtensorMap& out) {
  if (ptr == nullptr || M <= 0 || stride_bytes <= 0) return false;
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
  if (box_bytes != 64u && box_bytes != 128u) return false;
  if (static_cast<uint32_t>(stride_bytes) < box_bytes || (static_cast<uint32_t>(stride_bytes) & (box_bytes - 1u)) != 0u)
    return false;
  if (bm == 0u || bm > 256u) return false;

  // Zero-OOB optimization: when M < bm (single M-tile), set box_rows = M!
  const uint32_t box_rows = (M < static_cast<int>(bm)) ? static_cast<uint32_t>(M) : bm;

  EncodeTiledFn encode_fn = resolve_encode_tiled_fn();
  if (!encode_fn) return false;

  static constexpr size_t kMaxEntries = 1024;
  using Entry = std::pair<Key2D, CUtensorMap>;
  static std::mutex mu;
  static std::list<Entry> lru;
  static std::unordered_map<Key2D, std::list<Entry>::iterator, Key2DHash> index;

  const Key2D key{ptr, M, stride_bytes, box_bytes, box_rows,
                  static_cast<uint32_t>(swizzle), static_cast<uint32_t>(l2_promo)};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it != index.end()) {
      if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
      out = it->second->second;
      return true;
    }
  }

  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(stride_bytes), static_cast<cuuint64_t>(M)};
  const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(stride_bytes)};
  const cuuint32_t bdim[2] = {box_bytes, box_rows};
  const cuuint32_t estrides[2] = {1u, 1u};

  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
                          gdim, gstride, bdim, estrides,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2_promo,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;

  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it == index.end()) {
      if (lru.size() >= kMaxEntries) {
        index.erase(lru.back().first);
        lru.pop_back();
      }
      lru.emplace_front(key, tm);
      index.emplace(key, lru.begin());
    } else {
      if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
      it->second->second = tm;
    }
  }
  out = tm;
  return true;
}

// 2D TMA map for row-major FP8 activations xq[M][K] with SWIZZLE_64B.
inline bool get_tmap_a_fp8(const void* ptr, int M, int K, uint32_t bm, CUtensorMap& out) {
  const auto l2 = (M <= 64) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  return get_tmap_a_2d_raw(ptr, M, K, 64u, bm, CU_TENSOR_MAP_SWIZZLE_64B, l2, out);
}

// 2D TMA map for row-major BF16 activations x[M][lda] (wo_a) with SWIZZLE_128B.
inline bool get_tmap_a_bf16(const void* ptr, int M, int lda_elems, uint32_t bm, CUtensorMap& out) {
  if (lda_elems <= 0 || lda_elems > (1 << 29)) return false;
  return get_tmap_a_2d_raw(ptr, M, lda_elems * 2, 128u, bm,
                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, out);
}

// 4D TMA map for Mia L1-tiled FP8 weights W[N/8][K/64][8][64] -> loads [bn_rows][64] with SWIZZLE_64B.
inline bool get_tmap_b_l1_4d(const void* ptr, int N, int K, uint32_t bn_rows, CUtensorMap& out) {
  if (ptr == nullptr || N <= 0 || K <= 0) return false;
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
  if ((K & 63) != 0 || (bn_rows & 7u) != 0u || bn_rows == 0u || bn_rows > 256u) return false;
  if (static_cast<uint32_t>(N) < bn_rows || (static_cast<uint32_t>(N) % bn_rows) != 0u) return false;

  EncodeTiledFn encode_fn = resolve_encode_tiled_fn();
  if (!encode_fn) return false;

  static constexpr size_t kMaxEntries = 1024;
  using Entry = std::pair<Key4DL1, CUtensorMap>;
  static std::mutex mu;
  static std::list<Entry> lru;
  static std::unordered_map<Key4DL1, std::list<Entry>::iterator, Key4DL1Hash> index;

  const auto l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
  const Key4DL1 key{ptr, N, K, bn_rows, static_cast<uint32_t>(l2_promo)};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it != index.end()) {
      if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
      out = it->second->second;
      return true;
    }
  }

  const cuuint64_t kt = static_cast<cuuint64_t>(K / 64);
  const cuuint64_t gdim[4] = {64u, 8u, kt, static_cast<cuuint64_t>(N / 8)};
  const cuuint64_t gstride[3] = {64u, 512u, kt * 512u};
  const cuuint32_t bdim[4] = {64u, 8u, 1u, bn_rows / 8u};
  const cuuint32_t estrides[4] = {1u, 1u, 1u, 1u};

  CUtensorMap tm{};
  CUresult rc = encode_fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 4u, const_cast<void*>(ptr),
                          gdim, gstride, bdim, estrides,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, l2_promo,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS) return false;

  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it == index.end()) {
      if (lru.size() >= kMaxEntries) {
        index.erase(lru.back().first);
        lru.pop_back();
      }
      lru.emplace_front(key, tm);
      index.emplace(key, lru.begin());
    } else {
      if (it->second != lru.begin()) lru.splice(lru.begin(), lru, it->second);
      it->second->second = tm;
    }
  }
  out = tm;
  return true;
}

}  // namespace tma_pf
}  // namespace dsk
