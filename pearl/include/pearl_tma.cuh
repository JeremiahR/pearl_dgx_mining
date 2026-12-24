#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace pearl {
namespace tma {

// ============================================================================
// Blackwell (sm_120+/sm_121a) TMA 2D SWIZZLE_64B Device Primitives & Host Cache
//
// CRITICAL GB10 HARDWARE INVARIANTS (empirically verified bit-exact):
//   1. GB10 SM has 101 KB SMEM -> MUST use STAGES = 3 (48 KB + 64 B mbarrier =
//      49,216 B -> 2 CTAs/SM). STAGES = 4 (64 KB) drops to 1 CTA/SM (-22% cliff).
//   2. CU_TENSOR_MAP_SWIZZLE_64B swizzles on absolute SMEM bits [8:7], which
//      equals ((r >> 1) & 3) for 64B-wide rows. Therefore `extern __shared__
//      __align__(128) uint8_t smem[]` MUST start at SMEM offset 0 (512B-aligned):
//      place all mbarrier uint64_t arrays AFTER sA/sB inside dynamic SMEM and
//      NEVER declare static `__shared__` variables before `smem[]`.
// ============================================================================

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Hardware CU_TENSOR_MAP_SWIZZLE_64B byte offset for a 64B-wide row tile (r, c16 in 0..3).
__device__ __forceinline__ int sw64_tma(int r, int c16) {
  return (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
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

__device__ __forceinline__ uint32_t elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t pred = 0;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "elect.sync _|p, 0xFFFFFFFF;\n"
      "@p mov.b32 %0, 1;\n"
      "}\n"
      : "+r"(pred));
  return pred;
#else
  return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t addr = smem_ptr_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_PEARL_TMA_WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
      "@!P1 bra LAB_PEARL_TMA_WAIT_%=;\n"
      "}\n"
      ::"r"(addr), "r"(parity) : "memory");
#else
  (void)bar;
  (void)parity;
#endif
}

__device__ __forceinline__ void fence_proxy_async_shared() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void prefetch_descriptor(const CUtensorMap* tmap) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(tmap));
#else
  (void)tmap;
#endif
}

__device__ __forceinline__ void load_2d(void* smem_dst, const CUtensorMap* tmap,
                                        int32_t coord_x, int32_t coord_y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t dst_addr = smem_ptr_u32(smem_dst);
  uint32_t bar_addr = smem_ptr_u32(bar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(dst_addr), "l"(tmap), "r"(coord_x), "r"(coord_y), "r"(bar_addr) : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)coord_x;
  (void)coord_y;
  (void)bar;
#endif
}

__device__ __forceinline__ void load_2d_evict_first(void* smem_dst, const CUtensorMap* tmap,
                                                    int32_t coord_x, int32_t coord_y, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t dst_addr = smem_ptr_u32(smem_dst);
  uint32_t bar_addr = smem_ptr_u32(bar);
  constexpr uint64_t kEvictFirstHint = 0x12F0000000000000ULL;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n"
      ::"r"(dst_addr), "l"(tmap), "r"(coord_x), "r"(coord_y), "r"(bar_addr), "l"(kEvictFirstHint)
      : "memory");
#else
  (void)smem_dst;
  (void)tmap;
  (void)coord_x;
  (void)coord_y;
  (void)bar;
#endif
}

__device__ __forceinline__ void cp_async_bulk_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_bulk_wait_group_read() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.wait_group.read %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void store_2d(const CUtensorMap* tmap, const void* smem_ptr,
                                         int32_t x_coord, int32_t y_coord) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t src_addr = smem_ptr_u32(smem_ptr);
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group "
      "[%0, {%2, %3}], [%1];\n"
      ::"l"(tmap), "r"(src_addr), "r"(x_coord), "r"(y_coord) : "memory");
#else
  (void)tmap;
  (void)smem_ptr;
  (void)x_coord;
  (void)y_coord;
#endif
}

__device__ __forceinline__ void store_2d_evict_first(const CUtensorMap* tmap, const void* smem_ptr,
                                                     int32_t x_coord, int32_t y_coord) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t src_addr = smem_ptr_u32(smem_ptr);
  constexpr uint64_t kEvictFirstHint = 0x12F0000000000000ULL;
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint "
      "[%0, {%2, %3}], [%1], %4;\n"
      ::"l"(tmap), "r"(src_addr), "r"(x_coord), "r"(y_coord), "l"(kEvictFirstHint) : "memory");
#else
  (void)tmap;
  (void)smem_ptr;
  (void)x_coord;
  (void)y_coord;
#endif
}

// ============================================================================
// Host-side dynamic driver entry point & thread-safe bounded LRU CUtensorMap cache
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
    // Fallback: resolve from already-loaded libcuda.so.1 without adding a hard link dependency.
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

// Runtime gate: PEARL_TMA=0 disables TMA (forces cp.async for exact A/B benchmarking);
// default is ON on Blackwell (sm_120+ / sm_121a) when cuTensorMapEncodeTiled is available.
inline bool enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_TMA")) {
      if (std::atoi(v) == 0) return false;
    }
    if (!resolve_encode_tiled_fn()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 12;
  }();
  return on;
}

struct Key2D {
  const void* ptr;
  int rows;
  int cols;
  uint32_t box_k;
  uint32_t box_rows;

  bool operator==(const Key2D& o) const {
    return ptr == o.ptr && rows == o.rows && cols == o.cols &&
           box_k == o.box_k && box_rows == o.box_rows;
  }
};

struct Key2DHash {
  size_t operator()(const Key2D& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.ptr) >> 4;
    h ^= static_cast<size_t>(k.rows) * 0x9E3779B97F4A7C15ull;
    h ^= (static_cast<size_t>(k.cols) << 17) ^ (static_cast<size_t>(k.box_k) << 3);
    h ^= static_cast<size_t>(k.box_rows) * 2654435761u;
    return h;
  }
};

// Thread-safe bounded LRU cache (2048 entries) keyed by (ptr, rows, cols, box_k, box_rows).
// Pure host-side metadata encoding -> 100% safe during CUDA Graph capture and repeated launches.
inline bool get_tmap_2d_u8_sw64(const void* ptr, int rows, int cols,
                                uint32_t box_k, uint32_t box_rows,
                                CUtensorMap& out) {
  // Enforce TMA hardware alignment & SWIZZLE_64B constraints; fall back to cp.async otherwise.
  if (ptr == nullptr || rows <= 0 || cols <= 0) return false;
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
  if (box_k != 64u || box_rows == 0u || box_rows > 256u) return false;
  if (cols < 64 || (cols & 63) != 0) return false;

  EncodeTiledFn encode_fn = resolve_encode_tiled_fn();
  if (!encode_fn) return false;

  static constexpr size_t kMaxEntries = 2048;
  using Entry = std::pair<Key2D, CUtensorMap>;
  static std::mutex mu;
  static std::list<Entry> lru;
  static std::unordered_map<Key2D, std::list<Entry>::iterator, Key2DHash> index;

  const Key2D key{ptr, rows, cols, box_k, box_rows};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it != index.end()) {
      if (it->second != lru.begin()) {
        lru.splice(lru.begin(), lru, it->second);
      }
      out = it->second->second;
      return true;
    }
  }

  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(cols)};  // bytes per row (multiple of 64 -> multiple of 16)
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
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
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
      if (it->second != lru.begin()) {
        lru.splice(lru.begin(), lru, it->second);
      }
      it->second->second = tm;
    }
  }
  out = tm;
  return true;
}

struct Key2DBf16 {
  const void* ptr;
  uint64_t rows;
  uint64_t cols;
  uint64_t stride_elems;
  uint32_t box_rows;
  uint32_t box_cols;

  bool operator==(const Key2DBf16& o) const {
    return ptr == o.ptr && rows == o.rows && cols == o.cols &&
           stride_elems == o.stride_elems && box_rows == o.box_rows && box_cols == o.box_cols;
  }
};

struct Key2DBf16Hash {
  size_t operator()(const Key2DBf16& k) const {
    size_t h = reinterpret_cast<uintptr_t>(k.ptr) >> 4;
    h ^= static_cast<size_t>(k.rows) * 0x9E3779B97F4A7C15ull;
    h ^= (static_cast<size_t>(k.cols) << 17) ^ (static_cast<size_t>(k.stride_elems) << 7);
    h ^= (static_cast<size_t>(k.box_cols) << 3) ^ (static_cast<size_t>(k.box_rows) * 2654435761u);
    return h;
  }
};

// Thread-safe bounded LRU cache (2048 entries) for 2D BF16 SWIZZLE_64B TMA descriptors (box_cols=32 -> 64 B).
// Used by TMA-store epilogues; pure host-side metadata encoding (100% CUDA-Graph-safe).
inline bool get_tmap_2d_bf16_sw64(const void* ptr, uint64_t rows, uint64_t cols,
                                  uint32_t box_rows, uint32_t box_cols,
                                  CUtensorMap& out, uint64_t row_stride_elems = 0) {
  const uint64_t stride_elems = (row_stride_elems > 0ull) ? row_stride_elems : cols;
  if (ptr == nullptr || rows == 0ull || cols == 0ull || stride_elems < cols) return false;
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
  if (box_cols != 32u || box_rows == 0u || box_rows > 256u) return false;
  const uint64_t stride_bytes = stride_elems * 2ull;
  if ((stride_bytes & 15ull) != 0ull) return false;  // global stride must be 16B aligned (stride_elems % 8 == 0)

  EncodeTiledFn encode_fn = resolve_encode_tiled_fn();
  if (!encode_fn) return false;

  static constexpr size_t kMaxEntries = 2048;
  using Entry = std::pair<Key2DBf16, CUtensorMap>;
  static std::mutex mu;
  static std::list<Entry> lru;
  static std::unordered_map<Key2DBf16, std::list<Entry>::iterator, Key2DBf16Hash> index;

  const Key2DBf16 key{ptr, rows, cols, stride_elems, box_rows, box_cols};
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = index.find(key);
    if (it != index.end()) {
      if (it->second != lru.begin()) {
        lru.splice(lru.begin(), lru, it->second);
      }
      out = it->second->second;
      return true;
    }
  }

  const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(stride_bytes)};
  const cuuint32_t bdim[2] = {static_cast<cuuint32_t>(box_cols), static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t estrides[2] = {1u, 1u};

  CUtensorMap tm{};
  CUresult rc = encode_fn(
      &tm,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2u,
      const_cast<void*>(ptr),
      gdim,
      gstride,
      bdim,
      estrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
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
      if (it->second != lru.begin()) {
        lru.splice(lru.begin(), lru, it->second);
      }
      it->second->second = tm;
    }
  }
  out = tm;
  return true;
}

}  // namespace tma
}  // namespace pearl
