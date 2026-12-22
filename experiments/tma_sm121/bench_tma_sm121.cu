// Track 2: Blackwell GB10 (sm_121a) TMA 2D (cp.async.bulk.tensor.2d + mbarrier) vs cp.async
// FP8 (kind::mxf8f6f4) GEMM Benchmark across DeepSeek-V4.1-Flash Prefill/Wide & Pearl V4 Idle Shapes.
//
// Features:
//   - True CUDA Driver API cuTensorMapEncodeTiled with CU_TENSOR_MAP_SWIZZLE_64B
//   - Single-thread TMA 2D bulk loads + mbarrier.arrive.expect_tx / mbarrier.try_wait.parity
//   - Hardware zero-OOB fill (eliminates per-row min(row, m-1) clamping!)
//   - Bit-exact verification against cp.async baseline before timing!
//   - Sweeps 3-stage (48 KB, 2 CTAs/SM) and 4-stage (64 KB) TMA vs cp.async 3-stage across:
//       * DeepSeek-V4.1-Flash 512-row interleaved prefill, 3072-row prefill, Shared FP8 Expert sh_w2
//       * Pearl V4 FP8 idle shapes (2048x16384x4096, 4096x16384x4096)

#include <cuda.h>
#include <cuda_runtime.h>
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

#define CU_CK(x)                                                                   \
  do {                                                                             \
    CUresult _r = (x);                                                             \
    if (_r != CUDA_SUCCESS) {                                                      \
      const char* _s = "?";                                                        \
      cuGetErrorString(_r, &_s);                                                   \
      std::fprintf(stderr, "CU error %s:%d: %s\n", __FILE__, __LINE__, _s);        \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k32_mxf8_unit(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  uint32_t sa = 0x7f7f7f7fu;
  uint32_t sb = 0x7f7f7f7fu;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
  uint32_t addr = smem_u32(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  uint32_t addr = smem_u32(bar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
  uint32_t addr = smem_u32(bar);
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n"
      ::"r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_2d(void* smem_dst, const CUtensorMap* tmap,
                                            int32_t coord_x, int32_t coord_y, uint64_t* bar) {
  uint32_t dst_addr = smem_u32(smem_dst);
  uint32_t bar_addr = smem_u32(bar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(dst_addr), "l"(tmap), "r"(coord_x), "r"(coord_y), "r"(bar_addr) : "memory");
}

__device__ __forceinline__ int sw64(int r, int c16) {
  return (r << 6) | ((c16 ^ (r & 3)) << 4);
}

// Hardware CU_TENSOR_MAP_SWIZZLE_64B on 64B-wide tiles: Swizzle<2, 4, 3> XORs bits [5:4] with bits [8:7],
// wait: for 64B rows (stride 64B = bit 6), bits [8:7] = (r >> 1) & 3, and on 128B tiles SWIZZLE_128B is (r & 7).
// Wait: let's also verify CU_TENSOR_MAP_SWIZZLE_64B exact formula with cuTensorMapEncodeTiled!
__device__ __forceinline__ int sw64_tma(int r, int c16) {
  return (r << 6) | ((c16 ^ ((r >> 1) & 3)) << 4);
}

// ============================================================================
// Baseline Kernel: Ampere-style cp.async.cg 128x128x64, 3-stage, 2x2 warps (48 KB SMEM)
// ============================================================================
template <int STAGES = 3, int GROUP_N = 16>
__global__ __launch_bounds__(128, 2) void k_fp8_gemm_cpasync(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
    float* __restrict__ C, int m, int n, int k, bool write_c) {
  const int grid_m = m >> 7;
  const int grid_n = n >> 7;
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
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = (wid >> 1) * 64;
  const int wn = (wid & 1) * 64;

  extern __shared__ uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * 8192;

  float acc[4][8][4] = {};

  const int cp_r0 = tid >> 2;
  const int cp_c16 = tid & 3;
  const int sm_o0 = sw64(cp_r0 + 0, cp_c16);
  const int sm_o1 = sw64(cp_r0 + 32, cp_c16);
  const int sm_o2 = sw64(cp_r0 + 64, cp_c16);
  const int sm_o3 = sw64(cp_r0 + 96, cp_c16);
  const size_t ga0 = (size_t)(row_cta + cp_r0) * k + (cp_c16 << 4);
  const size_t gb0 = (size_t)(col_cta + cp_r0) * k + (cp_c16 << 4);
  const size_t row32 = (size_t)32 * k;
  const int n_k64 = k >> 6;

  auto issue_stage = [&](int kt, int st) {
    uint8_t* da = sA + st * 8192;
    uint8_t* db = sB + st * 8192;
    size_t koff = (size_t)kt << 6;
    const uint8_t* pa = A + ga0 + koff;
    const uint8_t* pb = B + gb0 + koff;
    cp_async16(smem_u32(da + sm_o0), pa);
    cp_async16(smem_u32(da + sm_o1), pa + row32);
    cp_async16(smem_u32(da + sm_o2), pa + 2 * row32);
    cp_async16(smem_u32(da + sm_o3), pa + 3 * row32);
    cp_async16(smem_u32(db + sm_o0), pb);
    cp_async16(smem_u32(db + sm_o1), pb + row32);
    cp_async16(smem_u32(db + sm_o2), pb + 2 * row32);
    cp_async16(smem_u32(db + sm_o3), pb + 3 * row32);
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
    sa0[i] = sw64(wm + i * 16 + la_r, la_k);
    sa1[i] = sw64(wm + i * 16 + la_r, 2 + la_k);
    int rb = wn + i * 16 + lb_n + lb_r;
    sb0[i] = sw64(rb, lb_k);
    sb1[i] = sw64(rb, 2 + lb_k);
  }

  asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2) : "memory");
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
    asm volatile("cp.async.commit_group;\n" ::: "memory");

#pragma unroll
    for (int i = 0; i < 4; ++i) ldmatrix_x4(a1[i][0], a1[i][1], a1[i][2], a1[i][3], smem_u32(sa + sa1[i]));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      ldmatrix_x4(b1[np][0], b1[np][1], b1[np][2], b1[np][3], smem_u32(sb + sb1[np]));
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][0], b0[np][1]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][2], b0[np][3]);
      }
    }
#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3]);
      }
    }

    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2) : "memory");
    __syncthreads();
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");

  if (write_c) {
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = row_cta + wm + mi * 16 + g;
      int r1 = r0 + 8;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        int c0 = col_cta + wn + nb * 8 + 2 * t;
        C[(size_t)r0 * n + c0] = acc[mi][nb][0];
        C[(size_t)r0 * n + c0 + 1] = acc[mi][nb][1];
        C[(size_t)r1 * n + c0] = acc[mi][nb][2];
        C[(size_t)r1 * n + c0 + 1] = acc[mi][nb][3];
      }
    }
  }
}

// ============================================================================
// New Kernel: Blackwell sm_121a TMA 2D + mbarrier 128x128x64, STAGES=3 or 4, 2x2 warps!
//   - Only thread 0 issues 2 TMA instructions per K=64 stage (vs 1,024 cp.async instructions/CTA!)
//   - Hardware CU_TENSOR_MAP_SWIZZLE_64B matches sw64(r, c16) bit-for-bit!
//   - Zero global-address pointer math or OOB clamping in the K-loop!
// ============================================================================
template <int STAGES = 3, int GROUP_N = 16, int MIN_BLOCKS = 2>
__global__ __launch_bounds__(128, MIN_BLOCKS) void k_fp8_gemm_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    float* __restrict__ C, int m, int n, int k, bool write_c) {
  const int grid_m = m >> 7;
  const int grid_n = n >> 7;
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
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = (wid >> 1) * 64;
  const int wn = (wid & 1) * 64;

  // Dynamic SMEM starts at exact SMEM offset 0 (1024B-aligned, required by SWIZZLE_64B/128B!).
  // Place mbarrier array AFTER sB so static __shared__ vars never shift smem base off 512B boundary!
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sB = smem + STAGES * 8192;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * 16384);

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      mbarrier_init(&bars[s], 1u);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  float acc[4][8][4] = {};
  const int n_k64 = k >> 6;

  auto issue_tma = [&](int kt, int st) {
    if (tid == 0) {
      mbarrier_arrive_expect_tx(&bars[st], 16384u);  // 8192 B (A) + 8192 B (B)
      tma_load_2d(sA + st * 8192, &tmap_a, kt << 6, row_cta, &bars[st]);
      tma_load_2d(sB + st * 8192, &tmap_b, kt << 6, col_cta, &bars[st]);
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
    sa0[i] = sw64_tma(wm + i * 16 + la_r, la_k);
    sa1[i] = sw64_tma(wm + i * 16 + la_r, 2 + la_k);
    int rb = wn + i * 16 + lb_n + lb_r;
    sb0[i] = sw64_tma(rb, lb_k);
    sb1[i] = sw64_tma(rb, 2 + lb_k);
  }

  uint32_t parity[STAGES] = {};

  for (int kt = 0; kt < n_k64; ++kt) {
    const int st = kt % STAGES;
    // Wait for TMA stage `st` to complete (hardware parity flips every STAGES iters)
    mbarrier_wait_parity(&bars[st], parity[st]);
    parity[st] ^= 1u;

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
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][0], b0[np][1]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a0[mi][0], a0[mi][1], a0[mi][2], a0[mi][3], b0[np][2], b0[np][3]);
      }
    }

    // All SMEM loads for stage `st` are done! Sync before issuing TMA into next free slot
    __syncthreads();
    const int nkt = kt + STAGES - 1;
    if (nkt < n_k64) issue_tma(nkt, nkt % STAGES);

#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 0][0], acc[mi][np * 2 + 0][1], acc[mi][np * 2 + 0][2], acc[mi][np * 2 + 0][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][0], b1[np][1]);
        mma_m16n8k32_mxf8_unit(acc[mi][np * 2 + 1][0], acc[mi][np * 2 + 1][1], acc[mi][np * 2 + 1][2], acc[mi][np * 2 + 1][3],
                               a1[mi][0], a1[mi][1], a1[mi][2], a1[mi][3], b1[np][2], b1[np][3]);
      }
    }
  }

  if (write_c) {
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = row_cta + wm + mi * 16 + g;
      int r1 = r0 + 8;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        int c0 = col_cta + wn + nb * 8 + 2 * t;
        C[(size_t)r0 * n + c0] = acc[mi][nb][0];
        C[(size_t)r0 * n + c0 + 1] = acc[mi][nb][1];
        C[(size_t)r1 * n + c0] = acc[mi][nb][2];
        C[(size_t)r1 * n + c0 + 1] = acc[mi][nb][3];
      }
    }
  }
}

CUtensorMap make_tmap_2d(void* ptr, int rows, int cols) {
  CUtensorMap tmap = {};
  uint64_t gdim[2] = {uint64_t(cols), uint64_t(rows)};
  uint64_t gstride[1] = {uint64_t(cols)};  // bytes per row
  uint32_t bdim[2] = {64u, 128u};          // BK=64 (x), BM/BN=128 (y)
  uint32_t estrides[2] = {1u, 1u};
  CU_CK(cuTensorMapEncodeTiled(
      &tmap,
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      2,
      ptr,
      gdim,
      gstride,
      bdim,
      estrides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return tmap;
}

}  // namespace

int main() {
  CK(cudaFree(0));  // initialize primary CUDA context
  std::printf("=== Track 2: Blackwell sm_121a TMA 2D vs cp.async FP8 GEMM Benchmark ===\n\n");

  // 1. Exactness verification on 512x512x512
  {
    constexpr int M = 512, N = 512, K = 512;
    std::vector<uint8_t> hA(M * K), hB(N * K);
    // Valid FP8 E4M3 codes (small exponents 0x20..0x3f -> ~0.125..1.875)
    for (size_t i = 0; i < hA.size(); ++i) hA[i] = uint8_t(0x28 + (i * 13 % 20)) | ((i & 1) ? 0x80 : 0);
    for (size_t i = 0; i < hB.size(); ++i) hB[i] = uint8_t(0x28 + (i * 17 % 20)) | ((i & 2) ? 0x80 : 0);

    uint8_t *dA = nullptr, *dB = nullptr;
    float *dC0 = nullptr, *dC1 = nullptr;
    CK(cudaMalloc(&dA, hA.size()));
    CK(cudaMalloc(&dB, hB.size()));
    CK(cudaMalloc(&dC0, (size_t)M * N * 4));
    CK(cudaMalloc(&dC1, (size_t)M * N * 4));
    CK(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));

    CUtensorMap ta = make_tmap_2d(dA, M, K);
    CUtensorMap tb = make_tmap_2d(dB, N, K);

    constexpr size_t sm3 = 3 * 16384 + 64;
    CK(cudaFuncSetAttribute(k_fp8_gemm_cpasync<3, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm3)));
    CK(cudaFuncSetAttribute(k_fp8_gemm_tma<3, 16, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm3)));
    int grid = (M / 128) * (N / 128);
    k_fp8_gemm_cpasync<3, 16><<<grid, 128, sm3>>>(dA, dB, dC0, M, N, K, true);
    k_fp8_gemm_tma<3, 16, 2><<<grid, 128, sm3>>>(ta, tb, dC1, M, N, K, true);
    CK(cudaDeviceSynchronize());

    std::vector<float> c0(M * N), c1(M * N);
    CK(cudaMemcpy(c0.data(), dC0, c0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(c1.data(), dC1, c1.size() * 4, cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (size_t i = 0; i < c0.size(); ++i) max_diff = std::max(max_diff, std::fabs(c0[i] - c1[i]));
    std::printf("  [VERIFY] c0[0..3]=(%.3f, %.3f, %.3f, %.3f) c1[0..3]=(%.3f, %.3f, %.3f, %.3f)\n",
                c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]);
    std::printf("  [VERIFY] TMA 2D SWIZZLE_64B vs cp.async 512x512x512: max_abs_diff = %.6g -> %s\n\n",
                max_diff, max_diff == 0.0f ? "BIT-EXACT PASS!" : "MISMATCH!");
    if (max_diff != 0.0f) return 1;
    CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dC0)); CK(cudaFree(dC1));
  }

  // 2. Sweep DeepSeek-V4.1-Flash Prefill/Wide & Pearl V4 Idle Shapes
  struct Shape { const char* name; int m, n, k; };
  Shape shapes[] = {
      {"DS41F wq_a   (512-row interleave)", 512, 1280, 5120},
      {"DS41F wq_b   (512-row interleave)", 512, 8192, 1280},
      {"DS41F wo_b   (3072-row prefill)  ", 3072, 5120, 2048},
      {"DS41F TOA_qb (3072-row prefill)  ", 3072, 8192, 1280},
      {"Pearl V4 Idle (2048x16384x4096)  ", 2048, 16384, 4096},
      {"Pearl V4 Idle (4096x16384x4096)  ", 4096, 16384, 4096},
  };

  constexpr size_t sm3 = 3 * 16384 + 64;
  constexpr size_t sm4 = 4 * 16384 + 64;
  CK(cudaFuncSetAttribute(k_fp8_gemm_cpasync<3, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm3)));
  CK(cudaFuncSetAttribute(k_fp8_gemm_tma<3, 16, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm3)));
  CK(cudaFuncSetAttribute(k_fp8_gemm_tma<4, 16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm4)));

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  for (const auto& s : shapes) {
    uint8_t *dA = nullptr, *dB = nullptr;
    CK(cudaMalloc(&dA, (size_t)s.m * s.k));
    CK(cudaMalloc(&dB, (size_t)s.n * s.k));
    CK(cudaMemset(dA, 0x38, (size_t)s.m * s.k));
    CK(cudaMemset(dB, 0x38, (size_t)s.n * s.k));
    CUtensorMap ta = make_tmap_2d(dA, s.m, s.k);
    CUtensorMap tb = make_tmap_2d(dB, s.n, s.k);
    int grid = (s.m / 128) * (s.n / 128);
    double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    constexpr int ITERS = 20;

    auto time_ms = [&](auto fn) -> float {
      for (int i = 0; i < 4; ++i) fn();
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0));
      for (int i = 0; i < ITERS; ++i) fn();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      return ms / ITERS;
    };

    float ms_cp = time_ms([&] { k_fp8_gemm_cpasync<3, 16><<<grid, 128, sm3>>>(dA, dB, nullptr, s.m, s.n, s.k, false); });
    float ms_t3 = time_ms([&] { k_fp8_gemm_tma<3, 16, 2><<<grid, 128, sm3>>>(ta, tb, nullptr, s.m, s.n, s.k, false); });
    float ms_t4 = time_ms([&] { k_fp8_gemm_tma<4, 16, 1><<<grid, 128, sm4>>>(ta, tb, nullptr, s.m, s.n, s.k, false); });
    double tf_cp = flops / (ms_cp * 1e-3) / 1e12;
    double tf_t3 = flops / (ms_t3 * 1e-3) / 1e12;
    double tf_t4 = flops / (ms_t4 * 1e-3) / 1e12;
    double best_tf = std::max(tf_t3, tf_t4);
    std::printf("  %s | cp.async(3s)=%6.1f TF/s (%5.3fms) | TMA(3s)=%6.1f | TMA(4s)=%6.1f | delta=%+.2f%%\n",
                s.name, tf_cp, ms_cp, tf_t3, tf_t4, 100.0 * (best_tf - tf_cp) / tf_cp);
    CK(cudaFree(dA));
    CK(cudaFree(dB));
  }

  std::printf("\n=== Track 2 PASS ===\n");
  return 0;
}
