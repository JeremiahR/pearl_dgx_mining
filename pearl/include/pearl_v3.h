#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace pearl {

// V3 (cert_version == 3, INT7 + SeedDerivation::Salted) SM121 GPU mining structures & kernels.
// Thread-owned tile pattern for m16n8k32 INT8 MMA (2x2 warp layout, 64x64 per warp, 2 CTAs/SM):
//   rows_pattern: {0, 8, 16, 24, 32, 40, 48, 56}                          (h = 8, period = 64)
//   cols_pattern: {0,1, 8,9, 16,17, 24,25, 32,33, 40,41, 48,49, 56,57}    (w = 16, period = 64)
//   noise_rank  : 128 (PENALTY_BASE_RANK -> zero rank penalty!)
//   h * w       : 128 elements per thread -> ZERO warp shuffle, ZERO SMEM jackpot, 85+ T-MAC/s!

static constexpr uint32_t kV3TileH = 8;
static constexpr uint32_t kV3TileW = 16;
static constexpr uint16_t kV3NoiseRank = 128;

static constexpr uint32_t kV3RowPattern[8] = {0, 8, 16, 24, 32, 40, 48, 56};
static constexpr uint32_t kV3ColPattern[16] = {
    0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57,
};

struct V3HitRecord {
  uint32_t found;
  uint32_t row_base;   // multiple of 64 + g (0..7) -> rows = row_base + {0,8,...,56}
  uint32_t col_base;   // multiple of 64 + 2*t (t=0..3) -> cols = col_base + {0,1,8,9,...}
  uint32_t pad;
  uint32_t hash[8];
};

// Fill int8 matrix [rows, k] with fast SWAR GPU PRNG values in [-64, 63] (16 bytes/thread).
void launch_v3_fill_i8(int8_t* dst, int rows, int k, uint64_t seed, cudaStream_t stream);

// Fused fill_i8 + 1024-byte keyed BLAKE3 Merkle root (zero DRAM read-back for leaf hashing!).
// Falls back cleanly to unfused fill + Merkle if (rows * k) is not a multiple of 1024.
void launch_v3_fill_i8_merkle(int8_t* dst, int rows, int k, uint64_t seed,
                              const uint32_t* d_key8, uint32_t* d_scratch_u32,
                              uint32_t* d_root8, cudaStream_t stream);

// Derive a_noise_seed on device directly from raw_hash_a (zero host sync!).
void launch_v3_derive_a_seed(const uint32_t* d_raw_hash_a, const uint32_t* d_b_noise_seed,
                             uint32_t m, uint32_t cert_version, uint32_t* d_a_noise_seed,
                             cudaStream_t stream);

// Generate V3 sparse permutation table perm[k] and add V3 noise (SMEM-cached perm, 4 rows/CTA).
void launch_v3_noise_add(const int8_t* src, int8_t* dst, uint16_t* d_perm_scratch,
                         const uint32_t* d_noise_seed, int rows, int k, bool is_a,
                         cudaStream_t stream);

// Ultra-fast SM121 INT8 Tensor Core V3 mining kernel:
// 128x128x64, STAGES=3 (48KB SMEM), 2x2 warps (64x64/warp), 2 CTAs/SM, 2D L2 CTA swizzle, zero-shuffle jackpot!
void launch_v3_mine_sm121(const int8_t* a_noised, const int8_t* b_noised,
                          const uint32_t* d_a_noise_seed, const uint32_t* d_bound_le,
                          V3HitRecord* d_hit, int m, int n, int k, cudaStream_t stream);

}  // namespace pearl
