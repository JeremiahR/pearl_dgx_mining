#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace pearl {

constexpr int kRank = 32;
constexpr int kPeelCols = 2 * kRank;  // 64

// Packed MXFP8 rank-64 peel layout inside existing [rows * 128B] d_a_peel / d_b_peel buffers (zero extra VRAM!):
//   - Bytes [0, rows * 64):                      uint8_t  peel_fp8[rows][64] (E4M3: 0..31 = half 0, 32..63 = half 1)
//   - Bytes [peel_ue_offset(rows), + rows * 2):  uint16_t peel_ue[rows]      (lo = ue8m0 half 0, hi = ue8m0 half 1)
//
// Packed INT8 rank-64 peel layout inside existing [rows * 128B] d_a_peel / d_b_peel buffers (zero extra VRAM!):
//   - Bytes [0, rows * 64):                      int8_t   peel_i8[rows][64]  (0..31 = half 0, 32..63 = half 1)
//   - Bytes [peel_i8_scale_offset(rows), + rows * 8): float2 peel_sc[rows]   (.x = max_abs0/127, .y = max_abs1/127)
// Post-lottery ONLY (0 consensus / 0 Plonky2 ZK impact): 2x less peel DRAM/SMEM + 4x fewer peel TC cycles vs BF16,
// with 7-bit mantissa + exact FP32 per-half scale (rel_L2 ~ 0.0008, ~10x more accurate than MXFP8 peel!).
constexpr int kPeelModeBf16 = 0;
constexpr int kPeelModeMxfp8 = 1;
constexpr int kPeelModeInt8 = 2;

__host__ __device__ inline size_t peel_ue_offset(int rows) {
  return (((size_t)rows * 64ull) + 255ull) & ~size_t(255);
}

__host__ __device__ inline size_t peel_i8_scale_offset(int rows) {
  return (((size_t)rows * 64ull) + 255ull) & ~size_t(255);
}

inline bool mxfp8_peel_env_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_MXFP8_PEEL")) {
      return std::atoi(v) != 0;
    }
    return false;
  }();
  return on;
}

// 0 = off (BF16 peel, default), 1 = K<=1280 (cat4 TOA wq_b), 2 = all prefill-only layers
inline int int8_peel_env_mode() {
  static const int mode = []() -> int {
    if (const char* v = std::getenv("PEARL_INT8_PEEL")) {
      int m = std::atoi(v);
      return (m <= 0) ? 0 : (m >= 2 ? 2 : 1);
    }
    return 0;
  }();
  return mode;
}

inline int resolve_peel_mode(int mode, int k = 0) {
  if (mode >= 0) return mode;
  const int i8m = int8_peel_env_mode();
  if (i8m >= 2 || (i8m == 1 && k > 0 && k <= 1280)) return kPeelModeInt8;
  return mxfp8_peel_env_enabled() ? kPeelModeMxfp8 : kPeelModeBf16;
}

inline bool resolve_mxfp8_peel(int mode) {
  return resolve_peel_mode(mode) == kPeelModeMxfp8;
}
constexpr int kBlockScaleGroup = 8;
constexpr int kChunkLen128 = 128;
constexpr int kChunkLen256 = 256;
constexpr int kChunkLen512 = 512;
constexpr int kChunkLen1024 = 1024;
constexpr uint8_t kHashId128 = 0;
constexpr uint8_t kHashId256 = 1;
constexpr uint8_t kHashId512 = 2;
constexpr uint8_t kHashId1024 = 3;
constexpr int kLTileRows = 4;
constexpr int kLTileCols = 128;
constexpr uint32_t kHitMagic0 = 0x49473031u;  // "IG01"
constexpr uint32_t kHitMagic1 = 0x48495453u;  // "HITS"

__host__ __device__ inline int leaf_bytes_from_hash_id(uint8_t hash_id) {
  switch (hash_id) {
    case kHashId128: return kChunkLen128;
    case kHashId256: return kChunkLen256;
    case kHashId512: return kChunkLen512;
    default:         return kChunkLen1024;
  }
}

// Env toggle for v0.10.0 low-M finer leaf sizing (default ON = 1):
// uses 256B leaves up to 256 KiB (e.g. M=128 K=1280/2048) and 512B up to 640 KiB (M=128 K=5120)
// so small-M prefill saturates all 48 SMs (32-64 CTAs) with shorter serial BLAKE3 chains.
inline bool lowm_fine_leaf_env_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_LOWM_FINE_LEAF")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

// Env toggle for V4 idle zero-materialization A-codes (default ON = 1):
// eliminates 16 MB DRAM write + 16 MB DRAM read per idle iteration by regenerating
// exact bit-identical seed-generated int8 codes in registers inside idle NoisyQuant.
inline bool nowrite_idle_a_env_enabled() {
  static const bool on = []() -> bool {
    if (const char* v = std::getenv("PEARL_NOWRITE_IDLE_A")) {
      return std::atoi(v) != 0;
    }
    return true;
  }();
  return on;
}

// Adaptive Cert-V4 A-tree leaf size selection (matches upstream vllm-miner _LEAF_PLANS):
// smaller leaves unlock full warp/CTA occupancy and cut serial BLAKE3 chain depth by 2-4x on decode & small prefill.
inline uint8_t select_a_hash_id(int m, int k, bool is_decode = false) {
  const size_t bytes = size_t(m) * size_t(k);
  if (is_decode) {
    if (bytes <= 8192)  return kHashId128;   // e.g. wq_b M=4 (5 KB), wo_b M=4 (8 KB)
    if (bytes <= 16384) return kHashId256;   // e.g. wq_b M=8 (10 KB), wo_b M=8 (16 KB)
    if (bytes <= 32768) return kHashId512;   // e.g. wq_b M=12/16, wo_b M=12/16
    return kHashId1024;
  }
  if (bytes <= 65536) return kHashId128;
  if (lowm_fine_leaf_env_enabled()) {
    if (bytes <= 262144) return kHashId256;  // M=128 K=1280 (160 KB) & K=2048 (256 KB) -> 32-64 CTAs
    if (bytes <= 655360) return kHashId512;  // M=128 K=5120 (640 KB) & M=256 K=1280/2048 -> 32-64 CTAs
    return kHashId1024;
  }
  if (bytes <= 131072) return kHashId256;
  if (bytes <= 524288) return kHashId512;
  return kHashId1024;
}

// Device-resident A-side keys computed on GPU without host round-trip.
struct DeviceAKeys {
  uint32_t ha[8];           // BLAKE3(root_codes || root_scales; key_A)
  uint32_t seed_a[8];       // H_"seed-A"(HA || seed_B || key_A || pA)
  uint32_t noise_key_a[8];  // Subkey("noise-line", seed_A)
  uint32_t jackpot_key[8];  // Subkey("jackpot", seed_A)
  uint32_t hash_id_a;       // Cert-V4 HashId used for A-tree Merkle (0=128B, 1=256B, 2=512B, 3=1024B)
  uint32_t pad_meta[3];
};

// First-winner hit record written by the GEMM kernel into pinned/device memory.
struct alignas(64) HitRecord {
  uint32_t found;          // 0 = none, 1 = winning tile recorded (written with st.release.sys.global.u32)
  uint32_t lock;           // legacy fallback claim lock (prefer dedicated device d_hit_lock)
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t tile_row;       // lottery tile row index (row_start = tile_row * 4)
  uint32_t tile_col;       // lottery tile col index (col_start = tile_col * 128)
  uint32_t ltile_rows;     // 4
  uint32_t ltile_cols;     // 128
  uint32_t nonce_id;       // caller's iteration/nonce counter
  uint32_t layer_id;       // layer tag (0xFFFFFFFF for idle)
  uint32_t hash_id_a;      // A-tree HashId (0..3) stamped by GEMM from d_a_keys->hash_id_a
  uint32_t magic[2];       // kHitMagic0, kHitMagic1 integrity sentinel
  uint32_t pad1[2];
  uint32_t jackpot[8];     // 256-bit winning jackpot digest (LE words)
  uint32_t hash_a[8];      // HA at time of hit
  uint32_t hash_b[8];      // HB at time of hit
  uint32_t bound[8];       // active share bound at time of hit (job-rotation stamp)
  uint32_t jackpot_key[8]; // active jackpot_key at time of hit (job-rotation stamp)
  uint32_t seed_b[8];      // active layer seed_b at time of hit (ancestor-rotation stamp)
};

// GPU-updated decode mining counters (pinned mapped memory, safe inside captured CUDA graphs).
// mine_disabled == 0 means decode PoUW mining is active (default after memset(0));
// mine_disabled != 0 dynamically bypasses BLAKE3 Merkle/noise/lottery/hit/stats inside captured
// CUDA graphs while still computing exact BF16 output Y!
struct alignas(64) DecodeStats {
  uint64_t calls;
  uint64_t total_flops;  // exact FLOPs accumulated on GPU (divide by 1e12 for TFLOPs)
  uint32_t nonce;
  uint32_t mine_disabled;
};

// Precomputed per-ancestor B-side state (cached for up to 4 blocks!).
struct PreparedB {
  int n = 0;
  int k = 0;
  uint8_t ancestor_header[108] = {};
  uint32_t key_b[8] = {};
  uint32_t hb[8] = {};
  uint32_t seed_b[8] = {};
  uint32_t noise_key_b[8] = {};

  // Host copies (needed ONLY if a winning tile hits to build PlainProofV4)
  int8_t* h_b_codes = nullptr;     // n * k
  uint16_t* h_b_scales = nullptr;  // n * (k / 8)

  // Device buffers
  int8_t* d_b_codes = nullptr;      // n * k
  uint16_t* d_b_scales = nullptr;   // n * (k / 8)
  uint8_t* d_b_prime = nullptr;     // n * k (FP8 E4M3)
  uint8_t* d_f_a = nullptr;         // k * 32 (FP8 E4M3, row-major)
  uint8_t* d_f_b = nullptr;         // k * 32 (FP8 E4M3, row-major)
  uint8_t* d_e_b = nullptr;         // n * 32 (FP8 E4M3, row-major)
  float* d_inv_alpha_b = nullptr;   // n (only needed for inference)
  __nv_bfloat16* d_b_peel = nullptr;  // n * 64 (only needed for inference)
  bool with_peel = false;
};

// Launch helpers in pearl_ops.cu:

// 1. Generate valid JackpotPolicy-passing idle A codes (centered triangular int8 in [-127, 127])
//    with constant unit BF16 scales (0x3f80) and fused exact per-row (sumsq, amax).
void launch_fill_idle_a(int8_t* d_a_codes, float* d_sumsq, float* d_amax,
                        int m, int k, uint64_t seed, cudaStream_t st);

// 1b. Fused idle A fill + exact per-row (sumsq, amax) + 1024-byte keyed BLAKE3 Merkle root
//     (zero DRAM read-back for leaf hashing; falls back cleanly if k is not a supported multiple of 1024).
void launch_fill_idle_a_merkle(int8_t* d_a_codes, float* d_sumsq, float* d_amax,
                               int m, int k, uint64_t seed,
                               const uint32_t* d_key8, uint32_t* d_scratch_u32,
                               uint32_t* d_root8, cudaStream_t st,
                               int32_t* d_merkle_cnt = nullptr);

// 2. Fill constant BF16 unit scales (0x3f80) of length count.
void launch_fill_unit_scales(uint16_t* d_scales, size_t count, cudaStream_t st);

// 3. Pre-quantize BF16 matrix (rows x k) into int8 codes + per-8-element BF16 scales + exact (sumsq, amax).
void launch_prequant_bf16(const __nv_bfloat16* d_in, int8_t* d_codes, uint16_t* d_scales,
                          float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st);

// 4. Pre-quantize Mia L1 tiled FP8 matrix + ue8m0 [N/32][K/32] scales into Pearl int8 + BF16 scales + exact stats.
void launch_prequant_mia_l1_fp8(const uint8_t* d_l1_fp8, const uint8_t* d_ue8m0_scales,
                                int8_t* d_codes, uint16_t* d_scales,
                                float* d_sumsq, float* d_amax, int n, int k, cudaStream_t st);

// 4a. Pre-quantize two vertically-concatenated Mia L1 tiled FP8 matrices ([n_split, k] and [n - n_split, k])
//     into a single logical [n, k] Pearl int8 + BF16 scales buffer with ZERO extra weight copy!
//     Requires n_split > 0, n_split < n, n_split % 32 == 0, (n - n_split) % 32 == 0, k % 64 == 0.
void launch_prequant_mia_l1_fp8_cat2(const uint8_t* d_l1_fp8_0, const uint8_t* d_ue8m0_0,
                                     const uint8_t* d_l1_fp8_1, const uint8_t* d_ue8m0_1,
                                     int n_split,
                                     int8_t* d_codes, uint16_t* d_scales,
                                     float* d_sumsq, float* d_amax, int n, int k, cudaStream_t st);

// 4a-k. Pre-quantize `k_slices` horizontally-concatenated Mia L1 tiled FP8 matrices (each [n, k_slice] stored
//       contiguously back-to-back in d_l1_fp8 and [n/32, k_slice/32] in d_ue8m0) into a single logical
//       [n, k_slices * k_slice] Pearl int8 + BF16 scales buffer with ZERO extra weight copy!
//       Used for wo_b cat3_K (5120x6144) and cat4_K (5120x8192). Requires k_slice % 64 == 0, k == k_slices * k_slice.
void launch_prequant_mia_l1_fp8_catk(const uint8_t* d_l1_fp8_base, const uint8_t* d_ue8m0_base,
                                     int k_slice, int k_slices,
                                     int8_t* d_codes, uint16_t* d_scales,
                                     float* d_sumsq, float* d_amax, int n, int k, cudaStream_t st);

// 4b. Pre-quantize row-major FP8 E4M3 activations [M][K] + row-major ue8m0 [M][K/32] scales into Pearl int8 + BF16 scales.
//     If slice_stride_rows > 0, reads k/2048 horizontal 2048-col slices spaced by slice_stride_rows rows each!
void launch_prequant_row_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                             int8_t* d_codes, uint16_t* d_scales,
                             float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st,
                             size_t slice_stride_rows = 0);

// 4c. Fused SwiGLU + BF16 round + per-32 act_quant (bit-exact with ds41f kEpiSwiglu):
//     Reads d_w13_bf16 [m][2 * n_inter] (cols [0, n_inter) = gate w1*x, cols [n_inter, 2*n_inter) = up w3*x),
//     writes d_hq [m][n_inter] E4M3 and d_hs [m][n_inter/32] UE8M0. Requires n_inter % 32 == 0.
void launch_swiglu_act_quant_bf16_to_fp8(const __nv_bfloat16* d_w13_bf16,
                                         uint8_t* d_hq, uint8_t* d_hs,
                                         int m, int n_inter, cudaStream_t st);

// 5. Compute exact per-row (sumsq, amax) from existing (int8 codes, uint16_t bf16 scales).
void launch_exact_stats(const int8_t* d_codes, const uint16_t* d_scales,
                        float* d_sumsq, float* d_amax, int rows, int k, cudaStream_t st);

// 6. GPU keyed BLAKE3 Merkle root (1024-byte leaves, bit-exact with pearl-blake3::MerkleTree).
//    scratch needs at least 2 * ceil(num_bytes / 1024) * 32 bytes.
void launch_merkle_root_1024(const void* d_data, size_t num_bytes, const uint32_t* d_key8,
                             uint32_t* d_scratch_u32, uint32_t* d_root8, cudaStream_t st);

// 6a. Reduce already-computed leaf CVs in d_scratch_u32[0..num_leaves*8) to d_root8.
void launch_merkle_reduce_leaves(uint32_t* d_scratch_u32, size_t num_leaves, const uint32_t* d_key8,
                                 uint32_t* d_root8, cudaStream_t st);

// 6b. Fused dual-root GPU keyed BLAKE3 Merkle (hashes codes + scales leaves in 1 grid and finishes both roots in 1 grid).
//     scratch needs at least 2 * (ceil(bytes_a / 1024) + ceil(bytes_b / 1024)) * 32 bytes.
//     If d_a_keys_out != nullptr, fuses finalize_a_keys directly into the final 1-CTA finish kernel!
void launch_merkle_roots_pair_1024(const void* d_data_a, size_t bytes_a,
                                   const void* d_data_b, size_t bytes_b,
                                   const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                   uint32_t* d_root_a8, uint32_t* d_root_b8, cudaStream_t st,
                                   const uint32_t* d_seed_b8 = nullptr, uint32_t m_rows = 0,
                                   uint8_t hash_id_a = kHashId1024, uint32_t h = 4,
                                   DeviceAKeys* d_a_keys_out = nullptr);

// 6c. Fused row-FP8 prequant + dual 1024-byte Blake3 Merkle roots (ZERO DRAM round-trip for leaf hashing!).
//     Covers all rows > 0 for k in {1280, 2048, 5120} via partial last-CTA handling.
//     If d_a_keys_out != nullptr, fuses finalize_a_keys directly into the final 1-CTA finish kernel!
void launch_prequant_row_fp8_merkle(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                                    int8_t* d_codes, uint16_t* d_scales,
                                    float* d_sumsq, float* d_amax,
                                    const uint32_t* d_key8, uint32_t* d_scratch_u32,
                                    uint32_t* d_root_codes8, uint32_t* d_root_scales8,
                                    int rows, int k, cudaStream_t st,
                                    const uint32_t* d_seed_b8 = nullptr,
                                    uint8_t hash_id_a = kHashId1024, uint32_t h = 4,
                                    DeviceAKeys* d_a_keys_out = nullptr,
                                    int32_t* d_merkle_cnt = nullptr,
                                    bool write_codes = true,
                                    size_t slice_stride_rows = 0);

// 6d. Fused decode A-prep: prequant_row_fp8 + dual Merkle + finalize_a_keys + noisy_quant_a.
//     Supports m <= 16 (m % 4 == 0) and (m * k) <= 32768 (covers all decode wq_b/wo_b M=4..16 and wq_a M=4).
//     100% CUDA-graph-capturable (zero host syncs, zero host copies, fixed device pointers, Blackwell PDL).
//     If f_b_tiled_t == true, d_f_b is in [k/64][32][64] tiled-transposed layout (zero-gather peel).
//     If d_scratch_u32 != nullptr (>= 1024 uint32s / 4 KB), enables 2-kernel PDL multi-CTA split-K mode
//     (controlled via PEARL_DEC_PREP_MODE=0|1; auto-enabled for large K/M when scratch is provided).
void launch_decode_prep_a_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                              int8_t* d_codes, uint16_t* d_scales,
                              const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                              const uint8_t* d_f_a, const uint8_t* d_f_b,
                              DeviceAKeys* d_a_keys_out,
                              uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                              int m, int k, cudaStream_t st,
                              bool f_b_tiled_t = false,
                              uint32_t* d_scratch_u32 = nullptr,
                              const DecodeStats* d_dec_stats = nullptr,
                              uint8_t hash_id_a = kHashId1024);

// 6e. Fused RMSNorm + decode A-prep directly from BF16 input & norm weight (eliminates
//     separate dsk::rmsnorm launch and o/oq/os DRAM round-trip on wq_b decode projections).
void launch_decode_prep_a_rmsnorm(const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
                                  int8_t* d_codes, uint16_t* d_scales,
                                  const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                                  const uint8_t* d_f_a, const uint8_t* d_f_b,
                                  DeviceAKeys* d_a_keys_out,
                                  uint8_t* d_prime_out, float* d_inv_alpha_out, __nv_bfloat16* d_peel_out,
                                  int m, int k, cudaStream_t st,
                                  bool f_b_tiled_t = false,
                                  uint32_t* d_scratch_u32 = nullptr,
                                  const DecodeStats* d_dec_stats = nullptr,
                                  uint8_t hash_id_a = kHashId1024);

// 7. Derive HA, seed_A, noise_key_A, jackpot_key on GPU (1-thread kernel, zero host sync).
void launch_finalize_a_keys(const uint32_t* d_root_codes8, const uint32_t* d_root_scales8,
                            const uint32_t* d_key_a8, const uint32_t* d_seed_b8,
                            uint32_t m, uint8_t hash_id_a, uint32_t h,
                            DeviceAKeys* d_out, cudaStream_t st);

// 7b. Derive HB, seed_B, noise_key_B on GPU (1-thread kernel, eliminates mid-B-prep host sync).
void launch_finalize_b_keys(const uint32_t* d_root_codes8, const uint32_t* d_root_scales8,
                            const uint32_t* d_key_b8, uint32_t k, uint32_t r, uint32_t n,
                            uint8_t hash_id_b, uint32_t w,
                            uint32_t* d_hb8, uint32_t* d_seed_b8, uint32_t* d_noise_key_b8,
                            cudaStream_t st);

// 7c. GPU-side atomic HitSignal reset (replaces host lock clear; eliminates Grace ARM64 memory-order race).
void launch_reset_hit_signal(HitRecord* d_hit, uint32_t* d_hit_lock, cudaStream_t st);

// 7d. Algebraic 32x32 Gram factor G = F_B @ F_A^T (FP32) for fast Tensor-Core B-side noisy_quant peel.
void launch_gram_factor_32x32(const uint8_t* d_f_b, const uint8_t* d_f_a,
                              float* d_gram_out, int k, cudaStream_t st);

// 8. Generate noise lines (num_lines x 32 FP8 E4M3, row-major) on GPU.
//    If d_out_tiled_t != nullptr (and num_lines % 64 == 0), also writes [num_lines/64][32][64] tiled-transposed layout.
void launch_generate_noise_lines(const uint32_t* d_noise_key8, uint8_t side, uint8_t factor,
                                 uint8_t* d_out, int num_lines, cudaStream_t st,
                                 uint8_t* d_out_tiled_t = nullptr);

// 9. Bit-exact Pearl V4 noisy quantization:
//    Generates E (side, factor=0) on-the-fly, computes E @ F^T using Blackwell m16n8k32 FP8 MMA,
//    mixes alpha*X + beta*(E@F), quantizes to FP8 E4M3 with Blackwell strip rewrite.
//    If d_peel_out != nullptr:
//      - for side == 0 (A): writes A_peel = [beta_A * E_A, A' @ F_B] (m x 64 bf16)
//      - for side == 1 (B): writes B_peel = [(beta_B * E_B@F_B - B') @ F_A, -beta_B * E_B] (n x 64 bf16)
//    If f_other_tiled_t == true (for side == 0), d_f_other is in [k/64][32][64] tiled-transposed layout.
void launch_noisy_quant(const int8_t* d_codes, const uint16_t* d_scales,
                        const float* d_sumsq, const float* d_amax,
                        const uint32_t* d_noise_key8, uint8_t side,
                        const uint8_t* d_f_self,   // k x 32 FP8 E4M3
                        const uint8_t* d_f_other,  // k x 32 or [k/64][32][64] FP8 E4M3 (nullable if !d_peel_out)
                        uint8_t* d_prime_out,      // rows x k FP8 E4M3
                        uint8_t* d_e_out,          // rows x 32 FP8 E4M3 (nullable)
                        float* d_inv_alpha_out,    // rows (nullable)
                        __nv_bfloat16* d_peel_out, // rows x 64 bf16 (nullable)
                        int rows, int k, cudaStream_t st,
                        bool f_other_tiled_t = false,
                        float* d_splitk_partials = nullptr,
                        uint32_t* d_splitk_cnt = nullptr,
                        const float* d_gram_g32 = nullptr,
                        int peel_mode = -1);  // -1=env, 0=BF16, 1=MXFP8, 2=INT8

// 9a. Convert an existing [rows, 64] BF16 peel buffer into packed MXFP8 peel ([rows, 64] E4M3 + [rows] uint16 ue8m0)
//     in a destination buffer (may alias src only via out-of-place scratch; use out-of-place or in-kernel emission).
void launch_quantize_peel_mxfp8(const __nv_bfloat16* d_peel_bf16, void* d_peel_mxfp8_out,
                                int rows, cudaStream_t st);

// 9a-i8. Convert an existing [rows, 64] BF16 peel buffer into packed INT8 peel ([rows, 64] int8 + [rows] float2 scale).
void launch_quantize_peel_int8(const __nv_bfloat16* d_peel_bf16, void* d_peel_i8_out,
                               int rows, cudaStream_t st);

// 9b. Zero-materialization NoisyQuant for A-side (side == 0) directly from L2-hot row-FP8 activations!
//     Reads d_row_fp8 (with streaming .cs evict_first hint) + d_ue8m0_row, recomputes block-16 prequant
//     codes/scales in registers (zero DRAM materialization of d_codes/d_scales), mixes alpha*X + beta*(E@F),
//     and writes d_prime_out with L2-allocating stores so infer_gemm hits L2 on A'.
//     If slice_stride_rows > 0, reads k/2048 horizontal 2048-col slices spaced by slice_stride_rows rows each!
void launch_noisy_quant_from_fp8(const uint8_t* d_row_fp8, const uint8_t* d_ue8m0_row,
                                 const float* d_sumsq, const float* d_amax,
                                 const uint32_t* d_noise_key8,
                                 const uint8_t* d_f_self,   // k x 32 FP8 E4M3
                                 const uint8_t* d_f_other,  // k x 32 or [k/64][32][64] FP8 E4M3 (nullable if !d_peel_out)
                                 uint8_t* d_prime_out,      // rows x k FP8 E4M3
                                 uint8_t* d_e_out,          // rows x 32 FP8 E4M3 (nullable)
                                 float* d_inv_alpha_out,    // rows (nullable)
                                 __nv_bfloat16* d_peel_out, // rows x 64 bf16 (nullable)
                                 int rows, int k, cudaStream_t st,
                                 bool f_other_tiled_t = false,
                                 float* d_splitk_partials = nullptr,
                                 uint32_t* d_splitk_cnt = nullptr,
                                 int peel_mode = -1,  // -1=env, 0=BF16, 1=MXFP8, 2=INT8
                                 size_t slice_stride_rows = 0);

// 9c. Zero-materialization V4 idle NoisyQuant (side == 0, unit scales, no peel):
//     Regenerates exact bit-identical centered triangular int8 codes in registers from `seed`
//     (matching launch_fill_idle_a / launch_fill_idle_a_merkle with d_a_codes == nullptr),
//     eliminating 16 MB DRAM write + 16 MB DRAM read per idle iteration (~128 us/iter).
void launch_noisy_quant_idle_from_seed(uint64_t seed,
                                       const float* d_sumsq, const float* d_amax,
                                       const uint32_t* d_noise_key8,
                                       const uint8_t* d_f_self,  // k x 32 FP8 E4M3
                                       uint8_t* d_prime_out,     // rows x k FP8 E4M3
                                       int rows, int k, cudaStream_t st,
                                       uint8_t* d_e_out = nullptr,
                                       float* d_inv_alpha_out = nullptr);

// 10. High-throughput SM121 FP8 Mining GEMM (idle mode — NO peel, NO output store!).
//     Computes A' @ B'^T with Blackwell unit-scale kind::mxf8f6f4 (2x FP8 Tensor Core rate),
//     folds 4x128 lottery tiles in registers, runs keyed BLAKE3 under d_a_keys->jackpot_key,
//     and atomically records the first winning tile <= d_bound8 into d_hit.
//     If d_snapshot_a_codes != nullptr, also copies A's codes into snapshot buffer on hit.
void launch_mine_gemm_sm121_variant(int variant, const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                                    int m, int n, int k,
                                    const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                                    const uint32_t* d_bound8,
                                    uint32_t nonce_id, uint32_t layer_id,
                                    HitRecord* d_hit,
                                    int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                                    cudaStream_t st,
                                    uint32_t* d_hit_lock = nullptr);

void launch_mine_gemm_sm121(const uint8_t* d_a_prime, const uint8_t* d_b_prime,
                            int m, int n, int k,
                            const DeviceAKeys* d_a_keys, const uint32_t* d_hash_b8,
                            const uint32_t* d_bound8,
                            uint32_t nonce_id, uint32_t layer_id,
                            HitRecord* d_hit,
                            int8_t* d_snapshot_a_codes, const int8_t* d_a_codes_src,
                            cudaStream_t st,
                            uint32_t* d_hit_lock = nullptr);

// 11. Inference-fused SM121 FP8 NoisyGEMM (computes lottery + BF16 peel + unscale -> BF16 D!).
//     D[m, n] = bf16((A' @ B'^T + A_peel @ B_peel^T) * inv_alpha_a[m] * inv_alpha_b[n])
//     If d_sum3_part != nullptr, fuses + part[0] + part[1] + part[2] (with stride sum3_slot bf16 elems) into D_out!
//     If d_out_1 != nullptr && split_n > 0 (split_n % 128 == 0), routes cols [0, split_n) -> d_out (stride split_n)
//     and cols [split_n, n) -> d_out_1 (stride n - split_n) at CTA granularity with zero warp divergence.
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
                             const __nv_bfloat16* d_sum3_part = nullptr,
                             size_t sum3_slot = 0,
                             DecodeStats* d_dec_stats = nullptr,
                             __nv_bfloat16* d_out_1 = nullptr,
                             int split_n = 0,
                             uint32_t* d_hit_lock = nullptr,
                             const uint32_t* d_seed_b8 = nullptr,
                             int peel_mode = -1,
                             int ws_n256_mode = -1,     // -1=env, 0=off, 1=force on
                             int sum_parts = 3,         // 1=sum2 (d_sum3_part[0] only), 3=sum4 (d_sum3_part[0..2])
                             uint32_t a_slice_stride_rows = 0);  // >0 for strided raw-FP8 catK hit snapshotting

// 11b. Fused 4-output Inference SM121 FP8 NoisyGEMM (e.g. cat4 TOA wq_b 32768x1280 with split_stride=8192).
//      Routes cols [s * split_stride, (s + 1) * split_stride) -> d_out_s [m, out_ld_per_slice] CTA-uniformly
//      with zero warp divergence and streaming STG.E.128.CS epilogue when PEARL_EPILOGUE_CS=1.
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
                                    DecodeStats* d_dec_stats = nullptr,
                                    uint32_t* d_hit_lock = nullptr,
                                    const uint32_t* d_seed_b8 = nullptr,
                                    int peel_mode = -1,
                                    int ws_n256_mode = -1);  // -1=env, 0=off, 1=force on

// 12. Dedicated small-M (m = 4, 8, 12, 16) SM121 Decode Mining GEMM (BM=16, BN=128, BK=64, 1x4 warps).
//     Saturates GB10 SMs & DRAM bandwidth with zero wasted M-tiles, exact 4x128 lottery, BF16 peel, CUDA-graph-safe!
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
                              uint32_t* d_hit_lock = nullptr,
                              const uint32_t* d_seed_b8 = nullptr);

// Warm one-time cudaFuncSetAttribute calls at startup so CUDA graph capture never touches them.
void warm_ops_smem_attributes();
void warm_gemm_smem_attributes();

}  // namespace pearl
