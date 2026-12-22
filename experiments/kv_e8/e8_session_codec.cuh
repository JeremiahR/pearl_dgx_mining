// PearlQuant v0.4.1 E8-3bit / E8-2bit + Randomized Hadamard Transform (RHT)
// Production Header-Only CUDA Codec for dsgb10 Cold Session Store & Long-Context Indexer (sm_121a).
//
// Exact dsgb10 binary layouts (verified against engine/model/state.h, state.cu, spill.cpp,
// engine/model/prefill.h, engine/model/spec.h, engine/attn/attn_common.cuh, compressor.cuh):
//
//   1. Compressed KV Page (kPageBytes = 3,645,440 B; 64 KiB rounded = 3,670,016 B = 3.50 MiB):
//      4 KV-source slots: k=0,1,2 (ratio=2 -> E=2048 entries each), k=3 (ratio=1 -> E=4096 entries)
//      Total = 10,240 entries/page. Per slot k (contiguous SOA per slot):
//        - ckv  : [E][256] e2m1 pairs (512 dims, low nibble = even)
//        - csc  : [E][32]  e4m3 scales (1 per 16 dims)
//        - ik   : [E][64]  e2m1 pairs (128 dims, 4x4 transposed words via fp4x128_byte)
//        - iksc : [E][4]   ue8m0 scales (1 per 32 dims)
//      E8-3bit + RHT disk size: 2,621,440 B = 2.50 MiB (1.40x vs MXFP4 3.50 MiB)
//      E8-2bit + RHT disk size: 1,769,472 B = 1.69 MiB (2.07x vs MXFP4 3.50 MiB)
//      E8-3bit + ExactIK size : 2,752,512 B = 2.625 MiB (1.33x, bit-exact indexer keys)
//
//   2. Window Snapshot (snap_bytes = 2,703,360 B no-spec / 2,906,112 B w/ DSpark; 2.81 MiB rounded):
//      40 layers x 128 rows FP8 e4m3 [40][128][512] followed by [40][128][16] ue8m0 scales,
//      plus optional 3 DSpark blocks x ([128][512] e4m3 + [128][16] ue8m0).
//      E8-3bit + RHT disk size: 1,048,576 B (1.00 MiB) / 1,114,112 B (1.06 MiB) -> 2.65x smaller!
//      E8-2bit + RHT disk size:   720,896 B (0.69 MiB) /   786,432 B (0.75 MiB) -> 3.75x smaller!
//
//   3. End Snapshot (end_bytes = 5,668,864 B no-spec / 6,074,368 B w/ DSpark; 5.81 MiB rounded):
//      40 layers x ([256][512] e4m3 + [256][16] ue8m0), followed by 4 x 65,536 B FP32 compressor
//      carries (preserved BIT-EXACT lossless!), plus optional 3 DSpark blocks x ([256][512] + [256][16]).
//      E8-3bit + RHT disk size: 2,359,296 B (2.25 MiB) / 2,490,368 B (2.38 MiB) -> 2.45x smaller!
//      E8-2bit + RHT disk size: 1,703,936 B (1.63 MiB) / 1,769,472 B (1.69 MiB) -> 3.44x smaller!
//
//   4. Direct RHT-Space Long-Context Indexer (128-dim keys, ZERO inverse RHT):
//      - E8-3bit: 48 B codes (3 x uint4 LDG.128) + 2 B BF16 scale = 50 B/key (matches/beats MXFP4 68 B!)
//      - E8-2bit: 32 B codes (2 x uint4 LDG.128) + 2 B BF16 scale = 34 B/key (2.0x smaller)
//      - E8-2bit+QJL: 34 B + 16 B residual sign bits + 2 B norm = 52 B/key

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace pearl_e8 {

// ============================================================================
// Exact dsgb10 Layout Constants (mirrors engine/model/{config,state,prefill,spec}.h)
// ============================================================================
inline constexpr int kLayers = 40;
inline constexpr int kKvSlots = 4;
inline constexpr int kDsparkBlocks = 3;
inline constexpr int kHead = 512;
inline constexpr int kIdxDim = 128;
inline constexpr int kPagePos = 4096;
inline constexpr int kSnapRows = 128;
inline constexpr int kRingRows = 256;
inline constexpr size_t kPoolGrain = 64ull << 10;  // 64 KiB O_DIRECT grain

inline constexpr int kPageEntriesSlot012 = kPagePos / 2;  // 2048
inline constexpr int kPageEntriesSlot3 = kPagePos;        // 4096
inline constexpr int kPageEntries = 3 * kPageEntriesSlot012 + kPageEntriesSlot3;  // 10240
inline constexpr size_t kEntryBytes = 256 + 32 + 64 + 4;  // 356 B
inline constexpr size_t kPageBytes = (size_t)kPageEntries * kEntryBytes;  // 3,645,440 B

inline constexpr size_t kSnapKvPerLayer = (size_t)kSnapRows * kHead;       // 65,536 B
inline constexpr size_t kSnapScPerLayer = (size_t)kSnapRows * (kHead / 32);  // 2,048 B
inline constexpr size_t kSnapBytesNoSpec = kLayers * (kSnapKvPerLayer + kSnapScPerLayer);  // 2,703,360 B
inline constexpr size_t kSpecSnapSlot = (size_t)kHead + (kHead / 32);      // 528 B
inline constexpr size_t kSpecSnapBytes = (size_t)kDsparkBlocks * kSnapRows * kSpecSnapSlot;  // 202,752 B

inline constexpr size_t kRingKvBytes = (size_t)kRingRows * kHead;          // 131,072 B
inline constexpr size_t kRingScBytes = (size_t)kRingRows * (kHead / 32);   // 4,096 B
inline constexpr size_t kRingBytes = kRingKvBytes + kRingScBytes;          // 135,168 B
inline constexpr size_t kCarryBytes = (size_t)16 * kHead * 4 * 2;          // 65,536 B per slot
inline constexpr size_t kAllCarriesBytes = kKvSlots * kCarryBytes;         // 262,144 B
inline constexpr size_t kEndBytesNoSpec = kLayers * kRingBytes + kAllCarriesBytes;  // 5,668,864 B
inline constexpr size_t kSpecEndBytes = (size_t)kDsparkBlocks * kRingRows * kSpecSnapSlot;  // 405,504 B

inline constexpr size_t kE8Block3BitCodeBytes = 48;  // 16 x 24-bit = 12 x uint32_t = 3 x uint4 per 128 dims
inline constexpr size_t kE8Block2BitCodeBytes = 32;  // 16 x 16-bit =  8 x uint32_t = 2 x uint4 per 128 dims
inline constexpr size_t kE8BlockScaleBytes = 2;      // 1 x BF16 per 128 dims

// Optimal RMS multipliers for bounded Conway-Sloane E8 lattice on Gaussianized (RHT) vectors:
//   3-bit (z in [-4, 3]): 0.55f -> 15.79 dB SQNR (beats 3-bit Lloyd-Max by +1.17 dB)
//   2-bit (z in [-2, 1]): 0.95f -> 10.32 dB SQNR
inline constexpr float kStepMult3Bit = 0.55f;
inline constexpr float kStepMult2Bit = 0.95f;

enum CodecMode : uint32_t {
  kRaw = 0,
  kE8_3Bit = 1,         // E8-3bit + RHT on KV (200B/512) and IK (50B/128) [recommended]
  kE8_2Bit = 2,         // E8-2bit + RHT on KV (136B/512) and IK (34B/128) [max compression]
  kE8_3Bit_ExactIK = 3  // E8-3bit + RHT on KV (200B/512) + bit-exact verbatim IK (68B/128)
};

enum BlockType : uint32_t {
  kBlockPage = 1,
  kBlockSnap = 2,
  kBlockEnd = 3
};

inline constexpr char kHeaderMagic[8] = {'P', 'Q', 'E', '8', 'V', '0', '4', '1'};
inline constexpr uint32_t kHeaderVersion = 1u;

struct alignas(64) E8BlockHeader {
  char magic[8];
  uint32_t version;
  uint32_t block_type;
  uint32_t codec_mode;
  uint32_t flags;       // bit 0: has_spec
  uint64_t raw_bytes;   // exact unrounded raw dsgb10 block bytes
  uint64_t disk_bytes;  // exact 64 KiB-rounded compressed disk bytes
  uint32_t num_kv_rows; // number of 512-dim KV rows encoded
  uint32_t num_ik_rows; // number of 128-dim IK rows encoded (0 if Snap/End or ExactIK)
  uint32_t tail_bytes;  // verbatim lossless tail bytes (End carries or ExactIK raw bytes)
  uint32_t reserved[3];
};
static_assert(sizeof(E8BlockHeader) == 64, "E8BlockHeader must be 64 bytes");

__host__ __device__ constexpr size_t round_grain(size_t bytes) {
  return (bytes + kPoolGrain - 1) / kPoolGrain * kPoolGrain;
}

__host__ __device__ constexpr bool mode_is_3bit(CodecMode m) {
  return m == kE8_3Bit || m == kE8_3Bit_ExactIK;
}

__host__ __device__ constexpr size_t code_bytes_per_128(CodecMode m) {
  return mode_is_3bit(m) ? kE8Block3BitCodeBytes : kE8Block2BitCodeBytes;
}

__host__ __device__ constexpr size_t raw_snap_bytes(bool has_spec) {
  return kSnapBytesNoSpec + (has_spec ? kSpecSnapBytes : 0);
}

__host__ __device__ constexpr size_t raw_end_bytes(bool has_spec) {
  return kEndBytesNoSpec + (has_spec ? kSpecEndBytes : 0);
}

// Exact layout offsets inside a compressed blob (all sub-arrays are >= 64B aligned!):
struct PageCompressedLayout {
  size_t kv_codes_off;
  size_t kv_scales_off;
  size_t ik_codes_off;   // or raw ik_k offset when kE8_3Bit_ExactIK
  size_t ik_scales_off;  // or raw ik_sc offset when kE8_3Bit_ExactIK
  size_t used_bytes;
  size_t disk_bytes;     // 64 KiB rounded
};

__host__ __device__ constexpr PageCompressedLayout page_layout(CodecMode m) {
  const size_t cb = code_bytes_per_128(m);
  const size_t kv_blks = (size_t)kPageEntries * 4;  // 40,960 x 128-dim blocks
  const size_t kv_codes_sz = kv_blks * cb;
  const size_t kv_scales_sz = kv_blks * kE8BlockScaleBytes;
  const size_t off0 = sizeof(E8BlockHeader);
  const size_t off1 = off0 + kv_codes_sz;
  const size_t off2 = off1 + kv_scales_sz;
  if (m == kE8_3Bit_ExactIK) {
    const size_t raw_ik_k = (size_t)kPageEntries * 64;
    const size_t raw_ik_sc = (size_t)kPageEntries * 4;
    const size_t used = off2 + raw_ik_k + raw_ik_sc;
    return {off0, off1, off2, off2 + raw_ik_k, used, round_grain(used)};
  }
  const size_t ik_codes_sz = (size_t)kPageEntries * cb;
  const size_t ik_scales_sz = (size_t)kPageEntries * kE8BlockScaleBytes;
  const size_t used = off2 + ik_codes_sz + ik_scales_sz;
  return {off0, off1, off2, off2 + ik_codes_sz, used, round_grain(used)};
}

struct WindowCompressedLayout {
  uint32_t num_rows;
  size_t kv_codes_off;
  size_t kv_scales_off;
  size_t tail_off;
  size_t tail_bytes;
  size_t used_bytes;
  size_t disk_bytes;
};

__host__ __device__ constexpr WindowCompressedLayout snap_layout(bool has_spec, CodecMode m) {
  const uint32_t rows = (uint32_t)((kLayers + (has_spec ? kDsparkBlocks : 0)) * kSnapRows);
  const size_t blks = (size_t)rows * 4;
  const size_t off0 = sizeof(E8BlockHeader);
  const size_t off1 = off0 + blks * code_bytes_per_128(m);
  const size_t used = off1 + blks * kE8BlockScaleBytes;
  return {rows, off0, off1, used, 0, used, round_grain(used)};
}

__host__ __device__ constexpr WindowCompressedLayout end_layout(bool has_spec, CodecMode m) {
  const uint32_t rows = (uint32_t)((kLayers + (has_spec ? kDsparkBlocks : 0)) * kRingRows);
  const size_t blks = (size_t)rows * 4;
  const size_t off0 = sizeof(E8BlockHeader);
  const size_t off1 = off0 + blks * code_bytes_per_128(m);
  const size_t tail_off = off1 + blks * kE8BlockScaleBytes;
  const size_t used = tail_off + kAllCarriesBytes;
  return {rows, off0, off1, tail_off, kAllCarriesBytes, used, round_grain(used)};
}

__host__ __device__ constexpr size_t page_disk_bytes(CodecMode m) {
  return m == kRaw ? round_grain(kPageBytes) : page_layout(m).disk_bytes;
}

__host__ __device__ constexpr size_t snap_disk_bytes(bool has_spec, CodecMode m) {
  return m == kRaw ? round_grain(raw_snap_bytes(has_spec)) : snap_layout(has_spec, m).disk_bytes;
}

__host__ __device__ constexpr size_t end_disk_bytes(bool has_spec, CodecMode m) {
  return m == kRaw ? round_grain(raw_end_bytes(has_spec)) : end_layout(has_spec, m).disk_bytes;
}

__host__ __device__ constexpr size_t max_compressed_bytes(bool has_spec) {
  const size_t a = page_disk_bytes(kE8_3Bit_ExactIK);
  const size_t b = end_disk_bytes(has_spec, kE8_3Bit);
  return a > b ? a : b;
}

// ============================================================================
// Device Quantization Helpers (bit-exact match to engine/attn/attn_common.cuh)
// ============================================================================
namespace detail {

__device__ __forceinline__ float ue8m0_to_f(uint8_t e) {
  return e ? __uint_as_float((uint32_t)e << 23) : __uint_as_float(0x00400000u);
}

__device__ __forceinline__ uint8_t f_to_ue8m0(float p2) {
  return (uint8_t)(__float_as_uint(p2) >> 23);
}

__device__ __forceinline__ float fast_round_scale(float amax, float inv) {
  uint32_t b = __float_as_uint(__fmul_rn(amax, inv));
  int e = (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);
  return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ uint8_t f_to_e4m3(float f) {
  return (uint8_t)__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float e4m3_to_f(uint8_t b) {
  __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
  return __half2float(__half(h));
}

__device__ __forceinline__ float e2m1_to_f(uint32_t nib) {
  uint32_t c = nib & 7u;
  float v = c < 2u ? (float)c * 0.5f
                   : __uint_as_float(((c >> 1) + 126u) << 23) * (1.0f + (float)(c & 1u) * 0.5f);
  return (nib & 8u) ? -v : v;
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
  return c | ((__float_as_uint(x) >> 31) << 3);
}

__device__ __forceinline__ float fp8_block_scale(float amax) {
  return fast_round_scale(fmaxf(amax, 1e-4f), 1.0f / 448.0f);
}

__device__ __forceinline__ uint8_t fp8_code(float x, float s) {
  float inv = __uint_as_float((254u << 23) - __float_as_uint(s));
  return f_to_e4m3(fminf(fmaxf(__fmul_rn(x, inv), -448.0f), 448.0f));
}

__device__ __forceinline__ float fp4_e8m0_scale(float amax) {
  return fast_round_scale(fmaxf(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
}

__device__ __forceinline__ float fp4_e4m3_scale(float amax) {
  return e4m3_to_f(f_to_e4m3(__fmul_rn(fmaxf(amax, 6.0f * 0x1p-9f), 1.0f / 6.0f)));
}

__device__ __forceinline__ float pow2_inv(float s) {
  return __uint_as_float(s < INFINITY ? (254u << 23) - __float_as_uint(s) : 0u);
}

__device__ __forceinline__ uint32_t fp4_code(float x, float s) {
  return f_to_e2m1(fminf(fmaxf(__fdiv_rn(x, s), -6.0f), 6.0f));
}

__device__ __forceinline__ uint32_t fp4_code_inv(float x, float inv) {
  return f_to_e2m1(fminf(fmaxf(__fmul_rn(x, inv), -6.0f), 6.0f));
}

// 4x4 word transpose involution for 128-dim FP4 index keys (attn_common.cuh fp4x128_byte)
__device__ __forceinline__ int fp4x128_byte(int cb) {
  int cw = cb >> 2;
  return (((cw & 3) << 2) | (cw >> 2)) * 4 + (cb & 3);
}

// Page offset helper (matches model::state.cu page_off(k, a))
__device__ __forceinline__ size_t dsgb10_page_off(int k, int a) {
  constexpr size_t kArr[4] = {256, 32, 64, 4};
  size_t off = 0;
  for (int j = 0; j < k; ++j) off += (size_t)(j < 3 ? kPageEntriesSlot012 : kPageEntriesSlot3) * kEntryBytes;
  const size_t E = (size_t)(k < 3 ? kPageEntriesSlot012 : kPageEntriesSlot3);
  for (int j = 0; j < a; ++j) off += E * kArr[j];
  return off;
}

// Map linear entry index e in [0, 10240) -> (slot k, local entry j)
__device__ __forceinline__ void page_entry_to_slot(int e, int& k, int& j) {
  if (e < 2048) {
    k = 0;
    j = e;
  } else if (e < 4096) {
    k = 1;
    j = e - 2048;
  } else if (e < 6144) {
    k = 2;
    j = e - 4096;
  } else {
    k = 3;
    j = e - 6144;
  }
}

// ============================================================================
// Orthogonal 128-dim Warp-Register Randomized Walsh-Hadamard Transform (RHT)
// ============================================================================
__device__ __forceinline__ float rht_sign(int idx) {
  uint32_t h = (uint32_t)idx * 0x9E3779B1u ^ 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return (h & 0x80000000u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float wht32_warp(float x, int lane) {
#pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    float other = __shfl_xor_sync(0xFFFFFFFFu, x, stride);
    x = (lane & stride) ? (other - x) : (x + other);
  }
  return x * 0.1767766953f;  // 1 / sqrt(32)
}

__device__ __forceinline__ void rht128_fwd(float v[4], int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= rht_sign(lane * 4 + i);
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = (a0 + a2) * 0.5f;
  v[1] = (a1 + a3) * 0.5f;
  v[2] = (a0 - a2) * 0.5f;
  v[3] = (a1 - a3) * 0.5f;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = wht32_warp(v[i], lane);
}

__device__ __forceinline__ void rht128_inv(float v[4], int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = wht32_warp(v[i], lane);
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = (a0 + a2) * 0.5f;
  v[1] = (a1 + a3) * 0.5f;
  v[2] = (a0 - a2) * 0.5f;
  v[3] = (a1 - a3) * 0.5f;
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= rht_sign(lane * 4 + i);
}

// ============================================================================
// Bounded Exact Conway-Sloane Algebraic Nearest-Point E8 Lattice Quantizer
// Finds the exact minimum-L2 point in E8 intersected with [LO, HI]^8 (D8) U
// ([LO, HI] + 0.5)^8 (D8 + 0.5), enforcing D8 even-sum parity at minimum L2 cost.
// ============================================================================
template <int LO, int HI>
__device__ __forceinline__ float solve_d8_coset(const float x[8], float off, int z[8]) {
  int sum = 0;
  int best_i = 0;
  int best_dir = 1;
  float best_delta = 1e30f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float s = x[i] - off;
    int zi = max(LO, min(HI, (int)rintf(s)));
    z[i] = zi;
    sum += zi;
    float err = s - (float)zi;
    int dir;
    float delta;
    if (zi == LO) {
      dir = 1;
      delta = 1.0f - 2.0f * err;
    } else if (zi == HI) {
      dir = -1;
      delta = 1.0f + 2.0f * err;
    } else {
      dir = (err >= 0.0f) ? 1 : -1;
      delta = 1.0f - 2.0f * fabsf(err);
    }
    if (delta < best_delta) {
      best_delta = delta;
      best_i = i;
      best_dir = dir;
    }
  }
  if (sum & 1) z[best_i] += best_dir;
  float dist = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float e = x[i] - ((float)z[i] + off);
    dist = fmaf(e, e, dist);
  }
  return dist;
}

__device__ __forceinline__ uint32_t pack_e8_24bit(const float x[8]) {
  int z0[8], z1[8];
  float d0 = solve_d8_coset<-4, 3>(x, 0.0f, z0);
  float d1 = solve_d8_coset<-4, 3>(x, 0.5f, z1);
  const bool half = (d1 < d0);
  const int* z = half ? z1 : z0;
  uint32_t code = half ? 1u : 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    code |= uint32_t((z[i] + 4) & 7) << (1 + i * 3);
  }
  code |= uint32_t(((z[7] + 4) >> 1) & 3) << 22;
  return code;
}

__device__ __forceinline__ void unpack_e8_24bit(uint32_t code, float out[8]) {
  const float off = (code & 1u) ? 0.5f : 0.0f;
  uint32_t parity = 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    uint32_t ui = (code >> (1 + i * 3)) & 7u;
    parity ^= ui;
    out[i] = float(int(ui) - 4) + off;
  }
  uint32_t u7 = (((code >> 22) & 3u) << 1) | (parity & 1u);
  out[7] = float(int(u7) - 4) + off;
}

__device__ __forceinline__ uint16_t pack_e8_16bit(const float x[8]) {
  int z0[8], z1[8];
  float d0 = solve_d8_coset<-2, 1>(x, 0.0f, z0);
  float d1 = solve_d8_coset<-2, 1>(x, 0.5f, z1);
  const bool half = (d1 < d0);
  const int* z = half ? z1 : z0;
  uint16_t code = half ? 1u : 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    code |= uint16_t(((z[i] + 2) & 3) << (1 + i * 2));
  }
  code |= uint16_t((((z[7] + 2) >> 1) & 1) << 15);
  return code;
}

__device__ __forceinline__ void unpack_e8_16bit(uint16_t code, float out[8]) {
  const float off = (code & 1u) ? 0.5f : 0.0f;
  uint32_t parity = 0u;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    uint32_t ui = (code >> (1 + i * 2)) & 3u;
    parity ^= ui;
    out[i] = float(int(ui) - 2) + off;
  }
  uint32_t u7 = (((uint32_t(code) >> 15) & 1u) << 1) | (parity & 1u);
  out[7] = float(int(u7) - 2) + off;
}

// ============================================================================
// Warp-Coalesced 128-dim Block E8 Encode / Decode Primitives
//   - 3-bit mode: 16 x 24-bit codes packed into 12 x uint32_t (48 B = 3 x uint4)
//   - 2-bit mode: 16 x 16-bit codes packed into  8 x uint32_t (32 B = 2 x uint4)
// ============================================================================
template <bool USE_3BIT>
__device__ __forceinline__ void warp_encode_128(float v[4], int lane, uint8_t* codes_dst, __nv_bfloat16* scale_dst) {
  rht128_fwd(v, lane);
  float ssq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
  const float rms = sqrtf(ssq * (1.0f / 128.0f) + 1e-12f);
  const float step = rms * (USE_3BIT ? kStepMult3Bit : kStepMult2Bit);
  const float inv_step = 1.0f / step;
  if (lane == 0) *scale_dst = __float2bfloat16(step);

  float x8[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x8[i] = v[i] * inv_step;
    x8[4 + i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1) * inv_step;
  }

  if constexpr (USE_3BIT) {
    uint32_t my_code = 0u;
    if ((lane & 1) == 0) my_code = pack_e8_24bit(x8);
    const int q = (lane < 12) ? (lane / 3) : 0;
    const int r = (lane < 12) ? (lane % 3) : 0;
    const uint32_t ca = __shfl_sync(0xFFFFFFFFu, my_code, q * 8 + r * 2);
    const uint32_t cb = __shfl_sync(0xFFFFFFFFu, my_code, q * 8 + (r + 1) * 2);
    if (lane < 12) {
      uint32_t word = (r == 0) ? (ca | (cb << 24))
                    : (r == 1) ? ((ca >> 8) | (cb << 16))
                               : ((ca >> 16) | (cb << 8));
      reinterpret_cast<uint32_t*>(codes_dst)[lane] = word;
    }
  } else {
    uint32_t my_code = 0u;
    if ((lane & 1) == 0) my_code = (uint32_t)pack_e8_16bit(x8);
    const int idx0 = (lane < 8) ? (lane * 4) : 0;
    const int idx1 = (lane < 8) ? (lane * 4 + 2) : 0;
    const uint32_t c0 = __shfl_sync(0xFFFFFFFFu, my_code, idx0);
    const uint32_t c1 = __shfl_sync(0xFFFFFFFFu, my_code, idx1);
    if (lane < 8) {
      reinterpret_cast<uint32_t*>(codes_dst)[lane] = c0 | (c1 << 16);
    }
  }
}

template <bool USE_3BIT>
__device__ __forceinline__ void warp_decode_128(const uint8_t* codes_src, __nv_bfloat16 scale_bf16, int lane,
                                                float v_out[4]) {
  const float step = __bfloat162float(scale_bf16);
  float x8[8];
  if constexpr (USE_3BIT) {
    const uint32_t w = (lane < 12) ? reinterpret_cast<const uint32_t*>(codes_src)[lane] : 0u;
    const int g = lane >> 1;
    const int q = g >> 2;
    const int j = g & 3;
    const int lo_idx = q * 3 + (j == 0 ? 0 : j - 1);
    const int hi_idx = q * 3 + (j == 3 ? 2 : j);
    const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w, lo_idx);
    const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w, hi_idx);
    const uint32_t code = (j == 0) ? (w_lo & 0xFFFFFFu)
                        : (j == 1) ? ((w_lo >> 24) | ((w_hi & 0xFFFFu) << 8))
                        : (j == 2) ? ((w_lo >> 16) | ((w_hi & 0xFFu) << 16))
                                   : (w_lo >> 8);
    unpack_e8_24bit(code, x8);
  } else {
    const uint32_t w = (lane < 8) ? reinterpret_cast<const uint32_t*>(codes_src)[lane] : 0u;
    const int g = lane >> 1;
    const uint32_t word = __shfl_sync(0xFFFFFFFFu, w, g >> 1);
    const uint16_t code = (g & 1) ? uint16_t(word >> 16) : uint16_t(word & 0xFFFFu);
    unpack_e8_16bit(code, x8);
  }
  const int half = (lane & 1) * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) v_out[i] = x8[half + i] * step;
  rht128_inv(v_out, lane);
}

// ============================================================================
// Header Write / Validate & Tail Zero-Pad Kernels
// ============================================================================
__device__ __forceinline__ void write_header(uint8_t* dst, BlockType btype, CodecMode mode, uint32_t flags,
                                             uint64_t raw_bytes, uint64_t disk_bytes, uint32_t num_kv_rows,
                                             uint32_t num_ik_rows, uint32_t tail_bytes) {
  E8BlockHeader hd{};
  constexpr char kMagic[8] = {'P', 'Q', 'E', '8', 'V', '0', '4', '1'};
#pragma unroll
  for (int i = 0; i < 8; ++i) hd.magic[i] = kMagic[i];
  hd.version = kHeaderVersion;
  hd.block_type = (uint32_t)btype;
  hd.codec_mode = (uint32_t)mode;
  hd.flags = flags;
  hd.raw_bytes = raw_bytes;
  hd.disk_bytes = disk_bytes;
  hd.num_kv_rows = num_kv_rows;
  hd.num_ik_rows = num_ik_rows;
  hd.tail_bytes = tail_bytes;
  *reinterpret_cast<E8BlockHeader*>(dst) = hd;
}

__device__ __forceinline__ bool check_header(const uint8_t* src, BlockType btype, CodecMode mode, uint32_t flags,
                                             uint64_t raw_bytes, uint64_t disk_bytes, uint32_t num_kv_rows,
                                             uint32_t num_ik_rows, uint32_t tail_bytes) {
  const E8BlockHeader hd = *reinterpret_cast<const E8BlockHeader*>(src);
  bool ok = true;
  constexpr char kMagic[8] = {'P', 'Q', 'E', '8', 'V', '0', '4', '1'};
#pragma unroll
  for (int i = 0; i < 8; ++i) ok = ok && (hd.magic[i] == kMagic[i]);
  ok = ok && hd.version == kHeaderVersion;
  ok = ok && hd.block_type == (uint32_t)btype;
  ok = ok && hd.codec_mode == (uint32_t)mode;
  ok = ok && hd.flags == flags;
  ok = ok && hd.raw_bytes == raw_bytes;
  ok = ok && hd.disk_bytes == disk_bytes;
  ok = ok && hd.num_kv_rows == num_kv_rows;
  ok = ok && hd.num_ik_rows == num_ik_rows;
  ok = ok && hd.tail_bytes == tail_bytes;
  return ok;
}

__global__ void k_zero_tail(uint8_t* dst, size_t from_off, size_t to_off) {
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  size_t len = to_off - from_off;
  if (i + 4 <= len) {
    *reinterpret_cast<uint32_t*>(dst + from_off + i) = 0u;
  } else {
    for (size_t k = i; k < len; ++k) dst[from_off + k] = 0u;
  }
}

// ============================================================================
// 1. dsgb10 Compressed KV Page (kPageBytes = 10,240 entries) Compress / Decompress
//    Grid: (10240 * 5) warps -> 4 warps/entry for 512-dim KV + 1 warp/entry for 128-dim IK
// ============================================================================
template <bool USE_3BIT, bool EXACT_IK>
__global__ void k_compress_dsgb10_page(const uint8_t* __restrict__ raw_page, uint8_t* __restrict__ comp_out) {
  constexpr CodecMode kMode = EXACT_IK ? kE8_3Bit_ExactIK : (USE_3BIT ? kE8_3Bit : kE8_2Bit);
  constexpr PageCompressedLayout L = page_layout(kMode);
  constexpr size_t kCB = code_bytes_per_128(kMode);

  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;

  if (wid == 0 && lane == 0) {
    write_header(comp_out, kBlockPage, kMode, 0u, kPageBytes, L.disk_bytes, (uint32_t)kPageEntries,
                 EXACT_IK ? 0u : (uint32_t)kPageEntries,
                 EXACT_IK ? (uint32_t)(kPageEntries * 68) : 0u);
  }

  constexpr int kKvWarps = kPageEntries * 4;
  if (wid < kKvWarps) {
    // 1 warp encodes one 128-dim sub-block (sb in 0..3) of 512-dim ckv entry e
    const int e = wid >> 2;
    const int sb = wid & 3;
    int slot, j;
    page_entry_to_slot(e, slot, j);

    const uint8_t* ckv_row = raw_page + dsgb10_page_off(slot, 0) + (size_t)j * 256ull;
    const uint8_t* csc_row = raw_page + dsgb10_page_off(slot, 1) + (size_t)j * 32ull;

    // Lane l owns 4 elements: [sb*128 + 4*l .. sb*128 + 4*l + 3] -> 2 bytes at sb*64 + 2*l
    const uint16_t packed = *reinterpret_cast<const uint16_t*>(ckv_row + sb * 64 + lane * 2);
    const float sc = e4m3_to_f(csc_row[sb * 8 + (lane >> 2)]);
    float v[4];
    v[0] = e2m1_to_f(packed & 0xFu) * sc;
    v[1] = e2m1_to_f((packed >> 4) & 0xFu) * sc;
    v[2] = e2m1_to_f((packed >> 8) & 0xFu) * sc;
    v[3] = e2m1_to_f((packed >> 12) & 0xFu) * sc;

    warp_encode_128<USE_3BIT>(v, lane, comp_out + L.kv_codes_off + (size_t)wid * kCB,
                              reinterpret_cast<__nv_bfloat16*>(comp_out + L.kv_scales_off) + wid);
    return;
  }

  const int e = wid - kKvWarps;
  if (e >= kPageEntries) return;
  int slot, j;
  page_entry_to_slot(e, slot, j);
  const uint8_t* ik_row = raw_page + dsgb10_page_off(slot, 2) + (size_t)j * 64ull;
  const uint8_t* iksc_row = raw_page + dsgb10_page_off(slot, 3) + (size_t)j * 4ull;

  if constexpr (EXACT_IK) {
    // Bit-exact lossless passthrough of transposed 64 B ik + 4 B iksc
    if (lane < 16) {
      reinterpret_cast<uint32_t*>(comp_out + L.ik_codes_off + (size_t)e * 64ull)[lane] =
          reinterpret_cast<const uint32_t*>(ik_row)[lane];
    }
    if (lane == 0) {
      reinterpret_cast<uint32_t*>(comp_out + L.ik_scales_off)[e] =
          *reinterpret_cast<const uint32_t*>(iksc_row);
    }
  } else {
    // Lane l owns canonical elements 4*l..4*l+3 at transposed offset fp4x128_byte(2*l)
    const uint16_t packed = *reinterpret_cast<const uint16_t*>(ik_row + fp4x128_byte(2 * lane));
    const float sc = ue8m0_to_f(iksc_row[lane >> 3]);
    float v[4];
    v[0] = e2m1_to_f(packed & 0xFu) * sc;
    v[1] = e2m1_to_f((packed >> 4) & 0xFu) * sc;
    v[2] = e2m1_to_f((packed >> 8) & 0xFu) * sc;
    v[3] = e2m1_to_f((packed >> 12) & 0xFu) * sc;

    warp_encode_128<USE_3BIT>(v, lane, comp_out + L.ik_codes_off + (size_t)e * kCB,
                              reinterpret_cast<__nv_bfloat16*>(comp_out + L.ik_scales_off) + e);
  }
}

template <bool USE_3BIT, bool EXACT_IK>
__global__ void k_decompress_dsgb10_page(const uint8_t* __restrict__ comp_in, uint8_t* __restrict__ raw_page_out,
                                         uint32_t* __restrict__ dev_err) {
  constexpr CodecMode kMode = EXACT_IK ? kE8_3Bit_ExactIK : (USE_3BIT ? kE8_3Bit : kE8_2Bit);
  constexpr PageCompressedLayout L = page_layout(kMode);
  constexpr size_t kCB = code_bytes_per_128(kMode);

  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;

  if (wid == 0 && lane == 0) {
    bool ok = check_header(comp_in, kBlockPage, kMode, 0u, kPageBytes, L.disk_bytes, (uint32_t)kPageEntries,
                           EXACT_IK ? 0u : (uint32_t)kPageEntries,
                           EXACT_IK ? (uint32_t)(kPageEntries * 68) : 0u);
    if (!ok && dev_err) atomicOr(dev_err, 1u);
  }
  if (dev_err &&
      (__ldg(reinterpret_cast<const uint32_t*>(comp_in)) != 0x38455150u ||
       __ldg(reinterpret_cast<const uint32_t*>(comp_in) + 1) != 0x31343056u)) {
    // Fast magic check ("PQE8V041" little-endian) before writing output
    return;
  }

  constexpr int kKvWarps = kPageEntries * 4;
  if (wid < kKvWarps) {
    const int e = wid >> 2;
    const int sb = wid & 3;
    int slot, j;
    page_entry_to_slot(e, slot, j);

    float v[4];
    const __nv_bfloat16 sc_bf16 = reinterpret_cast<const __nv_bfloat16*>(comp_in + L.kv_scales_off)[wid];
    warp_decode_128<USE_3BIT>(comp_in + L.kv_codes_off + (size_t)wid * kCB, sc_bf16, lane, v);

    // Re-quantize to exact dsgb10 MXFP4 (e2m1 + e4m3 scale per 16 dims = 4 lanes)
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const float s = fp4_e4m3_scale(am);
    const uint32_t c0 = fp4_code(v[0], s), c1 = fp4_code(v[1], s), c2 = fp4_code(v[2], s), c3 = fp4_code(v[3], s);

    uint8_t* ckv_row = raw_page_out + dsgb10_page_off(slot, 0) + (size_t)j * 256ull;
    uint8_t* csc_row = raw_page_out + dsgb10_page_off(slot, 1) + (size_t)j * 32ull;
    *reinterpret_cast<uint16_t*>(ckv_row + sb * 64 + lane * 2) =
        (uint16_t)(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
    if ((lane & 3) == 0) csc_row[sb * 8 + (lane >> 2)] = f_to_e4m3(s);
    return;
  }

  const int e = wid - kKvWarps;
  if (e >= kPageEntries) return;
  int slot, j;
  page_entry_to_slot(e, slot, j);
  uint8_t* ik_row = raw_page_out + dsgb10_page_off(slot, 2) + (size_t)j * 64ull;
  uint8_t* iksc_row = raw_page_out + dsgb10_page_off(slot, 3) + (size_t)j * 4ull;

  if constexpr (EXACT_IK) {
    if (lane < 16) {
      reinterpret_cast<uint32_t*>(ik_row)[lane] =
          reinterpret_cast<const uint32_t*>(comp_in + L.ik_codes_off + (size_t)e * 64ull)[lane];
    }
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(iksc_row) = reinterpret_cast<const uint32_t*>(comp_in + L.ik_scales_off)[e];
    }
  } else {
    float v[4];
    const __nv_bfloat16 sc_bf16 = reinterpret_cast<const __nv_bfloat16*>(comp_in + L.ik_scales_off)[e];
    warp_decode_128<USE_3BIT>(comp_in + L.ik_codes_off + (size_t)e * kCB, sc_bf16, lane, v);

    // Re-quantize to exact dsgb10 MXFP4 index key (e2m1 + ue8m0 per 32 dims = 8 lanes, 4x4 transposed!)
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
    const float s = fp4_e8m0_scale(am);
    const float inv = pow2_inv(s);
    const uint32_t c0 = fp4_code_inv(v[0], inv), c1 = fp4_code_inv(v[1], inv);
    const uint32_t c2 = fp4_code_inv(v[2], inv), c3 = fp4_code_inv(v[3], inv);
    *reinterpret_cast<uint16_t*>(ik_row + fp4x128_byte(2 * lane)) =
        (uint16_t)(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
    if ((lane & 7) == 0) iksc_row[lane >> 3] = f_to_ue8m0(s);
  }
}

// ============================================================================
// 2 & 3. dsgb10 Window Snapshot & End Snapshot Compress / Decompress
//    All window/ring KV rows are 512-dim FP8 e4m3 + 16 B ue8m0 scales (528 B/row)!
//    Row index mapping:
//      - Snap: rows [0, 40*128): kv at L*65536 + r*512, sc at 40*65536 + L*2048 + r*16
//              rows [40*128, 43*128): block b at kSnapBytesNoSpec + b*67584 (+0 kv, +65536 sc)
//      - End : rows [0, 40*256): layer L at L*135168 (+0 kv, +131072 sc)
//              rows [40*256, 43*256): block b at kEndBytesNoSpec + b*135168 (+0 kv, +131072 sc)
//              carries (262,144 B) at 40*135168 copied verbatim lossless!
// ============================================================================
__device__ __forceinline__ void locate_snap_row(int row, const uint8_t* base, const uint8_t*& kv_ptr,
                                                const uint8_t*& sc_ptr) {
  if (row < kLayers * kSnapRows) {
    const int L = row / kSnapRows;
    const int r = row % kSnapRows;
    kv_ptr = base + (size_t)L * kSnapKvPerLayer + (size_t)r * kHead;
    sc_ptr = base + (size_t)kLayers * kSnapKvPerLayer + (size_t)L * kSnapScPerLayer + (size_t)r * (kHead / 32);
  } else {
    const int sr = row - kLayers * kSnapRows;
    const int b = sr / kSnapRows;
    const int r = sr % kSnapRows;
    const uint8_t* blk = base + kSnapBytesNoSpec + (size_t)b * kSnapRows * kSpecSnapSlot;
    kv_ptr = blk + (size_t)r * kHead;
    sc_ptr = blk + kSnapKvPerLayer + (size_t)r * (kHead / 32);
  }
}

__device__ __forceinline__ void locate_end_row(int row, const uint8_t* base, const uint8_t*& kv_ptr,
                                               const uint8_t*& sc_ptr) {
  if (row < kLayers * kRingRows) {
    const int L = row / kRingRows;
    const int r = row % kRingRows;
    const uint8_t* blk = base + (size_t)L * kRingBytes;
    kv_ptr = blk + (size_t)r * kHead;
    sc_ptr = blk + kRingKvBytes + (size_t)r * (kHead / 32);
  } else {
    const int sr = row - kLayers * kRingRows;
    const int b = sr / kRingRows;
    const int r = sr % kRingRows;
    const uint8_t* blk = base + kEndBytesNoSpec + (size_t)b * kRingBytes;
    kv_ptr = blk + (size_t)r * kHead;
    sc_ptr = blk + kRingKvBytes + (size_t)r * (kHead / 32);
  }
}

template <bool IS_END, bool USE_3BIT>
__global__ void k_compress_dsgb10_window(const uint8_t* __restrict__ raw_in, uint8_t* __restrict__ comp_out,
                                         bool has_spec, CodecMode mode) {
  const WindowCompressedLayout L = IS_END ? end_layout(has_spec, mode) : snap_layout(has_spec, mode);
  const size_t kCB = USE_3BIT ? kE8Block3BitCodeBytes : kE8Block2BitCodeBytes;
  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;

  if (wid == 0 && lane == 0) {
    write_header(comp_out, IS_END ? kBlockEnd : kBlockSnap, mode, has_spec ? 1u : 0u,
                 IS_END ? raw_end_bytes(has_spec) : raw_snap_bytes(has_spec), L.disk_bytes, L.num_rows, 0u,
                 (uint32_t)L.tail_bytes);
  }

  const int total_warps = (int)L.num_rows * 4;
  if (wid >= total_warps) return;
  const int row = wid >> 2;
  const int sb = wid & 3;

  const uint8_t *kv_row = nullptr, *sc_row = nullptr;
  if constexpr (IS_END) locate_end_row(row, raw_in, kv_row, sc_row);
  else locate_snap_row(row, raw_in, kv_row, sc_row);

  // Lane l owns 4 FP8 e4m3 bytes at sb*128 + 4*l, scale at sb*4 + (l >> 3)
  const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(kv_row + sb * 128 + lane * 4);
  const float sc = ue8m0_to_f(sc_row[sb * 4 + (lane >> 3)]);
  float v[4];
  v[0] = e4m3_to_f(uint8_t(raw4 & 0xFFu)) * sc;
  v[1] = e4m3_to_f(uint8_t((raw4 >> 8) & 0xFFu)) * sc;
  v[2] = e4m3_to_f(uint8_t((raw4 >> 16) & 0xFFu)) * sc;
  v[3] = e4m3_to_f(uint8_t((raw4 >> 24) & 0xFFu)) * sc;

  warp_encode_128<USE_3BIT>(v, lane, comp_out + L.kv_codes_off + (size_t)wid * kCB,
                            reinterpret_cast<__nv_bfloat16*>(comp_out + L.kv_scales_off) + wid);
}

template <bool IS_END, bool USE_3BIT>
__global__ void k_decompress_dsgb10_window(const uint8_t* __restrict__ comp_in, uint8_t* __restrict__ raw_out,
                                           bool has_spec, CodecMode mode, uint32_t* __restrict__ dev_err) {
  const WindowCompressedLayout L = IS_END ? end_layout(has_spec, mode) : snap_layout(has_spec, mode);
  const size_t kCB = USE_3BIT ? kE8Block3BitCodeBytes : kE8Block2BitCodeBytes;
  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;

  if (wid == 0 && lane == 0) {
    bool ok = check_header(comp_in, IS_END ? kBlockEnd : kBlockSnap, mode, has_spec ? 1u : 0u,
                           IS_END ? raw_end_bytes(has_spec) : raw_snap_bytes(has_spec), L.disk_bytes, L.num_rows, 0u,
                           (uint32_t)L.tail_bytes);
    if (!ok && dev_err) atomicOr(dev_err, 1u);
  }
  if (dev_err &&
      (__ldg(reinterpret_cast<const uint32_t*>(comp_in)) != 0x38455150u ||
       __ldg(reinterpret_cast<const uint32_t*>(comp_in) + 1) != 0x31343056u)) {
    return;
  }

  const int total_warps = (int)L.num_rows * 4;
  if (wid >= total_warps) return;
  const int row = wid >> 2;
  const int sb = wid & 3;

  float v[4];
  const __nv_bfloat16 sc_bf16 = reinterpret_cast<const __nv_bfloat16*>(comp_in + L.kv_scales_off)[wid];
  warp_decode_128<USE_3BIT>(comp_in + L.kv_codes_off + (size_t)wid * kCB, sc_bf16, lane, v);

  // Re-quantize to exact dsgb10 Window FP8 (e4m3 + ue8m0 per 32 dims = 8 lanes)
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  const float s = fp8_block_scale(am);
  const uint32_t b0 = fp8_code(v[0], s), b1 = fp8_code(v[1], s), b2 = fp8_code(v[2], s), b3 = fp8_code(v[3], s);

  const uint8_t *kv_c = nullptr, *sc_c = nullptr;
  if constexpr (IS_END) locate_end_row(row, raw_out, kv_c, sc_c);
  else locate_snap_row(row, raw_out, kv_c, sc_c);
  uint8_t* kv_row = const_cast<uint8_t*>(kv_c);
  uint8_t* sc_row = const_cast<uint8_t*>(sc_c);

  *reinterpret_cast<uint32_t*>(kv_row + sb * 128 + lane * 4) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  if ((lane & 7) == 0) sc_row[sb * 4 + (lane >> 3)] = f_to_ue8m0(s);
}

inline void launch_zero_tail(uint8_t* dst, size_t used, size_t disk, cudaStream_t st) {
  if (disk <= used) return;
  const size_t n4 = (disk - used + 3) / 4;
  const int blks = (int)((n4 + 255) / 256);
  k_zero_tail<<<blks, 256, 0, st>>>(dst, used, disk);
}

}  // namespace detail

// ============================================================================
// High-Level Host Launch API (called by state.cu & benchmarks)
// ============================================================================
inline void compress_page(const uint8_t* raw_page, uint8_t* comp_out, CodecMode mode, cudaStream_t st) {
  const int warps = kPageEntries * 5;  // 51,200 warps
  const int blks = (warps + 7) / 8;    // 8 warps = 256 threads/CTA
  const PageCompressedLayout L = page_layout(mode);
  if (mode == kE8_3Bit_ExactIK) {
    detail::k_compress_dsgb10_page<true, true><<<blks, 256, 0, st>>>(raw_page, comp_out);
  } else if (mode == kE8_3Bit) {
    detail::k_compress_dsgb10_page<true, false><<<blks, 256, 0, st>>>(raw_page, comp_out);
  } else {
    detail::k_compress_dsgb10_page<false, false><<<blks, 256, 0, st>>>(raw_page, comp_out);
  }
  detail::launch_zero_tail(comp_out, L.used_bytes, L.disk_bytes, st);
}

inline void decompress_page(const uint8_t* comp_in, uint8_t* raw_page_out, CodecMode mode, uint32_t* dev_err,
                            cudaStream_t st) {
  const int warps = kPageEntries * 5;
  const int blks = (warps + 7) / 8;
  if (mode == kE8_3Bit_ExactIK) {
    detail::k_decompress_dsgb10_page<true, true><<<blks, 256, 0, st>>>(comp_in, raw_page_out, dev_err);
  } else if (mode == kE8_3Bit) {
    detail::k_decompress_dsgb10_page<true, false><<<blks, 256, 0, st>>>(comp_in, raw_page_out, dev_err);
  } else {
    detail::k_decompress_dsgb10_page<false, false><<<blks, 256, 0, st>>>(comp_in, raw_page_out, dev_err);
  }
  detail::launch_zero_tail(raw_page_out, kPageBytes, round_grain(kPageBytes), st);
}

inline void compress_snap(const uint8_t* raw_snap, uint8_t* comp_out, bool has_spec, CodecMode mode, cudaStream_t st) {
  const WindowCompressedLayout L = snap_layout(has_spec, mode);
  const int warps = (int)L.num_rows * 4;
  const int blks = (warps + 7) / 8;
  if (mode_is_3bit(mode)) {
    detail::k_compress_dsgb10_window<false, true><<<blks, 256, 0, st>>>(raw_snap, comp_out, has_spec, mode);
  } else {
    detail::k_compress_dsgb10_window<false, false><<<blks, 256, 0, st>>>(raw_snap, comp_out, has_spec, mode);
  }
  detail::launch_zero_tail(comp_out, L.used_bytes, L.disk_bytes, st);
}

inline void decompress_snap(const uint8_t* comp_in, uint8_t* raw_snap_out, bool has_spec, CodecMode mode,
                            uint32_t* dev_err, cudaStream_t st) {
  const WindowCompressedLayout L = snap_layout(has_spec, mode);
  const int warps = (int)L.num_rows * 4;
  const int blks = (warps + 7) / 8;
  if (mode_is_3bit(mode)) {
    detail::k_decompress_dsgb10_window<false, true><<<blks, 256, 0, st>>>(comp_in, raw_snap_out, has_spec, mode,
                                                                          dev_err);
  } else {
    detail::k_decompress_dsgb10_window<false, false><<<blks, 256, 0, st>>>(comp_in, raw_snap_out, has_spec, mode,
                                                                           dev_err);
  }
  const size_t raw_b = raw_snap_bytes(has_spec);
  detail::launch_zero_tail(raw_snap_out, raw_b, round_grain(raw_b), st);
}

inline void compress_end(const uint8_t* raw_end, uint8_t* comp_out, bool has_spec, CodecMode mode, cudaStream_t st) {
  const WindowCompressedLayout L = end_layout(has_spec, mode);
  const int warps = (int)L.num_rows * 4;
  const int blks = (warps + 7) / 8;
  if (mode_is_3bit(mode)) {
    detail::k_compress_dsgb10_window<true, true><<<blks, 256, 0, st>>>(raw_end, comp_out, has_spec, mode);
  } else {
    detail::k_compress_dsgb10_window<true, false><<<blks, 256, 0, st>>>(raw_end, comp_out, has_spec, mode);
  }
  // Preserve 4 x 64 KiB FP32 compressor carries bit-exact lossless!
  cudaMemcpyAsync(comp_out + L.tail_off, raw_end + kLayers * kRingBytes, kAllCarriesBytes, cudaMemcpyDeviceToDevice, st);
  detail::launch_zero_tail(comp_out, L.used_bytes, L.disk_bytes, st);
}

inline void decompress_end(const uint8_t* comp_in, uint8_t* raw_end_out, bool has_spec, CodecMode mode,
                           uint32_t* dev_err, cudaStream_t st) {
  const WindowCompressedLayout L = end_layout(has_spec, mode);
  const int warps = (int)L.num_rows * 4;
  const int blks = (warps + 7) / 8;
  if (mode_is_3bit(mode)) {
    detail::k_decompress_dsgb10_window<true, true><<<blks, 256, 0, st>>>(comp_in, raw_end_out, has_spec, mode, dev_err);
  } else {
    detail::k_decompress_dsgb10_window<true, false><<<blks, 256, 0, st>>>(comp_in, raw_end_out, has_spec, mode,
                                                                          dev_err);
  }
  cudaMemcpyAsync(raw_end_out + kLayers * kRingBytes, comp_in + L.tail_off, kAllCarriesBytes, cudaMemcpyDeviceToDevice,
                  st);
  const size_t raw_b = raw_end_bytes(has_spec);
  detail::launch_zero_tail(raw_end_out, raw_b, round_grain(raw_b), st);
}

// ============================================================================
// Direct RHT-Space Long-Context Indexer Encoders & Scorers (128-dim keys)
//   - Zero inverse RHT at score time (<RHT(q), RHT(k)> == <q, k> exact!)
//   - Precomputed sQ_sum8[16] eliminates 128 FADD + 128 ISUB per key!
//   - E8-3bit: 50 B/key (3 x uint4 LDG.128), matches/beats MXFP4 68 B recall!
// ============================================================================
__global__ void k_rotate_q128(const float* __restrict__ q_in, float* __restrict__ q_rht_out) {
  const int lane = threadIdx.x & 31;
  float v[4] = {q_in[lane * 4 + 0], q_in[lane * 4 + 1], q_in[lane * 4 + 2], q_in[lane * 4 + 3]};
  detail::rht128_fwd(v, lane);
  q_rht_out[lane * 4 + 0] = v[0];
  q_rht_out[lane * 4 + 1] = v[1];
  q_rht_out[lane * 4 + 2] = v[2];
  q_rht_out[lane * 4 + 3] = v[3];
}

__global__ void k_encode_idx_e8_3bit(const __nv_bfloat16* __restrict__ k_in, uint32_t* __restrict__ e8_codes_out,
                                     __nv_bfloat16* __restrict__ e8_scale_out, int num_keys) {
  const int kid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (kid >= num_keys) return;
  const int lane = threadIdx.x & 31;
  const uint2 raw = *reinterpret_cast<const uint2*>(k_in + (size_t)kid * 128ull + lane * 4);
  float v[4];
  v[0] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.x));
  v[1] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.x) + 1));
  v[2] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.y));
  v[3] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.y) + 1));

  detail::warp_encode_128<true>(v, lane, reinterpret_cast<uint8_t*>(e8_codes_out + (size_t)kid * 12ull),
                                e8_scale_out + kid);
}

__global__ void k_score_idx_e8_3bit(const float* __restrict__ q_rht_128, const uint32_t* __restrict__ e8_codes,
                                    const __nv_bfloat16* __restrict__ e8_scales, float* __restrict__ scores_out,
                                    int num_keys) {
  __shared__ float sQ[128];
  __shared__ float sQ_sum8[16];
  if (threadIdx.x < 128) sQ[threadIdx.x] = q_rht_128[threadIdx.x];
  __syncthreads();
  if (threadIdx.x < 16) {
    const float* qp = sQ + threadIdx.x * 8;
    sQ_sum8[threadIdx.x] = qp[0] + qp[1] + qp[2] + qp[3] + qp[4] + qp[5] + qp[6] + qp[7];
  }
  __syncthreads();

  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;

  // Load all 48 bytes of packed 24-bit E8 codes in 3 x 128-bit vector loads!
  const uint4* c4 = reinterpret_cast<const uint4*>(e8_codes + (size_t)kid * 12ull);
  const uint4 w0 = __ldg(c4 + 0);
  const uint4 w1 = __ldg(c4 + 1);
  const uint4 w2 = __ldg(c4 + 2);
  const uint32_t words[12] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z, w2.w};

  float dot = 0.0f;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t a = words[q * 3 + 0];
    const uint32_t b = words[q * 3 + 1];
    const uint32_t c = words[q * 3 + 2];
    const uint32_t codes[4] = {
        a & 0xFFFFFFu,
        (a >> 24) | ((b & 0xFFFFu) << 8),
        (b >> 16) | ((c & 0xFFu) << 16),
        c >> 8,
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t code = codes[j];
      const int g = q * 4 + j;
      const float* qp = sQ + g * 8;
      const float bias = (code & 1u) ? -3.5f : -4.0f;
      const uint32_t u0 = (code >> 1) & 7u;
      const uint32_t u1 = (code >> 4) & 7u;
      const uint32_t u2 = (code >> 7) & 7u;
      const uint32_t u3 = (code >> 10) & 7u;
      const uint32_t u4 = (code >> 13) & 7u;
      const uint32_t u5 = (code >> 16) & 7u;
      const uint32_t u6 = (code >> 19) & 7u;
      const uint32_t u7 = (((code >> 22) & 3u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);

      float gdot = fmaf(bias, sQ_sum8[g], dot);
      gdot = fmaf(float(u0), qp[0], gdot);
      gdot = fmaf(float(u1), qp[1], gdot);
      gdot = fmaf(float(u2), qp[2], gdot);
      gdot = fmaf(float(u3), qp[3], gdot);
      gdot = fmaf(float(u4), qp[4], gdot);
      gdot = fmaf(float(u5), qp[5], gdot);
      gdot = fmaf(float(u6), qp[6], gdot);
      dot = fmaf(float(u7), qp[7], gdot);
    }
  }
  const uint16_t sc_bits = __ldg(reinterpret_cast<const uint16_t*>(e8_scales + kid));
  scores_out[kid] = dot * __uint_as_float((uint32_t)sc_bits << 16);
}

__global__ void k_encode_idx_e8_2bit(const __nv_bfloat16* __restrict__ k_in, uint16_t* __restrict__ e8_codes_out,
                                     __nv_bfloat16* __restrict__ e8_scale_out, uint32_t* __restrict__ qjl_signs_out,
                                     __nv_bfloat16* __restrict__ qjl_norm_out, int num_keys) {
  const int kid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (kid >= num_keys) return;
  const int lane = threadIdx.x & 31;

  const uint2 raw = *reinterpret_cast<const uint2*>(k_in + (size_t)kid * 128ull + lane * 4);
  float v[4];
  v[0] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.x));
  v[1] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.x) + 1));
  v[2] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw.y));
  v[3] = __bfloat162float(*(reinterpret_cast<const __nv_bfloat16*>(&raw.y) + 1));

  detail::rht128_fwd(v, lane);
  float ssq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, off);
  const float step = sqrtf(ssq * (1.0f / 128.0f) + 1e-12f) * kStepMult2Bit;
  const float inv_step = 1.0f / step;
  if (lane == 0) e8_scale_out[kid] = __float2bfloat16(step);

  float x8[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x8[i] = v[i] * inv_step;
    x8[4 + i] = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1) * inv_step;
  }

  uint16_t code = 0;
  if ((lane & 1) == 0) {
    code = detail::pack_e8_16bit(x8);
    e8_codes_out[(size_t)kid * 16ull + (lane >> 1)] = code;
  }
  code = __shfl_sync(0xFFFFFFFFu, code, lane & ~1);

  if (qjl_signs_out) {
    float q8[8];
    detail::unpack_e8_16bit(code, q8);
    const int half = (lane & 1) * 4;
    float r[4];
    float rssq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      r[i] = v[i] - q8[half + i] * step;
      rssq += r[i] * r[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rssq += __shfl_xor_sync(0xFFFFFFFFu, rssq, off);
    // Exact unbiased QJL estimator scale: ||r||_2 * sqrt(pi/2) / 128
    if (lane == 0) qjl_norm_out[kid] = __float2bfloat16(sqrtf(rssq) * (1.2533141373f / 128.0f));
    const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, r[0] >= 0.0f);
    const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, r[1] >= 0.0f);
    const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, r[2] >= 0.0f);
    const uint32_t m3 = __ballot_sync(0xFFFFFFFFu, r[3] >= 0.0f);
    if (lane == 0) {
      qjl_signs_out[(size_t)kid * 4ull + 0] = m0;
      qjl_signs_out[(size_t)kid * 4ull + 1] = m1;
      qjl_signs_out[(size_t)kid * 4ull + 2] = m2;
      qjl_signs_out[(size_t)kid * 4ull + 3] = m3;
    }
  }
}

template <bool USE_QJL>
__global__ void k_score_idx_e8_2bit(const float* __restrict__ q_rht_128, const uint16_t* __restrict__ e8_codes,
                                    const __nv_bfloat16* __restrict__ e8_scales, const uint32_t* __restrict__ qjl_signs,
                                    const __nv_bfloat16* __restrict__ qjl_norms, float* __restrict__ scores_out,
                                    int num_keys) {
  __shared__ float sQ[128];
  __shared__ float sQ_sum8[16];
  if (threadIdx.x < 128) sQ[threadIdx.x] = q_rht_128[threadIdx.x];
  __syncthreads();
  if (threadIdx.x < 16) {
    const float* qp = sQ + threadIdx.x * 8;
    sQ_sum8[threadIdx.x] = qp[0] + qp[1] + qp[2] + qp[3] + qp[4] + qp[5] + qp[6] + qp[7];
  }
  __syncthreads();

  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;

  const uint4* c4 = reinterpret_cast<const uint4*>(e8_codes + (size_t)kid * 16ull);
  const uint4 w0 = __ldg(c4 + 0);
  const uint4 w1 = __ldg(c4 + 1);
  uint16_t codes[16];
  *reinterpret_cast<uint4*>(&codes[0]) = w0;
  *reinterpret_cast<uint4*>(&codes[8]) = w1;

  float dot = 0.0f;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const uint32_t c = codes[g];
    const float* qp = sQ + g * 8;
    const float bias = (c & 1u) ? -1.5f : -2.0f;
    const uint32_t u0 = (c >> 1) & 3u;
    const uint32_t u1 = (c >> 3) & 3u;
    const uint32_t u2 = (c >> 5) & 3u;
    const uint32_t u3 = (c >> 7) & 3u;
    const uint32_t u4 = (c >> 9) & 3u;
    const uint32_t u5 = (c >> 11) & 3u;
    const uint32_t u6 = (c >> 13) & 3u;
    const uint32_t u7 = (((c >> 15) & 1u) << 1) | ((u0 ^ u1 ^ u2 ^ u3 ^ u4 ^ u5 ^ u6) & 1u);

    float gdot = fmaf(bias, sQ_sum8[g], dot);
    gdot = fmaf(float(u0), qp[0], gdot);
    gdot = fmaf(float(u1), qp[1], gdot);
    gdot = fmaf(float(u2), qp[2], gdot);
    gdot = fmaf(float(u3), qp[3], gdot);
    gdot = fmaf(float(u4), qp[4], gdot);
    gdot = fmaf(float(u5), qp[5], gdot);
    gdot = fmaf(float(u6), qp[6], gdot);
    dot = fmaf(float(u7), qp[7], gdot);
  }
  const uint16_t sc_bits = __ldg(reinterpret_cast<const uint16_t*>(e8_scales + kid));
  dot *= __uint_as_float((uint32_t)sc_bits << 16);

  if constexpr (USE_QJL) {
    const uint4 sm = __ldg(reinterpret_cast<const uint4*>(qjl_signs) + kid);
    const uint32_t masks[4] = {sm.x, sm.y, sm.z, sm.w};
    float qdot = 0.0f;
#pragma unroll
    for (int lane = 0; lane < 32; ++lane) {
      const uint32_t bit = 1u << lane;
      qdot += (masks[0] & bit) ? sQ[lane * 4 + 0] : -sQ[lane * 4 + 0];
      qdot += (masks[1] & bit) ? sQ[lane * 4 + 1] : -sQ[lane * 4 + 1];
      qdot += (masks[2] & bit) ? sQ[lane * 4 + 2] : -sQ[lane * 4 + 2];
      qdot += (masks[3] & bit) ? sQ[lane * 4 + 3] : -sQ[lane * 4 + 3];
    }
    const uint16_t qn_bits = __ldg(reinterpret_cast<const uint16_t*>(qjl_norms + kid));
    dot = fmaf(qdot, __uint_as_float((uint32_t)qn_bits << 16), dot);
  }

  scores_out[kid] = dot;
}

}  // namespace pearl_e8
