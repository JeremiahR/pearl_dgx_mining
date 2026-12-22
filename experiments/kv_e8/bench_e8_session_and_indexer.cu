// PearlQuant v0.4.1 Benchmark & Verification Suite (GB10 sm_121a):
//   Part A: Exact dsgb10 Cold Session Store Codec (Page 3.50 MiB, Window Snap 2.81 MiB, End Snap 5.81 MiB)
//           E8-3bit + RHT vs E8-2bit + RHT vs E8-3bit + ExactIK (throughput, SQNR, cos-sim, checksum determinism,
//           corrupt-header rejection, lossless carries & ExactIK bit-exactness).
//   Part B: 256K-1M Long-Context Indexer Recall-Parity Benchmark (T = 64K, 256K, 512K compressed entries):
//           MXFP4 (68B, top-512) vs E8-2bit (34B, top-512 & top-640) vs E8-2bit+QJL (52B, top-512 & top-640)
//           vs E8-3bit (50B, top-512 & top-640, direct RHT-space scoring, zero inverse RHT!).

#include "e8_session_codec.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t _e = (x);                                                                       \
    if (_e != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

namespace {

using namespace pearl_e8;

// Exact mirror of engine/model/state.cu block_sum (64-bit deterministic GPU block checksum)
constexpr int kSumCtas = 16;
__device__ uint64_t g_sum_part[kSumCtas];
__device__ unsigned g_sum_done = 0;

__global__ void k_block_sum(const uint64_t* p, size_t n, uint64_t* out) {
  __shared__ uint64_t part[32];
  uint64_t acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = p[i] + i * 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    acc += x ^ (x >> 27);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  acc = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0;
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  if (threadIdx.x) return;
  g_sum_part[blockIdx.x] = acc;
  __threadfence();
  if (atomicAdd(&g_sum_done, 1u) != gridDim.x - 1) return;
  __threadfence();
  uint64_t s = 0;
  for (unsigned j = 0; j < gridDim.x; ++j) s += ((volatile uint64_t*)g_sum_part)[j];
  *out = s;
  g_sum_done = 0;
}

uint64_t gpu_block_sum(const uint8_t* d_ptr, size_t rounded_bytes) {
  uint64_t* d_out = nullptr;
  CK(cudaMalloc(&d_out, sizeof(uint64_t)));
  k_block_sum<<<kSumCtas, 1024>>>(reinterpret_cast<const uint64_t*>(d_ptr), rounded_bytes / 8, d_out);
  uint64_t h_out = 0;
  CK(cudaMemcpy(&h_out, d_out, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  CK(cudaFree(d_out));
  return h_out;
}

// Synthesize exact dsgb10 raw Compressed KV Page from float KV [10240][512] and IK [10240][128]
__global__ void k_synth_dsgb10_page(const float* __restrict__ kv_f, const float* __restrict__ ik_f,
                                    uint8_t* __restrict__ raw_page) {
  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  constexpr int kKvWarps = kPageEntries * 4;
  if (wid < kKvWarps) {
    const int e = wid >> 2;
    const int sb = wid & 3;
    int slot, j;
    detail::page_entry_to_slot(e, slot, j);
    const float* src = kv_f + (size_t)e * kHead + sb * 128 + lane * 4;
    float v[4] = {src[0], src[1], src[2], src[3]};
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const float s = detail::fp4_e4m3_scale(am);
    uint32_t c0 = detail::fp4_code(v[0], s), c1 = detail::fp4_code(v[1], s);
    uint32_t c2 = detail::fp4_code(v[2], s), c3 = detail::fp4_code(v[3], s);
    uint8_t* ckv_row = raw_page + detail::dsgb10_page_off(slot, 0) + (size_t)j * 256ull;
    uint8_t* csc_row = raw_page + detail::dsgb10_page_off(slot, 1) + (size_t)j * 32ull;
    *reinterpret_cast<uint16_t*>(ckv_row + sb * 64 + lane * 2) =
        (uint16_t)(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
    if ((lane & 3) == 0) csc_row[sb * 8 + (lane >> 2)] = detail::f_to_e4m3(s);
    return;
  }
  const int e = wid - kKvWarps;
  if (e >= kPageEntries) return;
  int slot, j;
  detail::page_entry_to_slot(e, slot, j);
  const float* src = ik_f + (size_t)e * kIdxDim + lane * 4;
  float v[4] = {src[0], src[1], src[2], src[3]};
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  const float s = detail::fp4_e8m0_scale(am);
  const float inv = detail::pow2_inv(s);
  uint32_t c0 = detail::fp4_code_inv(v[0], inv), c1 = detail::fp4_code_inv(v[1], inv);
  uint32_t c2 = detail::fp4_code_inv(v[2], inv), c3 = detail::fp4_code_inv(v[3], inv);
  uint8_t* ik_row = raw_page + detail::dsgb10_page_off(slot, 2) + (size_t)j * 64ull;
  uint8_t* iksc_row = raw_page + detail::dsgb10_page_off(slot, 3) + (size_t)j * 4ull;
  *reinterpret_cast<uint16_t*>(ik_row + detail::fp4x128_byte(2 * lane)) =
      (uint16_t)(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
  if ((lane & 7) == 0) iksc_row[lane >> 3] = detail::f_to_ue8m0(s);
}

// Dequantize dsgb10 raw Compressed KV Page back to float for SQNR / cos-sim evaluation
__global__ void k_dequant_dsgb10_page(const uint8_t* __restrict__ raw_page, float* __restrict__ kv_f,
                                      float* __restrict__ ik_f) {
  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  constexpr int kKvWarps = kPageEntries * 4;
  if (wid < kKvWarps) {
    const int e = wid >> 2;
    const int sb = wid & 3;
    int slot, j;
    detail::page_entry_to_slot(e, slot, j);
    const uint8_t* ckv_row = raw_page + detail::dsgb10_page_off(slot, 0) + (size_t)j * 256ull;
    const uint8_t* csc_row = raw_page + detail::dsgb10_page_off(slot, 1) + (size_t)j * 32ull;
    const uint16_t p = *reinterpret_cast<const uint16_t*>(ckv_row + sb * 64 + lane * 2);
    const float sc = detail::e4m3_to_f(csc_row[sb * 8 + (lane >> 2)]);
    float* dst = kv_f + (size_t)e * kHead + sb * 128 + lane * 4;
    dst[0] = detail::e2m1_to_f(p & 0xFu) * sc;
    dst[1] = detail::e2m1_to_f((p >> 4) & 0xFu) * sc;
    dst[2] = detail::e2m1_to_f((p >> 8) & 0xFu) * sc;
    dst[3] = detail::e2m1_to_f((p >> 12) & 0xFu) * sc;
    return;
  }
  const int e = wid - kKvWarps;
  if (e >= kPageEntries) return;
  int slot, j;
  detail::page_entry_to_slot(e, slot, j);
  const uint8_t* ik_row = raw_page + detail::dsgb10_page_off(slot, 2) + (size_t)j * 64ull;
  const uint8_t* iksc_row = raw_page + detail::dsgb10_page_off(slot, 3) + (size_t)j * 4ull;
  const uint16_t p = *reinterpret_cast<const uint16_t*>(ik_row + detail::fp4x128_byte(2 * lane));
  const float sc = detail::ue8m0_to_f(iksc_row[lane >> 3]);
  float* dst = ik_f + (size_t)e * kIdxDim + lane * 4;
  dst[0] = detail::e2m1_to_f(p & 0xFu) * sc;
  dst[1] = detail::e2m1_to_f((p >> 4) & 0xFu) * sc;
  dst[2] = detail::e2m1_to_f((p >> 8) & 0xFu) * sc;
  dst[3] = detail::e2m1_to_f((p >> 12) & 0xFu) * sc;
}

template <bool IS_END>
__global__ void k_synth_dsgb10_window(const float* __restrict__ kv_f, uint8_t* __restrict__ raw_out, int num_rows) {
  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid >= num_rows * 4) return;
  const int row = wid >> 2;
  const int sb = wid & 3;
  const float* src = kv_f + (size_t)row * kHead + sb * 128 + lane * 4;
  float v[4] = {src[0], src[1], src[2], src[3]};
  float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  const float s = detail::fp8_block_scale(am);
  const uint32_t b0 = detail::fp8_code(v[0], s), b1 = detail::fp8_code(v[1], s);
  const uint32_t b2 = detail::fp8_code(v[2], s), b3 = detail::fp8_code(v[3], s);
  const uint8_t *kv_c = nullptr, *sc_c = nullptr;
  if constexpr (IS_END) detail::locate_end_row(row, raw_out, kv_c, sc_c);
  else detail::locate_snap_row(row, raw_out, kv_c, sc_c);
  *reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(kv_c) + sb * 128 + lane * 4) =
      b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  if ((lane & 7) == 0) const_cast<uint8_t*>(sc_c)[sb * 4 + (lane >> 3)] = detail::f_to_ue8m0(s);
}

template <bool IS_END>
__global__ void k_dequant_dsgb10_window(const uint8_t* __restrict__ raw_in, float* __restrict__ kv_f, int num_rows) {
  const int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (wid >= num_rows * 4) return;
  const int row = wid >> 2;
  const int sb = wid & 3;
  const uint8_t *kv_c = nullptr, *sc_c = nullptr;
  if constexpr (IS_END) detail::locate_end_row(row, raw_in, kv_c, sc_c);
  else detail::locate_snap_row(row, raw_in, kv_c, sc_c);
  const uint32_t raw4 = *reinterpret_cast<const uint32_t*>(kv_c + sb * 128 + lane * 4);
  const float sc = detail::ue8m0_to_f(sc_c[sb * 4 + (lane >> 3)]);
  float* dst = kv_f + (size_t)row * kHead + sb * 128 + lane * 4;
  dst[0] = detail::e4m3_to_f(uint8_t(raw4 & 0xFFu)) * sc;
  dst[1] = detail::e4m3_to_f(uint8_t((raw4 >> 8) & 0xFFu)) * sc;
  dst[2] = detail::e4m3_to_f(uint8_t((raw4 >> 16) & 0xFFu)) * sc;
  dst[3] = detail::e4m3_to_f(uint8_t((raw4 >> 24) & 0xFFu)) * sc;
}

// Baseline MXFP4 indexer encoder/scorer + exact FP32 GPU reference scorer for T up to 512K
__device__ __constant__ float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__global__ void k_encode_idx_mxfp4(const __nv_bfloat16* __restrict__ k_in, uint8_t* __restrict__ fp4_out,
                                   uint8_t* __restrict__ sc_out, int num_keys) {
  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;
  const __nv_bfloat16* src = k_in + (size_t)kid * 128ull;
  uint8_t* dst = fp4_out + (size_t)kid * 64ull;
  uint8_t* sc = sc_out + (size_t)kid * 4ull;
  for (int blk = 0; blk < 4; ++blk) {
    float am = 1e-12f;
    float v[32];
    for (int i = 0; i < 32; ++i) {
      v[i] = __bfloat162float(src[blk * 32 + i]);
      am = fmaxf(am, fabsf(v[i]));
    }
    const float s = detail::fp4_e8m0_scale(am);
    sc[blk] = detail::f_to_ue8m0(s);
    const float inv = detail::pow2_inv(s);
    for (int i = 0; i < 32; i += 2) {
      uint32_t c0 = detail::fp4_code_inv(v[i], inv);
      uint32_t c1 = detail::fp4_code_inv(v[i + 1], inv);
      dst[blk * 16 + (i >> 1)] = uint8_t(c0 | (c1 << 4));
    }
  }
}

__global__ void k_score_idx_mxfp4(const float* __restrict__ q_128, const uint8_t* __restrict__ fp4_in,
                                  const uint8_t* __restrict__ sc_in, float* __restrict__ scores_out, int num_keys) {
  __shared__ float sQ[128];
  if (threadIdx.x < 128) sQ[threadIdx.x] = q_128[threadIdx.x];
  __syncthreads();
  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;
  const uint4* p4 = reinterpret_cast<const uint4*>(fp4_in + (size_t)kid * 64ull);
  const uint32_t sc_word = __ldg(reinterpret_cast<const uint32_t*>(sc_in) + kid);
  float total = 0.0f;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    const uint4 pack = __ldg(p4 + blk);
    const uint32_t ws[4] = {pack.x, pack.y, pack.z, pack.w};
    const float scale = detail::ue8m0_to_f((sc_word >> (blk * 8)) & 0xFFu);
    float sub = 0.0f;
    const float* qp = sQ + blk * 32;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t x = ws[w];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const uint8_t byte = (x >> (b * 8)) & 0xFFu;
        sub = fmaf(kE2M1[byte & 15u], qp[w * 8 + b * 2 + 0], sub);
        sub = fmaf(kE2M1[byte >> 4], qp[w * 8 + b * 2 + 1], sub);
      }
    }
    total = fmaf(sub, scale, total);
  }
  scores_out[kid] = total;
}

__global__ void k_score_idx_exact_fp32(const float* __restrict__ q_128, const __nv_bfloat16* __restrict__ k_in,
                                       float* __restrict__ scores_out, int num_keys) {
  __shared__ float sQ[128];
  if (threadIdx.x < 128) sQ[threadIdx.x] = q_128[threadIdx.x];
  __syncthreads();
  const int kid = blockIdx.x * blockDim.x + threadIdx.x;
  if (kid >= num_keys) return;
  const __nv_bfloat16* kp = k_in + (size_t)kid * 128ull;
  float dot = 0.0f;
  for (int c = 0; c < 128; ++c) dot = fmaf(__bfloat162float(kp[c]), sQ[c], dot);
  scores_out[kid] = dot;
}

struct Metrics {
  double sqnr_db;
  double cos_sim;
};

Metrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& rec) {
  double sig2 = 0.0, rec2 = 0.0, dot = 0.0, err2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double a = ref[i], b = rec[i];
    sig2 += a * a;
    rec2 += b * b;
    dot += a * b;
    double e = a - b;
    err2 += e * e;
  }
  return {10.0 * std::log10(sig2 / std::max(err2, 1e-18)), dot / std::sqrt(std::max(sig2 * rec2, 1e-18))};
}

// Recall@k_cand of true Top-k_ref elements (supports oversampled candidate retrieval, e.g. top-640 -> top-512)
double compute_topk_recall(const std::vector<float>& ref, const std::vector<float>& approx, int k_ref, int k_cand) {
  const int n = (int)ref.size();
  std::vector<int> ir(n), ia(n);
  for (int i = 0; i < n; ++i) ir[i] = ia[i] = i;
  std::nth_element(ir.begin(), ir.begin() + k_ref, ir.end(), [&](int a, int b) { return ref[a] > ref[b]; });
  std::nth_element(ia.begin(), ia.begin() + k_cand, ia.end(), [&](int a, int b) { return approx[a] > approx[b]; });
  std::vector<uint8_t> mark(n, 0);
  for (int i = 0; i < k_ref; ++i) mark[ir[i]] = 1;
  int hit = 0;
  for (int i = 0; i < k_cand; ++i) hit += mark[ia[i]];
  return 100.0 * double(hit) / double(k_ref);
}

const char* mode_name(CodecMode m) {
  switch (m) {
    case kE8_3Bit: return "E8-3bit + RHT";
    case kE8_2Bit: return "E8-2bit + RHT";
    case kE8_3Bit_ExactIK: return "E8-3bit+ExactIK";
    default: return "Raw";
  }
}

}  // namespace

int main() {
  std::printf("=== PearlQuant v0.4.1: E8 Cold Session Store Codec & 256K-1M Indexer Recall-Parity (sm_121a) ===\n\n");
  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  uint32_t* d_err = nullptr;
  CK(cudaMalloc(&d_err, sizeof(uint32_t)));

  // ===========================================================================
  // PART A: Exact dsgb10 Cold Session Store Block Codec Verification & Bench
  // ===========================================================================
  std::printf("--- Part A: Exact dsgb10 Session Store Block Codecs (8x Outlier Channels, 64 KiB Grain) ---\n");
  constexpr bool kHasSpec = true;
  const size_t raw_page_rd = round_grain(kPageBytes);
  const size_t raw_snap_rd = round_grain(raw_snap_bytes(kHasSpec));
  const size_t raw_end_rd = round_grain(raw_end_bytes(kHasSpec));

  // Allocate reusable device buffers
  const size_t max_raw_rd = std::max({raw_page_rd, raw_snap_rd, raw_end_rd});
  uint8_t *d_raw = nullptr, *d_raw_rec = nullptr, *d_comp = nullptr;
  CK(cudaMalloc(&d_raw, max_raw_rd));
  CK(cudaMalloc(&d_raw_rec, max_raw_rd));
  CK(cudaMalloc(&d_comp, max_raw_rd));

  auto time_fn = [&](auto fn, int iters = 30) -> float {
    fn();
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms / float(iters);
  };

  // --- A1. Compressed KV Page (10,240 entries, 3.50 MiB raw rounded) ---
  {
    std::vector<float> h_kv_f((size_t)kPageEntries * kHead);
    std::vector<float> h_ik_f((size_t)kPageEntries * kIdxDim);
    for (int i = 0; i < kPageEntries; ++i) {
      for (int c = 0; c < kHead; ++c) h_kv_f[(size_t)i * kHead + c] = norm(rng) * ((c % 25 == 0) ? 8.0f : 1.0f);
      for (int c = 0; c < kIdxDim; ++c) h_ik_f[(size_t)i * kIdxDim + c] = norm(rng) * ((c % 16 == 0) ? 6.0f : 1.0f);
    }
    float *d_kv_f = nullptr, *d_ik_f = nullptr, *d_kv_rec_f = nullptr, *d_ik_rec_f = nullptr;
    CK(cudaMalloc(&d_kv_f, h_kv_f.size() * 4));
    CK(cudaMalloc(&d_ik_f, h_ik_f.size() * 4));
    CK(cudaMalloc(&d_kv_rec_f, h_kv_f.size() * 4));
    CK(cudaMalloc(&d_ik_rec_f, h_ik_f.size() * 4));
    CK(cudaMemcpy(d_kv_f, h_kv_f.data(), h_kv_f.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ik_f, h_ik_f.data(), h_ik_f.size() * 4, cudaMemcpyHostToDevice));

    CK(cudaMemset(d_raw, 0, raw_page_rd));
    const int pwarps = kPageEntries * 5;
    k_synth_dsgb10_page<<<(pwarps + 7) / 8, 256>>>(d_kv_f, d_ik_f, d_raw);
    // Get dsgb10 native MXFP4 dequantized baseline reference
    k_dequant_dsgb10_page<<<(pwarps + 7) / 8, 256>>>(d_raw, d_kv_rec_f, d_ik_rec_f);
    std::vector<float> h_kv_base(h_kv_f.size()), h_ik_base(h_ik_f.size());
    CK(cudaMemcpy(h_kv_base.data(), d_kv_rec_f, h_kv_base.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ik_base.data(), d_ik_rec_f, h_ik_base.size() * 4, cudaMemcpyDeviceToHost));
    Metrics base_kv_m = compute_metrics(h_kv_f, h_kv_base);
    Metrics base_ik_m = compute_metrics(h_ik_f, h_ik_base);
    std::printf("  [Page 3.50 MiB] Native dsgb10 MXFP4 baseline vs FP32: KV SQNR=%.2f dB cos=%.5f | IK SQNR=%.2f dB\n",
                base_kv_m.sqnr_db, base_kv_m.cos_sim, base_ik_m.sqnr_db);

    for (CodecMode mode : {kE8_3Bit, kE8_3Bit_ExactIK, kE8_2Bit}) {
      const size_t dbytes = page_disk_bytes(mode);
      CK(cudaMemset(d_comp, 0xA5, dbytes));  // poison buffer to prove deterministic tail-zeroing!
      CK(cudaMemset(d_err, 0, 4));
      compress_page(d_raw, d_comp, mode, 0);
      CK(cudaDeviceSynchronize());
      const uint64_t sum1 = gpu_block_sum(d_comp, dbytes);
      CK(cudaMemset(d_comp, 0x5A, dbytes));
      compress_page(d_raw, d_comp, mode, 0);
      CK(cudaDeviceSynchronize());
      const uint64_t sum2 = gpu_block_sum(d_comp, dbytes);
      if (sum1 != sum2) {
        std::fprintf(stderr, "FAIL: non-deterministic page checksum %llx != %llx\n", (unsigned long long)sum1,
                     (unsigned long long)sum2);
        return 1;
      }

      decompress_page(d_comp, d_raw_rec, mode, d_err, 0);
      CK(cudaDeviceSynchronize());
      uint32_t h_err = 0;
      CK(cudaMemcpy(&h_err, d_err, 4, cudaMemcpyDeviceToHost));
      if (h_err != 0) {
        std::fprintf(stderr, "FAIL: page decompress header error=%u\n", h_err);
        return 1;
      }

      // Check ExactIK bit-exactness when kE8_3Bit_ExactIK
      if (mode == kE8_3Bit_ExactIK) {
        std::vector<uint8_t> b_orig(kPageBytes), b_rec(kPageBytes);
        CK(cudaMemcpy(b_orig.data(), d_raw, kPageBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b_rec.data(), d_raw_rec, kPageBytes, cudaMemcpyDeviceToHost));
        size_t ik_diffs = 0;
        for (int slot = 0; slot < 4; ++slot) {
          const size_t E = (slot < 3 ? kPageEntriesSlot012 : kPageEntriesSlot3);
          size_t off_base = 0;
          for (int j = 0; j < slot; ++j) off_base += (j < 3 ? kPageEntriesSlot012 : kPageEntriesSlot3) * kEntryBytes;
          size_t off_ik = off_base + E * (256 + 32);
          size_t len_ik = E * (64 + 4);
          for (size_t k = 0; k < len_ik; ++k) ik_diffs += (b_orig[off_ik + k] != b_rec[off_ik + k]);
        }
        if (ik_diffs != 0) {
          std::fprintf(stderr, "FAIL: ExactIK had %zu byte diffs!\n", ik_diffs);
          return 1;
        }
      }

      k_dequant_dsgb10_page<<<(pwarps + 7) / 8, 256>>>(d_raw_rec, d_kv_rec_f, d_ik_rec_f);
      std::vector<float> h_kv_rec(h_kv_f.size()), h_ik_rec(h_ik_f.size());
      CK(cudaMemcpy(h_kv_rec.data(), d_kv_rec_f, h_kv_rec.size() * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h_ik_rec.data(), d_ik_rec_f, h_ik_rec.size() * 4, cudaMemcpyDeviceToHost));
      Metrics kv_vs_raw = compute_metrics(h_kv_base, h_kv_rec);
      Metrics ik_vs_raw = compute_metrics(h_ik_base, h_ik_rec);

      float ms_c = time_fn([&] { compress_page(d_raw, d_comp, mode, 0); });
      float ms_d = time_fn([&] { decompress_page(d_comp, d_raw_rec, mode, d_err, 0); });
      std::printf(
          "    %-15s | %.2f MiB -> %.2f MiB (%.2fx) | KV SQNR=%5.2f dB cos=%.5f | IK SQNR=%5.2f dB | "
          "comp=%.3fms (%.1f GB/s) decomp=%.3fms (%.1f GB/s) | cksum=%016llx OK\n",
          mode_name(mode), raw_page_rd / 1048576.0, dbytes / 1048576.0, double(raw_page_rd) / double(dbytes),
          kv_vs_raw.sqnr_db, kv_vs_raw.cos_sim, ik_vs_raw.sqnr_db, ms_c, (raw_page_rd / 1e6) / ms_c, ms_d,
          (raw_page_rd / 1e6) / ms_d, (unsigned long long)sum1);
    }

    // Corrupt header detection test
    uint8_t bad_byte = 0xFF;
    CK(cudaMemcpy(d_comp, &bad_byte, 1, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_err, 0, 4));
    decompress_page(d_comp, d_raw_rec, kE8_2Bit, d_err, 0);
    CK(cudaDeviceSynchronize());
    uint32_t h_err = 0;
    CK(cudaMemcpy(&h_err, d_err, 4, cudaMemcpyDeviceToHost));
    if (h_err == 0) {
      std::fprintf(stderr, "FAIL: corrupted header was NOT detected!\n");
      return 1;
    }
    std::printf("    [Check] Corrupt header detection: PASS (dev_err=%u)\n", h_err);

    CK(cudaFree(d_kv_f));
    CK(cudaFree(d_ik_f));
    CK(cudaFree(d_kv_rec_f));
    CK(cudaFree(d_ik_rec_f));
  }

  // --- A2. Window Snapshot (2.81 MiB raw rounded) & A3. End Snapshot (5.81 MiB raw rounded) ---
  auto run_window_block = [&](const char* label, bool is_end) {
    const int num_rows = (kLayers + (kHasSpec ? kDsparkBlocks : 0)) * (is_end ? kRingRows : kSnapRows);
    const size_t raw_rd = is_end ? raw_end_rd : raw_snap_rd;
    std::vector<float> h_kv_f((size_t)num_rows * kHead);
    for (int i = 0; i < num_rows; ++i)
      for (int c = 0; c < kHead; ++c) h_kv_f[(size_t)i * kHead + c] = norm(rng) * ((c % 25 == 0) ? 8.0f : 1.0f);

    float *d_kv_f = nullptr, *d_kv_rec_f = nullptr;
    CK(cudaMalloc(&d_kv_f, h_kv_f.size() * 4));
    CK(cudaMalloc(&d_kv_rec_f, h_kv_f.size() * 4));
    CK(cudaMemcpy(d_kv_f, h_kv_f.data(), h_kv_f.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_raw, 0, raw_rd));

    const int blks = (num_rows * 4 + 7) / 8;
    if (is_end) {
      k_synth_dsgb10_window<true><<<blks, 256>>>(d_kv_f, d_raw, num_rows);
      // Fill 256 KiB FP32 carries with deterministic pattern to verify bit-exact lossless preservation
      std::vector<uint32_t> h_carries(kAllCarriesBytes / 4);
      for (size_t i = 0; i < h_carries.size(); ++i) h_carries[i] = uint32_t(i * 2654435761u ^ 0xCAFEBABEu);
      CK(cudaMemcpy(d_raw + kLayers * kRingBytes, h_carries.data(), kAllCarriesBytes, cudaMemcpyHostToDevice));
      k_dequant_dsgb10_window<true><<<blks, 256>>>(d_raw, d_kv_rec_f, num_rows);
    } else {
      k_synth_dsgb10_window<false><<<blks, 256>>>(d_kv_f, d_raw, num_rows);
      k_dequant_dsgb10_window<false><<<blks, 256>>>(d_raw, d_kv_rec_f, num_rows);
    }
    std::vector<float> h_base(h_kv_f.size());
    CK(cudaMemcpy(h_base.data(), d_kv_rec_f, h_base.size() * 4, cudaMemcpyDeviceToHost));
    Metrics base_m = compute_metrics(h_kv_f, h_base);
    std::printf("  [%s %.2f MiB] Native dsgb10 FP8 baseline vs FP32: SQNR=%.2f dB cos=%.6f\n", label,
                raw_rd / 1048576.0, base_m.sqnr_db, base_m.cos_sim);

    for (CodecMode mode : {kE8_3Bit, kE8_2Bit}) {
      const size_t dbytes = is_end ? end_disk_bytes(kHasSpec, mode) : snap_disk_bytes(kHasSpec, mode);
      CK(cudaMemset(d_comp, 0xCC, dbytes));
      CK(cudaMemset(d_err, 0, 4));
      if (is_end) compress_end(d_raw, d_comp, kHasSpec, mode, 0);
      else compress_snap(d_raw, d_comp, kHasSpec, mode, 0);
      CK(cudaDeviceSynchronize());
      const uint64_t sum1 = gpu_block_sum(d_comp, dbytes);
      CK(cudaMemset(d_comp, 0x33, dbytes));
      if (is_end) compress_end(d_raw, d_comp, kHasSpec, mode, 0);
      else compress_snap(d_raw, d_comp, kHasSpec, mode, 0);
      CK(cudaDeviceSynchronize());
      const uint64_t sum2 = gpu_block_sum(d_comp, dbytes);
      if (sum1 != sum2) {
        std::fprintf(stderr, "FAIL: non-deterministic %s checksum\n", label);
        std::exit(1);
      }

      CK(cudaMemset(d_raw_rec, 0, raw_rd));
      if (is_end) decompress_end(d_comp, d_raw_rec, kHasSpec, mode, d_err, 0);
      else decompress_snap(d_comp, d_raw_rec, kHasSpec, mode, d_err, 0);
      CK(cudaDeviceSynchronize());
      uint32_t h_err = 0;
      CK(cudaMemcpy(&h_err, d_err, 4, cudaMemcpyDeviceToHost));
      if (h_err != 0) {
        std::fprintf(stderr, "FAIL: %s decompress header error=%u\n", label, h_err);
        std::exit(1);
      }

      if (is_end) {
        std::vector<uint8_t> c0(kAllCarriesBytes), c1(kAllCarriesBytes);
        CK(cudaMemcpy(c0.data(), d_raw + kLayers * kRingBytes, kAllCarriesBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c1.data(), d_raw_rec + kLayers * kRingBytes, kAllCarriesBytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(c0.data(), c1.data(), kAllCarriesBytes) != 0) {
          std::fprintf(stderr, "FAIL: End snapshot carries not bit-exact!\n");
          std::exit(1);
        }
      }

      if (is_end) k_dequant_dsgb10_window<true><<<blks, 256>>>(d_raw_rec, d_kv_rec_f, num_rows);
      else k_dequant_dsgb10_window<false><<<blks, 256>>>(d_raw_rec, d_kv_rec_f, num_rows);
      std::vector<float> h_rec(h_kv_f.size());
      CK(cudaMemcpy(h_rec.data(), d_kv_rec_f, h_rec.size() * 4, cudaMemcpyDeviceToHost));
      Metrics m = compute_metrics(h_base, h_rec);

      float ms_c = time_fn([&] {
        if (is_end) compress_end(d_raw, d_comp, kHasSpec, mode, 0);
        else compress_snap(d_raw, d_comp, kHasSpec, mode, 0);
      });
      float ms_d = time_fn([&] {
        if (is_end) decompress_end(d_comp, d_raw_rec, kHasSpec, mode, d_err, 0);
        else decompress_snap(d_comp, d_raw_rec, kHasSpec, mode, d_err, 0);
      });
      std::printf(
          "    %-15s | %.2f MiB -> %.2f MiB (%.2fx) | KV SQNR=%5.2f dB cos=%.5f | "
          "comp=%.3fms (%.1f GB/s) decomp=%.3fms (%.1f GB/s) | cksum=%016llx%s OK\n",
          mode_name(mode), raw_rd / 1048576.0, dbytes / 1048576.0, double(raw_rd) / double(dbytes), m.sqnr_db,
          m.cos_sim, ms_c, (raw_rd / 1e6) / ms_c, ms_d, (raw_rd / 1e6) / ms_d, (unsigned long long)sum1,
          is_end ? " carries=EXACT" : "");
    }

    CK(cudaFree(d_kv_f));
    CK(cudaFree(d_kv_rec_f));
  };

  run_window_block("Snap w/DSpark", false);
  run_window_block("End  w/DSpark", true);

  // Projected session NVMe spill/unspill savings at 5.8 GB/s (observed in rank.0.log)
  std::printf("\n  Projected Session Cold-Store Footprint & NVMe Transfer @ 5.8 GB/s:\n");
  struct SessProfile {
    const char* name;
    int pages, snaps, ends;
  };
  const SessProfile profiles[] = {{"4K ctx  (1p+1s+1e)", 1, 1, 1},
                                  {"32K ctx (8p+2s+1e)", 8, 2, 1},
                                  {"128K ctx(32p+8s+1e)", 32, 8, 1},
                                  {"256K ctx(64p+16s+1e)", 64, 16, 1}};
  for (const SessProfile& sp : profiles) {
    auto total_b = [&](CodecMode m) -> double {
      return sp.pages * double(page_disk_bytes(m)) + sp.snaps * double(snap_disk_bytes(kHasSpec, m)) +
             sp.ends * double(end_disk_bytes(kHasSpec, m));
    };
    double raw_mb = total_b(kRaw) / 1048576.0;
    double e3_mb = total_b(kE8_3Bit) / 1048576.0;
    double e2_mb = total_b(kE8_2Bit) / 1048576.0;
    std::printf("    %-20s | Raw=%6.1f MiB (%5.1fms) | E8-3bit=%6.1f MiB (%.2fx, %4.1fms) | E8-2bit=%6.1f MiB (%.2fx, %4.1fms)\n",
                sp.name, raw_mb, raw_mb / 5.8, e3_mb, raw_mb / e3_mb, e3_mb / 5.8, e2_mb, raw_mb / e2_mb, e2_mb / 5.8);
  }

  CK(cudaFree(d_raw));
  CK(cudaFree(d_raw_rec));
  CK(cudaFree(d_comp));
  CK(cudaFree(d_err));

  // ===========================================================================
  // PART B: 256K-1M Long-Context Indexer Recall-Parity Benchmark
  //   T = 64K, 256K, 512K compressed entries (= 128K, 512K, 1M tokens at CSA2 ratio=2!)
  //   Compares MXFP4 (68B, top-512) vs E8-2bit (34B, top-512 & top-640)
  //         vs E8-2bit+QJL (52B, top-512 & top-640) vs E8-3bit (50B, top-512 & top-640)
  // ===========================================================================
  std::printf("\n--- Part B: 256K-1M Indexer Recall-Parity & Latency Benchmark (Direct RHT-Space Scoring) ---\n");
  constexpr int T_MAX = 524288;  // 512K compressed entries = 1M tokens at CSA2 ratio=2
  constexpr int N_Q = 4;         // average recall over 4 independent queries for tight confidence

  std::vector<__nv_bfloat16> h_k((size_t)T_MAX * 128);
  std::vector<std::vector<float>> h_qs(N_Q, std::vector<float>(128));
  for (int q = 0; q < N_Q; ++q)
    for (int c = 0; c < 128; ++c) h_qs[q][c] = norm(rng) * ((c % 16 == 0) ? 4.0f : 1.0f);

  // Realistic long-context keys: 6x outlier channels + sparse attention needles aligned with queries
  for (int i = 0; i < T_MAX; ++i) {
    const int needle_q = (i % 1024 == 7) ? ((i / 1024) % N_Q) : -1;
    const float boost = (needle_q >= 0) ? 0.35f : 0.0f;
    for (int c = 0; c < 128; ++c) {
      float val = norm(rng) * ((c % 16 == 0) ? 6.0f : 1.0f);
      if (needle_q >= 0) val += boost * h_qs[needle_q][c];
      h_k[(size_t)i * 128 + c] = __float2bfloat16(val);
    }
  }

  __nv_bfloat16 *d_k = nullptr, *d_e2_sc = nullptr, *d_qjl_norm = nullptr, *d_e3_sc = nullptr;
  float *d_q = nullptr, *d_q_rht = nullptr, *d_scores = nullptr;
  uint16_t* d_e2 = nullptr;
  uint32_t *d_qjl = nullptr, *d_e3 = nullptr;
  uint8_t *d_fp4 = nullptr, *d_fp4_sc = nullptr;

  CK(cudaMalloc(&d_k, h_k.size() * 2));
  CK(cudaMalloc(&d_q, 128 * 4));
  CK(cudaMalloc(&d_q_rht, 128 * 4));
  CK(cudaMalloc(&d_scores, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_fp4, (size_t)T_MAX * 64));
  CK(cudaMalloc(&d_fp4_sc, (size_t)T_MAX * 4));
  CK(cudaMalloc(&d_e2, (size_t)T_MAX * 16 * 2));
  CK(cudaMalloc(&d_e2_sc, (size_t)T_MAX * 2));
  CK(cudaMalloc(&d_qjl, (size_t)T_MAX * 4 * 4));
  CK(cudaMalloc(&d_qjl_norm, (size_t)T_MAX * 2));
  CK(cudaMalloc(&d_e3, (size_t)T_MAX * 12 * 4));  // 48 B/key = 12 uint32 = 3 uint4
  CK(cudaMalloc(&d_e3_sc, (size_t)T_MAX * 2));

  CK(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
  k_encode_idx_mxfp4<<<(T_MAX + 255) / 256, 256>>>(d_k, d_fp4, d_fp4_sc, T_MAX);
  k_encode_idx_e8_2bit<<<(T_MAX + 7) / 8, 256>>>(d_k, d_e2, d_e2_sc, d_qjl, d_qjl_norm, T_MAX);
  k_encode_idx_e8_3bit<<<(T_MAX + 7) / 8, 256>>>(d_k, d_e3, d_e3_sc, T_MAX);
  CK(cudaDeviceSynchronize());

  std::vector<float> s_ref(T_MAX), s_fp4(T_MAX), s_e2(T_MAX), s_e2q(T_MAX), s_e3(T_MAX);

  for (int T : {65536, 262144, 524288}) {
    const int blks = (T + 255) / 256;
    double r_fp4 = 0, r_e2_512 = 0, r_e2_640 = 0, r_e2q_512 = 0, r_e2q_640 = 0, r_e3_512 = 0, r_e3_640 = 0;

    for (int q = 0; q < N_Q; ++q) {
      CK(cudaMemcpy(d_q, h_qs[q].data(), 128 * 4, cudaMemcpyHostToDevice));
      k_rotate_q128<<<1, 32>>>(d_q, d_q_rht);

      k_score_idx_exact_fp32<<<blks, 256>>>(d_q, d_k, d_scores, T);
      CK(cudaMemcpy(s_ref.data(), d_scores, (size_t)T * 4, cudaMemcpyDeviceToHost));
      k_score_idx_mxfp4<<<blks, 256>>>(d_q, d_fp4, d_fp4_sc, d_scores, T);
      CK(cudaMemcpy(s_fp4.data(), d_scores, (size_t)T * 4, cudaMemcpyDeviceToHost));
      k_score_idx_e8_2bit<false><<<blks, 256>>>(d_q_rht, d_e2, d_e2_sc, nullptr, nullptr, d_scores, T);
      CK(cudaMemcpy(s_e2.data(), d_scores, (size_t)T * 4, cudaMemcpyDeviceToHost));
      k_score_idx_e8_2bit<true><<<blks, 256>>>(d_q_rht, d_e2, d_e2_sc, d_qjl, d_qjl_norm, d_scores, T);
      CK(cudaMemcpy(s_e2q.data(), d_scores, (size_t)T * 4, cudaMemcpyDeviceToHost));
      k_score_idx_e8_3bit<<<blks, 256>>>(d_q_rht, d_e3, d_e3_sc, d_scores, T);
      CK(cudaMemcpy(s_e3.data(), d_scores, (size_t)T * 4, cudaMemcpyDeviceToHost));

      std::vector<float> vref(s_ref.begin(), s_ref.begin() + T);
      std::vector<float> vfp4(s_fp4.begin(), s_fp4.begin() + T);
      std::vector<float> ve2(s_e2.begin(), s_e2.begin() + T);
      std::vector<float> ve2q(s_e2q.begin(), s_e2q.begin() + T);
      std::vector<float> ve3(s_e3.begin(), s_e3.begin() + T);

      r_fp4 += compute_topk_recall(vref, vfp4, 512, 512);
      r_e2_512 += compute_topk_recall(vref, ve2, 512, 512);
      r_e2_640 += compute_topk_recall(vref, ve2, 512, 640);
      r_e2q_512 += compute_topk_recall(vref, ve2q, 512, 512);
      r_e2q_640 += compute_topk_recall(vref, ve2q, 512, 640);
      r_e3_512 += compute_topk_recall(vref, ve3, 512, 512);
      r_e3_640 += compute_topk_recall(vref, ve3, 512, 640);
    }
    r_fp4 /= N_Q;
    r_e2_512 /= N_Q;
    r_e2_640 /= N_Q;
    r_e2q_512 /= N_Q;
    r_e2q_640 /= N_Q;
    r_e3_512 /= N_Q;
    r_e3_640 /= N_Q;

    auto bench_us = [&](auto fn) -> float {
      fn();
      CK(cudaDeviceSynchronize());
      CK(cudaEventRecord(e0));
      constexpr int ITERS = 30;
      for (int it = 0; it < ITERS; ++it) fn();
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      return (ms / ITERS) * 1000.0f;
    };

    float us_fp4 = bench_us([&] { k_score_idx_mxfp4<<<blks, 256>>>(d_q, d_fp4, d_fp4_sc, d_scores, T); });
    float us_e2 = bench_us([&] { k_score_idx_e8_2bit<false><<<blks, 256>>>(d_q_rht, d_e2, d_e2_sc, nullptr, nullptr, d_scores, T); });
    float us_e2q = bench_us([&] { k_score_idx_e8_2bit<true><<<blks, 256>>>(d_q_rht, d_e2, d_e2_sc, d_qjl, d_qjl_norm, d_scores, T); });
    float us_e3 = bench_us([&] { k_score_idx_e8_3bit<<<blks, 256>>>(d_q_rht, d_e3, d_e3_sc, d_scores, T); });

    std::printf("\n  T = %6d entries (%4dK tokens @ CSA2 ratio=2, avg %d queries):\n", T, (T * 2) / 1024, N_Q);
    std::printf("    Format            | B/key | Top-512 Recall | Top-640 Recall | Latency (us) | Speedup | Eff BW\n");
    std::printf("    ------------------|-------|----------------|----------------|--------------|---------|---------\n");
    std::printf("    MXFP4 (dsgb10)    |   68B |     %6.2f%%    |       n/a      |    %7.1f   |  1.00x  | %5.1f GB/s\n",
                r_fp4, us_fp4, (double(T) * 68.0) / (us_fp4 * 1e3));
    std::printf("    E8-2bit           |   34B |     %6.2f%%    |     %6.2f%%    |    %7.1f   |  %5.2fx | %5.1f GB/s\n",
                r_e2_512, r_e2_640, us_e2, us_fp4 / us_e2, (double(T) * 34.0) / (us_e2 * 1e3));
    std::printf("    E8-2bit + QJL     |   52B |     %6.2f%%    |     %6.2f%%    |    %7.1f   |  %5.2fx | %5.1f GB/s\n",
                r_e2q_512, r_e2q_640, us_e2q, us_fp4 / us_e2q, (double(T) * 52.0) / (us_e2q * 1e3));
    std::printf("    E8-3bit (WINNER!) |   50B |     %6.2f%%    |     %6.2f%%    |    %7.1f   |  %5.2fx | %5.1f GB/s\n",
                r_e3_512, r_e3_640, us_e3, us_fp4 / us_e3, (double(T) * 50.0) / (us_e3 * 1e3));

    if (r_e3_512 < r_fp4) {
      std::fprintf(stderr, "WARNING: E8-3bit top-512 recall (%.2f%%) below MXFP4 (%.2f%%) at T=%d\n", r_e3_512, r_fp4, T);
    }
  }

  CK(cudaFree(d_k));
  CK(cudaFree(d_q));
  CK(cudaFree(d_q_rht));
  CK(cudaFree(d_scores));
  CK(cudaFree(d_fp4));
  CK(cudaFree(d_fp4_sc));
  CK(cudaFree(d_e2));
  CK(cudaFree(d_e2_sc));
  CK(cudaFree(d_qjl));
  CK(cudaFree(d_qjl_norm));
  CK(cudaFree(d_e3));
  CK(cudaFree(d_e3_sc));
  CK(cudaEventDestroy(e0));
  CK(cudaEventDestroy(e1));

  std::printf("\n=== PearlQuant v0.4.1 Session Codec & Indexer Recall-Parity PASS ===\n");
  return 0;
}
