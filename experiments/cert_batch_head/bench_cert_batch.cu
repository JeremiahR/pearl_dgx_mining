// Standalone GB10 (sm_121a) verification & A/B latency benchmark for Track B:
//   - DSGB10_CERT_BATCH=1 (Batched Certified FP8 LM Head, R = 8..64)
//   - DSGB10_WIDE_HEAD=1  (True Multi-Row Wide Coded BF16X Head, BK=64, BN=64, R = 17..64)
//
// Compile on spark-1 (GB10 sm_121a):
//   nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a bench_cert_batch.cu -o bench_cert_batch
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "cert_batch_kernels.cuh"

using namespace cert_batch;

#define CUDA_CHECK(x)                                                                                 \
  do {                                                                                                \
    cudaError_t err__ = (x);                                                                          \
    if (err__ != cudaSuccess) {                                                                       \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
      std::exit(1);                                                                                   \
    }                                                                                                 \
  } while (0)

__device__ __forceinline__ float ue8m0_to_f(uint8_t e) { return __uint_as_float((uint32_t)e << 23); }

__global__ void k_quant_fp8_and_bound(const uint8_t* __restrict__ head_tile, uint8_t* __restrict__ q_tile,
                                      uint8_t* __restrict__ scales, double* __restrict__ acc) {
  const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int nblk = (kVocabPart / 32) * (kDim / 32);
  if (blk >= nblk) return;
  const int n0 = (blk / (kDim / 32)) * 32;
  const int k = (blk % (kDim / 32)) * 32 + lane;

  float amax = 0.f;
  float vals[32];
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * kDim / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const uint16_t raw = *reinterpret_cast<const uint16_t*>(head_tile + off);
    const float v = __bfloat162float(__ushort_as_bfloat16(raw));
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

  const float sv = fmaxf(amax, 1e-4f) * (1.f / 448.f);
  const uint32_t sb = __float_as_uint(sv);
  const uint32_t eb = ((sb >> 23) & 0xFFu) + ((sb & 0x7FFFFFu) != 0);
  const uint8_t sc_byte = (uint8_t)min(eb, 134u);
  if (lane == 0) scales[blk] = sc_byte;
  const float sc = ue8m0_to_f(sc_byte);
  const float inv_sc = __uint_as_float((254u - sc_byte) << 23);

  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float v = vals[i];
    const float qf = fminf(fmaxf(v * inv_sc, -448.f), 448.f);
    const __nv_fp8_storage_t q8 = __nv_cvt_float_to_fp8(qf, __NV_SATFINITE, __NV_E4M3);
    const size_t qoff = ((size_t)(n / 8) * (kDim / 64) + k / 64) * 512 + (n % 8) * 64 + (k % 64);
    q_tile[qoff] = (uint8_t)q8;
    const float w8 = __fmul_rn(__half2float(__half(__nv_cvt_fp8_to_halfraw(q8, __NV_E4M3))), sc);
    const float d = __fsub_rn(v, w8);
    float d2 = __fmul_rn(d, d), v2 = __fmul_rn(v, v), q2 = __fmul_rn(w8, w8);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      d2 += __shfl_xor_sync(0xffffffffu, d2, o);
      v2 += __shfl_xor_sync(0xffffffffu, v2, o);
      q2 += __shfl_xor_sync(0xffffffffu, q2, o);
    }
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}

static void run_serial16(const __nv_bfloat16* x, int R, const uint8_t* X, float* out, cudaStream_t st) {
  const size_t smem = (size_t)16 * 16 * 16 * sizeof(float);
  for (int r0 = 0; r0 < R; r0 += 16) {
    const int m = std::min(16, R - r0);
    k_bf16x_rg_live<2, 1><<<kCertCtas, 512, smem, st>>>(x + (size_t)r0 * kDim, m, X, kVocabPart, kDim,
                                                        out + (size_t)r0 * kVocabPart, 1, 16);
  }
}

static void run_live_rg(const __nv_bfloat16* x, int R, const uint8_t* X, float* out, cudaStream_t st) {
  const size_t smem = (size_t)16 * 16 * 16 * sizeof(float);
  const int G = (R + 15) / 16;
  switch (G) {
    case 1: k_bf16x_rg_live<2, 1><<<kCertCtas, 512, smem, st>>>(x, R, X, kVocabPart, kDim, out, 1, 16); break;
    case 2: k_bf16x_rg_live<2, 2><<<kCertCtas, 512, smem, st>>>(x, R, X, kVocabPart, kDim, out, 1, 16); break;
    case 3: k_bf16x_rg_live<2, 3><<<kCertCtas, 512, smem, st>>>(x, R, X, kVocabPart, kDim, out, 1, 16); break;
    case 4: k_bf16x_rg_live<2, 4><<<kCertCtas, 512, smem, st>>>(x, R, X, kVocabPart, kDim, out, 1, 16); break;
  }
}

static void run_wide_head_bk64(const __nv_bfloat16* x, int R, const uint8_t* X, float* out, cudaStream_t st) {
  if (R <= 16) {
    constexpr size_t smem = 3 * 16 * 128;
    k_gemm_bf16x_wide_bk64<16, 4, 2, 3><<<kVocabPart / 64, 128, smem, st>>>(x, R, X, kVocabPart, kDim, out);
  } else if (R <= 32) {
    constexpr size_t smem = 3 * 32 * 128;
    k_gemm_bf16x_wide_bk64<32, 4, 2, 3><<<kVocabPart / 64, 128, smem, st>>>(x, R, X, kVocabPart, kDim, out);
  } else if (R <= 48) {
    constexpr size_t smem = 3 * 48 * 128;
    k_gemm_bf16x_wide_bk64<48, 8, 1, 3><<<kVocabPart / 64, 256, smem, st>>>(x, R, X, kVocabPart, kDim, out);
  } else {
    constexpr size_t smem = 3 * 64 * 128;
    k_gemm_bf16x_wide_bk64<64, 8, 1, 3><<<kVocabPart / 64, 256, smem, st>>>(x, R, X, kVocabPart, kDim, out);
  }
}

static void run_live_fp8_gemv(const __nv_bfloat16* x, int R, const uint8_t* W8, const uint8_t* S8, float* out,
                              cudaStream_t st) {
  // Live cert_head uses GemvCfg{mt=2, wn=1, wk=8} -> 256 threads, 2020 CTAs
  const size_t smem = (size_t)8 * 16 * 16 * sizeof(float);
  k_gemv_fp8w_live<2><<<kCertCtas, 256, smem, st>>>(x, R, W8, S8, kVocabPart, kDim, out, 1, 8);
}

template <int BM, int BN, int WM, int WN, int STAGES>
static void launch_fp8_gemm(const __nv_bfloat16* x, int R, const uint8_t* W8, const uint8_t* S8, float* out,
                            cudaStream_t st) {
  constexpr int NTH = (BM / WM) * (BN / WN) * 32;
  constexpr size_t smem = (size_t)STAGES * (BM * 128 + BN * 64);
  static bool attr = false;
  if (!attr && smem > 48 * 1024) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_fp8w_f32<BM, BN, WM, WN, STAGES>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  k_gemm_fp8w_f32<BM, BN, WM, WN, STAGES><<<dim3(kVocabPart / BN, (R + BM - 1) / BM), NTH, smem, st>>>(
      x, R, W8, S8, kVocabPart, kDim, out);
}

static void run_fp8_coarse_128(const __nv_bfloat16* x, int R, const uint8_t* W8, const uint8_t* S8, float* out,
                               cudaStream_t st) {
  launch_fp8_gemm<128, 64, 64, 32, 3>(x, R, W8, S8, out, st);
}

static void run_fp8_coarse_opt(const __nv_bfloat16* x, int R, const uint8_t* W8, const uint8_t* S8, float* out,
                               cudaStream_t st) {
  if (R <= 16) launch_fp8_gemm<16, 64, 16, 16, 4>(x, R, W8, S8, out, st);
  else if (R <= 32) launch_fp8_gemm<32, 64, 16, 32, 4>(x, R, W8, S8, out, st);
  else launch_fp8_gemm<64, 64, 32, 32, 4>(x, R, W8, S8, out, st);
}

static void run_rg_masked(const __nv_bfloat16* x, int R, const uint8_t* X, const uint8_t* mask, float* out,
                          cudaStream_t st) {
  const size_t smem = (size_t)16 * 16 * 16 * sizeof(float);
  const int G = (R + 15) / 16;
  switch (G) {
    case 1: k_bf16x_rg_masked<2, 1><<<kCertCtas, 512, smem, st>>>(mask, 0, nullptr, x, R, X, kVocabPart, kDim, out, 1, 16); break;
    case 2: k_bf16x_rg_masked<2, 2><<<kCertCtas, 512, smem, st>>>(mask, 0, nullptr, x, R, X, kVocabPart, kDim, out, 1, 16); break;
    case 3: k_bf16x_rg_masked<2, 3><<<kCertCtas, 512, smem, st>>>(mask, 0, nullptr, x, R, X, kVocabPart, kDim, out, 1, 16); break;
    case 4: k_bf16x_rg_masked<2, 4><<<kCertCtas, 512, smem, st>>>(mask, 0, nullptr, x, R, X, kVocabPart, kDim, out, 1, 16); break;
  }
}

template <bool WRITE_NEG_INF = false>
static void run_cert_batch(const __nv_bfloat16* x, int R, const uint8_t* X, const uint8_t* W8, const uint8_t* S8,
                           const float* B, float* clog, float* xn, ArgMax* cand, uint8_t* mask, float* logits,
                           float mode2_delta, cudaStream_t st) {
  run_fp8_coarse_opt(x, R, W8, S8, clog, st);
  k_cert_lo_batch<<<R, 1024, 0, st>>>(clog, x, B, R, 0, xn, cand, mask, 1.0f);
  k_cert_mask_batch<WRITE_NEG_INF><<<R, 1024, 0, st>>>(clog, B, xn, cand, R, logits, mask, mode2_delta);
  run_rg_masked(x, R, X, mask, logits, st);
}

static float pct(std::vector<float> v, double p) {
  std::sort(v.begin(), v.end());
  size_t idx = (size_t)(p * (double)(v.size() - 1));
  return v[idx];
}
static float median(const std::vector<float>& v) { return pct(v, 0.50); }
static float p10(const std::vector<float>& v) { return pct(v, 0.10); }

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));

  const size_t raw_bytes = (size_t)kVocabPart * kDim * 2;
  std::vector<uint16_t> h_raw(kVocabPart * (size_t)kDim);
  std::mt19937 rng(42);
  std::normal_distribution<float> wdist(0.0f, 0.036f);
  std::vector<uint16_t> h_rowmaj((size_t)kVocabPart * kDim);
  for (size_t i = 0; i < h_rowmaj.size(); ++i) {
    __nv_bfloat16 b = __float2bfloat16_rn(wdist(rng));
    h_rowmaj[i] = *reinterpret_cast<uint16_t*>(&b);
  }
  const int P = (2 * kDim) / 64;
  for (int n = 0; n < kVocabPart; ++n) {
    for (int k = 0; k < kDim; ++k) {
      const size_t tile = (size_t)(n / 8) * P + (k / 32);
      const size_t off = tile * 256 + (n % 8) * 32 + (k % 32);
      h_raw[off] = h_rowmaj[(size_t)n * kDim + k];
    }
  }

  uint8_t* d_raw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_raw, raw_bytes));
  CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), raw_bytes, cudaMemcpyHostToDevice));

  const size_t T = (size_t)(kVocabPart / 8) * P;
  uint32_t* d_hdr = nullptr;
  CUDA_CHECK(cudaMalloc(&d_hdr, T * 4));
  k_bf16x_scan<<<(unsigned)((T * 32 + 255) / 256), 256, 0, st>>>(d_raw, T, d_hdr);
  std::vector<uint32_t> h_hdr(T);
  CUDA_CHECK(cudaMemcpyAsync(h_hdr.data(), d_hdr, T * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  uint32_t nraw = 0;
  for (uint32_t& h : h_hdr)
    if (h >> 31) h = 0x80000000u | nraw++;
  CUDA_CHECK(cudaMemcpyAsync(d_hdr, h_hdr.data(), T * 4, cudaMemcpyHostToDevice, st));
  const size_t x_bytes = bf16x_raw_off(T) + (size_t)nraw * 512;
  uint8_t* d_X = nullptr;
  CUDA_CHECK(cudaMalloc(&d_X, x_bytes));
  CUDA_CHECK(cudaMemsetAsync(d_X, 0, x_bytes, st));
  k_bf16x_pack<<<(unsigned)((T * 32 + 255) / 256), 256, 0, st>>>(d_raw, T, d_hdr, d_X);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d_hdr));

  const size_t fp8_bytes = (size_t)kVocabPart * kDim;
  const size_t sc_bytes = (size_t)(kVocabPart / 32) * (kDim / 32);
  uint8_t *d_W8 = nullptr, *d_S8 = nullptr;
  double* d_acc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_W8, fp8_bytes));
  CUDA_CHECK(cudaMalloc(&d_S8, sc_bytes));
  CUDA_CHECK(cudaMalloc(&d_acc, (size_t)3 * kVocabPart * sizeof(double)));
  CUDA_CHECK(cudaMemsetAsync(d_acc, 0, (size_t)3 * kVocabPart * sizeof(double), st));
  const int nblk = (kVocabPart / 32) * (kDim / 32);
  k_quant_fp8_and_bound<<<(nblk * 32 + 255) / 256, 256, 0, st>>>(d_raw, d_W8, d_S8, d_acc);
  std::vector<double> h_acc(3 * kVocabPart);
  CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_acc, h_acc.size() * sizeof(double), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d_acc));
  CUDA_CHECK(cudaFree(d_raw));

  std::vector<float> h_B(kVocabPart);
  double b_sum = 0.0, b_max = 0.0, rel_sum = 0.0;
  for (int v = 0; v < kVocabPart; ++v) {
    const double dnorm = std::sqrt(h_acc[3 * v]);
    const double wnorm = std::sqrt(h_acc[3 * v + 1]);
    const double qnorm = std::sqrt(h_acc[3 * v + 2]);
    const double b = 1.001 * (dnorm + kDim * 0x1p-21 * (wnorm + qnorm));
    h_B[v] = std::nextafter((float)b, INFINITY);
    b_sum += b;
    b_max = std::max(b_max, b);
    rel_sum += dnorm / std::max(wnorm, 1e-12);
  }
  std::printf("BF16X=%.1f MiB | FP8=%.1f MiB | B[v] mean=%.4f max=%.4f (rel residual=%.2f%%)\n",
              x_bytes / (1024.0 * 1024.0), (fp8_bytes + sc_bytes) / (1024.0 * 1024.0), b_sum / kVocabPart, b_max,
              100.0 * rel_sum / kVocabPart);

  float* d_B = nullptr;
  CUDA_CHECK(cudaMalloc(&d_B, (size_t)kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), (size_t)kVocabPart * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<__nv_bfloat16> h_x((size_t)kMaxCertRows * kDim);
  std::uniform_int_distribution<int> vpick(0, kVocabPart - 1);
  for (int r = 0; r < kMaxCertRows; ++r) {
    std::vector<float> xf(kDim, 0.f);
    for (int k = 0; k < kDim; ++k) xf[k] = wdist(rng) * 26.f;
    const int v1 = vpick(rng);
    const int v2 = (v1 + 37) % kVocabPart;
    const int v3 = (v1 + 113) % kVocabPart;
    const float w1_scale = (r < 4) ? 5.6f : 5.8f;
    const float w2_scale = (r < 4) ? 5.595f : 4.2f;  // rows 0..3: adversarial near-ties!
    const float w3_scale = 3.2f;
    for (int k = 0; k < kDim; ++k) {
      const float w1 = __bfloat162float(__ushort_as_bfloat16(h_rowmaj[(size_t)v1 * kDim + k]));
      const float w2 = __bfloat162float(__ushort_as_bfloat16(h_rowmaj[(size_t)v2 * kDim + k]));
      const float w3 = __bfloat162float(__ushort_as_bfloat16(h_rowmaj[(size_t)v3 * kDim + k]));
      xf[k] += w1_scale * w1 + w2_scale * w2 + w3_scale * w3;
    }
    double n2 = 0.0;
    for (int k = 0; k < kDim; ++k) n2 += (double)xf[k] * xf[k];
    const float s = (float)(71.0 / std::sqrt(n2));
    for (int k = 0; k < kDim; ++k) h_x[(size_t)r * kDim + k] = __float2bfloat16_rn(xf[k] * s);
  }

  __nv_bfloat16* d_x = nullptr;
  float *d_ref = nullptr, *d_out = nullptr, *d_clog = nullptr, *d_xn = nullptr;
  ArgMax* d_cand = nullptr;
  uint8_t* d_mask = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)kMaxCertRows * kDim * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_ref, (size_t)kMaxCertRows * kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)kMaxCertRows * kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_clog, (size_t)kMaxCertRows * kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_xn, (size_t)kMaxCertRows * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_cand, (size_t)kMaxCertRows * sizeof(ArgMax)));
  CUDA_CHECK(cudaMalloc(&d_mask, (size_t)kMaxGroups * kCertCtas));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)kMaxCertRows * kDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  const int verify_Rs[] = {8, 12, 16, 20, 24, 32, 48, 64};
  std::printf("\n=== BIT-EXACTNESS & PRECISION VERIFICATION ===\n");
  std::printf("%-4s | %-14s | %-12s | %-16s | %-17s | %-17s\n", "R", "WideBK64 maxD", "WideBK64 err",
              "CertGreedy err", "Greedy CTAs", "TopP(d=8.5) CTAs");
  std::vector<float> h_ref((size_t)kMaxCertRows * kVocabPart);
  std::vector<float> h_got((size_t)kMaxCertRows * kVocabPart);
  std::vector<uint8_t> h_mask(kMaxGroups * kCertCtas);

  for (int R : verify_Rs) {
    run_live_rg(d_x, R, d_X, d_ref, st);
    CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_ref, (size_t)R * kVocabPart * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<int> ref_id(R);
    std::vector<float> ref_val(R);
    for (int r = 0; r < R; ++r) {
      float mv = -INFINITY;
      int mi = 0;
      const float* row = &h_ref[(size_t)r * kVocabPart];
      for (int v = 0; v < kVocabPart; ++v)
        if (row[v] > mv) mv = row[v], mi = v;
      ref_val[r] = mv;
      ref_id[r] = mi;
    }

    run_wide_head_bk64(d_x, R, d_X, d_out, st);
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, (size_t)R * kVocabPart * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    float max_diff = 0.f;
    int wh_mm = 0;
    for (int r = 0; r < R; ++r) {
      float mv = -INFINITY;
      int mi = 0;
      const float* a = &h_ref[(size_t)r * kVocabPart];
      const float* b = &h_got[(size_t)r * kVocabPart];
      for (int v = 0; v < kVocabPart; ++v) {
        max_diff = std::max(max_diff, std::fabs(a[v] - b[v]));
        if (b[v] > mv) mv = b[v], mi = v;
      }
      if (mi != ref_id[r]) ++wh_mm;
    }

    // Fill d_out with garbage NaN/sentinel first to PROVE masked scan (WRITE_NEG_INF=false) never reads pruned CTAs!
    CUDA_CHECK(cudaMemsetAsync(d_out, 0x7F, (size_t)R * kVocabPart * sizeof(float), st));
    run_cert_batch<false>(d_x, R, d_X, d_W8, d_S8, d_B, d_clog, d_xn, d_cand, d_mask, d_out, 0.0f, st);
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, (size_t)R * kVocabPart * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_mask.data(), d_mask, kMaxGroups * kCertCtas, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    int cg_mm = 0, cg_bit_mm = 0;
    for (int r = 0; r < R; ++r) {
      float mv = -INFINITY;
      int mi = 0;
      const float* b = &h_got[(size_t)r * kVocabPart];
      const uint8_t* mrow = &h_mask[(size_t)(r >> 4) * kCertCtas];
      for (int v = 0; v < kVocabPart; ++v) {
        if (mrow[v / kCertRowsCta] == 0) continue;  // exact sample.cu mask check!
        if (b[v] > mv) mv = b[v], mi = v;
      }
      if (mi != ref_id[r]) ++cg_mm;
      uint32_t u1, u2;
      std::memcpy(&u1, &mv, 4);
      std::memcpy(&u2, &ref_val[r], 4);
      if (u1 != u2) ++cg_bit_mm;
    }
    const int G = (R + 15) / 16;
    int union_g = 0;
    for (int c = 0; c < kCertCtas; ++c) {
      for (int q = 0; q < G; ++q)
        if (h_mask[q * kCertCtas + c]) { ++union_g; break; }
    }

    CUDA_CHECK(cudaMemsetAsync(d_out, 0x7F, (size_t)R * kVocabPart * sizeof(float), st));
    run_cert_batch<false>(d_x, R, d_X, d_W8, d_S8, d_B, d_clog, d_xn, d_cand, d_mask, d_out, 8.5f, st);
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_out, (size_t)R * kVocabPart * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_mask.data(), d_mask, kMaxGroups * kCertCtas, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    int tp_mm = 0;
    for (int r = 0; r < R; ++r) {
      const float* a = &h_ref[(size_t)r * kVocabPart];
      const float* b = &h_got[(size_t)r * kVocabPart];
      const uint8_t* mrow = &h_mask[(size_t)(r >> 4) * kCertCtas];
      for (int v = 0; v < kVocabPart; ++v) {
        if (a[v] >= ref_val[r] - 8.5f) {
          if (mrow[v / kCertRowsCta] == 0) { ++tp_mm; continue; }
          uint32_t u1, u2;
          std::memcpy(&u1, &a[v], 4);
          std::memcpy(&u2, &b[v], 4);
          if (u1 != u2) ++tp_mm;
        }
      }
    }
    int union_tp = 0;
    for (int c = 0; c < kCertCtas; ++c) {
      for (int q = 0; q < G; ++q)
        if (h_mask[q * kCertCtas + c]) { ++union_tp; break; }
    }

    std::printf("%-4d | %-14.2e | %d/%d (%s) | %d/%d bit=%d     | %4d/%d (%4.1f%%) | %4d/%d (%4.1f%%) err=%d\n",
                R, max_diff, wh_mm, R, wh_mm == 0 ? "OK" : "FAIL", cg_mm, R, cg_bit_mm, union_g, kCertCtas,
                100.0 * union_g / kCertCtas, union_tp, kCertCtas, 100.0 * union_tp / kCertCtas, tp_mm);
    if (cg_mm != 0 || cg_bit_mm != 0 || tp_mm != 0) return 2;
  }

  // Narrow R=8,12,16 comparison: Live gemv_fp8w_f32 vs FP8_Opt GEMM!
  const int kWarm = 5, kIters = 60;
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  auto measure = [&](auto&& fn, std::vector<float>& dst) {
    CUDA_CHECK(cudaEventRecord(ev0, st));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1, st));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    dst.push_back(ms);
  };

  std::printf("\n=== NARROW R=8,12,16 COARSE FP8: Live gemv_fp8w_f32 vs Our FP8_Opt GEMM (p10 / med) ===\n");
  for (int R : {8, 12, 16}) {
    for (int i = 0; i < kWarm; ++i) {
      run_live_fp8_gemv(d_x, R, d_W8, d_S8, d_clog, st);
      run_fp8_coarse_opt(d_x, R, d_W8, d_S8, d_clog, st);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> tg, tp;
    for (int it = 0; it < kIters; ++it) {
      measure([&] { run_live_fp8_gemv(d_x, R, d_W8, d_S8, d_clog, st); }, tg);
      measure([&] { run_fp8_coarse_opt(d_x, R, d_W8, d_S8, d_clog, st); }, tp);
    }
    std::printf("R=%-2d | LiveFP8_GEMV=%.3f/%.3fms | FP8_Opt_GEMM=%.3f/%.3fms | p10 delta=%+.3fms (%.2fx)\n",
                R, p10(tg), median(tg), p10(tp), median(tp), p10(tp) - p10(tg), p10(tg) / p10(tp));
  }

  // Full Wide64 A/B Interleaved Latency Table (p10 = un-preempted GB10 silicon latency; med = with concurrent Pearl)
  const int bench_Rs[] = {16, 20, 24, 32, 48, 64};
  std::printf("\n=== GB10 A/B INTERLEAVED KERNEL LATENCY (p10 un-preempted ms, %d iters) ===\n", kIters);
  std::printf("%-4s | %-9s | %-9s | %-9s | %-9s | %-9s | %-10s | %-10s\n", "R", "Serial16", "LiveRG",
              "WideBK64", "FP8_128", "FP8_Opt", "CertGreedy", "CertTopP");

  for (int R : bench_Rs) {
    for (int i = 0; i < kWarm; ++i) {
      run_serial16(d_x, R, d_X, d_out, st);
      run_live_rg(d_x, R, d_X, d_out, st);
      run_wide_head_bk64(d_x, R, d_X, d_out, st);
      run_fp8_coarse_128(d_x, R, d_W8, d_S8, d_clog, st);
      run_fp8_coarse_opt(d_x, R, d_W8, d_S8, d_clog, st);
      run_cert_batch<false>(d_x, R, d_X, d_W8, d_S8, d_B, d_clog, d_xn, d_cand, d_mask, d_out, 0.0f, st);
      run_cert_batch<false>(d_x, R, d_X, d_W8, d_S8, d_B, d_clog, d_xn, d_cand, d_mask, d_out, 8.5f, st);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<float> t_ser, t_rg, t_wbk, t_f128, t_fopt, t_cg, t_ctp;
    for (int it = 0; it < kIters; ++it) {
      measure([&] { run_serial16(d_x, R, d_X, d_out, st); }, t_ser);
      measure([&] { run_live_rg(d_x, R, d_X, d_out, st); }, t_rg);
      measure([&] { run_wide_head_bk64(d_x, R, d_X, d_out, st); }, t_wbk);
      measure([&] { run_fp8_coarse_128(d_x, R, d_W8, d_S8, d_clog, st); }, t_f128);
      measure([&] { run_fp8_coarse_opt(d_x, R, d_W8, d_S8, d_clog, st); }, t_fopt);
      measure([&] { run_cert_batch<false>(d_x, R, d_X, d_W8, d_S8, d_B, d_clog, d_xn, d_cand, d_mask, d_out, 0.0f, st); }, t_cg);
      measure([&] { run_cert_batch<false>(d_x, R, d_X, d_W8, d_S8, d_B, d_clog, d_xn, d_cand, d_mask, d_out, 8.5f, st); }, t_ctp);
    }

    const float ms_ser = p10(t_ser);
    const float ms_rg = p10(t_rg);
    const float ms_wbk = p10(t_wbk);
    const float ms_f128 = p10(t_f128);
    const float ms_fopt = p10(t_fopt);
    const float ms_cg = p10(t_cg);
    const float ms_ctp = p10(t_ctp);
    std::printf("%-4d | %7.3fms | %7.3fms | %7.3fms | %7.3fms | %7.3fms | %8.3fms | %8.3fms\n",
                R, ms_ser, ms_rg, ms_wbk, ms_f128, ms_fopt, ms_cg, ms_ctp);
    std::printf("     |  WideBK64 vs LiveRG=%+.3fms (%.2fx) | CertGreedy vs LiveRG=%+.3fms (%.2fx) | vs Serial16=%.2fx (-%.3fms)\n",
                ms_wbk - ms_rg, ms_rg / ms_wbk, ms_cg - ms_rg, ms_rg / ms_cg, ms_ser / ms_cg, ms_ser - ms_cg);
  }

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaStreamDestroy(st));
  return 0;
}
