#include "pearl_proof.h"
#include "pearl_runtime.h"
#include "pearl_v4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(x)                                                                          \
  do {                                                                                         \
    cudaError_t e = (x);                                                                       \
    if (e != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

namespace {

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
  static const uint32_t K[64] = {
      0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
      0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
      0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
      0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
      0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
      0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
      0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
      0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  auto rr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
  uint32_t w[64];
  for (int i = 0; i < 16; ++i)
    w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
           (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rr(w[i - 15], 7) ^ rr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rr(w[i - 2], 17) ^ rr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state[0], b = state[1], c = state[2], d = state[3], e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rr(e, 6) ^ rr(e, 11) ^ rr(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + K[i] + w[i];
    uint32_t S0 = rr(a, 2) ^ rr(a, 13) ^ rr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
  uint32_t st[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  uint8_t buf[64];
  size_t i = 0;
  for (; i + 64 <= len; i += 64) sha256_transform(st, data + i);
  size_t rem = len - i;
  std::memset(buf, 0, 64);
  std::memcpy(buf, data + i, rem);
  buf[rem] = 0x80;
  if (rem >= 56) {
    sha256_transform(st, buf);
    std::memset(buf, 0, 64);
  }
  uint64_t bits = uint64_t(len) * 8ull;
  for (int b = 0; b < 8; ++b) buf[63 - b] = uint8_t((bits >> (8 * b)) & 0xFFu);
  sha256_transform(st, buf);
  for (int j = 0; j < 8; ++j) {
    out[4 * j + 0] = uint8_t((st[j] >> 24) & 0xFFu);
    out[4 * j + 1] = uint8_t((st[j] >> 16) & 0xFFu);
    out[4 * j + 2] = uint8_t((st[j] >> 8) & 0xFFu);
    out[4 * j + 3] = uint8_t(st[j] & 0xFFu);
  }
}

static void make_linked_headers(uint32_t nbits, uint8_t parent108[108], uint8_t proposed76[76]) {
  std::memset(parent108, 0, 108);
  parent108[0] = 1;
  parent108[72] = nbits & 0xFF;
  parent108[73] = (nbits >> 8) & 0xFF;
  parent108[74] = (nbits >> 16) & 0xFF;
  parent108[75] = (nbits >> 24) & 0xFF;
  uint8_t h1[32], h2[32];
  sha256(parent108, 108, h1);
  sha256(h1, 32, h2);
  std::memset(proposed76, 0, 76);
  proposed76[0] = 1;
  std::memcpy(proposed76 + 4, h2, 32);
  proposed76[72] = nbits & 0xFF;
  proposed76[73] = (nbits >> 8) & 0xFF;
  proposed76[74] = (nbits >> 16) & 0xFF;
  proposed76[75] = (nbits >> 24) & 0xFF;
}

static uint8_t f32_to_e4m3(float x) {
  uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  float ax = std::fabs(x);
  if (ax > 448.0f) ax = 448.0f;
  if (ax < 1.0f / 512.0f) return sign;
  int e = int(std::floor(std::log2(ax)));
  if (e < -6) {
    int m = int(std::nearbyint(ax * 512.0f));
    m = std::min(7, std::max(0, m));
    return uint8_t(sign | m);
  }
  int m = int(std::nearbyint((ax / std::ldexp(1.0f, e) - 1.0f) * 8.0f));
  if (m >= 8) { m = 0; ++e; }
  int eb = e + 7;
  if (eb >= 15 && m >= 7) { eb = 15; m = 6; }
  return uint8_t(sign | ((eb & 0xF) << 3) | (m & 0x7));
}

struct PreparedSliceB {
  int n = 0, k = 0;
  uint8_t* d_b_prime = nullptr;
  __nv_bfloat16* d_b_peel = nullptr;
  float* d_inv_alpha_b = nullptr;
  uint8_t* d_f_a = nullptr;
  uint8_t* d_f_b = nullptr;
  uint8_t* d_f_b_t = nullptr;
  uint32_t* d_hb = nullptr;
  uint32_t* d_seed_b = nullptr;
  uint32_t* d_nk_b = nullptr;
  std::vector<int8_t> h_b_codes;
  std::vector<uint16_t> h_b_scales;

  void init(int n_, int k_, const uint8_t parent108[108], uint32_t seed, bool keep_host_b) {
    const size_t bb = size_t(n_) * size_t(k_);
    const size_t sb = size_t(n_ / 32) * size_t(k_ / 32);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<uint8_t> h_l1(bb), h_sc(sb, 127u);
    for (size_t i = 0; i < bb; ++i) {
      h_l1[i] = f32_to_e4m3(dist(rng) * 2.0f);
    }
    init_from_l1(n_, k_, h_l1.data(), h_sc.data(), parent108, keep_host_b);
  }

  void init_from_l1(int n_, int k_, const uint8_t* h_l1, const uint8_t* h_sc,
                    const uint8_t parent108[108], bool keep_host_b) {
    init_impl(n_, k_, 0, h_l1, h_sc, nullptr, nullptr, parent108, keep_host_b);
  }

  void init_cat2_from_l1(int n0, int n1, int k_,
                         const uint8_t* h_l1_0, const uint8_t* h_sc_0,
                         const uint8_t* h_l1_1, const uint8_t* h_sc_1,
                         const uint8_t parent108[108], bool keep_host_b) {
    init_impl(n0 + n1, k_, n0, h_l1_0, h_sc_0, h_l1_1, h_sc_1, parent108, keep_host_b);
  }

  void init_catk_from_l1(int n_, int k_slice, int k_slices,
                         const uint8_t* h_l1_base, const uint8_t* h_sc_base,
                         const uint8_t parent108[108], bool keep_host_b,
                         int peel_mode = pearl::kPeelModeBf16) {
    init_impl(n_, k_slice * k_slices, 0, h_l1_base, h_sc_base, nullptr, nullptr, parent108, keep_host_b,
              k_slice, k_slices, peel_mode);
  }

  void init_from_l1_pm(int n_, int k_, const uint8_t* h_l1, const uint8_t* h_sc,
                       const uint8_t parent108[108], bool keep_host_b, int peel_mode) {
    init_impl(n_, k_, 0, h_l1, h_sc, nullptr, nullptr, parent108, keep_host_b, 0, 1, peel_mode);
  }

  void init_impl(int n_, int k_, int n_split,
                 const uint8_t* h_l1_0, const uint8_t* h_sc_0,
                 const uint8_t* h_l1_1, const uint8_t* h_sc_1,
                 const uint8_t parent108[108], bool keep_host_b,
                 int k_slice = 0, int k_slices = 1, int peel_mode = pearl::kPeelModeBf16) {
    n = n_;
    k = k_;
    const bool is_cat2 = (h_l1_1 != nullptr && h_sc_1 != nullptr && n_split > 0);
    const bool is_catk = (k_slices > 1 && k_slice > 0);
    const size_t bb = size_t(n) * size_t(k);
    const size_t bsc = size_t(n) * size_t(k / 8);
    const int n0 = is_cat2 ? n_split : n;
    const int n1 = is_cat2 ? (n - n_split) : 0;
    const size_t bb0 = size_t(n0) * size_t(k);
    const size_t sb0 = size_t(n0 / 32) * size_t(k / 32);
    const size_t bb1 = size_t(n1) * size_t(k);
    const size_t sb1 = size_t(n1 / 32) * size_t(k / 32);

    uint8_t *d_l1_0 = nullptr, *d_ue_0 = nullptr, *d_l1_1 = nullptr, *d_ue_1 = nullptr;
    int8_t* d_bc = nullptr;
    uint16_t* d_bs = nullptr;
    float *d_ssq = nullptr, *d_amax = nullptr;
    uint32_t *d_kb = nullptr, *d_rbc = nullptr, *d_rbs = nullptr, *d_scr = nullptr;
    size_t ml = (bb + 1023) / 1024;
    size_t mls = (bsc * 2 + 1023) / 1024;

    CUDA_CHECK(cudaMalloc(&d_l1_0, bb0));
    CUDA_CHECK(cudaMalloc(&d_ue_0, sb0));
    if (is_cat2) {
      CUDA_CHECK(cudaMalloc(&d_l1_1, bb1));
      CUDA_CHECK(cudaMalloc(&d_ue_1, sb1));
    }
    CUDA_CHECK(cudaMalloc(&d_bc, bb));
    CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2));
    CUDA_CHECK(cudaMalloc(&d_ssq, size_t(n) * 4));
    CUDA_CHECK(cudaMalloc(&d_amax, size_t(n) * 4));
    CUDA_CHECK(cudaMalloc(&d_kb, 32));
    CUDA_CHECK(cudaMalloc(&d_rbc, 32));
    CUDA_CHECK(cudaMalloc(&d_rbs, 32));
    CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
    CUDA_CHECK(cudaMalloc(&d_b_prime, bb));
    CUDA_CHECK(cudaMalloc(&d_b_peel, size_t(n) * 64 * 2));
    CUDA_CHECK(cudaMalloc(&d_inv_alpha_b, size_t(n) * 4));
    CUDA_CHECK(cudaMalloc(&d_f_a, size_t(k) * 32));
    CUDA_CHECK(cudaMalloc(&d_f_b, size_t(k) * 32));
    CUDA_CHECK(cudaMalloc(&d_f_b_t, size_t(k) * 32));
    CUDA_CHECK(cudaMalloc(&d_hb, 32));
    CUDA_CHECK(cudaMalloc(&d_seed_b, 32));
    CUDA_CHECK(cudaMalloc(&d_nk_b, 32));

    CUDA_CHECK(cudaMemcpy(d_l1_0, h_l1_0, bb0, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ue_0, h_sc_0, sb0, cudaMemcpyHostToDevice));
    if (is_cat2) {
      CUDA_CHECK(cudaMemcpy(d_l1_1, h_l1_1, bb1, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ue_1, h_sc_1, sb1, cudaMemcpyHostToDevice));
    }

    uint8_t kb[32];
    pearl_v4_key_b(parent108, kb);
    CUDA_CHECK(cudaMemcpy(d_kb, kb, 32, cudaMemcpyHostToDevice));

    if (is_catk) {
      pearl::launch_prequant_mia_l1_fp8_catk(d_l1_0, d_ue_0, k_slice, k_slices,
                                            d_bc, d_bs, d_ssq, d_amax, n, k, 0);
    } else if (is_cat2) {
      pearl::launch_prequant_mia_l1_fp8_cat2(d_l1_0, d_ue_0, d_l1_1, d_ue_1, n_split,
                                            d_bc, d_bs, d_ssq, d_amax, n, k, 0);
    } else {
      pearl::launch_prequant_mia_l1_fp8(d_l1_0, d_ue_0, d_bc, d_bs, d_ssq, d_amax, n, k, 0);
    }
    pearl::launch_merkle_roots_pair_1024(d_bc, bb, d_bs, bsc * 2, d_kb, d_scr, d_rbc, d_rbs, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint8_t rbc[32], rbs[32], hb[32], sb[32], nkb[32];
    CUDA_CHECK(cudaMemcpy(rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
    if (keep_host_b) {
      h_b_codes.resize(bb);
      h_b_scales.resize(bsc);
      CUDA_CHECK(cudaMemcpy(h_b_codes.data(), d_bc, bb, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_b_scales.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));
    }
    pearl_v4_operand_digest(rbc, rbs, kb, hb);
    pearl_v4_seed_b(hb, kb, k, 32, n, pearl::kHashId1024, 128, sb, nkb);
    CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seed_b, sb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk_b, nkb, 32, cudaMemcpyHostToDevice));
    pearl::launch_generate_noise_lines(d_nk_b, 0, 1, d_f_a, k, 0);
    pearl::launch_generate_noise_lines(d_nk_b, 1, 1, d_f_b, k, 0, d_f_b_t);
    pearl::launch_noisy_quant(d_bc, d_bs, d_ssq, d_amax, d_nk_b, 1, d_f_b, d_f_a,
                              d_b_prime, nullptr, d_inv_alpha_b, d_b_peel, n, k, 0,
                              false, nullptr, nullptr, nullptr, peel_mode);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_l1_0));
    CUDA_CHECK(cudaFree(d_ue_0));
    if (d_l1_1) CUDA_CHECK(cudaFree(d_l1_1));
    if (d_ue_1) CUDA_CHECK(cudaFree(d_ue_1));
    CUDA_CHECK(cudaFree(d_bc));
    CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_ssq));
    CUDA_CHECK(cudaFree(d_amax));
    CUDA_CHECK(cudaFree(d_kb));
    CUDA_CHECK(cudaFree(d_rbc));
    CUDA_CHECK(cudaFree(d_rbs));
    CUDA_CHECK(cudaFree(d_scr));
  }

  void destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_b_prime); freep(d_b_peel); freep(d_inv_alpha_b);
    freep(d_f_a); freep(d_f_b); freep(d_f_b_t); freep(d_hb); freep(d_seed_b); freep(d_nk_b);
  }
};

struct PingPongWs {
  size_t max_m = 4096;
  size_t max_mk = 20971520ull;  // 20 MiB (covers 2048*8192=16 MiB and 4096*5120=20 MiB)
  int8_t* d_ac[2] = {};
  uint16_t* d_as[2] = {};
  float* d_ssq[2] = {};
  float* d_amax[2] = {};
  float* d_inva[2] = {};
  uint8_t* d_ap[2] = {};
  __nv_bfloat16* d_apeel[2] = {};
  uint32_t* d_rac[2] = {};
  uint32_t* d_ras[2] = {};
  uint32_t* d_scr[2] = {};
  int32_t* d_merkle_cnt[2] = {};
  pearl::DeviceAKeys* d_ak[2] = {};
  int8_t* d_snap_ac = nullptr;
  uint16_t* d_snap_as = nullptr;
  pearl::HitRecord* h_hit = nullptr;
  pearl::DecodeStats* h_dec_stats = nullptr;
  pearl::DecodeStats* d_dec_stats = nullptr;

  cudaStream_t st = nullptr;
  cudaStream_t prep_norm = nullptr;
  cudaStream_t prep_hiprio = nullptr;
  cudaEvent_t ev_base = nullptr;
  cudaEvent_t ev_a_ready[2] = {};
  cudaEvent_t ev_gdone[2] = {};
  cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr;

  void init() {
    size_t ml = (max_mk + 1023) / 1024;
    size_t mls = (((max_mk / 8) * 2) + 1023) / 1024;
    for (int s = 0; s < 2; ++s) {
      CUDA_CHECK(cudaMalloc(&d_ac[s], max_mk));
      CUDA_CHECK(cudaMalloc(&d_as[s], (max_mk / 8) * 2));
      CUDA_CHECK(cudaMalloc(&d_ssq[s], max_m * 4));
      CUDA_CHECK(cudaMalloc(&d_amax[s], max_m * 4));
      CUDA_CHECK(cudaMalloc(&d_inva[s], max_m * 4));
      CUDA_CHECK(cudaMalloc(&d_ap[s], max_mk));
      CUDA_CHECK(cudaMalloc(&d_apeel[s], max_m * 64 * 2));
      CUDA_CHECK(cudaMalloc(&d_rac[s], 32));
      CUDA_CHECK(cudaMalloc(&d_ras[s], 32));
      CUDA_CHECK(cudaMalloc(&d_scr[s], 2 * (ml + mls) * 32));
      CUDA_CHECK(cudaMalloc(&d_merkle_cnt[s], sizeof(int32_t)));
      CUDA_CHECK(cudaMemset(d_merkle_cnt[s], 0, sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&d_ak[s], sizeof(pearl::DeviceAKeys)));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_a_ready[s], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_gdone[s], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaMalloc(&d_snap_ac, max_mk));
    CUDA_CHECK(cudaMalloc(&d_snap_as, (max_mk / 8) * 2));
    CUDA_CHECK(cudaMallocHost(&h_hit, sizeof(pearl::HitRecord)));
    std::memset(h_hit, 0, sizeof(pearl::HitRecord));
    CUDA_CHECK(cudaHostAlloc(&h_dec_stats, sizeof(pearl::DecodeStats), cudaHostAllocMapped));
    std::memset(h_dec_stats, 0, sizeof(pearl::DecodeStats));
    CUDA_CHECK(cudaHostGetDevicePointer(&d_dec_stats, h_dec_stats, 0));

    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&prep_norm, cudaStreamNonBlocking));
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && hi < 0) {
      CUDA_CHECK(cudaStreamCreateWithPriority(&prep_hiprio, cudaStreamNonBlocking, hi));
    } else {
      CUDA_CHECK(cudaStreamCreateWithFlags(&prep_hiprio, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_base, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreate(&ev_t0));
    CUDA_CHECK(cudaEventCreate(&ev_t1));
  }

  void destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    for (int s = 0; s < 2; ++s) {
      freep(d_ac[s]); freep(d_as[s]); freep(d_ssq[s]); freep(d_amax[s]);
      freep(d_inva[s]); freep(d_ap[s]); freep(d_apeel[s]);
      freep(d_rac[s]); freep(d_ras[s]); freep(d_scr[s]); freep(d_merkle_cnt[s]); freep(d_ak[s]);
      if (ev_a_ready[s]) cudaEventDestroy(ev_a_ready[s]);
      if (ev_gdone[s]) cudaEventDestroy(ev_gdone[s]);
    }
    freep(d_snap_ac); freep(d_snap_as);
    if (h_hit) cudaFreeHost(h_hit);
    if (h_dec_stats) cudaFreeHost(h_dec_stats);
    if (st) cudaStreamDestroy(st);
    if (prep_norm) cudaStreamDestroy(prep_norm);
    if (prep_hiprio) cudaStreamDestroy(prep_hiprio);
    if (ev_base) cudaEventDestroy(ev_base);
    if (ev_t0) cudaEventDestroy(ev_t0);
    if (ev_t1) cudaEventDestroy(ev_t1);
  }
};

template <typename Fn>
static double time_us(PingPongWs& ws, int warmup, int iters, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  CUDA_CHECK(cudaEventRecord(ws.ev_t0, ws.st));
  for (int i = 0; i < iters; ++i) fn();
  CUDA_CHECK(cudaEventRecord(ws.ev_t1, ws.st));
  CUDA_CHECK(cudaEventSynchronize(ws.ev_t1));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ws.ev_t0, ws.ev_t1));
  return double(ms) * 1e3 / double(iters);
}

static void fill_fp8_input(int M, int K, uint32_t seed, uint8_t*& d_x, uint8_t*& d_xs) {
  const size_t ab = size_t(M) * size_t(K);
  const size_t asc = size_t(M) * size_t(K / 32);
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<uint8_t> hx(ab), hxs(asc, 127u);
  for (size_t i = 0; i < ab; ++i) hx[i] = f32_to_e4m3(dist(rng) * 1.5f);
  CUDA_CHECK(cudaMalloc(&d_x, ab));
  CUDA_CHECK(cudaMalloc(&d_xs, asc));
  CUDA_CHECK(cudaMemcpy(d_x, hx.data(), ab, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs, hxs.data(), asc, cudaMemcpyHostToDevice));
}

struct StageTimes {
  double pq_merkle_fused = 0;
  double pq_only = 0;
  double merkle_only = 0;
  double finalize = 0;
  double noisy_quant = 0;
  double infer_gemm = 0;
  double mine_gemm = 0;
};

static StageTimes bench_single_shape(const char* name, int M, int N, int K,
                                     const uint8_t parent108[108], const uint32_t* d_ka,
                                     const uint8_t target32[32], PingPongWs& ws,
                                     int warmup, int iters) {
  PreparedSliceB B;
  B.init(N, K, parent108, 1001u + uint32_t(N ^ K), false);

  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 2001u + uint32_t(M ^ K), d_x, d_xs);
  __nv_bfloat16* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, size_t(M) * size_t(N) * 2));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  const size_t ab = size_t(M) * size_t(K);
  const size_t asc = size_t(M) * size_t(K / 8);

  StageTimes r{};
  r.pq_merkle_fused = time_us(ws, warmup, iters, [&] {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st);
  });
  r.pq_only = time_us(ws, warmup, iters, [&] {
    pearl::launch_prequant_row_fp8(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], M, K, ws.st);
  });
  r.merkle_only = time_us(ws, warmup, iters, [&] {
    pearl::launch_merkle_roots_pair_1024(ws.d_ac[0], ab, ws.d_as[0], asc * 2, d_ka, ws.d_scr[0],
                                         ws.d_rac[0], ws.d_ras[0], ws.st);
  });
  r.finalize = time_us(ws, warmup, iters, [&] {
    pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, B.d_seed_b, M, pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
  });
  r.noisy_quant = time_us(ws, warmup, iters, [&] {
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              B.d_f_a, B.d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0], M, K, ws.st);
  });
  r.infer_gemm = time_us(ws, warmup, iters, [&] {
    pearl::launch_infer_gemm_sm121(ws.d_ap[0], B.d_b_prime, ws.d_apeel[0], B.d_b_peel, ws.d_inva[0], B.d_inv_alpha_b,
                                   d_out, M, N, K, ws.d_ak[0], B.d_hb, d_bnd, 1u, 0u, ws.h_hit,
                                   ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
  });
  r.mine_gemm = time_us(ws, warmup, iters, [&] {
    pearl::launch_mine_gemm_sm121(ws.d_ap[0], B.d_b_prime, M, N, K, ws.d_ak[0], B.d_hb, d_bnd, 1u, 0u,
                                  ws.h_hit, ws.d_snap_ac, ws.d_ac[0], ws.st);
  });

  const double prep = r.pq_merkle_fused + r.finalize + r.noisy_quant;
  const double tot = prep + r.infer_gemm;
  const double peel_epi = r.infer_gemm - r.mine_gemm;
  const double gemm_tflops = (2.0 * double(M) * double(N) * double(K) * 1e-12) / (r.infer_gemm * 1e-6);
  std::printf("%-20s %4dx%4dx%4d | %7.1f (%5.1f+%5.1f) | %5.1f | %6.1f | %7.1f (%+5.1f peel) | %7.1f (%4.1f%% prep, %5.1f TF/s)\n",
              name, M, N, K, r.pq_merkle_fused, r.pq_only, r.merkle_only, r.finalize, r.noisy_quant,
              r.infer_gemm, peel_epi, tot, 100.0 * prep / tot, gemm_tflops);

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_bnd));
  B.destroy();
  return r;
}

struct NowriteCompareResult {
  double leg_pq_us = 0;
  double leg_nq_us = 0;
  double leg_tot_us = 0;
  double nw_pq_us = 0;
  double nw_nq_us = 0;
  double nw_tot_us = 0;
  bool bit_exact = false;
};

static NowriteCompareResult bench_nowrite_a_compare(const char* name, int M, int N, int K,
                                                    const uint8_t parent108[108], const uint32_t* d_ka,
                                                    const uint8_t target32[32], PingPongWs& ws,
                                                    int warmup, int iters) {
  PreparedSliceB B;
  B.init(N, K, parent108, 1201u + uint32_t(N ^ K), false);

  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 2201u + uint32_t(M ^ K), d_x, d_xs);
  __nv_bfloat16* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, size_t(M) * size_t(N) * 2));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  const uint8_t hid_a = pearl::select_a_hash_id(M, K, false);
  const size_t ab = size_t(M) * size_t(K);

  // Bit-exactness check: slot 0 = legacy (write_codes=true + noisyq), slot 1 = Wave A (write_codes=false + noisyq_from_fp8)
  pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                        d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                        B.d_seed_b, hid_a, 4, ws.d_ak[0], nullptr, /*write_codes=*/true);
  pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                            B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                            M, K, ws.st, /*f_other_tiled_t=*/true);
  pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, nullptr, nullptr, ws.d_ssq[1], ws.d_amax[1],
                                        d_ka, ws.d_scr[1], ws.d_rac[1], ws.d_ras[1], M, K, ws.st,
                                        B.d_seed_b, hid_a, 4, ws.d_ak[1], nullptr, /*write_codes=*/false);
  pearl::launch_noisy_quant_from_fp8(d_x, d_xs, ws.d_ssq[1], ws.d_amax[1], ws.d_ak[1]->noise_key_a,
                                     B.d_f_a, B.d_f_b_t, ws.d_ap[1], nullptr, ws.d_inva[1], ws.d_apeel[1],
                                     M, K, ws.st, /*f_other_tiled_t=*/true);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::vector<uint8_t> ap0(ab), ap1(ab);
  std::vector<float> ia0(M), ia1(M);
  std::vector<uint16_t> p0(size_t(M) * 64), p1(size_t(M) * 64);
  pearl::DeviceAKeys ak0{}, ak1{};
  CUDA_CHECK(cudaMemcpy(ap0.data(), ws.d_ap[0], ab, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ap1.data(), ws.d_ap[1], ab, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ia0.data(), ws.d_inva[0], size_t(M) * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ia1.data(), ws.d_inva[1], size_t(M) * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(p0.data(), ws.d_apeel[0], size_t(M) * 64 * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(p1.data(), ws.d_apeel[1], size_t(M) * 64 * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&ak0, ws.d_ak[0], sizeof(ak0), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&ak1, ws.d_ak[1], sizeof(ak1), cudaMemcpyDeviceToHost));

  NowriteCompareResult res{};
  bool peel_exact = false;
  if (pearl::mxfp8_peel_env_enabled()) {
    const uint8_t* b0 = reinterpret_cast<const uint8_t*>(p0.data());
    const uint8_t* b1 = reinterpret_cast<const uint8_t*>(p1.data());
    const size_t ue_off = pearl::peel_ue_offset(M);
    peel_exact = (std::memcmp(b0, b1, size_t(M) * 64) == 0) &&
                 (std::memcmp(b0 + ue_off, b1 + ue_off, size_t(M) * 2) == 0);
  } else {
    peel_exact = (std::memcmp(p0.data(), p1.data(), size_t(M) * 64 * 2) == 0);
  }
  res.bit_exact = (std::memcmp(ap0.data(), ap1.data(), ab) == 0) &&
                  (std::memcmp(ia0.data(), ia1.data(), size_t(M) * 4) == 0) &&
                  peel_exact &&
                  (std::memcmp(ak0.ha, ak1.ha, 32) == 0) &&
                  (std::memcmp(ak0.jackpot_key, ak1.jackpot_key, 32) == 0);

  if (iters > 0) {
    res.leg_pq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B.d_seed_b, hid_a, 4, ws.d_ak[0], nullptr, /*write_codes=*/true);
    });
    res.leg_nq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st, /*f_other_tiled_t=*/true);
    });
    res.leg_tot_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B.d_seed_b, hid_a, 4, ws.d_ak[0], nullptr, /*write_codes=*/true);
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st, /*f_other_tiled_t=*/true);
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], B.d_b_prime, ws.d_apeel[0], B.d_b_peel, ws.d_inva[0], B.d_inv_alpha_b,
                                     d_out, M, N, K, ws.d_ak[0], B.d_hb, d_bnd, 1u, 0u, ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
    });
    res.nw_pq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, nullptr, nullptr, ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B.d_seed_b, hid_a, 4, ws.d_ak[0], nullptr, /*write_codes=*/false);
    });
    res.nw_nq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_noisy_quant_from_fp8(d_x, d_xs, ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a,
                                         B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                         M, K, ws.st, /*f_other_tiled_t=*/true);
    });
    res.nw_tot_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, nullptr, nullptr, ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B.d_seed_b, hid_a, 4, ws.d_ak[0], nullptr, /*write_codes=*/false);
      pearl::launch_noisy_quant_from_fp8(d_x, d_xs, ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a,
                                         B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                         M, K, ws.st, /*f_other_tiled_t=*/true);
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], B.d_b_prime, ws.d_apeel[0], B.d_b_peel, ws.d_inva[0], B.d_inv_alpha_b,
                                     d_out, M, N, K, ws.d_ak[0], B.d_hb, d_bnd, 1u, 0u, ws.h_hit,
                                     ws.d_snap_ac, reinterpret_cast<const int8_t*>(d_x), ws.d_snap_as, ws.d_as[0], ws.st);
    });
    const double prep_save = (res.leg_pq_us + res.leg_nq_us) - (res.nw_pq_us + res.nw_nq_us);
    const double e2e_save = res.leg_tot_us - res.nw_tot_us;
    std::printf("%-20s %4dx%4dx%4d | leg_prep:%5.1f+%5.1f=%6.1f | nw_prep:%5.1f+%5.1f=%6.1f (%+5.1f) | E2E:%6.1f->%6.1f (%+5.1f, %+4.1f%%) | exact=%s\n",
                name, M, N, K, res.leg_pq_us, res.leg_nq_us, res.leg_pq_us + res.leg_nq_us,
                res.nw_pq_us, res.nw_nq_us, res.nw_pq_us + res.nw_nq_us, prep_save,
                res.leg_tot_us, res.nw_tot_us, e2e_save, 100.0 * e2e_save / std::max(res.leg_tot_us, 1e-6),
                res.bit_exact ? "PASS" : "FAIL");
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_bnd));
  B.destroy();
  return res;
}

struct OverlapResult {
  double serial_us = 0;
  double norm_us = 0;
  double hiprio_us = 0;
  bool bit_exact = false;
  bool zk_verified = false;
};

static OverlapResult bench_shared_a_batch(const char* name, int M, const std::vector<int>& Ns, int K,
                                          const uint8_t parent108[108], const uint8_t proposed76[76],
                                          const uint32_t* d_ka, const uint8_t target32[32],
                                          PingPongWs& ws, int warmup, int iters, bool verify_zk) {
  const int count = int(Ns.size());
  std::vector<PreparedSliceB> Bs(count);
  std::vector<__nv_bfloat16*> d_outs_ser(count, nullptr);
  std::vector<__nv_bfloat16*> d_outs_ov(count, nullptr);
  for (int s = 0; s < count; ++s) {
    Bs[s].init(Ns[s], K, parent108, 3000u + uint32_t(s * 17 + Ns[s]), verify_zk);
    CUDA_CHECK(cudaMalloc(&d_outs_ser[s], size_t(M) * size_t(Ns[s]) * 2));
    CUDA_CHECK(cudaMalloc(&d_outs_ov[s], size_t(M) * size_t(Ns[s]) * 2));
  }
  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 4001u + uint32_t(M ^ K), d_x, d_xs);

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  auto run_serial = [&](std::vector<__nv_bfloat16*>& outs) {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st);
    for (int s = 0; s < count; ++s) {
      pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, Bs[s].d_seed_b, M,
                                    pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                Bs[s].d_f_a, Bs[s].d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st);
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], Bs[s].d_b_prime, ws.d_apeel[0], Bs[s].d_b_peel,
                                     ws.d_inva[0], Bs[s].d_inv_alpha_b, outs[s], M, Ns[s], K,
                                     ws.d_ak[0], Bs[s].d_hb, d_bnd, uint32_t(s + 1), uint32_t(s), ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
    }
  };

  auto run_overlap = [&](std::vector<__nv_bfloat16*>& outs, cudaStream_t prep_st) {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st);
    CUDA_CHECK(cudaEventRecord(ws.ev_base, ws.st));
    pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, Bs[0].d_seed_b, M,
                                  pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              Bs[0].d_f_a, Bs[0].d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                              M, K, ws.st);
    for (int s = 0; s < count; ++s) {
      const int cur = s & 1;
      const int nxt = cur ^ 1;
      if (s > 0) CUDA_CHECK(cudaStreamWaitEvent(ws.st, ws.ev_a_ready[cur], 0));
      pearl::launch_infer_gemm_sm121(ws.d_ap[cur], Bs[s].d_b_prime, ws.d_apeel[cur], Bs[s].d_b_peel,
                                     ws.d_inva[cur], Bs[s].d_inv_alpha_b, outs[s], M, Ns[s], K,
                                     ws.d_ak[cur], Bs[s].d_hb, d_bnd, uint32_t(s + 1), uint32_t(s), ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
      if (s + 2 < count) CUDA_CHECK(cudaEventRecord(ws.ev_gdone[cur], ws.st));
      if (s + 1 < count) {
        if (s == 0) CUDA_CHECK(cudaStreamWaitEvent(prep_st, ws.ev_base, 0));
        else CUDA_CHECK(cudaStreamWaitEvent(prep_st, ws.ev_gdone[nxt], 0));
        pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, Bs[s + 1].d_seed_b, M,
                                      pearl::kHashId1024, 4, ws.d_ak[nxt], prep_st);
        pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[nxt]->noise_key_a, 0,
                                  Bs[s + 1].d_f_a, Bs[s + 1].d_f_b, ws.d_ap[nxt], nullptr,
                                  ws.d_inva[nxt], ws.d_apeel[nxt], M, K, prep_st);
        CUDA_CHECK(cudaEventRecord(ws.ev_a_ready[nxt], prep_st));
      }
    }
  };

  // Bit-exactness check: serial vs 2-stream overlapped
  OverlapResult res{};
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_serial(d_outs_ser);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_overlap(d_outs_ov, ws.prep_hiprio);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  auto rel_l2_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t ua = uint32_t(a[i]) << 16, ub = uint32_t(b[i]) << 16;
      float fa, fb;
      std::memcpy(&fa, &ua, 4);
      std::memcpy(&fb, &ub, 4);
      double d = double(fa) - double(fb);
      err2 += d * d;
      ref2 += double(fa) * double(fa);
    }
    return std::sqrt(err2 / std::max(ref2, 1e-12));
  };
  res.bit_exact = true;
  for (int s = 0; s < count; ++s) {
    const size_t elems = size_t(M) * size_t(Ns[s]);
    std::vector<uint16_t> a(elems), b(elems);
    CUDA_CHECK(cudaMemcpy(a.data(), d_outs_ser[s], elems * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), d_outs_ov[s], elems * 2, cudaMemcpyDeviceToHost));
    if (rel_l2_bf16(a, b) > 1e-4) res.bit_exact = false;
  }

  if (verify_zk) {
    uint8_t easy_t[32], easy_b[32];
    pearl_v4_nbits_to_target(0x1e0fffffu, easy_t);
    pearl_v4_compute_bound(easy_t, 4, 128, K, easy_b);
    CUDA_CHECK(cudaMemcpy(d_bnd, easy_b, 32, cudaMemcpyHostToDevice));
    std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
    run_overlap(d_outs_ov, ws.prep_hiprio);
    CUDA_CHECK(cudaStreamSynchronize(ws.st));
    if (ws.h_hit->found) {
      int hs = int(ws.h_hit->layer_id);
      if (hs >= 0 && hs < count && !Bs[hs].h_b_codes.empty()) {
        size_t ab = size_t(M) * size_t(K), asc = size_t(M) * size_t(K / 8);
        std::vector<int8_t> hac(ab);
        std::vector<uint16_t> has(asc);
        CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
        PearlV4ProofRequest req{};
        req.proposed_header76 = proposed76;
        req.ancestor_headers = parent108;
        req.num_ancestors = 1;
        req.ancestor_index = 0;
        req.nbits_override = 0x1e0fffffu;
        req.m = M; req.n = Ns[hs]; req.k = K; req.r = 32;
        req.hash_id_a = pearl::kHashId1024;
        req.hash_id_b = pearl::kHashId1024;
        req.tile_rows = 4; req.tile_cols = 128;
        req.tile_row_idx = ws.h_hit->tile_row;
        req.tile_col_idx = ws.h_hit->tile_col;
        req.a_codes = hac.data();
        req.a_scales = has.data();
        req.b_codes = Bs[hs].h_b_codes.data();
        req.b_scales = Bs[hs].h_b_scales.data();
        char *b64 = nullptr, *err = nullptr;
        int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
        if (rc == 0) {
          res.zk_verified = true;
          pearl_v4_free_string(b64);
        } else {
          std::fprintf(stderr, "  [FAIL] zk-pow verify failed on shared-A slice %d: %s\n", hs, err ? err : "(null)");
          if (err) pearl_v4_free_string(err);
        }
      }
    }
    CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));
  }

  if (iters > 0) {
    res.serial_us = time_us(ws, warmup, iters, [&] { run_serial(d_outs_ser); });
    res.norm_us = time_us(ws, warmup, iters, [&] { run_overlap(d_outs_ov, ws.prep_norm); });
    res.hiprio_us = time_us(ws, warmup, iters, [&] { run_overlap(d_outs_ov, ws.prep_hiprio); });
    const double best = std::min(res.norm_us, res.hiprio_us);
    const double saved = res.serial_us - best;
    std::printf("%-24s | 1-st: %7.1f us | 2-st(norm): %7.1f us | 2-st(hi): %7.1f us | save: %+6.1f us (%+5.1f%%) | exact=%s%s\n",
                name, res.serial_us, res.norm_us, res.hiprio_us, saved, 100.0 * saved / res.serial_us,
                res.bit_exact ? "PASS" : "FAIL",
                verify_zk ? (res.zk_verified ? " zk=PASS" : " zk=FAIL") : "");
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_bnd));
  for (int s = 0; s < count; ++s) {
    CUDA_CHECK(cudaFree(d_outs_ser[s]));
    CUDA_CHECK(cudaFree(d_outs_ov[s]));
    Bs[s].destroy();
  }
  return res;
}

static OverlapResult bench_pipelined_indep_a(const char* name, int M, int N, int K, int nslices, bool sum4_last,
                                             const uint8_t parent108[108], const uint8_t proposed76[76],
                                             const uint32_t* d_ka, const uint8_t target32[32],
                                             PingPongWs& ws, int warmup, int iters, bool verify_zk) {
  std::vector<PreparedSliceB> Bs(nslices);
  std::vector<uint8_t*> d_xs_fp8(nslices, nullptr), d_xs_sc(nslices, nullptr);
  for (int s = 0; s < nslices; ++s) {
    Bs[s].init(N, K, parent108, 5000u + uint32_t(s * 29 + M), verify_zk);
    fill_fp8_input(M, K, 6000u + uint32_t(s * 31 + M), d_xs_fp8[s], d_xs_sc[s]);
  }
  const size_t slot_elems = size_t(M) * size_t(N);
  __nv_bfloat16 *d_part_ser = nullptr, *d_part_ov = nullptr, *d_sub_ser = nullptr, *d_sub_ov = nullptr;
  CUDA_CHECK(cudaMalloc(&d_part_ser, size_t(std::max(4, nslices)) * slot_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_part_ov, size_t(std::max(4, nslices)) * slot_elems * 2));
  CUDA_CHECK(cudaMemset(d_part_ser, 0, size_t(std::max(4, nslices)) * slot_elems * 2));
  CUDA_CHECK(cudaMemset(d_part_ov, 0, size_t(std::max(4, nslices)) * slot_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_sub_ser, slot_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_sub_ov, slot_elems * 2));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  auto run_serial = [&](__nv_bfloat16* d_part, __nv_bfloat16* d_sub) {
    for (int s = 0; s < nslices; ++s) {
      const bool is_last = sum4_last && (s == nslices - 1);
      __nv_bfloat16* out_s = is_last ? d_sub : (d_part + size_t(s) * slot_elems);
      const __nv_bfloat16* sum3 = is_last ? d_part : nullptr;
      pearl::launch_prequant_row_fp8_merkle(d_xs_fp8[s], d_xs_sc[s], ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                           d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st);
      pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, Bs[s].d_seed_b, M,
                                    pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                Bs[s].d_f_a, Bs[s].d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st);
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], Bs[s].d_b_prime, ws.d_apeel[0], Bs[s].d_b_peel,
                                     ws.d_inva[0], Bs[s].d_inv_alpha_b, out_s, M, N, K,
                                     ws.d_ak[0], Bs[s].d_hb, d_bnd, uint32_t(s + 1), uint32_t(s), ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
                                     sum3, is_last ? slot_elems : 0, nullptr);
    }
  };

  auto run_overlap = [&](__nv_bfloat16* d_part, __nv_bfloat16* d_sub, cudaStream_t prep_st) {
    CUDA_CHECK(cudaEventRecord(ws.ev_base, ws.st));
    pearl::launch_prequant_row_fp8_merkle(d_xs_fp8[0], d_xs_sc[0], ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st);
    pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, Bs[0].d_seed_b, M,
                                  pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              Bs[0].d_f_a, Bs[0].d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                              M, K, ws.st);
    for (int s = 0; s < nslices; ++s) {
      const int cur = s & 1;
      const int nxt = cur ^ 1;
      const bool is_last = sum4_last && (s == nslices - 1);
      __nv_bfloat16* out_s = is_last ? d_sub : (d_part + size_t(s) * slot_elems);
      const __nv_bfloat16* sum3 = is_last ? d_part : nullptr;
      if (s > 0) CUDA_CHECK(cudaStreamWaitEvent(ws.st, ws.ev_a_ready[cur], 0));
      pearl::launch_infer_gemm_sm121(ws.d_ap[cur], Bs[s].d_b_prime, ws.d_apeel[cur], Bs[s].d_b_peel,
                                     ws.d_inva[cur], Bs[s].d_inv_alpha_b, out_s, M, N, K,
                                     ws.d_ak[cur], Bs[s].d_hb, d_bnd, uint32_t(s + 1), uint32_t(s), ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[cur], ws.d_snap_as, ws.d_as[cur], ws.st,
                                     sum3, is_last ? slot_elems : 0, nullptr);
      if (s + 2 < nslices) CUDA_CHECK(cudaEventRecord(ws.ev_gdone[cur], ws.st));
      if (s + 1 < nslices) {
        if (s == 0) CUDA_CHECK(cudaStreamWaitEvent(prep_st, ws.ev_base, 0));
        else CUDA_CHECK(cudaStreamWaitEvent(prep_st, ws.ev_gdone[nxt], 0));
        pearl::launch_prequant_row_fp8_merkle(d_xs_fp8[s + 1], d_xs_sc[s + 1],
                                             ws.d_ac[nxt], ws.d_as[nxt], ws.d_ssq[nxt], ws.d_amax[nxt],
                                             d_ka, ws.d_scr[nxt], ws.d_rac[nxt], ws.d_ras[nxt], M, K, prep_st);
        pearl::launch_finalize_a_keys(ws.d_rac[nxt], ws.d_ras[nxt], d_ka, Bs[s + 1].d_seed_b, M,
                                      pearl::kHashId1024, 4, ws.d_ak[nxt], prep_st);
        pearl::launch_noisy_quant(ws.d_ac[nxt], ws.d_as[nxt], ws.d_ssq[nxt], ws.d_amax[nxt],
                                  ws.d_ak[nxt]->noise_key_a, 0, Bs[s + 1].d_f_a, Bs[s + 1].d_f_b,
                                  ws.d_ap[nxt], nullptr, ws.d_inva[nxt], ws.d_apeel[nxt], M, K, prep_st);
        CUDA_CHECK(cudaEventRecord(ws.ev_a_ready[nxt], prep_st));
      }
    }
  };

  OverlapResult res{};
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_serial(d_part_ser, d_sub_ser);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_overlap(d_part_ov, d_sub_ov, ws.prep_hiprio);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::vector<uint16_t> a(slot_elems), b(slot_elems);
  CUDA_CHECK(cudaMemcpy(a.data(), sum4_last ? d_sub_ser : d_part_ser, slot_elems * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), sum4_last ? d_sub_ov : d_part_ov, slot_elems * 2, cudaMemcpyDeviceToHost));
  double err2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < slot_elems; ++i) {
    uint32_t ua = uint32_t(a[i]) << 16, ub = uint32_t(b[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &ua, 4);
    std::memcpy(&fb, &ub, 4);
    double d = double(fa) - double(fb);
    err2 += d * d;
    ref2 += double(fa) * double(fa);
  }
  res.bit_exact = (std::sqrt(err2 / std::max(ref2, 1e-12)) < 1e-4);

  if (verify_zk) {
    uint8_t easy_t[32], easy_b[32];
    pearl_v4_nbits_to_target(0x1e0fffffu, easy_t);
    pearl_v4_compute_bound(easy_t, 4, 128, K, easy_b);
    CUDA_CHECK(cudaMemcpy(d_bnd, easy_b, 32, cudaMemcpyHostToDevice));
    std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
    run_overlap(d_part_ov, d_sub_ov, ws.prep_hiprio);
    CUDA_CHECK(cudaStreamSynchronize(ws.st));
    if (ws.h_hit->found) {
      int hs = int(ws.h_hit->layer_id);
      size_t ab = size_t(M) * size_t(K), asc = size_t(M) * size_t(K / 8);
      std::vector<int8_t> hac(ab);
      std::vector<uint16_t> has(asc);
      CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76;
      req.ancestor_headers = parent108;
      req.num_ancestors = 1;
      req.ancestor_index = 0;
      req.nbits_override = 0x1e0fffffu;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = pearl::kHashId1024;
      req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = ws.h_hit->tile_row;
      req.tile_col_idx = ws.h_hit->tile_col;
      req.a_codes = hac.data();
      req.a_scales = has.data();
      req.b_codes = Bs[hs].h_b_codes.data();
      req.b_scales = Bs[hs].h_b_scales.data();
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc == 0) {
        res.zk_verified = true;
        pearl_v4_free_string(b64);
      } else {
        std::fprintf(stderr, "  [FAIL] zk-pow verify failed on pipelined slice %d: %s\n", hs, err ? err : "(null)");
        if (err) pearl_v4_free_string(err);
      }
    }
    CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));
  }

  if (iters > 0) {
    res.serial_us = time_us(ws, warmup, iters, [&] { run_serial(d_part_ser, d_sub_ser); });
    res.norm_us = time_us(ws, warmup, iters, [&] { run_overlap(d_part_ov, d_sub_ov, ws.prep_norm); });
    res.hiprio_us = time_us(ws, warmup, iters, [&] { run_overlap(d_part_ov, d_sub_ov, ws.prep_hiprio); });
    const double best = std::min(res.norm_us, res.hiprio_us);
    const double saved = res.serial_us - best;
    std::printf("%-24s | 1-st: %7.1f us | 2-st(norm): %7.1f us | 2-st(hi): %7.1f us | save: %+6.1f us (%+5.1f%%) | exact=%s%s\n",
                name, res.serial_us, res.norm_us, res.hiprio_us, saved, 100.0 * saved / res.serial_us,
                res.bit_exact ? "PASS" : "FAIL",
                verify_zk ? (res.zk_verified ? " zk=PASS" : " zk=FAIL") : "");
  }

  for (int s = 0; s < nslices; ++s) {
    CUDA_CHECK(cudaFree(d_xs_fp8[s]));
    CUDA_CHECK(cudaFree(d_xs_sc[s]));
    Bs[s].destroy();
  }
  CUDA_CHECK(cudaFree(d_part_ser));
  CUDA_CHECK(cudaFree(d_part_ov));
  CUDA_CHECK(cudaFree(d_sub_ser));
  CUDA_CHECK(cudaFree(d_sub_ov));
  CUDA_CHECK(cudaFree(d_bnd));
  return res;
}

struct Split2Result {
  double unfused_us = 0;
  double fused_us = 0;
  double fused_pq_us = 0;
  double fused_nq_us = 0;
  double fused_gemm_us = 0;
  bool split2_bit_exact = false;
  bool unfused_equiv = false;
  bool zk_verified = false;
  double rl_qa = 1.0;
  double rl_kv = 1.0;
};

static Split2Result bench_fused_wq_wkv_split2(const char* name, int M, int N0, int N1, int K,
                                              const uint8_t parent108[108], const uint8_t proposed76[76],
                                              const uint32_t* d_ka, const uint8_t target32[32],
                                              PingPongWs& ws, int warmup, int iters, bool verify_zk) {
  const int N = N0 + N1;
  // Generate shared L1 FP8 weights for wq_a (N0 x K) and wkv (N1 x K) so unfused and cat2-fused use identical weights
  std::mt19937 rng(9100u + uint32_t(M ^ N));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<uint8_t> h_l1_0(size_t(N0) * size_t(K)), h_sc_0(size_t(N0 / 32) * size_t(K / 32), 127u);
  std::vector<uint8_t> h_l1_1(size_t(N1) * size_t(K)), h_sc_1(size_t(N1 / 32) * size_t(K / 32), 127u);
  for (size_t i = 0; i < h_l1_0.size(); ++i) h_l1_0[i] = f32_to_e4m3(dist(rng) * 2.0f);
  for (size_t i = 0; i < h_l1_1.size(); ++i) h_l1_1[i] = f32_to_e4m3(dist(rng) * 2.0f);

  PreparedSliceB B_wqa, B_wkv, B_fused;
  B_wqa.init_from_l1(N0, K, h_l1_0.data(), h_sc_0.data(), parent108, false);
  B_wkv.init_from_l1(N1, K, h_l1_1.data(), h_sc_1.data(), parent108, false);
  B_fused.init_cat2_from_l1(N0, N1, K, h_l1_0.data(), h_sc_0.data(), h_l1_1.data(), h_sc_1.data(),
                            parent108, verify_zk);

  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 9200u + uint32_t(M ^ K), d_x, d_xs);

  __nv_bfloat16 *d_qa_ref = nullptr, *d_kv_ref = nullptr;
  __nv_bfloat16 *d_qa_f = nullptr, *d_kv_f = nullptr, *d_mono_f = nullptr;
  CUDA_CHECK(cudaMalloc(&d_qa_ref, size_t(M) * size_t(N0) * 2));
  CUDA_CHECK(cudaMalloc(&d_kv_ref, size_t(M) * size_t(N1) * 2));
  CUDA_CHECK(cudaMalloc(&d_qa_f, size_t(M) * size_t(N0) * 2));
  CUDA_CHECK(cudaMalloc(&d_kv_f, size_t(M) * size_t(N1) * 2));
  CUDA_CHECK(cudaMalloc(&d_mono_f, size_t(M) * size_t(N) * 2));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  auto run_unfused = [&] {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                         B_wqa.d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0]);
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              B_wqa.d_f_a, B_wqa.d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                              M, K, ws.st);
    pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_wqa.d_b_prime, ws.d_apeel[0], B_wqa.d_b_peel,
                                   ws.d_inva[0], B_wqa.d_inv_alpha_b, d_qa_ref, M, N0, K,
                                   ws.d_ak[0], B_wqa.d_hb, d_bnd, 1u, 0u, ws.h_hit,
                                   ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
    pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, B_wkv.d_seed_b, M,
                                  pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              B_wkv.d_f_a, B_wkv.d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                              M, K, ws.st);
    pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_wkv.d_b_prime, ws.d_apeel[0], B_wkv.d_b_peel,
                                   ws.d_inva[0], B_wkv.d_inv_alpha_b, d_kv_ref, M, N1, K,
                                   ws.d_ak[0], B_wkv.d_hb, d_bnd, 2u, 1u, ws.h_hit,
                                   ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
  };

  auto run_fused_prep = [&] {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                         B_fused.d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0]);
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              B_fused.d_f_a, B_fused.d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                              M, K, ws.st);
  };

  auto run_fused_split2 = [&] {
    run_fused_prep();
    pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_fused.d_b_prime, ws.d_apeel[0], B_fused.d_b_peel,
                                   ws.d_inva[0], B_fused.d_inv_alpha_b, d_qa_f, M, N, K,
                                   ws.d_ak[0], B_fused.d_hb, d_bnd, 3u, 2u, ws.h_hit,
                                   ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
                                   nullptr, 0, nullptr, d_kv_f, N0);
  };

  auto rel_l2_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
    if (a.size() != b.size() || a.empty()) return 1.0;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t ua = uint32_t(a[i]) << 16, ub = uint32_t(b[i]) << 16;
      float fa, fb;
      std::memcpy(&fa, &ua, 4);
      std::memcpy(&fb, &ub, 4);
      double d = double(fa) - double(fb);
      err2 += d * d;
      ref2 += double(fa) * double(fa);
    }
    return std::sqrt(err2 / std::max(ref2, 1e-12));
  };

  Split2Result res{};
  // 1. Run unfused reference
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_unfused();
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  // 2. Run fused prep ONCE, then run BOTH monolithic [M, N] and split2 ([M, N0], [M, N1]) on identical A'/A_peel
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_fused_prep();
  pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_fused.d_b_prime, ws.d_apeel[0], B_fused.d_b_peel,
                                 ws.d_inva[0], B_fused.d_inv_alpha_b, d_mono_f, M, N, K,
                                 ws.d_ak[0], B_fused.d_hb, d_bnd, 3u, 2u, ws.h_hit,
                                 ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
  pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_fused.d_b_prime, ws.d_apeel[0], B_fused.d_b_peel,
                                 ws.d_inva[0], B_fused.d_inv_alpha_b, d_qa_f, M, N, K,
                                 ws.d_ak[0], B_fused.d_hb, d_bnd, 3u, 2u, ws.h_hit,
                                 ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
                                 nullptr, 0, nullptr, d_kv_f, N0);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::vector<uint16_t> h_qa_ref(size_t(M) * N0), h_kv_ref(size_t(M) * N1);
  std::vector<uint16_t> h_qa_f(size_t(M) * N0), h_kv_f(size_t(M) * N1), h_mono(size_t(M) * N);
  CUDA_CHECK(cudaMemcpy(h_qa_ref.data(), d_qa_ref, h_qa_ref.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_kv_ref.data(), d_kv_ref, h_kv_ref.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_qa_f.data(), d_qa_f, h_qa_f.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_kv_f.data(), d_kv_f, h_kv_f.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_mono.data(), d_mono_f, h_mono.size() * 2, cudaMemcpyDeviceToHost));

  // Verify 0-ULP bit-exact split2 output routing against monolithic [M, N]
  size_t mism0 = 0, mism1 = 0;
  for (int r = 0; r < M; ++r) {
    const uint16_t* row_m = h_mono.data() + size_t(r) * size_t(N);
    const uint16_t* row_0 = h_qa_f.data() + size_t(r) * size_t(N0);
    const uint16_t* row_1 = h_kv_f.data() + size_t(r) * size_t(N1);
    for (int c = 0; c < N0; ++c) if (row_0[c] != row_m[c]) ++mism0;
    for (int c = 0; c < N1; ++c) if (row_1[c] != row_m[N0 + c]) ++mism1;
  }
  res.split2_bit_exact = (mism0 == 0 && mism1 == 0);
  if (!res.split2_bit_exact) {
    std::fprintf(stderr, "  [FAIL] split2 routing mismatch on %s: mism0=%zu mism1=%zu\n", name, mism0, mism1);
  }

  // Verify numerical equivalence against unfused wq_a and wkv (FP8+BF16 peel accuracy)
  res.rl_qa = rel_l2_bf16(h_qa_ref, h_qa_f);
  res.rl_kv = rel_l2_bf16(h_kv_ref, h_kv_f);
  res.unfused_equiv = (res.rl_qa < 0.15 && res.rl_kv < 0.15);

  // 3. Rust zk-pow consensus proof verification on fused cat2 [wq_a; wkv]
  if (verify_zk) {
    uint8_t easy_t[32], easy_b[32];
    pearl_v4_nbits_to_target(0x1e0fffffu, easy_t);
    pearl_v4_compute_bound(easy_t, 4, 128, K, easy_b);
    CUDA_CHECK(cudaMemcpy(d_bnd, easy_b, 32, cudaMemcpyHostToDevice));
    std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
    run_fused_split2();
    CUDA_CHECK(cudaStreamSynchronize(ws.st));
    if (ws.h_hit->found && !B_fused.h_b_codes.empty()) {
      const size_t ab = size_t(M) * size_t(K), asc = size_t(M) * size_t(K / 8);
      std::vector<int8_t> hac(ab);
      std::vector<uint16_t> has(asc);
      CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76;
      req.ancestor_headers = parent108;
      req.num_ancestors = 1;
      req.ancestor_index = 0;
      req.nbits_override = 0x1e0fffffu;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = pearl::kHashId1024;
      req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = ws.h_hit->tile_row;
      req.tile_col_idx = ws.h_hit->tile_col;
      req.a_codes = hac.data();
      req.a_scales = has.data();
      req.b_codes = B_fused.h_b_codes.data();
      req.b_scales = B_fused.h_b_scales.data();
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc == 0) {
        res.zk_verified = true;
        pearl_v4_free_string(b64);
      } else {
        std::fprintf(stderr, "  [FAIL] zk-pow verify failed on fused [wq_a; wkv] %s: %s\n", name, err ? err : "(null)");
        if (err) pearl_v4_free_string(err);
      }
    }
    CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));
  }

  // 4. Performance benchmark (when iters > 0)
  if (iters > 0) {
    res.unfused_us = time_us(ws, warmup, iters, run_unfused);
    res.fused_pq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                           d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                           B_fused.d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0]);
    });
    res.fused_nq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B_fused.d_f_a, B_fused.d_f_b, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st);
    });
    res.fused_gemm_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_fused.d_b_prime, ws.d_apeel[0], B_fused.d_b_peel,
                                     ws.d_inva[0], B_fused.d_inv_alpha_b, d_qa_f, M, N, K,
                                     ws.d_ak[0], B_fused.d_hb, d_bnd, 3u, 2u, ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
                                     nullptr, 0, nullptr, d_kv_f, N0);
    });
    res.fused_us = time_us(ws, warmup, iters, run_fused_split2);
    const double saved = res.unfused_us - res.fused_us;
    std::printf("%-24s | unfused: %7.1f us | fused: %7.1f us (pq=%5.1f nq=%5.1f gemm=%5.1f) | save: %+6.1f us (%+5.1f%%) | split2=%s equiv=%s (%.3f/%.3f)%s\n",
                name, res.unfused_us, res.fused_us, res.fused_pq_us, res.fused_nq_us, res.fused_gemm_us,
                saved, 100.0 * saved / std::max(res.unfused_us, 1e-6),
                res.split2_bit_exact ? "PASS" : "FAIL",
                res.unfused_equiv ? "PASS" : "FAIL",
                res.rl_qa, res.rl_kv,
                verify_zk ? (res.zk_verified ? " zk=PASS" : " zk=FAIL") : "");
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_qa_ref));
  CUDA_CHECK(cudaFree(d_kv_ref));
  CUDA_CHECK(cudaFree(d_qa_f));
  CUDA_CHECK(cudaFree(d_kv_f));
  CUDA_CHECK(cudaFree(d_mono_f));
  CUDA_CHECK(cudaFree(d_bnd));
  B_wqa.destroy();
  B_wkv.destroy();
  B_fused.destroy();
  return res;
}

struct Split4Result {
  double unfused_us = 0;
  double fused_us = 0;
  double fused_pq_us = 0;
  double fused_nq_us = 0;
  double fused_gemm_us = 0;
  bool split4_bit_exact = false;
  bool unfused_equiv = false;
  bool zk_verified = false;
  double max_rl = 1.0;
};

static Split4Result bench_fused_toa_wqb_cat4_split4(const char* name, int M, int N_slice, int K,
                                                    const uint8_t parent108[108], const uint8_t proposed76[76],
                                                    const uint32_t* d_ka, const uint8_t target32[32],
                                                    PingPongWs& ws, int warmup, int iters, bool verify_zk) {
  const int N = 4 * N_slice;
  const size_t bb_slice = size_t(N_slice) * size_t(K);
  const size_t sb_slice = size_t(N_slice / 32) * size_t(K / 32);
  std::mt19937 rng(9500u + uint32_t(M ^ N));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<uint8_t> h_l1_cat4(4 * bb_slice);
  std::vector<uint8_t> h_sc_cat4(4 * sb_slice, 127u);
  for (size_t i = 0; i < h_l1_cat4.size(); ++i) h_l1_cat4[i] = f32_to_e4m3(dist(rng) * 2.0f);

  PreparedSliceB B_sl[4], B_cat4;
  for (int s = 0; s < 4; ++s) {
    B_sl[s].init_from_l1(N_slice, K, h_l1_cat4.data() + size_t(s) * bb_slice,
                         h_sc_cat4.data() + size_t(s) * sb_slice, parent108, false);
  }
  B_cat4.init_from_l1(N, K, h_l1_cat4.data(), h_sc_cat4.data(), parent108, verify_zk);

  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 9600u + uint32_t(M ^ K), d_x, d_xs);

  __nv_bfloat16 *d_ref[4] = {}, *d_f[4] = {}, *d_mono = nullptr;
  for (int s = 0; s < 4; ++s) {
    CUDA_CHECK(cudaMalloc(&d_ref[s], size_t(M) * size_t(N_slice) * 2));
    CUDA_CHECK(cudaMalloc(&d_f[s], size_t(M) * size_t(N_slice) * 2));
  }
  CUDA_CHECK(cudaMalloc(&d_mono, size_t(M) * size_t(N) * 2));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  auto run_unfused = [&] {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                         B_sl[0].d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0]);
    for (int s = 0; s < 4; ++s) {
      if (s > 0) {
        pearl::launch_finalize_a_keys(ws.d_rac[0], ws.d_ras[0], d_ka, B_sl[s].d_seed_b, M,
                                      pearl::kHashId1024, 4, ws.d_ak[0], ws.st);
      }
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B_sl[s].d_f_a, B_sl[s].d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st, true);
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_sl[s].d_b_prime, ws.d_apeel[0], B_sl[s].d_b_peel,
                                     ws.d_inva[0], B_sl[s].d_inv_alpha_b, d_ref[s], M, N_slice, K,
                                     ws.d_ak[0], B_sl[s].d_hb, d_bnd, uint32_t(s + 1), uint32_t(s), ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
    }
  };

  auto run_fused_prep = [&] {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                         B_cat4.d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0]);
    pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                              B_cat4.d_f_a, B_cat4.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                              M, K, ws.st, true);
  };

  auto run_fused_split4 = [&] {
    run_fused_prep();
    pearl::launch_infer_gemm_sm121_split4(
        ws.d_ap[0], B_cat4.d_b_prime, ws.d_apeel[0], B_cat4.d_b_peel,
        ws.d_inva[0], B_cat4.d_inv_alpha_b, d_f[0], d_f[1], d_f[2], d_f[3],
        N_slice, N_slice, M, N, K,
        ws.d_ak[0], B_cat4.d_hb, d_bnd, 10u, 10u, ws.h_hit,
        ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
  };

  auto rel_l2_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
    if (a.size() != b.size() || a.empty()) return 1.0;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t ua = uint32_t(a[i]) << 16, ub = uint32_t(b[i]) << 16;
      float fa, fb;
      std::memcpy(&fa, &ua, 4);
      std::memcpy(&fb, &ub, 4);
      double d = double(fa) - double(fb);
      err2 += d * d;
      ref2 += double(fa) * double(fa);
    }
    return std::sqrt(err2 / std::max(ref2, 1e-12));
  };

  Split4Result res{};
  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_unfused();
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  run_fused_prep();
  pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_cat4.d_b_prime, ws.d_apeel[0], B_cat4.d_b_peel,
                                 ws.d_inva[0], B_cat4.d_inv_alpha_b, d_mono, M, N, K,
                                 ws.d_ak[0], B_cat4.d_hb, d_bnd, 10u, 10u, ws.h_hit,
                                 ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
  pearl::launch_infer_gemm_sm121_split4(
      ws.d_ap[0], B_cat4.d_b_prime, ws.d_apeel[0], B_cat4.d_b_peel,
      ws.d_inva[0], B_cat4.d_inv_alpha_b, d_f[0], d_f[1], d_f[2], d_f[3],
      N_slice, N_slice, M, N, K,
      ws.d_ak[0], B_cat4.d_hb, d_bnd, 10u, 10u, ws.h_hit,
      ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::vector<uint16_t> h_mono(size_t(M) * N);
  CUDA_CHECK(cudaMemcpy(h_mono.data(), d_mono, h_mono.size() * 2, cudaMemcpyDeviceToHost));
  size_t total_mism = 0;
  double max_rl = 0.0;
  for (int s = 0; s < 4; ++s) {
    std::vector<uint16_t> h_ref(size_t(M) * N_slice), h_fs(size_t(M) * N_slice);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref[s], h_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fs.data(), d_f[s], h_fs.size() * 2, cudaMemcpyDeviceToHost));
    for (int r = 0; r < M; ++r) {
      const uint16_t* rm = h_mono.data() + size_t(r) * size_t(N) + size_t(s) * size_t(N_slice);
      const uint16_t* rs = h_fs.data() + size_t(r) * size_t(N_slice);
      for (int c = 0; c < N_slice; ++c) if (rs[c] != rm[c]) ++total_mism;
    }
    max_rl = std::max(max_rl, rel_l2_bf16(h_ref, h_fs));
  }
  res.split4_bit_exact = (total_mism == 0);
  res.max_rl = max_rl;
  res.unfused_equiv = (max_rl < 0.15);
  if (!res.split4_bit_exact) {
    std::fprintf(stderr, "  [FAIL] split4 routing mismatch on %s: mism=%zu\n", name, total_mism);
  }

  if (verify_zk) {
    uint8_t easy_t[32], easy_b[32];
    pearl_v4_nbits_to_target(0x1e0fffffu, easy_t);
    pearl_v4_compute_bound(easy_t, 4, 128, K, easy_b);
    CUDA_CHECK(cudaMemcpy(d_bnd, easy_b, 32, cudaMemcpyHostToDevice));
    std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
    run_fused_split4();
    CUDA_CHECK(cudaStreamSynchronize(ws.st));
    if (ws.h_hit->found && !B_cat4.h_b_codes.empty()) {
      const size_t ab = size_t(M) * size_t(K), asc = size_t(M) * size_t(K / 8);
      std::vector<int8_t> hac(ab);
      std::vector<uint16_t> has(asc);
      CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76;
      req.ancestor_headers = parent108;
      req.num_ancestors = 1;
      req.ancestor_index = 0;
      req.nbits_override = 0x1e0fffffu;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = pearl::kHashId1024;
      req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = ws.h_hit->tile_row;
      req.tile_col_idx = ws.h_hit->tile_col;
      req.a_codes = hac.data();
      req.a_scales = has.data();
      req.b_codes = B_cat4.h_b_codes.data();
      req.b_scales = B_cat4.h_b_scales.data();
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc == 0) {
        res.zk_verified = true;
        pearl_v4_free_string(b64);
      } else {
        std::fprintf(stderr, "  [FAIL] zk-pow verify failed on cat4 %s: %s\n", name, err ? err : "(null)");
        if (err) pearl_v4_free_string(err);
      }
    }
    CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));
  }

  if (iters > 0) {
    res.unfused_us = time_us(ws, warmup, iters, run_unfused);
    res.fused_pq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                           d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                           B_cat4.d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0]);
    });
    res.fused_nq_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B_cat4.d_f_a, B_cat4.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st, true);
    });
    res.fused_gemm_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_infer_gemm_sm121_split4(
          ws.d_ap[0], B_cat4.d_b_prime, ws.d_apeel[0], B_cat4.d_b_peel,
          ws.d_inva[0], B_cat4.d_inv_alpha_b, d_f[0], d_f[1], d_f[2], d_f[3],
          N_slice, N_slice, M, N, K,
          ws.d_ak[0], B_cat4.d_hb, d_bnd, 10u, 10u, ws.h_hit,
          ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st);
    });
    res.fused_us = time_us(ws, warmup, iters, run_fused_split4);
    const double nw_us = time_us(ws, warmup, iters, [&] {
      pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, nullptr, nullptr, ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B_cat4.d_seed_b, pearl::kHashId1024, 4, ws.d_ak[0], nullptr, false);
      pearl::launch_noisy_quant_from_fp8(d_x, d_xs, ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a,
                                         B_cat4.d_f_a, B_cat4.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                         M, K, ws.st, true);
      pearl::launch_infer_gemm_sm121_split4(
          ws.d_ap[0], B_cat4.d_b_prime, ws.d_apeel[0], B_cat4.d_b_peel,
          ws.d_inva[0], B_cat4.d_inv_alpha_b, d_f[0], d_f[1], d_f[2], d_f[3],
          N_slice, N_slice, M, N, K,
          ws.d_ak[0], B_cat4.d_hb, d_bnd, 10u, 10u, ws.h_hit,
          ws.d_snap_ac, reinterpret_cast<const int8_t*>(d_x), ws.d_snap_as, ws.d_as[0], ws.st);
    });
    const double saved = res.unfused_us - nw_us;
    std::printf("%-24s | 4x unf: %7.1f us | cat4: %7.1f (nw:%7.1f, pq=%4.1f nq=%4.1f gemm=%6.1f) | save: %+6.1f us (%+5.1f%%) | split4=%s equiv=%s (%.3f)%s\n",
                name, res.unfused_us, res.fused_us, nw_us, res.fused_pq_us, res.fused_nq_us, res.fused_gemm_us,
                saved, 100.0 * saved / std::max(res.unfused_us, 1e-6),
                res.split4_bit_exact ? "PASS" : "FAIL",
                res.unfused_equiv ? "PASS" : "FAIL",
                res.max_rl,
                verify_zk ? (res.zk_verified ? " zk=PASS" : " zk=FAIL") : "");
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_mono));
  for (int s = 0; s < 4; ++s) {
    CUDA_CHECK(cudaFree(d_ref[s]));
    CUDA_CHECK(cudaFree(d_f[s]));
    B_sl[s].destroy();
  }
  B_cat4.destroy();
  return res;
}

static void bench_decode_shape(const char* name, int M, int N, int K,
                               const uint8_t parent108[108], const uint32_t* d_ka,
                               const uint8_t target32[32], PingPongWs& ws, int warmup, int iters) {
  PreparedSliceB B;
  B.init(N, K, parent108, 7000u + uint32_t(M * 13 + N), false);
  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 8000u + uint32_t(M * 19 + K), d_x, d_xs);
  __nv_bfloat16* d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out, size_t(M) * size_t(N) * 2));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  const uint8_t hid_a = pearl::select_a_hash_id(M, K, /*is_decode=*/true);
  double prep_us = time_us(ws, warmup, iters, [&] {
    pearl::launch_decode_prep_a_fp8(d_x, d_xs, ws.d_ac[0], ws.d_as[0], d_ka, B.d_seed_b, B.d_f_a, B.d_f_b_t,
                                    ws.d_ak[0], ws.d_ap[0], ws.d_inva[0], ws.d_apeel[0], M, K, ws.st,
                                    true, ws.d_scr[0], ws.d_dec_stats, hid_a);
  });
  double gemm_us = time_us(ws, warmup, iters, [&] {
    pearl::launch_decode_gemm_sm121(ws.d_ap[0], B.d_b_prime, ws.d_apeel[0], B.d_b_peel, ws.d_inva[0], B.d_inv_alpha_b,
                                    d_out, M, N, K, ws.d_ak[0], B.d_hb, d_bnd, 0u, ws.h_hit,
                                    ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.d_dec_stats, ws.st);
  });
  double tot_us = time_us(ws, warmup, iters, [&] {
    pearl::launch_decode_prep_a_fp8(d_x, d_xs, ws.d_ac[0], ws.d_as[0], d_ka, B.d_seed_b, B.d_f_a, B.d_f_b_t,
                                    ws.d_ak[0], ws.d_ap[0], ws.d_inva[0], ws.d_apeel[0], M, K, ws.st,
                                    true, ws.d_scr[0], ws.d_dec_stats, hid_a);
    pearl::launch_decode_gemm_sm121(ws.d_ap[0], B.d_b_prime, ws.d_apeel[0], B.d_b_peel, ws.d_inva[0], B.d_inv_alpha_b,
                                    d_out, M, N, K, ws.d_ak[0], B.d_hb, d_bnd, 0u, ws.h_hit,
                                    ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.d_dec_stats, ws.st);
  });
  const double bw_gbs = (double(size_t(N) * size_t(K)) * 1e-9) / (gemm_us * 1e-6);
  std::printf("%-20s %4dx%4dx%4d | decode_prep: %6.1f us | decode_gemm: %6.1f us (%5.1f GB/s) | total: %6.1f us (%4.1f%% prep)\n",
              name, M, N, K, prep_us, gemm_us, bw_gbs, tot_us, 100.0 * prep_us / std::max(tot_us, 1e-6));

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_bnd));
  B.destroy();
}

static std::string b64_encode(const uint8_t* data, size_t len) {
  static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    uint32_t v = uint32_t(data[i]) << 16;
    if (i + 1 < len) v |= uint32_t(data[i + 1]) << 8;
    if (i + 2 < len) v |= uint32_t(data[i + 2]);
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back((i + 1 < len) ? tbl[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < len) ? tbl[v & 63] : '=');
  }
  return out;
}

static bool verify_pearl_runtime_e2e(const uint8_t parent108[108], const uint8_t proposed76[76]) {
  std::string sock_path = "/tmp/pearl_t5_mockgw_" + std::to_string(getpid()) + ".sock";
  unlink(sock_path.c_str());
  int srv = socket(AF_UNIX, SOCK_STREAM, 0);
  if (srv < 0) return false;
  sockaddr_un su{};
  su.sun_family = AF_UNIX;
  std::strncpy(su.sun_path, sock_path.c_str(), sizeof(su.sun_path) - 1);
  if (bind(srv, reinterpret_cast<sockaddr*>(&su), sizeof(su)) != 0 || listen(srv, 4) != 0) {
    close(srv);
    return false;
  }
  struct timeval tv {0, 100000};
  setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  std::string resp = "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{"
                     "\"incomplete_header_bytes\":\"" + b64_encode(proposed76, 76) + "\","
                     "\"target\":1000000000000000000000000000000000000000000000000000000,"
                     "\"cert_version\":4,"
                     "\"ancestor_headers\":[\"" + b64_encode(parent108, 108) + "\"]}}\n";

  std::atomic<bool> stop_srv{false};
  std::thread srv_thr([&] {
    while (!stop_srv.load(std::memory_order_relaxed)) {
      int cfd = accept(srv, nullptr, nullptr);
      if (cfd < 0) continue;
      struct timeval ctv {0, 100000};
      setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));
      char buf[1024];
      while (!stop_srv.load(std::memory_order_relaxed)) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        (void)send(cfd, resp.data(), resp.size(), MSG_NOSIGNAL);
      }
      close(cfd);
    }
  });

  auto run_mode = [&](bool overlap, std::vector<uint16_t>& out_wqa, std::vector<uint16_t>& out_wkv,
                      std::vector<uint16_t>& out_wqa_f, std::vector<uint16_t>& out_wkv_f,
                      std::vector<uint16_t>& out_wob, std::vector<uint16_t>& out_wob_pp2,
                      double& cpu_ns_per_call) -> bool {
    pearl::RuntimeConfig cfg;
    cfg.enabled = true;
    cfg.rank = 0;
    cfg.gateway_addr = "unix://" + sock_path;
    cfg.stats_dir = "";
    cfg.idle_power_pct = 0.0;
    cfg.idle_watts = 0.0;
    cfg.infer_mine = true;
    cfg.infer_min_m = 32;
    cfg.infer_decode = true;
    cfg.infer_overlap = overlap ? 1 : 0;
    cfg.nowrite_a = overlap;  // exercise legacy nowrite_a=false vs Wave A nowrite_a=true + prestage!
    cfg.prestage = overlap;
    cfg.infer_prep_hiprio = false;

    pearl::PearlRuntime rt(cfg);
    rt.start();

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // Allocate synthetic L1 FP8 weights for wq_a (1280x5120), wkv (512x5120), and 3x wo_b (5120x2048)
    auto make_w = [](int N, int K, uint32_t seed, uint8_t*& dw, uint8_t*& ds) {
      size_t bb = size_t(N) * size_t(K);
      size_t sb = size_t(N / 32) * size_t(K / 32);
      std::mt19937 rng(seed);
      std::normal_distribution<float> d(0.0f, 1.0f);
      std::vector<uint8_t> hw(bb), hs(sb, 127u);
      for (size_t i = 0; i < bb; ++i) hw[i] = f32_to_e4m3(d(rng) * 1.5f);
      CUDA_CHECK(cudaMalloc(&dw, bb));
      CUDA_CHECK(cudaMalloc(&ds, sb));
      CUDA_CHECK(cudaMemcpy(dw, hw.data(), bb, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ds, hs.data(), sb, cudaMemcpyHostToDevice));
    };

    uint8_t *w_wqa, *s_wqa, *w_wkv, *s_wkv;
    make_w(1280, 5120, 101, w_wqa, s_wqa);
    make_w(512, 5120, 102, w_wkv, s_wkv);
    uint8_t *w_wob[3], *s_wob[3];
    for (int k = 0; k < 3; ++k) make_w(5120, 2048, 200 + k, w_wob[k], s_wob[k]);
    uint8_t *w_cat4 = nullptr, *s_cat4 = nullptr;
    make_w(2048, 1280, 250, w_cat4, s_cat4);

    int h_wqa = rt.register_infer_layer_l1_fp8(0, w_wqa, s_wqa, 1280, 5120, st);
    int h_wkv = rt.register_infer_layer_l1_fp8(0, w_wkv, s_wkv, 512, 5120, st);
    int h_wq_wkv = rt.register_infer_layer_l1_fp8_cat2(0, w_wqa, s_wqa, 1280, w_wkv, s_wkv, 512, 5120, st);
    int h_cat4 = rt.register_infer_layer_fp8_cat4("L0_toa_wqb", w_cat4, reinterpret_cast<const uint32_t*>(s_cat4),
                                                  2048, 1280, 512);
    int h_wob[3];
    for (int k = 0; k < 3; ++k) h_wob[k] = rt.register_infer_layer_l1_fp8(0, w_wob[k], s_wob[k], 5120, 2048, st);

    bool ready = rt.wait_initial_ready(5.0);
    rt.wait_prep_quiesce();
    const void *bp_ptr = nullptr, *bpeel_ptr = nullptr;
    size_t bp_bytes = 0, bpeel_bytes = 0;
    bool ptrs_ok = rt.get_layer_b_ptrs(h_wqa, &bp_ptr, &bp_bytes, &bpeel_ptr, &bpeel_bytes) &&
                   bp_ptr != nullptr && bp_bytes == size_t(1280) * 5120 &&
                   bpeel_ptr != nullptr && bpeel_bytes == size_t(1280) * 128 &&
                   rt.decode_layer_stride() == cfg.infer_decode_stride &&
                   rt.decode_max_m() == cfg.infer_decode_max_m &&
                   rt.fuse_toa_wqb() == cfg.fuse_toa_wqb;
    bool ok = ready && ptrs_ok && h_wqa >= 0 && h_wkv >= 0 && h_wq_wkv >= 0 && h_cat4 >= 0 &&
              h_wob[0] >= 0 && h_wob[1] >= 0 && h_wob[2] >= 0;

    const int M = 256;
    uint8_t *dx5120 = nullptr, *dxs5120 = nullptr;
    fill_fp8_input(M, 5120, 301, dx5120, dxs5120);
    uint8_t *dx1280 = nullptr, *dxs1280 = nullptr;
    fill_fp8_input(M, 1280, 350, dx1280, dxs1280);
    uint8_t *dx2048[3], *dxs2048[3];
    for (int k = 0; k < 3; ++k) fill_fp8_input(M, 2048, 400 + k, dx2048[k], dxs2048[k]);

    __nv_bfloat16 *d_oqa = nullptr, *d_okv = nullptr, *d_oqa_f = nullptr, *d_okv_f = nullptr;
    __nv_bfloat16 *d_part = nullptr, *d_sub = nullptr;
    __nv_bfloat16 *d_cat4_out[4] = {};
    CUDA_CHECK(cudaMalloc(&d_oqa, size_t(M) * 1280 * 2));
    CUDA_CHECK(cudaMalloc(&d_okv, size_t(M) * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_oqa_f, size_t(M) * 1280 * 2));
    CUDA_CHECK(cudaMalloc(&d_okv_f, size_t(M) * 512 * 2));
    CUDA_CHECK(cudaMalloc(&d_part, size_t(4) * size_t(M) * 5120 * 2));
    CUDA_CHECK(cudaMemset(d_part, 0, size_t(4) * size_t(M) * 5120 * 2));
    CUDA_CHECK(cudaMalloc(&d_sub, size_t(M) * 5120 * 2));
    for (int s = 0; s < 4; ++s) CUDA_CHECK(cudaMalloc(&d_cat4_out[s], size_t(M) * 512 * 2));

    if (ok) {
      int hs[2] = {h_wqa, h_wkv};
      __nv_bfloat16* outs[2] = {d_oqa, d_okv};
      bool b1 = rt.try_infer_gemm_fp8_shared_a_batch(hs, outs, 2, dx5120, dxs5120, M, st);
      ok = ok && b1;

      bool b_s2 = rt.try_infer_gemm_fp8_split2(h_wq_wkv, dx5120, dxs5120, d_oqa_f, d_okv_f,
                                               1280, M, 1792, 5120, st, true);
      ok = ok && b_s2;

      if (overlap) {
        bool b_pre = rt.prestage_infer_a_fp8(h_cat4, dx1280, dxs1280, M, st);
        ok = ok && b_pre;
      }
      bool b_s4 = rt.try_infer_gemm_fp8_split4(h_cat4, M, dx1280, dxs1280,
                                               d_cat4_out[0], d_cat4_out[1], d_cat4_out[2], d_cat4_out[3],
                                               512, st);
      ok = ok && b_s4;

      pearl::PearlRuntime::InferFp8Slice sl[3];
      for (int k = 0; k < 3; ++k) {
        sl[k].handle = h_wob[k];
        sl[k].d_x_fp8 = dx2048[k];
        sl[k].d_x_ue8m0 = dxs2048[k];
        sl[k].d_out_bf16 = (k == 2) ? d_sub : (d_part + size_t(k) * size_t(M) * 5120);
        sl[k].d_sum3_part = (k == 2) ? d_part : nullptr;
        sl[k].sum3_slot = (k == 2) ? (size_t(M) * 5120) : 0;
      }
      // Exercise 2-slot ping-pong prestage_infer_a_fp8:
      // Pattern 1 (wo_b k=0 + wo_b H0[1]): prestage(0) + prestage(1) back-to-back -> consume(0) via single GEMM
      //           (leaving slot 1 live!) -> consume(1) + pipeline(2) via try_infer_gemm_fp8_pipelined!
      if (overlap) {
        bool bp0 = rt.prestage_infer_a_fp8(h_wob[0], dx2048[0], dxs2048[0], M, st);
        bool bp1 = rt.prestage_infer_a_fp8(h_wob[1], dx2048[1], dxs2048[1], M, st);
        ok = ok && bp0 && bp1;
      }
      bool b2a = rt.try_infer_gemm_fp8(h_wob[0], dx2048[0], dxs2048[0], d_part, M, st, false);
      bool b2b = rt.try_infer_gemm_fp8_pipelined(sl + 1, 2, M, st);
      bool b2 = b2a && b2b;
      ok = ok && b2;
      CUDA_CHECK(cudaStreamSynchronize(st));
      out_wob.resize(size_t(M) * 5120);
      CUDA_CHECK(cudaMemcpy(out_wob.data(), d_sub, out_wob.size() * 2, cudaMemcpyDeviceToHost));

      // Pattern 2 (M=512 woven batching): prestage(0) + prestage(1) -> consume BOTH in try_infer_gemm_fp8_pipelined(3)!
      CUDA_CHECK(cudaMemsetAsync(d_part, 0, size_t(4) * size_t(M) * 5120 * 2, st));
      CUDA_CHECK(cudaMemsetAsync(d_sub, 0, size_t(M) * 5120 * 2, st));
      if (overlap) {
        bool bp2_0 = rt.prestage_infer_a_fp8(h_wob[0], dx2048[0], dxs2048[0], M, st);
        bool bp2_1 = rt.prestage_infer_a_fp8(h_wob[1], dx2048[1], dxs2048[1], M, st);
        ok = ok && bp2_0 && bp2_1;
      }
      bool b3 = rt.try_infer_gemm_fp8_pipelined(sl, 3, M, st);
      ok = ok && b3;
      if (!b1 || !b_s2 || !b_s4 || !b2 || !b3) {
        std::fprintf(stderr, "  [debug] overlap=%d ready=%d b1=%d b_s2=%d b_s4=%d b2=%d b3=%d\n",
                     int(overlap), int(ready), int(b1), int(b_s2), int(b_s4), int(b2), int(b3));
      }
      CUDA_CHECK(cudaStreamSynchronize(st));

      out_wqa.resize(size_t(M) * 1280);
      out_wkv.resize(size_t(M) * 512);
      out_wqa_f.resize(size_t(M) * 1280);
      out_wkv_f.resize(size_t(M) * 512);
      out_wob_pp2.resize(size_t(M) * 5120);
      CUDA_CHECK(cudaMemcpy(out_wqa.data(), d_oqa, out_wqa.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(out_wkv.data(), d_okv, out_wkv.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(out_wqa_f.data(), d_oqa_f, out_wqa_f.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(out_wkv_f.data(), d_okv_f, out_wkv_f.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(out_wob_pp2.data(), d_sub, out_wob_pp2.size() * 2, cudaMemcpyDeviceToHost));

      // Measure host-side dispatch latency of lock-free hot path (small M=32, 64 calls -> async enqueue cost)
      auto t0 = std::chrono::steady_clock::now();
      constexpr int kCalls = 64;
      for (int c = 0; c < kCalls; ++c) {
        ok = ok && rt.try_infer_gemm_fp8(h_wqa, dx5120, dxs5120, d_oqa, 32, st, c > 0);
      }
      auto t1 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaStreamSynchronize(st));
      cpu_ns_per_call = double(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()) / double(kCalls);
      auto st_snap = rt.stats();
      ok = ok && (st_snap.infer_calls == uint64_t(2 + 1 + 1 + 3 + 3 + kCalls));
    }

    rt.stop();
    CUDA_CHECK(cudaStreamDestroy(st));
    CUDA_CHECK(cudaFree(w_wqa)); CUDA_CHECK(cudaFree(s_wqa));
    CUDA_CHECK(cudaFree(w_wkv)); CUDA_CHECK(cudaFree(s_wkv));
    CUDA_CHECK(cudaFree(w_cat4)); CUDA_CHECK(cudaFree(s_cat4));
    for (int k = 0; k < 3; ++k) {
      CUDA_CHECK(cudaFree(w_wob[k])); CUDA_CHECK(cudaFree(s_wob[k]));
      CUDA_CHECK(cudaFree(dx2048[k])); CUDA_CHECK(cudaFree(dxs2048[k]));
    }
    CUDA_CHECK(cudaFree(dx5120)); CUDA_CHECK(cudaFree(dxs5120));
    CUDA_CHECK(cudaFree(dx1280)); CUDA_CHECK(cudaFree(dxs1280));
    CUDA_CHECK(cudaFree(d_oqa)); CUDA_CHECK(cudaFree(d_okv));
    CUDA_CHECK(cudaFree(d_oqa_f)); CUDA_CHECK(cudaFree(d_okv_f));
    CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_sub));
    for (int s = 0; s < 4; ++s) CUDA_CHECK(cudaFree(d_cat4_out[s]));
    return ok;
  };

  std::vector<uint16_t> qa_ser, kv_ser, qa_f0, kv_f0, ob_ser, ob2_ser;
  std::vector<uint16_t> qa_ov, kv_ov, qa_f1, kv_f1, ob_ov, ob2_ov;
  double ns_ser = 0, ns_ov = 0;
  bool ok0 = run_mode(false, qa_ser, kv_ser, qa_f0, kv_f0, ob_ser, ob2_ser, ns_ser);
  bool ok1 = run_mode(true, qa_ov, kv_ov, qa_f1, kv_f1, ob_ov, ob2_ov, ns_ov);

  stop_srv.store(true, std::memory_order_release);
  if (srv_thr.joinable()) srv_thr.join();
  close(srv);
  unlink(sock_path.c_str());

  // Note: launch_noisy_quant accumulates rank-64 BF16 sPeel via FP32 atomicAdd across warps, so
  // two separate PearlRuntime B-prep runs can differ by ~1-2e-4 rel_L2 (1-ULP on typical elems).
  auto rel_l2_bf16 = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
    if (a.size() != b.size() || a.empty()) return 1.0;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      uint32_t ua = uint32_t(a[i]) << 16, ub = uint32_t(b[i]) << 16;
      float fa, fb;
      std::memcpy(&fa, &ua, 4);
      std::memcpy(&fb, &ub, 4);
      double d = double(fa) - double(fb);
      err2 += d * d;
      ref2 += double(fa) * double(fa);
    }
    return std::sqrt(err2 / std::max(ref2, 1e-12));
  };
  const double rl_qa = rel_l2_bf16(qa_ser, qa_ov);
  const double rl_kv = rel_l2_bf16(kv_ser, kv_ov);
  const double rl_ob = rel_l2_bf16(ob_ser, ob_ov);
  const double rl_ob2 = rel_l2_bf16(ob2_ser, ob2_ov);
  const double rl_f_qa = rel_l2_bf16(qa_f0, qa_f1);
  const double rl_f_kv = rel_l2_bf16(kv_f0, kv_f1);
  const double rl_f_vs_qa = rel_l2_bf16(qa_ser, qa_f1);
  const double rl_f_vs_kv = rel_l2_bf16(kv_ser, kv_f1);
  bool exact = ok0 && ok1 && rl_qa < 2.5e-4 && rl_kv < 2.5e-4 && rl_ob < 2.5e-4 && rl_ob2 < 2.5e-4 &&
               rl_f_qa < 2.5e-4 && rl_f_kv < 2.5e-4 && rl_f_vs_qa < 0.15 && rl_f_vs_kv < 0.15;
  std::printf("  PearlRuntime E2E (RCU + 2-slot prestage + split2/4 + pipelined): %s (rel_L2: qa=%.2e kv=%.2e ob_pp1=%.2e ob_pp2=%.2e split2=%.2e/%.2e vs_unfused=%.3f/%.3f, host enqueue: %.1f us/call)\n",
              exact ? "PASS" : "FAIL", rl_qa, rl_kv, rl_ob, rl_ob2, rl_f_qa, rl_f_kv, rl_f_vs_qa, rl_f_vs_kv, ns_ov * 1e-3);
  return exact;
}

struct WaveCResult {
  double t_2x2_bf16 = 0;
  double t_2x2_mx8 = 0;
  double t_ws256_bf16 = 0;
  double t_ws256_mx8 = 0;
  double rl_2x2_mx8 = 0;
  double rl_ws256_bf16 = 0;
  double rl_ws256_mx8 = 0;
  bool ok = false;
};

static double rel_l2_bf16_vec(const std::vector<uint16_t>& ref, const std::vector<uint16_t>& tst) {
  if (ref.size() != tst.size() || ref.empty()) return 1.0;
  double err2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    uint32_t ua = uint32_t(ref[i]) << 16, ub = uint32_t(tst[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &ua, 4);
    std::memcpy(&fb, &ub, 4);
    double d = double(fa) - double(fb);
    err2 += d * d;
    ref2 += double(fa) * double(fa);
  }
  return std::sqrt(err2 / std::max(ref2, 1e-12));
}

template <typename Fn>
static double time_min_us(PingPongWs& ws, int warmup, int iters, Fn&& fn) {
  cudaEvent_t e0 = nullptr, e1 = nullptr;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  double best = 1e18;
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(e0, ws.st));
    fn();
    CUDA_CHECK(cudaEventRecord(e1, ws.st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    best = std::min(best, double(ms) * 1e3);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return best;
}

static WaveCResult bench_wavec_gemm_shape(const char* name, int M, int N, int K,
                                          bool do_sum4, int split4_stride,
                                          const uint8_t parent108[108], const uint32_t* d_ka,
                                          const uint8_t target32[32], PingPongWs& ws,
                                          int warmup, int iters) {
  PreparedSliceB B;
  B.init(N, K, parent108, 4101u + uint32_t(N ^ K ^ M), false);

  // Convert B.d_b_peel (BF16) -> packed MXFP8 peel in separate buffer for A/B comparison
  __nv_bfloat16* d_b_peel_mx8 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_b_peel_mx8, size_t(N) * 64 * 2));
  pearl::launch_quantize_peel_mxfp8(B.d_b_peel, d_b_peel_mx8, N, ws.st);

  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 5101u + uint32_t(M ^ K), d_x, d_xs);
  const uint8_t hid_a = pearl::select_a_hash_id(M, K, false);

  // Prepare A in slot 0 (BF16 peel) and slot 1 (in-kernel MXFP8 peel)
  pearl::launch_prequant_row_fp8_merkle(d_x, d_xs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                        d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                        B.d_seed_b, hid_a, 4, ws.d_ak[0], nullptr, /*write_codes=*/true);
  pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                            B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                            M, K, ws.st, /*f_other_tiled_t=*/true, nullptr, nullptr, nullptr, /*mxfp8_peel_mode=*/0);
  pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                            B.d_f_a, B.d_f_b_t, ws.d_ap[1], nullptr, ws.d_inva[1], ws.d_apeel[1],
                            M, K, ws.st, /*f_other_tiled_t=*/true, nullptr, nullptr, nullptr, /*mxfp8_peel_mode=*/1);

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t* d_bnd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));

  const size_t out_elems = size_t(M) * size_t(N);
  __nv_bfloat16 *d_out_ref = nullptr, *d_out_tst = nullptr, *d_sum3 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out_ref, out_elems * 2));
  CUDA_CHECK(cudaMalloc(&d_out_tst, out_elems * 2));
  if (do_sum4) {
    CUDA_CHECK(cudaMalloc(&d_sum3, 3 * out_elems * 2));
    std::vector<uint16_t> h_s3(3 * out_elems, 0x3C00u);  // 1.0 in bf16? 0x3F80 = 1.0
    for (size_t i = 0; i < h_s3.size(); ++i) h_s3[i] = ((i & 3) == 0) ? 0x3F80u : 0xBF00u;
    CUDA_CHECK(cudaMemcpy(d_sum3, h_s3.data(), 3 * out_elems * 2, cudaMemcpyHostToDevice));
  }

  auto run_gemm = [&](__nv_bfloat16* d_dst, int mx8_mode, int ws256_mode) {
    const __nv_bfloat16* ap = mx8_mode ? ws.d_apeel[1] : ws.d_apeel[0];
    const __nv_bfloat16* bp = mx8_mode ? d_b_peel_mx8 : B.d_b_peel;
    if (split4_stride > 0) {
      const size_t sl = size_t(M) * size_t(split4_stride);
      pearl::launch_infer_gemm_sm121_split4(
          ws.d_ap[0], B.d_b_prime, ap, bp, ws.d_inva[0], B.d_inv_alpha_b,
          d_dst + 0 * sl, d_dst + 1 * sl, d_dst + 2 * sl, d_dst + 3 * sl,
          split4_stride, split4_stride, M, N, K,
          ws.d_ak[0], B.d_hb, d_bnd, 1u, 0u, ws.h_hit,
          ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
          nullptr, nullptr, B.d_seed_b, mx8_mode, ws256_mode);
    } else {
      pearl::launch_infer_gemm_sm121(
          ws.d_ap[0], B.d_b_prime, ap, bp, ws.d_inva[0], B.d_inv_alpha_b,
          d_dst, M, N, K,
          ws.d_ak[0], B.d_hb, d_bnd, 1u, 0u, ws.h_hit,
          ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
          do_sum4 ? d_sum3 : nullptr, do_sum4 ? out_elems : 0,
          nullptr, nullptr, 0, nullptr, B.d_seed_b, mx8_mode, ws256_mode);
    }
  };

  std::vector<uint16_t> h_ref(out_elems), h_tst(out_elems);
  WaveCResult r{};

  // 1. Reference: 2x2_tma + BF16 peel
  run_gemm(d_out_ref, 0, 0);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, out_elems * 2, cudaMemcpyDeviceToHost));

  // 2. Accuracy check: 2x2_tma + MXFP8 peel
  run_gemm(d_out_tst, 1, 0);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  CUDA_CHECK(cudaMemcpy(h_tst.data(), d_out_tst, out_elems * 2, cudaMemcpyDeviceToHost));
  r.rl_2x2_mx8 = rel_l2_bf16_vec(h_ref, h_tst);

  // 3. Accuracy check: WS 128x256 + BF16 peel (must be bit-exact / ~0 rel_L2 vs 2x2_tma!)
  run_gemm(d_out_tst, 0, 1);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  CUDA_CHECK(cudaMemcpy(h_tst.data(), d_out_tst, out_elems * 2, cudaMemcpyDeviceToHost));
  r.rl_ws256_bf16 = rel_l2_bf16_vec(h_ref, h_tst);

  // 4. Accuracy check: WS 128x256 + MXFP8 peel
  run_gemm(d_out_tst, 1, 1);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));
  CUDA_CHECK(cudaMemcpy(h_tst.data(), d_out_tst, out_elems * 2, cudaMemcpyDeviceToHost));
  r.rl_ws256_mx8 = rel_l2_bf16_vec(h_ref, h_tst);

  // Timing A/B (min over per-iter GPU events filters out background V3 idle duty-cycle bursts!)
  const int n_t = std::max(iters, 20);
  r.t_2x2_bf16   = time_min_us(ws, warmup, n_t, [&] { run_gemm(d_out_tst, 0, 0); });
  r.t_2x2_mx8    = time_min_us(ws, warmup, n_t, [&] { run_gemm(d_out_tst, 1, 0); });
  r.t_ws256_bf16 = time_min_us(ws, warmup, n_t, [&] { run_gemm(d_out_tst, 0, 1); });
  r.t_ws256_mx8  = time_min_us(ws, warmup, n_t, [&] { run_gemm(d_out_tst, 1, 1); });

  const double best_t = std::min({r.t_2x2_bf16, r.t_2x2_mx8, r.t_ws256_bf16, r.t_ws256_mx8});
  const double save_us = r.t_2x2_bf16 - best_t;
  const double save_pct = 100.0 * save_us / std::max(r.t_2x2_bf16, 1e-6);
  const double best_tf = (2.0 * double(M) * double(N) * double(K) * 1e-12) / (best_t * 1e-6);
  r.ok = (r.rl_ws256_bf16 < 1e-4) && (r.rl_2x2_mx8 < 0.04) && (r.rl_ws256_mx8 < 0.04);

  std::printf("%-22s %4dx%5dx%4d | 2x2:%6.1f | 2x2+mx8:%6.1f (rl=%.4f) | ws256:%6.1f (rl=%.1e) | ws256+mx8:%6.1f (rl=%.4f) | best %+6.1f us (%+5.1f%%, %5.1f TF/s) | %s\n",
              name, M, N, K,
              r.t_2x2_bf16, r.t_2x2_mx8, r.rl_2x2_mx8,
              r.t_ws256_bf16, r.rl_ws256_bf16,
              r.t_ws256_mx8, r.rl_ws256_mx8,
              save_us, save_pct, best_tf, r.ok ? "PASS" : "FAIL");

  if (d_sum3) CUDA_CHECK(cudaFree(d_sum3));
  CUDA_CHECK(cudaFree(d_out_ref));
  CUDA_CHECK(cudaFree(d_out_tst));
  CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_b_peel_mx8));
  B.destroy();
  return r;
}

struct CatKResult {
  double unfused_us = 0.0;
  double fused_us = 0.0;
  double fused_pq_us = 0.0;
  double fused_nq_us = 0.0;
  double fused_gemm_us = 0.0;
  double rl = 1.0;
  bool acc_ok = false;
  bool zk_ok = true;
};

static CatKResult bench_wob_catk(const char* name, int M, int N, int k_slice, int k_slices, bool with_sum2,
                                 const uint8_t parent108[108], const uint8_t proposed76[76],
                                 const uint32_t* d_ka, const uint8_t target32[32],
                                 PingPongWs& ws, int warmup, int iters, bool verify_zk) {
  CatKResult res{};
  const int K = k_slice * k_slices;
  const size_t slice_q_b = size_t(N) * size_t(k_slice);
  const size_t slice_s_b = size_t(N / 32) * size_t(k_slice / 32);

  std::mt19937 rng(17300u + uint32_t(M ^ K));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<uint8_t> h_l1(size_t(k_slices) * slice_q_b);
  std::vector<uint8_t> h_sc(size_t(k_slices) * slice_s_b, 127u);
  for (size_t i = 0; i < h_l1.size(); ++i) h_l1[i] = f32_to_e4m3(dist(rng) * 1.5f);

  std::vector<PreparedSliceB> Bs(k_slices);
  for (int s = 0; s < k_slices; ++s) {
    Bs[s].init_from_l1(N, k_slice, h_l1.data() + size_t(s) * slice_q_b,
                       h_sc.data() + size_t(s) * slice_s_b, parent108, false);
  }
  PreparedSliceB B_cat;
  B_cat.init_catk_from_l1(N, k_slice, k_slices, h_l1.data(), h_sc.data(), parent108, verify_zk);

  // Allocate strided row-FP8 activations mimicking Mia's p.oq / p.os (stride = 2*M, off = M/2)
  const size_t stride_rows = size_t(M) * 2ull;
  const size_t row_off = size_t(M / 2);
  std::vector<uint8_t> h_xq(size_t(k_slices) * stride_rows * size_t(k_slice), 0);
  std::vector<uint8_t> h_xs(size_t(k_slices) * stride_rows * size_t(k_slice / 32), 127u);
  for (int s = 0; s < k_slices; ++s) {
    for (int r = 0; r < M; ++r) {
      size_t q_base = (size_t(s) * stride_rows + row_off + size_t(r)) * size_t(k_slice);
      for (int c = 0; c < k_slice; ++c) h_xq[q_base + size_t(c)] = f32_to_e4m3(dist(rng) * 1.2f);
    }
  }
  uint8_t *d_xq_all = nullptr, *d_xs_all = nullptr;
  CUDA_CHECK(cudaMalloc(&d_xq_all, h_xq.size()));
  CUDA_CHECK(cudaMalloc(&d_xs_all, h_xs.size()));
  CUDA_CHECK(cudaMemcpy(d_xq_all, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_xs_all, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
  const uint8_t* d_xq_base = d_xq_all + row_off * size_t(k_slice);
  const uint8_t* d_xs_base = d_xs_all + row_off * size_t(k_slice / 32);

  const size_t out_elems = size_t(M) * size_t(N);
  __nv_bfloat16 *d_part = nullptr, *d_out_ref = nullptr, *d_out_cat = nullptr;
  CUDA_CHECK(cudaMalloc(&d_part, 4ull * out_elems * 2ull));
  CUDA_CHECK(cudaMalloc(&d_out_ref, out_elems * 2ull));
  CUDA_CHECK(cudaMalloc(&d_out_cat, out_elems * 2ull));
  std::vector<uint16_t> h_part0(out_elems);
  for (size_t i = 0; i < out_elems; ++i) {
    float v = with_sum2 ? (dist(rng) * 10.0f) : 0.0f;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    h_part0[i] = uint16_t(u >> 16);
  }
  CUDA_CHECK(cudaMemset(d_part, 0, 4ull * out_elems * 2ull));
  CUDA_CHECK(cudaMemcpy(d_part, h_part0.data(), out_elems * 2ull, cudaMemcpyHostToDevice));

  uint8_t bnd_s_h[32], bnd_k_h[32];
  pearl_v4_compute_bound(target32, 4, 128, k_slice, bnd_s_h);
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_k_h);
  uint32_t *d_bnd_s = nullptr, *d_bnd_k = nullptr, *d_lock = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd_s, 32));
  CUDA_CHECK(cudaMalloc(&d_bnd_k, 32));
  CUDA_CHECK(cudaMalloc(&d_lock, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_bnd_s, bnd_s_h, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bnd_k, bnd_k_h, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_lock, 0, sizeof(uint32_t)));

  const uint8_t hid_s = pearl::select_a_hash_id(M, k_slice, false);
  const uint8_t hid_k = pearl::select_a_hash_id(M, K, false);
  const bool use_nw_k = (size_t(M) * size_t(K) >= (10ull << 20));

  auto run_unfused = [&] {
    for (int s = 0; s < k_slices; ++s) {
      const uint8_t* xq_s = d_xq_base + size_t(s) * stride_rows * size_t(k_slice);
      const uint8_t* xs_s = d_xs_base + size_t(s) * stride_rows * size_t(k_slice / 32);
      const bool is_last = (s == k_slices - 1);
      const int part_slot = with_sum2 ? (s + 1) : s;
      __nv_bfloat16* dst = is_last ? d_out_ref : (d_part + size_t(part_slot) * out_elems);
      pearl::launch_prequant_row_fp8_merkle(xq_s, xs_s, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                           d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, k_slice, ws.st,
                                           Bs[s].d_seed_b, hid_s, 4, ws.d_ak[0], ws.d_merkle_cnt[0], true, 0);
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                Bs[s].d_f_a, Bs[s].d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, k_slice, ws.st, true);
      pearl::launch_infer_gemm_sm121(ws.d_ap[0], Bs[s].d_b_prime, ws.d_apeel[0], Bs[s].d_b_peel,
                                     ws.d_inva[0], Bs[s].d_inv_alpha_b, dst, M, N, k_slice,
                                     ws.d_ak[0], Bs[s].d_hb, d_bnd_s, uint32_t(s + 1), uint32_t(s), ws.h_hit,
                                     ws.d_snap_ac, ws.d_ac[0], ws.d_snap_as, ws.d_as[0], ws.st,
                                     is_last ? d_part : nullptr, is_last ? out_elems : 0, nullptr,
                                     nullptr, 0, d_lock, Bs[s].d_seed_b, pearl::kPeelModeBf16, -1, 3, 0u);
    }
  };

  auto run_fused_pq = [&](bool nw) {
    pearl::launch_prequant_row_fp8_merkle(d_xq_base, d_xs_base,
                                         nw ? nullptr : ws.d_ac[0], nw ? nullptr : ws.d_as[0],
                                         ws.d_ssq[0], ws.d_amax[0],
                                         d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                         B_cat.d_seed_b, hid_k, 4, ws.d_ak[0], ws.d_merkle_cnt[0], !nw, stride_rows);
  };
  auto run_fused_nq = [&](bool nw) {
    if (nw) {
      pearl::launch_noisy_quant_from_fp8(d_xq_base, d_xs_base, ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a,
                                         B_cat.d_f_a, B_cat.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                         M, K, ws.st, true, nullptr, nullptr, pearl::kPeelModeBf16, stride_rows);
    } else {
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B_cat.d_f_a, B_cat.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st, true, nullptr, nullptr, nullptr, pearl::kPeelModeBf16);
    }
  };
  auto run_fused_gemm = [&](bool nw, const uint32_t* bnd_ptr) {
    const uint32_t nonce = nw ? 0x80000011u : 0x11u;
    const int8_t* c_src = nw ? reinterpret_cast<const int8_t*>(d_xq_base) : ws.d_ac[0];
    const uint16_t* s_src = nw ? reinterpret_cast<const uint16_t*>(d_xs_base) : ws.d_as[0];
    pearl::launch_infer_gemm_sm121(ws.d_ap[0], B_cat.d_b_prime, ws.d_apeel[0], B_cat.d_b_peel,
                                   ws.d_inva[0], B_cat.d_inv_alpha_b, d_out_cat, M, N, K,
                                   ws.d_ak[0], B_cat.d_hb, bnd_ptr, nonce, 0u, ws.h_hit,
                                   ws.d_snap_ac, c_src, ws.d_snap_as, s_src, ws.st,
                                   with_sum2 ? d_part : nullptr, 0, nullptr, nullptr, 0,
                                   d_lock, B_cat.d_seed_b, pearl::kPeelModeBf16, -1,
                                   with_sum2 ? 1 : 0, nw ? uint32_t(stride_rows) : 0u);
  };

  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  CUDA_CHECK(cudaMemsetAsync(d_lock, 0, sizeof(uint32_t), ws.st));
  CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
  run_unfused();
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  CUDA_CHECK(cudaMemsetAsync(d_lock, 0, sizeof(uint32_t), ws.st));
  CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
  run_fused_pq(use_nw_k);
  run_fused_nq(use_nw_k);
  run_fused_gemm(use_nw_k, d_bnd_k);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::vector<uint16_t> h_ref(out_elems), h_cat(out_elems);
  CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, out_elems * 2ull, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_cat.data(), d_out_cat, out_elems * 2ull, cudaMemcpyDeviceToHost));
  double e2 = 0.0, r2 = 0.0;
  for (size_t i = 0; i < out_elems; ++i) {
    uint32_t ua = uint32_t(h_ref[i]) << 16, ub = uint32_t(h_cat[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &ua, 4);
    std::memcpy(&fb, &ub, 4);
    double d = double(fa) - double(fb);
    e2 += d * d;
    r2 += double(fa) * double(fa);
  }
  res.rl = std::sqrt(e2 / std::max(r2, 1e-12));
  // Two independent FP8+noise GEMMs each have ~0.044 rel_L2 vs FP32 -> sqrt(2)*0.044 ~= 0.062 expected.
  res.acc_ok = (res.rl < 0.085);

  if (verify_zk) {
    res.zk_ok = true;
    uint8_t easy_t[32], easy_b[32];
    pearl_v4_nbits_to_target(0x1e0fffffu, easy_t);
    pearl_v4_compute_bound(easy_t, 4, 128, K, easy_b);
    uint32_t* d_ebnd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ebnd, 32));
    CUDA_CHECK(cudaMemcpy(d_ebnd, easy_b, 32, cudaMemcpyHostToDevice));
    for (int nw = 0; nw <= 1; ++nw) {
      const bool b_nw = (nw != 0);
      std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
      CUDA_CHECK(cudaMemsetAsync(d_lock, 0, sizeof(uint32_t), ws.st));
      CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
      run_fused_pq(b_nw);
      run_fused_nq(b_nw);
      run_fused_gemm(b_nw, d_ebnd);
      CUDA_CHECK(cudaStreamSynchronize(ws.st));
      bool one_ok = (ws.h_hit->found != 0u);
      if (one_ok) {
        const size_t ab = size_t(M) * size_t(K), asc = size_t(M) * size_t(K / 8);
        std::vector<int8_t> hac(ab);
        std::vector<uint16_t> has(asc);
        if (b_nw) {
          pearl::launch_prequant_row_fp8(reinterpret_cast<const uint8_t*>(ws.d_snap_ac),
                                         reinterpret_cast<const uint8_t*>(ws.d_snap_as),
                                         ws.d_ac[1], ws.d_as[1], ws.d_ssq[1], ws.d_amax[1], M, K, ws.st);
          CUDA_CHECK(cudaStreamSynchronize(ws.st));
          CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_ac[1], ab, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(has.data(), ws.d_as[1], asc * 2ull, cudaMemcpyDeviceToHost));
        } else {
          CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2ull, cudaMemcpyDeviceToHost));
        }
        PearlV4ProofRequest req{};
        req.proposed_header76 = proposed76;
        req.ancestor_headers = parent108;
        req.num_ancestors = 1;
        req.ancestor_index = 0;
        req.nbits_override = 0x1e0fffffu;
        req.m = M; req.n = N; req.k = K; req.r = 32;
        req.hash_id_a = static_cast<uint8_t>(ws.h_hit->hash_id_a);
        req.hash_id_b = pearl::kHashId1024;
        req.tile_rows = 4; req.tile_cols = 128;
        req.tile_row_idx = ws.h_hit->tile_row;
        req.tile_col_idx = ws.h_hit->tile_col;
        req.a_codes = hac.data();
        req.a_scales = has.data();
        req.b_codes = B_cat.h_b_codes.data();
        req.b_scales = B_cat.h_b_scales.data();
        req.run_zk_prove_test = (nw == 1 && M <= 128) ? 1 : 0;
        char *b64 = nullptr, *err = nullptr;
        int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
        if (rc == 0) {
          pearl_v4_free_string(b64);
        } else {
          std::fprintf(stderr, "  [FAIL] catK ZK-PoW (%s nw=%d): %s\n", name, nw, err ? err : "(null)");
          if (err) pearl_v4_free_string(err);
          one_ok = false;
        }
      } else {
        std::fprintf(stderr, "  [FAIL] catK ZK-PoW (%s nw=%d): no hit found\n", name, nw);
      }
      res.zk_ok &= one_ok;
    }
    CUDA_CHECK(cudaFree(d_ebnd));
  }

  if (iters > 0) {
    res.unfused_us = time_min_us(ws, warmup, iters, [&] { run_unfused(); });
    res.fused_pq_us = time_min_us(ws, warmup, iters, [&] { run_fused_pq(use_nw_k); });
    res.fused_nq_us = time_min_us(ws, warmup, iters, [&] { run_fused_nq(use_nw_k); });
    res.fused_gemm_us = time_min_us(ws, warmup, iters, [&] { run_fused_gemm(use_nw_k, d_bnd_k); });
    res.fused_us = time_min_us(ws, warmup, iters, [&] {
      run_fused_pq(use_nw_k);
      run_fused_nq(use_nw_k);
      run_fused_gemm(use_nw_k, d_bnd_k);
    });
    const double save = res.unfused_us - res.fused_us;
    std::printf("%-24s %4dx%4dx%4d | unfused:%7.1f | catK:%7.1f (pq=%5.1f nq=%5.1f gemm=%6.1f nw=%d) | save:%+7.1f us (%+5.1f%%) | rl=%.4f %s%s\n",
                name, M, N, K, res.unfused_us, res.fused_us,
                res.fused_pq_us, res.fused_nq_us, res.fused_gemm_us, use_nw_k ? 1 : 0,
                save, 100.0 * save / std::max(res.unfused_us, 1e-6), res.rl,
                res.acc_ok ? "PASS" : "FAIL",
                verify_zk ? (res.zk_ok ? " zk=PASS" : " zk=FAIL") : "");
  }

  CUDA_CHECK(cudaFree(d_xq_all));
  CUDA_CHECK(cudaFree(d_xs_all));
  CUDA_CHECK(cudaFree(d_part));
  CUDA_CHECK(cudaFree(d_out_ref));
  CUDA_CHECK(cudaFree(d_out_cat));
  CUDA_CHECK(cudaFree(d_bnd_s));
  CUDA_CHECK(cudaFree(d_bnd_k));
  CUDA_CHECK(cudaFree(d_lock));
  for (int s = 0; s < k_slices; ++s) Bs[s].destroy();
  B_cat.destroy();
  return res;
}

struct Int8PeelResult {
  double bf16_gemm_us = 0.0;
  double i8_gemm_us = 0.0;
  double bf16_tot_us = 0.0;
  double i8_tot_us = 0.0;
  double rl = 1.0;
  bool acc_ok = false;
  bool zk_ok = true;
};

static Int8PeelResult bench_int8_peel(const char* name, int M, int N, int K, int split_stride,
                                      const uint8_t parent108[108], const uint8_t proposed76[76],
                                      const uint32_t* d_ka, const uint8_t target32[32],
                                      PingPongWs& ws, int warmup, int iters, bool verify_zk) {
  Int8PeelResult res{};
  std::mt19937 rng(21300u + uint32_t(M ^ N ^ K));
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<uint8_t> h_l1(size_t(N) * size_t(K));
  std::vector<uint8_t> h_sc(size_t(N / 32) * size_t(K / 32), 127u);
  for (size_t i = 0; i < h_l1.size(); ++i) h_l1[i] = f32_to_e4m3(dist(rng) * 1.5f);

  PreparedSliceB B_bf16, B_i8;
  B_bf16.init_from_l1_pm(N, K, h_l1.data(), h_sc.data(), parent108, false, pearl::kPeelModeBf16);
  B_i8.init_from_l1_pm(N, K, h_l1.data(), h_sc.data(), parent108, verify_zk, pearl::kPeelModeInt8);

  uint8_t *d_x = nullptr, *d_xs = nullptr;
  fill_fp8_input(M, K, 21400u + uint32_t(M ^ K), d_x, d_xs);

  const size_t out_elems = size_t(M) * size_t(N);
  __nv_bfloat16 *d_out_bf16 = nullptr, *d_out_i8 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_out_bf16, out_elems * 2ull));
  CUDA_CHECK(cudaMalloc(&d_out_i8, out_elems * 2ull));

  uint8_t bnd_h[32];
  pearl_v4_compute_bound(target32, 4, 128, K, bnd_h);
  uint32_t *d_bnd = nullptr, *d_lock = nullptr;
  CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMalloc(&d_lock, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_bnd, bnd_h, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_lock, 0, sizeof(uint32_t)));

  const uint8_t hid_a = pearl::select_a_hash_id(M, K, false);
  const bool use_nw = (size_t(M) * size_t(K) >= (10ull << 20));

  auto prep_mode = [&](int slot, const PreparedSliceB& B, int pm) {
    pearl::launch_prequant_row_fp8_merkle(d_x, d_xs,
                                         use_nw ? nullptr : ws.d_ac[slot],
                                         use_nw ? nullptr : ws.d_as[slot],
                                         ws.d_ssq[slot], ws.d_amax[slot],
                                         d_ka, ws.d_scr[slot], ws.d_rac[slot], ws.d_ras[slot], M, K, ws.st,
                                         B.d_seed_b, hid_a, 4, ws.d_ak[slot], ws.d_merkle_cnt[slot], !use_nw, 0);
    if (use_nw) {
      pearl::launch_noisy_quant_from_fp8(d_x, d_xs, ws.d_ssq[slot], ws.d_amax[slot], ws.d_ak[slot]->noise_key_a,
                                         B.d_f_a, B.d_f_b_t, ws.d_ap[slot], nullptr, ws.d_inva[slot], ws.d_apeel[slot],
                                         M, K, ws.st, true, nullptr, nullptr, pm, 0);
    } else {
      pearl::launch_noisy_quant(ws.d_ac[slot], ws.d_as[slot], ws.d_ssq[slot], ws.d_amax[slot], ws.d_ak[slot]->noise_key_a, 0,
                                B.d_f_a, B.d_f_b_t, ws.d_ap[slot], nullptr, ws.d_inva[slot], ws.d_apeel[slot],
                                M, K, ws.st, true, nullptr, nullptr, nullptr, pm);
    }
  };

  auto gemm_mode = [&](int slot, const PreparedSliceB& B, __nv_bfloat16* d_out, int pm, const uint32_t* bnd_ptr) {
    const uint32_t nonce = use_nw ? 0x80000022u : 0x22u;
    const int8_t* c_src = use_nw ? reinterpret_cast<const int8_t*>(d_x) : ws.d_ac[slot];
    const uint16_t* s_src = use_nw ? reinterpret_cast<const uint16_t*>(d_xs) : ws.d_as[slot];
    if (split_stride > 0) {
      const size_t slice_elems = size_t(M) * size_t(split_stride);
      pearl::launch_infer_gemm_sm121_split4(
          ws.d_ap[slot], B.d_b_prime, ws.d_apeel[slot], B.d_b_peel,
          ws.d_inva[slot], B.d_inv_alpha_b,
          d_out, d_out + slice_elems, d_out + 2 * slice_elems, d_out + 3 * slice_elems,
          split_stride, split_stride, M, N, K,
          ws.d_ak[slot], B.d_hb, bnd_ptr, nonce, 0u, ws.h_hit,
          ws.d_snap_ac, c_src, ws.d_snap_as, s_src, ws.st, nullptr, d_lock, B.d_seed_b, pm, 0);
    } else {
      pearl::launch_infer_gemm_sm121(
          ws.d_ap[slot], B.d_b_prime, ws.d_apeel[slot], B.d_b_peel,
          ws.d_inva[slot], B.d_inv_alpha_b, d_out, M, N, K,
          ws.d_ak[slot], B.d_hb, bnd_ptr, nonce, 0u, ws.h_hit,
          ws.d_snap_ac, c_src, ws.d_snap_as, s_src, ws.st,
          nullptr, 0, nullptr, nullptr, 0, d_lock, B.d_seed_b, pm, 0);
    }
  };

  std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
  CUDA_CHECK(cudaMemsetAsync(d_lock, 0, sizeof(uint32_t), ws.st));
  CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
  CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[1], 0, sizeof(int32_t), ws.st));
  prep_mode(0, B_bf16, pearl::kPeelModeBf16);
  gemm_mode(0, B_bf16, d_out_bf16, pearl::kPeelModeBf16, d_bnd);
  prep_mode(1, B_i8, pearl::kPeelModeInt8);
  gemm_mode(1, B_i8, d_out_i8, pearl::kPeelModeInt8, d_bnd);
  CUDA_CHECK(cudaStreamSynchronize(ws.st));

  std::vector<uint16_t> h_bf16(out_elems), h_i8(out_elems);
  CUDA_CHECK(cudaMemcpy(h_bf16.data(), d_out_bf16, out_elems * 2ull, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_i8.data(), d_out_i8, out_elems * 2ull, cudaMemcpyDeviceToHost));
  double e2 = 0.0, r2 = 0.0;
  for (size_t i = 0; i < out_elems; ++i) {
    uint32_t ua = uint32_t(h_bf16[i]) << 16, ub = uint32_t(h_i8[i]) << 16;
    float fa, fb;
    std::memcpy(&fa, &ua, 4);
    std::memcpy(&fb, &ub, 4);
    double d = double(fa) - double(fb);
    e2 += d * d;
    r2 += double(fa) * double(fa);
  }
  res.rl = std::sqrt(e2 / std::max(r2, 1e-12));
  res.acc_ok = (res.rl < 0.008);

  if (verify_zk) {
    uint8_t easy_t[32], easy_b[32];
    pearl_v4_nbits_to_target(0x1e0fffffu, easy_t);
    pearl_v4_compute_bound(easy_t, 4, 128, K, easy_b);
    uint32_t* d_ebnd = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ebnd, 32));
    CUDA_CHECK(cudaMemcpy(d_ebnd, easy_b, 32, cudaMemcpyHostToDevice));
    std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
    CUDA_CHECK(cudaMemsetAsync(d_lock, 0, sizeof(uint32_t), ws.st));
    gemm_mode(1, B_i8, d_out_i8, pearl::kPeelModeInt8, d_ebnd);
    CUDA_CHECK(cudaStreamSynchronize(ws.st));
    res.zk_ok = (ws.h_hit->found != 0u);
    if (res.zk_ok) {
      const size_t ab = size_t(M) * size_t(K), asc = size_t(M) * size_t(K / 8);
      std::vector<int8_t> hac(ab);
      std::vector<uint16_t> has(asc);
      if (use_nw) {
        pearl::launch_prequant_row_fp8(reinterpret_cast<const uint8_t*>(ws.d_snap_ac),
                                       reinterpret_cast<const uint8_t*>(ws.d_snap_as),
                                       ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], M, K, ws.st);
        CUDA_CHECK(cudaStreamSynchronize(ws.st));
        CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_ac[0], ab, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(has.data(), ws.d_as[0], asc * 2ull, cudaMemcpyDeviceToHost));
      } else {
        CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2ull, cudaMemcpyDeviceToHost));
      }
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76;
      req.ancestor_headers = parent108;
      req.num_ancestors = 1;
      req.ancestor_index = 0;
      req.nbits_override = 0x1e0fffffu;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = static_cast<uint8_t>(ws.h_hit->hash_id_a);
      req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = ws.h_hit->tile_row;
      req.tile_col_idx = ws.h_hit->tile_col;
      req.a_codes = hac.data();
      req.a_scales = has.data();
      req.b_codes = B_i8.h_b_codes.data();
      req.b_scales = B_i8.h_b_scales.data();
      req.run_zk_prove_test = 0;
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc == 0) pearl_v4_free_string(b64);
      else {
        std::fprintf(stderr, "  [FAIL] INT8 peel ZK-PoW (%s): %s\n", name, err ? err : "(null)");
        if (err) pearl_v4_free_string(err);
        res.zk_ok = false;
      }
    }
    CUDA_CHECK(cudaFree(d_ebnd));
  }

  if (iters > 0) {
    res.bf16_gemm_us = time_min_us(ws, warmup, iters, [&] { gemm_mode(0, B_bf16, d_out_bf16, pearl::kPeelModeBf16, d_bnd); });
    res.i8_gemm_us = time_min_us(ws, warmup, iters, [&] { gemm_mode(1, B_i8, d_out_i8, pearl::kPeelModeInt8, d_bnd); });
    res.bf16_tot_us = time_min_us(ws, warmup, iters, [&] {
      prep_mode(0, B_bf16, pearl::kPeelModeBf16);
      gemm_mode(0, B_bf16, d_out_bf16, pearl::kPeelModeBf16, d_bnd);
    });
    res.i8_tot_us = time_min_us(ws, warmup, iters, [&] {
      prep_mode(1, B_i8, pearl::kPeelModeInt8);
      gemm_mode(1, B_i8, d_out_i8, pearl::kPeelModeInt8, d_bnd);
    });
    const double save_g = res.bf16_gemm_us - res.i8_gemm_us;
    const double save_t = res.bf16_tot_us - res.i8_tot_us;
    std::printf("%-24s %4dx%5dx%4d | gemm bf16:%6.1f i8:%6.1f (%+6.1f us, %+5.1f%%) | tot bf16:%6.1f i8:%6.1f (%+6.1f us) | rl=%.5f %s%s\n",
                name, M, N, K, res.bf16_gemm_us, res.i8_gemm_us, save_g,
                100.0 * save_g / std::max(res.bf16_gemm_us, 1e-6),
                res.bf16_tot_us, res.i8_tot_us, save_t, res.rl,
                res.acc_ok ? "PASS" : "FAIL",
                verify_zk ? (res.zk_ok ? " zk=PASS" : " zk=FAIL") : "");
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_xs));
  CUDA_CHECK(cudaFree(d_out_bf16));
  CUDA_CHECK(cudaFree(d_out_i8));
  CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_lock));
  B_bf16.destroy();
  B_i8.destroy();
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  int warmup = 3;
  int iters = 10;
  bool iters_set = false;
  bool verify_only = false;
  bool wavec_only = false;
  bool batch1_only = false;
  bool v011_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) { iters = std::atoi(argv[++i]); iters_set = true; }
    else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--quick") == 0) { warmup = 1; iters = 2; iters_set = true; }
    else if (std::strcmp(argv[i], "--verify-only") == 0) { verify_only = true; warmup = 0; iters = 0; }
    else if (std::strcmp(argv[i], "--wavec") == 0) { wavec_only = true; }
    else if (std::strcmp(argv[i], "--batch1") == 0) { batch1_only = true; if (!iters_set) iters = 25; }
    else if (std::strcmp(argv[i], "--v011") == 0) { v011_only = true; if (!iters_set) iters = 25; }
  }

  pearl::warm_ops_smem_attributes();
  pearl::warm_gemm_smem_attributes();

  uint8_t parent108[108], proposed76[76], ka[32], target32[32];
  // Hard target during timing so hit snapshot never fires on timed runs
  make_linked_headers(0x18010000u, parent108, proposed76);
  pearl_v4_key_a(proposed76, ka);
  pearl_v4_nbits_to_target(0x18010000u, target32);

  uint32_t* d_ka = nullptr;
  CUDA_CHECK(cudaMalloc(&d_ka, 32));
  CUDA_CHECK(cudaMemcpy(d_ka, ka, 32, cudaMemcpyHostToDevice));

  PingPongWs ws;
  ws.init();

  // Shared quiet-min prep bench: passes real device ws.d_merkle_cnt[0] (self_close=true!)
  // and measures BOTH write_codes=true (pq_wr + nq_wr) and write_codes=false (pq_nw + nq_fp8).
  auto bench_prep_min = [&](const char* lbl, int M, int N, int K, int min_iters) {
    PreparedSliceB B;
    B.init(N, K, parent108, 7101u + uint32_t(M ^ N ^ K), false);
    uint8_t *dx = nullptr, *dxs = nullptr;
    fill_fp8_input(M, K, 8101u + uint32_t(M ^ K), dx, dxs);
    const uint8_t hid_a = pearl::select_a_hash_id(M, K, false);
    const int nt = std::max(iters, min_iters);
    CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
    double t_pq_wr = time_min_us(ws, warmup, nt, [&] {
      pearl::launch_prequant_row_fp8_merkle(dx, dxs, ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B.d_seed_b, hid_a, 4, ws.d_ak[0], ws.d_merkle_cnt[0], /*write_codes=*/true);
    });
    double t_nq_wr = time_min_us(ws, warmup, nt, [&] {
      pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                M, K, ws.st, /*f_other_tiled_t=*/true);
    });
    CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
    double t_pq_nw = time_min_us(ws, warmup, nt, [&] {
      pearl::launch_prequant_row_fp8_merkle(dx, dxs, nullptr, nullptr, ws.d_ssq[0], ws.d_amax[0],
                                            d_ka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], M, K, ws.st,
                                            B.d_seed_b, hid_a, 4, ws.d_ak[0], ws.d_merkle_cnt[0], /*write_codes=*/false);
    });
    double t_nq_nw = time_min_us(ws, warmup, nt, [&] {
      pearl::launch_noisy_quant_from_fp8(dx, dxs, ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a,
                                         B.d_f_a, B.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                         M, K, ws.st, /*f_other_tiled_t=*/true);
    });
    std::printf("%-22s %4dx%5dx%4d | wr: pq=%5.1f nq=%5.1f sum=%5.1f us | nw: pq=%5.1f nq=%5.1f sum=%5.1f us (self_close=1, hid_a=%u)\n",
                lbl, M, N, K, t_pq_wr, t_nq_wr, t_pq_wr + t_nq_wr, t_pq_nw, t_nq_nw, t_pq_nw + t_nq_nw, (unsigned)hid_a);
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dxs));
    B.destroy();
  };

  if (v011_only) {
    const int n_it = std::max(iters, 25);
    std::printf("==========================================================================================================================================================\n");
    std::printf("Pearl V4 v0.11.0 Microbench & ZK-PoW Verification: #1 wo_b cat3_K/cat4_K + #2 Tiled INT8 Rank-64 Peel (sm_121a GB10, iters=%d)\n", n_it);
    std::printf("==========================================================================================================================================================\n");
    bool ok = true;
    auto c3_128  = bench_wob_catk("wo_b cat3_K+sum2 (128)",  128, 5120, 2048, 3, true,  parent108, proposed76, d_ka, target32, ws, warmup, n_it, true);
    auto c3_1536 = bench_wob_catk("wo_b cat3_K+sum2 (1536)", 1536, 5120, 2048, 3, true, parent108, proposed76, d_ka, target32, ws, warmup, n_it, true);
    auto c3_2048 = bench_wob_catk("wo_b cat3_K+sum2 (2048)", 2048, 5120, 2048, 3, true, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    auto c4_128  = bench_wob_catk("wo_b cat4_K (128)",       128, 5120, 2048, 4, false, parent108, proposed76, d_ka, target32, ws, warmup, n_it, true);
    auto c4_512  = bench_wob_catk("wo_b cat4_K (512)",       512, 5120, 2048, 4, false, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    auto c4_1536 = bench_wob_catk("wo_b cat4_K (1536)",      1536, 5120, 2048, 4, false, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    auto c4_2048 = bench_wob_catk("wo_b cat4_K (2048)",      2048, 5120, 2048, 4, false, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    ok &= c3_128.acc_ok && c3_128.zk_ok && c3_1536.acc_ok && c3_1536.zk_ok && c3_2048.acc_ok &&
          c4_128.acc_ok && c4_128.zk_ok && c4_512.acc_ok && c4_1536.acc_ok && c4_2048.acc_ok;

    std::printf("\n--- #2 Tiled INT8 Rank-64 Peel vs BF16 Peel (2x TC rate, 2-half FP32 scales, 0 extra VRAM) ---\n");
    auto p_cat4_3k = bench_int8_peel("cat4 TOA wq_b (3072)",  3072, 32768, 1280, 8192, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    auto p_cat4_2k = bench_int8_peel("cat4 TOA wq_b (2056)",  2056, 32768, 1280, 8192, parent108, proposed76, d_ka, target32, ws, warmup, n_it, true);
    auto p_wqb_128 = bench_int8_peel("TOA wq_b (128)",         128,  8192, 1280,    0, parent108, proposed76, d_ka, target32, ws, warmup, n_it, true);
    auto p_wob_3k  = bench_int8_peel("wo_b cat3_K (1536)",    1536,  5120, 6144,    0, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    auto p_qkv_3k  = bench_int8_peel("wq_wkv (3072)",         3072,  1792, 5120,    0, parent108, proposed76, d_ka, target32, ws, warmup, n_it, false);
    ok &= p_cat4_3k.acc_ok && p_cat4_2k.acc_ok && p_cat4_2k.zk_ok &&
          p_wqb_128.acc_ok && p_wqb_128.zk_ok && p_wob_3k.acc_ok && p_qkv_3k.acc_ok;

    std::printf("\nv0.11.0 overall: %s\n", ok ? "PASS" : "FAIL");
    ws.destroy();
    CUDA_CHECK(cudaFree(d_ka));
    return ok ? 0 : 1;
  }

  if (batch1_only) {
    const int b1_iters = std::max(iters, 25);
    std::printf("==========================================================================================================================================================\n");
    std::printf("Pearl V4 v0.10.0 Batch 1 Quiet-Min Suite (sm_121a GB10, warmup=%d iters=%d)\n", warmup, b1_iters);
    std::printf("==========================================================================================================================================================\n");
    bool ok = true;
    // 1. All 8 DeepSeek prefill shapes + wo_b sum4 (quiet-min 25 iters)
    ok &= bench_wavec_gemm_shape("wq_wkv (Q=3072)",       3072,  1792, 5120, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("TOA wq_b (Q=3072)",     3072,  8192, 1280, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("TOA wq_b (Q=2056)",     2056,  8192, 1280, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("cat4 TOA wq_b (3072)",  3072, 32768, 1280, false, 8192, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("wo_b (Qh=1536)",        1536,  5120, 2048, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("wo_b sum4 (Qh=1536)",   1536,  5120, 2048, true,     0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("wo_b (Q=3072)",         3072,  5120, 2048, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("sh13 (Q=3072)",         3072,  1152, 5120, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    // 2. M=128 woven-chunk shapes (128x2048, 128x5120, 128x1280)
    std::printf("--- M=128 Woven-Chunk GEMM Quiet-Min (128x2048, 128x5120, 128x1280) ---\n");
    ok &= bench_wavec_gemm_shape("wo_b (M=128)",           128,  5120, 2048, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("wq_wkv (M=128)",         128,  1792, 5120, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    ok &= bench_wavec_gemm_shape("TOA wq_b (M=128)",       128,  8192, 1280, false,    0, parent108, d_ka, target32, ws, warmup, b1_iters).ok;
    // 3. Prep Quiet-Min (self_close=true with real d_merkle_cnt, write_codes=true AND write_codes=false)
    std::printf("\n--- Batch 1 Prep Quiet-Min (self_close=true, write_codes=true vs false; PEARL_PF_5120_1PASS=%s, PEARL_NQ_BM32=%s) ---\n",
                std::getenv("PEARL_PF_5120_1PASS") ? std::getenv("PEARL_PF_5120_1PASS") : "default",
                std::getenv("PEARL_NQ_BM32") ? std::getenv("PEARL_NQ_BM32") : "default");
    bench_prep_min("wq_wkv (Q=3072)", 3072, 1792, 5120, b1_iters);
    bench_prep_min("sh13 (Q=3072)",   3072, 1152, 5120, b1_iters);
    bench_prep_min("wo_b (Qh=1536)",  1536, 5120, 2048, b1_iters);
    bench_prep_min("wo_b (Q=3072)",   3072, 5120, 2048, b1_iters);
    bench_prep_min("TOA wq_b (3072)", 3072, 8192, 1280, b1_iters);
    bench_prep_min("TOA wq_b (2056)", 2056, 8192, 1280, b1_iters);
    bench_prep_min("wo_b (M=128)",     128, 5120, 2048, b1_iters);
    bench_prep_min("wq_wkv (M=128)",   128, 1792, 5120, b1_iters);
    bench_prep_min("TOA wq_b (M=128)", 128, 8192, 1280, b1_iters);

    // 4. PearlRuntime E2E (including 2-slot ping-pong prestage_infer_a_fp8 verification!)
    std::printf("\n--- Batch 1 PearlRuntime E2E (O(1) rotation + 2-slot ping-pong prestage + skip_fa_scales_copy) ---\n");
    ok &= verify_pearl_runtime_e2e(parent108, proposed76);

    // 5. Real Plonky2 ZK-PoW verification (self_close=true with d_merkle_cnt, write_codes=true & write_codes=false)
    std::printf("\n--- Batch 1 Plonky2 ZK-PoW Verification (self_close=true, write_codes=true & false) ---\n");
    {
      const int zk_m = 128, zk_n = 5120, zk_k = 2048;
      uint8_t zp108[108], zprop76[76], zka[32], ztgt[32], zbnd[32];
      make_linked_headers(0x1e0fffffu, zp108, zprop76);
      pearl_v4_key_a(zprop76, zka);
      pearl_v4_nbits_to_target(0x1e0fffffu, ztgt);
      pearl_v4_compute_bound(ztgt, 4, 128, zk_k, zbnd);
      uint32_t *d_zka = nullptr, *d_zbnd = nullptr, *d_zlock = nullptr;
      CUDA_CHECK(cudaMalloc(&d_zka, 32));
      CUDA_CHECK(cudaMalloc(&d_zbnd, 32));
      CUDA_CHECK(cudaMalloc(&d_zlock, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemcpy(d_zka, zka, 32, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_zbnd, zbnd, 32, cudaMemcpyHostToDevice));

      PreparedSliceB Bz;
      Bz.init(zk_n, zk_k, zp108, 9917u, /*keep_host_b=*/true);
      uint8_t *dx = nullptr, *dxs = nullptr;
      fill_fp8_input(zk_m, zk_k, 9923u, dx, dxs);
      __nv_bfloat16* d_out = nullptr;
      CUDA_CHECK(cudaMalloc(&d_out, size_t(zk_m) * size_t(zk_n) * 2));
      const uint8_t hid_a = pearl::select_a_hash_id(zk_m, zk_k, false);

      for (int nw = 0; nw <= 1; ++nw) {
        const bool use_nw = (nw != 0);
        std::memset(ws.h_hit, 0, sizeof(pearl::HitRecord));
        CUDA_CHECK(cudaMemsetAsync(d_zlock, 0, sizeof(uint32_t), ws.st));
        CUDA_CHECK(cudaMemsetAsync(ws.d_merkle_cnt[0], 0, sizeof(int32_t), ws.st));
        pearl::launch_prequant_row_fp8_merkle(dx, dxs,
                                              use_nw ? nullptr : ws.d_ac[0],
                                              use_nw ? nullptr : ws.d_as[0],
                                              ws.d_ssq[0], ws.d_amax[0],
                                              d_zka, ws.d_scr[0], ws.d_rac[0], ws.d_ras[0], zk_m, zk_k, ws.st,
                                              Bz.d_seed_b, hid_a, 4, ws.d_ak[0], ws.d_merkle_cnt[0],
                                              /*write_codes=*/!use_nw);
        if (use_nw) {
          pearl::launch_noisy_quant_from_fp8(dx, dxs, ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a,
                                             Bz.d_f_a, Bz.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                             zk_m, zk_k, ws.st, /*f_other_tiled_t=*/true);
        } else {
          pearl::launch_noisy_quant(ws.d_ac[0], ws.d_as[0], ws.d_ssq[0], ws.d_amax[0], ws.d_ak[0]->noise_key_a, 0,
                                    Bz.d_f_a, Bz.d_f_b_t, ws.d_ap[0], nullptr, ws.d_inva[0], ws.d_apeel[0],
                                    zk_m, zk_k, ws.st, /*f_other_tiled_t=*/true);
        }
        const uint32_t nonce_arg = use_nw ? 0x80000001u : 1u;
        const int8_t* codes_src = use_nw ? reinterpret_cast<const int8_t*>(dx) : ws.d_ac[0];
        const uint16_t* scales_src = use_nw ? reinterpret_cast<const uint16_t*>(dxs) : ws.d_as[0];
        pearl::launch_infer_gemm_sm121(ws.d_ap[0], Bz.d_b_prime, ws.d_apeel[0], Bz.d_b_peel,
                                       ws.d_inva[0], Bz.d_inv_alpha_b, d_out, zk_m, zk_n, zk_k,
                                       ws.d_ak[0], Bz.d_hb, d_zbnd, nonce_arg, 0u, ws.h_hit,
                                       ws.d_snap_ac, codes_src, ws.d_snap_as, scales_src, ws.st,
                                       nullptr, 0, nullptr, nullptr, 0, d_zlock, Bz.d_seed_b);
        CUDA_CHECK(cudaStreamSynchronize(ws.st));
        bool mode_ok = (ws.h_hit->found != 0u);
        if (mode_ok) {
          const size_t ab = size_t(zk_m) * size_t(zk_k);
          const size_t asc = size_t(zk_m) * size_t(zk_k / 8);
          std::vector<int8_t> hac(ab);
          std::vector<uint16_t> has(asc);
          if (use_nw) {
            pearl::launch_prequant_row_fp8(reinterpret_cast<const uint8_t*>(ws.d_snap_ac),
                                           reinterpret_cast<const uint8_t*>(ws.d_snap_as),
                                           ws.d_ac[1], ws.d_as[1], ws.d_ssq[1], ws.d_amax[1], zk_m, zk_k, ws.st);
            CUDA_CHECK(cudaStreamSynchronize(ws.st));
            CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_ac[1], ab, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(has.data(), ws.d_as[1], asc * 2, cudaMemcpyDeviceToHost));
          } else {
            CUDA_CHECK(cudaMemcpy(hac.data(), ws.d_snap_ac, ab, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(has.data(), ws.d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
          }
          PearlV4ProofRequest req{};
          req.proposed_header76 = zprop76;
          req.ancestor_headers = zp108;
          req.num_ancestors = 1;
          req.ancestor_index = 0;
          req.nbits_override = 0x1e0fffffu;
          req.m = zk_m; req.n = zk_n; req.k = zk_k; req.r = 32;
          req.hash_id_a = static_cast<uint8_t>(ws.h_hit->hash_id_a);
          req.hash_id_b = pearl::kHashId1024;
          req.tile_rows = 4; req.tile_cols = 128;
          req.tile_row_idx = ws.h_hit->tile_row;
          req.tile_col_idx = ws.h_hit->tile_col;
          req.a_codes = hac.data();
          req.a_scales = has.data();
          req.b_codes = Bz.h_b_codes.data();
          req.b_scales = Bz.h_b_scales.data();
          req.run_zk_prove_test = (nw == 1) ? 1 : 0;  // full Plonky2 STARK prove+verify on nowrite+skip_sc path!
          char *b64 = nullptr, *err = nullptr;
          int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
          if (rc == 0) {
            pearl_v4_free_string(b64);
          } else {
            std::fprintf(stderr, "  [FAIL] Batch 1 ZK-PoW (write_codes=%d): %s\n", use_nw ? 0 : 1, err ? err : "(null)");
            if (err) pearl_v4_free_string(err);
            mode_ok = false;
          }
        }
        std::printf("  Batch 1 ZK-PoW (%dx%dx%d, self_close=1, write_codes=%d, hid_a=%u%s): %s\n",
                    zk_m, zk_n, zk_k, use_nw ? 0 : 1, (unsigned)ws.h_hit->hash_id_a,
                    (nw == 1) ? ", +PLONKY2" : "", mode_ok ? "PASS" : "FAIL");
        ok &= mode_ok;
      }

      CUDA_CHECK(cudaFree(d_out));
      CUDA_CHECK(cudaFree(dx));
      CUDA_CHECK(cudaFree(dxs));
      CUDA_CHECK(cudaFree(d_zka));
      CUDA_CHECK(cudaFree(d_zbnd));
      CUDA_CHECK(cudaFree(d_zlock));
      Bz.destroy();
    }
    std::printf("\nBatch 1 overall: %s\n", ok ? "PASS" : "FAIL");
    ws.destroy();
    CUDA_CHECK(cudaFree(d_ka));
    return ok ? 0 : 1;
  }

  if (wavec_only) {
    std::printf("==========================================================================================================================================================\n");
    std::printf("Wave C A/B Microbench: 2x2_tma vs WS 128x256 TMA x BF16 Peel vs MXFP8 Peel (sm_121a GB10, warmup=%d iters=%d)\n", warmup, iters);
    std::printf("==========================================================================================================================================================\n");
    bool ok = true;
    ok &= bench_wavec_gemm_shape("wq_wkv (Q=3072)",       3072,  1792, 5120, false,    0, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("TOA wq_b (Q=3072)",     3072,  8192, 1280, false,    0, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("TOA wq_b (Q=2056)",     2056,  8192, 1280, false,    0, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("cat4 TOA wq_b (3072)",  3072, 32768, 1280, false, 8192, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("wo_b (Qh=1536)",        1536,  5120, 2048, false,    0, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("wo_b sum4 (Qh=1536)",   1536,  5120, 2048, true,     0, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("wo_b (Q=3072)",         3072,  5120, 2048, false,    0, parent108, d_ka, target32, ws, warmup, iters).ok;
    ok &= bench_wavec_gemm_shape("sh13 (Q=3072)",         3072,  1152, 5120, false,    0, parent108, d_ka, target32, ws, warmup, iters).ok;
    std::printf("\n--- Wave C Prep Quiet-Min Check (self_close=true, write_codes=true vs false; PEARL_PF_5120_1PASS=%s, PEARL_NQ_BM32=%s) ---\n",
                std::getenv("PEARL_PF_5120_1PASS") ? std::getenv("PEARL_PF_5120_1PASS") : "0",
                std::getenv("PEARL_NQ_BM32") ? std::getenv("PEARL_NQ_BM32") : "0");
    bench_prep_min("wq_wkv (Q=3072)", 3072, 1792, 5120, 20);
    bench_prep_min("sh13 (Q=3072)",   3072, 1152, 5120, 20);
    bench_prep_min("wo_b (Qh=1536)",  1536, 5120, 2048, 20);
    bench_prep_min("TOA wq_b (3072)", 3072, 8192, 1280, 20);
    std::printf("\n--- Wave C Runtime E2E (O(1) rotation + comm-shadow prestage) ---\n");
    ok &= verify_pearl_runtime_e2e(parent108, proposed76);
    std::printf("\nWave C overall: %s\n", ok ? "PASS" : "FAIL");
    ws.destroy();
    CUDA_CHECK(cudaFree(d_ka));
    return ok ? 0 : 1;
  }

  if (verify_only) {
    std::printf("=== Pearl V4 v0.7.0 Correctness & Rust zk-pow Verification (split2 + cat4 split4 + PDL + mid-M cliffs) ===\n");
    auto r1 = bench_shared_a_batch("wq_a+wkv (512)", 512, {1280, 512}, 5120, parent108, proposed76, d_ka, target32, ws, 0, 0, true);
    auto r2 = bench_shared_a_batch("TOA wq_b 4x (512)", 512, {8192, 8192, 8192, 8192}, 1280, parent108, proposed76, d_ka, target32, ws, 0, 0, true);
    auto r3 = bench_pipelined_indep_a("wo_b 3x sum4 (1536)", 1536, 5120, 2048, 3, true, parent108, proposed76, d_ka, target32, ws, 0, 0, true);
    auto r4 = bench_fused_wq_wkv_split2("fused [wq_a;wkv] (512)", 512, 1280, 512, 5120, parent108, proposed76, d_ka, target32, ws, 0, 0, true);
    auto r5 = bench_fused_toa_wqb_cat4_split4("cat4 TOA wq_b (2056)", 2056, 8192, 1280, parent108, proposed76, d_ka, target32, ws, 0, 0, true);
    auto r_nw0 = bench_nowrite_a_compare("nw wq_a (512)", 512, 1280, 5120, parent108, d_ka, target32, ws, 0, 0);
    auto r_nw1 = bench_nowrite_a_compare("nw wo_b (1536)", 1536, 5120, 2048, parent108, d_ka, target32, ws, 0, 0);
    auto r_nw2 = bench_nowrite_a_compare("nw wq_b (1680)", 1680, 8192, 1280, parent108, d_ka, target32, ws, 0, 0);
    bool rt_ok = verify_pearl_runtime_e2e(parent108, proposed76);
    std::printf("  NOWRITE_A bit-exact (512x5120, 1536x2048, 1680x1280): %s\n",
                (r_nw0.bit_exact && r_nw1.bit_exact && r_nw2.bit_exact) ? "PASS" : "FAIL");
    std::printf("  wq_a+wkv bit-exact: %s | zk-pow: %s\n", r1.bit_exact ? "PASS" : "FAIL", r1.zk_verified ? "PASS" : "FAIL");
    std::printf("  TOA wq_b 4x bit-exact: %s | zk-pow: %s\n", r2.bit_exact ? "PASS" : "FAIL", r2.zk_verified ? "PASS" : "FAIL");
    std::printf("  wo_b 3x sum4 (Qh=1536) bit-exact: %s | zk-pow: %s\n", r3.bit_exact ? "PASS" : "FAIL", r3.zk_verified ? "PASS" : "FAIL");
    std::printf("  fused [wq_a;wkv] split2: bit-exact=%s equiv=%s (%.3f/%.3f) | zk-pow: %s\n",
                r4.split2_bit_exact ? "PASS" : "FAIL", r4.unfused_equiv ? "PASS" : "FAIL",
                r4.rl_qa, r4.rl_kv, r4.zk_verified ? "PASS" : "FAIL");
    std::printf("  fused cat4 TOA wq_b split4 (Q=2056): bit-exact=%s equiv=%s (%.3f) | zk-pow: %s\n",
                r5.split4_bit_exact ? "PASS" : "FAIL", r5.unfused_equiv ? "PASS" : "FAIL",
                r5.max_rl, r5.zk_verified ? "PASS" : "FAIL");
    ws.destroy();
    CUDA_CHECK(cudaFree(d_ka));
    return (r1.bit_exact && r1.zk_verified && r2.bit_exact && r2.zk_verified &&
            r3.bit_exact && r3.zk_verified && r4.split2_bit_exact && r4.unfused_equiv && r4.zk_verified &&
            r5.split4_bit_exact && r5.unfused_equiv && r5.zk_verified &&
            r_nw0.bit_exact && r_nw1.bit_exact && r_nw2.bit_exact && rt_ok) ? 0 : 1;
  }

  std::printf("==========================================================================================================================\n");
  std::printf("Pearl V4 FP8 Inference Mining Per-Stage Breakdown (sm_121a GB10, warmup=%d iters=%d)\n", warmup, iters);
  std::printf("==========================================================================================================================\n");
  std::printf("%-20s %14s | %-21s | %-5s | %-6s | %-21s | %s\n",
              "Shape", "M x N x K", "pq_merkle (pq+mrk) us", "fin", "noisyq", "infer_gemm (peel) us", "total us");
  std::printf("--------------------------------------------------------------------------------------------------------------------------\n");
  // Full prefill shapes (Q=3072, Q=2056, Q=1680, Qh=1536)
  bench_single_shape("wq_a (Q=3072)",       3072, 1280, 5120, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("wkv  (Q=3072)",       3072,  512, 5120, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("TOA wq_b (Q=3072)",   3072, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("TOA wq_b (Q=2056)",   2056, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("TOA wq_b (Q=1680)",   1680, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("wo_b (Qh=1536)",      1536, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("wo_b (Q=2056)",       2056, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("wo_b (Q=3072)",       3072, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("sh13 (Q=3072)",       3072, 1152, 5120, parent108, d_ka, target32, ws, warmup, iters);
  std::printf("--------------------------------------------------------------------------------------------------------------------------\n");
  // Narrow prefill shapes (M=512)
  bench_single_shape("wq_a (M=512)",         512, 1280, 5120, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("wkv  (M=512)",         512,  512, 5120, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("TOA wq_b (M=512)",     512, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  bench_single_shape("wo_b (M=512)",         512, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);

  std::printf("\n==========================================================================================================================\n");
  std::printf("Wave A PEARL_NOWRITE_A Comparison: Legacy pq_merkle(write=true)+noisyq vs pq_merkle(write=false)+noisyq_from_fp8\n");
  std::printf("==========================================================================================================================\n");
  auto nw_wqa_3k  = bench_nowrite_a_compare("wq_a (Q=3072)",     3072, 1280, 5120, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_qkv_3k  = bench_nowrite_a_compare("wq_wkv (Q=3072)",   3072, 1792, 5120, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wqb_3k  = bench_nowrite_a_compare("TOA wq_b (Q=3072)", 3072, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wqb_2k  = bench_nowrite_a_compare("TOA wq_b (Q=2056)", 2056, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wqb_16  = bench_nowrite_a_compare("TOA wq_b (Q=1680)", 1680, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wob_15  = bench_nowrite_a_compare("wo_b (Qh=1536)",    1536, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wob_2k  = bench_nowrite_a_compare("wo_b (Q=2056)",     2056, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wob_3k  = bench_nowrite_a_compare("wo_b (Q=3072)",     3072, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_sh_3k   = bench_nowrite_a_compare("sh13 (Q=3072)",     3072, 1152, 5120, parent108, d_ka, target32, ws, warmup, iters);
  auto nw_wqa_512 = bench_nowrite_a_compare("wq_a (M=512)",       512, 1280, 5120, parent108, d_ka, target32, ws, warmup, iters);

  std::printf("\n==========================================================================================================================\n");
  std::printf("1-Stream Serial vs 2-Stream Ping-Pong Overlapped Multi-Slice Benchmarks\n");
  std::printf("==========================================================================================================================\n");
  auto ov_qkv_3k = bench_shared_a_batch("wq_a+wkv (3072)", 3072, {1280, 512}, 5120, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  auto ov_wqb_3k = bench_shared_a_batch("TOA wq_b 4x (3072)", 3072, {8192, 8192, 8192, 8192}, 1280, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  auto ov_wob3_h = bench_pipelined_indep_a("wo_b 3x sum4 (Qh=1536)", 1536, 5120, 2048, 3, true, parent108, proposed76, d_ka, target32, ws, warmup, iters, true);
  auto ov_wob4_h = bench_pipelined_indep_a("wo_b 4x sum4 (Qh=1536)", 1536, 5120, 2048, 4, true, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  auto ov_wob4_3k = bench_pipelined_indep_a("wo_b 4x sum4 (Q=3072)", 3072, 5120, 2048, 4, true, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  std::printf("--------------------------------------------------------------------------------------------------------------------------\n");
  bench_shared_a_batch("wq_a+wkv (512)", 512, {1280, 512}, 5120, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  bench_shared_a_batch("TOA wq_b 4x (512)", 512, {8192, 8192, 8192, 8192}, 1280, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  bench_pipelined_indep_a("wo_b 3x sum4 (512)", 512, 5120, 2048, 3, true, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  bench_pipelined_indep_a("wo_b 4x sum4 (512)", 512, 5120, 2048, 4, true, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);

  std::printf("\n==========================================================================================================================\n");
  std::printf("Fused [wq_a; wkv] cat2 split2 (N=1280+512=1792, K=5120) vs Unfused wq_a + wkv\n");
  std::printf("==========================================================================================================================\n");
  auto s2_3k = bench_fused_wq_wkv_split2("fused [wq_a;wkv] (3072)", 3072, 1280, 512, 5120, parent108, proposed76, d_ka, target32, ws, warmup, iters, true);
  auto s2_512 = bench_fused_wq_wkv_split2("fused [wq_a;wkv] (512)", 512, 1280, 512, 5120, parent108, proposed76, d_ka, target32, ws, warmup, iters, true);

  std::printf("\n==========================================================================================================================\n");
  std::printf("Fused TOA wq_b cat4 split4 (N=4x8192=32768, K=1280) vs Unfused 4x TOA wq_b\n");
  std::printf("==========================================================================================================================\n");
  auto s4_3k = bench_fused_toa_wqb_cat4_split4("cat4 TOA wq_b (3072)", 3072, 8192, 1280, parent108, proposed76, d_ka, target32, ws, warmup, iters, true);
  auto s4_2k = bench_fused_toa_wqb_cat4_split4("cat4 TOA wq_b (2056)", 2056, 8192, 1280, parent108, proposed76, d_ka, target32, ws, warmup, iters, true);
  auto s4_16 = bench_fused_toa_wqb_cat4_split4("cat4 TOA wq_b (1680)", 1680, 8192, 1280, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);
  auto s4_512 = bench_fused_toa_wqb_cat4_split4("cat4 TOA wq_b (512)", 512, 8192, 1280, parent108, proposed76, d_ka, target32, ws, warmup, iters, false);

  const char* bn32_env = std::getenv("PEARL_DEC_BN32");
  std::printf("\n==========================================================================================================================\n");
  std::printf("Decode Shapes (M = 4, 8, 12, 16; PEARL_DEC_BN32=%s — run with PEARL_DEC_BN32=0 vs 1 for BN=128 vs BN=32)\n",
              bn32_env ? bn32_env : "default");
  std::printf("==========================================================================================================================\n");
  for (int m : {4, 8, 12, 16}) {
    char lbl[32];
    std::snprintf(lbl, sizeof(lbl), "dec wq_b (M=%d)", m);
    bench_decode_shape(lbl, m, 8192, 1280, parent108, d_ka, target32, ws, warmup, iters);
    std::snprintf(lbl, sizeof(lbl), "dec wo_b (M=%d)", m);
    bench_decode_shape(lbl, m, 5120, 2048, parent108, d_ka, target32, ws, warmup, iters);
  }

  // Extrapolated 64K prompt savings with Wave 2 policy:
  //   - Fused [wq_a; wkv] split2 vs unfused 1-stream wq_a+wkv
  //   - Shape-aware normal-priority 2-stream overlap: TOA wq_b 4x on 2-st(norm), wo_b 3x on 1-st serial (0 regression!)
  const double save_fused_qkv_us = s2_3k.unfused_us - s2_3k.fused_us;
  const double save_wqb_norm_us = ov_wqb_3k.serial_us - ov_wqb_3k.norm_us;
  const double save_per_layer_chunk_us = save_fused_qkv_us + save_wqb_norm_us;
  const double save_per_64k_ms = save_per_layer_chunk_us * 20.0 * (65536.0 / 12288.0) * 1e-3;
  std::printf("\n=== Estimated Wave 2 Savings (DeepSeek-V4.1-Flash, Q=3072, 20 layers, 64K prompt) ===\n");
  std::printf("  Per-layer-chunk saved: %+.1f us (fused [wq_a;wkv]: %+.1f, TOA wq_b 4x norm: %+.1f, 2x wo_b 3x serial: +0.0 [reg avoided])\n",
              save_per_layer_chunk_us, save_fused_qkv_us, save_wqb_norm_us);
  std::printf("  Per-64K-prompt saved : %+.2f ms (GPU fusion + shape-aware overlap alone)\n", save_per_64k_ms);
  (void)ov_wob4_h;
  (void)ov_wob4_3k;

  bool all_ok = ov_qkv_3k.bit_exact && ov_wqb_3k.bit_exact && ov_wob3_h.bit_exact && ov_wob3_h.zk_verified &&
                nw_wqa_3k.bit_exact && nw_qkv_3k.bit_exact && nw_wqb_3k.bit_exact && nw_wqb_2k.bit_exact &&
                nw_wqb_16.bit_exact && nw_wob_15.bit_exact && nw_wob_2k.bit_exact && nw_wob_3k.bit_exact &&
                nw_sh_3k.bit_exact && nw_wqa_512.bit_exact &&
                s2_3k.split2_bit_exact && s2_3k.unfused_equiv && s2_3k.zk_verified &&
                s2_512.split2_bit_exact && s2_512.unfused_equiv && s2_512.zk_verified &&
                s4_3k.split4_bit_exact && s4_3k.unfused_equiv && s4_3k.zk_verified &&
                s4_2k.split4_bit_exact && s4_2k.unfused_equiv && s4_2k.zk_verified &&
                s4_16.split4_bit_exact && s4_16.unfused_equiv &&
                s4_512.split4_bit_exact && s4_512.unfused_equiv;
  ws.destroy();
  CUDA_CHECK(cudaFree(d_ka));
  return all_ok ? 0 : 1;
}
