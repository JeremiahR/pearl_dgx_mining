#include "pearl_proof.h"
#include "pearl_v3.h"
#include "pearl_v4.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

#define CK(x)                                                                             \
  do {                                                                                    \
    cudaError_t _e = (x);                                                                 \
    if (_e != cudaSuccess) {                                                              \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                  \
                   cudaGetErrorString(_e));                                               \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

int main() {
  using namespace pearl;
  constexpr int M = 4096, N = 4096, K = 4096;
  constexpr uint32_t CERT_V = 3;

  // Synthetic 76-byte incomplete header with easy target so we hit immediately
  uint8_t header76[76] = {};
  header76[0] = 0x20;
  for (int i = 4; i < 68; ++i) header76[i] = uint8_t(i * 37 + 11);
  uint32_t nbits = 0x1e0fffffu;  // easy enough to hit within 1-2 launches
  std::memcpy(header76 + 72, &nbits, 4);

  uint8_t job_key[32];
  if (pearl_v3_job_key(header76, K, kV3NoiseRank, kV3RowPattern, kV3TileH,
                       kV3ColPattern, kV3TileW, job_key) != 0) {
    std::fprintf(stderr, "pearl_v3_job_key failed\n");
    return 1;
  }

  uint8_t target_le[32], bound_le[32];
  pearl_v4_nbits_to_target(nbits, target_le);
  pearl_v3_compute_bound(target_le, kV3TileH, kV3TileW, K, kV3NoiseRank, bound_le);

  int8_t *d_a, *d_a_noised, *d_b, *d_b_noised;
  uint16_t* d_perm;
  uint32_t *d_job_key, *d_b_seed, *d_a_seed, *d_bound, *d_hash_a, *d_hash_b;
  uint32_t *d_mk_a, *d_mk_b;
  V3HitRecord* d_hit;

  CK(cudaMalloc(&d_a, (size_t)M * K));
  CK(cudaMalloc(&d_a_noised, (size_t)M * K));
  CK(cudaMalloc(&d_b, (size_t)N * K));
  CK(cudaMalloc(&d_b_noised, (size_t)N * K));
  CK(cudaMalloc(&d_perm, (size_t)K * sizeof(uint16_t)));
  CK(cudaMalloc(&d_job_key, 32));
  CK(cudaMalloc(&d_b_seed, 32));
  CK(cudaMalloc(&d_a_seed, 32));
  CK(cudaMalloc(&d_bound, 32));
  CK(cudaMalloc(&d_hash_a, 32));
  CK(cudaMalloc(&d_hash_b, 32));
  CK(cudaMalloc(&d_mk_a, 2 * ((size_t)M * K / 1024 + 1) * 32));
  CK(cudaMalloc(&d_mk_b, 2 * ((size_t)N * K / 1024 + 1) * 32));
  CK(cudaMalloc(&d_hit, sizeof(V3HitRecord)));

  CK(cudaMemcpy(d_job_key, job_key, 32, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_bound, bound_le, 32, cudaMemcpyHostToDevice));

  // Prepare static B using fused fill + Merkle
  launch_v3_fill_i8_merkle(d_b, N, K, 0xB10C4B10C4ull, d_job_key, d_mk_b, d_hash_b, 0);
  CK(cudaDeviceSynchronize());

  uint8_t raw_hash_b[32], b_seed[32];
  CK(cudaMemcpy(raw_hash_b, d_hash_b, 32, cudaMemcpyDeviceToHost));
  pearl_v3_derive_seeds(job_key, nullptr, raw_hash_b, M, N, CERT_V, b_seed, nullptr);
  CK(cudaMemcpy(d_b_seed, b_seed, 32, cudaMemcpyHostToDevice));
  launch_v3_noise_add(d_b, d_b_noised, d_perm, d_b_seed, N, K, false, 0);
  CK(cudaDeviceSynchronize());

  // Test 1: Mine 10 distinct hits across different lanes (g, t) and verify ALL 10 with Rust verify_plain_proof
  // (plus full Plonky2 V3 ZK-STARK prove & verify on the first hit!)
  std::printf("=== Test 1: V3 INT7 SM121 Multi-Lane Verification (10 hits + Plonky2 ZK Prove/Verify) ===\n");
  std::vector<int8_t> h_a((size_t)M * K), h_b((size_t)N * K);
  CK(cudaMemcpy(h_b.data(), d_b, h_b.size(), cudaMemcpyDeviceToHost));
  int verified_hits = 0;
  for (uint64_t iter = 1; iter <= 50 && verified_hits < 10; ++iter) {
    CK(cudaMemset(d_hit, 0, sizeof(V3HitRecord)));
    launch_v3_fill_i8_merkle(d_a, M, K, 0xA00000000ull + iter * 7919ull, d_job_key, d_mk_a, d_hash_a, 0);
    launch_v3_derive_a_seed(d_hash_a, d_b_seed, M, CERT_V, d_a_seed, 0);
    launch_v3_noise_add(d_a, d_a_noised, d_perm, d_a_seed, M, K, true, 0);
    launch_v3_mine_sm121(d_a_noised, d_b_noised, d_a_seed, d_bound, d_hit, M, N, K, 0);
    CK(cudaDeviceSynchronize());
    V3HitRecord hit = {};
    CK(cudaMemcpy(&hit, d_hit, sizeof(V3HitRecord), cudaMemcpyDeviceToHost));
    if (!hit.found) continue;

    CK(cudaMemcpy(h_a.data(), d_a, h_a.size(), cudaMemcpyDeviceToHost));
    uint32_t r_idx[kV3TileH], c_idx[kV3TileW];
    for (uint32_t i = 0; i < kV3TileH; ++i) r_idx[i] = hit.row_base + kV3RowPattern[i];
    for (uint32_t i = 0; i < kV3TileW; ++i) c_idx[i] = hit.col_base + kV3ColPattern[i];

    PearlV3ProofRequest req = {};
    req.header76 = header76;
    req.cert_version = CERT_V;
    req.nbits_override = nbits;
    req.m = M;
    req.n = N;
    req.k = K;
    req.rank = kV3NoiseRank;
    req.a_i8 = h_a.data();
    req.b_i8 = h_b.data();
    req.row_indices = r_idx;
    req.n_rows = kV3TileH;
    req.col_indices = c_idx;
    req.n_cols = kV3TileW;
    req.run_zk_prove_test = (verified_hits == 0) ? 1 : 0;

    char* b64 = nullptr;
    char* err = nullptr;
    int rc = pearl_v3_build_and_verify_proof(&req, &b64, &err);
    if (rc != 0) {
      std::fprintf(stderr, "  [FAIL] hit #%d (row_base=%u g=%u col_base=%u t=%u): %s\n",
                   verified_hits + 1, hit.row_base, hit.row_base % 32, hit.col_base, (hit.col_base % 64) / 2,
                   err ? err : "");
      return 1;
    }
    ++verified_hits;
    std::printf("  [PASS #%2d] iter=%2llu row_base=%4u (g=%u) col_base=%4u (t=%u)%s\n",
                verified_hits, (unsigned long long)iter, hit.row_base, hit.row_base % 32,
                hit.col_base, (hit.col_base % 64) / 2,
                verified_hits == 1 ? " + Plonky2 ZK-STARK!" : "");
    pearl_v4_free_string(b64);
  }
  if (verified_hits < 10) {
    std::fprintf(stderr, "Only got %d/10 hits\n", verified_hits);
    return 1;
  }

  // Test 2: Performance benchmark on GB10!
  std::printf("=== Test 2: V3 INT7 SM121 Benchmark (%dx%dx%d) ===\n", M, N, K);
  uint32_t zero_bound[8] = {};
  CK(cudaMemcpy(d_bound, zero_bound, 32, cudaMemcpyHostToDevice));
  CK(cudaMemset(d_hit, 0, sizeof(V3HitRecord)));

  // Warmup
  for (int i = 0; i < 5; ++i) {
    launch_v3_fill_i8(d_a, M, K, 1000 + i, 0);
    launch_merkle_root_1024(reinterpret_cast<const uint8_t*>(d_a), (size_t)M * K, d_job_key, d_mk_a, d_hash_a, 0);
    launch_v3_derive_a_seed(d_hash_a, d_b_seed, M, CERT_V, d_a_seed, 0);
    launch_v3_noise_add(d_a, d_a_noised, d_perm, d_a_seed, M, K, true, 0);
    launch_v3_mine_sm121(d_a_noised, d_b_noised, d_a_seed, d_bound, d_hit, M, N, K, 0);
  }
  CK(cudaDeviceSynchronize());

  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  constexpr int ITERS = 30;
  double macs = double(M) * double(N) * double(K);

  // GEMM-only
  CK(cudaEventRecord(t0));
  for (int i = 0; i < ITERS; ++i) {
    launch_v3_mine_sm121(d_a_noised, d_b_noised, d_a_seed, d_bound, d_hit, M, N, K, 0);
  }
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms_gemm = 0;
  CK(cudaEventElapsedTime(&ms_gemm, t0, t1));
  double gemm_tmac = (macs * ITERS) / (ms_gemm * 1e-3) / 1e12;

  // Full E2E (unfused baseline)
  CK(cudaEventRecord(t0));
  for (int i = 0; i < ITERS; ++i) {
    launch_v3_fill_i8(d_a, M, K, 2000 + i, 0);
    launch_merkle_root_1024(reinterpret_cast<const uint8_t*>(d_a), (size_t)M * K, d_job_key, d_mk_a, d_hash_a, 0);
    launch_v3_derive_a_seed(d_hash_a, d_b_seed, M, CERT_V, d_a_seed, 0);
    launch_v3_noise_add(d_a, d_a_noised, d_perm, d_a_seed, M, K, true, 0);
    launch_v3_mine_sm121(d_a_noised, d_b_noised, d_a_seed, d_bound, d_hit, M, N, K, 0);
  }
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms_e2e_unfused = 0;
  CK(cudaEventElapsedTime(&ms_e2e_unfused, t0, t1));
  double e2e_unfused_tmac = (macs * ITERS) / (ms_e2e_unfused * 1e-3) / 1e12;

  // Full E2E (fused fill+merkle + 16-row noise_add + unrolled GEMM+lottery)
  CK(cudaEventRecord(t0));
  for (int i = 0; i < ITERS; ++i) {
    launch_v3_fill_i8_merkle(d_a, M, K, 3000 + i, d_job_key, d_mk_a, d_hash_a, 0);
    launch_v3_derive_a_seed(d_hash_a, d_b_seed, M, CERT_V, d_a_seed, 0);
    launch_v3_noise_add(d_a, d_a_noised, d_perm, d_a_seed, M, K, true, 0);
    launch_v3_mine_sm121(d_a_noised, d_b_noised, d_a_seed, d_bound, d_hit, M, N, K, 0);
  }
  CK(cudaEventRecord(t1));
  CK(cudaEventSynchronize(t1));
  float ms_e2e = 0;
  CK(cudaEventElapsedTime(&ms_e2e, t0, t1));
  double e2e_tmac = (macs * ITERS) / (ms_e2e * 1e-3) / 1e12;

  std::printf("  GEMM+Lottery:   %.3f ms/iter -> %.2f T-MAC/s (%.2f TOP/s)\n",
              ms_gemm / ITERS, gemm_tmac, gemm_tmac * 2.0);
  std::printf("  E2E (unfused):  %.3f ms/iter -> %.2f T-MAC/s (%.2f TOP/s) [4x Sparks = %.1f T-MAC/s]\n",
              ms_e2e_unfused / ITERS, e2e_unfused_tmac, e2e_unfused_tmac * 2.0, e2e_unfused_tmac * 4.0);
  std::printf("  E2E (fused):    %.3f ms/iter -> %.2f T-MAC/s (%.2f TOP/s) [4x Sparks = %.1f T-MAC/s]\n",
              ms_e2e / ITERS, e2e_tmac, e2e_tmac * 2.0, e2e_tmac * 4.0);
  return 0;
}
