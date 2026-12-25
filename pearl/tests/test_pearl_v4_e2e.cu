#include "pearl_proof.h"
#include "pearl_v4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(x)                                                                          \
  do {                                                                                         \
    cudaError_t e = (x);                                                                       \
    if (e != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e));    \
      exit(1);                                                                                 \
    }                                                                                          \
  } while (0)

// SHA256d for synthetic parent -> proposed header prev_block linking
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
    w[i] = (uint32_t(block[4*i]) << 24) | (uint32_t(block[4*i+1]) << 16) |
           (uint32_t(block[4*i+2]) << 8) | uint32_t(block[4*i+3]);
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = rr(w[i-15], 7) ^ rr(w[i-15], 18) ^ (w[i-15] >> 3);
    uint32_t s1 = rr(w[i-2], 17) ^ rr(w[i-2], 19) ^ (w[i-2] >> 10);
    w[i] = w[i-16] + s0 + w[i-7] + s1;
  }
  uint32_t a=state[0], b=state[1], c=state[2], d=state[3], e=state[4], f=state[5], g=state[6], h=state[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t S1 = rr(e, 6) ^ rr(e, 11) ^ rr(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + K[i] + w[i];
    uint32_t S0 = rr(a, 2) ^ rr(a, 13) ^ rr(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
  state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
}

static void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
  uint32_t st[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  uint8_t buf[64];
  size_t i = 0;
  for (; i + 64 <= len; i += 64) sha256_transform(st, data + i);
  size_t rem = len - i;
  memset(buf, 0, 64);
  memcpy(buf, data + i, rem);
  buf[rem] = 0x80;
  if (rem >= 56) {
    sha256_transform(st, buf);
    memset(buf, 0, 64);
  }
  uint64_t bits = (uint64_t)len * 8ull;
  for (int b = 0; b < 8; ++b) buf[63 - b] = uint8_t((bits >> (8 * b)) & 0xFFu);
  sha256_transform(st, buf);
  for (int j = 0; j < 8; ++j) {
    out[4*j+0] = uint8_t((st[j] >> 24) & 0xFFu);
    out[4*j+1] = uint8_t((st[j] >> 16) & 0xFFu);
    out[4*j+2] = uint8_t((st[j] >> 8) & 0xFFu);
    out[4*j+3] = uint8_t(st[j] & 0xFFu);
  }
}

static void make_linked_headers(uint32_t nbits, uint8_t parent108[108], uint8_t proposed76[76]) {
  memset(parent108, 0, 108);
  parent108[0] = 1;  // version = 1
  parent108[72] = nbits & 0xFF;
  parent108[73] = (nbits >> 8) & 0xFF;
  parent108[74] = (nbits >> 16) & 0xFF;
  parent108[75] = (nbits >> 24) & 0xFF;
  // sha256d(parent108) -> serialized wire prev_block is raw sha256d bytes (unreversed!)
  uint8_t h1[32], h2[32];
  sha256(parent108, 108, h1);
  sha256(h1, 32, h2);

  memset(proposed76, 0, 76);
  proposed76[0] = 1;
  memcpy(proposed76 + 4, h2, 32);  // wire order = sha256d(parent)
  proposed76[72] = nbits & 0xFF;
  proposed76[73] = (nbits >> 8) & 0xFF;
  proposed76[74] = (nbits >> 16) & 0xFF;
  proposed76[75] = (nbits >> 24) & 0xFF;
}

static void print_hex(const char* label, const uint8_t* p, int n) {
  printf("%s: ", label);
  for (int i = 0; i < n; ++i) printf("%02x", p[i]);
  printf("\n");
}

static void test_merkle_gpu_vs_rust() {
  printf("\n=== Test 1: GPU Merkle Tree vs Rust pearl-blake3 ===\n");
  uint8_t key[32];
  for (int i = 0; i < 32; ++i) key[i] = uint8_t(i * 7 + 3);
  uint32_t* d_key;
  CUDA_CHECK(cudaMalloc(&d_key, 32));
  CUDA_CHECK(cudaMemcpy(d_key, key, 32, cudaMemcpyHostToDevice));

  const size_t sizes[] = {1024, 2048, 3072, 13312, 65536, 1024 * 1024, 4096 * 4096};
  for (size_t sz : sizes) {
    std::vector<uint8_t> hdata(sz);
    for (size_t i = 0; i < sz; ++i) hdata[i] = uint8_t((i * 131 + 17) & 0xFF);
    uint8_t rust_root[32] = {};
    int rc = pearl_v4_merkle_root(hdata.data(), sz, key, 1024, rust_root);
    if (rc != 0) {
      fprintf(stderr, "pearl_v4_merkle_root failed rc=%d\n", rc);
      exit(1);
    }

    uint8_t* d_data;
    size_t nleaves = (sz + 1023) / 1024;
    uint32_t *d_scratch, *d_root;
    CUDA_CHECK(cudaMalloc(&d_data, sz));
    CUDA_CHECK(cudaMalloc(&d_scratch, 2 * nleaves * 32));
    CUDA_CHECK(cudaMalloc(&d_root, 32));
    CUDA_CHECK(cudaMemcpy(d_data, hdata.data(), sz, cudaMemcpyHostToDevice));
    pearl::launch_merkle_root_1024(d_data, sz, d_key, d_scratch, d_root, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint8_t gpu_root[32] = {};
    CUDA_CHECK(cudaMemcpy(gpu_root, d_root, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_root));

    if (memcmp(rust_root, gpu_root, 32) != 0) {
      fprintf(stderr, "MISMATCH at size=%zu!\n", sz);
      print_hex("  rust", rust_root, 32);
      print_hex("  gpu ", gpu_root, 32);
      exit(1);
    }
    printf("  [PASS] size=%8zu bytes (%5zu leaves) exact match\n", sz, nleaves);
  }
  CUDA_CHECK(cudaFree(d_key));
}

static void test_idle_mine_and_verify_zk(bool run_zk) {
  printf("\n=== Test 2 & 3: End-to-End GPU Idle Mine -> Rust verify_plain_proof%s ===\n",
         run_zk ? " + FULL ZK-STARK PROVE/VERIFY" : "");
  const int M = 256, N = 256, K = 1024;
  // Easy difficulty so a 256x256x1024 GEMM (128 lottery tiles of 4x128) finds a winner on the first try!
  // target = nbits_to_difficulty(0x1f0fffff) -> bound = target * 4 * 128 * 1024 -> ~100% win rate per tile
  const uint32_t nbits = 0x1e0fffff;  // ~1 in 4 tickets win -> guaranteed hit in 128 tiles!
  uint8_t parent108[108], proposed76[76];
  make_linked_headers(nbits, parent108, proposed76);

  uint8_t key_a[32], key_b[32], target32[32], bound32[32];
  pearl_v4_key_a(proposed76, key_a);
  pearl_v4_key_b(parent108, key_b);
  pearl_v4_nbits_to_target(nbits, target32);
  pearl_v4_compute_bound(target32, 4, 128, K, bound32);

  // Allocate device buffers
  int8_t *d_a_codes, *d_b_codes, *d_snap_a_codes;
  uint16_t *d_a_scales, *d_b_scales;
  float *d_a_ssq, *d_a_amax, *d_b_ssq, *d_b_amax;
  uint8_t *d_a_prime, *d_b_prime, *d_f_a, *d_f_b;
  uint32_t *d_key_a, *d_key_b, *d_seed_b, *d_nk_b, *d_hb, *d_bound;
  uint32_t *d_root_ac, *d_root_as, *d_root_bc, *d_root_bs, *d_scratch;
  pearl::DeviceAKeys* d_a_keys;
  pearl::HitRecord* d_hit;

  size_t a_bytes = (size_t)M * K;
  size_t b_bytes = (size_t)N * K;
  size_t as_cnt = (size_t)M * (K / 8);
  size_t bs_cnt = (size_t)N * (K / 8);
  size_t max_leaves = (std::max(a_bytes, b_bytes) + 1023) / 1024;

  CUDA_CHECK(cudaMalloc(&d_a_codes, a_bytes));
  CUDA_CHECK(cudaMalloc(&d_snap_a_codes, a_bytes));
  CUDA_CHECK(cudaMalloc(&d_b_codes, b_bytes));
  CUDA_CHECK(cudaMalloc(&d_a_scales, as_cnt * 2));
  CUDA_CHECK(cudaMalloc(&d_b_scales, bs_cnt * 2));
  CUDA_CHECK(cudaMalloc(&d_a_ssq, M * 4));
  CUDA_CHECK(cudaMalloc(&d_a_amax, M * 4));
  CUDA_CHECK(cudaMalloc(&d_b_ssq, N * 4));
  CUDA_CHECK(cudaMalloc(&d_b_amax, N * 4));
  CUDA_CHECK(cudaMalloc(&d_a_prime, a_bytes));
  CUDA_CHECK(cudaMalloc(&d_b_prime, b_bytes));
  CUDA_CHECK(cudaMalloc(&d_f_a, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_f_b, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_key_a, 32));
  CUDA_CHECK(cudaMalloc(&d_key_b, 32));
  CUDA_CHECK(cudaMalloc(&d_seed_b, 32));
  CUDA_CHECK(cudaMalloc(&d_nk_b, 32));
  CUDA_CHECK(cudaMalloc(&d_hb, 32));
  CUDA_CHECK(cudaMalloc(&d_bound, 32));
  CUDA_CHECK(cudaMalloc(&d_root_ac, 32));
  CUDA_CHECK(cudaMalloc(&d_root_as, 32));
  CUDA_CHECK(cudaMalloc(&d_root_bc, 32));
  CUDA_CHECK(cudaMalloc(&d_root_bs, 32));
  CUDA_CHECK(cudaMalloc(&d_scratch, 2 * max_leaves * 32));
  CUDA_CHECK(cudaMalloc(&d_a_keys, sizeof(pearl::DeviceAKeys)));
  CUDA_CHECK(cudaMallocHost(&d_hit, sizeof(pearl::HitRecord)));
  memset(d_hit, 0, sizeof(pearl::HitRecord));

  CUDA_CHECK(cudaMemcpy(d_key_a, key_a, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_key_b, key_b, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bound, bound32, 32, cudaMemcpyHostToDevice));

  // Prepare B once
  pearl::launch_fill_idle_a(d_b_codes, d_b_ssq, d_b_amax, N, K, 0xB0B012345678ULL, 0);
  pearl::launch_fill_unit_scales(d_b_scales, bs_cnt, 0);
  pearl::launch_merkle_root_1024(d_b_codes, b_bytes, d_key_b, d_scratch, d_root_bc, 0);
  pearl::launch_merkle_root_1024(d_b_scales, bs_cnt * 2, d_key_b, d_scratch, d_root_bs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  uint8_t h_root_bc[32], h_root_bs[32], hb[32], seed_b[32], nk_b[32];
  CUDA_CHECK(cudaMemcpy(h_root_bc, d_root_bc, 32, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_root_bs, d_root_bs, 32, cudaMemcpyDeviceToHost));
  pearl_v4_operand_digest(h_root_bc, h_root_bs, key_b, hb);
  pearl_v4_seed_b(hb, key_b, K, 32, N, pearl::kHashId1024, 128, seed_b, nk_b);
  CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_seed_b, seed_b, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nk_b, nk_b, 32, cudaMemcpyHostToDevice));

  pearl::launch_generate_noise_lines(d_nk_b, 0, 1, d_f_a, K, 0);  // F_A (side=0, factor=1)
  pearl::launch_generate_noise_lines(d_nk_b, 1, 1, d_f_b, K, 0);  // F_B (side=1, factor=1)
  pearl::launch_noisy_quant(d_b_codes, d_b_scales, d_b_ssq, d_b_amax, d_nk_b, 1, d_f_b, nullptr,
                            d_b_prime, nullptr, nullptr, nullptr, N, K, 0);

  // Constant A unit scales + root_as (computed once per key_a!)
  pearl::launch_fill_unit_scales(d_a_scales, as_cnt, 0);
  pearl::launch_merkle_root_1024(d_a_scales, as_cnt * 2, d_key_a, d_scratch, d_root_as, 0);

  // Run one mining iteration on A
  pearl::launch_fill_idle_a(d_a_codes, d_a_ssq, d_a_amax, M, K, 0xA0A098765432ULL, 0);
  pearl::launch_merkle_root_1024(d_a_codes, a_bytes, d_key_a, d_scratch, d_root_ac, 0);
  pearl::launch_finalize_a_keys(d_root_ac, d_root_as, d_key_a, d_seed_b, M, pearl::kHashId1024, 4, d_a_keys, 0);
  pearl::launch_noisy_quant(d_a_codes, d_a_scales, d_a_ssq, d_a_amax, d_a_keys->noise_key_a, 0, d_f_a, nullptr,
                            d_a_prime, nullptr, nullptr, nullptr, M, K, 0);
  pearl::launch_mine_gemm_sm121(d_a_prime, d_b_prime, M, N, K, d_a_keys, d_hb, d_bound,
                                1, 0xFFFFFFFFu, d_hit, d_snap_a_codes, d_a_codes, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Cross-check GPU DeviceAKeys vs Rust!
  pearl::DeviceAKeys h_ak;
  uint8_t h_root_ac[32], h_root_as[32], rust_ha[32], rust_sa[32], rust_nka[32], rust_jpk[32];
  CUDA_CHECK(cudaMemcpy(&h_ak, d_a_keys, sizeof(h_ak), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_root_ac, d_root_ac, 32, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_root_as, d_root_as, 32, cudaMemcpyDeviceToHost));
  pearl_v4_operand_digest(h_root_ac, h_root_as, key_a, rust_ha);
  pearl_v4_seed_a(rust_ha, seed_b, key_a, M, pearl::kHashId1024, 4, rust_sa, rust_nka, rust_jpk);
  if (memcmp(h_ak.ha, rust_ha, 32) != 0 || memcmp(h_ak.seed_a, rust_sa, 32) != 0 ||
      memcmp(h_ak.noise_key_a, rust_nka, 32) != 0 || memcmp(h_ak.jackpot_key, rust_jpk, 32) != 0) {
    fprintf(stderr, "DeviceAKeys MISMATCH vs Rust!\n");
    print_hex("gpu_ha ", (uint8_t*)h_ak.ha, 32);
    print_hex("rst_ha ", rust_ha, 32);
    print_hex("gpu_sa ", (uint8_t*)h_ak.seed_a, 32);
    print_hex("rst_sa ", rust_sa, 32);
    print_hex("gpu_nka", (uint8_t*)h_ak.noise_key_a, 32);
    print_hex("rst_nka", rust_nka, 32);
    print_hex("gpu_jpk", (uint8_t*)h_ak.jackpot_key, 32);
    print_hex("rst_jpk", rust_jpk, 32);
    exit(1);
  }
  printf("  [PASS] GPU DeviceAKeys (HA, seed_A, noise_key_A, jackpot_key) match Rust bit-for-bit!\n");

  if (!d_hit->found) {
    fprintf(stderr, "Expected a hit at easy nbits=0x%08x, got none!\n", nbits);
    exit(1);
  }
  printf("  [HIT] GPU found winning tile: row=%u col=%u (m=%u n=%u k=%u)\n",
         d_hit->tile_row, d_hit->tile_col, d_hit->m, d_hit->n, d_hit->k);
  print_hex("  jackpot", (uint8_t*)d_hit->jackpot, 32);

  std::vector<int8_t> h_ac(a_bytes), h_bc(b_bytes);
  std::vector<uint16_t> h_as(as_cnt), h_bs(bs_cnt);
  CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_a_codes, a_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_as.data(), d_a_scales, as_cnt * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bc.data(), d_b_codes, b_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bs.data(), d_b_scales, bs_cnt * 2, cudaMemcpyDeviceToHost));

  PearlV4ProofRequest req{};
  req.proposed_header76 = proposed76;
  req.ancestor_headers = parent108;
  req.num_ancestors = 1;
  req.ancestor_index = 0;
  req.nbits_override = 0;
  req.m = M;
  req.n = N;
  req.k = K;
  req.r = 32;
  req.hash_id_a = pearl::kHashId1024;
  req.hash_id_b = pearl::kHashId1024;
  req.tile_rows = 4;
  req.tile_cols = 128;
  req.tile_row_idx = d_hit->tile_row;
  req.tile_col_idx = d_hit->tile_col;
  req.a_codes = h_ac.data();
  req.a_scales = h_as.data();
  req.b_codes = h_bc.data();
  req.b_scales = h_bs.data();
  req.run_zk_prove_test = run_zk ? 1 : 0;

  char *b64 = nullptr, *err = nullptr;
  int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
  if (rc != 0) {
    fprintf(stderr, "  [FAIL] pearl_v4_build_and_verify_proof rc=%d: %s\n", rc, err ? err : "(null)");
    if (err) pearl_v4_free_string(err);
    exit(1);
  }
  printf("  [PASS] Rust zk-pow verify_plain_proof%s SUCCEEDED! (PlainProofV4 base64 len=%zu)\n",
         run_zk ? " + FULL ZK-STARK PROVE/VERIFY" : "", strlen(b64));
  pearl_v4_free_string(b64);

  CUDA_CHECK(cudaFree(d_a_codes)); CUDA_CHECK(cudaFree(d_snap_a_codes)); CUDA_CHECK(cudaFree(d_b_codes));
  CUDA_CHECK(cudaFree(d_a_scales)); CUDA_CHECK(cudaFree(d_b_scales));
  CUDA_CHECK(cudaFree(d_a_ssq)); CUDA_CHECK(cudaFree(d_a_amax));
  CUDA_CHECK(cudaFree(d_b_ssq)); CUDA_CHECK(cudaFree(d_b_amax));
  CUDA_CHECK(cudaFree(d_a_prime)); CUDA_CHECK(cudaFree(d_b_prime));
  CUDA_CHECK(cudaFree(d_f_a)); CUDA_CHECK(cudaFree(d_f_b));
  CUDA_CHECK(cudaFree(d_key_a)); CUDA_CHECK(cudaFree(d_key_b));
  CUDA_CHECK(cudaFree(d_seed_b)); CUDA_CHECK(cudaFree(d_nk_b));
  CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bound));
  CUDA_CHECK(cudaFree(d_root_ac)); CUDA_CHECK(cudaFree(d_root_as));
  CUDA_CHECK(cudaFree(d_root_bc)); CUDA_CHECK(cudaFree(d_root_bs));
  CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_a_keys));
  CUDA_CHECK(cudaFreeHost(d_hit));
}

static void test_infer_peel_and_verify() {
  printf("\n=== Test 4: Inference-Fused NoisyGEMM (Peel Accuracy + Consensus Proof) ===\n");
  const int M = 256, N = 256, K = 1024;
  const uint32_t nbits = 0x1e0fffff;
  uint8_t parent108[108], proposed76[76];
  make_linked_headers(nbits, parent108, proposed76);
  uint8_t key_a[32], key_b[32], target32[32], bound32[32];
  pearl_v4_key_a(proposed76, key_a);
  pearl_v4_key_b(parent108, key_b);
  pearl_v4_nbits_to_target(nbits, target32);
  pearl_v4_compute_bound(target32, 4, 128, K, bound32);

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::vector<__nv_bfloat16> hA(M * K), hB(N * K), hD(M * N);
  for (auto& x : hA) x = __float2bfloat16(dist(rng));
  for (auto& x : hB) x = __float2bfloat16(dist(rng));

  // Reference FP32 matmul (first 32 rows x 32 cols for fast check)
  double ref_norm2 = 0.0;
  std::vector<float> ref(32 * 32);
  for (int i = 0; i < 32; ++i) {
    for (int j = 0; j < 32; ++j) {
      float acc = 0.0f;
      for (int kk = 0; kk < K; ++kk)
        acc += __bfloat162float(hA[i * K + kk]) * __bfloat162float(hB[j * K + kk]);
      ref[i * 32 + j] = acc;
      ref_norm2 += double(acc) * double(acc);
    }
  }

  __nv_bfloat16 *dA_bf16, *dB_bf16, *dD_out, *dA_peel, *dB_peel;
  int8_t *d_ac, *d_bc, *d_snap_ac;
  uint16_t *d_as, *d_bs, *d_snap_as;
  float *d_assq, *d_aamax, *d_bssq, *d_bamax, *d_ia, *d_ib;
  uint8_t *d_ap, *d_bp, *d_fa, *d_fb;
  uint32_t *d_ka, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rac, *d_ras, *d_rbc, *d_rbs, *d_scr;
  pearl::DeviceAKeys* d_ak;
  pearl::HitRecord* d_hit;

  size_t ab = (size_t)M * K, bb = (size_t)N * K;
  size_t asc = (size_t)M * (K / 8), bsc = (size_t)N * (K / 8);
  size_t ml = (std::max(ab, bb) + 1023) / 1024;
  CUDA_CHECK(cudaMalloc(&dA_bf16, ab * 2)); CUDA_CHECK(cudaMalloc(&dB_bf16, bb * 2));
  CUDA_CHECK(cudaMalloc(&dD_out, (size_t)M * N * 2));
  CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2)); CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
  CUDA_CHECK(cudaMalloc(&d_ac, ab)); CUDA_CHECK(cudaMalloc(&d_bc, bb)); CUDA_CHECK(cudaMalloc(&d_snap_ac, ab));
  CUDA_CHECK(cudaMalloc(&d_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2)); CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2));
  CUDA_CHECK(cudaMalloc(&d_assq, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax, M * 4));
  CUDA_CHECK(cudaMalloc(&d_bssq, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
  CUDA_CHECK(cudaMalloc(&d_ia, M * 4)); CUDA_CHECK(cudaMalloc(&d_ib, N * 4));
  CUDA_CHECK(cudaMalloc(&d_ap, ab)); CUDA_CHECK(cudaMalloc(&d_bp, bb));
  CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_ka, 32)); CUDA_CHECK(cudaMalloc(&d_kb, 32));
  CUDA_CHECK(cudaMalloc(&d_sb, 32)); CUDA_CHECK(cudaMalloc(&d_nkb, 32));
  CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMalloc(&d_rac, 32)); CUDA_CHECK(cudaMalloc(&d_ras, 32));
  CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
  CUDA_CHECK(cudaMalloc(&d_scr, 2 * ml * 32));
  CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
  CUDA_CHECK(cudaMallocHost(&d_hit, sizeof(pearl::HitRecord)));
  memset(d_hit, 0, sizeof(pearl::HitRecord));

  CUDA_CHECK(cudaMemcpy(dA_bf16, hA.data(), ab * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB_bf16, hB.data(), bb * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ka, key_a, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kb, key_b, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

  // B prequant + commit + noisy_quant with peel
  pearl::launch_prequant_bf16(dB_bf16, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
  pearl::launch_merkle_root_1024(d_bc, bb, d_kb, d_scr, d_rbc, 0);
  pearl::launch_merkle_root_1024(d_bs, bsc * 2, d_kb, d_scr, d_rbs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
  CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
  pearl_v4_operand_digest(h_rbc, h_rbs, key_b, hb);
  pearl_v4_seed_b(hb, key_b, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
  CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
  pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
  pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0);
  pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                            d_bp, nullptr, d_ib, dB_peel, N, K, 0);

  // A prequant + commit + noisy_quant with peel + infer_gemm
  pearl::launch_prequant_bf16(dA_bf16, d_ac, d_as, d_assq, d_aamax, M, K, 0);
  pearl::launch_merkle_root_1024(d_ac, ab, d_ka, d_scr, d_rac, 0);
  pearl::launch_merkle_root_1024(d_as, asc * 2, d_ka, d_scr, d_ras, 0);
  pearl::launch_finalize_a_keys(d_rac, d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak, 0);
  pearl::launch_noisy_quant(d_ac, d_as, d_assq, d_aamax, d_ak->noise_key_a, 0, d_fa, d_fb,
                            d_ap, nullptr, d_ia, dA_peel, M, K, 0);
  pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                 M, N, K, d_ak, d_hb, d_bnd, 1, 0, d_hit,
                                 d_snap_ac, d_ac, d_snap_as, d_as, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaMemcpy(hD.data(), dD_out, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
  double err2 = 0.0;
  for (int i = 0; i < 32; ++i) {
    for (int j = 0; j < 32; ++j) {
      double diff = double(__bfloat162float(hD[i * N + j])) - double(ref[i * 32 + j]);
      err2 += diff * diff;
    }
  }
  double rel = sqrt(err2 / ref_norm2);
  printf("  [INFO] Inference peeled NoisyGEMM rel L2 error vs FP32 ref = %.4f (expected ~0.04-0.06 for FP8+noise)\n", rel);
  if (rel > 0.12) {
    fprintf(stderr, "  [FAIL] Peel error too high (%.4f)!\n", rel);
    exit(1);
  }
  if (!d_hit->found) {
    fprintf(stderr, "  [FAIL] Expected inference lottery hit at easy target!\n");
    exit(1);
  }
  std::vector<int8_t> h_ac(ab), h_bc(bb);
  std::vector<uint16_t> h_as(asc), h_bs(bsc);
  CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_ac, ab, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_as.data(), d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));

  PearlV4ProofRequest req{};
  req.proposed_header76 = proposed76;
  req.ancestor_headers = parent108;
  req.num_ancestors = 1;
  req.ancestor_index = 0;
  req.m = M; req.n = N; req.k = K; req.r = 32;
  req.hash_id_a = pearl::kHashId1024; req.hash_id_b = pearl::kHashId1024;
  req.tile_rows = 4; req.tile_cols = 128;
  req.tile_row_idx = d_hit->tile_row; req.tile_col_idx = d_hit->tile_col;
  req.a_codes = h_ac.data(); req.a_scales = h_as.data();
  req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
  char *b64 = nullptr, *err = nullptr;
  int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
  if (rc != 0) {
    fprintf(stderr, "  [FAIL] Inference proof verify failed: %s\n", err ? err : "(null)");
    exit(1);
  }
  printf("  [PASS] Inference-fused NoisyGEMM output accurate AND proof verified by zk-pow!\n");
  pearl_v4_free_string(b64);

  CUDA_CHECK(cudaFree(dA_bf16)); CUDA_CHECK(cudaFree(dB_bf16)); CUDA_CHECK(cudaFree(dD_out));
  CUDA_CHECK(cudaFree(dA_peel)); CUDA_CHECK(cudaFree(dB_peel));
  CUDA_CHECK(cudaFree(d_ac)); CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_snap_ac));
  CUDA_CHECK(cudaFree(d_as)); CUDA_CHECK(cudaFree(d_bs)); CUDA_CHECK(cudaFree(d_snap_as));
  CUDA_CHECK(cudaFree(d_assq)); CUDA_CHECK(cudaFree(d_aamax));
  CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax));
  CUDA_CHECK(cudaFree(d_ia)); CUDA_CHECK(cudaFree(d_ib));
  CUDA_CHECK(cudaFree(d_ap)); CUDA_CHECK(cudaFree(d_bp));
  CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb));
  CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_kb));
  CUDA_CHECK(cudaFree(d_sb)); CUDA_CHECK(cudaFree(d_nkb));
  CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_rac)); CUDA_CHECK(cudaFree(d_ras));
  CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs));
  CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_ak));
  CUDA_CHECK(cudaFreeHost(d_hit));
}

static uint8_t f32_to_e4m3_host(float x) {
  if (!std::isfinite(x) || x == 0.0f) return 0;
  uint8_t sign = (x < 0.0f) ? 0x80u : 0u;
  float ax = std::fabs(x);
  if (ax > 448.0f) ax = 448.0f;
  int exp = 0;
  float frac = std::frexp(ax, &exp);  // ax = frac * 2^exp, frac in [0.5, 1)
  int e_unbiased = exp - 1;
  int e_biased = e_unbiased + 7;
  if (e_biased <= 0) {
    int mant = int(std::nearbyint(ax / std::ldexp(1.0f, -9)));
    mant = std::max(0, std::min(7, mant));
    return sign | uint8_t(mant);
  }
  int mant = int(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
  if (mant >= 8) { mant = 0; ++e_biased; }
  if (e_biased >= 15) { e_biased = 15; mant = std::min(mant, 6); }
  return sign | uint8_t((e_biased << 3) | (mant & 7));
}

static float e4m3_to_f32_host(uint8_t b) {
  float s = (b & 0x80u) ? -1.0f : 1.0f;
  int e = (b >> 3) & 0xF;
  int m = b & 0x7;
  if (e == 0) return s * std::ldexp(float(m), -9);
  if (e == 15 && m == 7) return 0.0f;
  return s * std::ldexp(1.0f + float(m) / 8.0f, e - 7);
}

static void test_infer_wqb_row_fp8_and_bench() {
  printf("\n=== Test 4b: wq_b (8192x1280) Row-FP8 Activation + BM=64 & BM=128 (incl. M%%8==4) Accuracy/Proof/Bench ===\n");
  const int N = 8192, K = 1280;
  // Explicitly include M=44 and M=124 (M % 8 == 4) to regression-test half-warp __shfl_sync safety!
  const int test_ms[4] = {44, 64, 124, 256};
  const uint32_t nbits = 0x1e0fffff;
  uint8_t parent108[108], proposed76[76];
  make_linked_headers(nbits, parent108, proposed76);
  uint8_t key_a[32], key_b[32], target32[32], bound32[32];
  pearl_v4_key_a(proposed76, key_a);
  pearl_v4_key_b(parent108, key_b);
  pearl_v4_nbits_to_target(nbits, target32);
  pearl_v4_compute_bound(target32, 4, 128, K, bound32);

  std::mt19937 rng(123);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  std::vector<__nv_bfloat16> hB((size_t)N * K);
  for (auto& x : hB) x = __float2bfloat16(dist(rng));

  __nv_bfloat16 *dB_bf16, *dB_peel;
  int8_t *d_bc;
  uint16_t *d_bs;
  float *d_bssq, *d_bamax, *d_ib;
  uint8_t *d_bp, *d_fa, *d_fb;
  uint32_t *d_ka, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rbc, *d_rbs, *d_scr;
  size_t bb = (size_t)N * K, bsc = (size_t)N * (K / 8);
  size_t ml = (bb + 1023) / 1024;
  size_t mls = (bsc * 2 + 1023) / 1024;
  CUDA_CHECK(cudaMalloc(&dB_bf16, bb * 2));
  CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
  CUDA_CHECK(cudaMalloc(&d_bc, bb));
  CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2));
  CUDA_CHECK(cudaMalloc(&d_bssq, N * 4));
  CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
  CUDA_CHECK(cudaMalloc(&d_ib, N * 4));
  CUDA_CHECK(cudaMalloc(&d_bp, bb));
  CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_ka, 32)); CUDA_CHECK(cudaMalloc(&d_kb, 32));
  CUDA_CHECK(cudaMalloc(&d_sb, 32)); CUDA_CHECK(cudaMalloc(&d_nkb, 32));
  CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
  CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
  CUDA_CHECK(cudaMemcpy(dB_bf16, hB.data(), bb * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ka, key_a, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kb, key_b, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

  pearl::launch_prequant_bf16(dB_bf16, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
  pearl::launch_merkle_root_1024(d_bc, bb, d_kb, d_scr, d_rbc, 0);
  pearl::launch_merkle_root_1024(d_bs, bsc * 2, d_kb, d_scr, d_rbs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
  CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
  pearl_v4_operand_digest(h_rbc, h_rbs, key_b, hb);
  pearl_v4_seed_b(hb, key_b, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
  CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
  pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
  pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0);
  pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                            d_bp, nullptr, d_ib, dB_peel, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<int8_t> h_bc(bb);
  std::vector<uint16_t> h_bs(bsc);
  CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));

  for (int M : test_ms) {
    size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8);
    std::vector<uint8_t> hA_fp8(ab), hA_sc((size_t)M * (K / 32));
    std::vector<float> hA_f32(ab);
    for (int i = 0; i < M; ++i) {
      for (int g = 0; g < K / 32; ++g) {
        float vals[32], amax = 0.0f;
        for (int t = 0; t < 32; ++t) {
          vals[t] = dist(rng);
          amax = std::max(amax, std::fabs(vals[t]));
        }
        int e = (amax > 0.0f) ? int(std::ceil(std::log2(amax / 448.0f))) : -126;
        e = std::max(-126, std::min(127, e));
        uint8_t ue = uint8_t(e + 127);
        float sc = std::ldexp(1.0f, e);
        hA_sc[i * (K / 32) + g] = ue;
        for (int t = 0; t < 32; ++t) {
          uint8_t q = f32_to_e4m3_host(vals[t] / sc);
          hA_fp8[i * K + g * 32 + t] = q;
          hA_f32[i * K + g * 32 + t] = e4m3_to_f32_host(q) * sc;
        }
      }
    }

    double ref_norm2 = 0.0;
    std::vector<float> ref(32 * 32);
    for (int i = 0; i < 32; ++i) {
      for (int j = 0; j < 32; ++j) {
        float acc = 0.0f;
        for (int kk = 0; kk < K; ++kk) acc += hA_f32[i * K + kk] * __bfloat162float(hB[j * K + kk]);
        ref[i * 32 + j] = acc;
        ref_norm2 += double(acc) * double(acc);
      }
    }

    uint8_t *dA_fp8, *dA_sc, *d_ap;
    int8_t *d_ac, *d_snap_ac;
    uint16_t *d_as, *d_snap_as;
    float *d_assq, *d_aamax, *d_ia;
    __nv_bfloat16 *dA_peel, *dD_out;
    uint32_t *d_rac, *d_ras;
    pearl::DeviceAKeys* d_ak;
    pearl::HitRecord* d_hit;
    CUDA_CHECK(cudaMalloc(&dA_fp8, ab));
    CUDA_CHECK(cudaMalloc(&dA_sc, (size_t)M * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_ap, ab));
    CUDA_CHECK(cudaMalloc(&d_ac, ab)); CUDA_CHECK(cudaMalloc(&d_snap_ac, ab));
    CUDA_CHECK(cudaMalloc(&d_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_assq, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax, M * 4));
    CUDA_CHECK(cudaMalloc(&d_ia, M * 4));
    CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2));
    CUDA_CHECK(cudaMalloc(&dD_out, (size_t)M * N * 2));
    CUDA_CHECK(cudaMalloc(&d_rac, 32)); CUDA_CHECK(cudaMalloc(&d_ras, 32));
    CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
    CUDA_CHECK(cudaMallocHost(&d_hit, sizeof(pearl::HitRecord)));
    memset(d_hit, 0, sizeof(pearl::HitRecord));
    CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), (size_t)M * (K / 32), cudaMemcpyHostToDevice));

    pearl::launch_prequant_row_fp8(dA_fp8, dA_sc, d_ac, d_as, d_assq, d_aamax, M, K, 0);
    pearl::launch_merkle_roots_pair_1024(d_ac, ab, d_as, asc * 2, d_ka, d_scr, d_rac, d_ras, 0);
    pearl::launch_finalize_a_keys(d_rac, d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak, 0);
    pearl::launch_noisy_quant(d_ac, d_as, d_assq, d_aamax, d_ak->noise_key_a, 0, d_fa, d_fb,
                              d_ap, nullptr, d_ia, dA_peel, M, K, 0);
    pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                   M, N, K, d_ak, d_hb, d_bnd, 1, 77, d_hit,
                                   d_snap_ac, d_ac, d_snap_as, d_as, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> hD((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(hD.data(), dD_out, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
    double err2 = 0.0;
    for (int i = 0; i < 32; ++i) {
      for (int j = 0; j < 32; ++j) {
        double diff = double(__bfloat162float(hD[(size_t)i * N + j])) - double(ref[i * 32 + j]);
        err2 += diff * diff;
      }
    }
    double rel = sqrt(err2 / ref_norm2);
    if (rel > 0.12 || !d_hit->found) {
      fprintf(stderr, "  [FAIL] wq_b M=%d rel=%.4f found=%u\n", M, rel, d_hit->found);
      exit(1);
    }

    std::vector<int8_t> h_ac(ab);
    std::vector<uint16_t> h_as(asc);
    CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_ac, ab, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_as.data(), d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
    PearlV4ProofRequest req{};
    req.proposed_header76 = proposed76;
    req.ancestor_headers = parent108;
    req.num_ancestors = 1;
    req.ancestor_index = 0;
    req.m = M; req.n = N; req.k = K; req.r = 32;
    req.hash_id_a = pearl::kHashId1024; req.hash_id_b = pearl::kHashId1024;
    req.tile_rows = 4; req.tile_cols = 128;
    req.tile_row_idx = d_hit->tile_row; req.tile_col_idx = d_hit->tile_col;
    req.a_codes = h_ac.data(); req.a_scales = h_as.data();
    req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
    char *b64 = nullptr, *err = nullptr;
    int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
    if (rc != 0) {
      fprintf(stderr, "  [FAIL] wq_b M=%d proof verify failed: %s\n", M, err ? err : "(null)");
      exit(1);
    }
    pearl_v4_free_string(b64);

    // Quick throughput benchmark (bound=0 so zero hit-copy overhead)
    CUDA_CHECK(cudaMemset(d_bnd, 0, 32));
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    const int iters = 50;
    CUDA_CHECK(cudaEventRecord(t0));
    for (int it = 0; it < iters; ++it) {
      pearl::launch_prequant_row_fp8(dA_fp8, dA_sc, d_ac, d_as, d_assq, d_aamax, M, K, 0);
      pearl::launch_merkle_roots_pair_1024(d_ac, ab, d_as, asc * 2, d_ka, d_scr, d_rac, d_ras, 0);
      pearl::launch_finalize_a_keys(d_rac, d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak, 0);
      pearl::launch_noisy_quant(d_ac, d_as, d_assq, d_aamax, d_ak->noise_key_a, 0, d_fa, d_fb,
                                d_ap, nullptr, d_ia, dA_peel, M, K, 0);
      pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                     M, N, K, d_ak, d_hb, d_bnd, it, 77, d_hit,
                                     nullptr, nullptr, nullptr, nullptr, 0);
    }
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    double tf = (2.0 * double(M) * double(N) * double(K) * iters) / (ms * 1e9);
    printf("  [PASS] wq_b %3dx%dx%d (BM=%d): rel_L2=%.4f, zk-pow VERIFIED, E2E=%.3f ms (%.1f TFLOP/s)\n",
           M, N, K, M <= 64 ? 64 : 128, rel, ms / iters, tf);
    CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc)); CUDA_CHECK(cudaFree(d_ap));
    CUDA_CHECK(cudaFree(d_ac)); CUDA_CHECK(cudaFree(d_snap_ac));
    CUDA_CHECK(cudaFree(d_as)); CUDA_CHECK(cudaFree(d_snap_as));
    CUDA_CHECK(cudaFree(d_assq)); CUDA_CHECK(cudaFree(d_aamax)); CUDA_CHECK(cudaFree(d_ia));
    CUDA_CHECK(cudaFree(dA_peel)); CUDA_CHECK(cudaFree(dD_out));
    CUDA_CHECK(cudaFree(d_rac)); CUDA_CHECK(cudaFree(d_ras));
    CUDA_CHECK(cudaFree(d_ak)); CUDA_CHECK(cudaFreeHost(d_hit));
  }

  CUDA_CHECK(cudaFree(dB_bf16)); CUDA_CHECK(cudaFree(dB_peel));
  CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_bs));
  CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax)); CUDA_CHECK(cudaFree(d_ib));
  CUDA_CHECK(cudaFree(d_bp)); CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb));
  CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_sb));
  CUDA_CHECK(cudaFree(d_nkb)); CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs)); CUDA_CHECK(cudaFree(d_scr));
}

static void bench_idle_throughput(bool run_zk) {
  printf("\n=== Test 5: GB10 Idle Mining Variant & Fused V4 E2E Sweep (with ZK-PoW Verification) ===\n");
  struct Shape { int M, N, K; };
  const Shape shapes[] = {
      {2048, 8192, 2048},
      {4096, 6144, 2048},
      {2048, 12288, 2048},
      {2048, 8192, 4096},
      {4096, 8192, 4096},
      {4096, 16384, 4096},
  };
  const char* vnames[5] = {"128x128x64(8x1)", "128x256x64(8x2)", "128x128x128(s2)", "128x128x64(4x2)", "128x128x64(2x2)"};
  bool zk_checked = false;
  for (const auto& s : shapes) {
    int M = s.M, N = s.N, K = s.K;
    int8_t *d_ac[2], *d_ac_snap, *d_bc;
    uint16_t *d_as, *d_bs;
    float *d_assq[2], *d_aamax[2], *d_bssq, *d_bamax;
    uint8_t *d_ap[2], *d_bp, *d_fa, *d_fb;
    uint32_t *d_ka, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rac[2], *d_ras, *d_rbc, *d_rbs, *d_scr, *d_hit_lock;
    int32_t* d_merkle_cnt;
    pearl::DeviceAKeys* d_ak[2];
    pearl::HitRecord* d_hit;
    size_t ab = (size_t)M * K, bb = (size_t)N * K;
    size_t asc = (size_t)M * (K / 8), bsc = (size_t)N * (K / 8);
    size_t ml = (std::max(ab, bb) + 1023) / 1024;
    for (int sl = 0; sl < 2; ++sl) {
      CUDA_CHECK(cudaMalloc(&d_ac[sl], ab));
      CUDA_CHECK(cudaMalloc(&d_assq[sl], M * 4));
      CUDA_CHECK(cudaMalloc(&d_aamax[sl], M * 4));
      CUDA_CHECK(cudaMalloc(&d_ap[sl], ab));
      CUDA_CHECK(cudaMalloc(&d_rac[sl], 32));
      CUDA_CHECK(cudaMalloc(&d_ak[sl], sizeof(pearl::DeviceAKeys)));
    }
    CUDA_CHECK(cudaMalloc(&d_ac_snap, ab));
    CUDA_CHECK(cudaMalloc(&d_bc, bb));
    CUDA_CHECK(cudaMalloc(&d_as, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2));
    CUDA_CHECK(cudaMalloc(&d_bssq, N * 4));
    CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
    CUDA_CHECK(cudaMalloc(&d_bp, bb));
    CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_ka, 32));
    CUDA_CHECK(cudaMalloc(&d_kb, 32));
    CUDA_CHECK(cudaMalloc(&d_sb, 32));
    CUDA_CHECK(cudaMalloc(&d_nkb, 32));
    CUDA_CHECK(cudaMalloc(&d_hb, 32));
    CUDA_CHECK(cudaMalloc(&d_bnd, 32));
    CUDA_CHECK(cudaMalloc(&d_ras, 32));
    CUDA_CHECK(cudaMalloc(&d_rbc, 32));
    CUDA_CHECK(cudaMalloc(&d_rbs, 32));
    CUDA_CHECK(cudaMalloc(&d_scr, 2 * ml * 32));
    CUDA_CHECK(cudaMalloc(&d_merkle_cnt, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_hit_lock, sizeof(uint32_t)));
    CUDA_CHECK(cudaHostAlloc(&d_hit, sizeof(pearl::HitRecord), cudaHostAllocMapped));
    memset(d_hit, 0, sizeof(pearl::HitRecord));
    CUDA_CHECK(cudaMemset(d_merkle_cnt, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_hit_lock, 0, sizeof(uint32_t)));

    // Build real Cert-V4 job keys so fused V4 idle path is verified end-to-end against Rust zk-pow!
    const uint32_t nbits = 0x1e0fffffu;
    uint8_t parent108[108], proposed76[76], ka_h[32], kb_h[32], target32[32], easy_bnd[32];
    make_linked_headers(nbits, parent108, proposed76);
    pearl_v4_key_a(proposed76, ka_h);
    pearl_v4_key_b(parent108, kb_h);
    pearl_v4_nbits_to_target(nbits, target32);
    pearl_v4_compute_bound(target32, 4, 128, K, easy_bnd);
    CUDA_CHECK(cudaMemcpy(d_ka, ka_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, kb_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bnd, 0, 32));

    pearl::launch_fill_unit_scales(d_as, asc, 0);
    pearl::launch_fill_unit_scales(d_bs, bsc, 0);
    pearl::launch_fill_idle_a_merkle(d_bc, d_bssq, d_bamax, N, K, 1234, d_kb, d_scr, d_rbc, 0, d_merkle_cnt);
    pearl::launch_merkle_root_1024(d_bs, bsc * 2, d_kb, d_scr, d_rbs, 0);
    pearl::launch_merkle_root_1024(d_as, asc * 2, d_ka, d_scr, d_ras, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint8_t h_rbc[32], h_rbs[32], hb_h[32], sb_h[32], nkb_h[32];
    CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
    pearl_v4_operand_digest(h_rbc, h_rbs, kb_h, hb_h);
    pearl_v4_seed_b(hb_h, kb_h, K, 32, N, pearl::kHashId1024, 128, sb_h, nkb_h);
    CUDA_CHECK(cudaMemcpy(d_hb, hb_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, sb_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkb, nkb_h, 32, cudaMemcpyHostToDevice));

    pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
    pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0);
    pearl::launch_noisy_quant(d_bc, nullptr, d_bssq, d_bamax, d_nkb, 1, d_fb, nullptr,
                              d_bp, nullptr, nullptr, nullptr, N, K, 0);
    pearl::launch_fill_idle_a_merkle(d_ac[0], d_assq[0], d_aamax[0], M, K, 5678, d_ka, d_scr, d_rac[0], 0, d_merkle_cnt);
    pearl::launch_finalize_a_keys(d_rac[0], d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak[0], 0);
    pearl::launch_noisy_quant(d_ac[0], nullptr, d_assq[0], d_aamax[0], d_ak[0]->noise_key_a, 0, d_fa, nullptr,
                              d_ap[0], nullptr, nullptr, nullptr, M, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaStream_t gemm_st = nullptr, prep_st = nullptr;
    cudaEvent_t t0, t1, ev_a_ready[2], ev_gemm_done[2];
    CUDA_CHECK(cudaStreamCreateWithFlags(&gemm_st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&prep_st, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    for (int sl = 0; sl < 2; ++sl) {
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_a_ready[sl], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev_gemm_done[sl], cudaEventDisableTiming));
    }
    const int iters = 25;
    const double flops = 2.0 * double(M) * double(N) * double(K);

    int best_v = 0;
    double best_gemm = 0;
    for (int v = 0; v < 5; ++v) {
      // warmup
      pearl::launch_mine_gemm_sm121_variant(v, d_ap[0], d_bp, M, N, K, d_ak[0], d_hb, d_bnd, 0, 0xFFFFFFFFu, d_hit, nullptr, nullptr, gemm_st);
      CUDA_CHECK(cudaStreamSynchronize(gemm_st));
      CUDA_CHECK(cudaEventRecord(t0, gemm_st));
      for (int i = 0; i < iters; ++i) {
        pearl::launch_mine_gemm_sm121_variant(v, d_ap[0], d_bp, M, N, K, d_ak[0], d_hb, d_bnd, i, 0xFFFFFFFFu, d_hit, nullptr, nullptr, gemm_st);
      }
      CUDA_CHECK(cudaEventRecord(t1, gemm_st));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float ms = 0;
      CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
      double tf = (flops * iters) / (ms * 1e9);
      printf("  %4dx%-5dx%-4d [%-15s] GEMM+Lot = %.3f ms -> %5.1f TFLOP/s\n", M, N, K, vnames[v], ms / iters, tf);
      if (tf > best_gemm) { best_gemm = tf; best_v = v; }
    }

    const bool nw_idle = pearl::nowrite_idle_a_env_enabled() && (K % 1024 == 0);

    // Verify fused V4 idle path (including NOWRITE_IDLE_A bit-exactness + d_merkle_cnt self-close + best_v) with ZK-PoW!
    if (!zk_checked) {
      zk_checked = true;
      const uint64_t zk_seed = 0xF05ED1D1E0001ULL;
      CUDA_CHECK(cudaMemcpy(d_bnd, easy_bnd, 32, cudaMemcpyHostToDevice));
      memset(d_hit, 0, sizeof(pearl::HitRecord));
      CUDA_CHECK(cudaMemset(d_hit_lock, 0, sizeof(uint32_t)));
      if (nw_idle) {
        // Compute reference materialized path in slot 1 and compare bit-exact against NOWRITE_IDLE_A in slot 0!
        pearl::launch_fill_idle_a_merkle(d_ac[1], d_assq[1], d_aamax[1], M, K, zk_seed,
                                         d_ka, d_scr, d_rac[1], gemm_st, d_merkle_cnt);
        pearl::launch_finalize_a_keys(d_rac[1], d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak[1], gemm_st);
        pearl::launch_noisy_quant(d_ac[1], nullptr, d_assq[1], d_aamax[1], d_ak[1]->noise_key_a, 0, d_fa, nullptr,
                                  d_ap[1], nullptr, nullptr, nullptr, M, K, gemm_st);

        pearl::launch_fill_idle_a_merkle(nullptr, d_assq[0], d_aamax[0], M, K, zk_seed,
                                         d_ka, d_scr, d_rac[0], gemm_st, d_merkle_cnt);
        pearl::launch_finalize_a_keys(d_rac[0], d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak[0], gemm_st);
        pearl::launch_noisy_quant_idle_from_seed(zk_seed, d_assq[0], d_aamax[0], d_ak[0]->noise_key_a, d_fa,
                                                 d_ap[0], M, K, gemm_st);
        CUDA_CHECK(cudaStreamSynchronize(gemm_st));

        uint32_t h_rac0[8], h_rac1[8];
        std::vector<uint8_t> h_ap0(ab), h_ap1(ab);
        CUDA_CHECK(cudaMemcpy(h_rac0, d_rac[0], 32, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rac1, d_rac[1], 32, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ap0.data(), d_ap[0], ab, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ap1.data(), d_ap[1], ab, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_rac0, h_rac1, 32) != 0 || std::memcmp(h_ap0.data(), h_ap1.data(), ab) != 0) {
          fprintf(stderr, "  [FAIL] NOWRITE_IDLE_A mismatch vs materialized path (%dx%dx%d)!\n", M, N, K);
          exit(1);
        }
        printf("  [PASS] NOWRITE_IDLE_A (%dx%dx%d) bit-exact vs materialized path (Merkle root + A')!\n", M, N, K);
      } else {
        pearl::launch_fill_idle_a_merkle(d_ac[0], d_assq[0], d_aamax[0], M, K, zk_seed,
                                         d_ka, d_scr, d_rac[0], gemm_st, d_merkle_cnt);
        pearl::launch_finalize_a_keys(d_rac[0], d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak[0], gemm_st);
        pearl::launch_noisy_quant(d_ac[0], nullptr, d_assq[0], d_aamax[0], d_ak[0]->noise_key_a, 0, d_fa, nullptr,
                                  d_ap[0], nullptr, nullptr, nullptr, M, K, gemm_st);
      }
      pearl::launch_mine_gemm_sm121_variant(best_v, d_ap[0], d_bp, M, N, K, d_ak[0], d_hb, d_bnd,
                                            1u, 0xFFFFFFFFu, d_hit,
                                            nw_idle ? nullptr : d_ac_snap, nw_idle ? nullptr : d_ac[0],
                                            gemm_st, d_hit_lock);
      CUDA_CHECK(cudaStreamSynchronize(gemm_st));
      if (!d_hit->found) {
        fprintf(stderr, "  [FAIL] Fused V4 idle ZK check got no hit at nbits=0x%08x!\n", nbits);
        exit(1);
      }
      if (nw_idle) {
        // Reconstruct winning A codes from seed on rare hit (matches production PearlRuntime::run_idle_slice)
        pearl::launch_fill_idle_a(d_ac_snap, d_assq[0], d_aamax[0], M, K, zk_seed, gemm_st);
        CUDA_CHECK(cudaStreamSynchronize(gemm_st));
      }
      std::vector<int8_t> h_ac(ab), h_bc(bb);
      std::vector<uint16_t> h_as(asc, 0x3F80u), h_bs(bsc, 0x3F80u);
      CUDA_CHECK(cudaMemcpy(h_ac.data(), d_ac_snap, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76;
      req.ancestor_headers = parent108;
      req.num_ancestors = 1;
      req.ancestor_index = 0;
      req.nbits_override = nbits;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = pearl::kHashId1024;
      req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = d_hit->tile_row;
      req.tile_col_idx = d_hit->tile_col;
      req.a_codes = h_ac.data();
      req.a_scales = h_as.data();
      req.b_codes = h_bc.data();
      req.b_scales = h_bs.data();
      req.run_zk_prove_test = run_zk ? 1 : 0;
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc != 0) {
        fprintf(stderr, "  [FAIL] Fused V4 idle ZK-PoW verification failed: %s\n", err ? err : "(null)");
        exit(1);
      }
      pearl_v4_free_string(b64);
      printf("  [PASS] Fused V4 idle path (%dx%dx%d, self_close=1, nw_idle=%d, %s) zk-pow%s VERIFIED!\n",
             M, N, K, nw_idle ? 1 : 0, vnames[best_v], run_zk ? "+PLONKY2" : "");
      CUDA_CHECK(cudaMemset(d_bnd, 0, 32));
    }

    auto prep_fused_a = [&](int sl, uint64_t seed, cudaStream_t pst) {
      if (nw_idle) {
        pearl::launch_fill_idle_a_merkle(nullptr, d_assq[sl], d_aamax[sl], M, K, seed,
                                         d_ka, d_scr, d_rac[sl], pst, d_merkle_cnt);
        pearl::launch_finalize_a_keys(d_rac[sl], d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak[sl], pst);
        pearl::launch_noisy_quant_idle_from_seed(seed, d_assq[sl], d_aamax[sl], d_ak[sl]->noise_key_a, d_fa,
                                                 d_ap[sl], M, K, pst);
      } else {
        pearl::launch_fill_idle_a_merkle(d_ac[sl], d_assq[sl], d_aamax[sl], M, K, seed,
                                         d_ka, d_scr, d_rac[sl], pst, d_merkle_cnt);
        pearl::launch_finalize_a_keys(d_rac[sl], d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak[sl], pst);
        pearl::launch_noisy_quant(d_ac[sl], nullptr, d_assq[sl], d_aamax[sl], d_ak[sl]->noise_key_a, 0, d_fa, nullptr,
                                  d_ap[sl], nullptr, nullptr, nullptr, M, K, pst);
      }
    };

    // 1-Stream Fused V4 Idle E2E (launch_fill_idle_a_merkle with self-closing d_merkle_cnt + NOWRITE_IDLE_A)
    CUDA_CHECK(cudaEventRecord(t0, gemm_st));
    for (int i = 0; i < iters; ++i) {
      prep_fused_a(0, 10000 + i, gemm_st);
      pearl::launch_mine_gemm_sm121_variant(best_v, d_ap[0], d_bp, M, N, K, d_ak[0], d_hb, d_bnd,
                                            i, 0xFFFFFFFFu, d_hit, nullptr, nullptr, gemm_st);
    }
    CUDA_CHECK(cudaEventRecord(t1, gemm_st));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float e2e1_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&e2e1_ms, t0, t1));
    double e2e1_tf = (flops * iters) / (e2e1_ms * 1e9);

    // 2-Stream Ping-Pong Fused V4 Idle E2E (matches production PearlRuntime::run_idle_slice!)
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(t0, gemm_st));
    prep_fused_a(0, 20000, prep_st);
    CUDA_CHECK(cudaEventRecord(ev_a_ready[0], prep_st));
    for (int i = 0; i < iters; ++i) {
      const int cur = i & 1;
      const int nxt = cur ^ 1;
      CUDA_CHECK(cudaStreamWaitEvent(gemm_st, ev_a_ready[cur], 0));
      pearl::launch_mine_gemm_sm121_variant(best_v, d_ap[cur], d_bp, M, N, K, d_ak[cur], d_hb, d_bnd,
                                            i, 0xFFFFFFFFu, d_hit, nullptr, nullptr, gemm_st);
      CUDA_CHECK(cudaEventRecord(ev_gemm_done[cur], gemm_st));
      if (i + 1 < iters) {
        if (i >= 1) CUDA_CHECK(cudaStreamWaitEvent(prep_st, ev_gemm_done[nxt], 0));
        prep_fused_a(nxt, 20001 + i, prep_st);
        CUDA_CHECK(cudaEventRecord(ev_a_ready[nxt], prep_st));
      }
    }
    CUDA_CHECK(cudaEventRecord(t1, gemm_st));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaStreamSynchronize(prep_st));
    float e2e2_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&e2e2_ms, t0, t1));
    double e2e2_tf = (flops * iters) / (e2e2_ms * 1e9);

    printf("  %4dx%-5dx%-4d [FUSED 1-ST nw=%d %-15s] = %.3f ms -> %5.1f TFLOP/s (4x Sparks: %5.1f TFLOP/s)\n",
           M, N, K, nw_idle ? 1 : 0, vnames[best_v], e2e1_ms / iters, e2e1_tf, 4.0 * e2e1_tf);
    printf("  %4dx%-5dx%-4d [FUSED 2-ST nw=%d %-15s] = %.3f ms -> %5.1f TFLOP/s (4x Sparks: %5.1f TFLOP/s)\n",
           M, N, K, nw_idle ? 1 : 0, vnames[best_v], e2e2_ms / iters, e2e2_tf, 4.0 * e2e2_tf);

    for (int sl = 0; sl < 2; ++sl) {
      CUDA_CHECK(cudaEventDestroy(ev_a_ready[sl]));
      CUDA_CHECK(cudaEventDestroy(ev_gemm_done[sl]));
      CUDA_CHECK(cudaFree(d_ac[sl]));
      CUDA_CHECK(cudaFree(d_assq[sl]));
      CUDA_CHECK(cudaFree(d_aamax[sl]));
      CUDA_CHECK(cudaFree(d_ap[sl]));
      CUDA_CHECK(cudaFree(d_rac[sl]));
      CUDA_CHECK(cudaFree(d_ak[sl]));
    }
    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaStreamDestroy(gemm_st)); CUDA_CHECK(cudaStreamDestroy(prep_st));
    CUDA_CHECK(cudaFree(d_ac_snap)); CUDA_CHECK(cudaFree(d_bc));
    CUDA_CHECK(cudaFree(d_as)); CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax));
    CUDA_CHECK(cudaFree(d_bp));
    CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb));
    CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_sb));
    CUDA_CHECK(cudaFree(d_nkb)); CUDA_CHECK(cudaFree(d_hb));
    CUDA_CHECK(cudaFree(d_bnd)); CUDA_CHECK(cudaFree(d_ras));
    CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs));
    CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_merkle_cnt));
    CUDA_CHECK(cudaFree(d_hit_lock)); CUDA_CHECK(cudaFreeHost(d_hit));
  }
}

static void test_v02_fused_prequant_merkle_and_decode_graph() {
  printf("\n=== Test 4c & 4d: v0.2 Fused Prequant-Merkle + SUM4 + Decode 1-CTA/BM16 + CUDA Graph Capture ===\n");
  pearl::warm_ops_smem_attributes();
  pearl::warm_gemm_smem_attributes();

  // 4c: Verify launch_prequant_row_fp8_merkle is BIT-EXACT vs unfused across k = 1280, 2048, 5120!
  uint8_t key_a[32];
  for (int i = 0; i < 32; ++i) key_a[i] = uint8_t(i * 11 + 5);
  uint32_t* d_ka;
  CUDA_CHECK(cudaMalloc(&d_ka, 32));
  CUDA_CHECK(cudaMemcpy(d_ka, key_a, 32, cudaMemcpyHostToDevice));

  const int shapes_c[3][2] = {{64, 1280}, {64, 2048}, {64, 5120}};
  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  for (int s = 0; s < 3; ++s) {
    int M = shapes_c[s][0], K = shapes_c[s][1];
    size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8);
    std::vector<uint8_t> hA_fp8(ab), hA_sc((size_t)M * (K / 32));
    for (size_t i = 0; i < ab; ++i) hA_fp8[i] = f32_to_e4m3_host(dist(rng) * 40.0f);
    for (size_t i = 0; i < hA_sc.size(); ++i) hA_sc[i] = uint8_t(120 + (i % 10));

    uint8_t *dA_fp8, *dA_sc;
    int8_t *d_c0, *d_c1;
    uint16_t *d_s0, *d_s1;
    float *d_ssq0, *d_amax0, *d_ssq1, *d_amax1;
    uint32_t *d_rc0, *d_rs0, *d_rc1, *d_rs1, *d_scr;
    size_t ml = (ab + 1023) / 1024, mls = (asc * 2 + 1023) / 1024;
    CUDA_CHECK(cudaMalloc(&dA_fp8, ab)); CUDA_CHECK(cudaMalloc(&dA_sc, hA_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_c0, ab)); CUDA_CHECK(cudaMalloc(&d_c1, ab));
    CUDA_CHECK(cudaMalloc(&d_s0, asc * 2)); CUDA_CHECK(cudaMalloc(&d_s1, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_ssq0, M * 4)); CUDA_CHECK(cudaMalloc(&d_amax0, M * 4));
    CUDA_CHECK(cudaMalloc(&d_ssq1, M * 4)); CUDA_CHECK(cudaMalloc(&d_amax1, M * 4));
    CUDA_CHECK(cudaMalloc(&d_rc0, 32)); CUDA_CHECK(cudaMalloc(&d_rs0, 32));
    CUDA_CHECK(cudaMalloc(&d_rc1, 32)); CUDA_CHECK(cudaMalloc(&d_rs1, 32));
    CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
    CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), hA_sc.size(), cudaMemcpyHostToDevice));

    pearl::launch_prequant_row_fp8(dA_fp8, dA_sc, d_c0, d_s0, d_ssq0, d_amax0, M, K, 0);
    pearl::launch_merkle_roots_pair_1024(d_c0, ab, d_s0, asc * 2, d_ka, d_scr, d_rc0, d_rs0, 0);
    pearl::launch_prequant_row_fp8_merkle(dA_fp8, dA_sc, d_c1, d_s1, d_ssq1, d_amax1, d_ka, d_scr, d_rc1, d_rs1, M, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint8_t rc0[32], rs0[32], rc1[32], rs1[32];
    CUDA_CHECK(cudaMemcpy(rc0, d_rc0, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rs0, d_rs0, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rc1, d_rc1, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rs1, d_rs1, 32, cudaMemcpyDeviceToHost));
    if (memcmp(rc0, rc1, 32) != 0 || memcmp(rs0, rs1, 32) != 0) {
      fprintf(stderr, "  [FAIL] fused prequant+merkle mismatch for %dx%d!\n", M, K);
      print_hex("  rc0", rc0, 32); print_hex("  rc1", rc1, 32);
      print_hex("  rs0", rs0, 32); print_hex("  rs1", rs1, 32);
      exit(1);
    }
    printf("  [PASS] fused launch_prequant_row_fp8_merkle %dx%d bit-exact match\n", M, K);
    CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc));
    CUDA_CHECK(cudaFree(d_c0)); CUDA_CHECK(cudaFree(d_c1));
    CUDA_CHECK(cudaFree(d_s0)); CUDA_CHECK(cudaFree(d_s1));
    CUDA_CHECK(cudaFree(d_ssq0)); CUDA_CHECK(cudaFree(d_amax0));
    CUDA_CHECK(cudaFree(d_ssq1)); CUDA_CHECK(cudaFree(d_amax1));
    CUDA_CHECK(cudaFree(d_rc0)); CUDA_CHECK(cudaFree(d_rs0));
    CUDA_CHECK(cudaFree(d_rc1)); CUDA_CHECK(cudaFree(d_rs1));
    CUDA_CHECK(cudaFree(d_scr));
  }
  CUDA_CHECK(cudaFree(d_ka));

  // 4d: Decode 1-CTA prep + BM=16 decode GEMM on wq_b (8192x1280) and wo_b (5120x2048), M=4, 8, 12, 16 + CUDA Graph!
  const int dec_shapes[2][2] = {{8192, 1280}, {5120, 2048}};
  const char* dec_names[2] = {"wq_b", "wo_b"};
  for (int ds = 0; ds < 2; ++ds) {
    const int N = dec_shapes[ds][0], K = dec_shapes[ds][1];
    const uint32_t nbits = 0x1e0fffff;
    uint8_t parent108[108], proposed76[76];
    make_linked_headers(nbits, parent108, proposed76);
    uint8_t ka_h[32], kb_h[32], target32[32], bound32[32];
    pearl_v4_key_a(proposed76, ka_h);
    pearl_v4_key_b(parent108, kb_h);
    pearl_v4_nbits_to_target(nbits, target32);
    pearl_v4_compute_bound(target32, 4, 128, K, bound32);

    std::vector<__nv_bfloat16> hB((size_t)N * K);
    for (auto& x : hB) x = __float2bfloat16(dist(rng));

    size_t bb = (size_t)N * K, bsc = (size_t)N * (K / 8);
    size_t ml = (bb + 1023) / 1024, mls = (bsc * 2 + 1023) / 1024;
    __nv_bfloat16 *dB_bf16, *dB_peel;
    int8_t* d_bc;
    uint16_t* d_bs;
    float *d_bssq, *d_bamax, *d_ib;
    uint8_t *d_bp, *d_fa, *d_fb;
    uint32_t *d_ka2, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rbc, *d_rbs, *d_scr;
    CUDA_CHECK(cudaMalloc(&dB_bf16, bb * 2)); CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
    CUDA_CHECK(cudaMalloc(&d_bc, bb)); CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2));
    CUDA_CHECK(cudaMalloc(&d_bssq, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
    CUDA_CHECK(cudaMalloc(&d_ib, N * 4)); CUDA_CHECK(cudaMalloc(&d_bp, bb));
    CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_ka2, 32)); CUDA_CHECK(cudaMalloc(&d_kb, 32));
    CUDA_CHECK(cudaMalloc(&d_sb, 32)); CUDA_CHECK(cudaMalloc(&d_nkb, 32));
    CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
    CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
    CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
    CUDA_CHECK(cudaMemcpy(dB_bf16, hB.data(), bb * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ka2, ka_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, kb_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

    pearl::launch_prequant_bf16(dB_bf16, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
    pearl::launch_merkle_roots_pair_1024(d_bc, bb, d_bs, bsc * 2, d_kb, d_scr, d_rbc, d_rbs, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
    CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
    pearl_v4_operand_digest(h_rbc, h_rbs, kb_h, hb);
    pearl_v4_seed_b(hb, kb_h, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
    CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
    pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
    pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0);
    pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                              d_bp, nullptr, d_ib, dB_peel, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> h_bc(bb);
    std::vector<uint16_t> h_bs(bsc);
    CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));

    const int dec_ms[4] = {4, 8, 12, 16};
    for (int M : dec_ms) {
      size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8);
      std::vector<uint8_t> hA_fp8(ab), hA_sc((size_t)M * (K / 32));
      std::vector<float> hA_f32(ab);
      for (int i = 0; i < M; ++i) {
        for (int g = 0; g < K / 32; ++g) {
          float vals[32], amax = 0.0f;
          for (int t = 0; t < 32; ++t) { vals[t] = dist(rng); amax = std::max(amax, std::fabs(vals[t])); }
          int e = (amax > 0.0f) ? int(std::ceil(std::log2(amax / 448.0f))) : -126;
          e = std::max(-126, std::min(127, e));
          uint8_t ue = uint8_t(e + 127);
          float sc = std::ldexp(1.0f, e);
          hA_sc[i * (K / 32) + g] = ue;
          for (int t = 0; t < 32; ++t) {
            uint8_t q = f32_to_e4m3_host(vals[t] / sc);
            hA_fp8[i * K + g * 32 + t] = q;
            hA_f32[i * K + g * 32 + t] = e4m3_to_f32_host(q) * sc;
          }
        }
      }
      double ref_norm2 = 0.0;
      std::vector<float> ref(M * 32);
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < 32; ++j) {
          float acc = 0.0f;
          for (int kk = 0; kk < K; ++kk) acc += hA_f32[i * K + kk] * __bfloat162float(hB[j * K + kk]);
          ref[i * 32 + j] = acc;
          ref_norm2 += double(acc) * double(acc);
        }

      uint8_t *dA_fp8, *dA_sc, *d_ap;
      int8_t *d_ac, *d_snap_ac;
      uint16_t *d_as, *d_snap_as;
      float* d_ia;
      __nv_bfloat16 *dA_peel, *dD_out;
      pearl::DeviceAKeys* d_ak;
      pearl::HitRecord* d_hit;
      pearl::DecodeStats *h_ds, *d_ds;
      CUDA_CHECK(cudaMalloc(&dA_fp8, ab)); CUDA_CHECK(cudaMalloc(&dA_sc, (size_t)M * (K / 32)));
      CUDA_CHECK(cudaMalloc(&d_ap, ab)); CUDA_CHECK(cudaMalloc(&d_ac, ab)); CUDA_CHECK(cudaMalloc(&d_snap_ac, ab));
      CUDA_CHECK(cudaMalloc(&d_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2));
      CUDA_CHECK(cudaMalloc(&d_ia, M * 4));
      CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2));
      CUDA_CHECK(cudaMalloc(&dD_out, (size_t)M * N * 2));
      CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
      CUDA_CHECK(cudaMallocHost(&d_hit, sizeof(pearl::HitRecord)));
      CUDA_CHECK(cudaHostAlloc(&h_ds, sizeof(pearl::DecodeStats), cudaHostAllocMapped));
      CUDA_CHECK(cudaHostGetDevicePointer(&d_ds, h_ds, 0));
      memset(d_hit, 0, sizeof(pearl::HitRecord));
      memset(h_ds, 0, sizeof(pearl::DecodeStats));
      CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), (size_t)M * (K / 32), cudaMemcpyHostToDevice));

      // Capture & replay inside a real CUDA Graph!
      cudaStream_t gst;
      CUDA_CHECK(cudaStreamCreateWithFlags(&gst, cudaStreamNonBlocking));
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      CUDA_CHECK(cudaStreamBeginCapture(gst, cudaStreamCaptureModeThreadLocal));
      pearl::launch_decode_prep_a_fp8(dA_fp8, dA_sc, d_ac, d_as, d_ka2, d_sb, d_fa, d_fb,
                                      d_ak, d_ap, d_ia, dA_peel, M, K, gst);
      pearl::launch_decode_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                      M, N, K, d_ak, d_hb, d_bnd, 42, d_hit,
                                      d_snap_ac, d_ac, d_snap_as, d_as, d_ds, gst);
      CUDA_CHECK(cudaStreamEndCapture(gst, &graph));
      CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
      CUDA_CHECK(cudaGraphLaunch(exec, gst));
      CUDA_CHECK(cudaStreamSynchronize(gst));

      std::vector<__nv_bfloat16> hD((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(hD.data(), dD_out, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
      double err2 = 0.0;
      for (int i = 0; i < M; ++i)
        for (int j = 0; j < 32; ++j) {
          double diff = double(__bfloat162float(hD[(size_t)i * N + j])) - double(ref[i * 32 + j]);
          err2 += diff * diff;
        }
      double rel = sqrt(err2 / ref_norm2);
      if (rel > 0.12 || !d_hit->found || h_ds->calls != 1ull) {
        fprintf(stderr, "  [FAIL] decode %s M=%d rel=%.4f found=%u calls=%llu\n",
                dec_names[ds], M, rel, d_hit->found, (unsigned long long)h_ds->calls);
        exit(1);
      }

      std::vector<int8_t> h_ac(ab);
      std::vector<uint16_t> h_as(asc);
      CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_ac, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_as.data(), d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76; req.ancestor_headers = parent108;
      req.num_ancestors = 1; req.ancestor_index = 0;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = pearl::kHashId1024; req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = d_hit->tile_row; req.tile_col_idx = d_hit->tile_col;
      req.a_codes = h_ac.data(); req.a_scales = h_as.data();
      req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc != 0) {
        fprintf(stderr, "  [FAIL] decode %s M=%d zk-pow verify failed: %s\n", dec_names[ds], M, err ? err : "(null)");
        exit(1);
      }
      pearl_v4_free_string(b64);

      // Latency benchmark inside CUDA Graph (100 replays, bound=0)
      CUDA_CHECK(cudaMemset(d_bnd, 0, 32));
      cudaEvent_t t0, t1;
      CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
      const int iters = 100;
      CUDA_CHECK(cudaEventRecord(t0, gst));
      for (int it = 0; it < iters; ++it) CUDA_CHECK(cudaGraphLaunch(exec, gst));
      CUDA_CHECK(cudaEventRecord(t1, gst));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
      double us = (ms * 1000.0) / iters;
      double bw_gbs = (double(bb) / 1e9) / (us * 1e-6);
      printf("  [PASS] DECODE CUDA-GRAPH %s M=%2d (%dx%d): rel_L2=%.4f, zk-pow VERIFIED, latency=%.1f us (%.0f GB/s eff, calls=%llu)\n",
             dec_names[ds], M, N, K, rel, us, bw_gbs, (unsigned long long)h_ds->calls);

      // Also verify fused RMSNorm decode path (wq_b: 8192x1280) bit-exact with zk-pow inside CUDA Graph!
      if (ds == 0) {
        std::vector<__nv_bfloat16> hQa(ab), hNw(K);
        std::vector<float> hQa_norm_f32(ab);
        for (int j = 0; j < K; ++j) hNw[j] = __float2bfloat16(0.75f + 0.5f * dist(rng));
        for (int i = 0; i < M; ++i) {
          double sq = 0.0;
          for (int j = 0; j < K; ++j) {
            float xv = dist(rng);
            hQa[(size_t)i * K + j] = __float2bfloat16(xv);
            float xb = __bfloat162float(hQa[(size_t)i * K + j]);
            sq += double(xb) * double(xb);
          }
          float r_inv = 1.0f / std::sqrt(float(sq / double(K)) + 1e-20f);
          for (int j = 0; j < K; ++j) {
            float yv = __bfloat162float(hNw[j]) * (__bfloat162float(hQa[(size_t)i * K + j]) * r_inv);
            hQa_norm_f32[(size_t)i * K + j] = __bfloat162float(__float2bfloat16(yv));
          }
        }
        double ref_n2 = 0.0;
        std::vector<float> ref_rms(M * 32);
        for (int i = 0; i < M; ++i)
          for (int j = 0; j < 32; ++j) {
            float acc = 0.0f;
            for (int kk = 0; kk < K; ++kk) acc += hQa_norm_f32[(size_t)i * K + kk] * __bfloat162float(hB[(size_t)j * K + kk]);
            ref_rms[i * 32 + j] = acc;
            ref_n2 += double(acc) * double(acc);
          }

        __nv_bfloat16 *dQa, *dNw;
        CUDA_CHECK(cudaMalloc(&dQa, ab * 2));
        CUDA_CHECK(cudaMalloc(&dNw, (size_t)K * 2));
        CUDA_CHECK(cudaMemcpy(dQa, hQa.data(), ab * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dNw, hNw.data(), (size_t)K * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));
        memset(d_hit, 0, sizeof(pearl::HitRecord));
        memset(h_ds, 0, sizeof(pearl::DecodeStats));

        cudaGraph_t rgraph;
        cudaGraphExec_t rexec;
        CUDA_CHECK(cudaStreamBeginCapture(gst, cudaStreamCaptureModeThreadLocal));
        pearl::launch_decode_prep_a_rmsnorm(dQa, dNw, 1e-20f, d_ac, d_as, d_ka2, d_sb, d_fa, d_fb,
                                            d_ak, d_ap, d_ia, dA_peel, M, K, gst);
        pearl::launch_decode_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                        M, N, K, d_ak, d_hb, d_bnd, 43, d_hit,
                                        d_snap_ac, d_ac, d_snap_as, d_as, d_ds, gst);
        CUDA_CHECK(cudaStreamEndCapture(gst, &rgraph));
        CUDA_CHECK(cudaGraphInstantiate(&rexec, rgraph, 0));
        CUDA_CHECK(cudaGraphLaunch(rexec, gst));
        CUDA_CHECK(cudaStreamSynchronize(gst));

        CUDA_CHECK(cudaMemcpy(hD.data(), dD_out, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
        double e2 = 0.0;
        for (int i = 0; i < M; ++i)
          for (int j = 0; j < 32; ++j) {
            double diff = double(__bfloat162float(hD[(size_t)i * N + j])) - double(ref_rms[i * 32 + j]);
            e2 += diff * diff;
          }
        double rrel = sqrt(e2 / ref_n2);
        if (rrel > 0.12 || !d_hit->found || h_ds->calls != 1ull) {
          fprintf(stderr, "  [FAIL] decode rmsnorm %s M=%d rel=%.4f found=%u calls=%llu\n",
                  dec_names[ds], M, rrel, d_hit->found, (unsigned long long)h_ds->calls);
          exit(1);
        }
        CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_ac, ab, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_as.data(), d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
        req.tile_row_idx = d_hit->tile_row; req.tile_col_idx = d_hit->tile_col;
        req.a_codes = h_ac.data(); req.a_scales = h_as.data();
        char *rb64 = nullptr, *rerr = nullptr;
        int rrc = pearl_v4_build_and_verify_proof(&req, &rb64, &rerr);
        if (rrc != 0) {
          fprintf(stderr, "  [FAIL] decode rmsnorm %s M=%d zk-pow verify failed: %s\n",
                  dec_names[ds], M, rerr ? rerr : "(null)");
          exit(1);
        }
        pearl_v4_free_string(rb64);
        printf("  [PASS] DECODE RMSNORM+PDL CUDA-GRAPH %s M=%2d (%dx%d): rel_L2=%.4f, zk-pow VERIFIED!\n",
               dec_names[ds], M, N, K, rrel);
        CUDA_CHECK(cudaGraphExecDestroy(rexec)); CUDA_CHECK(cudaGraphDestroy(rgraph));
        CUDA_CHECK(cudaFree(dQa)); CUDA_CHECK(cudaFree(dNw));
      }

      CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
      CUDA_CHECK(cudaGraphExecDestroy(exec)); CUDA_CHECK(cudaGraphDestroy(graph));
      CUDA_CHECK(cudaStreamDestroy(gst));
      CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc)); CUDA_CHECK(cudaFree(d_ap));
      CUDA_CHECK(cudaFree(d_ac)); CUDA_CHECK(cudaFree(d_snap_ac));
      CUDA_CHECK(cudaFree(d_as)); CUDA_CHECK(cudaFree(d_snap_as));
      CUDA_CHECK(cudaFree(d_ia)); CUDA_CHECK(cudaFree(dA_peel)); CUDA_CHECK(cudaFree(dD_out));
      CUDA_CHECK(cudaFree(d_ak)); CUDA_CHECK(cudaFreeHost(d_hit)); CUDA_CHECK(cudaFreeHost(h_ds));
    }
    CUDA_CHECK(cudaFree(dB_bf16)); CUDA_CHECK(cudaFree(dB_peel));
    CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax)); CUDA_CHECK(cudaFree(d_ib));
    CUDA_CHECK(cudaFree(d_bp)); CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb));
    CUDA_CHECK(cudaFree(d_ka2)); CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_sb));
    CUDA_CHECK(cudaFree(d_nkb)); CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
    CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs)); CUDA_CHECK(cudaFree(d_scr));
  }
}

static void test_infer_shared_w13_swiglu() {
  printf("\n=== Test 4c: Shared FP8 Expert [w1; w3] (576+576=1152 x 5120) Dual-Ptr Prequant + SwiGLU + zk-pow Proof ===\n");
  constexpr int N0 = 576, N1 = 576, N = N0 + N1, K = 5120;
  const int test_ms[2] = {64, 124};
  const uint32_t nbits = 0x1e0fffff;
  uint8_t parent108[108], proposed76[76];
  make_linked_headers(nbits, parent108, proposed76);
  uint8_t key_a[32], key_b[32], target32[32], bound32[32];
  pearl_v4_key_a(proposed76, key_a);
  pearl_v4_key_b(parent108, key_b);
  pearl_v4_nbits_to_target(nbits, target32);
  pearl_v4_compute_bound(target32, 4, 128, K, bound32);

  // Build synthetic Mia L1 FP8 weights + ue8m0 [N/32][K/32] scales for w1 (576x5120) and w3 (576x5120)
  std::mt19937 rng(777);
  std::normal_distribution<float> dist(0.0f, 0.20f);
  const size_t w0_bytes = (size_t)N0 * K, s0_bytes = (size_t)(N0 / 32) * (K / 32);
  const size_t bb = (size_t)N * K, bsc = (size_t)N * (K / 8);
  std::vector<uint8_t> hW1_l1(w0_bytes), hS1(s0_bytes), hW3_l1(w0_bytes), hS3(s0_bytes);
  std::vector<float> hW_f32(bb);

  auto fill_l1 = [&](std::vector<uint8_t>& w_l1, std::vector<uint8_t>& s_u8, int row_off) {
    for (int rb = 0; rb < N0 / 32; ++rb) {
      for (int kb = 0; kb < K / 32; ++kb) {
        uint8_t ue = uint8_t(120 + (rng() % 6));  // 2^-7 .. 2^-2
        float sc = std::ldexp(1.0f, int(ue) - 127);
        s_u8[(size_t)rb * (K / 32) + kb] = ue;
        for (int dr = 0; dr < 32; ++dr) {
          int r = rb * 32 + dr;
          for (int dk = 0; dk < 32; ++dk) {
            int c = kb * 32 + dk;
            float val = dist(rng);
            uint8_t q = f32_to_e4m3_host(val / sc);
            size_t tile_off = (((size_t)(r >> 3) * (K >> 6) + (c >> 6)) << 9) + ((r & 7) << 6) + (c & 63);
            w_l1[tile_off] = q;
            hW_f32[(size_t)(row_off + r) * K + c] = e4m3_to_f32_host(q) * sc;
          }
        }
      }
    }
  };
  fill_l1(hW1_l1, hS1, 0);
  fill_l1(hW3_l1, hS3, N0);

  // Also concatenate on host for bit-exact reference comparison vs dual-pointer prequant
  std::vector<uint8_t> hW13_cat(bb), hS13_cat(2 * s0_bytes);
  memcpy(hW13_cat.data(), hW1_l1.data(), w0_bytes);
  memcpy(hW13_cat.data() + w0_bytes, hW3_l1.data(), w0_bytes);
  memcpy(hS13_cat.data(), hS1.data(), s0_bytes);
  memcpy(hS13_cat.data() + s0_bytes, hS3.data(), s0_bytes);

  uint8_t *dW1, *dS1, *dW3, *dS3, *dW13_ref, *dS13_ref, *d_bp, *d_fa, *d_fb;
  int8_t *d_bc, *d_bc_ref;
  uint16_t *d_bs, *d_bs_ref;
  float *d_bssq, *d_bamax, *d_bssq_ref, *d_bamax_ref, *d_ib;
  __nv_bfloat16* dB_peel;
  uint32_t *d_ka, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rbc, *d_rbs, *d_scr;

  size_t ml = (bb + 1023) / 1024, mls = (bsc * 2 + 1023) / 1024;
  CUDA_CHECK(cudaMalloc(&dW1, w0_bytes)); CUDA_CHECK(cudaMalloc(&dS1, s0_bytes));
  CUDA_CHECK(cudaMalloc(&dW3, w0_bytes)); CUDA_CHECK(cudaMalloc(&dS3, s0_bytes));
  CUDA_CHECK(cudaMalloc(&dW13_ref, bb)); CUDA_CHECK(cudaMalloc(&dS13_ref, 2 * s0_bytes));
  CUDA_CHECK(cudaMalloc(&d_bc, bb)); CUDA_CHECK(cudaMalloc(&d_bc_ref, bb));
  CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2)); CUDA_CHECK(cudaMalloc(&d_bs_ref, bsc * 2));
  CUDA_CHECK(cudaMalloc(&d_bssq, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
  CUDA_CHECK(cudaMalloc(&d_bssq_ref, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax_ref, N * 4));
  CUDA_CHECK(cudaMalloc(&d_ib, N * 4)); CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
  CUDA_CHECK(cudaMalloc(&d_bp, bb));
  CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_ka, 32)); CUDA_CHECK(cudaMalloc(&d_kb, 32));
  CUDA_CHECK(cudaMalloc(&d_sb, 32)); CUDA_CHECK(cudaMalloc(&d_nkb, 32));
  CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
  CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));

  CUDA_CHECK(cudaMemcpy(dW1, hW1_l1.data(), w0_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dS1, hS1.data(), s0_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dW3, hW3_l1.data(), w0_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dS3, hS3.data(), s0_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dW13_ref, hW13_cat.data(), bb, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dS13_ref, hS13_cat.data(), 2 * s0_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ka, key_a, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kb, key_b, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

  pearl::launch_prequant_mia_l1_fp8_cat2(dW1, dS1, dW3, dS3, N0, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
  pearl::launch_prequant_mia_l1_fp8(dW13_ref, dS13_ref, d_bc_ref, d_bs_ref, d_bssq_ref, d_bamax_ref, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int8_t> h_bc(bb), h_bc_ref(bb);
  std::vector<uint16_t> h_bs(bsc), h_bs_ref(bsc);
  std::vector<float> h_ssq(N), h_ssq_ref(N), h_amx(N), h_amx_ref(N);
  CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bc_ref.data(), d_bc_ref, bb, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bs_ref.data(), d_bs_ref, bsc * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ssq.data(), d_bssq, N * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ssq_ref.data(), d_bssq_ref, N * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_amx.data(), d_bamax, N * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_amx_ref.data(), d_bamax_ref, N * 4, cudaMemcpyDeviceToHost));
  if (memcmp(h_bc.data(), h_bc_ref.data(), bb) != 0 ||
      memcmp(h_bs.data(), h_bs_ref.data(), bsc * 2) != 0 ||
      memcmp(h_ssq.data(), h_ssq_ref.data(), N * 4) != 0 ||
      memcmp(h_amx.data(), h_amx_ref.data(), N * 4) != 0) {
    fprintf(stderr, "  [FAIL] launch_prequant_mia_l1_fp8_cat2 mismatch vs concatenated reference!\n");
    exit(1);
  }
  printf("  [PASS] Dual-pointer L1 FP8 prequant (576+576=1152 x 5120) matches single-buffer ref bit-for-bit!\n");

  pearl::launch_merkle_roots_pair_1024(d_bc, bb, d_bs, bsc * 2, d_kb, d_scr, d_rbc, d_rbs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
  CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
  pearl_v4_operand_digest(h_rbc, h_rbs, key_b, hb);
  pearl_v4_seed_b(hb, key_b, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
  CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
  pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
  pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0);
  pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                            d_bp, nullptr, d_ib, dB_peel, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  for (int M : test_ms) {
    const size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8);
    std::vector<uint8_t> hA_fp8(ab), hA_sc((size_t)M * (K / 32));
    std::vector<float> hA_f32(ab);
    for (int i = 0; i < M; ++i) {
      for (int g = 0; g < K / 32; ++g) {
        float vals[32], amax = 0.0f;
        for (int t = 0; t < 32; ++t) { vals[t] = dist(rng); amax = std::max(amax, std::fabs(vals[t])); }
        int e = (amax > 0.0f) ? int(std::ceil(std::log2(amax / 448.0f))) : -126;
        e = std::max(-126, std::min(127, e));
        uint8_t ue = uint8_t(e + 127);
        float sc = std::ldexp(1.0f, e);
        hA_sc[(size_t)i * (K / 32) + g] = ue;
        for (int t = 0; t < 32; ++t) {
          uint8_t q = f32_to_e4m3_host(vals[t] / sc);
          hA_fp8[(size_t)i * K + g * 32 + t] = q;
          hA_f32[(size_t)i * K + g * 32 + t] = e4m3_to_f32_host(q) * sc;
        }
      }
    }

    uint8_t *dA_fp8, *dA_sc, *d_ap, *d_hq, *d_hs;
    int8_t *d_ac, *d_snap_ac;
    uint16_t *d_as, *d_snap_as;
    float *d_assq, *d_aamax, *d_ia;
    __nv_bfloat16 *dA_peel, *dD_out;
    uint32_t *d_rac, *d_ras;
    pearl::DeviceAKeys* d_ak;
    pearl::HitRecord* d_hit;
    CUDA_CHECK(cudaMalloc(&dA_fp8, ab)); CUDA_CHECK(cudaMalloc(&dA_sc, (size_t)M * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_ap, ab));
    CUDA_CHECK(cudaMalloc(&d_ac, ab)); CUDA_CHECK(cudaMalloc(&d_snap_ac, ab));
    CUDA_CHECK(cudaMalloc(&d_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_assq, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax, M * 4));
    CUDA_CHECK(cudaMalloc(&d_ia, M * 4)); CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2));
    CUDA_CHECK(cudaMalloc(&dD_out, (size_t)M * N * 2));
    CUDA_CHECK(cudaMalloc(&d_hq, (size_t)M * N0)); CUDA_CHECK(cudaMalloc(&d_hs, (size_t)M * (N0 / 32)));
    CUDA_CHECK(cudaMalloc(&d_rac, 32)); CUDA_CHECK(cudaMalloc(&d_ras, 32));
    CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
    CUDA_CHECK(cudaMallocHost(&d_hit, sizeof(pearl::HitRecord)));
    memset(d_hit, 0, sizeof(pearl::HitRecord));
    CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), (size_t)M * (K / 32), cudaMemcpyHostToDevice));

    pearl::launch_prequant_row_fp8_merkle(dA_fp8, dA_sc, d_ac, d_as, d_assq, d_aamax,
                                         d_ka, d_scr, d_rac, d_ras, M, K, 0);
    pearl::launch_finalize_a_keys(d_rac, d_ras, d_ka, d_sb, M, pearl::kHashId1024, 4, d_ak, 0);
    pearl::launch_noisy_quant(d_ac, d_as, d_assq, d_aamax, d_ak->noise_key_a, 0, d_fa, d_fb,
                              d_ap, nullptr, d_ia, dA_peel, M, K, 0);
    pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                   M, N, K, d_ak, d_hb, d_bnd, 1, 99, d_hit,
                                   d_snap_ac, d_ac, d_snap_as, d_as, 0);
    pearl::launch_swiglu_act_quant_bf16_to_fp8(dD_out, d_hq, d_hs, M, N0, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Check SwiGLU + act_quant output accuracy on first 8 rows x all 576 cols against exact FP32 reference
    std::vector<uint8_t> h_hq((size_t)M * N0), h_hs((size_t)M * (N0 / 32));
    CUDA_CHECK(cudaMemcpy(h_hq.data(), d_hq, (size_t)M * N0, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_hs.data(), d_hs, (size_t)M * (N0 / 32), cudaMemcpyDeviceToHost));
    double err2 = 0.0, ref2 = 0.0;
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < N0; ++c) {
        double g_ref = 0.0, u_ref = 0.0;
        for (int kk = 0; kk < K; ++kk) {
          g_ref += double(hA_f32[(size_t)r * K + kk]) * double(hW_f32[(size_t)c * K + kk]);
          u_ref += double(hA_f32[(size_t)r * K + kk]) * double(hW_f32[(size_t)(N0 + c) * K + kk]);
        }
        float gt = std::min(float(g_ref), 10.0f);
        float up = std::min(std::max(float(u_ref), -10.0f), 10.0f);
        float sg_ref = gt / (1.0f + std::exp(-gt)) * up;
        float sc_got = std::ldexp(1.0f, int(h_hs[(size_t)r * (N0 / 32) + (c / 32)]) - 127);
        float sg_got = e4m3_to_f32_host(h_hq[(size_t)r * N0 + c]) * sc_got;
        double diff = double(sg_got) - double(sg_ref);
        err2 += diff * diff;
        ref2 += double(sg_ref) * double(sg_ref);
      }
    }
    double rel = sqrt(err2 / std::max(ref2, 1e-12));
    if (rel > 0.15 || !d_hit->found) {
      fprintf(stderr, "  [FAIL] sh_w13 M=%d rel=%.4f found=%u\n", M, rel, d_hit->found);
      exit(1);
    }

    std::vector<int8_t> h_ac(ab);
    std::vector<uint16_t> h_as(asc);
    CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_ac, ab, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_as.data(), d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
    PearlV4ProofRequest req{};
    req.proposed_header76 = proposed76; req.ancestor_headers = parent108;
    req.num_ancestors = 1; req.ancestor_index = 0;
    req.m = M; req.n = N; req.k = K; req.r = 32;
    req.hash_id_a = pearl::kHashId1024; req.hash_id_b = pearl::kHashId1024;
    req.tile_rows = 4; req.tile_cols = 128;
    req.tile_row_idx = d_hit->tile_row; req.tile_col_idx = d_hit->tile_col;
    req.a_codes = h_ac.data(); req.a_scales = h_as.data();
    req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
    char *b64 = nullptr, *err = nullptr;
    int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
    if (rc != 0) {
      fprintf(stderr, "  [FAIL] sh_w13 M=%d zk-pow verify failed: %s\n", M, err ? err : "(null)");
      exit(1);
    }
    pearl_v4_free_string(b64);
    printf("  [PASS] sh_w13 %3dx%dx%d + SwiGLU+act_quant: rel_L2=%.4f, zk-pow VERIFIED!\n", M, N, K, rel);

    CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc)); CUDA_CHECK(cudaFree(d_ap));
    CUDA_CHECK(cudaFree(d_ac)); CUDA_CHECK(cudaFree(d_snap_ac));
    CUDA_CHECK(cudaFree(d_as)); CUDA_CHECK(cudaFree(d_snap_as));
    CUDA_CHECK(cudaFree(d_assq)); CUDA_CHECK(cudaFree(d_aamax)); CUDA_CHECK(cudaFree(d_ia));
    CUDA_CHECK(cudaFree(dA_peel)); CUDA_CHECK(cudaFree(dD_out));
    CUDA_CHECK(cudaFree(d_hq)); CUDA_CHECK(cudaFree(d_hs));
    CUDA_CHECK(cudaFree(d_rac)); CUDA_CHECK(cudaFree(d_ras));
    CUDA_CHECK(cudaFree(d_ak)); CUDA_CHECK(cudaFreeHost(d_hit));
  }

  CUDA_CHECK(cudaFree(dW1)); CUDA_CHECK(cudaFree(dS1));
  CUDA_CHECK(cudaFree(dW3)); CUDA_CHECK(cudaFree(dS3));
  CUDA_CHECK(cudaFree(dW13_ref)); CUDA_CHECK(cudaFree(dS13_ref));
  CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_bc_ref));
  CUDA_CHECK(cudaFree(d_bs)); CUDA_CHECK(cudaFree(d_bs_ref));
  CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax));
  CUDA_CHECK(cudaFree(d_bssq_ref)); CUDA_CHECK(cudaFree(d_bamax_ref));
  CUDA_CHECK(cudaFree(d_ib)); CUDA_CHECK(cudaFree(dB_peel));
  CUDA_CHECK(cudaFree(d_bp)); CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb));
  CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_sb));
  CUDA_CHECK(cudaFree(d_nkb)); CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs)); CUDA_CHECK(cudaFree(d_scr));
}

static void test_wave_a_nowrite_a_bit_exact_and_zk(bool run_zk) {
  printf("\n=== Test 6: Wave A PEARL_NOWRITE_A (write_codes=false + noisy_quant_from_fp8) Bit-Exact + Lazy Hit ZK ===\n");
  pearl::warm_ops_smem_attributes();
  pearl::warm_gemm_smem_attributes();

  const uint32_t nbits = 0x1e0fffff;
  uint8_t parent108[108], proposed76[76];
  make_linked_headers(nbits, parent108, proposed76);
  uint8_t key_a[32], key_b[32], target32[32];
  pearl_v4_key_a(proposed76, key_a);
  pearl_v4_key_b(parent108, key_b);
  pearl_v4_nbits_to_target(nbits, target32);

  uint32_t *d_ka, *d_sb, *d_nkb;
  CUDA_CHECK(cudaMalloc(&d_ka, 32));
  CUDA_CHECK(cudaMalloc(&d_sb, 32));
  CUDA_CHECK(cudaMalloc(&d_nkb, 32));
  CUDA_CHECK(cudaMemcpy(d_ka, key_a, 32, cudaMemcpyHostToDevice));

  const int ks[3] = {1280, 2048, 5120};
  const int ms[6] = {32, 512, 1536, 1680, 2056, 3072};
  std::mt19937 rng(20260401);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  for (int K : ks) {
    uint8_t dummy_hb[32], sb[32], nkb[32];
    for (int i = 0; i < 32; ++i) dummy_hb[i] = uint8_t((i * 19 + K) & 0xFF);
    pearl_v4_seed_b(dummy_hb, key_b, K, 32, 1280, pearl::kHashId1024, 128, sb, nkb);
    CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));

    uint8_t *d_fa, *d_fb, *d_fbt;
    CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_fbt, (size_t)K * 32));
    pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
    pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0, d_fbt);

    for (int M : ms) {
      const size_t ab = (size_t)M * (size_t)K;
      const size_t asc = (size_t)M * (size_t)(K / 8);
      const size_t uec = (size_t)M * (size_t)(K / 32);
      const uint8_t hid_a = pearl::select_a_hash_id(M, K, /*is_decode=*/false);

      std::vector<uint8_t> hA_fp8(ab), hA_sc(uec);
      for (size_t i = 0; i < ab; ++i) hA_fp8[i] = f32_to_e4m3_host(dist(rng) * 32.0f);
      for (size_t i = 0; i < uec; ++i) hA_sc[i] = uint8_t(119 + (i % 13));

      uint8_t *dA_fp8, *dA_sc, *d_ap0, *d_ap1;
      int8_t* d_c0;
      uint16_t* d_s0;
      float *d_ssq0, *d_amax0, *d_ssq1, *d_amax1, *d_ia0, *d_ia1;
      __nv_bfloat16 *d_peel0, *d_peel1;
      uint32_t *d_rc0, *d_rs0, *d_rc1, *d_rs1, *d_scr;
      int32_t* d_mcnt;
      float* d_nqp;
      uint32_t* d_nqc;
      pearl::DeviceAKeys *d_ak0, *d_ak1;

      const size_t ml = (ab + 127) / 128;
      const size_t mls = (asc * 2 + 127) / 128;
      CUDA_CHECK(cudaMalloc(&dA_fp8, ab));
      CUDA_CHECK(cudaMalloc(&dA_sc, uec));
      CUDA_CHECK(cudaMalloc(&d_c0, ab));
      CUDA_CHECK(cudaMalloc(&d_s0, asc * 2));
      CUDA_CHECK(cudaMalloc(&d_ssq0, (size_t)M * 4));
      CUDA_CHECK(cudaMalloc(&d_amax0, (size_t)M * 4));
      CUDA_CHECK(cudaMalloc(&d_ssq1, (size_t)M * 4));
      CUDA_CHECK(cudaMalloc(&d_amax1, (size_t)M * 4));
      CUDA_CHECK(cudaMalloc(&d_ia0, (size_t)M * 4));
      CUDA_CHECK(cudaMalloc(&d_ia1, (size_t)M * 4));
      CUDA_CHECK(cudaMalloc(&d_ap0, ab));
      CUDA_CHECK(cudaMalloc(&d_ap1, ab));
      CUDA_CHECK(cudaMalloc(&d_peel0, (size_t)M * 64 * 2));
      CUDA_CHECK(cudaMalloc(&d_peel1, (size_t)M * 64 * 2));
      CUDA_CHECK(cudaMalloc(&d_rc0, 32)); CUDA_CHECK(cudaMalloc(&d_rs0, 32));
      CUDA_CHECK(cudaMalloc(&d_rc1, 32)); CUDA_CHECK(cudaMalloc(&d_rs1, 32));
      CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
      CUDA_CHECK(cudaMalloc(&d_mcnt, sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&d_nqp, 8192ull * 32ull * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_nqc, 128ull * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&d_ak0, sizeof(pearl::DeviceAKeys)));
      CUDA_CHECK(cudaMalloc(&d_ak1, sizeof(pearl::DeviceAKeys)));
      CUDA_CHECK(cudaMemset(d_mcnt, 0, sizeof(int32_t)));
      CUDA_CHECK(cudaMemset(d_nqp, 0, 8192ull * 32ull * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_nqc, 0, 128ull * sizeof(uint32_t)));
      CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), uec, cudaMemcpyHostToDevice));

      // Reference: write_codes=true + launch_noisy_quant
      pearl::launch_prequant_row_fp8_merkle(dA_fp8, dA_sc, d_c0, d_s0, d_ssq0, d_amax0,
                                            d_ka, d_scr, d_rc0, d_rs0, M, K, 0,
                                            d_sb, hid_a, 4, d_ak0, d_mcnt, /*write_codes=*/true);
      pearl::launch_noisy_quant(d_c0, d_s0, d_ssq0, d_amax0, d_ak0->noise_key_a, 0,
                                d_fa, d_fbt, d_ap0, nullptr, d_ia0, d_peel0, M, K, 0,
                                /*f_other_tiled_t=*/true, d_nqp, d_nqc);

      // Wave A: write_codes=false (nullptr codes/scales) + launch_noisy_quant_from_fp8
      pearl::launch_prequant_row_fp8_merkle(dA_fp8, dA_sc, nullptr, nullptr, d_ssq1, d_amax1,
                                            d_ka, d_scr, d_rc1, d_rs1, M, K, 0,
                                            d_sb, hid_a, 4, d_ak1, d_mcnt, /*write_codes=*/false);
      pearl::launch_noisy_quant_from_fp8(dA_fp8, dA_sc, d_ssq1, d_amax1, d_ak1->noise_key_a,
                                         d_fa, d_fbt, d_ap1, nullptr, d_ia1, d_peel1, M, K, 0,
                                         /*f_other_tiled_t=*/true, d_nqp, d_nqc);
      CUDA_CHECK(cudaDeviceSynchronize());

      uint8_t rc0[32], rs0[32], rc1[32], rs1[32];
      pearl::DeviceAKeys ak0{}, ak1{};
      std::vector<uint8_t> ap0(ab), ap1(ab);
      std::vector<float> ia0(M), ia1(M), ssq0(M), ssq1(M), amx0(M), amx1(M);
      std::vector<uint16_t> peel0((size_t)M * 64), peel1((size_t)M * 64);

      CUDA_CHECK(cudaMemcpy(rc0, d_rc0, 32, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rs0, d_rs0, 32, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rc1, d_rc1, 32, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rs1, d_rs1, 32, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&ak0, d_ak0, sizeof(ak0), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&ak1, d_ak1, sizeof(ak1), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ssq0.data(), d_ssq0, (size_t)M * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ssq1.data(), d_ssq1, (size_t)M * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(amx0.data(), d_amax0, (size_t)M * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(amx1.data(), d_amax1, (size_t)M * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ap0.data(), d_ap0, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ap1.data(), d_ap1, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ia0.data(), d_ia0, (size_t)M * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ia1.data(), d_ia1, (size_t)M * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(peel0.data(), d_peel0, (size_t)M * 64 * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(peel1.data(), d_peel1, (size_t)M * 64 * 2, cudaMemcpyDeviceToHost));

      bool ssq_ok = true;
      for (int r = 0; r < M; ++r) {
        if (fabsf(ssq0[r] - ssq1[r]) > 1e-5f * fmaxf(1.0f, fabsf(ssq0[r]))) {
          ssq_ok = false;
          break;
        }
      }
      bool ok = (memcmp(rc0, rc1, 32) == 0) &&
                (memcmp(rs0, rs1, 32) == 0) &&
                (memcmp(ak0.ha, ak1.ha, 32) == 0) &&
                (memcmp(ak0.seed_a, ak1.seed_a, 32) == 0) &&
                (memcmp(ak0.noise_key_a, ak1.noise_key_a, 32) == 0) &&
                (memcmp(ak0.jackpot_key, ak1.jackpot_key, 32) == 0) &&
                (ak0.hash_id_a == ak1.hash_id_a) &&
                ssq_ok &&
                (memcmp(amx0.data(), amx1.data(), (size_t)M * 4) == 0) &&
                (memcmp(ap0.data(), ap1.data(), ab) == 0) &&
                (memcmp(ia0.data(), ia1.data(), (size_t)M * 4) == 0) &&
                (memcmp(peel0.data(), peel1.data(), (size_t)M * 64 * 2) == 0);
      if (!ok) {
        fprintf(stderr, "  [FAIL] NOWRITE_A bit mismatch at M=%d K=%d hid_a=%u! rc=%d rs=%d ak=%d ssq=%d amx=%d ap=%d ia=%d peel=%d\n",
                M, K, (unsigned)hid_a,
                memcmp(rc0, rc1, 32) == 0, memcmp(rs0, rs1, 32) == 0,
                memcmp(&ak0, &ak1, sizeof(ak0) - sizeof(ak0.pad_meta)) == 0,
                (int)ssq_ok,
                memcmp(amx0.data(), amx1.data(), (size_t)M * 4) == 0,
                memcmp(ap0.data(), ap1.data(), ab) == 0,
                memcmp(ia0.data(), ia1.data(), (size_t)M * 4) == 0,
                memcmp(peel0.data(), peel1.data(), (size_t)M * 64 * 2) == 0);
        exit(1);
      }

      CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc));
      CUDA_CHECK(cudaFree(d_c0)); CUDA_CHECK(cudaFree(d_s0));
      CUDA_CHECK(cudaFree(d_ssq0)); CUDA_CHECK(cudaFree(d_amax0));
      CUDA_CHECK(cudaFree(d_ssq1)); CUDA_CHECK(cudaFree(d_amax1));
      CUDA_CHECK(cudaFree(d_ia0)); CUDA_CHECK(cudaFree(d_ia1));
      CUDA_CHECK(cudaFree(d_ap0)); CUDA_CHECK(cudaFree(d_ap1));
      CUDA_CHECK(cudaFree(d_peel0)); CUDA_CHECK(cudaFree(d_peel1));
      CUDA_CHECK(cudaFree(d_rc0)); CUDA_CHECK(cudaFree(d_rs0));
      CUDA_CHECK(cudaFree(d_rc1)); CUDA_CHECK(cudaFree(d_rs1));
      CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_mcnt));
      CUDA_CHECK(cudaFree(d_nqp)); CUDA_CHECK(cudaFree(d_nqc));
      CUDA_CHECK(cudaFree(d_ak0)); CUDA_CHECK(cudaFree(d_ak1));
    }
    printf("  [PASS] NOWRITE_A K=%4d across M={32,512,1536,1680,2056,3072}: 0 bit diffs in roots/keys/A'/inv_alpha/peel!\n", K);
    CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb)); CUDA_CHECK(cudaFree(d_fbt));
  }

  // End-to-end lazy hit reconstruction + zk-pow proof test under PEARL_NOWRITE_A=1 (M=512, N=1280, K=5120)
  {
    const int M = 512, N = 1280, K = 5120;
    const size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8), uec = (size_t)M * (K / 32);
    const size_t bb = (size_t)N * K, bsc = (size_t)N * (K / 8);
    uint8_t bound32[32];
    pearl_v4_compute_bound(target32, 4, 128, K, bound32);

    std::vector<__nv_bfloat16> hB(bb);
    for (auto& x : hB) x = __float2bfloat16(dist(rng));
    std::vector<uint8_t> hA_fp8(ab), hA_sc(uec);
    for (size_t i = 0; i < ab; ++i) hA_fp8[i] = f32_to_e4m3_host(dist(rng) * 32.0f);
    for (size_t i = 0; i < uec; ++i) hA_sc[i] = uint8_t(121 + (i % 7));

    __nv_bfloat16 *dB_bf16, *dB_peel, *dA_peel, *dD_out;
    uint8_t *dA_fp8, *dA_sc, *d_ap, *d_bp, *d_fa, *d_fb, *d_fbt;
    int8_t *d_bc, *d_snap_ac, *d_ac_lazy;
    uint16_t *d_bs, *d_ue_pad, *d_snap_as, *d_as_lazy;
    float *d_bssq, *d_bamax, *d_assq, *d_aamax, *d_ia, *d_ib, *d_assq_l, *d_aamax_l;
    uint32_t *d_kb, *d_hb, *d_bnd, *d_rbc, *d_rbs, *d_rac, *d_ras, *d_scr;
    pearl::DeviceAKeys* d_ak;
    pearl::HitRecord* d_hit;

    size_t ml = (std::max(ab, bb) + 1023) / 1024;
    size_t mls = (std::max(asc, bsc) * 2 + 1023) / 1024;
    CUDA_CHECK(cudaMalloc(&dB_bf16, bb * 2)); CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
    CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2)); CUDA_CHECK(cudaMalloc(&dD_out, (size_t)M * N * 2));
    CUDA_CHECK(cudaMalloc(&dA_fp8, ab)); CUDA_CHECK(cudaMalloc(&dA_sc, uec));
    CUDA_CHECK(cudaMalloc(&d_ap, ab)); CUDA_CHECK(cudaMalloc(&d_bp, bb));
    CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fbt, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_bc, bb)); CUDA_CHECK(cudaMalloc(&d_snap_ac, ab)); CUDA_CHECK(cudaMalloc(&d_ac_lazy, ab));
    CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2)); CUDA_CHECK(cudaMalloc(&d_ue_pad, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_as_lazy, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_bssq, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
    CUDA_CHECK(cudaMalloc(&d_assq, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax, M * 4));
    CUDA_CHECK(cudaMalloc(&d_assq_l, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax_l, M * 4));
    CUDA_CHECK(cudaMalloc(&d_ia, M * 4)); CUDA_CHECK(cudaMalloc(&d_ib, N * 4));
    CUDA_CHECK(cudaMalloc(&d_kb, 32)); CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
    CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
    CUDA_CHECK(cudaMalloc(&d_rac, 32)); CUDA_CHECK(cudaMalloc(&d_ras, 32));
    CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
    CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
    CUDA_CHECK(cudaMallocHost(&d_hit, sizeof(pearl::HitRecord)));
    memset(d_hit, 0, sizeof(pearl::HitRecord));

    CUDA_CHECK(cudaMemcpy(dB_bf16, hB.data(), bb * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), uec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, key_b, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

    pearl::launch_prequant_bf16(dB_bf16, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
    pearl::launch_merkle_roots_pair_1024(d_bc, bb, d_bs, bsc * 2, d_kb, d_scr, d_rbc, d_rbs, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
    CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
    pearl_v4_operand_digest(h_rbc, h_rbs, key_b, hb);
    pearl_v4_seed_b(hb, key_b, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
    CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
    pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
    pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0, d_fbt);
    pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                              d_bp, nullptr, d_ib, dB_peel, N, K, 0);

    // NOWRITE_A path: write_codes=false, noisy_quant_from_fp8, snapshot raw (dA_fp8, d_ue_pad) on hit!
    const uint8_t hid_a = pearl::select_a_hash_id(M, K, false);
    pearl::launch_prequant_row_fp8_merkle(dA_fp8, dA_sc, nullptr, nullptr, d_assq, d_aamax,
                                          d_ka, d_scr, d_rac, d_ras, M, K, 0,
                                          d_sb, hid_a, 4, d_ak, nullptr, /*write_codes=*/false);
    pearl::launch_noisy_quant_from_fp8(dA_fp8, dA_sc, d_assq, d_aamax, d_ak->noise_key_a,
                                       d_fa, d_fbt, d_ap, nullptr, d_ia, dA_peel, M, K, 0, true);
    CUDA_CHECK(cudaMemcpyAsync(d_ue_pad, dA_sc, uec, cudaMemcpyDeviceToDevice, 0));
    pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_out,
                                   M, N, K, d_ak, d_hb, d_bnd, 0x80000001u, 0, d_hit,
                                   d_snap_ac, reinterpret_cast<const int8_t*>(dA_fp8),
                                   d_snap_as, d_ue_pad, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!d_hit->found || (d_hit->nonce_id & 0x80000000u) == 0u) {
      fprintf(stderr, "  [FAIL] NOWRITE_A lazy-hit test expected hit with raw-fp8 nonce bit!\n");
      exit(1);
    }

    // Lazily reconstruct exact (codes, scales) from snapshotted raw FP8/UE8M0!
    pearl::launch_prequant_row_fp8(reinterpret_cast<const uint8_t*>(d_snap_ac),
                                   reinterpret_cast<const uint8_t*>(d_snap_as),
                                   d_ac_lazy, d_as_lazy, d_assq_l, d_aamax_l, M, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int8_t> h_ac(ab), h_bc(bb);
    std::vector<uint16_t> h_as(asc), h_bs(bsc);
    CUDA_CHECK(cudaMemcpy(h_ac.data(), d_ac_lazy, ab, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_as.data(), d_as_lazy, asc * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));

    PearlV4ProofRequest req{};
    req.proposed_header76 = proposed76; req.ancestor_headers = parent108;
    req.num_ancestors = 1; req.ancestor_index = 0;
    req.m = M; req.n = N; req.k = K; req.r = 32;
    req.hash_id_a = static_cast<uint8_t>(d_hit->hash_id_a);
    req.hash_id_b = pearl::kHashId1024;
    req.tile_rows = 4; req.tile_cols = 128;
    req.tile_row_idx = d_hit->tile_row; req.tile_col_idx = d_hit->tile_col;
    req.a_codes = h_ac.data(); req.a_scales = h_as.data();
    req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
    req.run_zk_prove_test = run_zk ? 1 : 0;
    char *b64 = nullptr, *err = nullptr;
    int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
    if (rc != 0) {
      fprintf(stderr, "  [FAIL] NOWRITE_A lazy hit zk-pow verify failed: %s\n", err ? err : "(null)");
      exit(1);
    }
    pearl_v4_free_string(b64);
    printf("  [PASS] NOWRITE_A lazy hit reconstruction %dx%dx%d (hid_a=%u) zk-pow%s VERIFIED!\n",
           M, N, K, (unsigned)d_hit->hash_id_a, run_zk ? "+PLONKY2" : "");

    CUDA_CHECK(cudaFree(dB_bf16)); CUDA_CHECK(cudaFree(dB_peel));
    CUDA_CHECK(cudaFree(dA_peel)); CUDA_CHECK(cudaFree(dD_out));
    CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc));
    CUDA_CHECK(cudaFree(d_ap)); CUDA_CHECK(cudaFree(d_bp));
    CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb)); CUDA_CHECK(cudaFree(d_fbt));
    CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_snap_ac)); CUDA_CHECK(cudaFree(d_ac_lazy));
    CUDA_CHECK(cudaFree(d_bs)); CUDA_CHECK(cudaFree(d_ue_pad));
    CUDA_CHECK(cudaFree(d_snap_as)); CUDA_CHECK(cudaFree(d_as_lazy));
    CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax));
    CUDA_CHECK(cudaFree(d_assq)); CUDA_CHECK(cudaFree(d_aamax));
    CUDA_CHECK(cudaFree(d_assq_l)); CUDA_CHECK(cudaFree(d_aamax_l));
    CUDA_CHECK(cudaFree(d_ia)); CUDA_CHECK(cudaFree(d_ib));
    CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
    CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs));
    CUDA_CHECK(cudaFree(d_rac)); CUDA_CHECK(cudaFree(d_ras));
    CUDA_CHECK(cudaFree(d_scr)); CUDA_CHECK(cudaFree(d_ak)); CUDA_CHECK(cudaFreeHost(d_hit));
  }

  CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_sb)); CUDA_CHECK(cudaFree(d_nkb));
}

static void test_wave_a_cat4_split4_bit_exact_and_zk(bool run_zk) {
  printf("\n=== Test 7: Wave A cat4 TOA wq_b split4 (N=32768, K=1280) Bit-Exact BF16 + Lottery + ZK ===\n");
  constexpr int N_SLICE = 8192, N = 4 * N_SLICE, K = 1280;
  const int test_ms[2] = {512, 3072};
  const uint32_t nbits = 0x1e0fffff;
  uint8_t parent108[108], proposed76[76];
  make_linked_headers(nbits, parent108, proposed76);
  uint8_t key_a[32], key_b[32], target32[32], bound32[32];
  pearl_v4_key_a(proposed76, key_a);
  pearl_v4_key_b(parent108, key_b);
  pearl_v4_nbits_to_target(nbits, target32);
  pearl_v4_compute_bound(target32, 4, 128, K, bound32);

  std::mt19937 rng(20260402);
  std::normal_distribution<float> dist(0.0f, 0.25f);
  const size_t bb = (size_t)N * K, bsc = (size_t)N * (K / 8);
  std::vector<__nv_bfloat16> hB(bb);
  for (auto& x : hB) x = __float2bfloat16(dist(rng));

  __nv_bfloat16 *dB_bf16, *dB_peel;
  int8_t* d_bc;
  uint16_t* d_bs;
  float *d_bssq, *d_bamax, *d_ib;
  uint8_t *d_bp, *d_fa, *d_fb, *d_fbt;
  uint32_t *d_ka, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rbc, *d_rbs, *d_scr;
  size_t ml = (bb + 1023) / 1024, mls = (bsc * 2 + 1023) / 1024;
  CUDA_CHECK(cudaMalloc(&dB_bf16, bb * 2)); CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
  CUDA_CHECK(cudaMalloc(&d_bc, bb)); CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2));
  CUDA_CHECK(cudaMalloc(&d_bssq, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
  CUDA_CHECK(cudaMalloc(&d_ib, N * 4)); CUDA_CHECK(cudaMalloc(&d_bp, bb));
  CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fbt, (size_t)K * 32));
  CUDA_CHECK(cudaMalloc(&d_ka, 32)); CUDA_CHECK(cudaMalloc(&d_kb, 32));
  CUDA_CHECK(cudaMalloc(&d_sb, 32)); CUDA_CHECK(cudaMalloc(&d_nkb, 32));
  CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
  CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
  CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
  CUDA_CHECK(cudaMemcpy(dB_bf16, hB.data(), bb * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ka, key_a, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_kb, key_b, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

  pearl::launch_prequant_bf16(dB_bf16, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
  pearl::launch_merkle_roots_pair_1024(d_bc, bb, d_bs, bsc * 2, d_kb, d_scr, d_rbc, d_rbs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
  CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
  pearl_v4_operand_digest(h_rbc, h_rbs, key_b, hb);
  pearl_v4_seed_b(hb, key_b, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
  CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
  pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
  pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0, d_fbt);
  pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                            d_bp, nullptr, d_ib, dB_peel, N, K, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<int8_t> h_bc(bb);
  std::vector<uint16_t> h_bs(bsc);
  CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));

  for (int M : test_ms) {
    const size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8), uec = (size_t)M * (K / 32);
    std::vector<uint8_t> hA_fp8(ab), hA_sc(uec);
    for (size_t i = 0; i < ab; ++i) hA_fp8[i] = f32_to_e4m3_host(dist(rng) * 32.0f);
    for (size_t i = 0; i < uec; ++i) hA_sc[i] = uint8_t(121 + (i % 7));

    uint8_t *dA_fp8, *dA_sc, *d_ap;
    int8_t *d_snap_ac, *d_ac_lazy;
    uint16_t *d_ue_pad, *d_snap_as, *d_as_lazy;
    float *d_assq, *d_aamax, *d_ia, *d_assq_l, *d_aamax_l;
    __nv_bfloat16 *dA_peel, *dD_mono, *dD_s4[4];
    uint32_t *d_rac, *d_ras;
    pearl::DeviceAKeys* d_ak;
    pearl::HitRecord *d_hit_m, *d_hit_4;

    CUDA_CHECK(cudaMalloc(&dA_fp8, ab)); CUDA_CHECK(cudaMalloc(&dA_sc, uec)); CUDA_CHECK(cudaMalloc(&d_ap, ab));
    CUDA_CHECK(cudaMalloc(&d_snap_ac, ab)); CUDA_CHECK(cudaMalloc(&d_ac_lazy, ab));
    CUDA_CHECK(cudaMalloc(&d_ue_pad, asc * 2)); CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_as_lazy, asc * 2));
    CUDA_CHECK(cudaMalloc(&d_assq, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax, M * 4));
    CUDA_CHECK(cudaMalloc(&d_assq_l, M * 4)); CUDA_CHECK(cudaMalloc(&d_aamax_l, M * 4));
    CUDA_CHECK(cudaMalloc(&d_ia, M * 4)); CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2));
    CUDA_CHECK(cudaMalloc(&dD_mono, (size_t)M * N * 2));
    for (int s = 0; s < 4; ++s) CUDA_CHECK(cudaMalloc(&dD_s4[s], (size_t)M * N_SLICE * 2));
    CUDA_CHECK(cudaMalloc(&d_rac, 32)); CUDA_CHECK(cudaMalloc(&d_ras, 32));
    CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
    CUDA_CHECK(cudaMallocHost(&d_hit_m, sizeof(pearl::HitRecord)));
    CUDA_CHECK(cudaMallocHost(&d_hit_4, sizeof(pearl::HitRecord)));
    memset(d_hit_m, 0, sizeof(pearl::HitRecord));
    memset(d_hit_4, 0, sizeof(pearl::HitRecord));
    CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), uec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ue_pad, hA_sc.data(), uec, cudaMemcpyHostToDevice));

    const uint8_t hid_a = pearl::select_a_hash_id(M, K, false);
    pearl::launch_prequant_row_fp8_merkle(dA_fp8, dA_sc, nullptr, nullptr, d_assq, d_aamax,
                                          d_ka, d_scr, d_rac, d_ras, M, K, 0,
                                          d_sb, hid_a, 4, d_ak, nullptr, /*write_codes=*/false);
    pearl::launch_noisy_quant_from_fp8(dA_fp8, dA_sc, d_assq, d_aamax, d_ak->noise_key_a,
                                       d_fa, d_fbt, d_ap, nullptr, d_ia, dA_peel, M, K, 0, true);
    pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_mono,
                                   M, N, K, d_ak, d_hb, d_bnd, 1u, 0u, d_hit_m,
                                   nullptr, nullptr, nullptr, nullptr, 0);
    pearl::launch_infer_gemm_sm121_split4(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib,
                                          dD_s4[0], dD_s4[1], dD_s4[2], dD_s4[3],
                                          N_SLICE, N_SLICE, M, N, K, d_ak, d_hb, d_bnd,
                                          0x80000002u, 0u, d_hit_4,
                                          d_snap_ac, reinterpret_cast<const int8_t*>(dA_fp8),
                                          d_snap_as, d_ue_pad, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_mono((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(h_mono.data(), dD_mono, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
    size_t mism = 0;
    for (int s = 0; s < 4; ++s) {
      std::vector<uint16_t> h_s((size_t)M * N_SLICE);
      CUDA_CHECK(cudaMemcpy(h_s.data(), dD_s4[s], (size_t)M * N_SLICE * 2, cudaMemcpyDeviceToHost));
      for (int r = 0; r < M; ++r) {
        const uint16_t* rm = h_mono.data() + (size_t)r * N + (size_t)s * N_SLICE;
        const uint16_t* rs = h_s.data() + (size_t)r * N_SLICE;
        for (int c = 0; c < N_SLICE; ++c) if (rs[c] != rm[c]) ++mism;
      }
    }
    if (mism != 0 || !d_hit_4->found) {
      fprintf(stderr, "  [FAIL] cat4 split4 %dx%dx%d mism=%zu found=%u\n", M, N, K, mism, d_hit_4->found);
      exit(1);
    }

    pearl::launch_prequant_row_fp8(reinterpret_cast<const uint8_t*>(d_snap_ac),
                                   reinterpret_cast<const uint8_t*>(d_snap_as),
                                   d_ac_lazy, d_as_lazy, d_assq_l, d_aamax_l, M, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> h_ac(ab);
    std::vector<uint16_t> h_as(asc);
    CUDA_CHECK(cudaMemcpy(h_ac.data(), d_ac_lazy, ab, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_as.data(), d_as_lazy, asc * 2, cudaMemcpyDeviceToHost));

    PearlV4ProofRequest req{};
    req.proposed_header76 = proposed76; req.ancestor_headers = parent108;
    req.num_ancestors = 1; req.ancestor_index = 0;
    req.m = M; req.n = N; req.k = K; req.r = 32;
    req.hash_id_a = static_cast<uint8_t>(d_hit_4->hash_id_a);
    req.hash_id_b = pearl::kHashId1024;
    req.tile_rows = 4; req.tile_cols = 128;
    req.tile_row_idx = d_hit_4->tile_row; req.tile_col_idx = d_hit_4->tile_col;
    req.a_codes = h_ac.data(); req.a_scales = h_as.data();
    req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
    req.run_zk_prove_test = (run_zk && M == 512) ? 1 : 0;
    char *b64 = nullptr, *err = nullptr;
    int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
    if (rc != 0) {
      fprintf(stderr, "  [FAIL] cat4 split4 %dx%dx%d zk-pow verify failed: %s\n", M, N, K, err ? err : "(null)");
      exit(1);
    }
    pearl_v4_free_string(b64);
    printf("  [PASS] cat4 split4 %4dx%dx%d (NOWRITE_A, hid_a=%u): 0 BF16 bit diffs, zk-pow%s VERIFIED!\n",
           M, N, K, (unsigned)d_hit_4->hash_id_a, (run_zk && M == 512) ? "+PLONKY2" : "");

    CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc)); CUDA_CHECK(cudaFree(d_ap));
    CUDA_CHECK(cudaFree(d_snap_ac)); CUDA_CHECK(cudaFree(d_ac_lazy));
    CUDA_CHECK(cudaFree(d_ue_pad)); CUDA_CHECK(cudaFree(d_snap_as)); CUDA_CHECK(cudaFree(d_as_lazy));
    CUDA_CHECK(cudaFree(d_assq)); CUDA_CHECK(cudaFree(d_aamax));
    CUDA_CHECK(cudaFree(d_assq_l)); CUDA_CHECK(cudaFree(d_aamax_l));
    CUDA_CHECK(cudaFree(d_ia)); CUDA_CHECK(cudaFree(dA_peel)); CUDA_CHECK(cudaFree(dD_mono));
    for (int s = 0; s < 4; ++s) CUDA_CHECK(cudaFree(dD_s4[s]));
    CUDA_CHECK(cudaFree(d_rac)); CUDA_CHECK(cudaFree(d_ras));
    CUDA_CHECK(cudaFree(d_ak)); CUDA_CHECK(cudaFreeHost(d_hit_m)); CUDA_CHECK(cudaFreeHost(d_hit_4));
  }

  CUDA_CHECK(cudaFree(dB_bf16)); CUDA_CHECK(cudaFree(dB_peel));
  CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_bs));
  CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax)); CUDA_CHECK(cudaFree(d_ib));
  CUDA_CHECK(cudaFree(d_bp)); CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb)); CUDA_CHECK(cudaFree(d_fbt));
  CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_sb));
  CUDA_CHECK(cudaFree(d_nkb)); CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
  CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs)); CUDA_CHECK(cudaFree(d_scr));
}

static void test_wave_b_decode_bn32_bit_exact_and_zk(bool run_zk) {
  const char* bn32_env = getenv("PEARL_DEC_BN32");
  printf("\n=== Test 8: Wave B Decode GEMM (PEARL_DEC_BN32=%s) Bit-Exact vs Infer Ref + Lottery + ZK ===\n",
         bn32_env ? bn32_env : "default");
  const int dec_shapes[2][2] = {{8192, 1280}, {5120, 2048}};
  const char* dec_names[2] = {"wq_b", "wo_b"};
  const int dec_ms[4] = {4, 8, 12, 16};
  std::mt19937 rng(20260403);
  std::normal_distribution<float> dist(0.0f, 0.25f);

  for (int ds = 0; ds < 2; ++ds) {
    const int N = dec_shapes[ds][0], K = dec_shapes[ds][1];
    const uint32_t nbits = 0x1e0fffff;
    uint8_t parent108[108], proposed76[76];
    make_linked_headers(nbits, parent108, proposed76);
    uint8_t ka_h[32], kb_h[32], target32[32], bound32[32];
    pearl_v4_key_a(proposed76, ka_h);
    pearl_v4_key_b(parent108, kb_h);
    pearl_v4_nbits_to_target(nbits, target32);
    pearl_v4_compute_bound(target32, 4, 128, K, bound32);

    size_t bb = (size_t)N * K, bsc = (size_t)N * (K / 8);
    size_t ml = (bb + 1023) / 1024, mls = (bsc * 2 + 1023) / 1024;
    std::vector<__nv_bfloat16> hB(bb);
    for (auto& x : hB) x = __float2bfloat16(dist(rng));

    __nv_bfloat16 *dB_bf16, *dB_peel;
    int8_t* d_bc;
    uint16_t* d_bs;
    float *d_bssq, *d_bamax, *d_ib;
    uint8_t *d_bp, *d_fa, *d_fb, *d_fbt;
    uint32_t *d_ka, *d_kb, *d_sb, *d_nkb, *d_hb, *d_bnd, *d_rbc, *d_rbs, *d_scr;
    CUDA_CHECK(cudaMalloc(&dB_bf16, bb * 2)); CUDA_CHECK(cudaMalloc(&dB_peel, (size_t)N * 64 * 2));
    CUDA_CHECK(cudaMalloc(&d_bc, bb)); CUDA_CHECK(cudaMalloc(&d_bs, bsc * 2));
    CUDA_CHECK(cudaMalloc(&d_bssq, N * 4)); CUDA_CHECK(cudaMalloc(&d_bamax, N * 4));
    CUDA_CHECK(cudaMalloc(&d_ib, N * 4)); CUDA_CHECK(cudaMalloc(&d_bp, bb));
    CUDA_CHECK(cudaMalloc(&d_fa, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fb, (size_t)K * 32)); CUDA_CHECK(cudaMalloc(&d_fbt, (size_t)K * 32));
    CUDA_CHECK(cudaMalloc(&d_ka, 32)); CUDA_CHECK(cudaMalloc(&d_kb, 32));
    CUDA_CHECK(cudaMalloc(&d_sb, 32)); CUDA_CHECK(cudaMalloc(&d_nkb, 32));
    CUDA_CHECK(cudaMalloc(&d_hb, 32)); CUDA_CHECK(cudaMalloc(&d_bnd, 32));
    CUDA_CHECK(cudaMalloc(&d_rbc, 32)); CUDA_CHECK(cudaMalloc(&d_rbs, 32));
    CUDA_CHECK(cudaMalloc(&d_scr, 2 * (ml + mls) * 32));
    CUDA_CHECK(cudaMemcpy(dB_bf16, hB.data(), bb * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ka, ka_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kb, kb_h, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bnd, bound32, 32, cudaMemcpyHostToDevice));

    pearl::launch_prequant_bf16(dB_bf16, d_bc, d_bs, d_bssq, d_bamax, N, K, 0);
    pearl::launch_merkle_roots_pair_1024(d_bc, bb, d_bs, bsc * 2, d_kb, d_scr, d_rbc, d_rbs, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
    CUDA_CHECK(cudaMemcpy(h_rbc, d_rbc, 32, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rbs, d_rbs, 32, cudaMemcpyDeviceToHost));
    pearl_v4_operand_digest(h_rbc, h_rbs, kb_h, hb);
    pearl_v4_seed_b(hb, kb_h, K, 32, N, pearl::kHashId1024, 128, sb, nkb);
    CUDA_CHECK(cudaMemcpy(d_hb, hb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sb, sb, 32, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nkb, nkb, 32, cudaMemcpyHostToDevice));
    pearl::launch_generate_noise_lines(d_nkb, 0, 1, d_fa, K, 0);
    pearl::launch_generate_noise_lines(d_nkb, 1, 1, d_fb, K, 0, d_fbt);
    pearl::launch_noisy_quant(d_bc, d_bs, d_bssq, d_bamax, d_nkb, 1, d_fb, d_fa,
                              d_bp, nullptr, d_ib, dB_peel, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int8_t> h_bc(bb);
    std::vector<uint16_t> h_bs(bsc);
    CUDA_CHECK(cudaMemcpy(h_bc.data(), d_bc, bb, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bs.data(), d_bs, bsc * 2, cudaMemcpyDeviceToHost));

    for (int M : dec_ms) {
      const size_t ab = (size_t)M * K, asc = (size_t)M * (K / 8), uec = (size_t)M * (K / 32);
      const uint8_t hid_a = pearl::select_a_hash_id(M, K, /*is_decode=*/true);
      std::vector<uint8_t> hA_fp8(ab), hA_sc(uec);
      for (size_t i = 0; i < ab; ++i) hA_fp8[i] = f32_to_e4m3_host(dist(rng) * 32.0f);
      for (size_t i = 0; i < uec; ++i) hA_sc[i] = uint8_t(121 + (i % 7));

      uint8_t *dA_fp8, *dA_sc, *d_ap;
      int8_t *d_ac, *d_snap_ac;
      uint16_t *d_as, *d_snap_as;
      float* d_ia;
      __nv_bfloat16 *dA_peel, *dD_dec, *dD_ref;
      pearl::DeviceAKeys* d_ak;
      pearl::HitRecord *d_hit_dec, *d_hit_ref;
      pearl::DecodeStats *h_ds, *d_ds;

      CUDA_CHECK(cudaMalloc(&dA_fp8, ab)); CUDA_CHECK(cudaMalloc(&dA_sc, uec));
      CUDA_CHECK(cudaMalloc(&d_ap, ab)); CUDA_CHECK(cudaMalloc(&d_ac, ab)); CUDA_CHECK(cudaMalloc(&d_snap_ac, ab));
      CUDA_CHECK(cudaMalloc(&d_as, asc * 2)); CUDA_CHECK(cudaMalloc(&d_snap_as, asc * 2));
      CUDA_CHECK(cudaMalloc(&d_ia, M * 4)); CUDA_CHECK(cudaMalloc(&dA_peel, (size_t)M * 64 * 2));
      CUDA_CHECK(cudaMalloc(&dD_dec, (size_t)M * N * 2)); CUDA_CHECK(cudaMalloc(&dD_ref, (size_t)M * N * 2));
      CUDA_CHECK(cudaMalloc(&d_ak, sizeof(pearl::DeviceAKeys)));
      CUDA_CHECK(cudaMallocHost(&d_hit_dec, sizeof(pearl::HitRecord)));
      CUDA_CHECK(cudaMallocHost(&d_hit_ref, sizeof(pearl::HitRecord)));
      CUDA_CHECK(cudaHostAlloc(&h_ds, sizeof(pearl::DecodeStats), cudaHostAllocMapped));
      CUDA_CHECK(cudaHostGetDevicePointer(&d_ds, h_ds, 0));
      memset(d_hit_dec, 0, sizeof(pearl::HitRecord));
      memset(d_hit_ref, 0, sizeof(pearl::HitRecord));
      memset(h_ds, 0, sizeof(pearl::DecodeStats));
      CUDA_CHECK(cudaMemcpy(dA_fp8, hA_fp8.data(), ab, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dA_sc, hA_sc.data(), uec, cudaMemcpyHostToDevice));

      pearl::launch_decode_prep_a_fp8(dA_fp8, dA_sc, d_ac, d_as, d_ka, d_sb, d_fa, d_fbt,
                                      d_ak, d_ap, d_ia, dA_peel, M, K, 0,
                                      /*f_b_tiled_t=*/true, d_scr, d_ds, hid_a);
      pearl::launch_decode_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_dec,
                                      M, N, K, d_ak, d_hb, d_bnd, 55u, d_hit_dec,
                                      d_snap_ac, d_ac, d_snap_as, d_as, d_ds, 0);
      pearl::launch_infer_gemm_sm121(d_ap, d_bp, dA_peel, dB_peel, d_ia, d_ib, dD_ref,
                                     M, N, K, d_ak, d_hb, d_bnd, 1u, 55u, d_hit_ref,
                                     nullptr, nullptr, nullptr, nullptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint16_t> h_dec((size_t)M * N), h_ref((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(h_dec.data(), dD_dec, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_ref.data(), dD_ref, (size_t)M * N * 2, cudaMemcpyDeviceToHost));
      size_t mism = 0;
      for (size_t i = 0; i < h_dec.size(); ++i) if (h_dec[i] != h_ref[i]) ++mism;
      if (mism != 0 || !d_hit_dec->found) {
        fprintf(stderr, "  [FAIL] decode %s M=%d (%dx%d): bf16_mism=%zu found=%u\n",
                dec_names[ds], M, N, K, mism, d_hit_dec->found);
        exit(1);
      }

      std::vector<int8_t> h_ac(ab);
      std::vector<uint16_t> h_as(asc);
      CUDA_CHECK(cudaMemcpy(h_ac.data(), d_snap_ac, ab, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_as.data(), d_snap_as, asc * 2, cudaMemcpyDeviceToHost));
      PearlV4ProofRequest req{};
      req.proposed_header76 = proposed76; req.ancestor_headers = parent108;
      req.num_ancestors = 1; req.ancestor_index = 0;
      req.m = M; req.n = N; req.k = K; req.r = 32;
      req.hash_id_a = static_cast<uint8_t>(d_hit_dec->hash_id_a);
      req.hash_id_b = pearl::kHashId1024;
      req.tile_rows = 4; req.tile_cols = 128;
      req.tile_row_idx = d_hit_dec->tile_row; req.tile_col_idx = d_hit_dec->tile_col;
      req.a_codes = h_ac.data(); req.a_scales = h_as.data();
      req.b_codes = h_bc.data(); req.b_scales = h_bs.data();
      req.run_zk_prove_test = (run_zk && M == 4) ? 1 : 0;
      char *b64 = nullptr, *err = nullptr;
      int rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      if (rc != 0) {
        fprintf(stderr, "  [FAIL] decode %s M=%d zk-pow verify failed: %s\n", dec_names[ds], M, err ? err : "(null)");
        exit(1);
      }
      pearl_v4_free_string(b64);
      printf("  [PASS] DECODE %s M=%2d (%dx%d, hid_a=%u): 0 BF16 bit diffs vs infer_gemm, zk-pow%s VERIFIED!\n",
             dec_names[ds], M, N, K, (unsigned)d_hit_dec->hash_id_a, (run_zk && M == 4) ? "+PLONKY2" : "");

      CUDA_CHECK(cudaFree(dA_fp8)); CUDA_CHECK(cudaFree(dA_sc)); CUDA_CHECK(cudaFree(d_ap));
      CUDA_CHECK(cudaFree(d_ac)); CUDA_CHECK(cudaFree(d_snap_ac));
      CUDA_CHECK(cudaFree(d_as)); CUDA_CHECK(cudaFree(d_snap_as));
      CUDA_CHECK(cudaFree(d_ia)); CUDA_CHECK(cudaFree(dA_peel));
      CUDA_CHECK(cudaFree(dD_dec)); CUDA_CHECK(cudaFree(dD_ref));
      CUDA_CHECK(cudaFree(d_ak)); CUDA_CHECK(cudaFreeHost(d_hit_dec)); CUDA_CHECK(cudaFreeHost(d_hit_ref));
      CUDA_CHECK(cudaFreeHost(h_ds));
    }

    CUDA_CHECK(cudaFree(dB_bf16)); CUDA_CHECK(cudaFree(dB_peel));
    CUDA_CHECK(cudaFree(d_bc)); CUDA_CHECK(cudaFree(d_bs));
    CUDA_CHECK(cudaFree(d_bssq)); CUDA_CHECK(cudaFree(d_bamax)); CUDA_CHECK(cudaFree(d_ib));
    CUDA_CHECK(cudaFree(d_bp)); CUDA_CHECK(cudaFree(d_fa)); CUDA_CHECK(cudaFree(d_fb)); CUDA_CHECK(cudaFree(d_fbt));
    CUDA_CHECK(cudaFree(d_ka)); CUDA_CHECK(cudaFree(d_kb)); CUDA_CHECK(cudaFree(d_sb));
    CUDA_CHECK(cudaFree(d_nkb)); CUDA_CHECK(cudaFree(d_hb)); CUDA_CHECK(cudaFree(d_bnd));
    CUDA_CHECK(cudaFree(d_rbc)); CUDA_CHECK(cudaFree(d_rbs)); CUDA_CHECK(cudaFree(d_scr));
  }
}

int main(int argc, char** argv) {
  bool run_zk = (argc > 1 && strcmp(argv[1], "--zk") == 0);
  test_merkle_gpu_vs_rust();
  test_idle_mine_and_verify_zk(run_zk);
  test_infer_peel_and_verify();
  test_infer_wqb_row_fp8_and_bench();
  test_infer_shared_w13_swiglu();
  test_v02_fused_prequant_merkle_and_decode_graph();
  test_wave_a_nowrite_a_bit_exact_and_zk(run_zk);
  test_wave_a_cat4_split4_bit_exact_and_zk(run_zk);
  test_wave_b_decode_bn32_bit_exact_and_zk(run_zk);
  bench_idle_throughput(run_zk);
  printf("\nALL TESTS PASSED!\n");
  return 0;
}
