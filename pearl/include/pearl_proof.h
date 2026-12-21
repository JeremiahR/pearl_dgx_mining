#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PearlV4ProofRequest {
  const uint8_t* proposed_header76;
  const uint8_t* ancestor_headers;  // num_ancestors * 108 bytes, parent first
  uint32_t num_ancestors;
  uint32_t ancestor_index;  // 0 = immediate parent
  uint32_t nbits_override;  // 0 = use proposed_header.nbits

  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint16_t r;
  uint8_t hash_id_a;
  uint8_t hash_id_b;
  uint32_t tile_rows;     // h
  uint32_t tile_cols;     // w
  uint32_t tile_row_idx;  // row_start = tile_row_idx * h
  uint32_t tile_col_idx;  // col_start = tile_col_idx * w

  const int8_t* a_codes;     // m * k
  const uint16_t* a_scales;  // m * (k / 8)
  const int8_t* b_codes;     // n * k
  const uint16_t* b_scales;  // n * (k / 8)

  uint8_t run_zk_prove_test;  // non-zero: run full Plonky2/Starky ZK prove+verify
} PearlV4ProofRequest;

int pearl_v4_key_a(const uint8_t* header76, uint8_t* out32);
int pearl_v4_key_b(const uint8_t* ancestor108, uint8_t* out32);
int pearl_v4_operand_digest(const uint8_t* values_root32, const uint8_t* scales_root32, const uint8_t* key32,
                            uint8_t* out32);
int pearl_v4_seed_b(const uint8_t* hb32, const uint8_t* key_b32, uint32_t k, uint16_t r, uint32_t n, uint8_t hash_id_b,
                    uint32_t w, uint8_t* out_seed_b32, uint8_t* out_noise_key_b32);
int pearl_v4_seed_a(const uint8_t* ha32, const uint8_t* seed_b32, const uint8_t* key_a32, uint32_t m, uint8_t hash_id_a,
                    uint32_t h, uint8_t* out_seed_a32, uint8_t* out_noise_key_a32, uint8_t* out_jackpot_key32);
int pearl_v4_compute_bound(const uint8_t* target32_le, uint32_t h, uint32_t w, uint32_t k, uint8_t* out_bound32_le);
uint32_t pearl_target_to_nbits(const uint8_t* target32_le);
int pearl_v4_nbits_to_target(uint32_t nbits, uint8_t* out_target32_le);
int pearl_v4_merkle_root(const uint8_t* data, size_t len, const uint8_t* key32, size_t chunk_len, uint8_t* out_root32);

int pearl_v4_build_and_verify_proof(const PearlV4ProofRequest* req, char** out_base64, char** out_err);
void pearl_v4_free_string(char* s);

typedef struct PearlV3ProofRequest {
  const uint8_t* header76;
  uint32_t cert_version;    // 3 = Salted (V3), <=2 = Legacy
  uint32_t nbits_override;  // 0 = use header.nbits, else share_bits
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint16_t rank;
  const int8_t* a_i8;           // m * k
  const int8_t* b_i8;           // n * k (row-major B^T)
  const uint32_t* row_indices;  // n_rows strictly increasing
  uint32_t n_rows;
  const uint32_t* col_indices;  // n_cols strictly increasing
  uint32_t n_cols;
  uint8_t run_zk_prove_test;    // non-zero: run full Plonky2 V2/V3 prove+verify
} PearlV3ProofRequest;

int pearl_v3_job_key(const uint8_t* header76, uint32_t k, uint16_t rank,
                     const uint32_t* row_offsets, uint32_t n_rows,
                     const uint32_t* col_offsets, uint32_t n_cols, uint8_t* out_job_key32);
int pearl_v3_derive_seeds(const uint8_t* job_key32, const uint8_t* raw_hash_a32, const uint8_t* raw_hash_b32,
                          uint32_t m, uint32_t n, uint32_t cert_version,
                          uint8_t* out_b_seed32, uint8_t* out_a_seed32);
int pearl_v3_compute_bound(const uint8_t* target32_le, uint32_t h, uint32_t w, uint32_t k, uint16_t rank,
                           uint8_t* out_bound32_le);
int pearl_v3_build_and_verify_proof(const PearlV3ProofRequest* req, char** out_base64, char** out_err);

#ifdef __cplusplus
}
#endif
