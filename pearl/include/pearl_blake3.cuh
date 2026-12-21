#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace pearl {

// BLAKE3 IV and domain separation flags (matching pearl-blake3/src/hasher.rs)
static constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

constexpr uint32_t B3F_CHUNK_START = 1u;
constexpr uint32_t B3F_CHUNK_END = 2u;
constexpr uint32_t B3F_PARENT = 4u;
constexpr uint32_t B3F_ROOT = 8u;
constexpr uint32_t B3F_KEYED_HASH = 16u;
constexpr uint32_t B3F_SINGLE_BLOCK_KEYED = B3F_CHUNK_START | B3F_CHUNK_END | B3F_ROOT | B3F_KEYED_HASH;  // 27

__device__ __host__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
#ifdef __CUDA_ARCH__
  return __funnelshift_r(x, x, n);
#else
  return (x >> n) | (x << (32u - n));
#endif
}

__device__ __host__ __forceinline__ void b3_g(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d,
                                              uint32_t mx, uint32_t my) {
  a = a + b + mx;
  d = rotr32(d ^ a, 16u);
  c = c + d;
  b = rotr32(b ^ c, 12u);
  a = a + b + my;
  d = rotr32(d ^ a, 8u);
  c = c + d;
  b = rotr32(b ^ c, 7u);
}

__device__ __host__ __forceinline__ void b3_round(uint32_t v[16], const uint32_t m[16]) {
  b3_g(v[0], v[4], v[8],  v[12], m[0],  m[1]);
  b3_g(v[1], v[5], v[9],  v[13], m[2],  m[3]);
  b3_g(v[2], v[6], v[10], v[14], m[4],  m[5]);
  b3_g(v[3], v[7], v[11], v[15], m[6],  m[7]);
  b3_g(v[0], v[5], v[10], v[15], m[8],  m[9]);
  b3_g(v[1], v[6], v[11], v[12], m[10], m[11]);
  b3_g(v[2], v[7], v[8],  v[13], m[12], m[13]);
  b3_g(v[3], v[4], v[9],  v[14], m[14], m[15]);
}

__device__ __host__ __forceinline__ void b3_permute(uint32_t m[16]) {
  uint32_t t[16];
  t[0]  = m[2];  t[1]  = m[6];  t[2]  = m[3];  t[3]  = m[10];
  t[4]  = m[7];  t[5]  = m[0];  t[6]  = m[4];  t[7]  = m[13];
  t[8]  = m[1];  t[9]  = m[11]; t[10] = m[12]; t[11] = m[5];
  t[12] = m[9];  t[13] = m[14]; t[14] = m[15]; t[15] = m[8];
#pragma unroll
  for (int i = 0; i < 16; ++i) m[i] = t[i];
}

__device__ __host__ __forceinline__ void blake3_compress(
    const uint32_t cv[8], const uint32_t block_words[16],
    uint64_t counter, uint32_t block_len, uint32_t flags, uint32_t out[8]) {
  uint32_t v[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
      (uint32_t)(counter & 0xFFFFFFFFull), (uint32_t)(counter >> 32),
      block_len, flags};
  uint32_t m[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) m[i] = block_words[i];

  b3_round(v, m); b3_permute(m);
  b3_round(v, m); b3_permute(m);
  b3_round(v, m); b3_permute(m);
  b3_round(v, m); b3_permute(m);
  b3_round(v, m); b3_permute(m);
  b3_round(v, m); b3_permute(m);
  b3_round(v, m);

#pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

// Hash a short message (<= 64 bytes) with BLAKE3 (unkeyed if key == nullptr, else keyed).
__device__ __host__ __forceinline__ void blake3_hash_short(
    const uint8_t* data, uint32_t len, const uint32_t* key_words, uint32_t out[8]) {
  uint32_t m[16] = {};
  for (uint32_t i = 0; i < len; ++i) {
    m[i >> 2] |= uint32_t(data[i]) << ((i & 3u) * 8u);
  }
  uint32_t iv[8] = {
      0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
      0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
  const uint32_t* cv = key_words ? key_words : iv;
  const uint32_t flags = B3F_CHUNK_START | B3F_CHUNK_END | B3F_ROOT | (key_words ? B3F_KEYED_HASH : 0u);
  blake3_compress(cv, m, 0ull, len, flags, out);
}

// Hash a message of 65..128 bytes (2 blocks, single chunk) with keyed BLAKE3.
__device__ __host__ __forceinline__ void blake3_hash_2blocks_keyed(
    const uint8_t* data, uint32_t len, const uint32_t key_words[8], uint32_t out[8]) {
  uint32_t m0[16] = {}, m1[16] = {};
  for (uint32_t i = 0; i < 64u; ++i) {
    m0[i >> 2] |= uint32_t(data[i]) << ((i & 3u) * 8u);
  }
  for (uint32_t i = 64u; i < len; ++i) {
    uint32_t j = i - 64u;
    m1[j >> 2] |= uint32_t(data[i]) << ((j & 3u) * 8u);
  }
  uint32_t cv[8];
  blake3_compress(key_words, m0, 0ull, 64u, B3F_KEYED_HASH | B3F_CHUNK_START, cv);
  blake3_compress(cv, m1, 0ull, len - 64u, B3F_KEYED_HASH | B3F_CHUNK_END | B3F_ROOT, out);
}

// Subkey derivation matching zk-pow/src/v4/api/transcript.rs:
//   subkey(label, parent) = blake3_digest(label, parent)
__device__ __host__ __forceinline__ void pearl_subkey(
    const char* label, uint32_t label_len, const uint32_t* parent_key, uint32_t out[8]) {
  blake3_hash_short(reinterpret_cast<const uint8_t*>(label), label_len, parent_key, out);
}

}  // namespace pearl
