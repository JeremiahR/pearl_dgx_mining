#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace pearl {

// Pair-interleaved F_self N-permutation for m16n8k32 NoisyQuant:
// Maps each 16-column tile {0..15} -> {0,1,4,5,8,9,12,13, 2,3,6,7,10,11,14,15}
// so thread (g, t) receives 4 contiguous columns {4t, 4t+1, 4t+2, 4t+3} across
// its two m16n8k32 tiles — eliminating warp shuffles for the 4-element strip coin.
__host__ __device__ __forceinline__ constexpr int nq_perm_f_row(int fr) {
  return (fr & ~15) | ((fr & 6) << 1) | ((fr & 8) >> 2) | (fr & 1);
}

#if defined(__CUDACC__)

// ============================================================================
// 1. NoisyQuant Strip State & Branchless 4-Way SWAR Round-and-Strip
//    Ported from Pearl noisy_quant/_quantization_ops.py:143-213, 345-351
//    100% bit-exact with Blackwell strip_g = (0.08, 0.10), kStripSmallRms = 8.0,
//    kStripExpOffset = 9, kE4M3Bias = 7.
// ============================================================================

// Pack a row's strip state from its scaled RMS `s = __fmul_rn(alpha, l2)`:
//   - bytes 0..1: strip bound `|e4m3(g_strip * s)|` (bits 6..0, <= 0x7F)
//   - bytes 2..3: safe exponent | 1 `(((exp_unbiased & 0xF) << 3) | 1)`
// Note: `s` MUST be `alpha * l2` (NOT `beta`). Prefer the 2-arg overload
// `nq_pack_strip_state(alpha, l2)` when both `alpha` and `l2` are in hand.
__device__ __forceinline__ uint32_t nq_pack_strip_state(float s) {
  uint32_t state;
  asm("{\n\t"
      ".reg .f32 g, w;\n\t"
      ".reg .b32 b, e, m;\n\t"
      ".reg .b16 h;\n\t"
      ".reg .pred p;\n\t"
      "setp.lt.f32 p, %1, 0f41000000;\n\t"      // s < 8.0f (kStripSmallRms)
      "selp.f32 g, 0f3DCCCCCD, 0f3DA3D70A, p;\n\t"  // 0.10f : 0.08f
      "mul.rn.f32 w, g, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 h, w, w;\n\t"
      "cvt.u32.u16 m, h;\n\t"
      "and.b32 m, m, 0x7F;\n\t"
      "mov.b32 b, %1;\n\t"
      "bfe.u32 e, b, 23, 8;\n\t"
      "sub.u32 e, e, 129;\n\t"                  // 127 + kStripExpOffset(9) - kE4M3Bias(7)
      "and.b32 e, e, 0xF;\n\t"
      "shl.b32 e, e, 3;\n\t"
      "or.b32 e, e, 1;\n\t"
      "shl.b32 e, e, 16;\n\t"
      "or.b32 m, m, e;\n\t"
      "mul.lo.u32 %0, m, 0x0101;\n\t"
      "}"
      : "=r"(state)
      : "f"(s));
  return state;
}

__device__ __forceinline__ uint32_t nq_pack_strip_state(float alpha, float l2) {
  return nq_pack_strip_state(__fmul_rn(alpha, l2));
}

// Replicate `nq_pack_strip_state`'s bound (byte 0) and exp_or_1 (byte 2) across all 4 byte lanes.
__device__ __forceinline__ void nq_unpack_strip_words(
    uint32_t strip_state, uint32_t& sb_x4, uint32_t& se_x4) {
  asm("prmt.b32 %0, %1, %1, 0x0000;" : "=r"(sb_x4) : "r"(strip_state));
  asm("prmt.b32 %0, %1, %1, 0x2222;" : "=r"(se_x4) : "r"(strip_state));
}

// Branchless 4-way SWAR E4M3 quantization + stochastic strip rewrite with explicit coin word.
// `coin_bits` is `__float_as_uint(x_col0)` of the aligned 4-column group:
//   coin passes iff `((coin_bits >> 8) & 0x7F) < 112` <=> `((~coin_bits) & 0x7000) != 0`.
// `sb_x4` has `bound` (<= 0x7F) replicated in all 4 bytes; `se_x4` has `exp_or_1` in all 4 bytes.
__device__ __forceinline__ uint32_t nq_round_and_strip_x4_coin(
    float x0, float x1, float x2, float x3,
    uint32_t coin_bits, uint32_t sb_x4, uint32_t se_x4) {
  uint32_t out;
  asm("{\n\t"
      ".reg .b16 l, h;\n\t"
      ".reg .b32 w, t, cm, m, k, d;\n\t"
      ".reg .pred p;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n\t"
      "mov.b32 w, {l, h};\n\t"
      "not.b32 t, %5;\n\t"
      "and.b32 t, t, 0x7000;\n\t"
      "setp.ne.u32 p, t, 0;\n\t"
      "selp.b32 cm, %6, 0, p;\n\t"
      "or.b32 m, w, 0x80808080;\n\t"
      "sub.u32 t, m, cm;\n\t"
      "prmt.b32 k, t, t, 0xBA98;\n\t"
      "and.b32 d, w, 0x87878787;\n\t"
      "or.b32 d, d, %7;\n\t"
      "lop3.b32 %0, d, w, k, 0xD8;\n\t"
      "}"
      : "=r"(out)
      : "f"(x0), "f"(x1), "f"(x2), "f"(x3), "r"(coin_bits), "r"(sb_x4), "r"(se_x4));
  return out;
}

// Branchless 4-way SWAR E4M3 quantization + stochastic strip rewrite for 4 contiguous
// columns `{x0, x1, x2, x3}` where `x0` is column 0 of the aligned 4-element coin group.
__device__ __forceinline__ uint32_t nq_round_and_strip_x4(
    float x0, float x1, float x2, float x3, uint32_t sb_x4, uint32_t se_x4) {
  return nq_round_and_strip_x4_coin(x0, x1, x2, x3, __float_as_uint(x0), sb_x4, se_x4);
}

// ============================================================================
// 2. Exact 1-Step Newton Reciprocal + Magic-Bias f32x2 PreQuant + SWAR Abs-Max
//    Ported from Pearl pre_quant/_kernel.py:26-93 and
//    tensor_hash_plus_stats/_block_stats.py:75-163
// ============================================================================

// Exact fp32 reciprocal of a finite normal BF16 scale (bit-identical to `__frcp_rn(sc)`):
// an 8-bit-significand normal scale's reciprocal lies >= ~2^-8 ulp from any fp32 midpoint,
// well beyond one Newton step's ~2^-45 relative error.
__device__ __forceinline__ float ptx_rcp_newton_bf16_scale(float sc) {
  float inv;
  asm("{\n\t"
      ".reg .f32 r, e;\n\t"
      "rcp.approx.ftz.f32 r, %1;\n\t"
      "neg.f32 e, %1;\n\t"
      "fma.rn.f32 e, e, r, 0f3F800000;\n\t"
      "fma.rn.f32 %0, r, e, r;\n\t"
      "}"
      : "=f"(inv)
      : "f"(sc));
  return inv;
}

// Paired 8-element prequant scales + 1-step Newton reciprocals:
// Floors each `amax` at protocol `min_amax = 2^-100` (`0f0D800000`) so all-zero
// blocks match `pearl_ops.cu` (`scale = bf16_rtne(2^-100 / 127) = 0x0A01`, finite normal).
__device__ __forceinline__ void ptx_prequant_scale_pair(
    float amax0, float amax1,
    uint16_t& s0, uint16_t& s1, float& inv0, float& inv1) {
  uint32_t sc_pair;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("{\n\t"
      ".reg .f32 a0, a1, p0, p1;\n\t"
      ".reg .b64 pa, pk, pp;\n\t"
      "max.f32 a0, %1, 0f0D800000;\n\t"
      "max.f32 a1, %2, 0f0D800000;\n\t"
      "mov.b64 pa, {a0, a1};\n\t"
      "mov.b64 pk, 0x3C0102043C010204;\n\t"  // {rn(1/127), rn(1/127)}
      "mul.rn.f32x2 pp, pa, pk;\n\t"
      "mov.b64 {p0, p1}, pp;\n\t"
      "cvt.rn.bf16x2.f32 %0, p1, p0;\n\t"
      "}"
      : "=r"(sc_pair)
      : "f"(amax0), "f"(amax1));
#else
  const float a0 = fmaxf(amax0, 7.888609052210118e-31f);  // 2^-100
  const float a1 = fmaxf(amax1, 7.888609052210118e-31f);
  const float p0 = __fmul_rn(a0, __uint_as_float(0x3C010204u));
  const float p1 = __fmul_rn(a1, __uint_as_float(0x3C010204u));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(sc_pair) : "f"(p1), "f"(p0));
#endif
  s0 = uint16_t(sc_pair & 0xFFFFu);
  s1 = uint16_t(sc_pair >> 16);
  inv0 = ptx_rcp_newton_bf16_scale(__uint_as_float(sc_pair << 16));
  inv1 = ptx_rcp_newton_bf16_scale(__uint_as_float(sc_pair & 0xFFFF0000u));
}

// Quantize 4 fp32 values `v0..v3` with `inv_sc` into 4 packed signed int8 bytes via
// paired `mul.rn.f32x2` + magic-bias `add.rn.f32x2` (`1.5 * 2^23 = 0x4B400000`) + 3x `prmt`.
// Bit-exact with `clamp(rint(v * inv_sc), -127, 127)` for all valid prequant blocks
// (since `|v * inv_sc| <= 127 * (1 + 2^-8) < 127.5`, and `+-0.0f` maps to `0x00`).
__device__ __forceinline__ uint32_t ptx_quant4_magic_f32x2(
    float v0, float v1, float v2, float v3, float inv_sc) {
  uint32_t packed;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm("{\n\t"
      ".reg .b32 a0, a1, b0, b1;\n\t"
      ".reg .b64 xa, xb, ii, mm;\n\t"
      "mov.b64 xa, {%1, %2};\n\t"
      "mov.b64 xb, {%3, %4};\n\t"
      "mov.b64 ii, {%5, %5};\n\t"
      "mov.b64 mm, 0x4B4000004B400000;\n\t"
      "mul.rn.f32x2 xa, xa, ii;\n\t"
      "mul.rn.f32x2 xb, xb, ii;\n\t"
      "add.rn.f32x2 xa, xa, mm;\n\t"
      "add.rn.f32x2 xb, xb, mm;\n\t"
      "mov.b64 {a0, a1}, xa;\n\t"
      "mov.b64 {b0, b1}, xb;\n\t"
      "prmt.b32 a0, a0, a1, 0x0040;\n\t"
      "prmt.b32 b0, b0, b1, 0x0040;\n\t"
      "prmt.b32 %0, a0, b0, 0x5410;\n\t"
      "}"
      : "=r"(packed)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(inv_sc));
#else
  const uint32_t a0 = __float_as_uint(__fadd_rn(__fmul_rn(v0, inv_sc), 12582912.0f));
  const uint32_t a1 = __float_as_uint(__fadd_rn(__fmul_rn(v1, inv_sc), 12582912.0f));
  const uint32_t b0 = __float_as_uint(__fadd_rn(__fmul_rn(v2, inv_sc), 12582912.0f));
  const uint32_t b1 = __float_as_uint(__fadd_rn(__fmul_rn(v3, inv_sc), 12582912.0f));
  const uint32_t p01 = __byte_perm(a0, a1, 0x0040u);
  const uint32_t p23 = __byte_perm(b0, b1, 0x0040u);
  packed = __byte_perm(p01, p23, 0x5410u);
#endif
  return packed;
}

// Quantize an 8-element block `v[8]` with `inv_sc` into `(p_lo, p_hi)` and exact integer
// sum-of-squares `b_ssq = sum(q_i^2)` via 2x `dp4a.s32.s32`.
__device__ __forceinline__ void ptx_quant8_magic_f32x2(
    const float v[8], float inv_sc,
    uint32_t& p_lo, uint32_t& p_hi, uint32_t& b_ssq) {
  p_lo = ptx_quant4_magic_f32x2(v[0], v[1], v[2], v[3], inv_sc);
  p_hi = ptx_quant4_magic_f32x2(v[4], v[5], v[6], v[7], inv_sc);
  int s = __dp4a(static_cast<int>(p_lo), static_cast<int>(p_lo), 0);
  s = __dp4a(static_cast<int>(p_hi), static_cast<int>(p_hi), s);
  b_ssq = static_cast<uint32_t>(s);
}

// SWAR max(|int8|) over 4 packed signed bytes using native prmt sign-extend + s16x2 ops.
__device__ __forceinline__ uint32_t ptx_i8x4_absmax(uint32_t p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 p0, p1, mx, mn, nmn, o, ab, sh, h;\n\t"
      "prmt.b32 p0, %1, 0, 0x9180;\n\t"
      "prmt.b32 p1, %1, 0, 0xB3A2;\n\t"
      "max.s16x2 mx, p0, p1;\n\t"
      "min.s16x2 mn, p0, p1;\n\t"
      "xor.b32 nmn, mn, 0xFFFFFFFF;\n\t"
      "mov.b32 o, 0x00010001;\n\t"
      "add.s16x2 nmn, nmn, o;\n\t"
      "max.s16x2 ab, mx, nmn;\n\t"
      "shr.b32 sh, ab, 16;\n\t"
      "max.s16x2 h, ab, sh;\n\t"
      "and.b32 %0, h, 0xFFFF;\n\t"
      "}"
      : "=r"(out)
      : "r"(p));
  return out;
#else
  int q0 = int(int8_t(p & 0xFFu));
  int q1 = int(int8_t((p >> 8) & 0xFFu));
  int q2 = int(int8_t((p >> 16) & 0xFFu));
  int q3 = int(int8_t(p >> 24));
  int m0 = max(q0 < 0 ? -q0 : q0, q1 < 0 ? -q1 : q1);
  int m1 = max(q2 < 0 ? -q2 : q2, q3 < 0 ? -q3 : q3);
  return uint32_t(max(m0, m1));
#endif
}

// SWAR max(|int8|) over an 8-element group `(p_lo, p_hi)` (one negate for all 8 bytes).
__device__ __forceinline__ uint32_t ptx_group_absmax_q(uint32_t p_lo, uint32_t p_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 p0, p1, p2, p3, mx0, mx1, mx, mn0, mn1, mn, nmn, o, ab, sh, h;\n\t"
      "prmt.b32 p0, %1, 0, 0x9180;\n\t"
      "prmt.b32 p1, %1, 0, 0xB3A2;\n\t"
      "prmt.b32 p2, %2, 0, 0x9180;\n\t"
      "prmt.b32 p3, %2, 0, 0xB3A2;\n\t"
      "max.s16x2 mx0, p0, p1;\n\t"
      "max.s16x2 mx1, p2, p3;\n\t"
      "max.s16x2 mx, mx0, mx1;\n\t"
      "min.s16x2 mn0, p0, p1;\n\t"
      "min.s16x2 mn1, p2, p3;\n\t"
      "min.s16x2 mn, mn0, mn1;\n\t"
      "xor.b32 nmn, mn, 0xFFFFFFFF;\n\t"
      "mov.b32 o, 0x00010001;\n\t"
      "add.s16x2 nmn, nmn, o;\n\t"
      "max.s16x2 ab, mx, nmn;\n\t"
      "shr.b32 sh, ab, 16;\n\t"
      "max.s16x2 h, ab, sh;\n\t"
      "and.b32 %0, h, 0xFFFF;\n\t"
      "}"
      : "=r"(out)
      : "r"(p_lo), "r"(p_hi));
  return out;
#else
  return max(ptx_i8x4_absmax(p_lo), ptx_i8x4_absmax(p_hi));
#endif
}

// ============================================================================
// 3. Vectorized Noise-Line Generation (dp4a + branchless isqrt + bf16x2 + quad)
//    Ported from Pearl noisy_quant/_quantization_ops.py:408-531
//    100% bit-exact with `generate_noise_line_32` in pearl_ops.cu:1953-1980.
// ============================================================================

// `acc + sum(((b & 0x7F) + 1)^2)` over the 4 bytes of `w` (`mag` in [1, 128], no byte carry).
__device__ __forceinline__ uint32_t ptx_noise_ssq_dp4a(uint32_t w, uint32_t acc = 0u) {
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 m;\n\t"
      "and.b32 m, %1, 0x7F7F7F7F;\n\t"
      "add.u32 m, m, 0x01010101;\n\t"
      "dp4a.u32.u32 %0, m, m, %2;\n\t"
      "}"
      : "=r"(out)
      : "r"(w), "r"(acc));
  return out;
}

// Branchless exact `rndb(8192.0f / rndb(float(isqrt(ssq * 1024))))` for `ssq` in [32, 524288].
__device__ __forceinline__ float ptx_noise_line_scale(uint32_t ssq) {
  const float v = __uint2float_rn(ssq << 10);
  float scale;
  asm("{\n\t"
      ".reg .f32 s, up, nv, d, rr, rcp, sf;\n\t"
      ".reg .b16 rh, sh;\n\t"
      ".reg .b32 ru, su;\n\t"
      ".reg .pred p;\n\t"
      "sqrt.approx.ftz.f32 s, %1;\n\t"
      "cvt.rmi.f32.f32 s, s;\n\t"
      "neg.f32 nv, %1;\n\t"
      "add.f32 up, s, 0f3F800000;\n\t"
      "fma.rn.f32 d, up, up, nv;\n\t"
      "setp.le.f32 p, d, 0f00000000;\n\t"
      "selp.f32 s, up, s, p;\n\t"
      "fma.rn.f32 d, s, s, nv;\n\t"
      "setp.gt.f32 p, d, 0f00000000;\n\t"
      "@p add.f32 s, s, 0fBF800000;\n\t"
      "cvt.rn.bf16.f32 rh, s;\n\t"
      "cvt.u32.u16 ru, rh;\n\t"
      "shl.b32 ru, ru, 16;\n\t"
      "mov.b32 rr, ru;\n\t"
      "rcp.approx.ftz.f32 rcp, rr;\n\t"
      "mul.rn.f32 sf, rcp, 0f46000000;\n\t"  // 8192.0f
      "cvt.rn.bf16.f32 sh, sf;\n\t"
      "cvt.u32.u16 su, sh;\n\t"
      "shl.b32 su, su, 16;\n\t"
      "mov.b32 %0, su;\n\t"
      "}"
      : "=f"(scale)
      : "f"(v));
  return scale;
}

__device__ __forceinline__ uint32_t ptx_splat_f32_to_bf16x2(float x) {
  uint32_t s2;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s2) : "f"(x));
  return s2;
}

__device__ __forceinline__ uint32_t ptx_noise_line_scale_bf16x2(uint32_t ssq) {
  return ptx_splat_f32_to_bf16x2(ptx_noise_line_scale(ssq));
}

// Convert one byte pair of BLAKE3 digest word `w` (`SEL == 0x1100` -> bytes 0..1,
// `SEL == 0x3322` -> bytes 2..3) to packed `bf16x2` `rndb(xs[i] * scale)`.
template <uint32_t SEL>
__device__ __forceinline__ uint32_t ptx_noise_pair_bf16x2(uint32_t w, uint32_t s_bf16x2) {
  static_assert(SEL == 0x1100u || SEL == 0x3322u, "SEL must be 0x1100 or 0x3322");
  uint32_t out;
  if constexpr (SEL == 0x1100u) {
    asm("{\n\t"
        ".reg .b32 u, mg, v, k;\n\t"
        "prmt.b32 u, %1, 0, 0x1100;\n\t"
        "lop3.b32 mg, u, 0x007F007F, 0x43004300, 0xEA;\n\t"
        "mov.b32 k, 0x42FE42FE;\n\t"
        "sub.rn.bf16x2 v, mg, k;\n\t"
        "lop3.b32 v, v, 0x80008000, u, 0x78;\n\t"
        "mul.rn.bf16x2 %0, v, %2;\n\t"
        "}"
        : "=r"(out)
        : "r"(w), "r"(s_bf16x2));
  } else {
    asm("{\n\t"
        ".reg .b32 u, mg, v, k;\n\t"
        "prmt.b32 u, %1, 0, 0x3322;\n\t"
        "lop3.b32 mg, u, 0x007F007F, 0x43004300, 0xEA;\n\t"
        "mov.b32 k, 0x42FE42FE;\n\t"
        "sub.rn.bf16x2 v, mg, k;\n\t"
        "lop3.b32 v, v, 0x80008000, u, 0x78;\n\t"
        "mul.rn.bf16x2 %0, v, %2;\n\t"
        "}"
        : "=r"(out)
        : "r"(w), "r"(s_bf16x2));
  }
  return out;
}

// Convert 4 BLAKE3 digest bytes in `w` to 4 packed E4M3 bytes using splatted `s_bf16x2`.
__device__ __forceinline__ uint32_t ptx_noise_word_to_e4m3x4(uint32_t w, uint32_t s_bf16x2) {
  const uint32_t p01 = ptx_noise_pair_bf16x2<0x1100u>(w, s_bf16x2);
  const uint32_t p23 = ptx_noise_pair_bf16x2<0x3322u>(w, s_bf16x2);
  const float f0 = __uint_as_float(p01 << 16);
  const float f1 = __uint_as_float(p01 & 0xFFFF0000u);
  const float f2 = __uint_as_float(p23 << 16);
  const float f3 = __uint_as_float(p23 & 0xFFFF0000u);
  uint32_t out;
  asm("{\n\t"
      ".reg .b16 l, h;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n\t"
      "mov.b32 %0, {l, h};\n\t"
      "}"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
  return out;
}

// Single-thread vectorized noise-line decode from 8 BLAKE3 digest words (zero `int xs[32]` array).
__device__ __forceinline__ void ptx_generate_noise_line_32_fast(
    const uint32_t digest[8], uint8_t* out32) {
  uint32_t ssq = ptx_noise_ssq_dp4a(digest[0], 0u);
  ssq = ptx_noise_ssq_dp4a(digest[1], ssq);
  ssq = ptx_noise_ssq_dp4a(digest[2], ssq);
  ssq = ptx_noise_ssq_dp4a(digest[3], ssq);
  ssq = ptx_noise_ssq_dp4a(digest[4], ssq);
  ssq = ptx_noise_ssq_dp4a(digest[5], ssq);
  ssq = ptx_noise_ssq_dp4a(digest[6], ssq);
  ssq = ptx_noise_ssq_dp4a(digest[7], ssq);
  const uint32_t s_bf16x2 = ptx_noise_line_scale_bf16x2(ssq);
  uint32_t* dst = reinterpret_cast<uint32_t*>(out32);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[i] = ptx_noise_word_to_e4m3x4(digest[i], s_bf16x2);
  }
}

// 4-lane cooperative noise-line decode directly from quad-lane BLAKE3 outputs:
//   - `out_lo = digest[lane4]`     -> E4M3 bytes `[lane4*4 .. lane4*4 + 3]`
//   - `out_hi = digest[lane4 + 4]` -> E4M3 bytes `[16 + lane4*4 .. 16 + lane4*4 + 3]`
// Caller MUST ensure all 32 warp lanes enter converged (width-4 butterfly shuffles).
// Writes two coalesced 16B waves (`dst[lane4]` and `dst[lane4 + 4]`) with zero extra shuffles.
__device__ __forceinline__ void ptx_decode_prep_e_from_b3_words_quad(
    uint32_t out_lo, uint32_t out_hi, uint8_t* out32) {
  const uint32_t lane4 = uint32_t(threadIdx.x) & 3u;
  uint32_t ssq = ptx_noise_ssq_dp4a(out_lo, 0u);
  ssq = ptx_noise_ssq_dp4a(out_hi, ssq);
  ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, 1, 4);
  ssq += __shfl_xor_sync(0xFFFFFFFFu, ssq, 2, 4);
  const uint32_t s_bf16x2 = ptx_noise_line_scale_bf16x2(ssq);
  const uint32_t e_lo = ptx_noise_word_to_e4m3x4(out_lo, s_bf16x2);
  const uint32_t e_hi = ptx_noise_word_to_e4m3x4(out_hi, s_bf16x2);
  uint32_t* dst = reinterpret_cast<uint32_t*>(out32);
  dst[lane4] = e_lo;
  dst[lane4 + 4u] = e_hi;
}

// ============================================================================
// 4. Blackwell Sync/Counter Primitives, Packed BF16 Abs-Max, and Fast SiLU
//    Ported from Pearl _utils/_ptx.py and down_rows/_kernel.py
// ============================================================================

__device__ __forceinline__ uint32_t ptx_atom_add_acq_rel_u32(uint32_t* addr, uint32_t val = 1u) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(addr), "r"(val)
               : "memory");
  return old;
}

__device__ __forceinline__ int32_t ptx_ld_acquire_s32(const int32_t* addr) {
  int32_t v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
               : "=r"(v)
               : "l"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ int32_t ptx_ld_relaxed_s32(const int32_t* addr) {
  int32_t v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];"
               : "=r"(v)
               : "l"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void ptx_nanosleep(uint32_t ns) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("nanosleep.u32 %0;" : : "r"(ns) : "memory");
#else
  (void)ns;
#endif
}

// `acc = max(acc, |v|)` per BF16 lane (`acc` initialized to 0u stays non-negative, NaN-free).
__device__ __forceinline__ uint32_t ptx_abs_max_bf16x2(uint32_t acc, uint32_t v) {
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 t;\n\t"
      "and.b32 t, %2, 0x7FFF7FFF;\n\t"
      "max.bf16x2 %0, %1, t;\n\t"
      "}"
      : "=r"(out)
      : "r"(acc), "r"(v));
  return out;
}

// Warp-wide amax of non-negative `bf16x2` abs-max words `m`, returned as fp32 bit pattern.
__device__ __forceinline__ uint32_t ptx_warp_amax_bf16x2_bits(uint32_t m) {
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 hi, m1, t;\n\t"
      "shr.b32 hi, %1, 16;\n\t"
      "max.bf16x2 m1, %1, hi;\n\t"
      "shl.b32 t, m1, 16;\n\t"
      "redux.sync.max.u32 %0, t, 0xffffffff;\n\t"
      "}"
      : "=r"(out)
      : "r"(m));
  return out;
}

// Exact libdevice-matching fp32 SiLU `g / (1 + exp(-g))` via fused `_EXP_P1` PTX
// (from down_rows/_kernel.py:93-110; skips tiny-divisor slow path since 1 + exp(-g) >= 1).
__device__ __forceinline__ float ptx_silu_f32(float g) {
  float out;
  asm("{\n\t"
      ".reg .b32 g0, n0, t0, j0;\n\t"
      ".reg .pred p0;\n\t"
      "mov.b32 g0, %1;\n\t"
      "neg.f32 n0, g0;\n\t"
      "fma.rn.ftz.f32 t0, n0, 0f3BBB989D, 0f3F000000;\n\t"
      "cvt.ftz.sat.f32.f32 t0, t0;\n\t"
      "fma.rm.ftz.f32 j0, t0, 0f437C0000, 0f4B400001;\n\t"
      "add.f32 t0, j0, 0fCB40007F;\n\t"
      "neg.f32 t0, t0;\n\t"
      "fma.rn.ftz.f32 t0, n0, 0f3FB8AA3B, t0;\n\t"
      "fma.rn.ftz.f32 t0, n0, 0f32A57060, t0;\n\t"
      "shl.b32 j0, j0, 23;\n\t"
      "ex2.approx.ftz.f32 t0, t0;\n\t"
      "fma.rn.f32 t0, t0, j0, 0f3F800000;\n\t"
      "setp.gt.f32 p0, t0, 0f7E800000;\n\t"
      "@p0 mul.f32 t0, t0, 0f3E800000;\n\t"
      "@p0 mul.f32 g0, g0, 0f3E800000;\n\t"
      "rcp.approx.ftz.f32 t0, t0;\n\t"
      "mul.f32 t0, g0, t0;\n\t"
      "mov.b32 %0, t0;\n\t"
      "}"
      : "=f"(out)
      : "f"(g));
  return out;
}

// Paired `bf16x2` SwiGLU: `bf16x2(silu(gate)) * up` (exact port of down_rows/_kernel.py:111-122).
__device__ __forceinline__ uint32_t ptx_silu_mul_bf16x2(uint32_t gate_bf16x2, uint32_t up_bf16x2) {
  uint32_t out;
  asm("{\n\t"
      ".reg .b32 g0, g1, n0, n1, t0, t1, j0, j1, s;\n\t"
      ".reg .pred p0, p1;\n\t"
      "shl.b32 g0, %1, 16;\n\t"
      "and.b32 g1, %1, 0xFFFF0000;\n\t"
      "neg.f32 n0, g0;\n\t"
      "fma.rn.ftz.f32 t0, n0, 0f3BBB989D, 0f3F000000;\n\t"
      "cvt.ftz.sat.f32.f32 t0, t0;\n\t"
      "fma.rm.ftz.f32 j0, t0, 0f437C0000, 0f4B400001;\n\t"
      "add.f32 t0, j0, 0fCB40007F;\n\t"
      "neg.f32 t0, t0;\n\t"
      "fma.rn.ftz.f32 t0, n0, 0f3FB8AA3B, t0;\n\t"
      "fma.rn.ftz.f32 t0, n0, 0f32A57060, t0;\n\t"
      "shl.b32 j0, j0, 23;\n\t"
      "ex2.approx.ftz.f32 t0, t0;\n\t"
      "fma.rn.f32 t0, t0, j0, 0f3F800000;\n\t"
      "setp.gt.f32 p0, t0, 0f7E800000;\n\t"
      "@p0 mul.f32 t0, t0, 0f3E800000;\n\t"
      "@p0 mul.f32 g0, g0, 0f3E800000;\n\t"
      "rcp.approx.ftz.f32 t0, t0;\n\t"
      "mul.f32 t0, g0, t0;\n\t"
      "neg.f32 n1, g1;\n\t"
      "fma.rn.ftz.f32 t1, n1, 0f3BBB989D, 0f3F000000;\n\t"
      "cvt.ftz.sat.f32.f32 t1, t1;\n\t"
      "fma.rm.ftz.f32 j1, t1, 0f437C0000, 0f4B400001;\n\t"
      "add.f32 t1, j1, 0fCB40007F;\n\t"
      "neg.f32 t1, t1;\n\t"
      "fma.rn.ftz.f32 t1, n1, 0f3FB8AA3B, t1;\n\t"
      "fma.rn.ftz.f32 t1, n1, 0f32A57060, t1;\n\t"
      "shl.b32 j1, j1, 23;\n\t"
      "ex2.approx.ftz.f32 t1, t1;\n\t"
      "fma.rn.f32 t1, t1, j1, 0f3F800000;\n\t"
      "setp.gt.f32 p1, t1, 0f7E800000;\n\t"
      "@p1 mul.f32 t1, t1, 0f3E800000;\n\t"
      "@p1 mul.f32 g1, g1, 0f3E800000;\n\t"
      "rcp.approx.ftz.f32 t1, t1;\n\t"
      "mul.f32 t1, g1, t1;\n\t"
      "cvt.rn.bf16x2.f32 s, t1, t0;\n\t"
      "mul.rn.bf16x2 %0, %2, s;\n\t"
      "}"
      : "=r"(out)
      : "r"(gate_bf16x2), "r"(up_bf16x2));
  return out;
}

#endif  // defined(__CUDACC__)

}  // namespace pearl
