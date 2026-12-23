#!/usr/bin/env python3
"""Apply clean, idempotent Batched Certified FP8 LM Head + Wide Coded-Head GEMM patch onto ds41f-engine.

Implements two opt-in wide64 LM-head optimizations (default 0 -> zero extra VRAM, zero extra graph branches,
bit-identical to upstream):

  1. DSGB10_CERT_BATCH=1 (requires DSGB10_CERT=1):
     Extends Mia's bit-exact Certified FP8 LM Head from R <= 16 to ALL wide64 buckets (R = 20..64):
       - M-matched FP8->BF16 widened Tensor-Core coarse GEMM (dsk::gemm_fp8w_f32_wide: BM=32/64, BN=64)
       - Per-16-row-group certified mask (uint8_t mask[4 * kCertCtas], zero atomics, vectorized float4)
       - Skips redundant -INFINITY writes on pruned CTAs (sample.cu skips pruned CTAs via cert.mask)
       - Bit-exact sparse wide BF16X survivor pass (dsk::gemv_bf16x_rows_masked, KU=2 for G>=3, 97% spill cut)
       - Full Mode 0 (greedy), Mode 1 (untruncated Gumbel-max), and Mode 2 (top-p + exact fallback switch)
       - 100% CUDA-graph-capture safe (all kernels <= 48 KB SMEM, zero host syncs/allocs)

  2. DSGB10_WIDE_HEAD=1 (or =2):
     True Multi-Row Wide Coded BF16X Tensor-Core GEMM (dsk::gemm_bf16x_wide, BN=64, BK=64, 505 CTAs,
     zero register spills, per-stage FP32 partial accumulation, 4x less L2 activation traffic):
       - DSGB10_WIDE_HEAD=1: active for uncertified wide steps R >= 48 (-0.30 ms LM-head kernel only at R=64; <0.5% E2E; slower than LiveRG at R=20..48)
       - DSGB10_WIDE_HEAD=2: active for all uncertified wide steps R > 16
     (NOTE: DSGB10_CERT=1 was part of Build 6's C=1 +0.93 ms/step bundle; needs per-flag E2E ablation before prod.)

Targets:
  - engine/kernels/dsk.h
  - engine/kernels/gemv16.cu
  - engine/kernels/prefill.cu
  - engine/model/impl.h
  - engine/model/model.cu
  - engine/model/sample.cu
  - engine/model/spec.cu

Usage:
  python3 scripts/patch_ds41f_cert_batch.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import sys
from pathlib import Path

MARKER = "DSGB10_CERT_BATCH_V010"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx + 1} not found in {path}:\n{old[:300]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:300]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} (all {len(replacements)} anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied)")
    return "ok"


# ---- Code snippets injected into ds41f-engine ----

GEMV16_KERNELS_SNIPPET = r"""// DSGB10_CERT_BATCH_V010: bit-exact masked wide BF16X survivor kernel (R = 17..64, per-16-row-group mask)
// and zero-spill BN=64 BK=64 wide coded-head Tensor-Core GEMM (DSGB10_WIDE_HEAD=1).
template <int MT, int G>
__global__ void __launch_bounds__(512, 1) k_gemv16_rg_masked(const uint8_t* __restrict__ mask, uint8_t invert,
                                                             const int* __restrict__ M_ptr,
                                                             const __nv_bfloat16* __restrict__ x, int M,
                                                             const uint8_t* __restrict__ W, int N, int K,
                                                             float* __restrict__ yf, int wn, int wk) {
  constexpr int RB = kMaxRows;
  constexpr int KU = (G >= 3 ? 2 : 4);
  constexpr int VPS = 32;
  const int rows_cta = wn * 8 * MT;
  const int nctas = N / rows_cta;
  const int cta = blockIdx.x;
  pdl_wait();
  const int rows = M_ptr ? *M_ptr : M;
  uint32_t gmask = 0u;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    if (RB * q < rows) {
      const bool mset = mask[(size_t)q * nctas + cta] != 0;
      if (mset != (invert != 0)) gmask |= (1u << q);
    }
  }
  if (gmask == 0u) return;

  extern __shared__ float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = cta * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int rowb = 2 * K, P = rowb / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
  const uint32_t* hrow[MT];
  const size_t T = (size_t)(N / 8) * P;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
    srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
    hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
  }
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  int mg[G];
#pragma unroll
  for (int q = 0; q < G; ++q) mg[q] = min(RB, max(0, rows - RB * q));
  auto xp = [&](int q, int r) { return x + (size_t)(RB * q + r) * K + 8 * t; };

  float c[G][MT][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) c[q][i][0] = c[q][i][1] = c[q][i][2] = c[q][i][3] = 0.f;

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t ha[KU][MT], hb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&hv)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const uint32_t h = __ldg(hrow[i] + p + u);
          hv[u][i] = h;
          b[u][i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                              wrow[i] + (size_t)(p + u) * 256, srow[i] + (size_t)(p + u) * 128);
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&hv)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * VPS;
      uint4 w[MT];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        w[i] = b[u][i];
        const uint32_t h = hv[u][i];
        if ((int)h >= 0) w[i] = bf16x_dec(w[i].x, w[i].y, w[i].z, h);
      }
#pragma unroll
      for (int q = 0; q < G; ++q) {
        if (!((gmask >> q) & 1u)) continue;
        uint4 a = make_uint4(0, 0, 0, 0), a2 = a;
        if (g < mg[q]) a = __ldg(reinterpret_cast<const uint4*>(xp(q, g) + k0));
        if (g + 8 < mg[q]) a2 = __ldg(reinterpret_cast<const uint4*>(xp(q, g + 8) + k0));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma_bf16(c[q][i], a.x, a2.x, a.y, a2.y, w[i].x, w[i].y);
          mma_bf16(c[q][i], a.z, a2.z, a.w, a2.w, w[i].z, w[i].w);
        }
      }
    }
  };

  load(ba, ha, p0);
  pdl_launch_dependents();
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load(bb, hb, p + KU);
    comp(ba, ha, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, ha, p + 2 * KU);
    comp(bb, hb, p + KU);
  }
#pragma unroll
  for (int q = 0; q < G; ++q) {
    if (!((gmask >> q) & 1u)) continue;
    if (g < mg[q])
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][1];
      }
    if (g + 8 < mg[q])
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][3];
      }
    __syncthreads();
    for (int idx = threadIdx.x; idx < mg[q] * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, r = idx - m * rows_cta;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      yf[(size_t)(RB * q + m) * N + n_cta + r] = v;
    }
    __syncthreads();
  }
}

template <int BM, int NWN, int NI, int STAGES>
__global__ void __launch_bounds__(NWN * 32) k_gemm_bf16x_wide_bk64(const __nv_bfloat16* __restrict__ x, int M,
                                                                   const uint8_t* __restrict__ W, int N, int K,
                                                                   float* __restrict__ yf) {
  constexpr int BN = NWN * NI * 8;
  constexpr int MI = BM / 16;
  constexpr int NTH = NWN * 32;
  constexpr int BK = 64;
  const int KT = K / BK;
  const int P = K / 32;
  constexpr int STG = BM * 128;
  constexpr int ACH = (BM * 8 + NTH - 1) / NTH;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 31 & 3;
  const int n_cta = blockIdx.x * BN;
  const int n0 = n_cta + warp * (NI * 8);
  const size_t T = (size_t)(N / 8) * P;

  const uint8_t* wrow[NI];
  const uint8_t* srow[NI];
  const uint32_t* hrow[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
    srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
    hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
  }
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH], aval[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int idx = tid + j * NTH;
    aval[j] = idx < BM * 8;
    const int r = aval[j] ? (idx >> 3) : 0;
    const int c = aval[j] ? (idx & 7) : 0;
    aok[j] = aval[j] && (r < M);
    asrc[j] = reinterpret_cast<const uint8_t*>(x + (size_t)(aok[j] ? r : 0) * K + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }

  const uint32_t s_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  auto load_a = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      if (aval[j]) {
        const int n = aok[j] ? 16 : 0;
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(s0 + adst[j]),
                     "l"(asrc[j] + (size_t)kt * 128), "r"(n));
      }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_a(s, s);
    cp_async_commit();
  }

  uint4 wcur[2][NI], wnxt[2][NI];
  uint32_t hcur[2][NI], hnxt[2][NI];
  auto load_w2 = [&](uint4 (&wv)[2][NI], uint32_t (&hv)[2][NI], int kt) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int p = 2 * kt + q;
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        const uint32_t h = __ldg(hrow[i] + p);
        hv[q][i] = h;
        wv[q][i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                             wrow[i] + (size_t)p * 256, srow[i] + (size_t)p * 128);
      }
    }
  };
  load_w2(wcur, hcur, 0);

  for (int kt = 0; kt < KT; ++kt) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
    __syncthreads();
    const int nkt = kt + STAGES - 1;
    if (nkt < KT) load_a(nkt, nkt % STAGES);
    cp_async_commit();
    if (kt + 1 < KT) load_w2(wnxt, hnxt, kt + 1);

    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;

#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 wdec[NI];
#pragma unroll
      for (int i = 0; i < NI; ++i) {
        wdec[i] = wcur[q][i];
        if ((int)hcur[q][i] >= 0) wdec[i] = bf16x_dec(wdec[i].x, wdec[i].y, wdec[i].z, hcur[q][i]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int off0 = 16 * ((4 * q + t) ^ ((r0 & 1) << 2));
        const int off1 = 16 * ((4 * q + t) ^ ((r1 & 1) << 2));
        const uint4 a0 = *reinterpret_cast<const uint4*>(sa0 + r0 * 128 + off0);
        const uint4 a1 = *reinterpret_cast<const uint4*>(sa0 + r1 * 128 + off1);
#pragma unroll
        for (int i = 0; i < NI; ++i) {
          mma_bf16(part[mi][i], a0.x, a1.x, a0.y, a1.y, wdec[i].x, wdec[i].y);
          mma_bf16(part[mi][i], a0.z, a1.z, a0.w, a1.w, wdec[i].z, wdec[i].w);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];

#pragma unroll
    for (int q = 0; q < 2; ++q)
#pragma unroll
      for (int i = 0; i < NI; ++i) wcur[q][i] = wnxt[q][i], hcur[q][i] = hnxt[q][i];
  }
  asm volatile("cp.async.wait_group 0;\n");

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int col = n0 + 8 * i + 2 * t;
      if (r0 < M) *reinterpret_cast<float2*>(yf + (size_t)r0 * N + col) = make_float2(acc[mi][i][0], acc[mi][i][1]);
      if (r1 < M) *reinterpret_cast<float2*>(yf + (size_t)r1 * N + col) = make_float2(acc[mi][i][2], acc[mi][i][3]);
    }
  }
}

"""

GEMV16_LAUNCHERS_SNIPPET = r"""// DSGB10_CERT_BATCH_V010: host launchers for masked wide BF16X & BN=64 wide coded-head GEMM
void gemv_bf16x_rows_masked(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, GemvCfg cfg,
                            const uint8_t* mask, cudaStream_t st, uint8_t invert, const int* M_ptr) {
  if (M <= kMaxRows && !M_ptr) {
    gemv_bf16x_masked(x, M, X, N, K, yf, cfg, mask, st, invert, M_ptr, M > kLowRows);
    return;
  }
  if (M < 1 || M > 4 * kMaxRows || cfg.mt != 2 || cfg.wn * cfg.wk > 16 || K % 256)
    die("gemv_bf16x_rows_masked: unsupported call M=%d K=%d mt=%d", M, K, cfg.mt);
  const int rows_cta = cfg.wn * 8 * 2;
  if (N % rows_cta) die("gemv_bf16x_rows_masked: N=%d not a multiple of %d", N, rows_cta);
  const size_t smem = (size_t)cfg.wk * kMaxRows * rows_cta * sizeof(float);
  const int G = (M + kMaxRows - 1) / kMaxRows;
  switch (G) {
    case 2:
      launch_pdl(k_gemv16_rg_masked<2, 2>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, mask,
                 invert, M_ptr, x, M, X, N, K, yf, cfg.wn, cfg.wk);
      break;
    case 3:
      launch_pdl(k_gemv16_rg_masked<2, 3>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, mask,
                 invert, M_ptr, x, M, X, N, K, yf, cfg.wn, cfg.wk);
      break;
    case 4:
      launch_pdl(k_gemv16_rg_masked<2, 4>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, mask,
                 invert, M_ptr, x, M, X, N, K, yf, cfg.wn, cfg.wk);
      break;
    default: die("gemv_bf16x_rows_masked: unsupported G=%d (M=%d)", G, M);
  }
}

void gemm_bf16x_wide(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, cudaStream_t st) {
  if (M < 1 || M > 4 * kMaxRows || N % 64 || K % 64)
    die("gemm_bf16x_wide: unsupported call M=%d N=%d K=%d", M, N, K);
  if (M <= 16) {
    launch_pdl(k_gemm_bf16x_wide_bk64<16, 4, 2, 3>, dim3(N / 64), dim3(128), 3 * 16 * 128, st, true, x, M, X, N, K, yf);
  } else if (M <= 32) {
    launch_pdl(k_gemm_bf16x_wide_bk64<32, 4, 2, 3>, dim3(N / 64), dim3(128), 3 * 32 * 128, st, true, x, M, X, N, K, yf);
  } else if (M <= 48) {
    launch_pdl(k_gemm_bf16x_wide_bk64<48, 8, 1, 3>, dim3(N / 64), dim3(256), 3 * 48 * 128, st, true, x, M, X, N, K, yf);
  } else {
    launch_pdl(k_gemm_bf16x_wide_bk64<64, 8, 1, 3>, dim3(N / 64), dim3(256), 3 * 64 * 128, st, true, x, M, X, N, K, yf);
  }
}

"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to derived ds41f-engine directory")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    ds41f = Path(args.ds41f_dir).resolve()
    eng = ds41f / "engine"
    targets = [
        eng / "kernels" / "dsk.h",
        eng / "kernels" / "gemv16.cu",
        eng / "kernels" / "prefill.cu",
        eng / "model" / "impl.h",
        eng / "model" / "model.cu",
        eng / "model" / "sample.cu",
        eng / "model" / "spec.cu",
    ]
    for p in targets:
        if not p.is_file():
            raise SystemExit(f"ERROR: Missing {p}")

    if args.check:
        missing = [str(p.relative_to(ds41f)) for p in targets if MARKER not in p.read_text()]
        if missing:
            print(f"[unpatched] missing {MARKER} in: {', '.join(missing)}")
            sys.exit(1)
        print(f"[patched] all {len(targets)} files carry {MARKER}")
        sys.exit(0)

    print(f"Patching Batched Certified FP8 LM Head + Wide Coded-Head GEMM ({MARKER}) into {eng} ...")

    # 1. engine/kernels/dsk.h
    patch_file(
        eng / "kernels" / "dsk.h",
        [
            (
                "void gemv_bf16x_masked(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, GemvCfg cfg,\n"
                "                       const uint8_t* mask, cudaStream_t st, uint8_t invert = 0, const int* M_ptr = nullptr,\n"
                "                       bool force_r16 = false);",
                "void gemv_bf16x_masked(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, GemvCfg cfg,\n"
                "                       const uint8_t* mask, cudaStream_t st, uint8_t invert = 0, const int* M_ptr = nullptr,\n"
                "                       bool force_r16 = false);\n"
                "// DSGB10_CERT_BATCH_V010: masked wide BF16X survivor kernel (M <= 64, per-16-row-group mask[q * (N/16) + cta])\n"
                "void gemv_bf16x_rows_masked(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, GemvCfg cfg,\n"
                "                            const uint8_t* mask, cudaStream_t st, uint8_t invert = 0, const int* M_ptr = nullptr);\n"
                "// DSGB10_CERT_BATCH_V010: BN=64 BK=64 zero-spill wide coded-head BF16X GEMM (M <= 64, N % 64 == 0)\n"
                "void gemm_bf16x_wide(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, cudaStream_t st);",
            ),
            (
                "void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,\n"
                "                     cudaStream_t st);",
                "void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,\n"
                "                     cudaStream_t st);\n"
                "// DSGB10_CERT_BATCH_V010: M-matched FP8->BF16 coarse head GEMM (BM=32 for M<=32, BM=64 for M<=64, BN=64)\n"
                "void gemm_fp8w_f32_wide(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,\n"
                "                        cudaStream_t st);",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 2. engine/kernels/gemv16.cu
    patch_file(
        eng / "kernels" / "gemv16.cu",
        [
            (
                "template <int FMT, bool PRE>\n"
                "void dispatch16rg(const NormIn& nin, int M, const uint8_t* W, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st) {",
                GEMV16_KERNELS_SNIPPET +
                "template <int FMT, bool PRE>\n"
                "void dispatch16rg(const NormIn& nin, int M, const uint8_t* W, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st) {",
            ),
            (
                "void gemv_bf16_norm_rows(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W,",
                GEMV16_LAUNCHERS_SNIPPET +
                "void gemv_bf16_norm_rows(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W,",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 3. engine/kernels/prefill.cu
    patch_file(
        eng / "kernels" / "prefill.cu",
        [
            (
                "void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,\n"
                "                     cudaStream_t st) {\n"
                "  if (M < 1 || K % 64 || N % 64) die(\"gemm_fp8w_f32_p: M=%d N=%d K=%d\", M, N, K);\n"
                "  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};\n"
                "  // one M tile of 128 rows: W read once\n"
                "  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);\n"
                "}",
                "void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,\n"
                "                     cudaStream_t st) {\n"
                "  if (M < 1 || K % 64 || N % 64) die(\"gemm_fp8w_f32_p: M=%d N=%d K=%d\", M, N, K);\n"
                "  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};\n"
                "  // one M tile of 128 rows: W read once\n"
                "  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);\n"
                "}\n"
                "// DSGB10_CERT_BATCH_V010: M-matched FP8->BF16 coarse head GEMM (avoids BM=128 waste on wide64 R=17..64)\n"
                "void gemm_fp8w_f32_wide(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,\n"
                "                        cudaStream_t st) {\n"
                "  if (M < 1 || K % 64 || N % 64) die(\"gemm_fp8w_f32_wide: M=%d N=%d K=%d\", M, N, K);\n"
                "  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};\n"
                "  if (M <= 32) launch_gemm16<32, 64, 16, 32, 4, true>(a, st);\n"
                "  else if (M <= 64) launch_gemm16<64, 64, 32, 32, 4, true>(a, st);\n"
                "  else launch_gemm16<128, 64, 64, 32, 3, true>(a, st);\n"
                "}",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 4. engine/model/impl.h
    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "  struct Cert {\n"
                "    bool on = false, check = false;",
                "  struct Cert {\n"
                "    bool on = false, check = false, batch_wide = false;  // DSGB10_CERT_BATCH_V010: DSGB10_CERT_BATCH=1",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 5. engine/model/model.cu
    patch_file(
        eng / "model" / "model.cu",
        [
            (
                "  if (b == 0) {\n"
                "    for (int i = t; i < kCertCtas; i += 1024) mask[i] = 0;\n"
                "    if (t == 0) stats[0] += 1;\n"
                "  }",
                "  if (b == 0) {  // DSGB10_CERT_BATCH_V010: clear per-16-row-group mask\n"
                "    const int mlen = ((R + 15) >> 4) * kCertCtas;\n"
                "    for (int i = t; i < mlen; i += 1024) mask[i] = 0;\n"
                "    if (t == 0) stats[0] += 1;\n"
                "  }",
            ),
            (
                "__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,\n"
                "                                                    const comm::ArgMax* g, const ops::StepIn* in, int R, int vocab0,\n"
                "                                                    float* logits, uint8_t* mask, uint32_t* stats, int force,\n"
                "                                                    float delta_scale) {\n"
                "  const int b = blockIdx.x, t = threadIdx.x;\n"
                "  if (b >= R) return;\n"
                "  const float T = g[b].v, n = xn[b];\n"
                "  const bool forced = force > 0 && stats[0] % (uint32_t)force == 0;\n"
                "  const bool all = forced || !(fabsf(T) < INFINITY) || !(n < INFINITY);\n"
                "  if (b == 0 && t == 0 && forced) stats[6] += 1;\n"
                "  const ops::StepSamp sp = in->samp[min(max(in->sess[b], 0), ops::kMaxSess - 1)];\n"
                "  const float temp = sp.temperature;\n"
                "  const bool greedy = !(temp > 0.f);\n"
                "  const int top_k = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;\n"
                "  const bool mode1 = !greedy && top_k == 0 && sp.top_p >= 1.f;\n"
                "  const bool mode2 = !greedy && top_k == 0 && sp.top_p < 1.f;\n"
                "  const float invT = greedy ? 1.f : 1.f / temp;\n"
                "  const uint64_t base = cert_mix64(sp.seed) ^ ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull);\n"
                "  const float* c = C + (size_t)b * kVocabPart;\n"
                "  float* l = logits + (size_t)b * kVocabPart;\n"
                "  if (mode1) {\n"
                "    const float slack = 1e-3f * invT + 1e-4f;\n"
                "    for (int i = t; i < kVocabPart; i += 1024) {\n"
                "      l[i] = -INFINITY;\n"
                "      if (all) {\n"
                "        mask[i / kCertRowsCta] = 1;\n"
                "      } else {\n"
                "        const int id = vocab0 + i;\n"
                "        const float gval = cert_gumbel(cert_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));\n"
                "        if (!((c[i] + n * B[i]) * invT + gval + slack < T)) mask[i / kCertRowsCta] = 1;\n"
                "      }\n"
                "    }\n"
                "  } else {\n"
                "    const float thresh = mode2 ? (T - fmaxf(7.5f, delta_scale * temp)) : T;\n"
                "    for (int i = t; i < kVocabPart; i += 1024) {\n"
                "      l[i] = -INFINITY;\n"
                "      if (all || !(c[i] + n * B[i] + 1e-3f < thresh)) mask[i / kCertRowsCta] = 1;\n"
                "    }\n"
                "  }\n"
                "}",
                "__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,\n"
                "                                                    const comm::ArgMax* g, const ops::StepIn* in, int R, int vocab0,\n"
                "                                                    float* logits, uint8_t* mask, uint32_t* stats, int force,\n"
                "                                                    float delta_scale, int write_neg_inf) {\n"
                "  const int b = blockIdx.x, t = threadIdx.x;\n"
                "  if (b >= R) return;\n"
                "  const float T = g[b].v, n = xn[b];\n"
                "  const bool forced = force > 0 && stats[0] % (uint32_t)force == 0;\n"
                "  const bool all = forced || !(fabsf(T) < INFINITY) || !(n < INFINITY);\n"
                "  if (b == 0 && t == 0 && forced) stats[6] += 1;\n"
                "  const ops::StepSamp sp = in->samp[min(max(in->sess[b], 0), ops::kMaxSess - 1)];\n"
                "  const float temp = sp.temperature;\n"
                "  const bool greedy = !(temp > 0.f);\n"
                "  const int top_k = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;\n"
                "  const bool mode1 = !greedy && top_k == 0 && sp.top_p >= 1.f;\n"
                "  const bool mode2 = !greedy && top_k == 0 && sp.top_p < 1.f;\n"
                "  const float invT = greedy ? 1.f : 1.f / temp;\n"
                "  const uint64_t base = cert_mix64(sp.seed) ^ ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull);\n"
                "  const float* c = C + (size_t)b * kVocabPart;\n"
                "  float* l = logits + (size_t)b * kVocabPart;\n"
                "  uint8_t* mrow = mask + (size_t)(b >> 4) * kCertCtas;\n"
                "  if (mode1) {\n"
                "    const float slack = 1e-3f * invT + 1e-4f;\n"
                "    for (int i = t; i < kVocabPart; i += 1024) {\n"
                "      if (write_neg_inf) l[i] = -INFINITY;\n"
                "      if (all) {\n"
                "        mrow[i / kCertRowsCta] = 1;\n"
                "      } else {\n"
                "        const int id = vocab0 + i;\n"
                "        const float gval = cert_gumbel(cert_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));\n"
                "        if (!((c[i] + n * B[i]) * invT + gval + slack < T)) mrow[i / kCertRowsCta] = 1;\n"
                "      }\n"
                "    }\n"
                "  } else {\n"
                "    const float thresh = mode2 ? (T - fmaxf(7.5f, delta_scale * temp)) : T;\n"
                "    const float4* c4 = reinterpret_cast<const float4*>(c);\n"
                "    const float4* b4 = reinterpret_cast<const float4*>(B);\n"
                "    float4* l4 = write_neg_inf ? reinterpret_cast<float4*>(l) : nullptr;\n"
                "    constexpr int kVec = kVocabPart / 4;\n"
                "    for (int i = t; i < kVec; i += 1024) {\n"
                "      if (write_neg_inf) l4[i] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);\n"
                "      if (all) {\n"
                "        mrow[i >> 2] = 1;\n"
                "      } else {\n"
                "        const float4 cv = c4[i], bv = b4[i];\n"
                "        if (!(cv.x + n * bv.x + 1e-3f < thresh) || !(cv.y + n * bv.y + 1e-3f < thresh) ||\n"
                "            !(cv.z + n * bv.z + 1e-3f < thresh) || !(cv.w + n * bv.w + 1e-3f < thresh))\n"
                "          mrow[i >> 2] = 1;\n"
                "      }\n"
                "    }\n"
                "  }\n"
                "}",
            ),
            (
                "  if (b == 0) {\n"
                "    int cnt = 0;\n"
                "    for (int i = t; i < kCertCtas; i += 1024) cnt += mask[i] != 0;\n"
                "    si[t] = cnt;",
                "  if (b == 0) {\n"
                "    const int ngrp = (R + 15) >> 4;\n"
                "    int cnt = 0;\n"
                "    for (int i = t; i < kCertCtas; i += 1024) {\n"
                "      uint8_t u = 0;\n"
                "      for (int q = 0; q < ngrp; ++q) u |= mask[(size_t)q * kCertCtas + i];\n"
                "      cnt += u != 0;\n"
                "    }\n"
                "    si[t] = cnt;",
            ),
            (
                "void Model::Impl::cert_head(int R) {\n"
                "  if (R > kCertRows) die(\"model: a certified body of %d rows\", R);\n"
                "  const int ncand = R <= dsk::kLowRows ? dsk::kLowRows : kCertRows;\n"
                "  const bool fp4 = cert.h4 && cert.B4 && R <= cert.fp4_max_r;\n"
                "  const float* Bptr = fp4 ? cert.B4 : cert.B;\n"
                "  dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);\n"
                "  if (fp4)\n"
                "    dsk::gemv_fp4w_f32(hfin, R, cert.h4, cert.h4s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);\n"
                "  else\n"
                "    dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);\n"
                "  attn::launch(k_cert_lo, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const bf16*)hfin,\n"
                "               (const float*)Bptr, (const ops::StepIn*)in_d, R, kVocabPart * rank, cert.xn, cert.cand, cert.mask,\n"
                "               cert.stats, cert.bscale);\n"
                "  comm::argmax_rows(ch, cert.cand, cert.gcand, ncand, st);  // COLLECTIVE: each row's threshold over the ranks\n"
                "  attn::launch(k_cert_mask, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const float*)Bptr,\n"
                "               (const float*)cert.xn, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, R, kVocabPart * rank,\n"
                "               logits, cert.mask, cert.stats, cert.force, cert.delta_scale);\n"
                "  static const bool reuse_hfin = !getenv(\"DSGB10_CERT_REUSE_HFIN\") || atoi(getenv(\"DSGB10_CERT_REUSE_HFIN\")) != 0;\n"
                "  if (reuse_hfin)\n"
                "    dsk::gemv_bf16x_masked(hfin, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);\n"
                "  else\n"
                "    dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);\n"
                "  if (cert.check) {\n"
                "    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, cert.logits2, nullptr, chead, st);\n"
                "    attn::launch(k_cert_check, dim3(ncand), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,\n"
                "                 (const float*)cert.clog, (const float*)Bptr, (const float*)cert.xn, R, (const uint8_t*)cert.mask,\n"
                "                 cert.stats, (const comm::ArgMax*)cert.gcand);\n"
                "  }\n"
                "}",
                "void Model::Impl::cert_head(int R) {\n"
                "  const int max_r = cert.batch_wide ? kMaxRows : kCertRows;\n"
                "  if (R > max_r) die(\"model: a certified body of %d rows\", R);\n"
                "  const int ncand = R <= dsk::kLowRows ? dsk::kLowRows : (R <= kCertRows ? kCertRows : ((R + 1) & ~1));\n"
                "  const bool fp4 = cert.h4 && cert.B4 && R <= cert.fp4_max_r;\n"
                "  const float* Bptr = fp4 ? cert.B4 : cert.B;\n"
                "  dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);\n"
                "  if (R > kCertRows)\n"
                "    dsk::gemm_fp8w_f32_wide(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, st);\n"
                "  else if (fp4)\n"
                "    dsk::gemv_fp4w_f32(hfin, R, cert.h4, cert.h4s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);\n"
                "  else\n"
                "    dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);\n"
                "  attn::launch(k_cert_lo, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const bf16*)hfin,\n"
                "               (const float*)Bptr, (const ops::StepIn*)in_d, R, kVocabPart * rank, cert.xn, cert.cand, cert.mask,\n"
                "               cert.stats, cert.bscale);\n"
                "  comm::argmax_rows(ch, cert.cand, cert.gcand, ncand, st);  // COLLECTIVE: each row's threshold over the ranks\n"
                "  const int write_neg_inf = (R <= kCertRows || cert.check) ? 1 : 0;\n"
                "  attn::launch(k_cert_mask, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const float*)Bptr,\n"
                "               (const float*)cert.xn, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, R, kVocabPart * rank,\n"
                "               logits, cert.mask, cert.stats, cert.force, cert.delta_scale, write_neg_inf);\n"
                "  static const bool reuse_hfin = !getenv(\"DSGB10_CERT_REUSE_HFIN\") || atoi(getenv(\"DSGB10_CERT_REUSE_HFIN\")) != 0;\n"
                "  if (R > kCertRows)\n"
                "    dsk::gemv_bf16x_rows_masked(hfin, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);\n"
                "  else if (reuse_hfin)\n"
                "    dsk::gemv_bf16x_masked(hfin, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);\n"
                "  else\n"
                "    dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);\n"
                "  if (cert.check) {\n"
                "    if (R > kCertRows)\n"
                "      dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, R, head, true, kVocabPart, kDim, cert.logits2, chead, st, hfin);\n"
                "    else\n"
                "      dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, cert.logits2, nullptr, chead, st);\n"
                "    attn::launch(k_cert_check, dim3(ncand), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,\n"
                "                 (const float*)cert.clog, (const float*)Bptr, (const float*)cert.xn, R, (const uint8_t*)cert.mask,\n"
                "                 cert.stats, (const comm::ArgMax*)cert.gcand);\n"
                "  }\n"
                "}",
            ),
            (
                "  cert.clog = dalloc<float>((size_t)kCertRows * kVocabPart);\n"
                "  cert.xn = dalloc<float>(kCertRows);\n"
                "  cert.cand = dalloc<comm::ArgMax>(kCertRows);\n"
                "  cert.gcand = dalloc<comm::ArgMax>(kCertRows);\n"
                "  cert.mask = dalloc<uint8_t>(kCertCtas);\n"
                "  cert.stats = dalloc<uint32_t>(8);\n"
                "  cert.active = dalloc<uint32_t>(1);\n"
                "  cert.fb_flag = dalloc<uint32_t>(1);\n"
                "  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));\n"
                "  CUDA_CHECK(cudaMemset(cert.active, 0, 4));\n"
                "  CUDA_CHECK(cudaMemset(cert.fb_flag, 0, 4));\n"
                "  CUDA_CHECK(cudaMemset(cert.mask, 0, kCertCtas));\n"
                "  cert.check = getenv(\"DSGB10_CERT_CHECK\") && atoi(getenv(\"DSGB10_CERT_CHECK\")) != 0;\n"
                "  if (cert.check) cert.logits2 = dalloc<float>((size_t)kCertRows * kVocabPart);",
                "  cert.batch_wide = getenv(\"DSGB10_CERT_BATCH\") && atoi(getenv(\"DSGB10_CERT_BATCH\")) != 0;\n"
                "  const int cert_cap = cert.batch_wide ? kMaxRows : kCertRows;\n"
                "  const size_t mask_bytes = (size_t)(cert.batch_wide ? (kMaxRows / kDecodeRows) : 1) * kCertCtas;\n"
                "  cert.clog = dalloc<float>((size_t)cert_cap * kVocabPart);\n"
                "  cert.xn = dalloc<float>(cert_cap);\n"
                "  cert.cand = dalloc<comm::ArgMax>(cert_cap);\n"
                "  cert.gcand = dalloc<comm::ArgMax>(cert_cap);\n"
                "  cert.mask = dalloc<uint8_t>(mask_bytes);\n"
                "  cert.stats = dalloc<uint32_t>(8);\n"
                "  cert.active = dalloc<uint32_t>(1);\n"
                "  cert.fb_flag = dalloc<uint32_t>(1);\n"
                "  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));\n"
                "  CUDA_CHECK(cudaMemset(cert.active, 0, 4));\n"
                "  CUDA_CHECK(cudaMemset(cert.fb_flag, 0, 4));\n"
                "  CUDA_CHECK(cudaMemset(cert.mask, 0, mask_bytes));\n"
                "  cert.check = getenv(\"DSGB10_CERT_CHECK\") && atoi(getenv(\"DSGB10_CERT_CHECK\")) != 0;\n"
                "  if (cert.check) cert.logits2 = dalloc<float>((size_t)cert_cap * kVocabPart);",
            ),
            (
                "  std::fprintf(stderr, \"cert: rank %d: certified head on (FP8 bound mean %.4f max %.4f; MXFP4 R<=%d bound mean %.4f max %.4f; delta %.1f; check %d force %d bscale %g)\\n\",\n"
                "               rank, sum / kVocabPart, mx, cert.fp4_max_r, sum4 / kVocabPart, mx4, cert.delta_scale, (int)cert.check, cert.force, cert.bscale);",
                "  std::fprintf(stderr, \"cert: rank %d: certified head on (batch_wide=%d maxR=%d; FP8 bound mean %.4f max %.4f; MXFP4 R<=%d bound mean %.4f max %.4f; delta %.1f; check %d force %d bscale %g)\\n\",\n"
                "               rank, (int)cert.batch_wide, cert_cap, sum / kVocabPart, mx, cert.fp4_max_r, sum4 / kVocabPart, mx4, cert.delta_scale, (int)cert.check, cert.force, cert.bscale);",
            ),
            (
                "  static const bool headg = !getenv(\"DSGB10_HEADG\") || atoi(getenv(\"DSGB10_HEADG\")) != 0;\n"
                "  if (use_cert) cert_head(R);  // certified head (greedy, untruncated Gumbel, certified top-p; R <= 16)\n"
                "  else if (R > kDecodeRows && headg) {\n"
                "    static const bool headpre = getenv(\"DSGB10_HEADG\") && atoi(getenv(\"DSGB10_HEADG\")) >= 2;\n"
                "    // hfin [rows][kDim] is otherwise only the dumps' final_hidden\n"
                "    dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, R, head, head_coded, kVocabPart, kDim, logits, chead, st,\n"
                "                             headpre && !dumps ? hfin : nullptr);\n"
                "  } else",
                "  static const bool headg = !getenv(\"DSGB10_HEADG\") || atoi(getenv(\"DSGB10_HEADG\")) != 0;\n"
                "  static const int wide_head = getenv(\"DSGB10_WIDE_HEAD\") ? atoi(getenv(\"DSGB10_WIDE_HEAD\")) : 0;\n"
                "  if (use_cert) cert_head(R);  // certified head (R <= 16, or R <= 64 with DSGB10_CERT_BATCH=1)\n"
                "  else if (R > kDecodeRows && head_coded && !dumps && ((wide_head == 1 && R >= 48) || wide_head >= 2)) {\n"
                "    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);\n"
                "    dsk::gemm_bf16x_wide(hfin, R, head, kVocabPart, kDim, logits, st);\n"
                "  } else if (R > kDecodeRows && headg) {\n"
                "    static const bool headpre = getenv(\"DSGB10_HEADG\") && atoi(getenv(\"DSGB10_HEADG\")) >= 2;\n"
                "    // hfin [rows][kDim] is otherwise only the dumps' final_hidden\n"
                "    dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, R, head, head_coded, kVocabPart, kDim, logits, chead, st,\n"
                "                             headpre && !dumps ? hfin : nullptr);\n"
                "  } else",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 6. engine/model/sample.cu
    patch_file(
        eng / "model" / "sample.cu",
        [
            (
                "  if (b < R) {\n"
                "    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);\n"
                "    // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)\n"
                "    float m = -INFINITY;\n"
                "    int mi = INT_MAX;\n"
                "    uint32_t bad_local = 0;\n"
                "    for (int i = t; i < kVec; i += kThreads) {\n"
                "      if (cert_on && cert.mask[i >> 2] == 0) continue;",
                "  if (b < R) {\n"
                "    const int cert_gbase = (b >> 4) * (kVocabPart / 16);  // DSGB10_CERT_BATCH_V010: per-16-row-group mask\n"
                "    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);\n"
                "    // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)\n"
                "    float m = -INFINITY;\n"
                "    int mi = INT_MAX;\n"
                "    uint32_t bad_local = 0;\n"
                "    for (int i = t; i < kVec; i += kThreads) {\n"
                "      if (cert_on && cert.mask[cert_gbase + (i >> 2)] == 0) continue;",
            ),
            (
                "        const bool active_i = i < kVec && (!cert_on || cert.mask[i >> 2] != 0);",
                "        const bool active_i = i < kVec && (!cert_on || cert.mask[cert_gbase + (i >> 2)] != 0);",
            ),
            (
                "        if (cert_on && cert.mask[i >> 2] == 0) continue;",
                "        if (cert_on && cert.mask[cert_gbase + (i >> 2)] == 0) continue;",
            ),
            (
                "        const bool pruned = cert_on && cert.mask[i >> 2] == 0;",
                "        const bool pruned = cert_on && cert.mask[cert_gbase + (i >> 2)] == 0;",
            ),
            (
                "      if (cert.has_hfb) {\n"
                "        const unsigned val = need_fb ? (cert.fb_switch ? (R <= kLowRows ? 1u : 2u) : 1u) : 0u;\n"
                "        cudaGraphSetConditional(cert.h_fb, val);\n"
                "      }",
                "      if (cert.has_hfb) {\n"
                "        const unsigned fb_b = R <= kLowRows ? 1u : (R <= kDecodeRows ? 2u : (unsigned)(2 + ((R - 1) >> 4)));\n"
                "        const unsigned val = need_fb ? (cert.fb_switch ? fb_b : 1u) : 0u;\n"
                "        cudaGraphSetConditional(cert.h_fb, val);\n"
                "      }",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 7. engine/model/spec.cu
    patch_file(
        eng / "model" / "spec.cu",
        [
            (
                "    if (cert_b > 0) {\n"
                "      int head_body = body;\n"
                "      bool ok = d->rows >= 1 && d->rows <= cert_b;\n"
                "      for (int r = 0; ok && r < d->rows; ++r)\n"
                "        ok = cert_row_ok(d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)]);\n"
                "      if (ok) head_body = cert_base + d->rows - 1;\n"
                "      if (cert_active) *cert_active = ok ? 1u : 0u;\n"
                "      if (cert_fb_flag) *cert_fb_flag = 0u;\n"
                "      cudaGraphSetConditional(h_fb, 0u);\n"
                "      cudaGraphSetConditional(h_head, (unsigned)head_body);\n"
                "    }",
                "    if (cert_b > 0) {  // DSGB10_CERT_BATCH_V010: certified head for R <= 16 and wide64 buckets\n"
                "      int head_body = body;\n"
                "      const int max_cert_r = cert_b <= kDecodeRows ? cert_b : kMaxRows;\n"
                "      bool ok = d->rows >= 1 && d->rows <= max_cert_r;\n"
                "      for (int r = 0; ok && r < d->rows; ++r)\n"
                "        ok = cert_row_ok(d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)]);\n"
                "      if (ok) {\n"
                "        const int cb = d->rows <= kDecodeRows ? (d->rows - 1) : ops::spec_body(d->rows);\n"
                "        if (cb < cert_b) head_body = cert_base + cb;\n"
                "        else ok = false;\n"
                "      }\n"
                "      if (cert_active) *cert_active = ok ? 1u : 0u;\n"
                "      if (cert_fb_flag) *cert_fb_flag = 0u;\n"
                "      cudaGraphSetConditional(h_fb, 0u);\n"
                "      cudaGraphSetConditional(h_head, (unsigned)head_body);\n"
                "    }",
            ),
            (
                "  const int cert_b = (cert.on && head_coded && !cg) ? std::min(pb, kDecodeRows) : 0;",
                "  const int cert_b = (cert.on && head_coded && !cg) ? (cert.batch_wide ? pb : std::min(pb, kDecodeRows)) : 0;",
            ),
            (
                "      const bool is_cert = b >= cert_base;\n"
                "      const int R = is_cert ? (b - cert_base + 1)\n"
                "                            : (b >= pb ? xrows[b - pb] : b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows));",
                "      const bool is_cert = b >= cert_base;\n"
                "      const int cb = b - cert_base;\n"
                "      const int R = is_cert ? (cb < kDecodeRows ? cb + 1 : ops::wide_bucket_rows(cb - kDecodeRows))\n"
                "                            : (b >= pb ? xrows[b - pb] : b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows));",
            ),
            (
                "    cudaGraphNodeParams fbp{};\n"
                "    fbp.type = cudaGraphNodeTypeConditional;\n"
                "    fbp.conditional.handle = h_fb;\n"
                "    fbp.conditional.type = cudaGraphCondTypeSwitch;\n"
                "    fbp.conditional.size = 3;\n"
                "    cudaGraphNode_t fbnode;\n"
                "    CUDA_CHECK(cudaGraphAddNode(&fbnode, g, tail.data(), nullptr, tail.size(), &fbp));\n"
                "    // branch 0: empty (fast path)\n"
                "    static const bool reuse_hfin = !getenv(\"DSGB10_CERT_REUSE_HFIN\") || atoi(getenv(\"DSGB10_CERT_REUSE_HFIN\")) != 0;\n"
                "    // branch 1: R <= 8 exact fallback\n"
                "    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[1], nullptr, nullptr, 0, mode));\n"
                "    if (reuse_hfin)\n"
                "      dsk::gemv_bf16x_masked(hfin, dsk::kLowRows, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1, &in_d->rows,\n"
                "                             false);\n"
                "    else\n"
                "      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, dsk::kLowRows, head, kVocabPart, kDim, logits, chead, cert.mask,\n"
                "                                  st, 1, &in_d->rows, false);\n"
                "    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kDecodeRows);\n"
                "    CUDA_CHECK(cudaStreamEndCapture(st, &cap));\n"
                "    // branch 2: R = 9..16 exact fallback\n"
                "    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[2], nullptr, nullptr, 0, mode));\n"
                "    if (reuse_hfin)\n"
                "      dsk::gemv_bf16x_masked(hfin, kDecodeRows, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1, &in_d->rows,\n"
                "                             true);\n"
                "    else\n"
                "      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, kDecodeRows, head, kVocabPart, kDim, logits, chead, cert.mask,\n"
                "                                  st, 1, &in_d->rows, true);\n"
                "    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kDecodeRows);\n"
                "    CUDA_CHECK(cudaStreamEndCapture(st, &cap));",
                "    const bool fb_wide = cert_b > kDecodeRows;\n"
                "    cudaGraphNodeParams fbp{};\n"
                "    fbp.type = cudaGraphNodeTypeConditional;\n"
                "    fbp.conditional.handle = h_fb;\n"
                "    fbp.conditional.type = cudaGraphCondTypeSwitch;\n"
                "    fbp.conditional.size = fb_wide ? 6 : 3;\n"
                "    cudaGraphNode_t fbnode;\n"
                "    CUDA_CHECK(cudaGraphAddNode(&fbnode, g, tail.data(), nullptr, tail.size(), &fbp));\n"
                "    // branch 0: empty (fast path)\n"
                "    static const bool reuse_hfin = !getenv(\"DSGB10_CERT_REUSE_HFIN\") || atoi(getenv(\"DSGB10_CERT_REUSE_HFIN\")) != 0;\n"
                "    // branch 1: R <= 8 exact fallback\n"
                "    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[1], nullptr, nullptr, 0, mode));\n"
                "    if (reuse_hfin)\n"
                "      dsk::gemv_bf16x_masked(hfin, dsk::kLowRows, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1, &in_d->rows,\n"
                "                             false);\n"
                "    else\n"
                "      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, dsk::kLowRows, head, kVocabPart, kDim, logits, chead, cert.mask,\n"
                "                                  st, 1, &in_d->rows, false);\n"
                "    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kDecodeRows);\n"
                "    CUDA_CHECK(cudaStreamEndCapture(st, &cap));\n"
                "    // branch 2: R = 9..16 exact fallback\n"
                "    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[2], nullptr, nullptr, 0, mode));\n"
                "    if (reuse_hfin)\n"
                "      dsk::gemv_bf16x_masked(hfin, kDecodeRows, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1, &in_d->rows,\n"
                "                             true);\n"
                "    else\n"
                "      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, kDecodeRows, head, kVocabPart, kDim, logits, chead, cert.mask,\n"
                "                                  st, 1, &in_d->rows, true);\n"
                "    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kDecodeRows);\n"
                "    CUDA_CHECK(cudaStreamEndCapture(st, &cap));\n"
                "    if (fb_wide) {\n"
                "      for (int gbi = 0; gbi < 3; ++gbi) {  // branches 3..5: R = 17..32 (G=2), 33..48 (G=3), 49..64 (G=4)\n"
                "        const int fb_r = (gbi + 2) * kDecodeRows;\n"
                "        CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[3 + gbi], nullptr, nullptr, 0, mode));\n"
                "        dsk::gemv_bf16x_rows_masked(hfin, fb_r, head, kVocabPart, kDim, logits, chead, cert.mask, st, 1, &in_d->rows);\n"
                "        ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kMaxRows);\n"
                "        CUDA_CHECK(cudaStreamEndCapture(st, &cap));\n"
                "      }\n"
                "    }",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    print("Done.")


if __name__ == "__main__":
    main()
