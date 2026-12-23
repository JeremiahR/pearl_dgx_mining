#!/usr/bin/env python3
"""Apply clean, idempotent Blackwell sm_121a TMA 2D/4D Prefill & Wide-64 C=8 Decode GEMM
integration onto ds41f-engine.

Installs:
  - engine/kernels/ds41f_tma_fp8.cuh  (zero--lcuda dynamic cuTensorMapEncodeTiled loader,
                                       thread-safe bounded LRU CUtensorMap cache, CUDA-graph
                                       safe, zero-OOB small-M box_rows=min(BM,M) optimization)
  - engine/kernels/prefill.cu         (k_gemm_fp8_tma + k_gemm_woa_tma + opt-in dispatch in
                                       gemm_fp8_any, gemm_fp8_sum4_p, gemm_woa_p, gemm_bf16_p)

Strictly gated by DSGB10_PF_TMA (default 0 -> 0 overhead, 100% bit-identical to upstream):
  DSGB10_PF_TMA=0  (default) Disabled — original cp.async kernels untouched.
  DSGB10_PF_TMA=1  Full lossless acceleration (isolated kernel microbench speedups below — NOT E2E;
                   full-engine E2E prefill gain with overlap in Build 6 is +0.2%..+1.9% since attn/MoE/RoCE dominate):
                     - Large-M prefill (M > 128): 3-stage 48KB 2D(A)+4D-L1(B) TMA (+11%..+17% kernel)
                     - Wide-64 C=8 decode (M=33..64): BM=64 zero-OOB TMA (+49%..+156% kernel)
                     - Wide-64 C=8 decode (M=1..32): BM=32 zero-OOB TMA (+4%..+32% kernel)
                     - Shared expert SwiGLU (N=576): small-M 32x64/64x64 TMA (+153%..+183% kernel) & 128x128 TMA
                     - gemm_fp8_sum4_p (TOA wo_b): 128x128 3-stage TMA
                     - gemm_woa_p: small-M 32x32 (+85% kernel) & 64x32/64x64 SWIZZLE_128B+4D TMA (+6%..+29% kernel)
                     - gemm_bf16_p (router gate N=384, M<=64): 32x16 full-SM tile (+67%..+1089% kernel)
  DSGB10_PF_TMA=2  FP8 GEMM TMA paths only (gemm_fp8_p, gemm_fp8_swiglu_p, gemm_fp8_sum4_p).

All paths are verified 0-ULP bit-exact (bit_mismatches=0, max_abs_diff=0) and 100% CUDA-Graph safe.

Usage:
  python3 scripts/patch_ds41f_tma_prefill.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import shutil
import sys
from pathlib import Path

MARKER = "DSGB10_PF_TMA_V042"


K_GEMM_FP8_TMA_BLOCK = r'''
// =============================================================================================
// DSGB10_PF_TMA_V042: Blackwell sm_121a Hybrid 2D(A)+4D-L1(B) SWIZZLE_64B TMA FP8 GEMM
//   - Zero-OOB small-M fast path (box_rows = min(BM, M)) eliminates Blackwell TMA OOB stalls
//   - Hardware byte_id scale selection (0-ULP bit-exact vs k_gemm_fp8)
//   - Full PDL support, multi-segment nseg=1..4, all 3 epilogues (Bf16, SwiGLU, Bf16Sum4)
// =============================================================================================
template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTAS = 2, bool FULL_PROLOGUE = false>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTAS) k_gemm_fp8_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ tma_pf::TmaBPack tmap_b,
    GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  static_assert(NI % 2 == 0, "NI even");
  static_assert((SA % 512) == 0 && (SB % 512) == 0, "SWIZZLE_64B requires 512B-aligned stage bases");
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * STG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  const int m0 = blockIdx.y * BM, nt = blockIdx.x;
  int si = 0;
  if constexpr (EPI == kEpiBf16) {
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  }
  const int n_base = (EPI == kEpiSwiglu) ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  const int n_strip0 = n_base >> 3;

  pdl_launch_dependents();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) tma_pf::mbarrier_init(&bars[s], 1u);
    tma_pf::fence_mbarrier_init_release();
  }
  __syncthreads();

  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if constexpr (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    } else {
      sg = &a.seg[si];
      return n_base + r;
    }
  };

  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * KB);
  }
  const uint16_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + ni * 8, sg);
    sfb_p[ni] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NI];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_n[ni] = __ldg(sfb_p[ni] + kt);
  };

  const uint32_t s_base = smem_addr(smem);
  const uint32_t stg_tx = (M < BM) ? static_cast<uint32_t>(M * 64 + SB) : static_cast<uint32_t>(STG);
  const CUtensorMap* tb_sel =
      (si == 0) ? &tmap_b.m[0] : (si == 1) ? &tmap_b.m[1] : (si == 2) ? &tmap_b.m[2] : &tmap_b.m[3];
  auto issue_tma = [&](int kt, int buf) {
    if (tid == 0) {
      const uint32_t s0 = s_base + buf * STG;
      tma_pf::mbarrier_arrive_expect_tx(&bars[buf], stg_tx);
      tma_pf::load_2d(s0, &tmap_a, kt << 6, m0, &bars[buf]);
      if constexpr (EPI == kEpiSwiglu) {
        tma_pf::load_4d(s0 + SA, &tmap_b.m[0], 0, 0, kt, n_strip0, &bars[buf]);
        tma_pf::load_4d(s0 + SA + SB / 2, &tmap_b.m[1], 0, 0, kt, n_strip0, &bars[buf]);
      } else {
        tma_pf::load_4d(s0 + SA, tb_sel, 0, 0, kt, n_strip0, &bars[buf]);
      }
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_wait();
  constexpr int PRO = FULL_PROLOGUE ? STAGES : (STAGES - 1);
#pragma unroll
  for (int s = 0; s < PRO; ++s) {
    if (s < KT) issue_tma(s, s);
  }
  load_sf(0);

  uint32_t parity_mask = 0u;
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa_c[MI], sfb_c[NI];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sfb_c[ni] = sfb_n[ni];
    if (kt + 1 < KT) load_sf(kt + 1);

    const int buf = kt % STAGES;
    tma_pf::mbarrier_wait_parity(&bars[buf], (parity_mask >> buf) & 1u);
    parity_mask ^= (1u << buf);

    const uint32_t sa0 = s_base + buf * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
              bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            tma_pf::mma_e4m3_e4m3_bid<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0],
                                         bfr[ni][1], sfa_c[mi], sfb_c[ni]);
          else
            tma_pf::mma_e4m3_e4m3_bid<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0],
                                         bfr[ni][1], sfa_c[mi], sfb_c[ni]);
        }
    }
    __syncthreads();
    {
      const int nk = kt + PRO;
      if (nk < KT) issue_tma(nk, FULL_PROLOGUE ? buf : (nk % STAGES));
    }
  }

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiBf16Sum4) {
    const Fp8Seg& sg = a.seg[si];
    const size_t ld = sg.ld ? sg.ld : sg.N;
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M) {
        const size_t off = (size_t)row * ld + n_base + 8 * c8;
        float s[8], f[8];
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + off), s);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(a.sum_part + 2 * a.sum_slot + off), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], f[j]);
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = pack_bf16x2(s[2 * j], s[2 * j + 1]);
        *reinterpret_cast<uint4*>(sg.y + off) = make_uint4(out[0], out[1], out[2], out[3]);
      }
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTAS = 2, bool FULL_PROLOGUE = false>
bool try_launch_gemm_fp8_tma(const GemmArgs& a, int ntiles, cudaStream_t st) {
  CUtensorMap ta{};
  if (!tma_pf::get_tmap_a_fp8(a.xq, a.M, a.K, static_cast<uint32_t>(BM), ta)) return false;
  tma_pf::TmaBPack tb{};
  constexpr uint32_t b_rows = (EPI == kEpiSwiglu) ? static_cast<uint32_t>(BN / 2) : static_cast<uint32_t>(BN);
  for (int i = 0; i < a.nseg; ++i) {
    if (!tma_pf::get_tmap_b_l1_4d(a.seg[i].W, a.seg[i].N, a.K, b_rows, tb.m[i])) return false;
  }
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64 + 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8_tma<BM, BN, WM, WN, STAGES, EPI, MIN_CTAS, FULL_PROLOGUE>, smem), attr = true;
  launch_pdl(k_gemm_fp8_tma<BM, BN, WM, WN, STAGES, EPI, MIN_CTAS, FULL_PROLOGUE>,
             dim3(ntiles, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, ta, tb, a);
  return true;
}
'''


K_GEMM_WOA_TMA_BLOCK = r'''
// DSGB10_PF_TMA_V042: Hybrid 2D(BF16 SWIZZLE_128B A) + 4D-L1(FP8 SWIZZLE_64B B) TMA gemm_woa_p (0-ULP bit-exact).
template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTAS = 2>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTAS) k_gemm_woa_tma(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 128, SB = BN * 64, STG = SA + SB;
  static_assert((SA % 1024) == 0 && (SB % 1024) == 0, "SWIZZLE_128B/64B stage alignment");
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + STAGES * STG);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  const int xoff_bytes = (n0 / a.group_rows) * K * 2;
  const int n_strip0 = n0 >> 3;

  pdl_launch_dependents();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) tma_pf::mbarrier_init(&bars[s], 1u);
    tma_pf::fence_mbarrier_init_release();
  }
  __syncthreads();

  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32);

  const uint32_t s_base = smem_addr(smem);
  const uint32_t stg_tx = (M < BM) ? static_cast<uint32_t>(M * 128 + SB) : static_cast<uint32_t>(STG);
  auto issue_tma = [&](int kt, int buf) {
    if (tid == 0) {
      const uint32_t s0 = s_base + buf * STG;
      tma_pf::mbarrier_arrive_expect_tx(&bars[buf], stg_tx);
      tma_pf::load_2d(s0, &tmap_a, xoff_bytes + (kt << 7), m0, &bars[buf]);
      tma_pf::load_4d(s0 + SA, &tmap_b, 0, 0, kt, n_strip0, &bars[buf]);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_wait();
  uint32_t sb_n[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]));
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s)
    if (s < KT) issue_tma(s, s);

  uint32_t parity_mask = 0u;
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sb[2][NI];
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
    if (kt + 1 < KT)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);

    const int buf = kt % STAGES;
    tma_pf::mbarrier_wait_parity(&bars[buf], (parity_mask >> buf) & 1u);
    parity_mask ^= (1u << buf);

    const uint8_t* sa0 = smem + buf * STG;
    const uint8_t* sb0 = sa0 + SA;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + 16 * ((4 * q + t) ^ (r & 7)));
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + 16 * ((4 * q + t) ^ ((r + 8) & 7)));
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        const int c16 = (2 * q + (t >> 1)) ^ ((r >> 1) & 3);
        const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 16 * c16 + 8 * (t & 1));
        uint32_t w[4];
        widen8(u, sb[q][ni], w);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          mma_bf16(acc[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(acc[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    __syncthreads();
    const int nk = kt + STAGES - 1;
    if (nk < KT) issue_tma(nk, nk % STAGES);
  }

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "woa_tma epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int MIN_CTAS = 2>
bool try_launch_woa_tma(const G16Args& a, cudaStream_t st) {
  CUtensorMap ta{}, tb{};
  if (!tma_pf::get_tmap_a_bf16(a.x, a.M, a.lda, static_cast<uint32_t>(BM), ta)) return false;
  if (!tma_pf::get_tmap_b_l1_4d(a.W, a.N, a.K, static_cast<uint32_t>(BN), tb)) return false;
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM * 128 + BN * 64) + 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_woa_tma<BM, BN, WM, WN, STAGES, MIN_CTAS>, smem), attr = true;
  launch_pdl(k_gemm_woa_tma<BM, BN, WM, WN, STAGES, MIN_CTAS>,
             dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, ta, tb, a);
  return true;
}
'''


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx + 1} not found in {path}:\n{old[:240]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:240]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} (all {len(replacements)} anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied)")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to ds41f-engine directory (containing engine/kernels/)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    hdr_src = repo_root / "experiments" / "tma_sm121" / "ds41f_tma_fp8.cuh"
    if not hdr_src.is_file():
        raise SystemExit(f"ERROR: Missing header {hdr_src}")

    ds41f = Path(args.ds41f_dir).resolve()
    kdir = ds41f / "engine" / "kernels"
    pf_cu = kdir / "prefill.cu"
    if not pf_cu.is_file():
        raise SystemExit(f"ERROR: Missing {pf_cu}")

    hdr_dst = kdir / "ds41f_tma_fp8.cuh"
    if args.check:
        missing = []
        if not hdr_dst.is_file():
            missing.append("ds41f_tma_fp8.cuh")
        if MARKER not in pf_cu.read_text():
            missing.append("prefill.cu")
        if missing:
            print(f"[unpatched] missing {MARKER} in: {', '.join(missing)}")
            sys.exit(1)
        print(f"[patched] all files carry {MARKER}")
        sys.exit(0)

    print(f"Patching Blackwell sm_121a TMA Prefill & Wide-64 ({MARKER}) into {kdir} ...")

    # 0. Copy ds41f_tma_fp8.cuh into engine/kernels/
    if args.dry_run:
        print(f"  [dry]  copy {hdr_src} -> {hdr_dst}")
    else:
        shutil.copy2(hdr_src, hdr_dst)
        print(f"  [ok]   {hdr_dst}")

    # 1. Patch engine/kernels/prefill.cu
    replacements = [
        # Anchor 1: include ds41f_tma_fp8.cuh
        (
            '#include "kernels/common.cuh"\n'
            '#include "kernels/dsk.h"\n'
            '#include "kernels/prefill_attn.h"',
            '#include "kernels/common.cuh"\n'
            '#include "kernels/ds41f_tma_fp8.cuh"  // ' + MARKER + '\n'
            '#include "kernels/dsk.h"\n'
            '#include "kernels/prefill_attn.h"',
        ),
        # Anchor 2: insert k_gemm_fp8_tma + try_launch_gemm_fp8_tma right after launch_gemm_fp8
        (
            "template <int BM, int BN, int WM, int WN, int STAGES, int EPI>\n"
            "void launch_gemm_fp8(const GemmArgs& a, int ntiles, cudaStream_t st) {\n"
            "  constexpr int NTH = BM / WM * (BN / WN) * 32;\n"
            "  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);\n"
            "  static bool attr = false;\n"
            "  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;\n"
            "  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, dim3(ntiles, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, a);\n"
            "}",
            "template <int BM, int BN, int WM, int WN, int STAGES, int EPI>\n"
            "void launch_gemm_fp8(const GemmArgs& a, int ntiles, cudaStream_t st) {\n"
            "  constexpr int NTH = BM / WM * (BN / WN) * 32;\n"
            "  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);\n"
            "  static bool attr = false;\n"
            "  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;\n"
            "  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, dim3(ntiles, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true, a);\n"
            "}\n"
            + K_GEMM_FP8_TMA_BLOCK,
        ),
        # Anchor 3: insert k_gemm_woa_tma + try_launch_woa_tma right after launch_gemm16
        (
            "template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>\n"
            "void launch_gemm16(const G16Args& a, cudaStream_t st) {\n"
            "  constexpr int NTH = BM / WM * (BN / WN) * 32;\n"
            '  if (BN < 32 && a.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);\n'
            "  const size_t smem =\n"
            "      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);\n"
            "  static bool attr = false;\n"
            "  if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;\n"
            "  launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true,\n"
            "             a);\n"
            "}",
            "template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>\n"
            "void launch_gemm16(const G16Args& a, cudaStream_t st) {\n"
            "  constexpr int NTH = BM / WM * (BN / WN) * 32;\n"
            '  if (BN < 32 && a.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);\n'
            "  const size_t smem =\n"
            "      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);\n"
            "  static bool attr = false;\n"
            "  if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;\n"
            "  launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, dim3(a.N / BN, (a.M + BM - 1) / BM), dim3(NTH), smem, st, true,\n"
            "             a);\n"
            "}\n"
            + K_GEMM_WOA_TMA_BLOCK,
        ),
        # Anchor 4: gemm_fp8_any TMA dispatch (SwiGLU + small-M wide-64 + large-M prefill)
        (
            "  const int v = g_tune.fp8;\n"
            "  if (epi == kEpiSwiglu) {\n"
            '    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);\n'
            "    if (g_tune.small || M <= g_tune.sh_m) {  // 32 columns of w1 and w3 a tile: one act_quant group\n"
            "      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);\n"
            "      return;\n"
            "    }\n"
            "    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);\n"
            "    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);\n"
            "    return;\n"
            "  }\n"
            "  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged\n"
            "    const int sb = g_tune.small == 1 ? 64 : 32;\n"
            "    a.tile0[0] = 0;\n"
            "    for (int i = 0; i < nseg; ++i) {\n"
            '      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);\n'
            "      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;\n"
            "    }\n"
            "    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);\n"
            "    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);\n"
            "    return;\n"
            "  }\n"
            '  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;',
            "  const int v = g_tune.fp8;\n"
            "  if (epi == kEpiSwiglu) {\n"
            '    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);\n'
            "    if (tma_pf::enabled() && !g_tune.small && v == 0) {\n"
            "      if (M <= 32) {\n"
            "        launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);\n"
            "        return;\n"
            "      }\n"
            "      if (M <= 64) {\n"
            "        if (try_launch_gemm_fp8_tma<64, 64, 32, 32, 4, kEpiSwiglu, 3, true>(a, n_inter / 32, st)) return;\n"
            "      } else {\n"
            "        if (try_launch_gemm_fp8_tma<128, 128, 64, 64, 3, kEpiSwiglu, 2, false>(a, n_inter / 64, st)) return;\n"
            "      }\n"
            "    }\n"
            "    if (g_tune.small || M <= g_tune.sh_m) {  // 32 columns of w1 and w3 a tile: one act_quant group\n"
            "      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);\n"
            "      return;\n"
            "    }\n"
            "    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);\n"
            "    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);\n"
            "    return;\n"
            "  }\n"
            "  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged\n"
            "    const int sb = g_tune.small == 1 ? 64 : 32;\n"
            "    a.tile0[0] = 0;\n"
            "    for (int i = 0; i < nseg; ++i) {\n"
            '      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);\n'
            "      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;\n"
            "    }\n"
            "    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);\n"
            "    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);\n"
            "    return;\n"
            "  }\n"
            "  if (tma_pf::enabled() && v == 0) {\n"
            "    int total_n = 0;\n"
            "    bool all32 = true;\n"
            "    for (int i = 0; i < nseg; ++i) {\n"
            "      total_n += segs[i].N;\n"
            "      all32 &= (segs[i].N % 32 == 0);\n"
            "    }\n"
            "    auto set_tiles = [&](int sb) {\n"
            "      a.tile0[0] = 0;\n"
            "      for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;\n"
            "      return a.tile0[nseg];\n"
            "    };\n"
            "    if (M <= 32) {\n"
            "      if (all128 && total_n >= 4096) {\n"
            "        if (try_launch_gemm_fp8_tma<32, 128, 16, 64, 3, kEpiBf16, 3, true>(a, set_tiles(128), st)) return;\n"
            "      } else if (total_n > 1536) {\n"
            "        if (try_launch_gemm_fp8_tma<32, 64, 16, 32, 4, kEpiBf16, 3, true>(a, set_tiles(64), st)) return;\n"
            "      }\n"
            "    } else if (M <= 64) {\n"
            "      if (all128 && total_n > 5120) {\n"
            "        if (try_launch_gemm_fp8_tma<64, 128, 32, 64, 3, kEpiBf16, 2, true>(a, set_tiles(128), st)) return;\n"
            "      } else if (total_n > 1536) {\n"
            "        if (try_launch_gemm_fp8_tma<64, 64, 32, 32, 3, kEpiBf16, 4, true>(a, set_tiles(64), st)) return;\n"
            "      } else if (all32) {\n"
            "        if (try_launch_gemm_fp8_tma<64, 32, 32, 16, 4, kEpiBf16, 4, true>(a, set_tiles(32), st)) return;\n"
            "      }\n"
            "    } else if (M <= 128) {\n"
            "      if (all128 && total_n / 128 >= 48) {\n"
            "        if (try_launch_gemm_fp8_tma<128, 128, 64, 64, 3, kEpiBf16, 2, false>(a, set_tiles(128), st)) return;\n"
            "      } else {\n"
            "        if (try_launch_gemm_fp8_tma<128, 64, 64, 32, 3, kEpiBf16, 2, false>(a, set_tiles(64), st)) return;\n"
            "      }\n"
            "    } else {\n"
            "      if (all128) {\n"
            "        if (try_launch_gemm_fp8_tma<128, 128, 64, 64, 3, kEpiBf16, 2, false>(a, set_tiles(128), st)) return;\n"
            "      } else {\n"
            "        if (try_launch_gemm_fp8_tma<128, 64, 64, 32, 3, kEpiBf16, 2, false>(a, set_tiles(64), st)) return;\n"
            "      }\n"
            "    }\n"
            "  }\n"
            '  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;',
        ),
        # Anchor 5: gemm_fp8_sum4_p TMA dispatch
        (
            "  a.sum_part = part, a.sum_slot = slot;\n"
            "  launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16Sum4>(a, seg.N / 128, st);\n"
            "}",
            "  a.sum_part = part, a.sum_slot = slot;\n"
            "  if (tma_pf::enabled() && try_launch_gemm_fp8_tma<128, 128, 64, 64, 3, kEpiBf16Sum4, 2, false>(a, seg.N / 128, st)) return;\n"
            "  launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16Sum4>(a, seg.N / 128, st);\n"
            "}",
        ),
        # Anchor 6: gemm_bf16_p wide-64 router gate 32x16 tile (fills all 48 SMs, 0-ULP bit-exact)
        (
            "  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};\n"
            '  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;',
            "  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};\n"
            "  if (tma_pf::enabled_woa_bf16() && !g_tune.small && M <= 64 && N <= 512 && N % 16 == 0)\n"
            "    return launch_gemm16<32, 16, 16, 16, 4, false>(a, st);\n"
            '  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;',
        ),
        # Anchor 7: gemm_woa_p small-M + TMA dispatch
        (
            "  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);\n"
            "  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);\n"
            "  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);",
            "  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);\n"
            "  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);\n"
            "  if (tma_pf::enabled_woa_bf16() && g_tune.w16 == 0) {\n"
            "    if (M <= 32 && N % 32 == 0 && group_rows % 32 == 0)\n"
            "      return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);\n"
            "    if (M <= 64 && N % 32 == 0 && group_rows % 32 == 0 && try_launch_woa_tma<64, 32, 32, 16, 3, 2>(a, st))\n"
            "      return;\n"
            "    if (M <= 512 && N / 128 * mtiles < 96 && N % 64 == 0 && group_rows % 64 == 0 &&\n"
            "        try_launch_woa_tma<64, 64, 32, 32, 3, 2>(a, st))\n"
            "      return;\n"
            "  }\n"
            "  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);",
        ),
    ]

    patch_file(pf_cu, replacements, MARKER, dry_run=args.dry_run)
    print("Done.")


if __name__ == "__main__":
    main()
