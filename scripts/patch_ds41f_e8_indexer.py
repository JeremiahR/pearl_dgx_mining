#!/usr/bin/env python3
"""Apply clean, idempotent PearlQuant Live GPU E8-3bit/2bit + RHT Sparse Indexer
and GB10 48-SM Sparse-Attention Wave Optimization onto ds41f-engine.

Runtime gating (default OFF -> 100% unmodified upstream bit-exact path; speeds below are kernel-only microbenchmarks):
  DSGB10_IDX_E8=0      (default) : Native MXFP4 indexer (68 B/key, upstream exact)
  DSGB10_IDX_E8=1                : Live GPU E8-3bit + RHT Page-Packed indexer (50 B/key, INT8 MMA; lossy)
                                   +11..18% higher Top-512 recall on synthetic outlier keys, 1.1-1.4x kernel
  DSGB10_IDX_E8=2                : Live GPU E8-2bit + RHT Page-Packed indexer (34 B/key, INT8 MMA; lossy)
                                   max bandwidth reduction (1.2-1.6x kernel)
  DSGB10_ATTN_WAVE=0   (default) : Upstream fixed split-K (splits = 2 + kmax/64)
  DSGB10_ATTN_WAVE=1             : Adaptive 48-SM wave split-K in sparse_attn for R >= 8
                                   (1.11-1.41x kernel microbench at C=8, lossless; NOT enabled in prod —
                                   was part of Build 6 C=1 +0.93 ms/step bundle, pending per-flag E2E ablation)

Note on cold NVMe spill compatibility:
  PagePacked stores 256 blocks (2048 entries) contiguously at the front of each 128 KiB
  dsgb10 page, matching kPageEntriesSlot012=2048 and kPageEntriesSlot3=4096 verbatim.
  When combining DSGB10_IDX_E8=1 with cold spill, use DSGB10_SPILL_E8=0 (raw) or
  DSGB10_SPILL_E8=3 (ExactIK) so spilled E8 indexer keys are preserved bit-exact.

Usage:
  python3 scripts/patch_ds41f_e8_indexer.py <ds41f_dir> [--dry-run] [--check]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MARKER = "PEARL_LIVE_E8_INDEXER_V1"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements, 1):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx} not found in {path}:\n{old[:280]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx} matched {count} times (ambiguous) in {path}:\n{old[:280]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} (all {len(replacements)} anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied)")
    return "ok"


# ---------------------------------------------------------------------------
# CUDA code snippets injected into ds41f-engine (all strictly gated by env!)
# ---------------------------------------------------------------------------

INDEXER_E8_KERNELS = f"""
// ---- {MARKER}: Live GPU E8-3bit / E8-2bit + RHT Indexer Kernels (INT8 Tensor Core) ----
// Fits inside existing IndexKeys (cap*64 B k, cap*4 B sc) via PagePacked 8-key Block-SOA.
// Zero extra VRAM, 100% CUDA-graph-capture safe, supports C=1, C=8 multi-session, & reindex.

template <bool kIs3Bit>
__global__ void __launch_bounds__(128) q_prep_e8_kernel(const uint16_t* iq_pre, const float* wproj, const int* pos,
                                                        const float2* table, IndexQ q, int rows) {{
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (wid >= rows * kIdxHeads) return;
  const int r = wid / kIdxHeads, h = wid % kIdxHeads;
  const QIn qi = q_load(iq_pre + (size_t)wid * kIdxDim, pos[r], table, lane);
  const uint2 raw = qi.raw;
  float v[4] = {{__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u)}};
  if (lane >= 16) {{
#pragma unroll
    for (int j = 0; j < 2; ++j) {{
      float2 cs = qi.cs[j];
      rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
      v[2 * j] = bfround(v[2 * j]);
      v[2 * j + 1] = bfround(v[2 * j + 1]);
    }}
  }}
  pearl_e8_idx::warp_prep_query_s8<kIs3Bit>(v, wproj[wid], h, lane,
                                            reinterpret_cast<uint4*>(q.q + (size_t)wid * 128),
                                            q.w + wid, reinterpret_cast<int*>(q.sc + wid));
}}

template <pearl_e8_idx::KeyLayout LAYOUT, int RB>
__global__ void __launch_bounds__(128) score_e8_kernel(ScoreArgs a) {{
  __shared__ __align__(16) uint4 sq[RB][kIdxHeads][8];
  __shared__ int sbias[RB][kIdxHeads];
  __shared__ float sw[RB][kIdxHeads];
  __shared__ int slen[RB];
  const int r0 = blockIdx.y * RB, nr = min(RB, a.rows - r0);
  int lo = 0, n;
  if (a.blocks) {{
    n = a.nblocks * 8;
  }} else {{
    Range d = dense_range(a.pos, a.rows - 1, a.ratio, a.part, a.nparts);
    lo = d.lo;
    n = d.hi - d.lo;
  }}
  const int base = blockIdx.x * kScorePos;
  if (base >= n) return;
  const uint4* qsrc = reinterpret_cast<const uint4*>(a.q + (size_t)r0 * kIdxHeads * 128);
  for (int i = threadIdx.x; i < nr * kIdxHeads * 8; i += blockDim.x) reinterpret_cast<uint4*>(&sq[0][0][0])[i] = qsrc[i];
  for (int i = threadIdx.x; i < nr * kIdxHeads; i += blockDim.x) {{
    (&sbias[0][0])[i] = reinterpret_cast<const int*>(a.qsc)[(size_t)r0 * kIdxHeads + i];
    (&sw[0][0])[i] = a.w[(size_t)r0 * kIdxHeads + i];
  }}
  if (threadIdx.x < nr) slen[threadIdx.x] = (a.pos[r0 + threadIdx.x] + 1) / a.ratio;
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int* blist = a.blocks ? a.blocks + (size_t)r0 * a.nblocks : nullptr;
  const uint8_t* scb = reinterpret_cast<const uint8_t*>(a.ksc);
  for (int tile = 0; tile < kScoreTiles; ++tile) {{
    const int i0 = base + (warp * kScoreTiles + tile) * 16;
    if (i0 >= n) break;
    const auto tk = pearl_e8_idx::load_tile_e8<LAYOUT>(a.k, scb, blist, a.nblocks, i0, n, lo, lane);
    const auto u = pearl_e8_idx::unpack_tile_u8<LAYOUT>(tk);
    for (int rr = 0; rr < nr; ++rr)
      pearl_e8_idx::score_tile_row_e8(u, tk.p0, tk.p1, tk.sc01, sq[rr], sw[rr], sbias[rr], slen[rr], i0, lo,
                                      a.keys + (size_t)(r0 + rr) * a.keys_stride,
                                      a.bkeys ? a.bkeys + (size_t)(r0 + rr) * a.bkeys_stride : nullptr, lane);
  }}
}}

template <pearl_e8_idx::KeyLayout LAYOUT, bool kSlots>
__global__ void __launch_bounds__(kSelThreads) index_fused_e8_kernel(IndexFusedArgs a) {{
  __shared__ __align__(16) uint4 sq[kIdxHeads][8];
  __shared__ int sbias[kIdxHeads];
  __shared__ float sw[kIdxHeads];
  __shared__ int last;
  pdl_trigger();
  pdl_wait();
  const ScoreArgs& s = a.sc;
  const int r = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int lo = 0, n;
  if (s.blocks) {{
    n = s.nblocks * 8;
  }} else {{
    Range d = dense_range(s.pos, kSlots ? session_last(s.slot, s.rows, r) : s.rows - 1, s.ratio, s.part, s.nparts);
    lo = d.lo;
    n = d.hi - d.lo;
  }}
  const int base = blockIdx.x * kFusedPos, p = s.pos[r];
  if (base < n) {{
    const int* blist = s.blocks ? s.blocks + (size_t)r * s.nblocks : nullptr;
    const size_t slot_off = kSlots ? (size_t)s.slot[r] * (size_t)s.slot_entries : 0ull;
    const uint8_t* kb = s.k + slot_off * 64ull;
    const uint8_t* scb = reinterpret_cast<const uint8_t*>(s.ksc) + slot_off * 4ull;
    pearl_e8_idx::TileKeysE8<LAYOUT> tk[kScoreTiles];
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) {{
      const int i0 = base + (warp * kScoreTiles + tile) * 16;
      if (i0 < n) tk[tile] = pearl_e8_idx::load_tile_e8<LAYOUT>(kb, scb, blist, s.nblocks, i0, n, lo, lane);
    }}
    const QIn qi = q_load(a.iq_pre + ((size_t)r * kIdxHeads + warp) * kIdxDim, p, a.table, lane);
    const uint2 raw = qi.raw;
    float v[4] = {{__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                  __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u)}};
    if (lane >= 16) {{
#pragma unroll
      for (int j = 0; j < 2; ++j) {{
        float2 cs = qi.cs[j];
        rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
        v[2 * j] = bfround(v[2 * j]);
        v[2 * j + 1] = bfround(v[2 * j + 1]);
      }}
    }}
    pearl_e8_idx::warp_prep_query_s8<pearl_e8_idx::layout_is_3bit<LAYOUT>()>(
        v, a.wproj[(size_t)r * kIdxHeads + warp], warp, lane, sq[warp], &sw[warp], &sbias[warp]);
    __syncthreads();
    const int len = (p + 1) / s.ratio;
    uint16_t* krow = s.keys + (size_t)r * s.keys_stride;
    uint16_t* brow = s.bkeys ? s.bkeys + (size_t)r * s.bkeys_stride : nullptr;
#pragma unroll
    for (int tile = 0; tile < kScoreTiles; ++tile) {{
      const int i0 = base + (warp * kScoreTiles + tile) * 16;
      if (i0 < n) {{
        const auto u = pearl_e8_idx::unpack_tile_u8<LAYOUT>(tk[tile]);
        pearl_e8_idx::score_tile_row_e8(u, tk[tile].p0, tk[tile].p1, tk[tile].sc01, sq, sw, sbias, len, i0, lo, krow,
                                        brow, lane);
      }}
    }}
  }}
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(a.counters + r, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  select_row<true>(a.top, r);
  if (a.pool.out_pos) {{
    __syncthreads();
    select_row<true>(a.pool, r);
  }}
  if (threadIdx.x == 0) a.counters[r] = 0;
}}

template <bool kPool>
constexpr size_t kDenseSmemE8() {{
  const size_t score_b =
      (size_t)kDenseRows * kIdxHeads * (128 + 8) + (kPool ? 2 : 1) * (size_t)kDenseRows * 4096;
  const size_t cand_b = (size_t)kDenseCand * 8;
  return score_b > cand_b ? score_b : cand_b;
}}

template <pearl_e8_idx::KeyLayout LAYOUT, bool kSlots, int kRows, bool kPool>
__global__ void __launch_bounds__(kSelThreads) index_dense_e8_kernel(IndexDenseArgs a, int elide) {{
  extern __shared__ __align__(16) uint8_t dsm[];
  __shared__ int slen[kRows], sslot[kRows];
  __shared__ int ticket;
  pdl_trigger();
  pdl_wait();
  const ScoreArgs& s = a.sc;
  const int R = s.rows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < R) {{
    slen[tid] = (s.pos[tid] + 1) / s.ratio;
    if (kSlots) sslot[tid] = s.slot[tid];
  }}
  __syncthreads();
  if (elide & 2) {{
    bool all_short = (a.top.kmax == 512);
    for (int r = 0; r < R && all_short; ++r) {{
      const int len = slen[r];
      if (len < 0 || len > a.top.kmax) all_short = false;
      else if (s.blocks && len > s.nblocks * 8) all_short = false;
      else if (kPool && ((len + 7) >> 3) > a.pool.kmax) all_short = false;
    }}
    if (all_short) {{
      for (int r = blockIdx.x; r < R; r += gridDim.x) {{
        const int len = slen[r];
        int* tp = a.top.out_pos + (size_t)r * a.top.out_stride;
        for (int j = tid; j < a.top.kmax; j += kSelThreads) tp[j] = j < len ? j : -1;
        if constexpr (kPool) {{
          const int nb = (len + 7) >> 3;
          int* pp = a.pool.out_pos + (size_t)r * a.pool.out_stride;
          for (int j = tid; j < a.pool.kmax; j += kSelThreads) pp[j] = j < nb ? j : -1;
        }}
      }}
      return;
    }}
  }}
  auto block_scan_n = [&](int r) {{
    if (elide & 1) return min(s.nblocks * 8, (max(0, slen[r]) + 7) & ~7);
    return s.nblocks * 8;
  }};
  auto last_of = [&](int r) {{
    if (kSlots)
      while (r + 1 < R && sslot[r + 1] == sslot[r]) ++r;
    else
      r = R - 1;
    return r;
  }};
  uint4(*sq)[kIdxHeads][8] = reinterpret_cast<uint4(*)[kIdxHeads][8]>(dsm);
  float* sw_eff = reinterpret_cast<float*>(dsm + (size_t)kDenseRows * kIdxHeads * 128);
  int* sq_bias = reinterpret_cast<int*>(sw_eff + kDenseRows * kIdxHeads);
  uint32_t* hk = reinterpret_cast<uint32_t*>(sq_bias + kDenseRows * kIdxHeads);
  uint32_t* hb = kPool ? (hk + kDenseRows * 1024) : nullptr;
  uint32_t* gk = a.scratch + kDenseHist;
  uint32_t* gb = gk + kRows * 2048;

  const int G = gridDim.x;
  int s0 = 0, s1 = R, n = 0, Gs = G, bl = blockIdx.x;
  if (s.blocks) {{
    n = block_scan_n(blockIdx.x % R);
  }} else if (!kSlots || last_of(0) == R - 1) {{
    n = slen[R - 1];
  }} else {{
    int S = 0, W = 0;
    for (int e, a0 = 0; a0 < R; a0 = e) {{
      e = last_of(a0) + 1;
      ++S;
      W += (e - a0) * ((slen[e - 1] + kDensePos - 1) / kDensePos);
    }}
    Gs = 0;
    for (int e, a0 = 0, off = 0; a0 < R; a0 = e, off += Gs) {{
      e = last_of(a0) + 1;
      n = slen[e - 1];
      Gs = 1 + (W ? (G - S) * ((e - a0) * ((n + kDensePos - 1) / kDensePos)) / W : 0);
      if ((int)blockIdx.x < off + Gs) {{
        s0 = a0, s1 = e, bl = blockIdx.x - off;
        break;
      }}
      if (e == R) Gs = 0;
    }}
  }}
  const int nchunks = (n + kDensePos - 1) / kDensePos, Rs = s1 - s0;
  int per = s.blocks || !Gs ? 1 : dense_per(Rs, nchunks, Gs);
  if (kRows > kDenseRows) per = min(per, kDenseRows);
  const int groups = (Rs + per - 1) / per;
  const int stride = max(1, min(nchunks, Gs / groups));
  const int r0 = s0 + bl % groups * per, r1 = min(s1, r0 + per);
  const int q0 = kRows > kDenseRows ? r0 : 0;
  int c = Gs && bl < groups * stride ? bl / groups : nchunks;
  if (c < nchunks && r0 < r1) {{
    for (int i = (r0 - q0) * 1024 + tid; i < (r1 - q0) * 1024; i += kSelThreads) {{
      hk[i] = 0;
      if constexpr (kPool) hb[i] = 0;
    }}
    const int* rb = s.blocks ? s.blocks + (size_t)r0 * s.nblocks : nullptr;
    const size_t slot_off = kSlots ? (size_t)sslot[r0] * (size_t)s.slot_entries : 0ull;
    const uint8_t* kb = s.k + slot_off * 64ull;
    const uint8_t* scb = reinterpret_cast<const uint8_t*>(s.ksc) + slot_off * 4ull;
    auto cur = pearl_e8_idx::load_tile_e8<LAYOUT>(kb, scb, rb, s.nblocks, c * kDensePos + warp * 16, n, 0, lane);
    QIn qi = q_load(a.iq_pre + ((size_t)r0 * kIdxHeads + warp) * kIdxDim, s.pos[r0], a.table, lane);
    float wq = a.wproj[r0 * kIdxHeads + warp];
    for (int r = r0; r < r1; ++r) {{
      QIn qn = qi;
      float wn = wq;
      if (r + 1 < r1) {{
        qn = q_load(a.iq_pre + ((size_t)(r + 1) * kIdxHeads + warp) * kIdxDim, s.pos[r + 1], a.table, lane);
        wn = a.wproj[(r + 1) * kIdxHeads + warp];
      }}
      const uint2 raw = qi.raw;
      float v[4] = {{__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                    __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u)}};
      if (lane >= 16) {{
#pragma unroll
        for (int j = 0; j < 2; ++j) {{
          float2 cs = qi.cs[j];
          rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
          v[2 * j] = bfround(v[2 * j]);
          v[2 * j + 1] = bfround(v[2 * j + 1]);
        }}
      }}
      pearl_e8_idx::warp_prep_query_s8<pearl_e8_idx::layout_is_3bit<LAYOUT>()>(
          v, wq, warp, lane, sq[r - q0][warp], &sw_eff[(r - q0) * kIdxHeads + warp],
          &sq_bias[(r - q0) * kIdxHeads + warp]);
      qi = qn;
      wq = wn;
    }}
    __syncthreads();
    for (; c < nchunks; c += stride) {{
      const int i0 = c * kDensePos + warp * 16;
      const auto u = pearl_e8_idx::unpack_tile_u8<LAYOUT>(cur);
      const int p0 = cur.p0, p1 = cur.p1;
      const uint32_t sc01 = cur.sc01;
      if (c + stride < nchunks)
        cur = pearl_e8_idx::load_tile_e8<LAYOUT>(kb, scb, rb, s.nblocks, i0 + stride * kDensePos, n, 0, lane);
      if (i0 < n) {{
        for (int r = r0; r < r1; ++r)
          pearl_e8_idx::score_tile_row_e8(u, p0, p1, sc01, sq[r - q0], sw_eff + (r - q0) * kIdxHeads,
                                          sq_bias + (r - q0) * kIdxHeads, slen[r], i0, 0,
                                          s.keys + (size_t)r * s.keys_stride,
                                          s.bkeys ? s.bkeys + (size_t)r * s.bkeys_stride : nullptr, lane,
                                          hk + (r - q0) * 1024, kPool ? (hb + (r - q0) * 1024) : nullptr);
      }}
    }}
    __syncthreads();
    for (int r = r0; r < r1; ++r) {{
      hist_flush(hk[(r - q0) * 1024 + tid], gk + r * 2048 + 2 * tid);
      if constexpr (kPool) hist_flush(hb[(r - q0) * 1024 + tid], gb + r * 2048 + 2 * tid);
    }}
  }}
  __threadfence();
  __syncthreads();
  if (tid == 0) ticket = atomicAdd(a.scratch, 1u);
  __syncthreads();
  const int S = min(G, R), first = ticket - (G - S);
  if (first < 0) return;
  if (tid == 0)
    while (ld_acquire(a.scratch) < (uint32_t)G) __nanosleep(32);
  __syncthreads();
  __threadfence();
  uint16_t* ckey = reinterpret_cast<uint16_t*>(dsm);
  uint32_t* cidx = reinterpret_cast<uint32_t*>(dsm + kDenseCand * 2);
  uint16_t* blist = reinterpret_cast<uint16_t*>(dsm + kDenseCand * 6);
  for (int r = first; r < R; r += S) {{
    const int nr = s.blocks ? block_scan_n(r) : slen[last_of(r)];
    select_dense(a.top, r, gk + r * 2048, nr, a.cap, ckey, cidx,
                 nr > kDenseBmax ? s.bkeys + (size_t)r * s.bkeys_stride : nullptr, blist);
    if constexpr (kPool) {{
      __syncthreads();
      select_dense(a.pool, r, gb + r * 2048, (nr + 7) / 8, a.cap, ckey, cidx, nullptr, nullptr);
    }}
    __syncthreads();
  }}
  if (tid == 0 && atomicAdd(a.scratch + 1, 1u) == (uint32_t)S - 1) {{
    a.scratch[0] = 0;
    a.scratch[1] = 0;
  }}
}}
"""

INDEXER_E8_DISPATCH = """
using DenseE8Kernel = void (*)(IndexDenseArgs, int);
template <pearl_e8_idx::KeyLayout LAYOUT>
DenseE8Kernel dense_e8_kernel_layout(bool slots, int rows, bool pool) {
  if (rows > kDenseRows) {
    if (pool) return slots ? index_dense_e8_kernel<LAYOUT, true, kMaxDecodeRows, true>
                           : index_dense_e8_kernel<LAYOUT, false, kMaxDecodeRows, true>;
    return slots ? index_dense_e8_kernel<LAYOUT, true, kMaxDecodeRows, false>
                 : index_dense_e8_kernel<LAYOUT, false, kMaxDecodeRows, false>;
  }
  if (pool) return slots ? index_dense_e8_kernel<LAYOUT, true, kDenseRows, true>
                         : index_dense_e8_kernel<LAYOUT, false, kDenseRows, true>;
  return slots ? index_dense_e8_kernel<LAYOUT, true, kDenseRows, false>
               : index_dense_e8_kernel<LAYOUT, false, kDenseRows, false>;
}
DenseE8Kernel dense_e8_kernel(int mode, bool slots, int rows, bool pool) {
  if (mode == 2) return dense_e8_kernel_layout<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked>(slots, rows, pool);
  return dense_e8_kernel_layout<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked>(slots, rows, pool);
}
"""

PREFILL_INDEX_E8_KERNEL = f"""
// ---- {MARKER}: Live GPU E8-3bit/2bit + RHT Prefill Dense Indexer ----
constexpr int kSRowsE8 = 4;  // 2 * 4 * 32 * 128 = 32 KiB SMEM (fits default 48 KiB SMEM!)
struct SSmemE8 {{
  uint4 q[2][kSRowsE8][kIdxHeads][8];
  int bias[2][kSRowsE8][kIdxHeads];
  float w[2][kSRowsE8][kIdxHeads];
  int len[2][kSRowsE8];
}};

template <pearl_e8_idx::KeyLayout LAYOUT, bool POOL>
__global__ void __launch_bounds__(kSThreads) score_p_e8_kernel(SArgs a) {{
  __shared__ __align__(16) SSmemE8 sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int base = blockIdx.x * kSPos;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (base >= n || r0 >= r1) return;

  auto stage = [&](int rc, int st) {{
    const int nr = min(kSRowsE8, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 128;
    for (int i = tid; i < nr * kIdxHeads * 8; i += kSThreads)
      pa::cp16(reinterpret_cast<uint8_t*>(&sm.q[st][0][0][0]) + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {{
      pa::cp16(&sm.bias[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }}
    if (tid < nr) sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
  }};
  stage(r0, 0);
  pa::cp_commit();

  const uint8_t* scb = reinterpret_cast<const uint8_t*>(a.ksc);
  pearl_e8_idx::UnpackedTileU8 u[kSTiles];
  uint32_t sc01[kSTiles];
#pragma unroll
  for (int j = 0; j < kSTiles; ++j) {{
    const int i0 = base + (warp * kSTiles + j) * 16;
    const auto tk = pearl_e8_idx::load_tile_e8<LAYOUT>(a.k, scb, nullptr, 0, i0, n, 0, lane);
    u[j] = pearl_e8_idx::unpack_tile_u8<LAYOUT>(tk);
    sc01[j] = tk.sc01;
  }}

  const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;
  const int s0 = ((t << 1) | 0) ^ g;
  const int s1 = ((t << 1) | 1) ^ g;

  for (int rc = r0, it = 0; rc < r1; rc += kSRowsE8, ++it) {{
    const int st = it & 1, nr = min(kSRowsE8, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (rc + kSRowsE8 < r1) stage(rc + kSRowsE8, st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {{
      const int len = sm.len[st][rr];
      uint32_t kv[kSTiles], bk0[kSTiles], bk1[kSTiles];
      if (base < len) {{
        float acc0[kSTiles], acc1[kSTiles];
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) acc0[j] = acc1[j] = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {{
          const int h = nt * 8 + g;
          const uint4 qv0 = sm.q[st][rr][h][s0];
          const uint4 qv1 = sm.q[st][rr][h][s1];
          const int2 qb = *reinterpret_cast<const int2*>(&sm.bias[st][rr][nt * 8 + 2 * t]);
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
#pragma unroll
          for (int j = 0; j < kSTiles; ++j) {{
            int d[4] = {{qb.x, qb.y, qb.x, qb.y}};
            pearl_e8_idx::mma_u8s8(d, u[j].a[0][0], u[j].a[0][1], u[j].a[0][2], u[j].a[0][3], qv0.x, qv0.y);
            pearl_e8_idx::mma_u8s8(d, u[j].a[1][0], u[j].a[1][1], u[j].a[1][2], u[j].a[1][3], qv0.z, qv0.w);
            pearl_e8_idx::mma_u8s8(d, u[j].a[2][0], u[j].a[2][1], u[j].a[2][2], u[j].a[2][3], qv1.x, qv1.y);
            pearl_e8_idx::mma_u8s8(d, u[j].a[3][0], u[j].a[3][1], u[j].a[3][2], u[j].a[3][3], qv1.z, qv1.w);
            acc0[j] = fmaf((float)max(d[0], 0), ww.x, acc0[j]);
            acc0[j] = fmaf((float)max(d[1], 0), ww.y, acc0[j]);
            acc1[j] = fmaf((float)max(d[2], 0), ww.x, acc1[j]);
            acc1[j] = fmaf((float)max(d[3], 0), ww.y, acc1[j]);
          }}
        }}
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {{
          const int i0 = base + (warp * kSTiles + j) * 16;
          acc0[j] = __fadd_rn(acc0[j], __shfl_xor_sync(0xffffffffu, acc0[j], 1));
          acc0[j] = __fadd_rn(acc0[j], __shfl_xor_sync(0xffffffffu, acc0[j], 2));
          acc1[j] = __fadd_rn(acc1[j], __shfl_xor_sync(0xffffffffu, acc1[j], 1));
          acc1[j] = __fadd_rn(acc1[j], __shfl_xor_sync(0xffffffffu, acc1[j], 2));
          acc0[j] = __fmul_rn(acc0[j], __uint_as_float(sc01[j] << 16));
          acc1[j] = __fmul_rn(acc1[j], __uint_as_float(sc01[j] & 0xFFFF0000u));
          const uint32_t key0 = i0 + g < len ? key_from_bf16(attn::f2bf(acc0[j])) : 0u;
          const uint32_t key1 = i0 + 8 + g < len ? key_from_bf16(attn::f2bf(acc1[j])) : 0u;
          kv[j] = t == 0 ? key0 : key1;
          bk0[j] = key0;
          bk1[j] = key1;
        }}
      }} else {{
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) kv[j] = bk0[j] = bk1[j] = 0;
      }}
      const int r = rc + rr;
      uint32_t wd = 0;
#pragma unroll
      for (int j = 0; j < kSTiles; ++j) {{
        const uint32_t lo = __shfl_sync(0xffffffffu, kv[j], src_lo), hi = __shfl_sync(0xffffffffu, kv[j], src_hi);
        if ((lane >> 3) == j) wd = lo | hi << 16;
      }}
      if (lane < 8 * kSTiles)
        reinterpret_cast<uint32_t*>(a.keys + (size_t)r * a.keys_stride + base + warp * kSTiles * 16)[lane] = wd;
      if constexpr (POOL) {{
        const int pin = len > 0 ? (len - 1) >> 3 : -1;
#pragma unroll
        for (int j = 0; j < kSTiles; ++j) {{
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) {{
            bk0[j] = max(bk0[j], __shfl_xor_sync(0xffffffffu, bk0[j], o));
            bk1[j] = max(bk1[j], __shfl_xor_sync(0xffffffffu, bk1[j], o));
          }}
          if (lane == 0) {{
            const int b = (base + (warp * kSTiles + j) * 16) >> 3;
            uint16_t* brow = a.bkeys + (size_t)r * a.bkeys_stride;
            brow[b] = b == pin ? 0xFFFF : (uint16_t)bk0[j];
            brow[b + 1] = b + 1 == pin ? 0xFFFF : (uint16_t)bk1[j];
          }}
        }}
      }}
    }}
  }}
}}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to derived ds41f-engine directory (containing engine/)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    hdr_src = repo_root / "experiments" / "kv_e8" / "e8_live_indexer.cuh"
    if not hdr_src.is_file():
        raise SystemExit(f"ERROR: Missing header {hdr_src}")

    ds41f = Path(args.ds41f_dir).resolve()
    eng = ds41f / "engine"
    attn_dir = eng / "attn"
    kern_dir = eng / "kernels"
    model_dir = eng / "model"

    targets = [
        attn_dir / "attn.h",
        attn_dir / "compressor.cuh",
        attn_dir / "compressor.cu",
        attn_dir / "prep.cu",
        attn_dir / "indexer.cu",
        attn_dir / "sparse_attn.cu",
        kern_dir / "prefill_comp.cu",
        kern_dir / "prefill_index.cu",
        model_dir / "prefill.cu",
    ]
    for p in targets:
        if not p.is_file():
            raise SystemExit(f"ERROR: Missing target file {p}")

    hdr_dst = attn_dir / "e8_live_indexer.cuh"
    if args.check:
        missing = [str(p.relative_to(eng)) for p in targets if MARKER not in p.read_text()]
        if not hdr_dst.is_file():
            missing.append("attn/e8_live_indexer.cuh")
        if missing:
            print(f"[unpatched] missing {MARKER} in: {', '.join(missing)}")
            sys.exit(1)
        print(f"[patched] all {len(targets)} files + attn/e8_live_indexer.cuh carry {MARKER}")
        sys.exit(0)

    print(f"Patching PearlQuant Live GPU E8 Indexer & 48-SM Attn Wave ({MARKER}) into {eng} ...")

    # 0. Install header-only CUDA codec into engine/attn/e8_live_indexer.cuh
    if args.dry_run:
        print(f"  [dry]  copy {hdr_src} -> {hdr_dst}")
    else:
        if hdr_dst.is_file() and hdr_dst.read_bytes() == hdr_src.read_bytes():
            print(f"  [skip] {hdr_dst} up to date")
        else:
            shutil.copy2(hdr_src, hdr_dst)
            print(f"  [ok]   copied {hdr_src.name} -> {hdr_dst}")

    # 1. engine/attn/attn.h
    patch_file(
        attn_dir / "attn.h",
        [
            (
                "void index_merge2(int rows, const int* cand_pos, const uint16_t* cand_key, int n, IndexSel top, const int* pcand_pos,\n"
                "                  const uint16_t* pcand_key, int pn, IndexSel pool, bool pdl, cudaStream_t s);\n"
                "\n"
                "}  // namespace attn",
                "void index_merge2(int rows, const int* cand_pos, const uint16_t* cand_key, int n, IndexSel top, const int* pcand_pos,\n"
                "                  const uint16_t* pcand_key, int pn, IndexSel pool, bool pdl, cudaStream_t s);\n"
                f"// {MARKER}: runtime opt-in gates (default 0 -> 100% unmodified upstream)\n"
                "int idx_e8_mode();\n"
                "int attn_wave_mode();\n"
                "\n"
                "}  // namespace attn",
            )
        ],
        MARKER,
        args.dry_run,
    )

    # 2. engine/attn/compressor.cuh
    patch_file(
        attn_dir / "compressor.cuh",
        [
            (
                '#include "attn/attn.h"\n'
                '#include "attn/attn_common.cuh"\n',
                '#include "attn/attn.h"\n'
                '#include "attn/attn_common.cuh"\n'
                f'#include "attn/e8_live_indexer.cuh"  // {MARKER}\n',
            ),
            (
                "__device__ __forceinline__ void emit_row(int r, bool prev, const float* kv, const float* score, const int* pos,\n"
                "                                         const CompressorWeights& w, const CompressorCarry& carry,\n"
                "                                         const float2* table, const Compressed& ckv, const IndexKeys& ik,\n"
                "                                         uint16_t* dbg_latent, int dbg_base) {",
                "__device__ __forceinline__ void emit_row(int r, bool prev, const float* kv, const float* score, const int* pos,\n"
                "                                         const CompressorWeights& w, const CompressorCarry& carry,\n"
                "                                         const float2* table, const Compressed& ckv, const IndexKeys& ik,\n"
                "                                         uint16_t* dbg_latent, int dbg_base, int e8_mode = 0) {",
            ),
            (
                "  {\n"
                "    float x = ikv[t];\n"
                "    float s = fp4_e8m0_scale(warp_max(fabsf(x)));\n"
                "    uint32_t code = fp4_code(x, s);\n"
                "    uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);\n"
                "    if ((lane & 1) == 0) ik.k[(size_t)j * (kIdxDim / 2) + fp4x128_byte(t / 2)] = (uint8_t)(code | (hi << 4));\n"
                "    if (lane == 0) ik.sc[(size_t)j * 4 + wid] = f_to_ue8m0(s);\n"
                "  }",
                "  if (e8_mode == 0) {\n"
                "    float x = ikv[t];\n"
                "    float s = fp4_e8m0_scale(warp_max(fabsf(x)));\n"
                "    uint32_t code = fp4_code(x, s);\n"
                "    uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);\n"
                "    if ((lane & 1) == 0) ik.k[(size_t)j * (kIdxDim / 2) + fp4x128_byte(t / 2)] = (uint8_t)(code | (hi << 4));\n"
                "    if (lane == 0) ik.sc[(size_t)j * 4 + wid] = f_to_ue8m0(s);\n"
                "  } else if (wid == 0) {\n"
                "    float kv4[4] = {ikv[4 * lane + 0], ikv[4 * lane + 1], ikv[4 * lane + 2], ikv[4 * lane + 3]};\n"
                "    if (e8_mode == 2)\n"
                "      pearl_e8_idx::warp_encode_key_soa<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked>(kv4, lane, j, ik.k, ik.sc);\n"
                "    else\n"
                "      pearl_e8_idx::warp_encode_key_soa<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked>(kv4, lane, j, ik.k, ik.sc);\n"
                "  }",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 3. engine/attn/compressor.cu
    patch_file(
        attn_dir / "compressor.cu",
        [
            (
                "__global__ void __launch_bounds__(128) emit_kernel(const float* kv, const float* score, const int* pos, int rows,\n"
                "                                                   CompressorWeights w, CompressorCarry carry, const float2* table,\n"
                "                                                   Compressed ckv, IndexKeys ik, uint16_t* dbg_latent, int dbg_base,\n"
                "                                                   const int* nrows, int row_base) {\n"
                "  const int r = blockIdx.x;\n"
                "  if (nrows && r >= *nrows - row_base) return;  // wide64: a pad row\n"
                "  emit_row(r, r > 0 && same_session(carry.slot, r - 1, r), kv, score, pos, w, carry_at(carry, r), table, ckv_at(ckv, r),\n"
                "           ik_at(ik, r), dbg_latent, dbg_base);\n"
                "}",
                f"// {MARKER}: pass e8_mode into emit_row\n"
                "__global__ void __launch_bounds__(128) emit_kernel(const float* kv, const float* score, const int* pos, int rows,\n"
                "                                                   CompressorWeights w, CompressorCarry carry, const float2* table,\n"
                "                                                   Compressed ckv, IndexKeys ik, uint16_t* dbg_latent, int dbg_base,\n"
                "                                                   const int* nrows, int row_base, int e8_mode) {\n"
                "  const int r = blockIdx.x;\n"
                "  if (nrows && r >= *nrows - row_base) return;  // wide64: a pad row\n"
                "  emit_row(r, r > 0 && same_session(carry.slot, r - 1, r), kv, score, pos, w, carry_at(carry, r), table, ckv_at(ckv, r),\n"
                "           ik_at(ik, r), dbg_latent, dbg_base, e8_mode);\n"
                "}",
            ),
            (
                "  emit_kernel<<<rows, 128, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, debug_latent, debug_base, nrows,\n"
                "                                   row_base);",
                "  emit_kernel<<<rows, 128, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, debug_latent, debug_base, nrows,\n"
                "                                   row_base, idx_e8_mode());",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 4. engine/attn/prep.cu
    patch_file(
        attn_dir / "prep.cu",
        [
            (
                "template <bool k16>\n"
                "__global__ void __launch_bounds__(128) decode_prep_kernel(DecodePrep a, int rows) {",
                f"// {MARKER}: pass e8_mode into decode_prep emit_row\n"
                "template <bool k16>\n"
                "__global__ void __launch_bounds__(128) decode_prep_kernel(DecodePrep a, int rows, int e8_mode) {",
            ),
            (
                "      emit_row(b, b > 0 && same_session(a.carry.slot, b - 1, b), a.ckv_proj, a.cscore, a.pos, a.cw, carry, a.table,\n"
                "               ckv_at(a.ckv, b), ik_at(a.ik, b), nullptr, 0);",
                "      emit_row(b, b > 0 && same_session(a.carry.slot, b - 1, b), a.ckv_proj, a.cscore, a.pos, a.cw, carry, a.table,\n"
                "               ckv_at(a.ckv, b), ik_at(a.ik, b), nullptr, 0, e8_mode);",
            ),
            (
                "  launch(rows > kDecodeGroup ? decode_prep_kernel<true> : decode_prep_kernel<false>, dim3(grid), dim3(128), 0, s, pdl,\n"
                "         a, rows);",
                "  launch(rows > kDecodeGroup ? decode_prep_kernel<true> : decode_prep_kernel<false>, dim3(grid), dim3(128), 0, s, pdl,\n"
                "         a, rows, idx_e8_mode());",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 5. engine/attn/indexer.cu
    patch_file(
        attn_dir / "indexer.cu",
        [
            (
                '#include "attn/attn.h"\n'
                '#include "attn/attn_common.cuh"\n',
                '#include "attn/attn.h"\n'
                '#include "attn/attn_common.cuh"\n'
                f'#include "attn/e8_live_indexer.cuh"  // {MARKER}\n',
            ),
            (
                "// index_merge of one or two candidate sets (grid.y) in one launch",
                INDEXER_E8_KERNELS + "\n// index_merge of one or two candidate sets (grid.y) in one launch",
            ),
            (
                "void index_q_prep(const uint16_t* iq_pre, const float* wproj, const int* pos, const float2* table, IndexQ q,\n"
                "                  uint16_t* debug_q, int rows, cudaStream_t s) {\n"
                "  q_prep_kernel<<<(rows * kIdxHeads + 3) / 4, 128, 0, s>>>(iq_pre, wproj, pos, table, q, debug_q, rows);\n"
                "  CUDA_CHECK(cudaGetLastError());\n"
                "}",
                "int idx_e8_mode() { return pearl_e8_idx::env_idx_e8_mode(); }\n\n"
                "void index_q_prep(const uint16_t* iq_pre, const float* wproj, const int* pos, const float2* table, IndexQ q,\n"
                "                  uint16_t* debug_q, int rows, cudaStream_t s) {\n"
                "  if (const int e8 = idx_e8_mode()) {\n"
                "    if (e8 == 2)\n"
                "      q_prep_e8_kernel<false><<<(rows * kIdxHeads + 3) / 4, 128, 0, s>>>(iq_pre, wproj, pos, table, q, rows);\n"
                "    else\n"
                "      q_prep_e8_kernel<true><<<(rows * kIdxHeads + 3) / 4, 128, 0, s>>>(iq_pre, wproj, pos, table, q, rows);\n"
                "    CUDA_CHECK(cudaGetLastError());\n"
                "    return;\n"
                "  }\n"
                "  q_prep_kernel<<<(rows * kIdxHeads + 3) / 4, 128, 0, s>>>(iq_pre, wproj, pos, table, q, debug_q, rows);\n"
                "  CUDA_CHECK(cudaGetLastError());\n"
                "}",
            ),
            (
                "  if (scan.blocks || rows == 1) {\n"
                "    score_kernel<1><<<dim3(padded / kScorePos, rows), 128, 0, s>>>(a);\n"
                "  } else {\n"
                "    score_kernel<8><<<dim3(padded / kScorePos, (rows + 7) / 8), 128, 0, s>>>(a);\n"
                "  }",
                "  if (const int e8 = idx_e8_mode()) {\n"
                "    if (e8 == 2) {\n"
                "      if (scan.blocks || rows == 1)\n"
                "        score_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, 1><<<dim3(padded / kScorePos, rows), 128, 0, s>>>(a);\n"
                "      else\n"
                "        score_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, 8><<<dim3(padded / kScorePos, (rows + 7) / 8), 128, 0, s>>>(a);\n"
                "    } else {\n"
                "      if (scan.blocks || rows == 1)\n"
                "        score_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, 1><<<dim3(padded / kScorePos, rows), 128, 0, s>>>(a);\n"
                "      else\n"
                "        score_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, 8><<<dim3(padded / kScorePos, (rows + 7) / 8), 128, 0, s>>>(a);\n"
                "    }\n"
                "  } else if (scan.blocks || rows == 1) {\n"
                "    score_kernel<1><<<dim3(padded / kScorePos, rows), 128, 0, s>>>(a);\n"
                "  } else {\n"
                "    score_kernel<8><<<dim3(padded / kScorePos, (rows + 7) / 8), 128, 0, s>>>(a);\n"
                "  }",
            ),
            (
                "  launch(ik.slot ? index_fused_kernel<true> : index_fused_kernel<false>,\n"
                "         dim3(std::max(1, (nscan + kFusedPos - 1) / kFusedPos), rows), dim3(kSelThreads), 0, s, pdl, a);",
                "  if (const int e8 = idx_e8_mode()) {\n"
                "    auto fn = (e8 == 2)\n"
                "                  ? (ik.slot ? index_fused_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, true>\n"
                "                             : index_fused_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, false>)\n"
                "                  : (ik.slot ? index_fused_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, true>\n"
                "                             : index_fused_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, false>);\n"
                "    launch(fn, dim3(std::max(1, (nscan + kFusedPos - 1) / kFusedPos), rows), dim3(kSelThreads), 0, s, pdl, a);\n"
                "    return;\n"
                "  }\n"
                "  launch(ik.slot ? index_fused_kernel<true> : index_fused_kernel<false>,\n"
                "         dim3(std::max(1, (nscan + kFusedPos - 1) / kFusedPos), rows), dim3(kSelThreads), 0, s, pdl, a);",
            ),
            (
                "int dense_sms() {  // the SM count; also the kernels' shared memory limit, once (outside any graph capture)\n"
                "  static int sms = 0;\n"
                "  if (!sms) {\n"
                "    int dev = 0;\n"
                "    CUDA_CHECK(cudaGetDevice(&dev));\n"
                "    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));\n"
                "    for (bool slots : {false, true})\n"
                "      for (int rows : {kDenseRows, kMaxDecodeRows})\n"
                "        for (int elide = 0; elide < 4; ++elide)\n"
                "          CUDA_CHECK(cudaFuncSetAttribute(dense_kernel(slots, rows, elide), cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
                "                                          (int)kDenseSmem));\n"
                "  }\n"
                "  return sms;\n"
                "}",
                INDEXER_E8_DISPATCH
                + "int dense_sms() {  // the SM count; also the kernels' shared memory limit, once (outside any graph capture)\n"
                "  static int sms = 0;\n"
                "  if (!sms) {\n"
                "    int dev = 0;\n"
                "    CUDA_CHECK(cudaGetDevice(&dev));\n"
                "    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));\n"
                "    for (bool slots : {false, true})\n"
                "      for (int rows : {kDenseRows, kMaxDecodeRows})\n"
                "        for (int elide = 0; elide < 4; ++elide)\n"
                "          CUDA_CHECK(cudaFuncSetAttribute(dense_kernel(slots, rows, elide), cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
                "                                          (int)kDenseSmem));\n"
                "    if (const int e8 = idx_e8_mode()) {\n"
                "      for (bool slots : {false, true})\n"
                "        for (int rows : {kDenseRows, kMaxDecodeRows})\n"
                "          for (bool pool : {false, true})\n"
                "            CUDA_CHECK(cudaFuncSetAttribute(dense_e8_kernel(e8, slots, rows, pool),\n"
                "                                            cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
                "                                            (int)(pool ? kDenseSmemE8<true>() : kDenseSmemE8<false>())));\n"
                "    }\n"
                "  }\n"
                "  return sms;\n"
                "}",
            ),
            (
                "  launch(dense_kernel(ik.slot, rows, elide_flags & 2), dim3(sms), dim3(kSelThreads), kDenseSmem, s, pdl, a);",
                "  if (const int e8 = idx_e8_mode()) {\n"
                "    const bool has_pool = pool.pos != nullptr;\n"
                "    launch(dense_e8_kernel(e8, ik.slot, rows, has_pool), dim3(sms), dim3(kSelThreads),\n"
                "           has_pool ? kDenseSmemE8<true>() : kDenseSmemE8<false>(), s, pdl, a, elide_flags & 2);\n"
                "    return;\n"
                "  }\n"
                "  launch(dense_kernel(ik.slot, rows, elide_flags & 2), dim3(sms), dim3(kSelThreads), kDenseSmem, s, pdl, a);",
            ),
            (
                "  launch(dense_kernel(ik.slot, rows, elide_flags & 3), dim3(sms), dim3(kSelThreads), kDenseSmem, s, pdl, a);",
                "  if (const int e8 = idx_e8_mode()) {\n"
                "    launch(dense_e8_kernel(e8, ik.slot, rows, false), dim3(sms), dim3(kSelThreads),\n"
                "           kDenseSmemE8<false>(), s, pdl, a, elide_flags & 3);\n"
                "    return;\n"
                "  }\n"
                "  launch(dense_kernel(ik.slot, rows, elide_flags & 3), dim3(sms), dim3(kSelThreads), kDenseSmem, s, pdl, a);",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 6. engine/attn/sparse_attn.cu (Bonus: GB10 48-SM adaptive split-K wave optimizer, DSGB10_ATTN_WAVE=1)
    patch_file(
        attn_dir / "sparse_attn.cu",
        [
            (
                "#include <cmath>\n",
                "#include <cmath>\n"
                "#include <cstdlib>\n"
                "#include <cstring>\n",
            ),
            (
                "void sparse_attn(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,",
                f"// {MARKER}: opt-in 48-SM wave split-K sizing (DSGB10_ATTN_WAVE=1, default 0)\n"
                "int attn_wave_mode() {\n"
                "  static const int m = []() {\n"
                "    const char* v = std::getenv(\"DSGB10_ATTN_WAVE\");\n"
                "    return (v && *v && std::strcmp(v, \"0\") != 0) ? 1 : 0;\n"
                "  }();\n"
                "  return m;\n"
                "}\n\n"
                "static int attn_wave_splits(int rows, int nblocks, int req_splits) {\n"
                "  static const int sms = []() {\n"
                "    int d = 0, v = 48;\n"
                "    CUDA_CHECK(cudaGetDevice(&d));\n"
                "    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));\n"
                "    return v > 0 ? v : 48;\n"
                "  }();\n"
                "  if (rows < 8 || req_splits <= 1 || nblocks <= 2) return req_splits;\n"
                "  int best_s = req_splits;\n"
                "  double best_cost = 1e30;\n"
                "  for (int s = 1; s <= req_splits; ++s) {\n"
                "    const int per = (nblocks + s - 1) / s;\n"
                "    const int sa = (nblocks + per - 1) / per;\n"
                "    const int waves = (rows * sa + sms - 1) / sms;\n"
                "    double cost = double(waves) * double(per);\n"
                "    if (sa > 1) cost += 0.6 * (double(rows * sa) / double(sms)) + 1.0;\n"
                "    if (cost < best_cost) {\n"
                "      best_cost = cost;\n"
                "      best_s = sa;\n"
                "    }\n"
                "  }\n"
                "  return best_s;\n"
                "}\n\n"
                "void sparse_attn(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,",
            ),
            (
                "  a.nblocks = a.nwin + kmax / kBlk;\n"
                "  splits = std::max(1, std::min(splits, a.nblocks));",
                "  a.nblocks = a.nwin + kmax / kBlk;\n"
                "  splits = std::max(1, std::min(splits, a.nblocks));\n"
                "  if (attn_wave_mode() && !wb.lo && !wb.hi && splits > 1)\n"
                "    splits = attn_wave_splits(rows, a.nblocks, splits);",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 7. engine/kernels/prefill_comp.cu
    patch_file(
        kern_dir / "prefill_comp.cu",
        [
            (
                '#include "attn/attn_common.cuh"\n',
                '#include "attn/attn_common.cuh"\n'
                f'#include "attn/e8_live_indexer.cuh"  // {MARKER}\n',
            ),
            (
                "__global__ void __launch_bounds__(kEThreads) emit_p_kernel(const float* __restrict__ kv, const float* __restrict__ score,\n"
                "                                                           const int* __restrict__ pos, int rows,\n"
                "                                                           attn::CompressorWeights w, attn::CompressorCarry carry,\n"
                "                                                           const float2* __restrict__ table, attn::Compressed ckv,\n"
                "                                                           attn::IndexKeys ik) {",
                "__global__ void __launch_bounds__(kEThreads) emit_p_kernel(const float* __restrict__ kv, const float* __restrict__ score,\n"
                "                                                           const int* __restrict__ pos, int rows,\n"
                "                                                           attn::CompressorWeights w, attn::CompressorCarry carry,\n"
                "                                                           const float2* __restrict__ table, attn::Compressed ckv,\n"
                "                                                           attn::IndexKeys ik, int e8_mode) {",
            ),
            (
                "      const float s = attn::fp4_e8m0_scale(attn::warp_max(fabsf(x)));\n"
                "      const uint32_t code = attn::fp4_code(x, s);\n"
                "      const uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);\n"
                "      if ((lane & 1) == 0) ik.k[(size_t)j * (kIdxDim / 2) + attn::fp4x128_byte(tid / 2)] = (uint8_t)(code | (hi << 4));\n"
                "      if (lane == 0) ik.sc[(size_t)j * 4 + warp] = attn::f_to_ue8m0(s);\n"
                "    }",
                "      if (e8_mode == 0) {\n"
                "        const float s = attn::fp4_e8m0_scale(attn::warp_max(fabsf(x)));\n"
                "        const uint32_t code = attn::fp4_code(x, s);\n"
                "        const uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);\n"
                "        if ((lane & 1) == 0) ik.k[(size_t)j * (kIdxDim / 2) + attn::fp4x128_byte(tid / 2)] = (uint8_t)(code | (hi << 4));\n"
                "        if (lane == 0) ik.sc[(size_t)j * 4 + warp] = attn::f_to_ue8m0(s);\n"
                "      } else {\n"
                "        sm.ikv[e][tid] = x;\n"
                "      }\n"
                "    }\n"
                "    if (e8_mode != 0) {\n"
                "      __syncthreads();\n"
                "      for (int e = warp; e < ne; e += 4) {\n"
                "        const int r = sm.list[e0 + e], j = pos[r] / ratio;\n"
                "        float kv4[4] = {sm.ikv[e][4 * lane + 0], sm.ikv[e][4 * lane + 1], sm.ikv[e][4 * lane + 2], sm.ikv[e][4 * lane + 3]};\n"
                "        if (e8_mode == 2)\n"
                "          pearl_e8_idx::warp_encode_key_soa<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked>(kv4, lane, j, ik.k, ik.sc);\n"
                "        else\n"
                "          pearl_e8_idx::warp_encode_key_soa<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked>(kv4, lane, j, ik.k, ik.sc);\n"
                "      }\n"
                "    }",
            ),
            (
                "  emit_p_kernel<<<(rows + per - 1) / per, kEThreads, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik);",
                "  emit_p_kernel<<<(rows + per - 1) / per, kEThreads, 0, s>>>(kv, score, pos, rows, w, carry, table, ckv, ik, attn::idx_e8_mode());",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 8. engine/kernels/prefill_index.cu
    patch_file(
        kern_dir / "prefill_index.cu",
        [
            (
                '#include "attn/attn_common.cuh"\n',
                '#include "attn/attn_common.cuh"\n'
                f'#include "attn/e8_live_indexer.cuh"  // {MARKER}\n',
            ),
            (
                "}  // namespace\n\nvoid index_score_p(",
                PREFILL_INDEX_E8_KERNEL + "\n}  // namespace\n\nvoid index_score_p(",
            ),
            (
                "  const int rchunks = (rows + kSRows - 1) / kSRows;\n"
                "  const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));\n"
                "  const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * kSRows;\n"
                "  SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),\n"
                "          keys, keys_stride, bkeys, bkeys_stride};\n"
                "  dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);\n"
                "  if (bkeys)\n"
                "    score_p_kernel<true><<<grid, kSThreads, 0, s>>>(a);\n"
                "  else\n"
                "    score_p_kernel<false><<<grid, kSThreads, 0, s>>>(a);",
                "  const int e8 = attn::idx_e8_mode();\n"
                "  const int sr = e8 ? kSRowsE8 : kSRows;\n"
                "  const int rchunks = (rows + sr - 1) / sr;\n"
                "  const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));\n"
                "  const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * sr;\n"
                "  SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),\n"
                "          keys, keys_stride, bkeys, bkeys_stride};\n"
                "  dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);\n"
                "  if (e8 == 2) {\n"
                "    if (bkeys)\n"
                "      score_p_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, true><<<grid, kSThreads, 0, s>>>(a);\n"
                "    else\n"
                "      score_p_e8_kernel<pearl_e8_idx::KeyLayout::kE8_2Bit_PagePacked, false><<<grid, kSThreads, 0, s>>>(a);\n"
                "  } else if (e8 != 0) {\n"
                "    if (bkeys)\n"
                "      score_p_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, true><<<grid, kSThreads, 0, s>>>(a);\n"
                "    else\n"
                "      score_p_e8_kernel<pearl_e8_idx::KeyLayout::kE8_3Bit_PagePacked, false><<<grid, kSThreads, 0, s>>>(a);\n"
                "  } else if (bkeys) {\n"
                "    score_p_kernel<true><<<grid, kSThreads, 0, s>>>(a);\n"
                "  } else {\n"
                "    score_p_kernel<false><<<grid, kSThreads, 0, s>>>(a);\n"
                "  }",
            ),
            (
                "    const attn::IndexQ qb{q.q + (size_t)r0 * kIdxHeads * 64, q.sc + (size_t)r0 * kIdxHeads, q.w + (size_t)r0 * kIdxHeads};",
                "    const size_t q_head_bytes = attn::idx_e8_mode() ? 128ull : 64ull;\n"
                "    const attn::IndexQ qb{q.q + (size_t)r0 * kIdxHeads * q_head_bytes, q.sc + (size_t)r0 * kIdxHeads, q.w + (size_t)r0 * kIdxHeads};",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    # 9. engine/model/prefill.cu
    patch_file(
        model_dir / "prefill.cu",
        [
            (
                "    bind(p.iqf, (size_t)Q * kIdxHeads * 64);",
                f"    bind(p.iqf, (size_t)Q * kIdxHeads * (attn::idx_e8_mode() ? 128 : 64));  // {MARKER}",
            ),
            (
                "  const bool local_emit = pf_local_pair() && (a & 3) == 0 && M >= 64 && (a + 4 * p.rq) <= k.cap;",
                "  const bool local_emit = pf_local_pair() && !attn::idx_e8_mode() && (a & 3) == 0 && M >= 64 && (a + 4 * p.rq) <= k.cap;",
            ),
        ],
        MARKER,
        args.dry_run,
    )

    print("Done!" if not args.dry_run else "Dry-run verified cleanly (all anchors matched)!")


if __name__ == "__main__":
    main()
