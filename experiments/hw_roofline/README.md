# Track E — Hardware Roofline Attack on 4× GB10 (`sm_121a`)

Real-silicon A/B engineering investigation across three pure hardware bottlenecks on 4× NVIDIA DGX Spark (`GB10`, `sm_121a`, 48 SMs, 101 KB SMEM/SM, 24 MiB L2, 273 GB/s LPDDR5X, switchless 200GbE ConnectX-7 dual-PCIe-domain RoCE v2 ring).

All benchmarks were compiled with CUDA 13 (`nvcc -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a`) and run strictly interleaved back-to-back in the same binary on `spark-1` so A/B ratios are rock-solid even alongside background `pearl_idle` activity.

---

> **End-to-End Status & Regression Caveat (See [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](../../docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)):**
> All speedups in the tables below are **isolated collective or cold-L2 kernel microbenchmarks** — NOT end-to-end `tok/s` wins. Both `DSGB10_RING_TURBO` and `DSGB10_GEMV_ROOFLINE` are **opt-in (`default 0`, NOT enabled in production `start.sh`)**. When bundled with `ATTN_WAVE=1` / `CERT=1` in full-engine 10-repeat `Build 6` ([`benchmarks/goal10_6way_report.md`](../../benchmarks/goal10_6way_report.md)), `C=1` 64K decode **regressed by `+0.93 ms/step` (`27.78 → 28.71 ms/step`, `-2.9%` Norm tok/s)** specifically on `2, 3, 5, 7`-row decode steps. Do **not** enable these flags in production until individually ablated end-to-end. Note also that `patch_ds41f_gemv_roofline.py` patches only `wo_b` and `wq_b` (`lm_fp8` is not patched).

## Executive Summary

| Track | Hypothesis | Real GB10 / ConnectX-7 Microbench Result (NOT E2E) | Verdict & Deliverable |
|---|---|---|---|
| **E1: Switchless Ring (`comm/ring.cpp`)** | 4-chunk cut-through pipelined relay + Relay-A-first `post_direct` ordering | Isolated relay microbench: **`1.100×` (40 KB), `1.188×` (320 KB), `1.260×` (640 KB), `1.290×` (1.31 MB)** (`-28.5 µs`/collective); 100% bit-exact, zero GPU kernel changes | **OPT-IN PATCH (NOT enabled in prod; needs E2E `C=1` ablation):** [`scripts/patch_ds41f_ring_turbo.py`](../../scripts/patch_ds41f_ring_turbo.py) (`DSGB10_RING_TURBO=1`) |
| **E1 (Dead Ends)** | Lockless `ibv_alloc_td` Thread Domain, `max_inline=512..768`, CQ poll guard | TD supported (`LOCKLESS_TD`), `max_inline` up to `828 B`, but uncontended libmlx5 spinlock is ~2 ns (`112 vs 128 ns` post, `34.9 vs 35.7 ns` 4-CQ poll) and inline 512–768 B is `0.96–0.98×` vs DMA | **HONEST WALL:** Documented below; optional `DSGB10_RING_POLL_GUARD=1` (default `0`, regresses round-trip `+7.3%`) |
| **E2: `C=1` LPDDR5X Roofline (`gemv_fp8`/`fp4`)** | PTX L2 hints (`evict_first`, `256B`) + 48-SM persistent + `(MT, wk)` occupancy geometry | PTX L2 hints = **`0.996–1.003×`**. Persistent 48-SM = **`0.91×`**. Cold-L2 microbench: `MT=1, wk=8` on `wo_b` = `1.050×` @ M=4, `1.025×` @ M=1 (`MT=1, wk=16` 0-ULP = `1.003×` @ M=1); `wq_b` = `1.028×`; `lm_fp8` = `1.060×` (microbench only — unpatched) | **OPT-IN PATCH (NOT enabled in prod; part of Build 6 `+0.93 ms/step` `C=1` regression — needs E2E ablation):** [`scripts/patch_ds41f_gemv_roofline.py`](../../scripts/patch_ds41f_gemv_roofline.py) (`DSGB10_GEMV_ROOFLINE=1` or `=2`) |
| **E3: `C=8` Grouped `moe_prefill` (`R=20..64`)** | Native Blackwell `mxf4nvf4` (`e2m1×e2m1`) vs `mxf8f6f4` (`e4m3×e2m1`), compact `kTileRows=16`, and `moe.cu` `e2m1x8_expand` | Zero-repack `mxf4nvf4` works on Mia's exact on-disk FP4 weights (`cos = 0.9757`), **but** `moe_prefill` already uses native `mxf8f6f4` and is 100% LPDDR5X weight-BW bound at `R=20..64` (`AI ~ 3–6 FLOPs/B` vs 1000 ridge) -> **`1.00×`** speed with lower precision. In `moe.cu`, `e2m1x8+bid` gives `+1.0%` at `G=1` (`R<=16`) but **`-7.3%` regression at `G=2`** due to nvcc CSE register hoisting across the unrolled row-group loop! | **HONEST WALL:** Do NOT replace `mxf8f6f4` with lossy `mxf4nvf4` in `moe_prefill` at `R=20..64`; do NOT hoist `e2m1x8` across `G>=2` in `moe.cu` |

---

## Detailed Real-Silicon Measurements

### 1. Attack E1 — Switchless Ring Collectives (`experiments/hw_roofline/bench_ring_turbo.cu`)

Hardware probed on `spark-1` (Cortex-X925 core 7, ConnectX-7 dual-PCIe-domain `rocep1s0f0` / `roceP2p1s0f0` / `rocep1s0f1` / `roceP2p1s0f1`, 200 Gb/s per QSFP port):

#### Hardware Capability Probe
- `ibv_alloc_td` + `ibv_alloc_parent_domain`: **Supported** (`LOCKLESS_TD`)
- `max_inline_data`: `256 -> 316 B` (OK), `512 -> 572 B` (OK), `768 -> 828 B` (OK), `956+ B` (`EINVAL`)

#### Proxy Spin-Loop & Libmlx5 Overhead
| Configuration | 4-CQ Spin Iter | GPU→Proxy→GPU Round-Trip | Single `ibv_post_send` (16–81920 B) |
|---|---:|---:|---:|
| Plain PD (baseline `ring.cpp`) | `34.9 ns` | `2.345 µs` (`0.188 ms / 80 colls`) | `112–128 ns` |
| Lockless TD (`ibv_alloc_td`) | `35.7 ns` (`0.98×`) | `2.379 µs` | `112–128 ns` (`1.00×`) |
| Inflight-guarded (`inflight_sig > 0`) | `1.4 ns` (**`25.7×`**) | `2.516 µs` (tight `LDAR` hammers C2C dir) | — |

#### 2-Hop Switchless Relay (`D0 -> D1`): 1-Chunk Store-and-Forward vs 2/4-Chunk Cut-Through Pipelining
| Part `A` Bytes (All-Exchange `n = 2A`) | Baseline `K=1` | `K=2` Cut-Through | `K=4` Cut-Through | `K=4` Speedup & Savings |
|---|---:|---:|---:|---:|
| `5,120 B` (`n = 10 KB`, `C=1` attn) | `8.34 µs` | `9.12 µs` (`0.914×`) | `9.15 µs` (`0.911×`) | Below threshold (`cut_min=20480` keeps `K=1`) |
| `10,240 B` (`n = 20 KB`, `C=1` FFN) | `9.28 µs` | `10.70 µs` (`0.867×`) | `9.38 µs` (`0.990×`) | Crossover |
| `20,480 B` (`n = 40 KB`, `C=1` spec `R=4`) | `12.67 µs` | `13.63 µs` (`0.930×`) | **`11.52 µs`** | **`1.100×` (`-1.15 µs`)** |
| `40,960 B` (`n = 80 KB`, `R=4` FFN / `R=8` attn) | `17.65 µs` | `17.47 µs` (`1.010×`) | **`16.99 µs`** | **`1.039×` (`-0.66 µs`)** |
| `81,920 B` (`n = 160 KB`, `R=8` FFN / `R=16` attn) | `24.26 µs` | `23.46 µs` (`1.034×`) | **`23.04 µs`** | **`1.053×` (`-1.22 µs`)** |
| `163,840 B` (`n = 320 KB`, `R=16` FFN / `R=32` attn) | `40.29 µs` | `34.13 µs` (`1.180×`) | **`33.90 µs`** | **`1.188×` (`-6.39 µs`)** |
| `327,680 B` (`n = 640 KB`, `R=32` FFN / `R=64` attn) | `71.54 µs` | `60.93 µs` (`1.174×`) | **`56.78 µs`** | **`1.260×` (`-14.76 µs`)** |
| `655,360 B` (`n = 1.31 MB`, `R=64` FFN / prefill) | `126.96 µs` | `106.18 µs` (`1.196×`) | **`98.45 µs`** | **`1.290×` (`-28.51 µs`)** |

**Design of `patch_ds41f_ring_turbo.py`:**
- Expands private `kFlagsPerParity` inside `ring.cpp` from `8` to `16` (`kCutPrev0..2`, `kCutNext0..2`; `DevChannel` and all GPU kernels untouched).
- Chains all `K` `(write(A_c), set_flag(cut_c))` into ONE `post_chain` call (zero extra sender doorbells).
- Automatic coalescing on the relay proxy: if `kFromNextA` arrives before an intermediate cut-through flag is polled, the tail `[relay_sent, r.len)` is sent in one contiguous write + `kOpp0`/`kOpp1` (strict RC QP ordering, exact `done_relay_other + 1 >= next_relay` buffer-safety guard preserved).
- Also reorders `post_direct` to post BOTH 2-hop Part A chains (`to_next[0]` A, `to_prev[0]` A) before the 1-hop Part B chains (`to_next[1]` B, `to_prev[1]` B).

---

### 2. Attack E2 — `C=1` LPDDR5X Weight-Bandwidth Roofline (`experiments/hw_roofline/bench_lpddr5x_hints.cu`)

Strictly interleaved (`H0, H1, H2, H3` inside the same loop, cold-L2 rotating weight pool, p20 quiet-GPU floor):

#### PTX Cache Hints & L2 KV-Retention (Honest Hardware Wall)
- **128 MiB Pure Streaming:** `H0_base` = `250.9 GB/s`, `H1_L2:256B` = `250.9 GB/s (1.000×)`, `H2_evict_first` = `250.8 GB/s (1.000×)`, `H3_evict_first+256B` = `251.0 GB/s (1.000×)`.
- **12 MiB Normal-`__ldg` KV + 32 MiB Weight Stream + 12 MiB KV Re-read:** ALL four variants retain 100% of KV in L2 (`9.9 µs` = `1268.4 GB/s` re-read, `149.7–150.6 µs` total = `1.000×`) because `ld.global.nc.L1::no_allocate` on Blackwell GB10 already avoids evicting reused L2 lines!
- **`gemv_fp4` (`N=32320, K=5120`, `M=1,4,8`):** `H0_base` already hits **`318.7 µs` (`275.9 GB/s` = 101% of 273 GB/s nominal LPDDR5X peak!)**; `H1/H2/H3` are `0.996–1.000×`.
- **48-SM Persistent Loop (`p96`, `p144`):** `0.90–0.94×` (slower than hardware GigaThread CTA scheduling due to inter-tile `__syncthreads()`).

#### Real Win: Decode `gemv_fp8` `(MT, wk)` Occupancy Geometry on Exact DeepSeek-V4.1-Flash Shapes
| Shape (TP=4) | Rows `M` | `MT=2, wk=stock` | `MT=1, wk=stock` (0-ULP Exact) | `MT=1, wk=alt` | Best BW & Speedup |
|---|---:|---:|---:|---:|---|
| `wqa+wkv (448×5120)` | `1` | `13.8 µs` | **`12.7 µs` (`1.091×`)** | `12.7 µs` (`wk=8`) | `181.2 GB/s` (`1.091×`; already `mt=1` in stock) |
| `wqa+wkv (448×5120)` | `4` | `14.7 µs` | **`12.7 µs` (`1.153×`)** | `12.7 µs` (`wk=8`) | `180.3 GB/s` (`1.153×`) |
| `wq_b (8192×1280)` | `1` | `41.4 µs` | **`40.3 µs` (`1.028×`)** | `40.2 µs` (`wk=4`) | **`260.9 GB/s` (`1.030×`)** |
| `wo_b (5120×2048)` | `1` | `42.5 µs` | `42.3 µs` (`1.003×`) | **`41.4 µs` (`wk=8`)** | **`253.3 GB/s` (`1.025×`)** |
| `wo_b (5120×2048)` | `4` | `44.6 µs` | `43.4 µs` (`1.028×`) | **`42.5 µs` (`wk=8`)** | **`246.8 GB/s` (`1.050×`, `-84 µs/step` across 40L)** |
| `lm_fp8 (32320×5120)` | `1` | `674.3 µs` | **`636.1 µs` (`1.060×`)** | `641.0 µs` (`wk=8`) | **`259.3 GB/s` (`-38.2 µs`)** |
| `lm_fp8 (32320×5120)` | `4` | `648.7 µs` | **`632.4 µs` (`1.026×`)** | `638.4 µs` (`wk=8`) | **`259.5 GB/s` (`-16.3 µs`)** |

---

### 3. Attack E3 — `C=8` Grouped `moe_prefill` & `moe.cu` (`experiments/mxf4_gemv/bench_moe_prefill_mxf4.cu`, `bench_moe_e2m1x8.cu`)

- **Zero-Repack Native `mxf4nvf4` Verified (`cos = 0.9757`):** We proved Mia's existing on-disk `W1/W3/W2` FP4 weights map directly to `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64` with contiguous activation nibble packing and **zero weight re-layout**.
- **Roofline Wall at `R = 20..64`:** Unlike `gemv_fp4.cu` (which used software `widen16_fp4` + BF16 MMA), `moe_prefill` (`k_moe_up_p` / `k_moe_down_p`) **already uses native Blackwell `mma.sync.kind::mxf8f6f4`**. At `M = 20..64`, average active rows per routed expert is `1.5–2.0` (`AI ~ 3–6 FLOPs/byte`), so both `mxf8f6f4` and `mxf4nvf4` read identical FP4 weight bytes at the same LPDDR5X ceiling (`1.00×`, `P1 Opt-16` 0-ULP bit-exact matches or beats `P2 MXF4-16` at every `M`).
- **`moe.cu` Register-Pressure Wall (`bench_moe_e2m1x8.cu`):** Replacing `e2m1x4_expand` with `e2m1x8_expand` + `mma_e4m3_e2m1_bid` is bit-exact (`bit_diff = 0`) and gains **`1.010×`** at `G=1` (`R<=16`), but causes **`0.927×` (`-7.3%`)** at `G=2` (`R=17..32`) because `nvcc` CSE hoists `e2m1x8_expand` across the unrolled `G` loop, crossing the register occupancy cliff. Kept unpatched to protect `DSGB10_WIDE_EXACT=95` `C=8` performance.

---

## Isolated `:8899` 4-Spark A/B Test Commands

Apply both clean, idempotent patchers to the test build of `ds41f-engine`:
```bash
python3 scripts/patch_ds41f_ring_turbo.py <ds41f_dir>
python3 scripts/patch_ds41f_gemv_roofline.py <ds41f_dir>
```

### Env Vars for A/B Testing (all default `0` = stock bit-identical)
```bash
# Baseline: omit all flags below (or set =0)

# Track E1 (Switchless Ring Turbo — 100% bit-exact; biggest win on C=8 / wide64 / spec R>=4 / prefill):
DSGB10_RING_TURBO=1          # enables cut=4 (min=20480 B) + critical-path-first A-before-B ordering
# Optional tuning knobs:
#   DSGB10_RING_CUT=4        # 0 (off), 2, or 4 cut-through sub-chunks on Part A
#   DSGB10_RING_CUT_MIN=20480# minimum Part A bytes to split (20480 = n>=40KB all-exchange / n>=160KB RS)
#   DSGB10_RING_A_FIRST=1    # post both 2-hop Part A chains before Part B chains
#   DSGB10_RING_POLL_GUARD=0 # optional inflight_sig guard on ibv_poll_cq (default 0)

# Track E2 (Decode GEMV Roofline — C=1 & R=1..8 wo_b/wq_b):
DSGB10_GEMV_ROOFLINE=1       # wo_b mt=1,wk=8 (+5.0% @ M=4, +2.5% @ M=1) + wq_b mt=1,wk=8 (+2.8%)
# Or strict 0-ULP bit-exact mode (keeps original wk=16 on wo_b):
#   DSGB10_GEMV_ROOFLINE=2
```
