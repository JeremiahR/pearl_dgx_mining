# Track B: Batched Certified FP8 LM Head (`DSGB10_CERT_BATCH=1`) + Wide Coded-Head GEMM (`DSGB10_WIDE_HEAD=1`)

## Overview
Two opt-in, CUDA-graph-capture-safe wide64 LM-head optimizations for DeepSeek-V4.1-Flash-1214 on 4x NVIDIA GB10 (`sm_121a`), delivered via idempotent patcher [patch_ds41f_cert_batch.py](../../scripts/patch_ds41f_cert_batch.py):

1. **`DSGB10_CERT_BATCH=1`** (requires `DSGB10_CERT=1`, default `0`):
   - Extends Mia's bit-exact Certified FP8 LM Head from `R <= 16` (`kCertRows = 16`) to **all wide64 buckets (`R = 20, 24, 28, 32, 40, 48, 56, 64`)** across Mode 0 (greedy), Mode 1 (untruncated Gumbel-max), and Mode 2 (certified top-p nucleus with 6-branch exact fallback switch `h_fb`).
   - Uses M-matched FP8->BF16 widened Tensor-Core coarse GEMM (`dsk::gemm_fp8w_f32_wide`: `BM=32, BN=64` for `R <= 32`, `BM=64, BN=64` for `R <= 64`, avoiding `gemm_fp8w_f32_p`'s `BM=128` waste — `-0.10 ms` faster than upstream `gemm_fp8w_f32_p`, reaching **238.7 GB/s** on GB10!).
   - Uses a zero-atomic **per-16-row-group mask** (`uint8_t mask[4 * kCertCtas]`, 8 KB) with vectorized `float4` mask scanning and skips redundant `-INFINITY` writes on pruned CTAs (verified safe against all 4 `cert.mask` guards in `sample.cu`).
   - Runs bit-exact sparse wide BF16X survivor kernel (`dsk::gemv_bf16x_rows_masked`) with register-cached tile headers and `KU=2` for `G >= 3` (cutting register spills from 112 B stack / 180 B spill loads down to 8 B / 4 B).
   - Keeps `dsk::gemv_fp8w_f32` untouched for `R <= 16` (empirically `0.09 ms` faster than `k_gemm_fp8w_f32` at `R = 8..16`).

2. **`DSGB10_WIDE_HEAD=1`** (default `0`, `1`: `R >= 48`, `2`: all `R > 16`):
   - Zero-spill (`0 B` stack, 84 registers) `BN=64, BK=64` coded BF16X Tensor-Core GEMM (`dsk::gemm_bf16x_wide`) for uncertified wide steps (`top_k > 0`, `n_top > 0`, or `DSGB10_CERT=0`).
   - Eliminates `k_gemv16_rg<2, 4>`'s severe 168 B stack / 364 B spill loads at `R = 64` and cuts L2 activation reads by 4x (`505` CTAs vs `2020`), saving **`-0.28 to -0.35 ms/step`** in the LM-head kernel at `R = 64` vs live `DSGB10_HEADG=2` (`<0.5%` of a full `~63–89 ms` `C=8` step; note `WideBK64` is slightly *slower* than `LiveRG` at `R = 20..48` and only wins at `R = 64`).

## Real GB10 (`sm_121a`) Silicon A/B Microbenchmark Results (LM-Head Kernel Only — NOT End-to-End)
> **Scope & E2E Caveat:** The table below measures the isolated LM-head kernel (`bench_cert_batch.cu`, `p10`, synthetic Zipfian hidden states). Saving `0.30–0.58 ms` is `<1%` of an end-to-end `~63–89 ms` `C=8` decode step. In our 10-repeat full-engine audit ([`benchmarks/goal10_6way_report.md`](../../benchmarks/goal10_6way_report.md), [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](../../docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)), the verified **`+21.8%` to `+22.5%` `C=8` coding win** came primarily from unlocking wide64 (`DSGB10_BATCH_MAX_STEP_US=0`, `DSGB10_BATCH_EXACT=0`), while `DSGB10_CERT=1` was part of an unreleased decode-flag bundle that regressed `C=1` `ms/step` by `+0.93 ms` (`-2.9%`) and requires individual per-flag ablation before production enablement.

Measured on `spark-1` (`NVIDIA GB10, 48 SMs, 24 MiB L2`, CUDA 13.5, `kVocabPart=32320, kDim=5120`, realistic DeepSeek-V4.1-Flash weight/residual profile `2.67%` FP8 residual matching `docs/stack4.md`'s `2.66%`, Zipfian hidden states + 4 adversarial near-tie rows, 60 interleaved A/B iterations, un-preempted `p10` latency):

| `R` | `Serial16` (`HEADG=0`) | `LiveRG` (`HEADG=2`) | `WideBK64` (`WIDE_HEAD=1`) | `FP8_128` (upstream) | `FP8_Opt` (ours) | **`CertGreedy` (`CERT_BATCH=1`)** | **`CertTopP` (`d=8.5`)** | **Saving vs LiveRG** | **Bit-Exactness** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20 | 2.042 ms | 1.044 ms | 1.088 ms | 0.780 ms | 0.678 ms | **0.740 ms** | **0.751 ms** | **-0.305 ms (1.41×)** | 0/20 err, `bit=0`, 1.6% CTAs |
| 24 | 2.029 ms | 1.043 ms | 1.081 ms | 0.781 ms | 0.678 ms | **0.744 ms** | **0.771 ms** | **-0.299 ms (1.40×)** | 0/24 err, `bit=0`, 2.0% CTAs |
| 32 | 2.046 ms | 1.057 ms | 1.089 ms | 0.784 ms | 0.685 ms | **0.759 ms** | **0.783 ms** | **-0.298 ms (1.39×)** | 0/32 err, `bit=0`, 2.6% CTAs |
| 48 | 4.496 ms | 1.115 ms | 1.124 ms | 0.789 ms | 0.749 ms | **0.823 ms** | **0.845 ms** | **-0.292 ms (1.35×)** | 0/48 err, `bit=0`, 3.8% CTAs |
| 64 | 7.822 ms | 1.450 ms | **1.149 ms** | 0.794 ms | 0.756 ms | **0.866 ms** | **0.896 ms** | **-0.584 ms (1.68×)** | 0/64 err, `bit=0`, 4.9% CTAs |

*Note: On 4-rank TP=4 RoCE ring, `comm::argmax_rows(R)` (160–512 B) adds ~0.015 ms.*

## `batch_cost.h` & `C=8` Knob Audit
Auditing live `ds41f-1214.service` against `engine/model/batch_cost.h` and `engine/model/model.cu`:
1. **`DSGB10_BATCH_MAX_STEP_US`** (currently unset = `"auto"` = `72000 us` for `S=6..8`): **Locks `C=8` completely out of wide64** (`Rb=20` tail is `82.6 ms > 72 ms`), capping `C=8` at `R <= 16` (<=1 draft/session). Setting `DSGB10_BATCH_MAX_STEP_US=0` unlocks `Rb=24..40` on `C=8` coding (`+21.8%` verified aggregate tok/s in `goal10`, trading higher per-step latency `63 → 89 ms/step` for `15.7 → 28.6` rows/step).
2. **`DSGB10_BATCH_EXACT=0`** (currently `1` in live prod): With `DSGB10_BATCH_EXACT=1` + `DSGB10_WIDE_EXACT=95`, multi-user `C=8` wide steps bypass `moe_prefill` AND disable `DSGB10_WIDE_SH=1` shared-expert overlap! Setting `DSGB10_BATCH_EXACT=0` (keeping `DSGB10_EXACT_SOLO=136`) preserves bit-exactness on `C=1` solo steps while unlocking fast `moe_prefill` + `DSGB10_WIDE_SH=1` on `C=8` wide steps *(trade-off: trades away bit-exactness on `C=8` wide steps)*.
3. **Already optimal in live prod**: `DSGB10_WIDE_SH=1`, `DSGB10_WIDE_AR=2`, `DSGB10_END_EARLY=1`, `DSGB10_HEADG=2`, `DSGB10_FUSED16` unset (`0` = faster unfused), `DSGB10_DOWN16` unset (`2` = fastest coded-scale down16), `DSGB10_CERT_FP4` unset (`0`).

## Build & Run Standalone Benchmark (on GB10)
```bash
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a bench_cert_batch.cu -o bench_cert_batch
./bench_cert_batch
```
