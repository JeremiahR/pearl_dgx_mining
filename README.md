# pearl_dgx_mining

**Blackwell GB10 (`sm_121a`) Pearl V3/V4 Proof-of-Useful-Work (PoUW) mining fused directly into [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) TP=4 inference on 4× NVIDIA DGX Sparks — covering 100% of dense FP8 attention during prefill plus CUDA-graph-native decode-time PoUW.**

[![Version](https://img.shields.io/badge/Release-v0.4.1-c084fc?style=flat-square)](https://github.com/JeremiahR/pearl_dgx_mining/releases/tag/v0.4.1)
[![Release Pages](https://img.shields.io/badge/Release%20Pages-v0.1.0%20%E2%86%92%20v0.4.1-34d399?style=flat-square)](docs/releases/README.md)
[![Honest Audit](https://img.shields.io/badge/Audit-Honest%20Overhead%20Guide-f59e0b?style=flat-square)](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)
[![Changelog](https://img.shields.io/badge/Changelog-CHANGELOG.md-38bdf8?style=flat-square)](CHANGELOG.md)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Hardware](https://img.shields.io/badge/GPU-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&logo=nvidia&logoColor=white)](#benchmarks)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20Blackwell%20MXFP8-059669?style=flat-square)](#5-per-kernel-gb10-sm_121a-optimizations)
[![Rust](https://img.shields.io/badge/Rust-zk--pow%20ARMv9%20LTO-f59e0b?style=flat-square&logo=rust&logoColor=white)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](LICENSE)

> **Honest Overhead Summary — Read [`Gemini's Honest Look at Pearl Overhead`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md) & [`10-Repeat 6-Build Report`](benchmarks/goal10_6way_report.md):**
> Pearl inference mining overhead is **real — not zero — and also modest for daily use**. Across **10 cold repeats per build (`300` audited requests, `reused = 0`, frozen `92,732`-token codebase prompt)** against Stock Mia:
> - **Unconfounded `[PEARL]` overhead (`Build 3` vs `Build 4` / `Stock Mia`, zero `[AI]` opts):** **`+6.1%` / `+7.1%`** 64K TTFT (`7.86 → 8.43 s`, mining `345.8 TF`), **`+3.3%`** `C=1` decode `ms/step` (`-3.2%` draft-normalized `tok/s`: `101.2 → 97.9`), **`-5.1%`** `C=8` prefill (`44.1 TF/s`), and **`~0.0%`** on `C=8` distinct coding (`237.9` vs `238.3 tok/s`).
> - **Binary OFF (`Build 4` vs `Stock Mia`):** **`0.0%` overhead** — **bit-for-bit identical output SHA-256 across 10/10 repeats** (`-0.3%` `ms/step`, `-0.0%` `C=8`).
> - **Standalone Idle V3 (`75 W` cap, 10 steady-state repeats, `mainnet`):** `PEARL_TMA=1` + fused Merkle + 4-warp BLAKE3 lifts live V3 hashrate **`+12.6%`** (`230.6 → 259.6 T-MAC/s` = `519.2 TOP/s`) and efficiency **`+14.1%`** (`1.595 → 1.821 TOP/s/W`).
> - **Network status:** Idle V3 INT7 mining earns **live Pearl `mainnet`** shares via Peryn; V4 FP8 inference PoUW currently submits to **Pearl `testnet2`** until V4 activates on mainnet.
>
> **Dedicated Shareable Release Pages:** [Release Hub (`v0.1.0 → v0.4.1`)](docs/releases/README.md) · [`v0.4.1`](docs/releases/v0.4.1.md) · [`v0.4.0`](docs/releases/v0.4.0.md) · [`v0.3.5`](docs/releases/v0.3.5.md) · [`v0.3.4`](docs/releases/v0.3.4.md) · [`v0.3.3`](docs/releases/v0.3.3.md) · [`v0.3.2`](docs/releases/v0.3.2.md) · [`v0.3.1`](docs/releases/v0.3.1.md) · [`v0.3.0`](docs/releases/v0.3.0.md) · [`v0.2.1`](docs/releases/v0.2.1.md) · [`v0.2.0`](docs/releases/v0.2.0.md) · [`v0.1.0`](docs/releases/v0.1.0.md)

### Verified 10-Repeat 6-Build Audit (`Stock Mia` vs `[PEARL]` vs `[AI]`)

![Verified 10-Repeat 6-Build AI Overhead and Attribution](assets/release-progression.svg)
![Verified 10-Repeat Mining Output and Power Efficiency](assets/efficiency-progression.svg)

*Charts generated directly from the 10-repeat frozen-prompt traces in [`benchmarks/goal10_6way_report.md`](benchmarks/goal10_6way_report.md). See [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md) for a plain-English explanation of speculative `drafts/step`, `ms/step`, and why earlier 1-shot raw `tok/s` runs understated mining overhead.*

---

## Plain-English Glossary: Operating Modes

- **Pure Inference:** Serving the LLM (`DeepSeek-V4.1-Flash-1214`) only, with all mining turned off (`PEARL_ENABLE=0` — bit-for-bit identical to Stock Mia).
- **Duplex Mining ("Inference Mining" — currently `testnet2` V4 FP8):** Doing **two jobs at once** inside the exact same GPU matrix multiply — computing real LLM attention layers *and* running Pearl V4 FP8 PoUW simultaneously while a prompt is processed.
- **Standalone Mining ("Idle / Useless Mining" — live `mainnet` V3 INT7):** Running dedicated dummy-matrix Pearl mining **in the gaps between inference requests** (preempting when requests arrive, ~`1%` wake-up TTFT in Mode C).
- **Both (Hybrid):** Duplex V4 FP8 mining *during* inference requests (`testnet2`) + standalone idle V3 mining *between* requests (`mainnet`), governed by `pearl-watchdog.py`.

---

## Honest Capabilities, Trade-Offs & Weaknesses

For the full plain-English write-up, read **[`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)**. In short:

- **Overhead is real, and modest:** Cold 92K-token prefill adds `+6.1% / +7.1%` (`~0.56 s`), `C=1` decode adds `+3.3%` per GPU step (`101.2 → 97.9` normalized tok/s), `C=8` prefill costs `-5.1%` while mining `44.1 TF/s`, and `C=8` distinct coding costs `~0.0%`. If you want zero inference penalty, set `PEARL_INFER_MINE=0` (and optionally keep idle V3 gap mining ON).
- **Greedy bit-determinism:** With `PEARL_ENABLE=0`, output SHA-256 matches Stock Mia 10/10 times. With `PEARL_INFER_MINE=1`, tiny FP8 tile-order tie-breakers occasionally alter greedy output phrasing (same quality, different SHA-256).
- **Unreleased `[AI]` bundle trade-off (`Build 6`):** Unlocking Wide-64 on `C=8` coding gives a verified **`+21.8%` to `+22.5%`** speedup (`237.9 → 291.4 tok/s`), and TMA prefill + overlap beats Stock Mia on `c8_prefill` (`12,594` vs `12,523 ptok/s`), **but** bundling the unreleased `C=1` decode swarm flags (`GEMV_ROOFLINE=2` / `RING_TURBO=1` / `ATTN_WAVE=1` / `CERT=1`) regressed `C=1` `ms/step` by **`+3.0%` (`-2.9%` Norm tok/s)**. Those flags are **not** enabled in production `start.sh` and require individual ablation before release.
- **Sustained idle thermals:** Unthrottled `75 W` idle V3 draws `~278–282 W` across 4 Sparks and reaches `82–83°C` under sustained load; run `pearl-watchdog.py` (`med` ≤`70°C` or `high` ≤`78°C`) to hold safe temperatures.
- **Network split:** Idle V3 INT7 earns live **mainnet** PRL shares via Peryn; V4 FP8 inference PoUW runs on **`testnet2`** until V4 activates on mainnet.

---

## Recent Highlights (`v0.3.2` → `v0.4.1`)

- **`v0.4.1` `[AI]` Live Cold Session Store (`E8-3bit + RHT`, [`v0.4.1` Page](docs/releases/v0.4.1.md)):** Compresses spilled SSD sessions **`2.13×`** (`53.6 → 25.1 MiB`, `328 ms` reload; lossy KV compression `cos ≈ 0.986`, opt-in `[AI]` feature kept OFF in cold `--disk-gib 0` benchmarks). The `E8` 512K/1M indexer benchmark is a standalone synthetic microbenchmark (not wired into live inference yet).
- **`v0.4.0` `[AI]` Deterministic TP=4 Cross-Session SAM (`DSGB10_COPY_SAM=1`, [`v0.4.0` Page](docs/releases/v0.4.0.md)):** `57 MiB` fixed-arena suffix automaton with `0` hot-path allocs and rank-verified `Cmd::sam_hash` for repeated-turn / multi-session coding (kept OFF in cold identical-repeat benchmarks so repeat 2 cannot memorize repeat 1).
- **`v0.3.4` `[PEARL]` Production 3-Stage TMA 2D (`PEARL_TMA=1`, [`v0.3.4` Page](docs/releases/v0.3.4.md)):** Verified **10-repeat** `75 W` idle V3 gain of **`+12.6%`** (`230.6 → 259.6 T-MAC/s`) and **`+14.1%` efficiency** (`1.595 → 1.821 TOP/s/W`), while trimming prefill mining overhead vs `PEARL_TMA=0` (`+8.4% → +7.1%` 64K TTFT, `-6.8% → -5.1%` `c8_prefill`).
- **`v0.3.2`–`v0.3.3` `[PEARL]` Fused Zero-DRAM Idle Kernels & Uniform `2190 MHz` (`-24%` Power, [`v0.3.2`](docs/releases/v0.3.2.md) / [`v0.3.3`](docs/releases/v0.3.3.md)):** Cuts idle prep DRAM traffic 50% (`+5.65%` V3 E2E), adds unified-memory OOM guard & SSH ControlMaster watchdog, and saves `-24%` cluster power across uniform `2190 MHz` clocks. *(Audit note: the historical `v0.3.3` `122.5 tok/s` headline was a 1-shot dynamic-prompt raw-`tok/s` artifact of speculative `drafts/step` variance; see [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).)*

<details>
<summary>What shipped in v0.3.5 / v0.3.1 / v0.3.0 / v0.2.1 / v0.2.0 / v0.1.0 (see full <a href="docs/releases/README.md">Release Pages</a>)</summary>

- **[`v0.3.5`](docs/releases/v0.3.5.md):** Opt-in shared FP8 expert PoUW (`PEARL_INFER_SHARED=1`, `+25.3%` useful `testnet2` FP8 at `+5.0%` 64K TTFT / `+4.2%` `c=8` prefill wall cost) + native `mxf4` bandwidth study.
- **[`v0.3.1`](docs/releases/v0.3.1.md):** Closed-loop `°C` thermal-target profiles (`62 / 70 / 78°C`) & `sparkDash` live net projected earnings cards.
- **[`v0.3.0`](docs/releases/v0.3.0.md):** +10.6% 2-stream ping-pong idle hashrate (up to `296.4 T-MAC/s` uncapped peak), `-10.1 s` `c=4` fix (`PEARL_DECODE_MAX_M=12`), per-rank thermal guard + `pearl-watchdog.service`.
- **[`v0.2.1`](docs/releases/v0.2.1.md):** 36-trial 2×2 factorial economic crossover study (`0.447` vs `0.582 J/TF` at `c=1` pre-TMA).
- **[`v0.2.0`](docs/releases/v0.2.0.md):** 10.25× more useful FP8 PoUW (`312.04 TF` on 64K+ prompts, 100% dense attention), 55% VRAM-slim `InferLayer`, CUDA-graph decode PoUW (`50–74 µs`), NVML power A/B, and `sparkDash` patch.
- **[`v0.1.0`](docs/releases/v0.1.0.md):** Initial Blackwell GB10 `sm_121a` Pearl V3/V4 PoUW engine (`30–97×` TC peel, `100` layers/Spark).

</details>

---

## Benchmarks

### 1. Reproducible 10-Repeat 6-Build Benchmark (`[PEARL]` vs `[AI]` Attribution)

Measured on isolated `:8899` (`--session-gib 0 --disk-gib 0`, `temperature=0`, `idle=0%` in Mode A, **1 warmup + 10 timed repeats**, verified `reused=0` on all 300 audited requests) using the public frozen prompt pack [`benchmarks/frozen_prompts/mia_canonical_v1.json`](benchmarks/frozen_prompts/mia_canonical_v1.json) (`sha256=435493710f73abc8`, `92,732` prompt tokens). Full report with ranges, Mode B, and Mode C: **[`benchmarks/goal10_6way_report.md`](benchmarks/goal10_6way_report.md)** · Plain-English guide: **[`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)**.

| Build (10-Repeat Medians) | `[PEARL]` Mining | `[AI]` Opts | 64K TTFT ms (ΔStock) | 64K `ms/step` (ΔStock) | Drafts/step | **Norm tok/s*** | `c8_prefill` ptok/s | `c8_distinct_code` tok/s | Useful FP8 (`testnet2`) |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `stock_mia`** | OFF | OFF | `7864.6` | `27.87` | `1.82` | **`101.19`** | `12,523` | `237.9` | `0 TF` |
| **2. `pearl_ctrl_tma0`** | ON (`TMA=0`) | OFF | `8526.0` (`+8.4%`) | `29.03` (`+4.2%`) | `2.00` ⚠ | **`97.15` (`-4.0%`)** | `11,675` (`-6.8%`) | `238.7` (`+0.3%`) | `345.8 TF` / `43.4 TF/s` |
| **3. `pearl_opt_only`** | ON (`TMA=1`) | OFF | `8425.3` (`+7.1%`) | `28.80` (`+3.3%`) | `1.98` ⚠ | **`97.92` (`-3.2%`)** | `11,885` (`-5.1%`) | `238.3` (`+0.2%`) | `345.8 TF` / `44.1 TF/s` |
| **4. `pearl_opt_off`** | OFF (`0 TF`) | OFF | `7940.8` (`+1.0%`) | `27.78` (`-0.3%`) | `1.82` | **`101.50` (`+0.3%`)** | `12,498` (`-0.2%`) | `237.9` (`-0.0%`) | `0 TF` (10/10 bit-exact SHA!) |
| **5. `pearl_plus_ai_turbo`** | ON (`TMA=1`) | **ON**† | `8470.8` (`+7.7%`) | `29.34` (`+5.3%`) | `1.89` ⚠ | **`96.12` (`-5.0%`)** | `11,988` (`-4.3%`) | **`291.4` (`+22.5%`)** | `345.9 TF` / `44.6 TF/s` |
| **6. `full_opt_mining_off`** | OFF (`0 TF`) | **ON**† | `7882.0` (`+0.2%`) | `28.71` (`+3.0%`) | `1.85` | **`98.24` (`-2.9%`)** | **`12,594` (`+0.6%`)** | **`289.9` (`+21.8%`)** | `0 TF` |

*\*`Norm tok/s` locks `drafts/step` to Stock Mia's `1.82` (`2.82 tok/step ÷ ms/step`) so speculative draft luck (`⚠`) cannot disguise real GPU step latency. †Builds 5–6 test the unreleased `[AI]` swarm bundle (disabled in prod `start.sh`): Wide-64 gives `+21.8–22.5%` on `c8_distinct_code`, while bundled `C=1` decode flags caused `+0.93 ms/step` (`-2.9%`) on `C=1` — pending per-flag ablation.*

- **Standalone Idle V3 (`75 W` Cap, 0 Inference Traffic, 10 Steady-State Repeats, `mainnet`):** `pearl_ctrl_tma0` **`230.6 T-MAC/s`** (`1.595 TOP/s/W`, `281.6 W`, `82.0°C`) → `pearl_opt_only` (`PEARL_TMA=1`) **`259.6 T-MAC/s` (`+12.6%`)**, **`1.821 TOP/s/W` (`+14.1%`, `277.7 W`, `83.0°C`)**.

<details>
<summary>Legacy 1-shot v0.1.0–v0.3.0 E2E table (historical archive — superseded by 10-repeat audit above due to dynamic prompt drift &amp; raw tok/s draft luck)</summary>

> **Audit Warning:** The legacy table below was measured 1-shot (`N=1`) on live-repo prompts (where prompt length drifted `82.2K → 83.6K`) and reported raw `tok/s` without `ms/step` normalization. Its `121.1 tok/s` `64K+ Code` row was inflated by `drafts/step` jumping `2.58 → 2.93` (true hardware `ms/step` was slower, and TTFT slowed `+8.5%`). See [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).

- **Committed Legacy Raw Traces**:
  - Stock Mia: [`benchmarks/e2e_1024_stock_mia.json`](benchmarks/e2e_1024_stock_mia.json)
  - Optimized Engine (Mining OFF): [`benchmarks/e2e_1024_opt_no_mining.json`](benchmarks/e2e_1024_opt_no_mining.json)
  - `v0.1.0` (`100` layers/Spark, prefill only): [`benchmarks/e2e_1024_opt_plus_fp8_mining.json`](benchmarks/e2e_1024_opt_plus_fp8_mining.json)
  - `v0.2.0` (`280` layers/Spark): [`benchmarks/e2e_1024_v02_fp8_mining.json`](benchmarks/e2e_1024_v02_fp8_mining.json)
  - `v0.3.0` (`200` active `L=0..19` layers/Spark, `PEARL_DECODE_MAX_M=12`, 2-stream idle): [`benchmarks/e2e_1024_v03_fp8_mining.json`](benchmarks/e2e_1024_v03_fp8_mining.json)

| Tier | Prompt → Output (`v0.3` / Stk) | Raw tok/s **Stock Mia** | Raw tok/s **Opt (OFF)** | Raw tok/s **`v0.3.0` (ON)** | Prefill tok/s (Stk / Opt / **`v0.3`**) | TTLT (Stk / Opt / **`v0.3`**) | Drafts/Step (Stk / **`v0.3`**) | Cluster FP8 Mined (`v0.1` → **`v0.3`**) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Minimal** | `74 → 1,024` | `157.8` | `126.8` | `126.8` | `371 / 470 / 428` | `6.61s / 8.23s / 8.24s` | `4.52 / 3.22` | `0.12 TF` → `1.20 TF` (`1.14` dec) |
| **12K Code** | `18.1K / 17.7K → 1,024` | `114.6` | `114.5` | `101.8` | `9,383 / 9,437 / 9,006` (`-4.0%`) | `10.81s / 10.80s / 12.06s` | `2.32 / 1.97` | `6.74 TF` → `67.98 TF` (`0.56` dec) |
| **25K Code** | `36.1K / 32.8K → 1,024` | `129.4` | `129.3` | `125.8` | `11,320 / 11,483 / 10,750` (`-5.0%`) | `10.81s / 10.77s / 11.49s` | `3.22 / 2.96` | `12.31 TF` → `134.96 TF` (`0.72` dec) |
| **64K+ Code** | `83.6K / 82.2K → 1,024` | `118.0` | `117.2` | `121.1`† | `11,737 / 11,917 / 10,992` (`-6.3%`) | `15.68s / 15.63s / 16.05s` (`+2.4%`) | `2.58 / 2.93` ⚠ | `30.44 TF` → `311.88 TF` (`0.62` dec) |

*†Inflated by `drafts/step` `2.58 → 2.93`; implied `ms/step` was `+6.9%` slower and TTFT was `+8.5%` slower.*

</details>

> **Concurrent `c=4` Mixed Decode Fix (`benchmarks/v03_c4_mixed_check.json`):** By capping CUDA-graph decode PoUW at `PEARL_DECODE_MAX_M=12` (so single-user/small-batch `R = 4, 8, 12` stays mined while saturated `c=4+` `R >= 16` batches run pure stock GEMV), `v0.3.0` cut `c=4` (`4 × 20K → 512`) median TTLT from **`44.47 s → 34.40 s` (`-10.1 s`, `-22.6%`)** while still mining **`358.5 TF`**.

![v0.2.0 vs v0.1.0 vs Stock Mia — 10.25x Useful FP8 TFLOPs](assets/v02-tflops-and-overhead.svg)

---

### 2. Capacity Gap Reconciliation, Concurrent Saturation & Incremental Power

![Capacity Gap Reconciliation, Concurrent Saturation and 4-Spark Incremental Power](assets/concurrent-saturation-and-power.svg)

A critical systems question for PoUW inference is: **what fraction of standalone cluster FP8 mining capacity is captured during live LLM serving, what explains the remaining gap, and what is the incremental power cost?**

#### A. Reconciling `v0.1.0` (`0.33%` / `0.74%`) → `v0.2.0` (`6.9%` Peak / `11.0%` E2E Standalone)

On 4× DGX Sparks, standalone Pearl V4 FP8 mining reaches **`~590 TFLOP/s`** peak on large idle shapes (`2048×16384×4096`) and **`~369 TFLOP/s`** E2E on inference-sized shapes (`2048×12288×2048`):

- **`v0.1.0` baseline**: `30.44 TF / 15.46 s = 1.97 TF/s` wall-clock (**`0.33%`** of `590 TF/s` peak) and `30.44 TF / 7.01 s = 4.34 TF/s` during prefill (**`0.74%`** of peak / `1.18%` of E2E). That low ratio was **90% projection coverage**: `v0.1.0` only mined `wq_a` + `wkv` (`0.367 GFLOPs/tok` = `9.9%` of dense FP8 attention).
- **`v0.2.0` (100% dense FP8 attention + decode)**: Jumps **10.25×** to **`311.09 TF / 7.65 s = 40.65 TF/s`** during single-request 64K prefill (**`6.9%`** of `590 TF/s` peak / **`11.0%`** of `369 TF/s` E2E) and **`38.83 TF/s`** sustained across 55 seconds of saturated `c=8` continuous prefill (**`6.6%`** peak / **`10.5%`** E2E).

#### B. Exact Architecture FLOP Attribution on `DeepSeek-V4.1-Flash-1214`

Why does `100%` dense FP8 attention mining saturate at **`~39–41 TF/s`** (`~6.9%` of standalone peak) on this model? **Architecture dominates** — `DeepSeek-V4.1-Flash-1214` is an aggressively sparse **MXFP4 MoE + CED (Context-Early-Exit Depth)** model that skips layers `L=20..39` during prefill and executes >50% of its remaining FLOPs in **4-bit MXFP4**, not FP8:

| Model Compute Component (Prefill, `L=0..19` active via CED) | GFLOPs / Token | Share of Model FLOPs | `v0.1.0` Mined | **`v0.2.0` Mined** | Notes |
|---|---:|---:|---:|---:|---|
| Dense FP8 Attention — `wq_a` (`1280×5120`) + `wkv` (`512×5120`) | `0.367` | `2.3%` | 100% | **100%** | Mined since `v0.1.0` |
| Dense FP8 Attention — `TOA wq_b` (`4×8192×1280`) + `wo_b` (`4×5120×2048`) | `3.356` | `20.8%` | 0% | **100%** | **New in `v0.2.0`** (`+9.1×` FLOPs/tok) |
| **Total Dense FP8 Attention** | **`3.723`** | **`23.1%`** | `9.9%` | **`100.0%`** | `83,469 × 3.723 = 310.76 TF` theory vs **`311.09 TF` measured!** |
| Shared FP8 Expert (`L=0..19`, `gate+up+down`) | `1.416` | `8.8%` | 0% | `0%` (`v0.3` target) | Would lift FP8 capture to `5.14 GFLOPs/tok` (`~55 TF/s`) |
| Routed MoE (`6/128` active experts, **MXFP4**) | `8.490` | `52.6%` | 0% | `0%` (FP4 ≠ FP8) | Native 4-bit weights; Pearl V4 consensus is FP8-only |
| Sparse Attention + BF16 (`wo_a`, indexer, mHC) + `L=20..39` CED skip | `~2.51` | `15.5%` | 0% | `0%` (non-GEMM) | Attention/RoPE/RoCE collectives & non-FP8 ops |
| **Total Prefill Compute** | **`~16.14`** | **`100.0%`** | `2.3%` | **`23.1%` (72.4% of all FP8)** | On a **dense FP8 LLM** (Llama-70B / Qwen-72B), `v0.2` kernels capture **`~35–55%`** of standalone FP8 capacity |

#### C. Live Concurrent Saturation A/B & 4-Spark Incremental NVML Power (Historical `v0.2.0` 1-Shot Power Trace)

> **Audit Note on Wall-Time Deltas Below:** The table below is the original 1-shot `v0.2.0` NVML power study (retained for its `ΔW` / power telemetry). Its negative wall-time deltas (`-1.2%` on `c=1` mixed and `-10.7%` on `c=8` prefill) were 1-shot noise; on `c=8` mixed, `-4.52 W` average power still consumed `+3.2%` more *total energy (`Wh`)* because wall time grew `+6.2%`. For verified 10-repeat wall-time overhead, see Section 1 above and [`benchmarks/goal10_6way_report.md`](benchmarks/goal10_6way_report.md): **`-5.1%` on `c8_prefill_64k_1` (`44.1 TF/s`), `-4.7%` to `-8.5%` on `c1_mixed_32k_512`, `-5.7%` on `c8_mixed_16k_512`, and `~0.0%` on `c8_distinct_code`**.

Measured via [`scripts/bench_concurrent_saturation.py`](scripts/bench_concurrent_saturation.py) polling NVML GPU power at **1 Hz across all 4 Sparks** (`spark-1..4`), toggling only `PEARL_INFER_MINE` (`0` vs `1`) on the exact same `v0.2.0` binary (quiet idle floor = `49.9–52.7 W` cluster):

- **Committed Raw Power & Saturation Traces**:
  - Mining ON: [`benchmarks/e2e_concurrent_v02_mining_on.json`](benchmarks/e2e_concurrent_v02_mining_on.json)
  - Mining OFF: [`benchmarks/e2e_concurrent_v02_mining_off.json`](benchmarks/e2e_concurrent_v02_mining_off.json)

| Regime (4× DGX Spark, TP=4, `v0.2.0` 1-shot) | Wall Time (OFF → ON) | Throughput (OFF → ON) | Cluster FP8 Mined | Sustained FP8 Rate | Cluster Avg Power (OFF → ON) | **Incremental Power (`ΔW`)** | **PoUW Energy Note** |
|---|---:|---:|---:|---:|---:|---:|---|
| **`c=1` Single-User Mixed** (`36K → 512`, 2 reqs) | `17.67 s → 17.46 s` *(1-shot)* | `4,078 → 4,126` ptok/s | `269.87 TF` (`1.0` dec) | `15.45 TF/s` | `162.15 W → 164.81 W` (pk `237 W`) | `+2.66 W` (`+1.6%`) | See `v0.2.1` `Wh` study (`0.447 J/TF`) |
| **`c=8` Concurrent Mixed** (`18K → 512`, 16 reqs) | `141.81 s → 150.65 s` (`+6.2%`) | `57.8 → 54.4` ctok/s | `1,089.48 TF` (`11.89` dec) | `7.23 TF/s` | `160.13 W → 155.61 W` (pk `237 W`) | `-4.52 W` avg (`+3.2%` `Wh`) | Wall dilation increased total `Wh` |
| **`c=8` Saturated Prefill** (`36K → 16`, 16 reqs) | `62.05 s → 55.41 s` *(1-shot)* | `9,291 → 10,403` ptok/s | `2,151.52 TF` (`0.4` dec) | `38.83 TF/s` | `218.08 W → 235.77 W` (pk `262 W`) | `+17.69 W` (`+8.1%`) | 10-rep `goal10`: `-5.1%` speed @ `44.1 TF/s` |

> **Why is `c=8` mixed lower TF/s than `c=1`?** Under `c=8` mixed serving (`512` output tokens × `16` requests), the cluster spends >80% of wall-clock time in memory-bandwidth-bound batched decode (`156 W`), where decode PoUW adds `11.89 TF` (`26,840` CUDA-graph calls/rank) at zero net incremental power. Under prefill-heavy workloads (`c=8` continuous prefill), the cluster sustains **`38.83 TF/s`** (`2,151.5 TF` in `55.4 s`) for just **`+17.7 W`** — delivering **`2.19 TF/s` per incremental Watt**, roughly **2× more energy-efficient than standalone idle mining** (`~1.1–1.8 TF/s/W` on GB10).

#### D. Consensus Verification & Accepted Network Work

- **Full Plonky2/Starky ZK-STARK Proof Receipt (V4 FP8)**: Verified end-to-end on GB10 via `./test_pearl_v4_e2e --zk`:
  - `[PASS] GPU DeviceAKeys (HA, seed_A, noise_key_A, jackpot_key) match Rust bit-for-bit!`
  - `[PASS] Rust zk-pow verify_plain_proof + FULL ZK-STARK PROVE/VERIFY SUCCEEDED! (PlainProofV4 base64 len=232804)`
  - `[PASS] Inference-fused NoisyGEMM output accurate AND proof verified by zk-pow!` (including all 8 CUDA-graph decode shapes `M=4, 8, 12, 16` on `wq_b` and `wo_b`).
- **Live Network Submissions**:
  - **Peryn Mainnet Pool (V3 INT7)**: **`1,027 / 1,028` (`99.9%`)** accepted shares live across 4× DGX Sparks with zero restarts and `< 2 ms` inference preemption.
  - **Pearl `testnet2` (V4 FP8)**: Connected live via `getMiningInfo` / `submitBlock` (`cert_version=4`). Note that `testnet2` currently runs **solo full-block difficulty (`~308,003 TF` expected work per winning block)** rather than low-difficulty pool shares; at `38.8 TF/s` sustained prefill, expected time to a solo full block is `~2.2 hours` of continuous prefill (once V4 pool share targets launch, every inference chunk submits shares just like V3 mainnet).

---

### 3. 2×2 Factorial Economic Crossover: Can Useful Mining Price Out Standalone Idle? (`v0.2.1`)

![2x2 Factorial Economic Crossover: Duplex vs Standalone Idle V4 FP8 PoUW](assets/economic-crossover-2x2.svg)

A sharper systems question arises once AI inference already subsidizes the GPUs: **why run duplex mining *inside* inference instead of serving requests at max speed (`Pure`) and running standalone V4 FP8 mining in the leftover idle gaps (`Standalone Idle Only`)?** Specifically, **as PRL revenue declines toward electricity cost, which mode does an economically rational operator switch off first?**

To answer this empirically, [`scripts/bench_economic_crossover.py`](scripts/bench_economic_crossover.py) replayed identical cold-prefill workloads across **36 fixed `45.0 s` time windows (`N=3` runs/cell)** with **both duplex and standalone idle running Pearl V4 FP8 (`cert_version=4`)**, measuring 2 Hz hardware-integrated GPU energy (`Wh`/`kJ`) and exact 4-Spark FP8 TFLOPs across all 4 modes ([`benchmarks/e2e_economic_crossover_v02.json`](benchmarks/e2e_economic_crossover_v02.json)):

| Workload Regime (`N=3`, `45.0 s` window) | Mode | Busy Time | Energy (`Wh` ± std) | Avg Power | Total FP8 Mined (`dup` / `idle`) | **Marginal `J / TF`** | **Breakeven PRL (`$0.145/kWh`)** | **Switch-Off Order (PRL `∞ → $0`)** |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Low-Util Mixed** (`~26%` active, `c=1`, `60K→640`) | `pure_inference` | `11.9 s` | `1.015 ± 0.008` | `81.2 W` | `0.0 TF` | — | — | Baseline |
| | **`duplex_only`** | `14.0 s` | `1.043 ± 0.010` | `83.4 W` | **`225.1 TF`** (`225` / `0`) | **`0.447 J/TF`** ✓ | **`$0.349/PRL`** ✓ | **#2 (Survives longest!)** |
| | `standalone_idle_only` | `11.6 s` | `3.504 ± 0.189` | `280.3 W` | `15,387 TF` (`0` / `15,387`) | `0.582 J/TF` | `$0.455/PRL` | **#1 (Shuts off FIRST)** |
| | `both_duplex_and_idle` | `15.1 s` | `2.365 ± 0.260` | `189.2 W` | `7,338 TF` (`225` / `7,113`) | `0.662 J/TF` | `$0.518/PRL` | Dominated (`v0.3` swap/prep fix) |
| **High-Util Prefill** (`~67%` active, `c=4`, `347K→128`) | `pure_inference` | `30.1 s` | `2.244 ± 0.004` | `179.5 W` | `0.0 TF` | — | — | Baseline |
| | `duplex_only` | `41.3 s` | `2.434 ± 0.017` | `194.7 W` | `1,294.2 TF` (`1,294` / `0`) | **`0.529 J/TF`** | **`$0.414/PRL`** | **Exact tie** (`512`-row chunk dilation) |
| | **`standalone_idle_only`** | `29.9 s` | `3.460 ± 0.009` | `276.8 W` | **`8,290.3 TF`** (`0` / `8,290`) | **`0.528 J/TF`** | **`$0.413/PRL`** | **Exact tie** (`3.8×` more TF at high PRL) |
| | `both_duplex_and_idle` | `41.2 s` | `2.562 ± 0.017` | `205.0 W` | `2,161.4 TF` (`1,294` / `868`) | `0.530 J/TF` | `$0.415/PRL` | Crowded out by `+11.2 s` busy time |
| **High-Util Mixed** (`~81%` active, `c=4` dec, `96K→2048`) | `pure_inference` | `36.6 s` | `1.790 ± 0.010` | `143.2 W` | `0.0 TF` | — | — | Baseline |
| | `duplex_only` | `47.9 s` | `1.888 ± 0.097` | `139.0 W` | `361.2 TF` (`361` / `0`) | `0.982 J/TF` | `$0.768/PRL` | **#1 (Shuts off FIRST)** |
| | **`standalone_idle_only`** | `36.5 s` | `2.423 ± 0.070` | `193.9 W` | **`4,383.4 TF`** (`0` / `4,383`) | **`0.520 J/TF`** ✓ | **`$0.407/PRL`** ✓ | **#2 (Survives longest!)** |
| | `both_duplex_and_idle` | `48.0 s` | `1.927 ± 0.115` | `141.6 W` | `629.6 TF` (`361` / `268`) | `0.783 J/TF` | `$0.612/PRL` | Crowded out by `+11.3 s` decode |

#### Key Findings & The Two Governing Empirical Laws

1. **Yes — Useful Mining *Can* Price Out Standalone Idle (`low_util_mixed`, `c=1`):** When prefills run in full `12,288`-row chunks, **`duplex_only` achieves `0.447 J/TF` (`$0.349/PRL`) vs `0.582 J/TF` (`$0.455/PRL`) for standalone idle — 23% lower energy cost per TFLOP.** A rational operator switches off **standalone idle FIRST** at `$0.455/PRL` and keeps duplex running down to `$0.349/PRL`.
2. **But Latency Overhead Can Flip the Result Under Concurrency (`c=4`):** Two concrete `v0.2` bottlenecks showed up clearly:
   - In **`high_util_mixed` (`c=4` batched decode)**, `R=16` hits `(R % 4) == 0` on every batched decode step, stretching busy time by `+11.3 s` (`+31%`) for `361 TF` (`0.982 J/TF`). A rational operator switches off batched duplex decode **first** and runs standalone idle (`0.520 J/TF`).
   - In **`high_util_prefill` (`c=4`)**, interleaved `512`-row prefill chunks dilated busy time from `30.1 s → 41.3 s`, producing an exact energy tie (`0.529` vs `0.528 J/TF`) while crowding out `~6,100 TF` of standalone idle work.
   - In **`both_duplex_and_idle`**, `PEARL_INFER_MINE=1` pushed RAM `2.3 GiB` into swap and contended with `prepare_infer_layers_bg()` on `testnet2` block rotations, halving idle throughput (`189 W` vs `280 W`) — a direct **`v0.3` engineering fix**.
3. **Two Empirical Inequalities for PoUW Dominance:**
   - **Energy Survival (who shuts off last as PRL → 0):** $\text{J/TF}_{\text{duplex}} < \text{J/TF}_{\text{idle}} \approx 0.53\text{ J/TF}$.
   - **Opportunity Cost (when `Both` beats `Standalone Idle Only` at high PRL):** $\text{TF}_{\text{duplex}} / \Delta t_{\text{busy}} > R_{\text{idle}} \approx 550\text{ TF/s}$ (i.e., **`< 1.8 ms` latency overhead per TFLOP mined**).

#### Turnkey Thermal-Aware Idle Profiles & Watchdog Architecture (`v0.3.0`)

Because individual DGX Sparks vary in boost clocks and chassis airflow (`spark-3`/`spark-4` boost ~200 MHz higher at `2405 MHz` vs `2185 MHz` on `spark-1`/`spark-2`, drawing `~15–20 W` more and running `~8–12°C` warmer), `v0.3.0` protects the cluster at **two layers**:

1. **In-Engine Per-Rank Thermal Guard ([`pearl/src/pearl_runtime.cpp`](pearl/src/pearl_runtime.cpp)):** Every rank monitors its own NVML GPU temperature independently — if a single Spark reaches `PEARL_MAX_TEMP_C` (default `78°C`), it halves its slice iterations (`>= +2°C` skips the slice cleanly) **without slowing down cooler Sparks**.
2. **Closed-Loop Thermal Watchdog Daemon ([`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py), `pearl-watchdog.service`):** Polls all 4 Sparks every `10 s` (waking in `< 0.5 s` on UI/CLI clicks), tracks the hottest GPU, and **auto-tunes live power `%` to hold your chosen `°C` thermal target** — ramping up proportionally when cool headroom exists, locking steady inside a `[target - 2°C, target + 1°C]` deadband (zero oscillation), stepping down when warm, cutting to `0%` at `crit_temp_c`, respecting optional manual slider overrides, and auto-restarting a wedged Stratum gateway (`>150 s` stale job or `>60 s` disconnected) without restarting the 106 GiB LLM engine.

Measured live on 4× DGX Sparks with `v0.3` 2-stream ping-pong idle pipelining ([`benchmarks/v03_idle_profile_sweep.json`](benchmarks/v03_idle_profile_sweep.json)):

| Profile (`./pearl-ctl.sh profile`) | **Thermal Target** | Auto Power Range | Crit Cutoff | Typical Live Hashrate (V3) | Typical Power | Machine Impact & Recommendation |
|---|---:|---:|---:|---:|---:|---|
| **`off`** | **Idle Off** | `0%` | `82°C` | `0.0 T-MAC/s` | `~40–50 W` | Inference PoUW only (`testnet2` if enabled); zero idle fan noise |
| **`low`** | **`≤ 62°C`** | `0–50%` | `74°C` | **`~40 T-MAC/s`** (`~80 TOP/s`) | `~99 W` | Quiet desk clusters; low thermal load |
| **`med` *(Recommended)*** | **`≤ 70°C`** | **`0–85%`** | **`80°C`** | **`~145 T-MAC/s`** (`~289 TOP/s`) | **`~211 W`** | **Balanced thermal/hashrate profile (`spark-3` dropped `-13°C` vs `v0.2`), auto-harvests cool headroom** |
| **`high`** | **`≤ 78°C`** | `0–100%` | `84°C` | **`~260 T-MAC/s`** sustained @ 75W (up to `296` peak) | `~278–348 W` | High yield while `PRL > $0.45`; **requires `pearl-watchdog.service`** (unthrottled `75 W` hits `82–83°C`) |

> *10-repeat steady-state `75 W`-cap Mode B verification (`v0.3.4` `PEARL_TMA=1` vs `PEARL_TMA=0`): **`259.6 T-MAC/s`** (`240.5–266.3`, `1.821 TOP/s/W`, `277.7 W`, `83.0°C` unthrottled) vs **`230.6 T-MAC/s`** (`217.1–235.3`, `1.595 TOP/s/W`, `281.6 W`, `82.0°C`) — a verified **`+12.6%`** hashrate / **`+14.1%`** efficiency gain.*

---

### 4. PoUW Economics: Why Inference Beats Standalone Useless Mining

> **Network Status Caveat:** Standalone idle V3 INT7 rows reflect **live Pearl `mainnet`** revenue rates. All **V4 FP8 inference PoUW** dollar figures below are **mainnet-equivalent projections** — `v4-fp8` currently submits proofs to **Pearl `testnet2`** (zero live mainnet PRL revenue until V4 activates on mainnet). Revenue also fluctuates with `PRL` price, network difficulty, and electricity cost.

![PoUW Economics: Marginal Cost per PRL, Workload Scaling and 4x DGX Spark Hybrid Strategy](assets/daily-yield-economics-4x-spark.svg)

At first glance, running `100%` idle mining for 18 unused hours/day produces more raw monthly dollars (`+$53.2/mo`) than `500M tokens/day` of inference mining (`+$3.31/mo`). **Comparing marginal cost per PRL and hardware amortization explains why inference PoUW still wins structurally** (at **`PRL = $1.35`**, **`104 E-MAC/s`**, **`0.008905 PRL/day per T-MAC/s`**, **`$0.145/kWh`**):

1. **You would never buy DGX Sparks for standalone useless mining:** Dedicated `24/7` useless mining (`267.9 T-MAC/s` at `339.3 W` wall power) grosses `$96.62/mo`, pays `$35.42/mo` in power (**`$0.49/PRL`**), and faces **`$438/mo` (`$14.61/day`) in hardware depreciation** (`~$16K / 3yr`) — a **`-$377/mo` (`-$12.57/day`) net loss**.
2. **Inference PoUW is `3.5×–5.4×` cheaper per coin (`$0.09–$0.14/PRL`) with zero extra capex:** Because your AI GPUs and baseline power are already paid for, `v0.2.0` inference mining earns **`89%–93%` net margin** and **survives `9.6×–15×` higher network difficulty (or `PRL` down to `$0.09–$0.14`)**, whereas useless mining goes unprofitable around `PRL = $0.42–$0.49` (`~3×` difficulty).
3. **Why `500M tok/day` on `DeepSeek-V4.1-Flash` (`+$3.31/mo`) is the floor, not the ceiling:** That scenario is only **25% cluster utilization** on a **sparse MXFP4 MoE + CED** model exposing just `23%` FP8 FLOPs:

| Inference-Only Workload (Zero Useless Mining, 4× DGX Spark) | Avg Hashrate | Monthly Gross | Δ Power Cost | **Net Monthly** | **Power Cost / PRL** | Margin |
|---|---:|---:|---:|---:|---:|---:|
| **`500M tok/day` DeepSeek-V4.1-Flash** (25% active, **hashrate measured, mainnet-equiv. proj.**) | `10.3 T-MAC/s` | `$3.70/mo` | `-$0.39/mo` | **`+$3.31/mo`** | **`$0.14/PRL`** | **89.4%** |
| **`100%` Saturated Prefill DeepSeek-V4.1-Flash** (`38.8 TF/s`, **hashrate measured, mainnet-equiv. proj.**) | `19.4 T-MAC/s` | `$7.00/mo` | `-$1.85/mo` | **`+$5.16/mo`** | **`$0.36/PRL`** | **73.6%** |
| **`80%` Active DeepSeek-V4.1-Flash + Future FP4/Shared PoUW** (`~85%` FLOPs, proj.) | `56.0 T-MAC/s` | `$20.20/mo` | `-$2.09/mo` | **`+$18.11/mo`** | **`$0.14/PRL`** | **89.7%** |
| **`80%` Active Dense FP8 70B LLM** (same `v0.2` kernels, proj.) | `106.0 T-MAC/s` | `$38.23/mo` | `-$2.51/mo` | **`+$35.72/mo`** | **`$0.09/PRL`** | **93.4%** |
| *Reference: Dedicated `24/7` Standalone Useless Rig (`339.3 W` wall + `$438/mo` HW)* | *`267.9 T-MAC/s`* | *`$96.62/mo`* | *`-$35.42/mo`* | ***`-$377/mo`*** *(incl. HW)* | *`$0.49/PRL`* | *negative ROI* |

4. **Practical Hybrid Strategy (`25%` Active / `75%` Idle):** It's not either/or — leave **Inference PoUW always ON** (`$0.14/PRL`, zero idle heat/noise), then optionally dial the live idle slider (`0% / 20% / 50% / 100%`) to monetize the **18 idle hours/day** whenever `PRL > $0.42`:

| 4× Spark Hybrid Profile (`500M tok/day` + 18h Idle Cap) | Idle Power (`ΔW` vs `50.3W`) | 24h Avg Hashrate (Infer + Idle) | Daily PRL | Monthly Gross | Δ Elec (`$0.145/kWh`) | **Net Monthly** |
|---|---:|---:|---:|---:|---:|---:|
| **`0%` Idle (Inference PoUW Only)** | `50.3 W` (`+0 W` idle, `+15 W` × 6h) | `10.3 + 0.0` = **`10.3 T-MAC/s`** | `0.091 PRL` | `$3.70/mo` | `-$0.39/mo` | **`+$3.31/mo`** (`89%`) |
| **`20%` Idle (Quiet · `54°C`)** | `96.6 W` (`+46.3 W` × 18h) | `10.3 + 34.2` = **`44.5 T-MAC/s`** | `0.396 PRL` | `$16.0/mo` | `-$4.0/mo` | **`+$12.0/mo`** (`75%`) |
| **`50%` Idle (Balanced · `62°C`)** | `263.4 W` (`+213.1 W` × 18h) | `10.3 + 142.6` = **`152.8 T-MAC/s`** | `1.361 PRL` | `$55.1/mo` | `-$17.1/mo` | **`+$38.0/mo`** (`69%`) |
| **`100%` Idle (Max · `69°C`)** | `339.3 W` (`+289.0 W` × 18h) | `10.3 + 200.9` = **`211.2 T-MAC/s`** | `1.881 PRL` | `$76.2/mo` | `-$23.0/mo` | **`+$53.2/mo`** (`70%`) |

> *Notes:* Idle rows use measured live Peryn V3 INT7 mainnet power-cap sweep numbers (`45.6 / 190.1 / 267.9 T-MAC/s`). Once Pearl V4 FP8 launches on mainnet (`~295 T-MAC/s` / `590 TF/s` cluster at 100% idle), idle yield rises an additional **`~10%`**.

---

### 4. `v0.1.0` Legacy Charts, Decode Parity & Context-Scaling Impact

<details>
<summary>Click to view v0.1.0 3-Way E2E, Decode Quality Parity & Context-Scaling / Power-Cap Sweep Charts</summary>

![3-Way End-to-End 1024-Token Benchmark (v0.1.0)](assets/e2e-overhead-vs-fp8.svg)
![Sustained Decode Throughput and Speculative Draft Acceptance Parity](assets/decode-and-quality-parity.svg)
![Context Length Overhead Collapse and Idle Power Cap Curve](assets/scaling-and-power-impact.svg)

</details>

---

### 5. Per-Kernel GB10 (`sm_121a`) Optimizations

![GB10 sm_121a Kernel Speedup](assets/kernel-speedup-gb10.svg)

Committed raw CUDA event timings: [`benchmarks/gb10_kernel_profile.json`](benchmarks/gb10_kernel_profile.json)

| Kernel / Layer Shape (`M×N×K`) | Latency (`v0.1` → **`v0.2`**) | Effective Throughput (1× Spark) | Key Optimization |
|---|---:|---:|---|
| `wq_a` `3072×1280×5120` | `1.086 ms →` **`0.788 ms`** (`+38%`) | **`51.2 TF/s`** | Fused `prequant+Merkle` + double-buffered `cp.async` |
| `TOA wq_b` `3072×8192×1280` (slice 0) | *new* → **`0.755 ms`** | **`85.3 TF/s`** (`341 TF/s` 4×) | Non-owning L1 FP8 + TC peel + `BM=128` GEMM |
| `TOA wq_b` `3072×8192×1280` (slices 1–3, reused `A`) | *new* → **`0.665 ms`** | **`96.8 TF/s`** (`387 TF/s` 4×) | 4-way shared `A` prequant/Merkle cache |
| `wo_b` `3072×5120×2048` (`sum4` fused epilogue) | *new* → **`0.780 ms`** | **`82.6 TF/s`** (`330 TF/s` 4×) | Templated `DO_SUM4` FP32 epilogue in `k_pearl_infer_2x2` |
| Decode `wq_b` `M=4..16` (`8192×1280`, CUDA Graph) | *new* → **`50.2–61.6 µs`** | **`170–209 GB/s`** eff. | Single-CTA `k_decode_prep_a_fp8` + `k_pearl_decode_16x128x64` |
| Decode `wo_b` `M=4..16` (`5120×2048`, CUDA Graph) | *new* → **`59.1–73.9 µs`** | **`142–178 GB/s`** eff. | Fixed-address graph buffers, `(R % 4) == 0`, `stride=2` |

Custom pure-CUDA SM121 `128×128×64`, 3-stage (48 KB SMEM), `2×2` warp (`64×64`/warp, 2 CTAs/SM, zero spills) single-sync GEMM with 2D L2 CTA swizzling (`GROUP_N=16`):

| Protocol | Matrix Shape (`M×N×K`) | 1× Spark GEMM | 1× Spark Full E2E | 4× Sparks Full E2E | Slice Latency |
|---|---|---:|---:|---:|---:|
| **V3 INT7** (`cert_version=3`) | `2048×16384×4096` | **83.73 T-MAC/s** | **79.86 T-MAC/s** (`159.7 TOP/s`) | **~320 T-MAC/s** | `1.72 ms` |
| **V3 INT7** (`cert_version=3`) | `4096×16384×4096` | **83.77 T-MAC/s** | **81.48 T-MAC/s** (`163.0 TOP/s`) | **~326 T-MAC/s** | `3.37 ms` |
| **V4 FP8** (`cert_version=4`) | `2048×16384×4096` | **159.74 TFLOP/s** | **147.56 TFLOP/s** | **~590 TFLOP/s** | `1.86 ms` |
| **V4 FP8** (`cert_version=4`) | `4096×16384×4096` | **163.84 TFLOP/s** | **153.52 TFLOP/s** | **~614 TFLOP/s** | `3.58 ms` |

---

## Tuning Notes: TP=4 vs TP=8 & Replicating 140+ tok/s

- **Why TP=4 vs TP=8?** Tensor Parallelism `TP=8` requires **8 physical GPUs / 8 DGX Sparks** and an 8-rank RDMA collective ring. Upstream [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (`ds41f-4xgx10-switchless`) hardcodes `kRanks = 4` for a 4-Spark ring, whereas our **`pearl/` CUDA library and `PearlRuntime` are completely rank-agnostic** and will drop directly into an 8-rank TP=8 engine without kernel changes.
- **Replicating Mia's `140–151 tok/s`:** Mia's headline `140–151 tok/s` benchmark runs over a **200GbE RDMA switch** with `DSGB10_RING_DIRECT=2` and `DSGB10_RING_RSBAL=1`. On a **switchless 4-Spark ring**, raw `tok/s` varies heavily with speculative `drafts/step` (`(1 + drafts/step) / (ms/step / 1000)`): our frozen `92,732`-token codebase prompt runs at **`27.87 ms/step`** / **`1.82` drafts/step** = **`101.4 tok/s`** on Stock Mia (`28.80 ms/step` / `97.9 Norm tok/s` with Pearl mining ON; see [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)), while shorter/more repetitive prompts with `3.0–4.5` drafts/step reach `120–158 tok/s`. Isolated A/B testing in [`v0.3.3`](docs/releases/v0.3.3.md) confirmed **`DSGB10_OEA` should stay OFF** (`OEA=4,12,9` only boosted toy `minimal` prompts while hurting real coding draft acceptance).

---

## Bundled `sparkDash` Pearl Mining Dashboard Patch

This repository includes a turnkey, sanitized patch for [`sparkDash`](https://github.com/sparkDash) under [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) that adds a full **Pearl PoUW Mining** tab and overview card:

- Live idle power-cap slider (`0%..100%`) synced directly to `pearl-ctl.sh`
- Separate **Testnet FP8 (Inference PoUW)** vs **Mainnet INT7 (Idle PoUW)** hashrate charts & 5m / 60m / 1d / 30d earnings projections
- Live **CoinMarketCap `PRL` price** feed + configurable electricity rate (`$/kWh`) net profit readout
- **`p`-key Privacy / Anonymize Mode** (and UI toggle) that masks exact earnings figures & places the Pearl address cleanly at bottom-right for screenshots

```bash
# Apply to your local sparkDash checkout:
./patches/sparkdash-pearl/apply.sh /path/to/sparkDash
```

---

## Architecture

![pearl_dgx_mining Zero-Sync Architecture](assets/architecture.svg)

| Path | Responsibility |
|---|---|
| [`pearl/src/pearl_gemm_sm121.cu`](pearl/src/pearl_gemm_sm121.cu) | Peak Blackwell SM121 V4 FP8 idle & inference GEMMs (`k_pearl_infer_2x2<BM, 3, 16, DO_SUM4>` + `k_pearl_decode_16x128x64` CUDA-graph decode kernel) with fused 4×128 BLAKE3 lottery + rank-64 BF16 peel. |
| [`pearl/src/pearl_ops.cu`](pearl/src/pearl_ops.cu) | Fused `launch_prequant_row_fp8_merkle` (`K=1280,2048,5120`), double-buffered `cp.async` Tensor Core peeled `k_noisy_quant_sm121_impl`, and single-CTA CUDA-graph `k_decode_prep_a_fp8`. |
| [`pearl/src/pearl_v3_sm121.cu`](pearl/src/pearl_v3_sm121.cu) | V3 INT7 SM121 idle mining kernel (`128×128×64`, `2×2` warps, thread-owned `8×16` jackpot, SWAR PRNG, SMEM-cached permutation noise). |
| [`pearl/src/pearl_runtime.cpp`](pearl/src/pearl_runtime.cpp) | Dual-gateway runtime (`kMaxInferLayers=512`, 55% VRAM-slim non-owning `InferLayer` + 1.5 GiB cap, `try_infer_gemm_fp8_sum4`, CUDA-graph `try_decode_gemm_fp8`, non-blocking `prep_st`, NVML PI power controller). |
| [`pearl-proof-bridge/`](pearl-proof-bridge/) | Rust static FFI library (`libpearl_proof.a`, `lto="thin"`, `codegen-units=1`, `target-cpu=native`) wrapping Pearl's official `zk-pow` crate for V3 & V4 proof building and local verification. |
| [`scripts/peryn-gateway.py`](scripts/peryn-gateway.py) | Zero-dependency Stratum → Pearl JSON-RPC 2.0 gateway (UDS + TCP worker bridge) with regional failover, 15m auto-failback to primary, TCP keepalive, cached job JSON, and persistent share counts. |
| [`scripts/patch_ds41f.py`](scripts/patch_ds41f.py) | Out-of-tree idempotent patcher for Mia's `ds41f` engine registering 280 VRAM-slim FP8 layers/Spark (`wq_a`, `wkv`, `TOA wq_b`, `wo_b`, zero-VRAM decode aliases) before `m.spec_graphs()`. |
| [`scripts/bench_concurrent_saturation.py`](scripts/bench_concurrent_saturation.py) | Live `c=1` / `c=8` concurrent saturation + 1 Hz 4-Spark NVML power A/B benchmark harness. |
| [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) | Sanitized, one-command `sparkDash` Pearl mining UI & API patch bundle ([`apply.sh`](patches/sparkdash-pearl/apply.sh)). |
| [`pearl/tests/test_pearl_v4_e2e.cu`](pearl/tests/test_pearl_v4_e2e.cu) | End-to-end CUDA + Rust `zk-pow` consensus suite (GPU Merkle, V4 idle & inference proofs, full `--zk` Plonky2 ZK-STARK, fused prequant-Merkle bit-exactness, and live CUDA-graph decode verification). |

---

## Quickstart

### Prerequisites
- 4× NVIDIA DGX Spark (`GB10`, `sm_121a`) with [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) and [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights
- CUDA 13.x (`sm_121a`), CMake 3.24+, Rust toolchain (`cargo`), Python 3.10+

### 1. Configure
```bash
cp scripts/pearl.conf.example scripts/pearl.conf
# Edit scripts/pearl.conf with your Pearl Taproot address (prl1p...), LAN head IP,
# PEARL_IDLE_POWER_PCT, and optional PEARL_DECODE_MINE=1 / PEARL_DECODE_LAYER_STRIDE=2
```

### 2. Build (ARMv9 Native Rust Staticlib + Patched `dsgb10_rank`)
```bash
# Build native-tuned Rust proof bridge
(cd pearl-proof-bridge && RUSTFLAGS="-C target-cpu=native" cargo build --release)

# Patch an out-of-tree copy of ds41f-engine and build dsgb10_rank + test_pearl_v4_e2e
./scripts/build-ds41f-pearl.sh
```

### 3. Verify Unit & Consensus Tests
```bash
# Gateway unit tests (failover, persistence, JSON-RPC)
python3 scripts/test_peryn_gateway.py

# GPU CUDA kernels + CUDA-graph decode + bit-exact Rust zk-pow consensus verification
./ds41f-engine/engine/build/pearl/test_pearl_v4_e2e
# Include full Plonky2/Starky ZK-STARK proving + verification
./ds41f-engine/engine/build/pearl/test_pearl_v4_e2e --zk
```

### 4. Run & Live-Control
```bash
# Start cluster + thermal watchdog via systemd
systemctl --user restart pearl-gateway-mainnet.service ds41f-1214.service
python3 scripts/pearl-watchdog.py --install-systemd

# Switch turnkey thermal-aware idle profiles live (no restart!)
./pearl-ctl.sh profile med   # RECOMMENDED: 45% (~211W, 63-71C, 145 T-MAC/s)
./pearl-ctl.sh profile low   # Whisper-quiet: 20% (~99W, 59-63C, 40 T-MAC/s)
./pearl-ctl.sh profile high  # Max hashrate: 100% (~348W, 296 T-MAC/s, thermal-guarded)
./pearl-ctl.sh profile off   # 0% (inference PoUW only)
./pearl-ctl.sh pct 35        # Or set any exact 0..100% value live
./pearl-ctl.sh watchdog      # Live 4-Spark thermal & self-healing telemetry
./pearl-ctl.sh status        # Live cluster stats
```

### 5. Reproduce `v0.2.0` E2E & Concurrent Saturation + Power Benchmarks
```bash
# 1,024-token 4-tier E2E benchmark (cold prefill via fresh --salt)
python3 scripts/bench_code_e2e.py --label v02_fp8 --salt v02 --max-tokens 1024 --out benchmarks/e2e_1024_v02_fp8_mining.json

# Concurrent saturation (c=1, c=8 mixed, c=8 continuous prefill) + 4-Spark NVML 1 Hz power
python3 scripts/bench_concurrent_saturation.py --label v02_mining_on --out benchmarks/e2e_concurrent_v02_mining_on.json
```

---

## License & Acknowledgments

- Released under the [MIT License](LICENSE).
- Model weights: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT).
- Serving engine: [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), built on [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) and [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4).
- Mining consensus: Pearl official `zk-pow` & `pearl-blake3` crates.
