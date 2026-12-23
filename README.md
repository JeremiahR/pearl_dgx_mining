# pearl_dgx_mining

**Mine Pearl at home on your 4× NVIDIA DGX Spark AI cluster — turning idle GPU hours into live `mainnet` V3 shares and fusing Blackwell `sm_121a` V4 FP8 Proof-of-Useful-Work (PoUW) directly into [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) TP=4 inference.**

[![Version](https://img.shields.io/badge/Release-v0.5.0-c084fc?style=flat-square)](https://github.com/JeremiahR/pearl_dgx_mining/releases/tag/v0.5.0)
[![Release Pages](https://img.shields.io/badge/Release%20Pages-v0.1.0%20%E2%86%92%20v0.5.0-34d399?style=flat-square)](docs/releases/README.md)
[![Changelog](https://img.shields.io/badge/Changelog-CHANGELOG.md-38bdf8?style=flat-square)](CHANGELOG.md)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Hardware](https://img.shields.io/badge/GPU-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&logo=nvidia&logoColor=white)](#verified-10-repeat-benchmarks--methodology)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20Blackwell%20TMA%20%2F%20MXFP8-059669?style=flat-square)](#two-engineering-tracks-pearl-mining-vs-deepseek-ai-engine)
[![Rust](https://img.shields.io/badge/Rust-zk--pow%20ARMv9%20LTO-f59e0b?style=flat-square&logo=rust&logoColor=white)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](LICENSE)

If you already run a 4× NVIDIA DGX Spark desk cluster for local coding and chat with `DeepSeek-V4.1-Flash-1214`, your GPUs spend most of the day waiting for your next prompt — and even during inference, they execute hundreds of TFLOPs of FP8 matrix math that can simultaneously prove useful work. **`pearl_dgx_mining`** turns that cluster into a turnkey, thermally self-managed **home AI + Pearl mining rig**:

- **Live `mainnet` V3 gap-mining between prompts:** Automatically mines Pearl V3 INT7 via Peryn whenever the cluster is idle — hitting **`259.6 T-MAC/s` (`519.2 TOP/s`) at `1.821 TOP/s/W`** (`75 W` sustained cap; up to `296.4 T-MAC/s` uncapped peak) with **`99.9%` accepted shares (`1,027 / 1,028`)** and **`~1%` (`+6 ms`) wake-up TTFT** when a new prompt arrives.
- **Fused V4 FP8 inference mining (`testnet2` today, mainnet-ready):** Covers **100% of dense FP8 attention** during prefill (including Mia `v1.7` / `TP=4 lossless v19`'s new `grouped_pq` path) plus CUDA-graph-native decode PoUW — mining **`345.8 TF` per 64K coding prompt** and **`44.1 TF/s` sustained** on heavy `C=8` prefill, verified end-to-end with full **Plonky2/Starky ZK-STARK proofs**.
- **Modest, practical AI overhead — zero when off:** Verified across **10 cold repeats per build (`300` audited requests)** against Stock Mia: **`+6.1–7.1%`** (`+0.56 s`) on a 92,732-token cold prefill, **`+3.3%`** on `C=1` decode step time (`101.2 → 97.9` norm tok/s), **`~0.0%`** on `C=8` concurrent coding, and **`0.0%` binary overhead** (10/10 bit-exact SHA-256 output) when `PEARL_ENABLE=0`.
- **Up to date with upstream Mia `v1.7` (`TP=4 lossless v19`):** Integrates Mia's latest lossless `v17–v19` TP=4 optimizations (`m16` small-M MoE, `PF_AB_4K` + `WO_K0=1` + `DMR_RSB=4`, compact64 W2, 6-slot Direct-MR prefill, native `DSGB10_COPY_SAM=1`, `DSGB10_PF_SCRATCH=1`, and frontend/vision fixes) alongside our closed-loop `°C` thermal watchdog (`low ≤62°C`, `med ≤70°C`, `high ≤78°C`), uniform `2190 MHz` clocks (**`-24%` cluster power**), and bundled [`sparkDash`](patches/sparkdash-pearl/) live slider + net-profit UI.

---

## Cluster Performance & Payoff at a Glance

| Capability (4× NVIDIA DGX Spark, GB10 `sm_121a`, TP=4) | Verified Result | Network / Status |
|---|---|---|
| **Standalone Idle V3 (`75 W` cap, 10-repeat median)** | **`259.6 T-MAC/s`** (`519.2 TOP/s`) · **`1.821 TOP/s/W`** (`+12.6%` rate / `+14.1%` eff. via `PEARL_TMA=1`) | **Live `mainnet`** (Peryn pool, `99.9%` accepted) |
| **Duplex Inference PoUW (`100%` dense FP8 attention)** | **`345.8 TF`** / 92K prompt · **`44.1 TF/s`** sustained (`C=8` prefill) · Plonky2 ZK-STARK verified | **`testnet2`** (mainnet-ready for V4 activation) |
| **Home Hybrid Payoff (`500M tok/day` + 18h idle)** | **`+$12.0/mo`** quiet (`54°C`) · **`+$38.0/mo`** balanced (`62°C`) · **`+$53.2/mo`** max (`69°C`) | `@ $1.35/PRL, $0.145/kWh` (V3 live, V4 equiv. proj.) |
| **Duplex Energy Survival vs. Standalone Idle** | **`0.447 J/TF` (`$0.349/PRL`)** duplex vs. `0.582 J/TF` (`$0.455/PRL`) idle (**23% cheaper/TF**) | 36-trial 2×2 factorial V4 FP8 crossover |
| **Daily AI Overhead (Unconfounded `[PEARL]`, 10-rep)** | **`+6.1–7.1%`** 64K TTFT · **`+3.3%`** `C=1` `ms/step` · **`-5.1%`** `c8_prefill` · **`~0.0%`** `c8_code` | **`0.0%`** when `PEARL_ENABLE=0` (10/10 bit-exact) |
| **General DeepSeek `[AI]` Wins (Mining OFF or ON)** | Upstream Mia `v1.7` (`v19` lossless) · **`+21.8–22.5%`** `C=8` coding (Wide-64) · **`2.13×`** SSD spill (`E8-3bit`) | Useful even with Pearl mining turned off |

### How It Runs at Home: Four Operating Modes

- **Pure Inference (`PEARL_ENABLE=0`):** Serves `DeepSeek-V4.1-Flash-1214` with zero mining and **bit-for-bit identical output** to Stock Mia.
- **Standalone Idle Gap-Mining (`mainnet` V3 INT7):** Mines dedicated Pearl V3 matrices **between inference requests**, preempting cleanly when prompts arrive (`~1%` wake-up TTFT in Mode C) and scaling power automatically to your chosen temperature target.
- **Duplex Inference Mining (`testnet2` V4 FP8):** Computes real LLM attention layers *and* Pearl V4 FP8 PoUW inside the exact same GPU matrix multiplies while your prompt runs.
- **Hybrid (Recommended):** Runs **Duplex V4 FP8** during prompts (`testnet2`) + **Standalone Idle V3** during unused hours (`mainnet`), governed automatically by `pearl-watchdog.py`.

---

## Home Economics: Electricity, Yield & Why Duplex Survives Lower Prices

> **Network Status Note:** Standalone idle V3 INT7 numbers reflect **live Pearl `mainnet`** payouts via Peryn. All **V4 FP8 inference PoUW** dollar figures below are **mainnet-equivalent projections** — `v4-fp8` currently submits proofs to **Pearl `testnet2`** until V4 activates on mainnet. Actual earnings vary with `PRL` price, network difficulty, and your local electricity rate.

![PoUW Economics: Marginal Cost per PRL, Workload Scaling and 4x DGX Spark Hybrid Strategy](assets/daily-yield-economics-4x-spark.svg)

### 1. Monetizing Unused Home Hours (Hybrid Strategy)

You would **never** buy 4× DGX Sparks just to mine standalone PoW: a dedicated `24/7` useless-mining rig (`267.9 T-MAC/s` at `339.3 W` wall power) grosses `$96.62/mo`, pays `$35.42/mo` in power (`$0.49/PRL`), and eats **`$438/mo` in hardware depreciation** (`~$16K / 3 yr`) — a **`-$377/mo` net loss**.

When you **already own the cluster for local AI**, hardware capex is sunk and your GPUs typically sit idle ~18 hours a day. Leaving Inference PoUW on and dialing the live idle slider monetizes those unused hours cleanly (modeled at **`PRL = $1.35`**, **`104 E-MAC/s`**, **`0.008905 PRL/day per T-MAC/s`**, **`$0.145/kWh`**):

| 4× Spark Hybrid Profile (`500M tok/day` + 18h Idle Cap) | Idle Power (`ΔW` vs `50.3 W`) | 24h Avg Hashrate (Infer + Idle) | Daily PRL | Monthly Gross | Δ Elec (`$0.145/kWh`) | **Net Monthly** |
|---|---:|---:|---:|---:|---:|---:|
| **`0%` Idle (Inference PoUW Only)** | `50.3 W` (`+0 W` idle, `+15 W` × 6h) | `10.3 + 0.0` = **`10.3 T-MAC/s`** | `0.091 PRL` | `$3.70/mo` | `-$0.39/mo` | **`+$3.31/mo`** (`89%`) |
| **`20%` Idle (Quiet · `54°C`)** | `96.6 W` (`+46.3 W` × 18h) | `10.3 + 34.2` = **`44.5 T-MAC/s`** | `0.396 PRL` | `$16.0/mo` | `-$4.0/mo` | **`+$12.0/mo`** (`75%`) |
| **`50%` Idle (Balanced · `62°C`)** | `263.4 W` (`+213.1 W` × 18h) | `10.3 + 142.6` = **`152.8 T-MAC/s`** | `1.361 PRL` | `$55.1/mo` | `-$17.1/mo` | **`+$38.0/mo`** (`69%`) |
| **`100%` Idle (Max · `69°C`)** | `339.3 W` (`+289.0 W` × 18h) | `10.3 + 200.9` = **`211.2 T-MAC/s`** | `1.881 PRL` | `$76.2/mo` | `-$23.0/mo` | **`+$53.2/mo`** (`70%`) |

*Idle rows use measured live Peryn V3 INT7 mainnet power-cap sweep numbers (`45.6 / 190.1 / 267.9 T-MAC/s`). Once Pearl V4 FP8 launches on mainnet (`~295 T-MAC/s` / `590 TF/s` cluster at 100% idle), idle yield rises an additional `~10%`.*

### 2. Why Duplex PoUW Outlasts Standalone Idle as PRL Price Drops (`2×2` Crossover)

![2x2 Factorial Economic Crossover: Duplex vs Standalone Idle V4 FP8 PoUW](assets/economic-crossover-2x2.svg)

When `PRL` is well above electricity cost (`> $0.45/PRL`), idle gap-mining generates the bulk of monthly cash flow because it utilizes all 18 unused hours. **What happens as `PRL` falls or difficulty rises?** Which mode does a rational operator turn off first?

To measure this directly, [`scripts/bench_economic_crossover.py`](scripts/bench_economic_crossover.py) ran **36 fixed `45.0 s` trials (`N=3`/cell)** with **both duplex and standalone idle running Pearl V4 FP8**, integrating 2 Hz hardware GPU energy (`Wh`) across all 4 modes ([`benchmarks/e2e_economic_crossover_v02.json`](benchmarks/e2e_economic_crossover_v02.json)):

| Workload Regime (`N=3`, `45.0 s` window) | Mode | Busy Time | Energy (`Wh` ± std) | Avg Power | Total FP8 Mined (`dup` / `idle`) | **Marginal `J / TF`** | **Breakeven PRL (`$0.145/kWh`)** | **Switch-Off Order (PRL `∞ → $0`)** |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Low-Util Mixed** (`~26%` active, `c=1`, `60K→640`) | `pure_inference` | `11.9 s` | `1.015 ± 0.008` | `81.2 W` | `0.0 TF` | — | — | Baseline |
| | **`duplex_only`** | `14.0 s` | `1.043 ± 0.010` | `83.4 W` | **`225.1 TF`** (`225` / `0`) | **`0.447 J/TF`** ✓ | **`$0.349/PRL`** ✓ | **#2 — Survives longest** |
| | `standalone_idle_only` | `11.6 s` | `3.504 ± 0.189` | `280.3 W` | `15,387 TF` (`0` / `15,387`) | `0.582 J/TF` | `$0.455/PRL` | **#1 — Shuts off first** |
| | `both_duplex_and_idle` | `15.1 s` | `2.365 ± 0.260` | `189.2 W` | `7,338 TF` (`225` / `7,113`) | `0.662 J/TF` | `$0.518/PRL` | Dominated pre-`v0.3` RAM fix |
| **High-Util Prefill** (`~67%` active, `c=4`, `347K→128`) | `pure_inference` | `30.1 s` | `2.244 ± 0.004` | `179.5 W` | `0.0 TF` | — | — | Baseline |
| | `duplex_only` | `41.3 s` | `2.434 ± 0.017` | `194.7 W` | `1,294.2 TF` (`1,294` / `0`) | **`0.529 J/TF`** | **`$0.414/PRL`** | **Exact tie** (`512`-row chunks) |
| | **`standalone_idle_only`** | `29.9 s` | `3.460 ± 0.009` | `276.8 W` | **`8,290.3 TF`** (`0` / `8,290`) | **`0.528 J/TF`** | **`$0.413/PRL`** | **Exact tie** (`3.8×` more TF at high PRL) |
| **High-Util Mixed** (`~81%` active, `c=4` dec, `96K→2048`) | `pure_inference` | `36.6 s` | `1.790 ± 0.010` | `143.2 W` | `0.0 TF` | — | — | Baseline |
| | `duplex_only` *(pre-`v0.3`)* | `47.9 s` | `1.888 ± 0.097` | `139.0 W` | `361.2 TF` (`361` / `0`) | `0.982 J/TF` | `$0.768/PRL` | **#1 — Motivated `PEARL_DECODE_MAX_M=12`** |
| | **`standalone_idle_only`** | `36.5 s` | `2.423 ± 0.070` | `193.9 W` | **`4,383.4 TF`** (`0` / `4,383`) | **`0.520 J/TF`** ✓ | **`$0.407/PRL`** ✓ | **#2 — Survives longest** |

**What the crossover experiment proved:**
1. **Duplex PoUW genuinely undercuts standalone idle on energy (`c=1` mixed):** Because the GPUs are already awake executing your LLM prompt, `duplex_only` costs **`0.447 J/TF` (`$0.349/PRL`)** vs. **`0.582 J/TF` (`$0.455/PRL`)** for standalone idle — **23% cheaper per TFLOP**. As `PRL` drops below `$0.455`, you turn off idle gap-mining while duplex keeps earning profitably.
2. **Latency overhead matters under concurrency (`c=4`):** The `high_util_mixed` row exposed how `v0.2` batched decode mining stretched `c=4` busy time by `+11.3 s` (`0.982 J/TF`) — which directly drove our `v0.3.0` **`PEARL_DECODE_MAX_M=12`** fix (`-10.1 s` / `-22.6%` TTLT on `c=4` mixed).
3. **Two governing inequalities:** Duplex survives longer than standalone idle whenever $\text{J/TF}_{\text{duplex}} < \text{J/TF}_{\text{idle}} \approx 0.53\text{ J/TF}$, and `Both` beats `Standalone Idle Only` at high PRL whenever latency overhead stays below **`1.8 ms` per TFLOP mined** ($\text{TF}_{\text{duplex}} / \Delta t_{\text{busy}} > R_{\text{idle}} \approx 550\text{ TF/s}$).

### 3. Why `500M tok/day` on `DeepSeek-V4.1-Flash` Is the Floor, Not the Ceiling

`DeepSeek-V4.1-Flash-1214` is an aggressively sparse **MXFP4 MoE + CED (Context-Early-Exit Depth)** model that skips layers `L=20..39` during prefill and executes `52.6%` of its remaining FLOPs in 4-bit MXFP4. Even so, inference PoUW already earns **`89%–93%` net margin** (`$0.09–$0.14/PRL` marginal electricity cost) and scales dramatically on denser FP8 workloads:

| Inference-Only Workload (Zero Idle Mining, 4× DGX Spark) | Avg Hashrate | Monthly Gross | Δ Power Cost | **Net Monthly** | **Power Cost / PRL** | Margin |
|---|---:|---:|---:|---:|---:|---:|
| **`500M tok/day` DeepSeek-V4.1-Flash** (`25%` active, **measured rate, mainnet-equiv. proj.**) | `10.3 T-MAC/s` | `$3.70/mo` | `-$0.39/mo` | **`+$3.31/mo`** | **`$0.14/PRL`** | **89.4%** |
| **`100%` Saturated Prefill DeepSeek-V4.1-Flash** (`38.8 TF/s`, **measured rate, mainnet-equiv. proj.**) | `19.4 T-MAC/s` | `$7.00/mo` | `-$1.85/mo` | **`+$5.16/mo`** | **`$0.36/PRL`** | **73.6%** |
| **`80%` Active DeepSeek-V4.1-Flash + Future FP4/Shared PoUW** (`~85%` FLOPs, proj.) | `56.0 T-MAC/s` | `$20.20/mo` | `-$2.09/mo` | **`+$18.11/mo`** | **`$0.14/PRL`** | **89.7%** |
| **`80%` Active Dense FP8 70B LLM** (same `v0.2+` kernels, proj.) | `106.0 T-MAC/s` | `$38.23/mo` | `-$2.51/mo` | **`+$35.72/mo`** | **`$0.09/PRL`** | **93.4%** |
| *Reference: Dedicated `24/7` Standalone Rig (`339.3 W` wall + `$438/mo` HW)* | *`267.9 T-MAC/s`* | *`$96.62/mo`* | *`-$35.42/mo`* | ***`-$377/mo`*** *(incl. HW)* | *`$0.49/PRL`* | *negative ROI* |

<details>
<summary>Exact DeepSeek-V4.1-Flash-1214 FLOP attribution (`100%` dense FP8 attention = `3.723 GFLOPs/tok`) &amp; historical `v0.2.0` NVML power trace</summary>

On 4× DGX Sparks, standalone Pearl V4 FP8 reaches `~590 TFLOP/s` peak (`2048×16384×4096`) and `~369 TFLOP/s` E2E on inference-sized shapes (`2048×12288×2048`). Expanding coverage from `v0.1.0` (`wq_a` + `wkv` only = `9.9%` of dense FP8 attention, `30.44 TF`) to `v0.2.0+` (`100%` of dense FP8 attention) lifted useful PoUW **10.25×** (`311.09 TF` on 83.5K prompts; `345.8 TF` on our frozen 92,732-token prompt):

| Model Compute Component (Prefill, `L=0..19` active via CED) | GFLOPs / Token | Share of Model FLOPs | `v0.1.0` Mined | **`v0.2.0+` Mined** | Notes |
|---|---:|---:|---:|---:|---|
| Dense FP8 Attention — `wq_a` (`1280×5120`) + `wkv` (`512×5120`) | `0.367` | `2.3%` | 100% | **100%** | Mined since `v0.1.0` |
| Dense FP8 Attention — `TOA wq_b` (`4×8192×1280`) + `wo_b` (`4×5120×2048`) | `3.356` | `20.8%` | 0% | **100%** | Added in `v0.2.0` (`+9.1×` FLOPs/tok) |
| **Total Dense FP8 Attention** | **`3.723`** | **`23.1%`** | `9.9%` | **`100.0%`** | `83,469 × 3.723 = 310.76 TF` theory vs **`311.09 TF`** measured |
| Shared FP8 Expert (`L=0..19`, `gate+up+down`) | `1.416` | `8.8%` | 0% | Opt-in (`v0.3.5`) | `PEARL_INFER_SHARED=1` (`+25.3%` FP8 at `+5.0%` 64K TTFT) |
| Routed MoE (`6/128` active experts, **MXFP4**) | `8.490` | `52.6%` | 0% | `0%` (FP4 ≠ FP8) | Native 4-bit weights; Pearl V4 consensus is FP8-only |
| Sparse Attention + BF16 (`wo_a`, indexer, mHC) + `L=20..39` CED skip | `~2.51` | `15.5%` | 0% | `0%` (non-GEMM) | Attention/RoPE/RoCE collectives & non-FP8 ops |
| **Total Prefill Compute** | **`~16.14`** | **`100.0%`** | `2.3%` | **`23.1%` (72.4% of all FP8)** | On a **dense FP8 LLM** (70B), `v0.2+` kernels capture **`~35–55%`** of standalone FP8 capacity |

![v0.2.0 vs v0.1.0 vs Stock Mia — 10.25x Useful FP8 TFLOPs](assets/v02-tflops-and-overhead.svg)
![Capacity Gap Reconciliation, Concurrent Saturation and 4-Spark Incremental Power](assets/concurrent-saturation-and-power.svg)

*Historical 1-shot `v0.2.0` NVML power study ([`benchmarks/e2e_concurrent_v02_mining_on.json`](benchmarks/e2e_concurrent_v02_mining_on.json) / [`off`](benchmarks/e2e_concurrent_v02_mining_off.json)): `+2.66 W` (`+1.6%`) on `c=1` mixed (`15.45 TF/s`) and `+17.69 W` (`+8.1%`) on `c=8` continuous prefill (`38.83 TF/s`, **`2.19 TF/s` per incremental Watt** — ~2× more energy-efficient than standalone idle). For verified 10-repeat wall-time overhead, see the 6-build benchmark tables below.*

</details>

---

## How Mining Really Impacts Your Daily AI Experience

A crucial distinction when reading any inference-mining benchmark is **Technical / Hardware Overhead** (exact millisecond / `%` deltas measured by a profiler on cold benchmarks) vs. **User-Observable Impact** (what you actually feel while coding, chatting, or running agents). **The technical overhead is real — and the user-observable impact is very minor:**

| Daily Scenario | Technical / Hardware Delta (`v0.5.0` vs Stock Mia `v1.7` / `goal10`) | **User-Observable Impact** | Pearl Earned |
|---|---|---|---|
| **Interactive Chat / Coding (`C=1` decode)** | `87.6 → 81.8 tok/s` (`-6.6%`, `+12 ms` TTFT on `v1.7` Prose); `+3.3%` `ms/step` on 92K code | **Imperceptible** — `~82–98 tok/s` is still **~10× faster than human reading speed** (`~5–8 tok/s`) | `0.26 TF` / short reply (`+345.8 TF` on 92K prompt) |
| **Multi-Agent Coding (`C=2` to `C=16`)** | `-1.4%` to `-3.2%` aggregate decode (`×4`: `168.3 → 165.9`, `×8`: `217.0 → 212.6`, `×16`: `260.3 → 252.0`); `~0.0%` on `c8_distinct_code` | **Effectively invisible** — `46.0` vs `45.4 tok/s` per stream at `×4`, `29.5` vs `30.7` at `×8` | `0.38–0.87 TF` / short wave |
| **Short-to-Medium Context (`4K–32K` cold)** | `+67 ms` (`4K`), `+71 ms` (`8K`), `+0.26 s` (`16K`), `+0.36 s` (`32K`) | **Under half a second** (`4K`/`8K` delta is shorter than a human blink) | `10.9–127.2 TF` / prompt |
| **Huge Repo Cold Read (`64K–256K` cold)** | `+1.05 s` (`64K`, `5.76 → 6.81 s`), `+1.26 s` (`128K`), `+1.92 s` (`256K`, `25.13 → 27.05 s`, `-7.1%`) | **~1–2 extra seconds** on a 6–25 s full-codebase cold read | **`236–1,005 TF`** (**>1 PFLOP** at 256K!) |
| **Waking From Idle `mainnet` V3 Mining (`Mode C`)** | `+1.1%` (`+6 ms`) TTFT on `C=8` coding, `0.0%` wall time | **Completely invisible** while harvesting `~260–283 T-MAC/s` (`mainnet`) in every idle gap | Live `mainnet` V3 shares |
| **Mining Off (`PEARL_ENABLE=0`)** | `0.0%` binary overhead (`-0.3%` `ms/step`, 10/10 bit-exact SHA-256) | **Zero difference** vs Stock Mia | `0 TF` |

*Want even tighter `C=1` decode speed while keeping **99.8%** of your useful FP8 PoUW? Set `PEARL_DECODE_MINE=0` (keeps 100% of prefill mining while leaving decode CUDA graphs completely untouched).*

### Turnkey Thermal & Acoustic Profiles (`pearl-watchdog.py`)

Because silicon lottery lets `spark-3`/`spark-4` boost ~200 MHz hotter than `spark-1`/`spark-2`, the cluster is protected at two layers: an **in-engine per-rank thermal guard** (`pearl/src/pearl_runtime.cpp`, throttling only warm ranks without stalling cooler Sparks) and the **closed-loop `pearl-watchdog.py` daemon**, which auto-tunes live power `%` to hold your chosen `°C` ceiling ([`benchmarks/v03_idle_profile_sweep.json`](benchmarks/v03_idle_profile_sweep.json)):

| Profile (`./pearl-ctl.sh profile`) | **Thermal Target** | Auto Power Range | Crit Cutoff | Typical Live Hashrate (V3 `mainnet`) | Typical Cluster Power | Desk Experience & Recommendation |
|---|---:|---:|---:|---:|---:|---|
| **`off`** | **Idle Off** | `0%` | `82°C` | `0.0 T-MAC/s` | `~40–50 W` | Inference PoUW only (`testnet2` if enabled); zero idle fan noise |
| **`low`** | **`≤ 62°C`** | `0–50%` | `74°C` | **`~40 T-MAC/s`** (`~80 TOP/s`) | `~99 W` | Whisper-quiet desk clusters; minimal heat |
| **`med` *(Recommended)*** | **`≤ 70°C`** | **`0–85%`** | **`80°C`** | **`~145 T-MAC/s`** (`~289 TOP/s`) | **`~211 W`** | **Best daily balance (`spark-3` dropped `-13°C` vs `v0.2`), auto-harvests cool headroom** |
| **`high`** | **`≤ 78°C`** | `0–100%` | `84°C` | **`~260 T-MAC/s`** @ 75 W (up to `296` peak) | `~278–348 W` | Max yield while `PRL > $0.45`; **run with `pearl-watchdog.service`** |

---

## Two Engineering Tracks: Pearl Mining vs. DeepSeek AI Engine

We built and attributed **two completely separate categories of optimizations** across `v0.1.0 → v0.5.0` so you can see exactly what shrinks Pearl mining overhead vs. what speeds up DeepSeek inference even with mining turned off.

### 1. Pearl-Specific Optimizations (`[PEARL]` — Shrink Mining Tax & Maximize Hashrate/Watt)

- **3-Stage Blackwell `sm_121a` TMA 2D Loader (`PEARL_TMA=1`, [`v0.3.4`](docs/releases/v0.3.4.md)):** Strictly 3-stage `48 KB` SMEM (`SWIZZLE_64B`, `2` CTAs/SM, zero spills, dynamic `cuTensorMapEncodeTiled` resolution with zero `-lcuda` dependency). Across 10 steady-state `75 W` repeats, lifts live idle V3 hashrate **`+12.6%`** (`230.6 → 259.6 T-MAC/s`) and efficiency **`+14.1%`** (`1.595 → 1.821 TOP/s/W`), while trimming prefill mining overhead vs `PEARL_TMA=0` (`+8.4% → +7.1%` 64K TTFT, `-6.8% → -5.1%` `c8_prefill`).
- **Fused Zero-DRAM Fill + Merkle Kernels ([`v0.3.2`](docs/releases/v0.3.2.md), [`v0.2.0`](docs/releases/v0.2.0.md)):** `launch_v3_fill_i8_merkle`, `launch_fill_idle_a_merkle`, and `launch_prequant_row_fp8_merkle` compute PRNG/prequant and 1024-byte keyed BLAKE3 Merkle leaves directly in `16 KB` SMEM before DRAM write — cutting idle prep DRAM traffic **50%** (`+5.65%` V3 E2E) and speeding up `wq_a` by **`+38%`**.
- **4-Warp Parallel BLAKE3 Epilogue & 2-Stream Ping-Pong Idle Pipeline ([`v0.3.0`](docs/releases/v0.3.0.md), [`v0.3.2`](docs/releases/v0.3.2.md)):** Distributes V4 lottery hashing across all 4 warps, routes narrow `512`-row interleaved prefill chunks to `BM=64` (`2×` SM occupancy), and overlaps idle prep on `idle_prep_st` behind active Tensor Core GEMMs (`+10.6%` uncapped peak to `296.4 T-MAC/s`).
- **55% VRAM-Slim Non-Owning `InferLayer` ([`v0.2.0`](docs/releases/v0.2.0.md)):** Reuses Mia's existing L1 FP8 weight buffers (`2.30× → 1.03×` weight VRAM, `1.5 GiB` cap) instead of duplicating them — preserving the full **`10 GiB` KV session cache** while covering 100% of dense FP8 attention (`wq_a`, `wkv`, 4-slice `TOA wq_b` with 4-way `A` cache, and `wo_b` with fused `DO_SUM4` FP32 epilogue, now wired into Mia `v1.7`'s `grouped_pq` path as well).
- **Concurrency & Memory Guards (`PEARL_DECODE_MAX_M=12`, `PEARL_REGISTER_LATE_LAYERS=0`, [`v0.3.0`](docs/releases/v0.3.0.md)):** Capping CUDA-graph decode PoUW at `R ≤ 12` keeps `C=1` mined while letting saturated `c=4+` (`R ≥ 16`) batches fly on stock GEMV — slashing `c=4` (`4 × 20K → 512`) median TTLT by **`-10.1 s` (`-22.6%`, `44.47 s → 34.40 s`)** while still mining `358.5 TF` ([`benchmarks/v03_c4_mixed_check.json`](benchmarks/v03_c4_mixed_check.json)). Skipping CED-skipped `L=20..39` layers reclaims `~0.7–1.05 GiB` unified RAM/Spark with **zero** loss of prefill FLOPs.
- **Per-Rank Thermal Guard, Closed-Loop `°C` `pearl-watchdog.py` & Uniform `2190 MHz` Clocks ([`v0.3.0`](docs/releases/v0.3.0.md)–[`v0.3.3`](docs/releases/v0.3.3.md)):** Self-healing watchdog holds `62 / 70 / 78°C` targets, adds a `2.0 GiB` unified-memory OOM guard + SSH ControlMaster pooling + zero-restart Stratum recovery, and locking all 4 Sparks uniformly to **`2190 MHz`** cuts cluster power **`-24%` (`-38 W` to `-57 W`)** across every workload by eliminating waste heat at the TP=4 barrier.

### 2. Overall DeepSeek AI Optimizations (`[AI]` — Useful Even With Mining OFF)

- **Upstream Mia `v1.7` (`TP=4 lossless v19` + `ds41-fast` v0.9.0 ports, [`v0.5.0`](docs/releases/v0.5.0.md)):** Full integration of Mia's latest lossless `v17–v19` TP=4 optimizations (`m16` small-M MoE, `PF_AB_4K` + `WO_K0=1` + `DMR_RSB=4`, ragged `AB`/`SWA`, compact64 W2, 6-slot Direct-MR prefill fix, native `DSGB10_COPY_SAM=1` / `DSGB10_COPY_SELF=1`, opt-in `DSGB10_PF_SCRATCH=1` saving `~1.37 GiB/rank`, `state_unspill()` page-for-snapshot exchange, and frontend/vision reliability fixes).
- **PearlQuant `E8-3bit + RHT` Cold SSD Session Spill (`DSGB10_SPILL_E8=1`, [`v0.4.1`](docs/releases/v0.4.1.md)):** Compresses spilled NVMe KV sessions **`2.13×`** smaller on disk (`53.6 → 25.1 MiB`, `328 ms` warm GPU reload, 100% backward-compatible with uncompressed `DSGB10K1` files and Mia `v1.7`'s `state_unspill` page-for-snapshot exchange; lossy `cos ≈ 0.986` on KV pages with bit-exact FP32 carries; kept OFF in cold `--disk-gib 0` benchmarks). *(Note: the `7.1×–8.1×` faster 128K–1M `E8` indexer is currently a standalone synthetic microbenchmark, not yet wired into live inference.)*
- **Deterministic TP=4 Cross-Session SAM (`v0.4.0`) & Native Upstream SAM (`v1.7`):** Pioneered zero-allocation Suffix Automaton drafting in [`v0.4.0`](docs/releases/v0.4.0.md); upstream Mia `v1.7` now ships native `DSGB10_COPY_SAM=1` + `DSGB10_COPY_SELF=1` built directly into `copy.h`.
- **Wide-64 + Batched Certified FP8 LM Head (`+21.8%` to `+22.5%` on `C=8` Coding):** Unlocks `15.7 → 28.9 rows/step` on `C=8` distinct coding, lifting verified 10-repeat throughput from **`237.9 → 289.9 tok/s` (`+21.8%`, mining OFF)** and **`291.4 tok/s` (`+22.5%`, mining ON)**. *(Production note: in Builds 5–6 below, Wide-64 was tested alongside unreleased `C=1` decode swarm flags — `GEMV_ROOFLINE=2`, `RING_TURBO=1`, `ATTN_WAVE=1`, `CERT=1` — which regressed `C=1` `ms/step` by `+3.0%` / `-2.9%` Norm tok/s. Those unreleased `C=1` decode flags are kept **OFF** in production `start.sh` pending per-flag ablation.)*

---

## Verified Benchmarks & Methodology

### 1. Upstream Mia `v1.7` (`sparkDash`) Performance Tables — Stock Mia vs. Pearl `v0.5.0` (Mining ON)

Measured directly with [`sparkDash`](patches/sparkdash-pearl/)'s exact `DecodeBench.js` and `PrefillBench.js` collectors ([`scripts/bench_sparkdash_table.mjs`](scripts/bench_sparkdash_table.mjs)) on our **4× NVIDIA DGX Spark switchless 200GbE ring** (uniform `2190 MHz` clocks, `idle = 0%`, `OEA=off`, isolated `:8899`) comparing **Upstream Stock Mia `v1.7` (`v19`, Mining OFF)** against **Pearl `v0.5.0` (Full Inference Mining ON)** in the same session:

#### Decode (`Prose`, `temperature=1.0`, `thinking on`, 3-repeat medians)

| Concurrency | Stock Mia `v1.7` Agg (Per Stream / TTFT) | **Pearl `v0.5.0` Mining ON** Agg (Per Stream / TTFT) | Technical Δ (Agg / TTFT) | Useful FP8 (`testnet2`) | User-Observable Impact |
|---:|---:|---:|---:|---:|---|
| **`×1`** | `87.6 tok/s` (`87.6` / `126 ms`) | **`81.8 tok/s`** (`81.8` / `138 ms`) | `-6.6%` / `+12 ms` | `0.26 TF` | Still ~10× human reading speed (`+0.01 s` TTFT) |
| **`×2`** | `121.1 tok/s` (`63.3` / `250 ms`) | **`118.4 tok/s`** (`61.7` / `259 ms`) | **`-2.3%`** / `+9 ms` | `0.38 TF` | Imperceptible (`61.7` vs `63.3` tok/s/stream) |
| **`×4`** | `168.3 tok/s` (`45.4` / `512 ms`) | **`165.9 tok/s`** (`46.0` / `519 ms`) | **`-1.4%`** / `+7 ms` | `0.87 TF` | Effectively identical (`46.0` vs `45.4` tok/s/stream) |
| **`×8`** | `217.0 tok/s` (`30.7` / `1,117 ms`) | **`212.6 tok/s`** (`29.5` / `1,132 ms`) | **`-2.0%`** / `+15 ms` | `0.82 TF` | Imperceptible across 8 concurrent streams |
| **`×16`** | `260.3 tok/s` (`18.9` / `2,398 ms`) | **`252.0 tok/s`** (`18.4` / `2,541 ms`) | **`-3.2%`** / `+143 ms` | `0.32 TF` | Nearly identical (`18.4` vs `18.9` tok/s/stream) |

#### Prefill (`4K` → `256K` Context, Cold `cached = 0`)

| Context | Stock Mia `v1.7` Prefill (TTFT / Tokens) | **Pearl `v0.5.0` Mining ON** Prefill (TTFT / Tokens) | Technical Δ (Rate / TTFT) | **Useful FP8 / Req (`testnet2`)** | User-Observable Impact |
|---:|---:|---:|---:|---:|---|
| **`4K`** | `11,421.2 tok/s` (`446 ms` / `4,113`) | **`9,534.4 tok/s`** (`513 ms` / `4,116`) | `-16.5%` / `+67 ms` | `10.9 TF` | `+0.07 s` (faster than a blink) |
| **`8K`** | `12,491.1 tok/s` (`743 ms` / `8,209`) | **`11,208.8 tok/s`** (`814 ms` / `8,214`) | `-10.3%` / `+71 ms` | `20.9 TF` | `+0.07 s` (beats Mia's published `884 ms` switch ref) |
| **`16K`** | `12,749.6 tok/s` (`1.37 s` / `16,404`) | **`10,620.1 tok/s`** (`1.63 s` / `16,403`) | `-16.7%` / `+0.26 s` | `70.8 TF` | `+0.26 s` on a ~1.4 s prompt |
| **`32K`** | `12,927.8 tok/s` (`2.62 s` / `32,784`) | **`11,316.2 tok/s`** (`2.98 s` / `32,788`) | `-12.5%` / `+0.36 s` | `127.2 TF` | `+0.36 s` (beats Mia's published `3.15 s` switch ref) |
| **`64K`** | `11,553.1 tok/s` (`5.76 s` / `65,558`) | **`9,737.0 tok/s`** (`6.81 s` / `65,552`) | `-15.7%` / `+1.05 s` | `236.4 TF` | `+1.05 s` on a ~6 s full-repo cold read |
| **`128K`** | `10,819.7 tok/s` (`12.20 s` / `131,091`) | **`9,798.0 tok/s`** (`13.46 s` / `131,090`) | `-9.4%` / `+1.26 s` | `473.4 TF` | `+1.26 s` on a ~12 s cold read |
| **`256K`** | `10,467.8 tok/s` (`25.13 s` / `262,165`) | **`9,722.5 tok/s`** (`27.05 s` / `262,164`) | **`-7.1%` / `+1.92 s`** | **`1,005.3 TF`** *(>1 PF!)* | `+1.92 s` on a ~25 s prompt (**1.005 PFLOP** proved) |

*Raw JSON traces: [`benchmarks/v050_sparkdash_mia_v17_off.json`](benchmarks/v050_sparkdash_mia_v17_off.json), [`benchmarks/v050_sparkdash_pearl_v050_prefill_on.json`](benchmarks/v050_sparkdash_pearl_v050_prefill_on.json), and [`benchmarks/v050_sparkdash_pearl_v050_on.json`](benchmarks/v050_sparkdash_pearl_v050_on.json). Note: Mia's README `×1 = 99.1 tok/s` was measured over a 200G RoCE switch at uncapped boost clocks; our cluster runs a switchless 200GbE ring locked uniformly to `2190 MHz` (`-24%` power), so both Stock Mia `v1.7` and Pearl `v0.5.0` above were measured back-to-back on the exact same cluster, clocks, and `sparkDash` runner. Live long-running benchmarks write atomic progress & ETA telemetry viewable anytime via `python3 scripts/bench_status.py --host spark-1 -w 5`.*

### 2. Controlled 10-Repeat 6-Build Attribution Suite (Frozen Prompts, Greedy `temp = 0`)

![Verified 10-Repeat 6-Build AI Overhead and Attribution](assets/release-progression.svg)
![Verified 10-Repeat Mining Output and Power Efficiency](assets/efficiency-progression.svg)

All attribution numbers below come from our strictly apples-to-apples **10-repeat 6-build suite** on isolated `:8899` (`--session-gib 0 --disk-gib 0`, greedy `temperature=0`, **1 warmup + 10 timed repeats**, verified `reused = 0` on all 300 audited requests) using the public frozen prompt pack [`benchmarks/frozen_prompts/mia_canonical_v1.json`](benchmarks/frozen_prompts/mia_canonical_v1.json) (`sha256=435493710f73abc8`, exact `92,732` prompt tokens).

- Full raw tables, min–max ranges, and traces: **[`benchmarks/goal10_6way_report.md`](benchmarks/goal10_6way_report.md)**
- Plain-English methodology guide (how speculative `drafts/step` can distort raw `tok/s`, why we normalize decode speed to Stock Mia's `ms/step`, and why earlier 1-shot runs understated overhead): **[`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)**

### A. Mode A — 6-Build Attribution Matrix (`idle = 0%`, 10-Repeat Medians)

| Build (10-Repeat Medians) | `[PEARL]` Mining | `[AI]` Opts | 64K TTFT ms (ΔStock) | 64K `ms/step` (ΔStock) | Drafts/step | **Norm tok/s*** | `c8_prefill` ptok/s | `c8_distinct_code` tok/s | Useful FP8 (`testnet2`) |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `stock_mia`** | OFF | OFF | `7864.6` | `27.87` | `1.82` | **`101.19`** | `12,523` | `237.9` | `0 TF` |
| **2. `pearl_ctrl_tma0`** | ON (`TMA=0`) | OFF | `8526.0` (`+8.4%`) | `29.03` (`+4.2%`) | `2.00` ⚠ | **`97.15` (`-4.0%`)** | `11,675` (`-6.8%`) | `238.7` (`+0.3%`) | `345.8 TF` / `43.4 TF/s` |
| **3. `pearl_opt_only`** | ON (`TMA=1`) | OFF | `8425.3` (`+7.1%`) | `28.80` (`+3.3%`) | `1.98` ⚠ | **`97.92` (`-3.2%`)** | `11,885` (`-5.1%`) | `238.3` (`+0.2%`) | `345.8 TF` / `44.1 TF/s` |
| **4. `pearl_opt_off`** | OFF (`0 TF`) | OFF | `7940.8` (`+1.0%`) | `27.78` (`-0.3%`) | `1.82` | **`101.50` (`+0.3%`)** | `12,498` (`-0.2%`) | `237.9` (`-0.0%`) | `0 TF` (10/10 bit-exact SHA!) |
| **5. `pearl_plus_ai_turbo`** | ON (`TMA=1`) | **ON**† | `8470.8` (`+7.7%`) | `29.34` (`+5.3%`) | `1.89` ⚠ | **`96.12` (`-5.0%`)** | `11,988` (`-4.3%`) | **`291.4` (`+22.5%`)** | `345.9 TF` / `44.6 TF/s` |
| **6. `full_opt_mining_off`** | OFF (`0 TF`) | **ON**† | `7882.0` (`+0.2%`) | `28.71` (`+3.0%`) | `1.85` | **`98.24` (`-2.9%`)** | **`12,594` (`+0.6%`)** | **`289.9` (`+21.8%`)** | `0 TF` |

*\*`Norm tok/s` locks `drafts/step` to Stock Mia's `1.82` (`2.82 tok/step ÷ ms/step`) so speculative draft variance (`⚠`, `|Δdrafts/step| > 0.05`) never disguises real GPU latency. †Builds 5–6 include the unreleased `[AI]` swarm bundle (disabled in prod `start.sh`): Wide-64 delivers `+21.8–22.5%` on `c8_distinct_code`, while bundled `C=1` decode flags added `+0.93 ms/step` (`-2.9%`) on `C=1` — pending per-flag ablation.*

**Key Pairwise Takeaways:**
- **Zero binary tax (`Build 4 vs 1`):** 64K `ms/step` `-0.3%`, `c8_code` `-0.0%`, bit-for-bit identical 64K SHA-256 across 10/10 repeats.
- **Pure `[PEARL]` kernel win (`Build 3 vs 2`):** `PEARL_TMA=1` cuts 64K TTFT `-1.2%`, `ms/step` `-0.8%`, boosts `c8_prefill` `+1.8%`, and lifts `75 W` idle V3 `+12.6%` (`+14.1%` TOP/s/W).
- **Unconfounded Pearl overhead (`Build 3 vs 4 / 1`):** `+6.1% / +7.1%` 64K TTFT, `+3.7% / +3.3%` `C=1` `ms/step`, `-4.9% / -5.1%` `c8_prefill`, `~0.0%` `c8_code`.
- **Pure `[AI]` speedup (`Build 6 vs 1`):** **`+21.8%`** on `c8_distinct_code`, `+1.9%` on `c8_mixed`, `+0.6%` on `c8_prefill`.

### B. Mode B — Standalone Idle V3 (`75 W` Cap, 0 Inference Traffic, 10 Steady-State Repeats, `mainnet`)

| Target | Power Cap | Live V3 `T-MAC/s` (min–max) | Equivalent `TOP/s` | Cluster Power | Max Temp | **`TOP/s` per W** | **`TOP/s` per ΔW** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`stock_mia`** | N/A | `0.0` (no miner) | `0.0` | `~40 W` | `~50°C` | `0.000` | `0.000` |
| **`pearl_ctrl_tma0`** (`PEARL_TMA=0`) | `75 W` | `230.6` (`217.1–235.3`) | `461.2` | `281.6 W` | `82.0°C` | `1.595` | `1.861` |
| **`pearl_opt_only`** (`PEARL_TMA=1`) | `75 W` | **`259.6` (`+12.6%`)** (`240.5–266.3`) | **`519.2`** | `277.7 W` | `83.0°C` | **`1.821` (`+14.1%`)** | **`2.114`** |

### C. Mode C — Live Between-Request Gap Mining (`75 W` Idle V3 in `10 s` Gaps vs Mode A `idle = 0%`, Build 5)

| Workload | Mode | TTFT ms (Δ vs Mode A) | Wall / TTLT | Decode / Agg tok/s | Gap Idle V3 (`mainnet`) | Gap Idle TF | Useful FP8 (`testnet2`) | Cluster Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`c8_distinct_code`** | Mode A (`idle=0%`) | `552.5` | `14.06 s` | `291.38` | `0.0 T-MAC/s` | `0.0` | `0.3 TF` | `118.8 W` |
| ↳ | **Mode C (`75 W` gaps)** | **`558.7` (`+1.1%`)** | **`14.06 s` (`0.0%`)** | **`291.38`** | **`282.7 T-MAC/s`** | **`4,948.9 TF`** | `0.3 TF` | `207.8 W` |
| **`c1_mixed_32k_512`** | Mode A (`idle=0%`) | `4246.4` | `9.40 s` | `54.48` | `0.0 T-MAC/s` | `0.0` | `171.0 TF` | `146.8 W` |
| ↳ | **Mode C (`75 W` gaps)** | **`3880.1` (`-8.6%`)*** | `8.26 s` | `61.98` | **`290.5 T-MAC/s`** | **`5,009.4 TF`** | `171.0 TF` | `247.3 W` |
| **`64k_code_frozen`** | Mode A (`idle=0%`) | `8470.8` | `18.85 s` | `98.50` (`29.34 ms/step`) | `0.0 T-MAC/s` | `0.0` | `345.8 TF` | `149.6 W` |
| ↳ | **Mode C (`75 W` gaps)** | **`7733.0` (`-8.7%`)*** | `17.10 s` | `109.45` (`26.88 ms/step`) | **`294.6 T-MAC/s`** | `0–5,234 TF` | `345.7 TF` | `132.7 W` |

*\*Why did `64k_code_frozen` and `c1_mixed_32k_512` run `-8.7%` faster in Mode C on the exact same `dsgb10_rank` process? Verified via in-engine `cudaEventElapsedTime` (`layers 0-19` `8365 → 7614 ms`, `1`-row decode `20.09 → 18.19 ms`, identical `1,740` FP8 mining calls): on DGX Spark's GB10 unified SoC, running `75 W` idle GEMM bursts (`peak 331.9 W`) during `10 s` gaps warms the SoC / LPDDR5X DVFS state compared to cold low-power `C=1` inference (`~150 W`).*

### D. Consensus Verification & Blackwell GB10 (`sm_121a`) Kernel Performance

- **End-to-End Plonky2/Starky ZK-STARK Proof Receipt (V3 & V4):** Verified bit-exact against Pearl's Rust `zk-pow` crate via `./test_pearl_v4_e2e --zk` (`PlainProofV4 base64 len=232804`, including all 8 CUDA-graph decode shapes `M=4, 8, 12, 16` on `wq_b` and `wo_b` and `PEARL_TMA=1`).
- **Live Network Submissions:**
  - **Peryn Mainnet Pool (V3 INT7):** **`1,027 / 1,028` (`99.9%`)** accepted shares live across 4× DGX Sparks with zero restarts and `< 2 ms` inference preemption.
  - **Pearl `testnet2` (V4 FP8):** Connected live via `getMiningInfo` / `submitBlock` (`cert_version=4`; currently runs solo full-block difficulty `~308,003 TF`/block, or ~2.2 h at `38.8 TF/s` continuous prefill, until V4 pool share targets launch).

Custom pure-CUDA SM121 `128×128×64`, 3-stage (`48 KB` SMEM), `2×2` warp (`64×64`/warp, 2 CTAs/SM, zero spills) single-sync GEMM with 2D L2 CTA swizzling (`GROUP_N=16`):

| Protocol | Matrix Shape (`M×N×K`) | 1× Spark GEMM | 1× Spark Full E2E | 4× Sparks Full E2E | Slice Latency |
|---|---|---:|---:|---:|---:|
| **V3 INT7** (`cert_version=3`) | `2048×16384×4096` | **83.73 T-MAC/s** | **79.86 T-MAC/s** (`159.7 TOP/s`) | **~320 T-MAC/s** | `1.72 ms` |
| **V3 INT7** (`cert_version=3`) | `4096×16384×4096` | **83.77 T-MAC/s** | **81.48 T-MAC/s** (`163.0 TOP/s`) | **~326 T-MAC/s** | `3.37 ms` |
| **V4 FP8** (`cert_version=4`) | `2048×16384×4096` | **159.74 TFLOP/s** | **147.56 TFLOP/s** | **~590 TFLOP/s** | `1.86 ms` |
| **V4 FP8** (`cert_version=4`) | `4096×16384×4096` | **163.84 TFLOP/s** | **153.52 TFLOP/s** | **~614 TFLOP/s** | `3.58 ms` |

<details>
<summary>Per-layer GB10 kernel timings (`benchmarks/gb10_kernel_profile.json`) &amp; archived `v0.1.0–v0.3.0` 1-shot traces</summary>

![GB10 sm_121a Kernel Speedup](assets/kernel-speedup-gb10.svg)

| Kernel / Layer Shape (`M×N×K`) | Latency (`v0.1` → **`v0.2+`**) | Effective Throughput (1× Spark) | Key Optimization |
|---|---:|---:|---|
| `wq_a` `3072×1280×5120` | `1.086 ms →` **`0.788 ms`** (`+38%`) | **`51.2 TF/s`** | Fused `prequant+Merkle` + double-buffered `cp.async` |
| `TOA wq_b` `3072×8192×1280` (slice 0) | *new* → **`0.755 ms`** | **`85.3 TF/s`** (`341 TF/s` 4×) | Non-owning L1 FP8 + TC peel + `BM=128` GEMM |
| `TOA wq_b` `3072×8192×1280` (slices 1–3, reused `A`) | *new* → **`0.665 ms`** | **`96.8 TF/s`** (`387 TF/s` 4×) | 4-way shared `A` prequant/Merkle cache |
| `wo_b` `3072×5120×2048` (`sum4` fused epilogue) | *new* → **`0.780 ms`** | **`82.6 TF/s`** (`330 TF/s` 4×) | Templated `DO_SUM4` FP32 epilogue in `k_pearl_infer_2x2` |
| Decode `wq_b` `M=4..16` (`8192×1280`, CUDA Graph) | *new* → **`50.2–61.6 µs`** | **`170–209 GB/s`** eff. | Single-CTA `k_decode_prep_a_fp8` + `k_pearl_decode_16x128x64` |
| Decode `wo_b` `M=4..16` (`5120×2048`, CUDA Graph) | *new* → **`59.1–73.9 µs`** | **`142–178 GB/s`** eff. | Fixed-address graph buffers, `(R % 4) == 0`, `stride=2` |

*Legacy 1-shot (`N=1`) traces retained for historical provenance (`benchmarks/e2e_1024_*.json`); superseded by the 10-repeat frozen-prompt audit above because dynamic prompt lengths and speculative `drafts/step` variance distorted raw `tok/s` — see [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).*

</details>

### E. Honest Trade-Offs & Limitations

- **Inference mining overhead is real, not zero:** Cold 92K prefill adds `+6.1–7.1%`, `C=1` decode adds `+3.3%` per step, and `c1_mixed_32k_512` wall time adds `+4.7–8.5%`. Set `PEARL_INFER_MINE=0` for `0%` inference penalty (while keeping live `mainnet` idle V3 gap-mining on), or set `PEARL_DECODE_MINE=0` to recover the `+3.3%` `C=1` decode cost while keeping `99.8%` of prefill FP8 PoUW.
- **Greedy bit-determinism:** With `PEARL_ENABLE=0`, output SHA-256 matches Stock Mia 10/10 times. With `PEARL_INFER_MINE=1`, FP8 tile accumulation order can occasionally flip a near-tie greedy token (equivalent quality, different SHA-256).
- **Unreleased `[AI]` `C=1` decode flags:** Wide-64 (`+21.8–22.5%` on `C=8` coding) is verified, while the unreleased `C=1` decode swarm flags bundled in Builds 5–6 (`GEMV_ROOFLINE=2` / `RING_TURBO=1` / `ATTN_WAVE=1` / `CERT=1`) caused a `+3.0%` (`-2.9%` norm tok/s) `C=1` regression and remain **OFF** in production `start.sh` pending individual ablation.
- **Sustained `75 W` idle thermals:** Unthrottled `75 W` idle V3 draws `~278–282 W` across 4 Sparks and reaches `82–83°C` under continuous load; run `pearl-watchdog.py` (`med ≤70°C` or `high ≤78°C`) to hold safe temperatures automatically.
- **Network split:** Idle V3 INT7 earns **live Pearl `mainnet`** shares via Peryn today; V4 FP8 inference PoUW runs on **`testnet2`** until V4 activates on mainnet.

---

## Architecture

![pearl_dgx_mining Zero-Sync Architecture](assets/architecture.svg)

| Path | Responsibility |
|---|---|
| [`pearl/include/pearl_tma.cuh`](pearl/include/pearl_tma.cuh) | Dynamic `cuTensorMapEncodeTiled` Blackwell SM121 3-stage TMA 2D loader (`SWIZZLE_64B`, 512-entry LRU descriptor cache, safe `cp.async` fallback). |
| [`pearl/src/pearl_gemm_sm121.cu`](pearl/src/pearl_gemm_sm121.cu) | Blackwell SM121 V4 FP8 idle & inference GEMMs (`k_pearl_infer_2x2<BM, 3, 16, DO_SUM4>` + `k_pearl_decode_16x128x64` CUDA-graph decode kernel) with 4-warp BLAKE3 lottery + rank-64 BF16 peel. |
| [`pearl/src/pearl_ops.cu`](pearl/src/pearl_ops.cu) | Fused zero-DRAM `launch_prequant_row_fp8_merkle` & `launch_fill_idle_a_merkle`, double-buffered `cp.async` Tensor Core peel, and single-CTA CUDA-graph `k_decode_prep_a_fp8`. |
| [`pearl/src/pearl_v3_sm121.cu`](pearl/src/pearl_v3_sm121.cu) | V3 INT7 SM121 idle mining kernel (`128×128×64`, `2×2` warps, 3-stage TMA, fused fill+Merkle, 16-row noise add, thread-owned `8×16` jackpot). |
| [`pearl/src/pearl_runtime.cpp`](pearl/src/pearl_runtime.cpp) | Dual-gateway runtime (`kMaxInferLayers=512`, 55% VRAM-slim non-owning `InferLayer` + `1.5 GiB` cap, 2-stream ping-pong idle pipeline, per-rank NVML thermal guard & PI power controller). |
| [`pearl-proof-bridge/`](pearl-proof-bridge/) | Rust static FFI library (`libpearl_proof.a`, `lto="thin"`, `target-cpu=native`) wrapping Pearl's official `zk-pow` crate for V3 & V4 proof building and local verification. |
| [`scripts/peryn-gateway.py`](scripts/peryn-gateway.py) | Zero-dependency Stratum → Pearl JSON-RPC 2.0 gateway (UDS + TCP bridge) with regional failover, 15m auto-failback, 4 s reconnect share buffer, and persistent share counts. |
| [`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py) | Closed-loop `°C` thermal daemon (`low / med / high`), `2.0 GiB` unified-memory OOM guard, SSH ControlMaster pooling, and non-invasive Stratum gateway self-healing. |
| [`scripts/patch_ds41f.py`](scripts/patch_ds41f.py) | Out-of-tree idempotent patcher for Mia's `v1.7` (`v19` lossless) `ds41f` engine registering VRAM-slim FP8 layers (`wq_a`, `wkv`, `TOA wq_b`, `wo_b` including `grouped_pq`, zero-VRAM decode aliases) before `m.spec_graphs()`. |
| [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) | Sanitized, one-command `sparkDash` Pearl mining UI & API patch bundle ([`apply.sh`](patches/sparkdash-pearl/apply.sh)). |
| [`pearl/tests/test_pearl_v4_e2e.cu`](pearl/tests/test_pearl_v4_e2e.cu) | End-to-end CUDA + Rust `zk-pow` consensus suite (GPU Merkle, V4 idle & inference proofs, full `--zk` Plonky2 ZK-STARK, fused prequant-Merkle bit-exactness, and live CUDA-graph decode verification). |

---

## Bundled `sparkDash` Pearl Mining Dashboard Patch

This repository includes a turnkey, sanitized patch for [`sparkDash`](https://github.com/sparkDash) under [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) that adds a full **Pearl PoUW Mining** tab and overview card:

- Live idle power-cap slider (`0%..100%`) synced directly to `pearl-ctl.sh` and `pearl-watchdog.py`
- Separate **Testnet FP8 (Inference PoUW)** vs **Mainnet INT7 (Idle PoUW)** hashrate charts & 5m / 60m / 1d / 30d net-profit projections
- Live **CoinMarketCap `PRL` price** feed + configurable electricity rate (`$/kWh`)
- **`p`-key Privacy / Anonymize Mode** (and UI toggle) that masks exact earnings figures & places the Pearl address cleanly at bottom-right for screenshots

```bash
# Apply to your local sparkDash checkout:
./patches/sparkdash-pearl/apply.sh /path/to/sparkDash
```

---

## Quickstart

### Prerequisites
- 4× NVIDIA DGX Spark (`GB10`, `sm_121a`) with [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (`v1.7+`) and [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights
- CUDA 13.x (`sm_121a`), CMake 3.24+, Rust toolchain (`cargo`), Python 3.10+

### 1. Configure
```bash
cp scripts/pearl.conf.example scripts/pearl.conf
# Edit scripts/pearl.conf with your Pearl Taproot address (prl1p...), LAN head IP,
# PEARL_IDLE_POWER_PCT, and optional PEARL_INFER_MINE / PEARL_DECODE_MINE toggles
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
# Gateway & watchdog unit tests (failover, persistence, JSON-RPC, thermal controller)
python3 -m unittest discover -s scripts -p "test_*.py" -v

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
./pearl-ctl.sh profile med   # RECOMMENDED: ≤70°C (~211 W, ~145 T-MAC/s)
./pearl-ctl.sh profile low   # Whisper-quiet: ≤62°C (~99 W, ~40 T-MAC/s)
./pearl-ctl.sh profile high  # Max thermal-guarded yield: ≤78°C (~260–296 T-MAC/s)
./pearl-ctl.sh profile off   # 0% idle (inference PoUW only)
./pearl-ctl.sh pct 35        # Or set any exact 0..100% value live
./pearl-ctl.sh watchdog      # Live 4-Spark thermal & self-healing telemetry
./pearl-ctl.sh status        # Live cluster stats
```

### 5. Reproduce Benchmarks
```bash
# 10-repeat apples-to-apples 6-build suite (frozen prompt pack mia_canonical_v1.json)
python3 scripts/bench_mia_vs_latest.py --help

# Concurrent saturation (c=1, c=8 mixed, c=8 continuous prefill) + 4-Spark NVML 1 Hz power
python3 scripts/bench_concurrent_saturation.py --label custom_on --out benchmarks/custom_conc.json

# 2x2 factorial economic crossover (Pure vs Duplex vs Idle vs Both)
python3 scripts/bench_economic_crossover.py --help
```

---

## Tuning Notes: TP=4 vs. TP=8 & Switchless Ring

- **TP=4 vs. TP=8:** Upstream [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) `v1.7` now supports TP=3, TP=4, and switched TP=8 (`DSGB10_RANKS=8`). Our **`pearl/` CUDA library and `PearlRuntime` are completely rank-agnostic** and drop cleanly into TP=4 or TP=8 builds without kernel changes.
- **Switchless ring vs. 200GbE switch (`140–151 tok/s`):** Mia's headline `140–151 tok/s` runs over a **200GbE RDMA switch** with `DSGB10_RING_DIRECT=2` and `DSGB10_RING_RSBAL=1`. On a switchless 4-Spark ring, raw `tok/s` moves heavily with speculative `drafts/step` (`(1 + drafts/step) / (ms/step / 1000)`): our frozen `92,732`-token codebase prompt runs at `27.87 ms/step` / `1.82` drafts/step = `101.4 tok/s` on Stock Mia (`28.80 ms/step` / `97.9` norm tok/s with Pearl ON), while shorter/more repetitive prompts with `3.0–4.5` drafts/step reach `120–158 tok/s`. Keep **`DSGB10_OEA` OFF** (`v0.3.3` confirmed `OEA=4,12,9` hurts draft acceptance on real coding).

---

## Release History (`v0.1.0` → `v0.5.0`)

Full shareable release notes with charts and traces live in the **[Release Hub (`docs/releases/README.md`)](docs/releases/README.md)** and **[`CHANGELOG.md`](CHANGELOG.md)**:

- **[`v0.5.0`](docs/releases/v0.5.0.md)** — **Upstream Mia `v1.7` (`TP=4 lossless v19` + `ds41-fast` v0.9.0) Integration**, `grouped_pq` V4 FP8 mining hook, PR #21 `state_unspill` E8 compatibility, native `DSGB10_COPY_SAM=1`, and 10-repeat 6-build benchmark & honesty sweep.
- **[`v0.4.1`](docs/releases/v0.4.1.md)** — `[AI]` PearlQuant `E8-3bit + RHT` live cold SSD spill (`2.13×` smaller on disk, `328 ms` GPU reload) + standalone 128K–1M indexer microbenchmark.
- **[`v0.4.0`](docs/releases/v0.4.0.md)** — `[AI]` Deterministic TP=4 Cross-Session Suffix Automaton (`DSGB10_COPY_SAM=1`, `0.44 µs` lookup, `Cmd::sam_hash`) + `C=1` decode micro-profiler.
- **[`v0.3.5`](docs/releases/v0.3.5.md)** — `[PEARL]` Opt-in shared FP8 expert PoUW (`PEARL_INFER_SHARED=1`, `+25.3%` useful `testnet2` FP8) + native `mxf4` bandwidth study.
- **[`v0.3.4`](docs/releases/v0.3.4.md)** — `[PEARL]` Production 3-stage SM121 TMA 2D (`PEARL_TMA=1`: `+12.6%` idle V3 / `+14.1%` TOP/s/W across 10 repeats) + KPI regression gate.
- **[`v0.3.3`](docs/releases/v0.3.3.md)** — `[PEARL]` Uniform `2190 MHz` clocks (`-24%` cluster power across every workload) + 3 GB10 `sm_121a` experimental tracks.
- **[`v0.3.2`](docs/releases/v0.3.2.md)** — `[PEARL]` Fused zero-DRAM fill+Merkle kernels (`+5.65%` V3 E2E), 4-warp BLAKE3 epilogue, `2.0 GiB` OOM guard, SSH ControlMaster, and 4 s gateway share buffer.
- **[`v0.3.1`](docs/releases/v0.3.1.md)** — `[PEARL]` Closed-loop `°C` thermal profiles (`62 / 70 / 78°C`) & `sparkDash` live net-profit cards.
- **[`v0.3.0`](docs/releases/v0.3.0.md)** — `[PEARL]` 2-stream ping-pong idle pipeline (`+10.6%` peak to `296.4 T-MAC/s`), `-10.1 s` `c=4` fix (`PEARL_DECODE_MAX_M=12`), `PEARL_REGISTER_LATE_LAYERS=0`, and `pearl-watchdog.service`.
- **[`v0.2.1`](docs/releases/v0.2.1.md)** — 36-trial 2×2 factorial V4 FP8 economic crossover (`0.447` vs `0.582 J/TF` at `c=1`).
- **[`v0.2.0`](docs/releases/v0.2.0.md)** — 10.25× useful FP8 PoUW (`100%` dense FP8 attention), 55% VRAM-slim `InferLayer`, CUDA-graph decode PoUW, NVML power A/B, and `sparkDash` patch.
- **[`v0.1.0`](docs/releases/v0.1.0.md)** — Initial Blackwell GB10 `sm_121a` Pearl V3/V4 PoUW engine (`30–97×` Tensor Core peel).

---

## License & Acknowledgments

- Released under the [MIT License](LICENSE).
- Model weights: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT).
- Serving engine: [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), built on [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) and [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4).
- Mining consensus: Pearl official `zk-pow` & `pearl-blake3` crates.
