# pearl_dgx_mining

**Mine Pearl at home on your 4× NVIDIA DGX Spark AI cluster — turning idle GPU hours into live `mainnet` V3 shares and fusing Blackwell `sm_121a` V4 FP8 Proof-of-Useful-Work (PoUW) directly into [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) TP=4 inference.**

[![Version](https://img.shields.io/badge/Release-v0.11.0-c084fc?style=flat-square)](https://github.com/JeremiahR/pearl_dgx_mining/releases/tag/v0.11.0)
[![Release Pages](https://img.shields.io/badge/Release%20Pages-v0.1.0%20%E2%86%92%20v0.9.2-34d399?style=flat-square)](docs/releases/README.md)
[![Changelog](https://img.shields.io/badge/Changelog-CHANGELOG.md-38bdf8?style=flat-square)](CHANGELOG.md)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Hardware](https://img.shields.io/badge/GPU-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&logo=nvidia&logoColor=white)](#verified-benchmarks--methodology)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20Blackwell%20TMA%20%2F%20MXFP8-059669?style=flat-square)](#two-engineering-tracks-pearl-mining-vs-deepseek-ai-engine)
[![Rust](https://img.shields.io/badge/Rust-zk--pow%20%2B%20Watchdog-f59e0b?style=flat-square&logo=rust&logoColor=white)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](LICENSE)

If you already run a 4× NVIDIA DGX Spark desk cluster for local coding and chat with `DeepSeek-V4.1-Flash-1214`, your GPUs spend most of the day waiting for your next prompt — and even during inference, they execute hundreds of TFLOPs of FP8 matrix math that can simultaneously prove useful work. **`pearl_dgx_mining`** turns that cluster into a turnkey, thermally self-managed **home AI + Pearl mining rig**:

- **Live `mainnet` V3 gap-mining between prompts:** Automatically mines Pearl V3 INT7 via Peryn whenever the cluster is idle — hitting **`259.6 T-MAC/s` (`519.2 TOP/s`, `$3.68/day` / `$110.28/mo` gross 24/7, or `$82.71/mo` gross / `+$64.06/mo` net at 18h/day unused home hours)** at **`1.821 TOP/s/W`** (`75 W` sustained cap; `99.9%` accepted shares, `1,027 / 1,028`) with **`~1%` (`+6 ms`) wake-up TTFT** when a new prompt arrives *(all USD estimates use the **30-day average PRL price of `$1.61/PRL`**, `2026-11-23` → `2026-12-23`, live Peryn `105.09 E-MAC/s`, `$0.145/kWh`)*.
- **Fused V4 FP8 inference mining (`testnet2` today, mainnet-ready):** Covers **100% of dense FP8 attention** during prefill (including Mia `v1.7` / `TP=4 lossless v19`'s new `grouped_pq` path) plus CUDA-graph-native decode PoUW — proving **`236–1,005 TF`** per 64K–256K prompt (**`~$0.019–$0.082` per 1,000 prompts**; `345.8 TF` / **`~$0.028` per 1,000** on our 92K frozen coding prompt) and **`44.1 TF/s` sustained** (`$0.31/day` / `$9.37/mo` gross, **`+$7.31/mo` net** @ `78%` electricity margin; mainnet-equiv. @ 30d avg `$1.61/PRL`), verified end-to-end with **Plonky2/Starky ZK-STARK proofs**.
- **Measured inference mining cost (single binary, toggleable at runtime):** Multi-agent coding (`×2..×16`) is **`1.4%–3.2%` slower** than Stock Mia `v1.7`, single-stream `C=1` Prose decode drops from **`87.6 → 81.8 tok/s` (`-6.6%`, `+12 ms` TTFT)**, `4K–8K` prompts add **`+0.07 s`**, and `64K–256K` cold prompts add **`+1.05 s` to `+1.92 s`**. The patched engine adds **`0.0%` binary overhead** vs Stock Mia when toggled off (`PEARL_ENABLE=0`, 10/10 bit-exact SHA-256).
- **Cluster upgrades over vanilla Stock Mia `v1.7` (even with mining OFF):** Bundles upstream **Mia `v1.7` (`TP=4 lossless v19`)** with uniform `2190 MHz` clocks (**`-24%` cluster power**), **`2.13×` smaller cold NVMe session spills (`E8-3bit`)**, **Tailscale SSH `LimitMEMLOCK=infinity` auto-fix**, a **native zero-dependency Rust [`pearl-watchdog`](pearl-watchdog/)** thermal/OOM daemon (`low ≤62°C`, `med ≤70°C`, `high ≤78°C`), and bundled [`sparkDash`](patches/sparkdash-pearl/) live slider + auto-refreshed 30-day average `PRL` profit dashboard. *(Note: `v0.5.0` with inference mining ON does **not** beat Stock Mia `v1.7` on raw tok/s or prefill speed — use Path 1 `PEARL_INFER_MINE=0` for zero speed loss + live `mainnet` idle mining.)*

> **Built on open community work:** [`pearl-research-labs/pearl`](https://github.com/pearl-research-labs/pearl) (`miner-optimizations` / `simplify-miner` / `zk-pow`), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) & [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash), and [`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast) — see full per-optimization attribution in [Acknowledgments](#acknowledgments--speedup-attribution) and [`docs/acknowledgements.json`](docs/acknowledgements.json).

> **Latest Release — [`v0.11.0`](https://github.com/JeremiahR/pearl_dgx_mining/releases/tag/v0.11.0) (Lossless `wo_b` `cat3_K+sum2` / `cat4_K` Fusion, Zero-Sync TMA, BLAKE3-in-Peel & `744.2 TF/s` Idle):** Cuts same-engine prefill mining overhead to **`+1.31%`** on `64K` cold prefill (`+90 ms`, `$0.80/hr`), **`+3.31%`** on `92K` frozen code TTFT (`+223 ms`, `345.2 TF`, `$0.46/hr`), **`+3.58%`** on `8× 64K` burst (`2,761.6 TF @ 49.5 TF/s`, `$0.42/hr`), **`+2.30%`** on `8×` concurrent mixed (`685.6 TF`), and **`+0.19%` total (`+3.2 min` across `28.24 hrs`, `$0.41/hr`, `98.1%` TF retained)** on real 6-day DGX traffic (`1.53B` input / `9.5M` output, `PEARL_DECODE_MINE=0`). Exclusive 4× V4 idle reaches **`744.2 TF/s`** (`+12.2%` vs `v0.9.1`). **100% Plonky2 ZK-PoW bit-exact.** Built directly on [`v0.10.0`](https://github.com/JeremiahR/pearl_dgx_mining/releases/tag/v0.10.0) (zero-sync TMA, BLAKE3-in-Peel, smart pre-stage, idle L2/NOWRITE_A) — reproduce with `python3 scripts/report_release_overhead.py --strict-tf`.

> **Prior Release — [`v0.9.2`](docs/releases/v0.9.2.md) (Wave A+B Zero-Materialization Prefill Prep, Bug A/B/C Fixes, Comm-Shadow Pre-Stage, Mia `v1.9.1` Rebase & Prefill-Only Default `PEARL_DECODE_MINE=0`):** Clean same-engine A/B on Mia `v1.9.1` + `ds41-fast` Tier A (100% full TF coverage verified: `92K = 345.20 TF`, `C=8 64K = 2,761.6 TF @ 48.1 TF/s`): `92K` TTFT **`+4.72%`** (`7.05 s` vs `6.73 s`, `$0.32/hr`), `92K` full turn **`+1.90%`** (`+303 ms`, `$0.34/hr`), `C=8` mixed **`+4.01%`** (`685.6 TF`), output decode **`0.00%`** (`DECODE=0`), and real 6-day DGX history (`1.53B` input @ `94.8%` cache hit / `9.52M` output) weighted overhead **`+0.32%` (`+5.4 min` across `28.2 hrs`, `$0.24/hr`, keeping `98.1%` of infer PoUW TF)**. Exclusive 4× V4 idle hits **`702.3 TFLOP/s` (`+5.9%`)**; **100% Plonky2 ZK bit-exact**. See [`docs/releases/v0.9.2.md`](docs/releases/v0.9.2.md).

> **Prior Release — [`v0.9.1`](docs/releases/v0.9.1.md) / [`v0.9.0`](docs/releases/v0.9.0.md) (`[PEARL]` `miner-optimizations` `289.59 T-MAC/s` 75W Idle + `[AI]` `ds41-fast` Tier A Synergy & `[OPS]` Cost Compare TEE + Mining Revenue):** Ports upstream `pearl-research-labs/pearl` (`origin/miner-optimizations@14db064a`, PR `#597`/`#598`), lifting 4-Spark `75 W` `mainnet` V3 idle (`PEARL_V3_WS=1`) to **`289.59 T-MAC/s` (`579.2 TOP/s`, `2.00 TOP/s/W`, `+11.6%` vs `v0.5.0`, `77.2°C`, Plonky2 ZK PASS)** and V4 idle to **`663.0 TFLOP/s` 4× E2E**. Paired with our cleanly separated 15-file **`[AI]` `knapcio/ds41-fast` (`v0.17.0`) Tier A patch** ([`patches/ds41-fast-tier-a.patch`](patches/ds41-fast-tier-a.patch), **3/3 greedy SHA-256 bit-exact parity** vs Stock Mia `v1.7` OFF), even benchmarked strictly against our **fastest non-mining codebase per workload** (`best(ds41-fast Tier A OFF, Stock Mia v1.7 OFF)`), Pearl-ON cold prefill overhead is **`-3.5% to -5.4%`** across `4K–128K` (`+0.03%` at `256K` `n=1` with `977.7 TF`), frozen **`92K` TTFT `+5.67%`** (`+432 ms`, `345.8 TF`), **`c8_prefill_64k_1 +6.20%`** (`45.35 TF/s`), earning **`$0.21–$0.38/hr` of wait**. Also upgrades `sparkDash` **Cost Compare** to default **Auto — Best TEE** attribution + live **Pearl Mining Revenue So Far** (`paid + unpaid @ 30d avg`). Full strictly-attributed tables in [`benchmarks/README.md`](benchmarks/README.md) & [`docs/releases/v0.9.0.md`](docs/releases/v0.9.0.md).

---

## Latest Benchmarks (`v0.11.0` Live): Actively-Mining Overhead vs. Same-Engine Best Non-Mining & Release Progression

![Pearl v0.11.0 Canonical Benchmarks on 4× DGX Spark](benchmarks/v011_benchmark_card.png)

*Every row compares the exact same **`v0.11.0` (`Mia v1.9.1 + ds41-fast Tier A`)** binary ON vs OFF on isolated `:8899` (`--disk-gib 0 --session-gib 0`, `idle = 0%`, `reused = 0`, **100% Plonky2 ZK bit-exact**), priced at **`$1.61/PRL`** 30d avg (`$0.0819 / 1M TF`). Zero-mining (`0 TF`) decode-only rows are intentionally omitted because `PEARL_DECODE_MINE=0` (live default) skips memory-bound output decode (`0.00 ms` tax) while keeping **`98.1%`** of real-world inference PoUW FLOPs from input prefill. Reproduce anytime with `python3 scripts/report_release_overhead.py --strict-tf` (spec in [`benchmarks/DEFAULT_BENCHMARK.md`](benchmarks/DEFAULT_BENCHMARK.md)).*

| Actively Mining Benchmark (4× DGX Spark) | Best Non-Mining (`v0.11.0` OFF) | **`v0.11.0` Pearl ON** | Overhead & Extra Wait | Mined (`TF`) | **Paid / Hr of Wait** |
|---|---:|---:|---:|---:|---:|
| **`4K` Cold Input Prefill** | `12,844 ptok/s` (`412 ms`) | **`12,367 ptok/s`** (`427 ms`) | **`+3.6%`** (`+15 ms`) | `16.0 TF` | **`$0.32/hr`** |
| **`8K` Cold Input Prefill** | `13,830 ptok/s` (`685 ms`) | **`13,526 ptok/s`** (`701 ms`) | **`+2.4%`** (`+16 ms`) | `30.6 TF` | **`$0.56/hr`** |
| **`16K` Cold Input Prefill** | `13,988 ptok/s` (`1.26 s`) | **`13,569 ptok/s`** (`1.30 s`) | **`+3.1%`** (`+39 ms`) | `55.9 TF` | **`$0.42/hr`** |
| **`32K` Cold Input Prefill** | `14,332 ptok/s` (`2.38 s`) | **`13,916 ptok/s`** (`2.45 s`) | **`+3.0%`** (`+71 ms`) | `127.2 TF` | **`$0.53/hr`** |
| **`64K` Cold Input Prefill** | `9,739 ptok/s` (`6.82 s`) | **`9,614 ptok/s`** (`6.91 s`) | **`+1.3%`** (`+90 ms`) | `243.9 TF` | **`$0.80/hr`** |
| **`32K` Mixed (`C=1`, +512 out)**‡ | `8.04 s` | **`8.09 s`** | **`+0.55%` wall** (`+0.04 s`) | `170.7 TF` (`21.1 TF/s`) | **`$1.13/hr`** |
| **`92K` Frozen Code TTFT** | `6.74 s` | **`6.96 s`** | **`+3.31%`** (`+223 ms`) | **`345.2 TF`** | **`$0.46/hr`** |
| **`92K` Full Turn (+1k out)**‡ | `15.67 s` | **`16.50 s`** | **`+5.30%`** (`+830 ms`) | **`345.2 TF`** | `$0.12/hr` |
| **`8×` Concurrent Mixed (`16K+512`)**‡ | `79.82 s` | **`81.66 s`** | **`+2.30%`** (`+1.84 s`) | `685.6 TF` (`8.4 TF/s`) | `$0.11/hr` |
| **`8×` `64K` Input Burst (`8×92K`)** | `53.84 s` | **`55.77 s`** | **`+3.58%`** (`+1.93 s`) | **`2,761.6 TF`** (`49.5 TF/s`) | **`$0.42/hr`** |
| **`4×` Exclusive V4 Idle** | — | **`744.2 TF/s`** | `0 ms` (idle only) | `744.2 TF/s` | **`$0.22/hr`** gross |
| **Real 6-Day History (`1.53B` in / `9.5M` out)**†‡ | `28.24 hrs` (`2.2h` PF / `26.0h` out) | **`28.30 hrs`**†‡ | **`+2.4%` PF / `+0.19%` total** (**`+3.2 min`** / 6d) | **`267,697 TF`** (`98.1%`) | **`$0.41/hr`** |

### Historical Release Progression (`v0.3.4 → v0.11.0`, Each Release Strictly vs. Its Own Same-Session OFF)

| Release | 92K TTFT | 64K Prefill | C=8 64K Burst | C=8 Mixed | Output Decode | **6-Day Weighted (As Shipped)** | **6-Day Weighted (Prefill-Only)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v0.3.4`** *(3-stage TMA)* | `+7.13%` | — | `+5.37%` | `+6.06%` | `+3.35%` *(mined)* | **`+3.64%`** | **`+0.55%`** |
| **`v0.5.0`** *(Mia v1.7)* | — | `+18.29%` | — | — | `+1.88%` *(mined)* | **`+3.14%`** | **`+1.41%`** |
| **`v0.6.0`** *(SM121 pass)* | `+7.92%` | `+11.14%` | `+7.81%` | `+8.07%` | `+3.59%` *(mined)* | **`+3.92%`** | **`+0.61%`** |
| **`v0.7.0`** *(cat4 + L2PF)* | `+10.17%` | `+3.45%` | `+6.63%` | `+6.64%` | `+2.36%` *(mined)* | **`+2.96%`** | **`+0.78%`** |
| **`v0.8.0`** *(Quad BLAKE3)* | `+7.68%` | `+5.13%` | `+6.22%` | `+3.54%` | `+2.95%` *(mined)* | **`+3.31%`** | **`+0.59%`** |
| **`v0.9.0/1`** *(Tier A)* | `+5.67%` | `+1.76%` | `+6.20%` | `+4.88%` | `+3.95%` *(mined)* | **`+4.08%`** | **`+0.44%`** |
| **`v0.9.2`** *(Wave A+B, `DECODE=0`‡)* | `+4.72%` | `+3.97%` | `+6.51%` | `+4.01%` | *off (`0 TF`)*‡ | **`+0.33%`** | **`+0.33%`** |
| **`v0.10.0`** *(Zero-sync TMA + B3-in-Peel)* | `+3.56%` | `+1.57%` | `+4.26%` | `+1.87%` | *off (`0 TF`)*‡ | **`+0.25%`** | **`+0.25%`** |
| **`v0.11.0`** *(Lossless `cat3_K`/`cat4_K`)* | **`+3.31%`** | **`+1.31%`** | **`+3.58%`** | **`+2.30%`** | *off (`0 TF`)*‡ | **`+0.23%`** | **`+0.23%`** |

*†Real 6-day profile ([`benchmarks/dgx_6day_traffic_profile.json`](benchmarks/dgx_6day_traffic_profile.json), `2026-12-19..2026-12-24`): `1,529.3M` input (`94.83%` cached = `79.0M` uncached) + `9.52M` output @ `101.5 tok/s` avg (`7.8%` prefill / `92.2%` output GPU time). ‡`PEARL_DECODE_MINE=0`: `0 TF` and `0.00 ms` tax during output generation.*

---

## Prior Baseline Archive (`v0.9.1` Live): Overhead vs. Fastest Non-Mining Codebase, User Perception & Revenue per Hour of Wait

*Every row compares **`v0.9.1` Live (`[PEARL]` `miner-optimizations` + `[AI]` `ds41-fast` Tier A ON, `495e2c1e98201529`)** against the **fastest non-mining build we have for that exact workload** (`best(ds41-fast Tier A OFF, Stock Mia v1.7 OFF)` — tagged in column 2 so no `[AI]` speedup ever masks Pearl mining cost). Measured same-session on isolated `:8899` (`2190 MHz`, `idle = 0%`, `reused = 0`), priced at the **30-day average `$1.61/PRL`** (`$0.0819 / 1M TF`, `105.09 E-MAC/s`, mainnet-equivalent for V4). Only workloads where Pearl inference mining is actively running are included below; see [`benchmarks/README.md`](benchmarks/README.md) and [`docs/releases/v0.9.0.md`](docs/releases/v0.9.0.md) for all raw JSONs.*

### Prefill (Where 99.8% of Inference Mining Revenue Comes From)

| Workload | Fastest Non-Mining Baseline | `v0.9.1` Live (Pearl ON) | Overhead (`%` & Time) | User Perception | Mined (`TF`) | **Revenue / Hr of Wait** |
|---|---:|---:|---:|---|---:|---:|
| **`4K` Cold Prefill** | `12,297 ptok/s` (`436 ms`) *(`ds41-fast` OFF)* | `11,755 ptok/s` (`450 ms`) | **`-4.4%`** (`+14.4 ms`) | Imperceptible | `16.1 TF` | **`$0.33/hr`** |
| **`8K` Cold Prefill** | `12,877 ptok/s` (`736 ms`) *(Mia `v1.7` OFF)* | `12,432 ptok/s` (`761 ms`) | **`-3.5%`** (`+24.9 ms`) | Imperceptible | `20.4 TF` | **`$0.24/hr`** |
| **`16K` Cold Prefill** | `13,046 ptok/s` (`1.36 s`) *(`ds41-fast` OFF)* | `12,336 ptok/s` (`1.43 s`) | **`-5.4%`** (`+71.1 ms`) | Imperceptible | `50.9 TF` | **`$0.21/hr`** |
| **`32K` Cold Prefill** | `13,169 ptok/s` (`2.59 s`) *(`ds41-fast` OFF)* | `12,536 ptok/s` (`2.72 s`) | **`-4.8%`** (`+125 ms`) | Imperceptible | `117.0 TF` | **`$0.28/hr`** |
| **`64K` Cold Prefill** | `12,018 ptok/s` (`5.55 s`) *(Mia `v1.7` OFF)* | `11,565 ptok/s` (`5.77 s`) | **`-3.8%`** (`+216 ms`) | Barely noticeable | `274.6 TF` | **`$0.38/hr`** |
| **`92K` Frozen Code (TTFT)** | `7.62 s` *(`ds41-fast` OFF)* | `8.06 s` | **`+5.7%`** (`+432 ms`) | Slight beat before reply | `345.8 TF` | **`$0.24/hr`** |
| **`128K` Cold Prefill** | `11,511 ptok/s` (`11.49 s`) *(Mia `v1.7` OFF)* | `11,052 ptok/s` (`11.96 s`) | **`-4.0%`** (`+476 ms`) | Half-second extra pause | `480.4 TF` | **`$0.30/hr`** |
| **`256K` Cold Prefill *(n=1)*** | `11,088 ptok/s` (`23.74 s`) *(Mia `v1.7` OFF)* | `11,091 ptok/s` (`23.74 s`) | **`+0.0%`** (`-5.2 ms`, *single sample*) | Within run noise (`n=1`) | `977.7 TF` | *(`n=1`, `<0 ms`)* |
| **`C=8` `64K` Prefill Burst** | `12,938 ptok/s` (`57.34 s` wall) *(`ds41-fast` OFF)* | `12,183 ptok/s` (`60.89 s` wall) | **`+6.2%` wall** (`+3.55 s`), `+6.2%` med TTFT (`+2.0 s`) | Slight extra queue time | `2,761.6 TF` (`45.4 TF/s`) | **`$0.23/hr`** |
| **`C=8` Mixed (`16K+512`)** | `76.59 s` (`53.5 tok/s`) *(Mia `v1.7` OFF)* | `83.11 s` (`49.3 tok/s`) | **`+8.5%` wall** (`+6.52 s`) | Noticeable on saturated batch | `689.2 TF` (`8.3 TF/s`) | **`$0.03/hr`** |

### Decode (Active Decode Mining Rows Only — Where Latency Exists, Revenue Is Near-Zero)

| Workload | Fastest Non-Mining Baseline | `v0.9.1` Live (Pearl ON) | Overhead (`%` & Time) | User Perception | Mined (`TF`) | **Revenue / Hr of Wait** |
|---|---:|---:|---:|---|---:|---:|
| **`92K` `C=1` Decode (1,024 tok)** | `102.9` norm (`27.51 ms/step`) *(`ds41-fast` OFF)* | `98.6` norm (`28.70 ms/step`) | **`+4.3%` step** (`+371 ms` / 1k tok) | Indistinguishable (`~100 tok/s`) | `0.55 TF` | **`$0.0004/hr`** |
| **`×1` Prose (`temp=1.0`)** | `85.9 tok/s` (`133 ms` TTFT) *(`ds41-fast` OFF)* | `86.7 tok/s` (`130 ms` TTFT) | **`+1.0%`** (`-0.06 s` / 512 tok, *`temp=1` noise*) | Indistinguishable | `0.24 TF` | *(`<0 ms`)* |
| **`×2` Prose** | `123.7 tok/s` (`63.4`/str) *(`ds41-fast` OFF)* | `119.0 tok/s` (`61.0`/str) | **`-3.8%`** (`+0.32 s` / 512 tok) | Indistinguishable | `0.44 TF` | **`$0.0004/hr`** |
| **`×4` Prose** | `173.1 tok/s` (`45.8`/str) *(`ds41-fast` OFF)* | `166.5 tok/s` (`44.8`/str) | **`-3.8%`** (`+0.26 s` / 512 tok) | Indistinguishable | `0.74 TF` | **`$0.0008/hr`** |
| **`×8` Prose** | `218.8 tok/s` (`30.6`/str) *(Mia `v1.7` OFF)* | `216.6 tok/s` (`30.6`/str) | **`-1.0%`** (`+0.01 s` / 512 tok) | Indistinguishable | `1.01 TF` | **`$0.05/hr`** |
| **`92K` `C=1` Full Request (TTLT)** | `17.55 s` *(`ds41-fast` OFF)* | `18.36 s` | **`+4.6%`** (`+803 ms` total) | Slight pause + identical stream | `345.8 TF` | **`$0.13/hr`** |

### Standalone Mainnet V3 Idle Mining — Monthly Net Revenue & `v0.9.1` Boost (`$0.145/kWh`, `$1.61/PRL` 30d avg)

*Between prompts, `v0.9.1`'s warp-specialized persistent `PEARL_V3_WS=1` kernel lifts directly measured `75 W` Mode B idle **`+11.6%`** (`259.6 → 289.59 T-MAC/s`) and **`+9.4%` `TOP/s/ΔW`** (`2.114 → 2.312`, `77.2°C` max) with `0 ms` inference wait:*

| Power Profile | Active Rate (`T-MAC/s`) | Power (`ΔW` vs quiet) | **18h/day Net / Mo** *(Gross − Elec)* | **18h Net Boost vs Prior** | **24/7 Net / Mo** *(Gross − Elec)* |
|---|---:|---:|---:|---:|---:|
| **`med ≤ 70°C` *(Recommended, proj. `+9.4%` eff.)\**** | `207.9` *(was `190.1`)* | `263.4 W` (`+213.1 W`) | **`+$49.56/mo`** (`$66.24 − $16.69`) | **`+$5.67/mo` (`+12.9%`)** | **`+$66.08/mo`** (`$88.32 − $22.25`) |
| **`high 75 W` *(Measured Mode B, `v0.9.1` vs `v0.5.0`)*** | **`289.59`** *(was `259.6`)* | `290.6 W` (`+251.1 W`) | **`+$72.61/mo`** (`$92.27 − $19.66`) | **`+$8.55/mo` (`+13.4%`)** | **`+$96.81/mo`** (`$123.03 − $26.21`) |
| **`high 75 W` *(vs `v0.3.x` Pre-TMA `230.6`)*** | **`289.59`** *(was `230.6`)* | `290.6 W` (`+251.1 W`) | **`+$72.61/mo`** (`$92.27 − $19.66`) | **`+$18.09/mo` (`+33.2%`)** | **`+$96.81/mo`** (`$123.03 − $26.21`) |

*\*`high 75 W` (`289.59 T-MAC/s`) is directly measured across 5 repeats ([`v090_mode_b_v3_ws_75w.json`](benchmarks/v090_mode_b_v3_ws_75w.json)). `med ≤ 70°C` applies the conservative `+9.4%` `TOP/s/ΔW` V3_WS efficiency lift to the same `213.1 W` thermal envelope (note: the original `190.1 T-MAC/s` `med` run was pre-TMA `v0.3.1`; at full `v0.9.1` `2.312 TOP/s/ΔW`, `med` scales up to `~246 T-MAC/s` = `+$61.80/mo` net @ 18h/day). Setting `PEARL_DECODE_MINE=0` keeps **99.8% of inference TF** while lifting full `92K` wait-pay from **`$0.13/hr` → `~$0.24/hr`**.*

---

## Cluster Performance & Payoff at a Glance

> **The Gut Takeaway — What does mining during inference actually cost the user?**
> Single-stream `C=1` Prose decode drops from **`87.6 → 81.8 tok/s` (`-6.6%`, `+12 ms` TTFT)** — a measurable drop, though both rates remain ~10× above human reading speed (`~5–8 tok/s`). Multi-agent coding (`×2..×16`) drops **`1.4%–3.2%`** (`46.0` vs `45.4 tok/s/stream` at `×4`, `29.5` vs `30.7` at `×8`). Cold prompts add **`+0.07 s`** at `4K–8K`, **`+0.25–0.36 s`** at `16K–32K`, and **`+1.05–1.92 s`** on `64K–256K` reads (`5.76 → 6.81 s` at `64K`, `25.13 → 27.05 s` at `256K`) while proving **`236–1,005 TF`** (`~$0.019–$0.082` per 1,000 prompts, mainnet-equiv. @ `$1.61/PRL` 30d avg).
>
> **What that pays per hour of extra wait (`$/hr`):** Dividing USD earned by the extra seconds added works out to **`$0.05–$0.18/hr` of wait time** (`$0.048/hr` at `4K`, `$0.066/hr` at `64K`, `$0.155/hr` at `256K`, `$0.182/hr` on `92K` 10-repeat `goal10`, and `$0.246/hr` at `256K` with `PEARL_DECODE_MINE=0`). By comparison, standalone `75 W` idle V3 earns **`$0.153/hr` gross (`$0.119/hr` net)**. The takeaway is simple: **if a human is staring at the screen waiting, inference mining does not pay a human hourly wage** (use **Path 1** — `PEARL_INFER_MINE=0` for `0%` wait penalty + live `mainnet` idle mining); **for unattended agents, batch jobs, or background workloads where no human is waiting**, long-context inference PoUW matches or beats idle `$/hr` at 23% lower energy/TF.

*All USD estimates below use the **30-day average Pearl (`PRL`) price of `$1.61/PRL`** (`$1.6094` mean across 701 hourly CoinMarketCap `id=41876` points, **`2026-11-23` → `2026-12-23`**, min `$1.30`, max `$2.48`, live spot `$1.48`), live Peryn `mainnet` (`105.09 E-MAC/s`, `2,076.21 PRL/block`, `194 s` block = `0.0087986 PRL/day` / `$0.4248/mo` per `T-MAC/s`; `$0.0819` per `1M TF`), and `$0.145/kWh` electricity. Both [`sparkDash`](patches/sparkdash-pearl/) and [`scripts/fetch_prl_price.py`](scripts/fetch_prl_price.py) refresh this 30-day average automatically.*

| Capability (4× NVIDIA DGX Spark, GB10 `sm_121a`, TP=4) | Verified Result & Concrete USD Value (`$1.61/PRL` 30d avg) | Network / Status |
|---|---|---|
| **Standalone Idle V3 (`75 W` TMA cap, 10-repeat)** | **`259.6 T-MAC/s`** (`519.2 TOP/s`) · **`1.821 TOP/s/W`** (`+12.6%` rate / `+14.1%` eff.) · **`$3.68/day` (`$110.28/mo` gross 24/7)** or **`+$64.06/mo` net @ 18h/day** | **Live `mainnet`** (Peryn pool, `99.9%` accepted) |
| **Duplex Inference PoUW (`100%` dense FP8 attn)** | **`236–1,005 TF`** / 64K–256K prompt (`~$0.019–$0.082` / 1k req) · **`345.8 TF`** / 92K (`~$0.028` / 1k) · **`44.1 TF/s`** sustained (**`$0.31/day` / `+$7.31/mo` net**) | **`testnet2`** (Plonky2 ZK-STARK verified; mainnet-equiv. USD proj.) |
| **Path 1 — Idle-Only Home Payoff (`mainnet` V3, 18h/day)** | **`+$10.90/mo`** (`low ≤62°C`) · **`+$43.88/mo`** (`med ≤70°C ★`) · **`+$64.06/mo`** (`high 75W TMA`) | **Live `mainnet` today** (`$1.61/PRL` 30d avg, `$0.145/kWh`) |
| **Path 2 — Hybrid Payoff (`500M tok/day` + 18h idle)** | **`+$14.32/mo`** (`low`) · **`+$47.30/mo`** (`med ★`) · **`+$67.47/mo`** (`high 75W TMA`, beats uncapped `+$66.14/mo`) | V3 live + V4 mainnet-equiv. proj. (`$1.61/PRL` 30d avg) |
| **Duplex Energy Survival vs. Standalone Idle** | **`0.447 J/TF` (`$0.354/PRL`)** duplex vs. `0.582 J/TF` (`$0.461/PRL`) idle (**23% cheaper/TF**) | 36-trial 2×2 factorial V4 FP8 crossover |
| **Daily AI Overhead (Unconfounded `[PEARL]`, `[AI]` OFF)** | **`-6.6%`** `×1` (`87.6→81.8`) · **`-1.4% to -3.2%`** `×2..×16` · **`+0.07 s`** `4K–8K` · **`+1.05–1.92 s`** `64K–256K` | Patched binary w/ `PEARL_ENABLE=0`: `0.0%` binary tax vs Stock Mia (10/10 bit-exact) |
| **Path 3 — Cluster & Ops Upgrades Over Stock Mia `v1.7`** | Mia `v1.7` (`v19`) · **`-24%` power** (`2190 MHz`) · **`2.13×`** SSD spill (`E8-3bit`) · Tailscale `LimitMEMLOCK` + Rust [`pearl-watchdog`](pearl-watchdog/) + [`sparkDash`](patches/sparkdash-pearl/) | **Same raw speed as Stock Mia `v1.7` when mining is OFF (`0.0%` tax); lower power & smaller NVMe spills** |
| **Batched TEE Fee Discount (`15B tok/mo`, 70% busy)** | **`-3.2% to -5.2%`** (`-$0.0124/M`, `-$185.29/mo` on `80/20` batch) · **`-1.3% to -2.4%`** (`95/5`) · **`-0.08% to -0.16%`** at `100%` busy (V4 alone) | [See bulk `15B/mo` batched-TEE breakdown ↓](#4-how-much-can-inference-providers-reduce-batched-tee-fees-using-pearl-mining) |

---

## Choose Your Rollout Path (3 Ways to Run This Cluster)

Pick the exact tradeoff that fits your desk cluster today — you can switch between all three paths with a single config toggle and zero code changes:

| Rollout Path | Config Toggles | AI Feel vs. Stock Mia `v1.7` | Monthly Net Yield (`$1.61/PRL` 30d avg, `$0.145/kWh`) | Best For |
|---|---|---|---|---|
| **Path 1 — Idle-Only Home Mining (`mainnet` V3 Today)** | `PEARL_ENABLE=1`<br>`PEARL_INFER_MINE=0`<br>`./pearl-ctl.sh profile med` | **`0.0%` inference overhead** (`+6 ms` wake-up TTFT from idle gaps) | **`+$10.90`** (`low`) · **`+$43.88`** (`med ★`) · **`+$64.06/mo`** (`high 75W`) *(live `mainnet`)* | Monetizing unused hours **today** with zero inference latency impact until V4 FP8 activates on mainnet |
| **Path 2 — Full Hybrid / Inference PoUW (`testnet2` V4 + `mainnet` V3)** | `PEARL_ENABLE=1`<br>`PEARL_INFER_MINE=1`<br>*(opt. `PEARL_DECODE_MINE=0`)* | **`-6.6%` `×1` (`87.6→81.8`), `-1.4% to -3.2%` `×2..×16`, `+0.07 s` `4K–8K`, `+1.05–1.92 s` `64K–256K`** | **`+$14.32`** (`low`) · **`+$47.30`** (`med ★`) · **`+$67.47/mo`** (`high 75W`) *(or `+$3.41/mo` infer-only, 78% margin)* | Running V4 FP8 PoUW today (`testnet2`, mainnet-ready) at **23% lower energy/TF** (`$0.35` vs `$0.46/PRL` survival) |
| **Path 3 — Pure AI Cluster Upgrade (No Inference Mining)** | `PEARL_INFER_MINE=0` *(opt. idle)* or `PEARL_ENABLE=0` *(zero mining)* | **`0.0%` mining tax** (10/10 bit-exact SHA-256) **+ `-24%` power, `2.13×` NVMe spill, Rust watchdog** | `$0/mo` *(or Path 1 idle yield if `PEARL_ENABLE=1`)* | Operators who want a cooler, safer Mia `v1.7` cluster with `2.13×` SSD spill, Rust `pearl-watchdog` & `sparkDash` |

1. **Path 1 — Mine Idly at Home Today (`mainnet` V3) Until FP8 Mainnet Activation:** Set `PEARL_INFER_MINE=0` and let your cluster automatically harvest live `mainnet` V3 shares between prompts — **`259.6 T-MAC/s` @ `75 W` cap (`1.821 TOP/s/W`, `99.9%` shares accepted, `$3.68/day` 24/7 rate)** with **`0.0%` AI inference overhead** (`+6 ms` wake-up TTFT). At realistic 18h/day unused home hours and the **30-day average PRL price (`$1.61/PRL`, `2026-11-23` → `2026-12-23`)**, that nets **`+$11/mo` (`+$10.90`, `low ≤62°C`) · `+$44/mo` (`+$43.88`, `med ≤70°C ★`) · `+$64/mo` (`+$64.06`, `high 75W`)** in live `mainnet` payouts today.
2. **Path 2 — Mine During Inference Today (`testnet2` V4 FP8, Mainnet-Ready):** Keep `PEARL_INFER_MINE=1` on top of Path 1 (Hybrid) or standalone (`./pearl-ctl.sh profile off`). Proves **`236–1,005 TF` per 64K–256K prompt (`~$0.019–$0.082` / 1,000 prompts)** and **`44.1 TF/s` sustained (`$0.31/day` / `+$7.31/mo` net, `78%` electricity margin)** at **23% lower energy/TF than standalone idle (`0.447` vs `0.582 J/TF`)** — surviving electricity costs down to **`$0.35/PRL`** vs **`$0.46/PRL`** for idle — at a measured cost vs Stock Mia `v1.7` of **`-6.6%` `×1` decode (`87.6 → 81.8 tok/s`), `-1.4% to -3.2%` `×2..×16` decode, `+0.07 s` at `4K–8K`, and `+1.05–1.92 s` at `64K–256K`**.
3. **Path 3 — Roll This Out *Without* Inference Mining (`PEARL_INFER_MINE=0` or `PEARL_ENABLE=0`):** Matches Stock Mia `v1.7` inference speed with zero binary tax (**`0.0%` overhead, 10/10 bit-exact SHA-256**) while adding **`-24%` lower cluster power** (uniform `2190 MHz`), **`2.13×` smaller NVMe session spills (`E8-3bit`)**, **Tailscale SSH `LimitMEMLOCK=infinity` auto-fix**, the **native zero-dependency Rust [`pearl-watchdog`](pearl-watchdog/)** (`2.0 GiB` OOM guard + closed-loop `°C` thermal protection), the **[`sparkDash`](patches/sparkdash-pearl/) dashboard**, and optional live `mainnet` idle gap-mining.

---

## Home Economics: Electricity, Yield & Why Duplex Survives Lower Prices

> **30-Day Average Price & Live Network Basis (`2026-12-23`):** Every USD estimate in this document uses the **30-day average Pearl (`PRL`) price of `$1.61/PRL`** (`$1.6094` mean across 701 hourly CoinMarketCap `id=41876` points from **`2026-11-23` → `2026-12-23`**, min `$1.30`, max `$2.48`, live spot `$1.48`), live Peryn `mainnet` (`105.09 E-MAC/s`, `2,076.21 PRL/block`, `194 s` block time = **`0.0087986 PRL/day per T-MAC/s`** = **`$0.01416/day`** = **`$0.4248/mo per T-MAC/s`**, or **`$0.0819` per `1M TF` / `1 ExaFLOP`**), and `$0.145/kWh` residential electricity. Both [`sparkDash`](patches/sparkdash-pearl/) and [`scripts/fetch_prl_price.py`](scripts/fetch_prl_price.py) refresh this 30-day average automatically so projections stay immune to single-hour spot volatility.
>
> **Network Status Note:** Standalone idle V3 INT7 figures reflect **live Pearl `mainnet`** payouts via Peryn. All **V4 FP8 inference PoUW** dollar figures below are **mainnet-equivalent projections** — `v4-fp8` currently submits proofs to **Pearl `testnet2`** until V4 activates on mainnet.

![PoUW Economics: Marginal Cost per PRL, Workload Scaling and 4x DGX Spark Hybrid Strategy](assets/daily-yield-economics-4x-spark.svg)

### 1. Monetizing Unused Home Hours — Idle-Only (`mainnet` Today) & Hybrid (V4 Ready)

You would **never** buy 4× DGX Sparks just to mine standalone PoW: a dedicated `24/7` rig (`267.9 T-MAC/s` at `339.3 W` wall power) grosses **`$113.81/mo`** (at `$1.61/PRL` 30d avg), pays `$35.42/mo` in power (`$0.50/PRL`), and eats **`$438/mo` in hardware depreciation** (`~$16K / 3 yr`) — a **`-$360/mo` net loss**.

When you **already own the cluster for local AI**, hardware capex is sunk and your GPUs typically sit idle ~18 hours a day. Monetizing those unused hours turns a sunk asset into clean monthly cash flow:

#### Path 1 — Idle-Only (`mainnet` V3 Today, 18h/day Unused Hours, `0.0%` AI Inference Overhead)

*Measured live Peryn V3 INT7 `mainnet` payouts @ **`$1.61/PRL` (30d avg, `2026-11-23` → `2026-12-23`)**, `105.09 E-MAC/s`, `$0.145/kWh`:*

| 4× Spark Idle-Only Profile (18h/day Unused) | Active Idle Rate (`24h Avg`) | Idle Power (`ΔW`) | Daily PRL | Monthly Gross (`$1.61` 30d avg) | Δ Elec (`$0.145/kWh`) | **Net Monthly** |
|---|---:|---:|---:|---:|---:|---:|
| **`low ≤62°C`** *(Quiet)* | `45.6 T-MAC/s` (`34.2` avg) | `96.6 W` (`+46.3 W`) | `0.301 PRL` | `$14.53/mo` | `-$3.63/mo` | **`+$10.90/mo`** (`75%`) |
| **`med ≤70°C ★`** *(Recommended)* | `190.1 T-MAC/s` (`142.6` avg) | `263.4 W` (`+213.1 W`) | `1.254 PRL` | `$60.57/mo` | `-$16.69/mo` | **`+$43.88/mo`** (`72%`) |
| **`high ≤78°C`** *(`75 W` TMA verified)* | **`259.6 T-MAC/s`** (`194.7` avg) | `277.7 W` (`+238.2 W`) | `1.713 PRL` | **`$82.71/mo`** | `-$18.65/mo` | **`+$64.06/mo`** (`77%`) |

*(Note: At 24/7 continuous duty, `75 W` TMA `259.6 T-MAC/s` grosses **`$3.68/day` / `$110.28/mo`**; 18h/day reflects realistic home idle availability, with `high` measured vs the `39.5 W` uniform `2190 MHz` quiet base in `goal10_modeB`.)*

#### Path 2 — Hybrid (`500M tok/day` Inference PoUW `10.3 T-MAC/s` avg + 18h `mainnet` V3 Idle)

*Inference PoUW = mainnet-equivalent projection (`testnet2` today); Idle V3 = live `mainnet`; all USD @ **`$1.61/PRL` (30d avg, `2026-11-23` → `2026-12-23`)**, `105.09 E-MAC/s`, `$0.145/kWh`:*

| 4× Spark Hybrid Profile (`500M tok/day` + 18h Idle) | Idle Power (`ΔW` vs quiet base) | 24h Avg Hashrate (Infer + Idle) | Daily PRL | Monthly Gross (`$1.61` 30d avg) | Δ Elec (`$0.145/kWh`) | **Net Monthly** |
|---|---:|---:|---:|---:|---:|---:|
| **`0%` Idle (Inference PoUW Only)** | `50.3 W` (`+0 W` idle, `0.447 J/TF` duplex) | `10.3 + 0.0` = **`10.3 T-MAC/s`** | `0.091 PRL` | `$4.38/mo` | `-$0.96/mo` | **`+$3.41/mo`** (`78%`) |
| **`low ≤62°C`** *(Quiet)* | `96.6 W` (`+46.3 W` × 18h) | `10.3 + 34.2` = **`44.5 T-MAC/s`** | `0.392 PRL` | `$18.90/mo` | `-$4.59/mo` | **`+$14.32/mo`** (`76%`) |
| **`med ≤70°C ★`** *(Recommended)* | `263.4 W` (`+213.1 W` × 18h) | `10.3 + 142.6` = **`152.9 T-MAC/s`** | `1.345 PRL` | `$64.95/mo` | `-$17.65/mo` | **`+$47.30/mo`** (`73%`) |
| **`high ≤78°C` (`75 W` TMA Verified) ★ Max Net** | **`277.7 W`** (`+238.2 W` × 18h) | `10.3 + 194.7` = **`205.0 T-MAC/s`** | `1.804 PRL` | **`$87.08/mo`** | `-$19.61/mo` | **`+$67.47/mo`** (`77%`) |
| **`100%` Uncapped (`267.9 T-MAC/s` ref)** | `339.3 W` (`+289.0 W` × 18h) | `10.3 + 200.9` = **`211.2 T-MAC/s`** | `1.858 PRL` | `$89.73/mo` | `-$23.59/mo` | **`+$66.14/mo`** (`74%`) |

> **Why `high ≤78°C` (`75 W` TMA) actually nets MORE than uncapped `100%`:** Because 3-stage SM121 TMA (`PEARL_TMA=1`) hits `259.6 T-MAC/s` at `277.7 W` instead of `267.9 T-MAC/s` at `339.3 W`, the `75 W` cap saves **`~62 W`** of wall power (`-$3.98/mo` Δ electricity) while retaining `97%` of uncapped hashrate — netting **`+$67.47/mo` (`77%` margin)** vs **`+$66.14/mo` (`74%` margin)** uncapped! Once Pearl V4 FP8 activates on mainnet (`~295 T-MAC/s` / `590 TF/s` cluster at 100% idle), idle yield rises an additional `~10%`.

### 2. Why Duplex PoUW Outlasts Standalone Idle as PRL Price Drops (`2×2` Crossover)

![2x2 Factorial Economic Crossover: Duplex vs Standalone Idle V4 FP8 PoUW](assets/economic-crossover-2x2.svg)

When `PRL` is well above electricity cost (`> $0.46/PRL`), idle gap-mining generates the bulk of monthly cash flow because it utilizes all 18 unused hours. **What happens as `PRL` falls or difficulty rises?** Which mode does a rational operator turn off first?

To measure this directly, [`scripts/bench_economic_crossover.py`](scripts/bench_economic_crossover.py) ran **36 fixed `45.0 s` trials (`N=3`/cell)** with **both duplex and standalone idle running Pearl V4 FP8**, integrating 2 Hz hardware GPU energy (`Wh`) across all 4 modes ([`benchmarks/e2e_economic_crossover_v02.json`](benchmarks/e2e_economic_crossover_v02.json)):

| Workload Regime (`N=3`, `45.0 s` window) | Mode | Busy Time | Energy (`Wh` ± std) | Avg Power | Total FP8 Mined (`dup` / `idle`) | **Marginal `J / TF`** | **Breakeven PRL (`$0.145/kWh`)** | **Switch-Off Order (PRL `∞ → $0`)** |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Low-Util Mixed** (`~26%` active, `c=1`, `60K→640`) | `pure_inference` | `11.9 s` | `1.015 ± 0.008` | `81.2 W` | `0.0 TF` | — | — | Baseline |
| | **`duplex_only`** | `14.0 s` | `1.043 ± 0.010` | `83.4 W` | **`225.1 TF`** (`225` / `0`) | **`0.447 J/TF`** ✓ | **`$0.354/PRL`** ✓ | **#2 — Survives longest** |
| | `standalone_idle_only` | `11.6 s` | `3.504 ± 0.189` | `280.3 W` | `15,387 TF` (`0` / `15,387`) | `0.582 J/TF` | `$0.461/PRL` | **#1 — Shuts off first** |
| | `both_duplex_and_idle` | `15.1 s` | `2.365 ± 0.260` | `189.2 W` | `7,338 TF` (`225` / `7,113`) | `0.662 J/TF` | `$0.524/PRL` | Dominated pre-`v0.3` RAM fix |
| **High-Util Prefill** (`~67%` active, `c=4`, `347K→128`) | `pure_inference` | `30.1 s` | `2.244 ± 0.004` | `179.5 W` | `0.0 TF` | — | — | Baseline |
| | `duplex_only` | `41.3 s` | `2.434 ± 0.017` | `194.7 W` | `1,294.2 TF` (`1,294` / `0`) | **`0.529 J/TF`** | **`$0.419/PRL`** | **Exact tie** (`512`-row chunks) |
| | **`standalone_idle_only`** | `29.9 s` | `3.460 ± 0.009` | `276.8 W` | **`8,290.3 TF`** (`0` / `8,290`) | **`0.528 J/TF`** | **`$0.418/PRL`** | **Exact tie** (`3.8×` more TF at high PRL) |
| **High-Util Mixed** (`~81%` active, `c=4` dec, `96K→2048`) | `pure_inference` | `36.6 s` | `1.790 ± 0.010` | `143.2 W` | `0.0 TF` | — | — | Baseline |
| | `duplex_only` *(pre-`v0.3`)* | `47.9 s` | `1.888 ± 0.097` | `139.0 W` | `361.2 TF` (`361` / `0`) | `0.982 J/TF` | `$0.777/PRL` | **#1 — Motivated `PEARL_DECODE_MAX_M=12`** |
| | **`standalone_idle_only`** | `36.5 s` | `2.423 ± 0.070` | `193.9 W` | **`4,383.4 TF`** (`0` / `4,383`) | **`0.520 J/TF`** ✓ | **`$0.412/PRL`** ✓ | **#2 — Survives longest** |

**What the crossover experiment proved:**
1. **Duplex PoUW genuinely undercuts standalone idle on energy (`c=1` mixed):** Because the GPUs are already awake executing your LLM prompt, `duplex_only` costs **`0.447 J/TF` (`$0.354/PRL`)** vs. **`0.582 J/TF` (`$0.461/PRL`)** for standalone idle — **23% cheaper per TFLOP**. As `PRL` drops below `$0.461`, you turn off idle gap-mining while duplex keeps earning profitably down to `$0.35/PRL`.
2. **Latency overhead matters under concurrency (`c=4`):** The `high_util_mixed` row exposed how `v0.2` batched decode mining stretched `c=4` busy time by `+11.3 s` (`0.982 J/TF`) — which directly drove our `v0.3.0` **`PEARL_DECODE_MAX_M=12`** fix (`-10.1 s` / `-22.6%` TTLT on `c=4` mixed).
3. **Two governing inequalities:** Duplex survives longer than standalone idle whenever $\text{J/TF}_{\text{duplex}} < \text{J/TF}_{\text{idle}} \approx 0.53\text{ J/TF}$, and `Both` beats `Standalone Idle Only` at high PRL whenever latency overhead stays below **`1.8 ms` per TFLOP mined** ($\text{TF}_{\text{duplex}} / \Delta t_{\text{busy}} > R_{\text{idle}} \approx 550\text{ TF/s}$).

### 3. Why `500M tok/day` on `DeepSeek-V4.1-Flash` Is the Floor, Not the Ceiling

`DeepSeek-V4.1-Flash-1214` is a sparse **MXFP4 MoE + CED (Context-Early-Exit Depth)** model that skips layers `L=20..39` during prefill and executes `52.6%` of its remaining FLOPs in 4-bit MXFP4. At the measured `0.447 J/TF` (`$0.0180` incremental electricity vs `$0.0819` gross per `1M TF`), inference PoUW earns **`78%` electricity margin** (`$0.35/PRL` marginal electricity cost) and scales on denser FP8 workloads *(all USD @ **`$1.61/PRL` 30-day avg, `2026-11-23` → `2026-12-23`**, `$0.145/kWh`, mainnet-equiv. projections)*:

| Inference-Only Workload (Zero Idle Mining, 4× DGX Spark) | Avg Hashrate | Monthly Gross (`$1.61` 30d avg) | Δ Power Cost (`0.447 J/TF`) | **Net Monthly** | **Power Cost / PRL** | Margin |
|---|---:|---:|---:|---:|---:|---:|
| **`500M tok/day` DeepSeek-V4.1-Flash** (`25%` active, **measured rate, mainnet-equiv. proj.**) | `10.3 T-MAC/s` | `$4.38/mo` | `-$0.96/mo` | **`+$3.41/mo`** | **`$0.35/PRL`** | **78.0%** |
| **`100%` Saturated Prefill DeepSeek-V4.1-Flash** (`44.1 TF/s` = `22.05 T-MAC/s`, **measured `goal10`**) | `22.05 T-MAC/s` | `$9.37/mo` (`$0.31/day`) | `-$2.06/mo` | **`+$7.31/mo`** | **`$0.35/PRL`** | **78.0%** |
| **`80%` Active DeepSeek-V4.1-Flash + Future FP4/Shared PoUW** (`~85%` FLOPs, proj.) | `56.0 T-MAC/s` | `$23.79/mo` | `-$5.23/mo` | **`+$18.56/mo`** | **`$0.35/PRL`** | **78.0%** |
| **`80%` Active Dense FP8 70B LLM** (same `v0.2+` kernels, proj.) | `106.0 T-MAC/s` | `$45.03/mo` | `-$9.89/mo` | **`+$35.14/mo`** | **`$0.35/PRL`** | **78.0%** |
| *Reference: Dedicated `24/7` Standalone Rig (`339.3 W` wall + `$438/mo` HW)* | *`267.9 T-MAC/s`* | *`$113.81/mo`* | *`-$35.42/mo`* | ***`-$360/mo`*** *(incl. HW)* | *`$0.50/PRL`* | *negative ROI* |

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

### 4. How Much Can Inference Providers Reduce Batched TEE Fees Using Pearl Mining?

> **Bulk Provider Takeaway (`15B tok/mo` = `500M tok/day`, 70% Busy / 30% Idle Fleet, `$1.6094/PRL` 30d avg, `105.09 E-MAC/s`, `$0.145/kWh`):**
> - **At `70%` busy / `30%` idle on an `80/20` (in/out) batched TEE fleet (`7.1` × 4-Spark nodes, `$3,600–$5,775/mo` batched TEE bill):** Pearl mining nets **`$185.29/mo`** (`$182` from 30% idle V3 + `$2.86` from 70% busy duplex V4) = **`-$0.0124 / 1M tokens`**, enabling a **`-3.2%` (Tinfoil) to `-5.2%` (Phala / Near AI)** customer fee discount off batched background TEE (`$0.240–$0.385/M`).
> - **At `70%` busy / `30%` idle on a `95/5` prefill-heavy batch fleet (`2.3` nodes, `$2,588–$4,820/mo` bill):** Pearl nets **`$62.37/mo`** (`$59` idle + `$3.39` duplex) = **`-$0.0042 / 1M tokens`**, or **`-1.3%` to `-2.4%`** off batched TEE.
> - **At `100%` busy (0% idle, pure V4 FP8 inference PoUW alone):** Only **`-$2.86` to `-$3.39/mo`** (`-$0.00024/M` net input = **`-0.08% to -0.16%`** off batched TEE input). On sparse `DeepSeek-V4.1-Flash` at today's `$1.61/PRL`, **95%–98% of the pass-through customer discount comes from mining the fleet's idle windows**, not per-token duplex PoUW.

Live keyless API prices pulled via [`scripts/fetch_tee_prices.py`](scripts/fetch_tee_prices.py) ([`benchmarks/tee_prices_live.json`](benchmarks/tee_prices_live.json), `2026-12-23`):

| Live TEE Provider (`DeepSeek-V4.1-Flash`) | Model / Endpoint | Sync In / Out (per 1M) | Sync 80/20 Blend | Batched Background (50% Est.)* | Batched 80/20 Blend |
|---|---|---:|---:|---:|---:|
| **Near AI** (OpenRouter) | `deepseek/deepseek-v4.1-flash-1017:tee` | `$0.300` / `$1.200` | `$0.480/M` | `$0.150` / `$0.600` | `$0.240/M` |
| **Phala** (RedPill GPU TEE) | `deepseek/deepseek-v4.1-flash-1214` | `$0.300` / `$1.200` | `$0.480/M` | `$0.150` / `$0.600` | `$0.240/M` |
| **Chutes** (OpenRouter) | `deepseek/deepseek-v4.1-flash-1214:tee` | `$0.550` / `$1.400` | `$0.720/M` | `$0.275` / `$0.700` | `$0.360/M` |
| **Tinfoil** (OpenRouter) | `deepseek/deepseek-v4.1-flash-1214:tee` | `$0.600` / `$1.450` | `$0.770/M` | `$0.300` / `$0.725` | `$0.385/M` |

*\*No major TEE host currently sells a dedicated `:tee:batch` SKU; the batched column applies the standard 50% async batch discount (verified live on OpenRouter's non-TEE Morph `:batch` SKU at `$0.035/$0.133` vs `$0.069/$0.265` sync).*

**Bulk `15B tok/mo` (`500M tok/day`) Pass-Through Discount by Fleet Utilization** *(grounded in measured 4× DGX Spark throughput: `11,885 tok/s` `C=8` prefill, `252 tok/s` `C=16` decode → `1,161 tok/s` blended `80/20`, `3,593 tok/s` blended `95/5`; `259.6 T-MAC/s` idle V3 @ `277.7 W`)*:

| Batch Mix & Fleet Utilization | Nodes (4× Spark) | `15B/mo` Batched TEE Bill | Net Pearl Rebate (Idle + Duplex) | Discount / 1M | **Batched TEE Fee Cut (Tinfoil → Phala)** |
|---|---:|---:|---:|---:|---:|
| **80/20 · 50% busy / 50% idle** | `10.0` | `$3,600–$5,775` | `-$428.54/mo` (`$426` + `$2.86`) | **`-$0.0286/M`** | **`-7.4% to -11.9%`** |
| **80/20 · 70% busy / 30% idle ★** | `7.1` | `$3,600–$5,775` | `-$185.29/mo` (`$182` + `$2.86`) | **`-$0.0124/M`** | **`-3.2% to -5.2%`** |
| **80/20 · 90% busy / 10% idle** | `5.5` | `$3,600–$5,775` | `-$50.16/mo` (`$47` + `$2.86`) | **`-$0.0033/M`** | **`-0.9% to -1.4%`** |
| **95/5 · 50% busy / 50% idle** | `3.2` | `$2,588–$4,820` | `-$141.01/mo` (`$138` + `$3.39`) | **`-$0.0094/M`** | **`-2.9% to -5.5%`** |
| **95/5 · 70% busy / 30% idle** | `2.3` | `$2,588–$4,820` | `-$62.37/mo` (`$59` + `$3.39`) | **`-$0.0042/M`** | **`-1.3% to -2.4%`** |
| **95/5 · 90% busy / 10% idle** | `1.8` | `$2,588–$4,820` | `-$18.68/mo` (`$15` + `$3.39`) | **`-$0.0012/M`** | **`-0.4% to -0.7%`** |
| **100% busy / 0% idle (V4 duplex only)** | `5.0 / 1.6` | `$2,588–$5,775` | `-$2.86 to -$3.39/mo` | `-$0.00019 to -$0.00023/M` | **`-0.05% to -0.13%`** |

```bash
# Refresh live TEE & batched-TEE prices + bulk 15B/mo pass-through discount table anytime:
python3 scripts/fetch_tee_prices.py --out benchmarks/tee_prices_live.json --markdown
```

### 5. When Does Inference Mining Make Sense? (Hashrate, Difficulty & Price Regime Map)

Because every Pearl V4 FP8 mining threshold scales linearly with the ratio **`PRL Price / Network Hashrate`** (and `Difficulty ≈ 0.645M × Hashrate(E-MAC/s)`), all five operating regimes form clean diagonal boundaries in log–log space (`Gross USD/1M TF = 5.351 × Price / Hashrate(E-MAC/s)`):

![When Pearl V4 FP8 Inference Mining Makes Sense: Price vs Network Hashrate and Difficulty](assets/inference-mining-viability.svg)

- **Below `$0.35/PRL` @ `105 E-MAC/s` (`> 478 E-MAC/s` @ `$1.61`):** Below duplex marginal power (`0.447 J/TF` at `$0.145/kWh`) — turn all mining OFF.
- **`$0.35–$0.46/PRL` @ `105 E-MAC/s` (`367–478 E-MAC/s` @ `$1.61`):** **Duplex-only survival zone** — standalone idle (`0.582 J/TF`) is unprofitable on electricity, while duplex inference PoUW stays cash-flow positive.
- **Today (`$1.61/PRL` 30d avg, `105.1 E-MAC/s`, `D = 67.8M`):** Profitable on marginal power (**`78%` electricity margin** — `$0.082` gross vs `$0.018` incremental electricity per `1M TF`) for **unattended batch jobs and overnight agents** (`$0.18/hr` of extra wait on 92K), but does not pay for an interactive human waiting at the screen — use **Path 1 (`PEARL_INFER_MINE=0`)** for live chat and let idle `mainnet` V3 capture 95%–98% of revenue.
- **`~$8.3–$8.8/PRL` @ `105 E-MAC/s` (`~20 E-MAC/s` @ `$1.61`, `~5.1×` today's `Price / Hashrate`):** Reaches **`1%` pure-duplex batched-TEE discount** (even at `100%` busy / `0%` idle) and **`$1.00/hr`** of extra wait time.
- **`~$20/PRL` (dense 70B FP8) / `~$88/PRL` (sparse `DeepSeek-V4.1-Flash`) @ `105 E-MAC/s`:** Reaches **`$10/hr`** of extra wait time (`~10%` pure-duplex batched-TEE discount at `100%` busy), making always-on inference mining attractive even on interactive workloads.

```bash
# Regenerate this chart from your latest benchmarks/prl_price_30d.json snapshot:
python3 scripts/gen_viability_chart.py
```

---

## How Mining Really Impacts Your Daily AI Experience

To judge this stack fairly, look at **both halves** of daily experience: **(A)** what Pearl mining actually costs while you work (measured with general `[AI]` boosts **OFF** so nothing masks the delta), and **(B)** what our general DeepSeek `[AI]` & cluster upgrades give back over Stock Mia even if mining is completely turned off.

### A. What Pearl Mining Costs During Inference

*Unconfounded `[PEARL]` delta vs Stock Mia `v1.7` (`[AI]` boosts matched/OFF). USD equivalents use **`$1.61/PRL` (30d avg, `2026-11-23` → `2026-12-23`)**, `105.09 E-MAC/s` (`$0.0819` per `1M TF`); V4 FP8 figures are mainnet-equivalent projections, V3 idle is live `mainnet`:*

| Daily Scenario | Technical / Hardware Delta (`v0.5.0` vs Stock Mia `v1.7` / `goal10`) | **User-Observable Impact** | Pearl Proved & USD Equiv. (`$1.61/PRL` 30d avg) | **Pay / Hr of Extra Wait** |
|---|---|---|---|---:|
| **Interactive Chat / Coding (`C=1` decode)** | `87.6 → 81.8 tok/s` (`-6.6%`, `+12 ms` TTFT on `v1.7` Prose); `+3.3%` `ms/step` on 92K code | `-5.8 tok/s` (`87.6 → 81.8 tok/s`, `+12 ms` TTFT); both stay ~10× above human reading speed (`~5–8 tok/s`) | `0.26 TF` / short reply · `345.8 TF` / 92K prompt (**`~$0.028` / 1k prompts**, `~$0.85/mo` @ 1k/day) | **`$0.182/hr`** *(92K prefill)* |
| **Multi-Agent Coding (`C=2` to `C=16`)** | `-1.4%` to `-3.2%` aggregate decode (`×4`: `168.3 → 165.9`, `×8`: `217.0 → 212.6`, `×16`: `260.3 → 252.0`); `~0.0%` on `c8_distinct_code` | `-0.5 to -1.2 tok/s` per stream (`46.0` vs `45.4` at `×4`, `29.5` vs `30.7` at `×8`) | `0.38–0.87 TF` / short wave · `44.1 TF/s` sustained on `C=8` prefill (**`$0.31/day` / `+$7.31/mo` net**) | **`$0.26/hr`** *(`C=8` prefill)* |
| **Short-to-Medium Context (`4K–32K` cold)** | `+67 ms` (`4K`), `+71 ms` (`8K`), `+0.25 s` (`16K`), `+0.36 s` (`32K`) | `+0.07 s` at `4K–8K`; `+0.25–0.36 s` at `16K–32K` | `10.9–127.2 TF` / prompt (`~$0.0009–$0.010` / 1k prompts) | **`$0.048–$0.105/hr`** |
| **Long Context Cold Read (`64K–256K` cold)** | `+1.05 s` (`64K`, `5.76 → 6.81 s`), `+1.26 s` (`128K`), `+1.92 s` (`256K`, `25.13 → 27.05 s`, `-7.1%`) | `+1.05 s` to `+1.92 s` added to a `6–25 s` cold read | **`236.4–1,005.3 TF`** (`1.005 PF` at 256K = **`~$0.019–$0.082` / 1k prompts**) | **`$0.066–$0.155/hr`** *(`$0.246/hr` w/ `DECODE_MINE=0`)* |
| **Waking From Idle `mainnet` V3 Mining (`Mode C`)** | `+1.1%` (`+6 ms`) TTFT on `C=8` coding, `0.0%` wall time | `+6 ms` wake-up TTFT while mining `~260–283 T-MAC/s` (`mainnet`) in idle gaps | **`4,948.9 TF` / 10 s gap (`~$0.41` / 1k gaps)** · **`+$64.06/mo` net** @ 18h/day (live `mainnet`) | **`$0.153/hr` gross** *(runs while idle)* |
| **Patched Binary w/ Mining Disabled (`PEARL_ENABLE=0`)** | `0.0%` binary overhead (`-0.3%` `ms/step`, 10/10 bit-exact SHA-256) | Same speed & output as Stock Mia without swapping binaries | `0 TF` (or Path 1 idle `mainnet` if `PEARL_INFER_MINE=0`) | — |

*Want even tighter `C=1` decode speed while keeping **99.8%** of your useful FP8 PoUW? Set `PEARL_DECODE_MINE=0` (keeps 100% of prefill mining while leaving decode CUDA graphs completely untouched).*

### B. What Our General DeepSeek `[AI]` & Cluster Upgrades Give Back Over Stock Mia (Mining OFF or ON)

Even if you turn Pearl inference mining completely off (**Path 3**), running this repo gives you six concrete daily wins over vanilla Stock Mia:

| General `[AI]` / Cluster Upgrade | Measured Impact Over Stock Mia | Daily Desk Benefit |
|---|---|---|
| **Uniform `2190 MHz` Clocks** | **`-24%` cluster power** (`-38 W` to `-57 W` across every workload) | Eliminates waste heat from hot silicon-lottery Sparks waiting at the TP=4 barrier — cooler, quieter desk cluster |
| **PearlQuant `E8-3bit + RHT` Cold NVMe Spill (`DSGB10_SPILL_E8=1`)** | **`2.13×` smaller SSD session files** (`53.6 → 25.1 MiB`, `328 ms` GPU reload) | Holds `2.1×` more long coding contexts on NVMe with faster reloads & full Mia `v1.7` `state_unspill` compatibility |
| **Wide-64 Batched Coding (`goal10` vs Mia `v1.5.2`)** | **`+21.8%` to `+22.5%` on `C=8` distinct coding vs Mia `v1.5.2`** (`237.9 → 289.9 / 291.4 tok/s`); now shipped upstream in Mia `v1.7` (`DSGB10_WIDE=64`) | Unlocks `15.7 → 28.9 rows/step` during parallel multi-agent coding waves (included in Mia `v1.7`, so not an additional delta over Stock Mia `v1.7`) |
| **Upstream Mia `v1.7` (`TP=4 lossless v19`)** | Full `v17–v19` lossless engine (`m16` MoE, `PF_AB_4K`, `WO_K0=1`, `DMR_RSB=4`, 6-slot Direct-MR) | Turnkey latest upstream prefill/MoE speedups, native `DSGB10_COPY_SAM=1`, `DSGB10_PF_SCRATCH=1`, and vision fixes |
| **Tailscale SSH `LimitMEMLOCK=infinity` Auto-Fix** | Eliminates silent RoCE/IB `memlock` registration failures over Tailscale SSH | Reliable remote cluster restarts without manual `ulimit -l` / systemd hacks |
| **Native Zero-Dependency Rust [`pearl-watchdog`](pearl-watchdog/)** | Replaces legacy Python watchdog; tiny footprint, memory-safe closed-loop `°C` control | Automatic `62 / 70 / 78°C` thermal ceilings, `2.0 GiB` unified-memory OOM guard, and zero-restart Stratum recovery |

### C. Turnkey Thermal & Acoustic Profiles (Native Rust [`pearl-watchdog`](pearl-watchdog/))

Because silicon lottery lets `spark-3`/`spark-4` boost ~200 MHz hotter than `spark-1`/`spark-2`, the cluster is protected at two layers: an **in-engine per-rank thermal guard** (`pearl/src/pearl_runtime.cpp`, throttling only warm ranks without stalling cooler Sparks) and our **native zero-dependency Rust [`pearl-watchdog`](pearl-watchdog/) daemon** (replacing the legacy Python watchdog for minimal overhead & memory safety), which auto-tunes live power `%` to hold your chosen `°C` ceiling ([`benchmarks/v03_idle_profile_sweep.json`](benchmarks/v03_idle_profile_sweep.json)):

| Profile (`./pearl-ctl.sh profile`) | **Thermal Target** | Auto Power Range | Crit Cutoff | Live V3 `mainnet` Rate | Typical Cluster Power | Net Monthly (`$1.61/PRL` 30d avg, 18h Idle / Hybrid) | Desk Experience & Recommendation |
|---|---:|---:|---:|---:|---:|---:|---|
| **`off`** | **Idle Off** | `0%` | `82°C` | `0.0 T-MAC/s` | `~40–50 W` | `$0.00` / `+$3.41/mo` | Inference PoUW only (`testnet2` if enabled); zero idle fan noise |
| **`low`** | **`≤ 62°C`** | `0–50%` | `74°C` | **`~45.6 T-MAC/s`** (`~91 TOP/s`) | `~97 W` | **`+$10.90`** / **`+$14.32/mo`** | Whisper-quiet desk clusters; minimal heat |
| **`med` *(Recommended)*** | **`≤ 70°C`** | **`0–85%`** | **`80°C`** | **`~190.1 T-MAC/s`** (`~380 TOP/s`) | **`~211–263 W`** | **`+$43.88`** / **`+$47.30/mo`** | **Best daily balance (`spark-3` dropped `-13°C` vs `v0.2`), auto-harvests cool headroom** |
| **`high`** *(`75 W` TMA)* | **`≤ 78°C`** | `0–100%` | `84°C` | **`259.6 T-MAC/s`** (`519 TOP/s`) | `~278 W` | **`+$64.06`** / **`+$67.47/mo`** | **Highest net profit** (beats uncapped `100%` by saving `~62 W`); **run with `pearl-watchdog.service`** |

---

## Two Engineering Tracks: Pearl Mining vs. DeepSeek AI Engine

We built and attributed **two completely separate categories of optimizations** across `v0.1.0 → v0.5.0` so you can see exactly what shrinks Pearl mining overhead vs. what speeds up DeepSeek inference even with mining turned off.

### 1. Pearl-Specific Optimizations (`[PEARL]` — Shrink Mining Tax & Maximize Hashrate/Watt)

- **3-Stage Blackwell `sm_121a` TMA 2D Loader (`PEARL_TMA=1`, [`v0.3.4`](docs/releases/v0.3.4.md)):** Strictly 3-stage `48 KB` SMEM (`SWIZZLE_64B`, `2` CTAs/SM, zero spills, dynamic `cuTensorMapEncodeTiled` resolution with zero `-lcuda` dependency). Across 10 steady-state `75 W` repeats, lifts live idle V3 hashrate **`+12.6%`** (`230.6 → 259.6 T-MAC/s`, **`$3.68/day` / `+$64.06/mo` net @ 18h**) and efficiency **`+14.1%`** (`1.595 → 1.821 TOP/s/W`), while trimming prefill mining overhead vs `PEARL_TMA=0` (`+8.4% → +7.1%` 64K TTFT, `-6.8% → -5.1%` `c8_prefill`).
- **Fused Zero-DRAM Fill + Merkle Kernels ([`v0.3.2`](docs/releases/v0.3.2.md), [`v0.2.0`](docs/releases/v0.2.0.md)):** `launch_v3_fill_i8_merkle`, `launch_fill_idle_a_merkle`, and `launch_prequant_row_fp8_merkle` compute PRNG/prequant and 1024-byte keyed BLAKE3 Merkle leaves directly in `16 KB` SMEM before DRAM write — cutting idle prep DRAM traffic **50%** (`+5.65%` V3 E2E) and speeding up `wq_a` by **`+38%`**.
- **4-Warp Parallel BLAKE3 Epilogue & 2-Stream Ping-Pong Idle Pipeline ([`v0.3.0`](docs/releases/v0.3.0.md), [`v0.3.2`](docs/releases/v0.3.2.md)):** Distributes V4 lottery hashing across all 4 warps, routes narrow `512`-row interleaved prefill chunks to `BM=64` (`2×` SM occupancy), and overlaps idle prep on `idle_prep_st` behind active Tensor Core GEMMs (`+10.6%` uncapped peak to `296.4 T-MAC/s`).
- **55% VRAM-Slim Non-Owning `InferLayer` ([`v0.2.0`](docs/releases/v0.2.0.md)):** Reuses Mia's existing L1 FP8 weight buffers (`2.30× → 1.03×` weight VRAM, `1.5 GiB` cap) instead of duplicating them — preserving the full **`10 GiB` KV session cache** while covering 100% of dense FP8 attention (`wq_a`, `wkv`, 4-slice `TOA wq_b` with 4-way `A` cache, and `wo_b` with fused `DO_SUM4` FP32 epilogue, now wired into Mia `v1.7`'s `grouped_pq` path as well).
- **Concurrency & Memory Guards (`PEARL_DECODE_MAX_M=12`, `PEARL_REGISTER_LATE_LAYERS=0`, [`v0.3.0`](docs/releases/v0.3.0.md)):** Capping CUDA-graph decode PoUW at `R ≤ 12` keeps `C=1` mined while letting saturated `c=4+` (`R ≥ 16`) batches fly on stock GEMV — slashing `c=4` (`4 × 20K → 512`) median TTLT by **`-10.1 s` (`-22.6%`, `44.47 s → 34.40 s`)** while still mining `358.5 TF` ([`benchmarks/v03_c4_mixed_check.json`](benchmarks/v03_c4_mixed_check.json)). Skipping CED-skipped `L=20..39` layers reclaims `~0.7–1.05 GiB` unified RAM/Spark with **zero** loss of prefill FLOPs.
- **Native Rust [`pearl-watchdog`](pearl-watchdog/), Per-Rank Thermal Guard & Uniform `2190 MHz` Clocks ([`v0.3.0`](docs/releases/v0.3.0.md)–[`v0.5.0`](docs/releases/v0.5.0.md)):** Native zero-dependency Rust daemon (replacing the legacy Python watchdog for minimal overhead & memory safety) holds `62 / 70 / 78°C` targets, adds a `2.0 GiB` unified-memory OOM guard + SSH ControlMaster pooling + zero-restart Stratum recovery, and locking all 4 Sparks uniformly to **`2190 MHz`** cuts cluster power **`-24%` (`-38 W` to `-57 W`)** across every workload by eliminating waste heat at the TP=4 barrier.

### 2. Overall DeepSeek AI Optimizations (`[AI]` — Useful Even With Mining OFF)

- **Upstream Mia `v1.7` (`TP=4 lossless v19` + `ds41-fast` v0.9.0 ports, [`v0.5.0`](docs/releases/v0.5.0.md)):** Full integration of Mia's latest lossless `v17–v19` TP=4 optimizations (`m16` small-M MoE, `PF_AB_4K` + `WO_K0=1` + `DMR_RSB=4`, ragged `AB`/`SWA`, compact64 W2, 6-slot Direct-MR prefill fix, native `DSGB10_COPY_SAM=1` / `DSGB10_COPY_SELF=1`, opt-in `DSGB10_PF_SCRATCH=1` saving `~1.37 GiB/rank`, `state_unspill()` page-for-snapshot exchange, and frontend/vision reliability fixes).
- **PearlQuant `E8-3bit + RHT` Cold SSD Session Spill (`DSGB10_SPILL_E8=1`, [`v0.4.1`](docs/releases/v0.4.1.md)):** Compresses spilled NVMe KV sessions **`2.13×`** smaller on disk (`53.6 → 25.1 MiB`, `328 ms` warm GPU reload, 100% backward-compatible with uncompressed `DSGB10K1` files and Mia `v1.7`'s `state_unspill` page-for-snapshot exchange; lossy `cos ≈ 0.986` on KV pages with bit-exact FP32 carries; kept OFF in cold `--disk-gib 0` benchmarks). *(Note: the `7.1×–8.1×` faster 128K–1M `E8` indexer is currently a standalone synthetic microbenchmark, not yet wired into live inference.)*
- **Deterministic TP=4 Cross-Session SAM (`v0.4.0`) & Native Upstream SAM (`v1.7`):** Pioneered zero-allocation Suffix Automaton drafting in [`v0.4.0`](docs/releases/v0.4.0.md); upstream Mia `v1.7` now ships native `DSGB10_COPY_SAM=1` + `DSGB10_COPY_SELF=1` built directly into `copy.h`.
- **Wide-64 + Batched Certified FP8 LM Head (`goal10` vs Mia `v1.5.2`):** Unlocks `15.7 → 28.9 rows/step` on `C=8` distinct coding, lifting verified 10-repeat throughput over Mia `v1.5.2` from **`237.9 → 289.9 tok/s` (`+21.8%`, mining OFF)** and **`291.4 tok/s` (`+22.5%`, mining ON)** — note that upstream Mia `v1.7` now ships `DSGB10_WIDE=64` itself, so this is not an extra speedup over Stock Mia `v1.7`. *(Production note: in Builds 5–6 below, Wide-64 was tested alongside unreleased `C=1` decode swarm flags — `GEMV_ROOFLINE=2`, `RING_TURBO=1`, `ATTN_WAVE=1`, `CERT=1` — which regressed `C=1` `ms/step` by `+3.0%` / `-2.9%` Norm tok/s. Those unreleased `C=1` decode flags are kept **OFF** in production `start.sh` pending per-flag ablation.)*
- **Tailscale SSH `LimitMEMLOCK=infinity` Auto-Fix & Turnkey Cluster Ops:** Automatically configures uncapped RDMA/RoCE memory locking over Tailscale SSH sessions so remote restarts never trip InfiniBand/verbs allocation failures.

---

## Verified Benchmarks & Methodology

### 1. Upstream Mia `v1.7` (`sparkDash`) Performance Tables — Stock Mia vs. Pearl `v0.5.0` (Mining ON)

> **`[AI]` Boost Control (100% Unconfounded Mining Test):** In both tables below, **all general `[AI]` boost features are MATCHED / OFF across both columns** — `DSGB10_SPILL_E8` is unused (`cached = 0` cold prompts / `--disk-gib 0`), unreleased `goal10` Wide-64 & `C=1` decode swarm flags are **OFF**, and both Stock Mia `v1.7` and Pearl `v0.5.0` run the exact same upstream Mia `v1.7` (`v19`) engine base and uniform `2190 MHz` clocks in the same session. No `[AI]` speedups mask Pearl mining cost.

Measured directly with [`sparkDash`](patches/sparkdash-pearl/)'s exact `DecodeBench.js` and `PrefillBench.js` collectors ([`scripts/bench_sparkdash_table.mjs`](scripts/bench_sparkdash_table.mjs)) on our **4× NVIDIA DGX Spark switchless 200GbE ring** (uniform `2190 MHz` clocks, `idle = 0%`, `OEA=off`, isolated `:8899`):

#### Decode (`Prose`, `temperature=1.0`, `thinking on`, 3-repeat medians — `[AI]` Boosts MATCHED / OFF)

| Concurrency | Stock Mia `v1.7` Agg (Per Stream / TTFT) | **Pearl `v0.5.0` Mining ON** Agg (Per Stream / TTFT) | Technical Δ (Agg / TTFT) | Useful FP8 (`testnet2`) | User-Observable Impact |
|---:|---:|---:|---:|---:|---|
| **`×1`** | `87.6 tok/s` (`87.6` / `126 ms`) | **`81.8 tok/s`** (`81.8` / `138 ms`) | `-6.6%` / `+12 ms` | `0.26 TF` | `-5.8 tok/s`, `+12 ms` TTFT (~10× reading speed) |
| **`×2`** | `121.1 tok/s` (`63.3` / `250 ms`) | **`118.4 tok/s`** (`61.7` / `259 ms`) | **`-2.3%`** / `+9 ms` | `0.38 TF` | `-1.6 tok/s/stream`, `+9 ms` TTFT |
| **`×4`** | `168.3 tok/s` (`45.4` / `512 ms`) | **`165.9 tok/s`** (`46.0` / `519 ms`) | **`-1.4%`** / `+7 ms` | `0.87 TF` | `+0.6 tok/s/stream` (`46.0` vs `45.4`), `+7 ms` TTFT |
| **`×8`** | `217.0 tok/s` (`30.7` / `1,117 ms`) | **`212.6 tok/s`** (`29.5` / `1,132 ms`) | **`-2.0%`** / `+15 ms` | `0.82 TF` | `-1.2 tok/s/stream`, `+15 ms` TTFT |
| **`×16`** | `260.3 tok/s` (`18.9` / `2,398 ms`) | **`252.0 tok/s`** (`18.4` / `2,541 ms`) | **`-3.2%`** / `+143 ms` | `0.32 TF` | `-0.5 tok/s/stream`, `+143 ms` TTFT |

#### Prefill (`4K` → `256K` Context, Cold `cached = 0` — `[AI]` Boosts MATCHED / OFF)

*USD equivalents show mainnet-equivalent value @ **`$1.61/PRL` (30d avg, `2026-11-23` → `2026-12-23`)**, `105.09 E-MAC/s` (`$0.0819` per `1M TF`):*

| Context | Stock Mia `v1.7` Prefill (TTFT / Tokens) | **Pearl `v0.5.0` Mining ON** Prefill (TTFT / Tokens) | Technical Δ (Rate / TTFT) | **Useful FP8 / Req (`testnet2` · Mainnet-Equiv. USD)** | User-Observable Impact | **Pay / Hr of Extra Wait** |
|---:|---:|---:|---:|---:|---|---:|
| **`4K`** | `11,421.2 tok/s` (`446 ms` / `4,113`) | **`9,534.4 tok/s`** (`513 ms` / `4,116`) | `-16.5%` / `+67 ms` | `10.9 TF` (`~$0.0009` / 1k req) | `+0.07 s` (`446 → 513 ms`) | `$0.048/hr` |
| **`8K`** | `12,491.1 tok/s` (`743 ms` / `8,209`) | **`11,208.8 tok/s`** (`814 ms` / `8,214`) | `-10.3%` / `+71 ms` | `20.9 TF` (`~$0.0017` / 1k req) | `+0.07 s` (`743 → 814 ms`) | `$0.087/hr` |
| **`16K`** | `12,749.6 tok/s` (`1.37 s` / `16,404`) | **`10,620.1 tok/s`** (`1.63 s` / `16,403`) | `-16.7%` / `+0.25 s` | `70.8 TF` (`~$0.0058` / 1k req) | `+0.25 s` (`1.37 → 1.63 s`) | `$0.082/hr` |
| **`32K`** | `12,927.8 tok/s` (`2.62 s` / `32,784`) | **`11,316.2 tok/s`** (`2.98 s` / `32,788`) | `-12.5%` / `+0.36 s` | `127.2 TF` (`~$0.010` / 1k req) | `+0.36 s` (`2.62 → 2.98 s`) | `$0.105/hr` |
| **`64K`** | `11,553.1 tok/s` (`5.76 s` / `65,558`) | **`9,737.0 tok/s`** (`6.81 s` / `65,552`) | `-15.7%` / `+1.05 s` | **`236.4 TF`** (`~$0.000019`/req · **`~$0.019` / 1k**) | `+1.05 s` (`5.76 → 6.81 s`) | `$0.066/hr` |
| **`128K`** | `10,819.7 tok/s` (`12.20 s` / `131,091`) | **`9,798.0 tok/s`** (`13.46 s` / `131,090`) | `-9.4%` / `+1.26 s` | **`473.4 TF`** (`~$0.000039`/req · **`~$0.039` / 1k**) | `+1.26 s` (`12.20 → 13.46 s`) | `$0.111/hr` |
| **`256K`** | `10,467.8 tok/s` (`25.13 s` / `262,165`) | **`9,722.5 tok/s`** (`27.05 s` / `262,164`) | **`-7.1%` / `+1.92 s`** | **`1,005.3 TF`** *(`1.005 PF` · **`~$0.082` / 1k**)* | `+1.92 s` (`25.13 → 27.05 s`) | **`$0.155/hr`** |

*Raw JSON traces: [`benchmarks/v050_sparkdash_mia_v17_off.json`](benchmarks/v050_sparkdash_mia_v17_off.json), [`benchmarks/v050_sparkdash_pearl_v050_prefill_on.json`](benchmarks/v050_sparkdash_pearl_v050_prefill_on.json), and [`benchmarks/v050_sparkdash_pearl_v050_on.json`](benchmarks/v050_sparkdash_pearl_v050_on.json). Note: Mia's README `×1 = 99.1 tok/s` was measured over a 200G RoCE switch at uncapped boost clocks; our cluster runs a switchless 200GbE ring locked uniformly to `2190 MHz` (`-24%` power), so both Stock Mia `v1.7` and Pearl `v0.5.0` above were measured back-to-back on the exact same cluster, clocks, and `sparkDash` runner. Live long-running benchmarks write atomic progress & ETA telemetry viewable anytime via `python3 scripts/bench_status.py --host spark-1 -w 5`.*

### 2. Controlled 10-Repeat 6-Build Attribution Suite (Frozen Prompts, Greedy `temp = 0`)

![Verified 10-Repeat 6-Build AI Overhead and Attribution](assets/release-progression.svg)
![Verified 10-Repeat Mining Output and Power Efficiency](assets/efficiency-progression.svg)

All attribution numbers below come from our strictly apples-to-apples **10-repeat 6-build suite** on isolated `:8899` (`--session-gib 0 --disk-gib 0`, greedy `temperature=0`, **1 warmup + 10 timed repeats**, verified `reused = 0` on all 300 audited requests) using the public frozen prompt pack [`benchmarks/frozen_prompts/mia_canonical_v1.json`](benchmarks/frozen_prompts/mia_canonical_v1.json) (`sha256=435493710f73abc8`, exact `92,732` prompt tokens).

- Full raw tables, min–max ranges, and traces: **[`benchmarks/goal10_6way_report.md`](benchmarks/goal10_6way_report.md)**
- Plain-English methodology guide (how speculative `drafts/step` can distort raw `tok/s`, why we normalize decode speed to Stock Mia's `ms/step`, and why earlier 1-shot runs understated overhead): **[`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)**

> **Clean Attribution Split (`[AI]` Boosts OFF vs. ON):**
> - **Builds 1–4 = General `[AI]` Boosts OFF** → isolates **pure, unconfounded `[PEARL]` mining overhead** (`Build 3 vs 1/4`), zero binary tax (`Build 4 vs 1`), and pure `[PEARL]` TMA kernel gains (`Build 3 vs 2`).
> - **Builds 5–6 = General `[AI]` Boosts ON** → measures general DeepSeek `[AI]` speedups (such as Wide-64 **`+21.8–22.5%`** on `c8_distinct_code` vs Mia `v1.5.2`; now upstream in Mia `v1.7`) completely separately from Pearl-specific optimizations.

### A. Mode A — 6-Build Attribution Matrix (`idle = 0%`, 10-Repeat Medians)

| Build (10-Repeat Medians) | `[PEARL]` Mining | General `[AI]` Boosts | 64K TTFT ms (ΔStock) | 64K `ms/step` (ΔStock) | Drafts/step | **Norm tok/s*** | `c8_prefill` ptok/s | `c8_distinct_code` tok/s | Useful FP8 (`testnet2` · `$1.61` 30d avg equiv.) |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `stock_mia`** | OFF | **OFF** | `7864.6` | `27.87` | `1.82` | **`101.19`** | `12,523` | `237.9` | `0 TF` |
| **2. `pearl_ctrl_tma0`** | ON (`TMA=0`) | **OFF** | `8526.0` (`+8.4%`) | `29.03` (`+4.2%`) | `2.00` ⚠ | **`97.15` (`-4.0%`)** | `11,675` (`-6.8%`) | `238.7` (`+0.3%`) | `345.8 TF` / `43.4 TF/s` |
| **3. `pearl_opt_only`** | ON (`TMA=1`) | **OFF** | `8425.3` (`+7.1%`) | `28.80` (`+3.3%`) | `1.98` ⚠ | **`97.92` (`-3.2%`)** | `11,885` (`-5.1%`) | `238.3` (`+0.2%`) | **`345.8 TF`** (`~$0.028`/1k) · **`44.1 TF/s`** (`$0.31/day`) |
| **4. `pearl_opt_off`** | OFF (`0 TF`) | **OFF** | `7940.8` (`+1.0%`) | `27.78` (`-0.3%`) | `1.82` | **`101.50` (`+0.3%`)** | `12,498` (`-0.2%`) | `237.9` (`-0.0%`) | `0 TF` (10/10 bit-exact SHA!) |
| **5. `pearl_plus_ai_turbo`** | ON (`TMA=1`) | **ON**† | `8470.8` (`+7.7%`) | `29.34` (`+5.3%`) | `1.89` ⚠ | **`96.12` (`-5.0%`)** | `11,988` (`-4.3%`) | **`291.4` (`+22.5%`)** | `345.8 TF` / `44.6 TF/s` |
| **6. `full_opt_mining_off`** | OFF (`0 TF`) | **ON**† | `7882.0` (`+0.2%`) | `28.71` (`+3.0%`) | `1.85` | **`98.24` (`-2.9%`)** | **`12,594` (`+0.6%`)** | **`289.9` (`+21.8%`)** | `0 TF` |

*\*`Norm tok/s` locks `drafts/step` to Stock Mia's `1.82` (`2.82 tok/step ÷ ms/step`) so speculative draft variance (`⚠`, `|Δdrafts/step| > 0.05`) never disguises real GPU latency. †Builds 5–6 turn ON the unreleased `[AI]` swarm bundle (kept OFF in prod `start.sh`): Wide-64 delivers `+21.8–22.5%` on `c8_distinct_code`, while bundled `C=1` decode flags added `+0.93 ms/step` (`-2.9%`) on `C=1` — pending per-flag ablation.*

**Key Pairwise Takeaways:**
- **Zero binary tax (`Build 4 vs 1`, `[AI]` OFF):** 64K `ms/step` `-0.3%`, `c8_code` `-0.0%`, bit-for-bit identical 64K SHA-256 across 10/10 repeats.
- **Pure `[PEARL]` kernel win (`Build 3 vs 2`, `[AI]` OFF):** `PEARL_TMA=1` cuts 64K TTFT `-1.2%`, `ms/step` `-0.8%`, boosts `c8_prefill` `+1.8%`, and lifts `75 W` idle V3 `+12.6%` (`+14.1%` TOP/s/W).
- **Unconfounded Pearl overhead (`Build 3 vs 4 / 1`, `[AI]` OFF):** `+6.1% / +7.1%` 64K TTFT, `+3.7% / +3.3%` `C=1` `ms/step`, `-4.9% / -5.1%` `c8_prefill`, `~0.0%` `c8_code`.
- **Pure `[AI]` speedup (`Build 6 vs 1`, Mining OFF):** **`+21.8%`** on `c8_distinct_code`, `+1.9%` on `c8_mixed`, `+0.6%` on `c8_prefill`.

### B. Mode B — Standalone Idle V3 (`75 W` Cap, 0 Inference Traffic, 10 Steady-State Repeats, `mainnet`)

*Pure `[PEARL]` standalone idle benchmark (`[AI]` boosts N/A — zero inference traffic). USD rate @ **`$1.61/PRL` (30d avg, `2026-11-23` → `2026-12-23`)**, `105.09 E-MAC/s`:*

| Target | Power Cap | Live V3 `T-MAC/s` (min–max) | Equivalent `TOP/s` | Cluster Power | Max Temp | **`TOP/s` per W** | **`TOP/s` per ΔW** | Live `mainnet` USD (`$1.61` 30d avg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stock_mia`** | N/A | `0.0` (no miner) | `0.0` | `~40 W` | `~50°C` | `0.000` | `0.000` | `$0.00` |
| **`pearl_ctrl_tma0`** (`PEARL_TMA=0`) | `75 W` | `230.6` (`217.1–235.3`) | `461.2` | `281.6 W` | `82.0°C` | `1.595` | `1.861` | `$3.27/day` (`$97.97/mo` 24/7) |
| **`pearl_opt_only`** (`PEARL_TMA=1`) | `75 W` | **`259.6` (`+12.6%`)** (`240.5–266.3`) | **`519.2`** | `277.7 W` | `83.0°C` | **`1.821` (`+14.1%`)** | **`2.114`** | **`$3.68/day` (`$110.28/mo` 24/7 · `+$64.06/mo` net @ 18h)** |

### C. Mode C — Live Between-Request Gap Mining (`75 W` Idle V3 in `10 s` Gaps vs Mode A `idle = 0%`, Build 5)

*Matched Build 5 comparison (**`[AI]` boosts ON** on both Mode A and Mode C rows so the delta isolates pure `75 W` gap-mining preemption). Each `4,948.9 TF` 10 s idle gap earns **`~$0.00041/gap` (`~$0.41` per 1,000 gaps)** live on `mainnet` @ **`$1.61/PRL` (30d avg)**:*

| Workload | Mode | TTFT ms (Δ vs Mode A) | Wall / TTLT | Decode / Agg tok/s | Gap Idle V3 (`mainnet`) | Gap Idle TF (`$1.61` 30d avg) | Useful FP8 (`testnet2`) | Cluster Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`c8_distinct_code`** | Mode A (`idle=0%`) | `552.5` | `14.06 s` | `291.38` | `0.0 T-MAC/s` | `0.0` | `0.3 TF` | `118.8 W` |
| ↳ | **Mode C (`75 W` gaps)** | **`558.7` (`+1.1%`)** | **`14.06 s` (`0.0%`)** | **`291.38`** | **`282.7 T-MAC/s`** | **`4,948.9 TF`** (`~$0.41`/1k gaps) | `0.3 TF` | `207.8 W` |
| **`c1_mixed_32k_512`** | Mode A (`idle=0%`) | `4246.4` | `9.40 s` | `54.48` | `0.0 T-MAC/s` | `0.0` | `171.0 TF` | `146.8 W` |
| ↳ | **Mode C (`75 W` gaps)** | **`3880.1` (`-8.6%`)*** | `8.26 s` | `61.98` | **`290.5 T-MAC/s`** | **`5,009.4 TF`** (`~$0.41`/1k gaps) | `171.0 TF` | `247.3 W` |
| **`64k_code_frozen`** | Mode A (`idle=0%`) | `8470.8` | `18.85 s` | `98.50` (`29.34 ms/step`) | `0.0 T-MAC/s` | `0.0` | `345.8 TF` | `149.6 W` |
| ↳ | **Mode C (`75 W` gaps)** | **`7733.0` (`-8.7%`)*** | `17.10 s` | `109.45` (`26.88 ms/step`) | **`294.6 T-MAC/s`** | `0–5,234 TF` | `345.7 TF` | `132.7 W` |

*\*Why did `64k_code_frozen` and `c1_mixed_32k_512` run `-8.7%` faster in Mode C on the exact same `dsgb10_rank` process? Verified via in-engine `cudaEventElapsedTime` (`layers 0-19` `8365 → 7614 ms`, `1`-row decode `20.09 → 18.19 ms`, identical `1,740` FP8 mining calls): on DGX Spark's GB10 unified SoC, running `75 W` idle GEMM bursts (`peak 331.9 W`) during `10 s` gaps warms the SoC / LPDDR5X DVFS state compared to cold low-power `C=1` inference (`~150 W`).*

### D. Consensus Verification & Blackwell GB10 (`sm_121a`) Kernel Performance

- **End-to-End Plonky2/Starky ZK-STARK Proof Receipt (V3 & V4):** Verified bit-exact against Pearl's Rust `zk-pow` crate via `./test_pearl_v4_e2e --zk` (`PlainProofV4 base64 len=232804`, including all 8 CUDA-graph decode shapes `M=4, 8, 12, 16` on `wq_b` and `wo_b` and `PEARL_TMA=1`).
- **Live Network Submissions:**
  - **Peryn Mainnet Pool (V3 INT7):** **`1,027 / 1,028` (`99.9%`)** accepted shares live across 4× DGX Sparks with zero restarts and `< 2 ms` inference preemption.
  - **Pearl `testnet2` (V4 FP8):** Connected live via `getMiningInfo` / `submitBlock` (`cert_version=4`; currently runs solo full-block difficulty `~308,003 TF`/block, or ~1.9 h at `44.1 TF/s` continuous prefill, until V4 pool share targets launch).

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

- **Inference mining overhead is real, not zero:** On `sparkDash` (`v1.7`), `×1` Prose decode drops `-6.6%` (`87.6 → 81.8 tok/s`), `×2..×16` drops `-1.4% to -3.2%`, `4K–8K` prefill adds `+0.07 s`, and `64K–256K` prefill adds `+1.05–1.92 s`. On `goal10`, cold 92K prefill adds `+6.1–7.1%` and `C=1` decode adds `+3.3%` per step. Set `PEARL_INFER_MINE=0` for `0%` inference penalty (**Path 1**, keeping live `mainnet` idle V3 gap-mining on), or set `PEARL_DECODE_MINE=0` to avoid decode-step overhead while keeping `99.8%` of prefill FP8 PoUW.
- **Greedy bit-determinism:** With `PEARL_ENABLE=0` (or `PEARL_INFER_MINE=0`), output SHA-256 matches Stock Mia 10/10 times. With `PEARL_INFER_MINE=1`, FP8 tile accumulation order can occasionally flip a near-tie greedy token (equivalent quality, different SHA-256).
- **Unreleased `[AI]` `C=1` decode flags:** Wide-64 (`+21.8–22.5%` on `C=8` coding vs Mia `v1.5.2`, now shipped upstream in Mia `v1.7`) is verified, while the unreleased `C=1` decode swarm flags bundled in Builds 5–6 (`GEMV_ROOFLINE=2` / `RING_TURBO=1` / `ATTN_WAVE=1` / `CERT=1`) caused a `+3.0%` (`-2.9%` norm tok/s) `C=1` regression and remain **OFF** in production `start.sh` pending individual ablation.
- **Sustained `75 W` idle thermals:** Unthrottled `75 W` idle V3 draws `~278–282 W` across 4 Sparks and reaches `82–83°C` under continuous load; run the native Rust [`pearl-watchdog`](pearl-watchdog/) (`med ≤70°C` or `high ≤78°C`) to hold safe temperatures automatically.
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
| [`pearl-watchdog/`](pearl-watchdog/) | **Native zero-dependency Rust daemon** (replacing legacy [`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py)): closed-loop `°C` thermal controller (`low / med / high`), `2.0 GiB` unified-memory OOM guard, SSH ControlMaster pooling, and non-invasive Stratum gateway self-healing. |
| [`scripts/peryn-gateway.py`](scripts/peryn-gateway.py) | Zero-dependency Stratum → Pearl JSON-RPC 2.0 gateway (UDS + TCP bridge) with regional failover, 15m auto-failback, 4 s reconnect share buffer, and persistent share counts. |
| [`scripts/fetch_prl_price.py`](scripts/fetch_prl_price.py) | Automated CoinMarketCap (`id=41876`) 30-day average `PRL` price fetcher used to refresh release notes and economics tables without single-hour spot noise. |
| [`scripts/patch_ds41f.py`](scripts/patch_ds41f.py) | Out-of-tree idempotent patcher for Mia's `v1.7` (`v19` lossless) `ds41f` engine registering VRAM-slim FP8 layers (`wq_a`, `wkv`, `TOA wq_b`, `wo_b` including `grouped_pq`, zero-VRAM decode aliases) before `m.spec_graphs()`. |
| [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) | Sanitized, one-command `sparkDash` Pearl mining UI & API patch bundle ([`apply.sh`](patches/sparkdash-pearl/apply.sh)). |
| [`pearl/tests/test_pearl_v4_e2e.cu`](pearl/tests/test_pearl_v4_e2e.cu) | End-to-end CUDA + Rust `zk-pow` consensus suite (GPU Merkle, V4 idle & inference proofs, full `--zk` Plonky2 ZK-STARK, fused prequant-Merkle bit-exactness, and live CUDA-graph decode verification). |

---

## Bundled `sparkDash` Pearl Mining Dashboard Patch

This repository includes a turnkey, sanitized patch for [`sparkDash`](https://github.com/sparkDash) under [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) that adds a full **Pearl PoUW Mining** tab and overview card:

- Live idle power-cap slider (`0%..100%`) synced directly to `pearl-ctl.sh` and the native Rust [`pearl-watchdog`](pearl-watchdog/)
- Separate **Testnet FP8 (Inference PoUW)** vs **Mainnet INT7 (Idle PoUW)** hashrate charts & 5m / 60m / 1d / 30d net-profit projections
- Auto-refreshed **30-day average CoinMarketCap `PRL` price** feed (alongside live spot) + configurable electricity rate (`$/kWh`)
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

### 1. Configure (Pick Path 1, 2, or 3)
```bash
cp scripts/pearl.conf.example scripts/pearl.conf
# Edit scripts/pearl.conf with your Pearl Taproot address (prl1p...), LAN head IP,
# PEARL_IDLE_POWER_PCT, and rollout toggles:
#   Path 1 (Idle-Only mainnet today): PEARL_ENABLE=1  PEARL_INFER_MINE=0
#   Path 2 (Full Hybrid V4 + V3):     PEARL_ENABLE=1  PEARL_INFER_MINE=1
#   Path 3 (Pure AI upgrade only):    PEARL_ENABLE=0  (or PEARL_INFER_MINE=0)
```

### 2. Build (ARMv9 Native Rust Proof Bridge + Rust Watchdog + Patched `dsgb10_rank`)
```bash
# Build native-tuned Rust proof bridge & zero-dependency Rust thermal watchdog
(cd pearl-proof-bridge && RUSTFLAGS="-C target-cpu=native" cargo build --release)
(cd pearl-watchdog && cargo build --release)

# Patch an out-of-tree copy of ds41f-engine and build dsgb10_rank + test_pearl_v4_e2e
./scripts/build-ds41f-pearl.sh
```

### 3. Verify Unit & Consensus Tests
```bash
# Native Rust watchdog unit tests
(cd pearl-watchdog && cargo test)

# Gateway & utility unit tests (failover, persistence, JSON-RPC, price refresh)
python3 -m unittest discover -s scripts -p "test_*.py" -v

# GPU CUDA kernels + CUDA-graph decode + bit-exact Rust zk-pow consensus verification
./ds41f-engine/engine/build/pearl/test_pearl_v4_e2e
# Include full Plonky2/Starky ZK-STARK proving + verification
./ds41f-engine/engine/build/pearl/test_pearl_v4_e2e --zk
```

### 4. Run & Live-Control
```bash
# Start cluster + native Rust thermal watchdog via systemd
systemctl --user restart pearl-gateway-mainnet.service ds41f-1214.service
./pearl-watchdog/target/release/pearl-watchdog --install-systemd

# Switch turnkey thermal-aware idle profiles live (no restart!)
./pearl-ctl.sh profile med   # RECOMMENDED: ≤70°C (~211–263 W, +$43.88/mo idle / +$47.30/mo hybrid @ $1.61 30d avg)
./pearl-ctl.sh profile low   # Whisper-quiet: ≤62°C (~97 W, +$10.90/mo idle / +$14.32/mo hybrid)
./pearl-ctl.sh profile high  # Max net yield: ≤78°C (~278 W TMA, +$64.06/mo idle / +$67.47/mo hybrid)
./pearl-ctl.sh profile off   # 0% idle (inference PoUW only if PEARL_INFER_MINE=1)
./pearl-ctl.sh pct 35        # Or set any exact 0..100% value live
./pearl-ctl.sh watchdog      # Live 4-Spark thermal & self-healing telemetry
./pearl-ctl.sh status        # Live cluster stats
```

### 5. Reproduce Benchmarks & Refresh Live 30d PRL Pricing
```bash
# Refresh live 30-day average CoinMarketCap PRL price & Peryn economics snapshot
python3 scripts/fetch_prl_price.py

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

## Release History (`v0.1.0` → `v0.9.1`)

Full shareable release notes with charts and traces live in the **[Release Hub (`docs/releases/README.md`)](docs/releases/README.md)** and **[`CHANGELOG.md`](CHANGELOG.md)**:

- **[`v0.9.1`](docs/releases/v0.9.1.md)** — **Prominent Headline Benchmarks & Wait-Pay Tables (`README.md`, `benchmarks/README.md`):** Adds top-of-repo prefill/decode overhead, plain-English user perception, and `$/hr` revenue-per-hour-of-wait tables (excluding unmined `c8_distinct_code`), mechanically audited in `verify_repo_figures.py`.
- **[`v0.9.0`](docs/releases/v0.9.0.md)** — **Upstream Pearl `miner-optimizations` SM121 Port (`289.59 T-MAC/s` 75W V3 Idle `+11.6%`, `663 TF/s` 4× V4) + `ds41-fast` Tier A Synergy (`patches/ds41-fast-tier-a.patch`, 3/3 greedy SHA parity, cuts Pearl-ON prefill overhead in half: `92K +4.48%`, `4K–128K -2.9% to -4.0%`, `256K +0.03%`, `c8_prefill +5.65%` / `-8.5%` medTTFT) & `sparkDash` Cost Compare Auto-Best-TEE + Live Pearl Mining Revenue.**
- **[`v0.8.0`](docs/releases/v0.8.0.md)** — **Upstream Pearl `simplify-miner` SM121 Silicon Port:** Quad-lane cooperative BLAKE3 (`prmt.b32` + `LEA.HI` + `LOP3`, `-19% to -26%` decode prep), packed `f32x2` NoisyQuant + `max.bf16x2`/`redux.sync` prequant (**`92K` TTFT `+7.7%` `-24.5%` wait vs `v0.7.0`**, **`c8_prefill +6.2%`**, **`c8_mixed +3.5%`**, **`×4 -1.2%` / `×8 -1.9%`**), and 384-thread persistent `setmaxnreg` V3/V4 idle kernels (**`98.68 T-MAC/s` V3 GEMM `+12.3%`**, **`198.5 TF/s` V4 GEMM `+9.7%`**, Plonky2 ZK PASS).
- **[`v0.7.0`](docs/releases/v0.7.0.md)** — **Single-Binary `sm_121a` Prefill/Decode Alpha, Live `sparkDash` Toggle & Cluster Memory Rescue:** Fused `TOA wq_b` `cat4 split4` (`180 → 130` layers, `-252 µs`), streaming `.cs` epilogue, `DSGB10_L2PF` decode L2 redirect (**`92K` `ms/step` `+0.71%`**, `128K` prefill wait cut in half to `-5.5%`, `256K -4.3%`, `×4/×8/×16` `-1.6% / -1.9% / +0.0%`, `c8_prefill +6.6%` @ `45.3 TF/s`), live zero-restart `sparkDash` Inference Mining ON/OFF button, 4-rank Rust `pearl-watchdog` telemetry (`25/25` tests), `spark-1` RAM rescue (`10.00 GiB/rank` KV), two-tier `B-prep`, and `kCmdMineIdle` ring barrier.
- **[`v0.6.0`](docs/releases/v0.6.0.md)** — **Blackwell `sm_121a` Pure-`[PEARL]` Silicon Pass & Tested Figure Verification:** Fused `[wq_a; wkv]` `cat2 split2` (`-25.9%`), `BM=64` TMA + coalesced `STG.E.128` epilogue, `K=5120` roofline A-prep/Merkle, PDL Multi-CTA split-K decode prep (`-18% to -31%`), lock-free 4-slot RCU dispatch + zero-interference `B-prep`, `0 B` spills across all V3/V4 kernels (**`-29% to -46%` cold prefill wait**, **`+2.24%` `92K` `ms/step`**), and repo-wide figure verification (`526/526` checks, `67/67` Python tests, `9/9` `sparkDash` tests).
- **[`v0.5.1`](docs/releases/v0.5.1.md)** — **Native Zero-Dependency Rust [`pearl-watchdog`](pearl-watchdog/)**, automated **30-day average `PRL` pricing** (`fetch_prl_price.py` + `sparkDash` UI), live `DeepSeek-V4.1-Flash` **batched-TEE `15B tok/mo` discount model** (`fetch_tee_prices.py`), and `$/hr` wait-pay + Mia `v1.7` attribution cleanup.

- **[`v0.5.0`](docs/releases/v0.5.0.md)** — **Upstream Mia `v1.7` (`TP=4 lossless v19` + `ds41-fast` v0.9.0) Integration**, `grouped_pq` V4 FP8 mining hook, PR #21 `state_unspill` E8 compatibility, CPU-15 pin contention fix (`9×` faster graph capture), exact `sparkDash` A/B tables, self-reporting benchmark progress, and 10-repeat 6-build honesty sweep.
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

## Acknowledgments & Speedup Attribution

This project stands on the open code, kernels, papers, and benchmark tooling published by the Pearl and DGX Spark communities. Every optimization and architectural lesson we adopt or evaluate is tracked in machine-readable form in **[`docs/acknowledgements.json`](docs/acknowledgements.json)** (source repo, branch/commit/file reference, local implementation files, and adoption status).

### Upstream Projects & Contributors

- **Pearl Research Labs** ([`pearl-research-labs/pearl`](https://github.com/pearl-research-labs/pearl)) — Official `zk-pow` & `pearl-blake3` consensus crates, plus SM120/SM121 GPU & runtime techniques from `simplify-miner`, `fp8-scheme`, and `miner-optimizations` (`#597`, `#598`): quad-lane & duo-lane cooperative BLAKE3 (`prmt.b32`, `LEA.HI`, `LOP3`), rolled 7-round BLAKE3, packed `f32x2` NoisyQuant, pair-interleaved `F_self` N-permutation + branchless 4-way SWAR strip, algebraic 32×32 Gram-factor B-side peel (`noisy_quant_b`), 1-step Newton reciprocal + magic-bias `f32x2` PreQuant, `dp4a`/`bf16x2` noise-line generation, adaptive Cert-V4 A-tree leaf sizes (`128/256/512/1024 B`), in-CTA aligned subtree Merkle reduction + self-resetting last-CTA closer, persistent `setmaxnreg` warp-specialized GEMM (`fence.proxy.async.shared::cta`, stride-17 `sExt`, `128×256` 2-BLAKE3-warp tile, peel-on-AB-ring, subtiled TMA-store epilogue), decoupled B-side staging / stream-ordered publish, and hardened `HitSignal` + GPU atomic reset.
- **MiaAI-Lab** ([`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)) — The 4× DGX Spark serving engine (`v1.5.2` → `v1.7`), `grouped_pq`, paced decode L2 prefetch (`l2pf.cu`, which in turn credits [`bertholomus/TensorFold`](https://github.com/bertholomus/TensorFold) and [`sudoingX/dgx-spark-deepseek-v41`](https://github.com/sudoingX/dgx-spark-deepseek-v41)), and the `sparkDash` dashboard & canonical benchmark suite.
- **`ds41-fast` (`@knapcio`)** ([`knapcio/ds41-fast`](https://github.com/knapcio/ds41-fast)) — Independent custom C++/CUDA `sm_121a` DeepSeek-V4.1-Flash engine (`v0.9.0` integrated upstream via Mia `v1.7`, and `v0.17.0` Tier A zero-repack optimizations ported cleanly in `v0.9.0` via [`patches/ds41-fast-tier-a.patch`](patches/ds41-fast-tier-a.patch)). We also acknowledge the community lineage credited by `ds41-fast`: **Christopher Owen (`@christopherowen`)** ([`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking), [`spark-ds41f`](https://github.com/christopherowen/spark-ds41f)) for switchless RoCE ring transport and formal memory-ordering insights, and **`@nickharris808`** ([`certhead`](https://github.com/nickharris808/certhead)) for `0-ULP` certified LM-head screening.
- **Andy Shu (`@blaesus`)** ([`blaesus/dsgb10`](https://github.com/blaesus/dsgb10)) & **Patrick Moorhead (`@Picom-code`)** ([`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)) — Pioneered standalone C++/CUDA 4× DGX Spark RoCE serving, multi-user concurrency, 1M context, wide-step batching, and exact batch invariance behind `MiaAI-Lab`'s engine.
- **DeepSeek AI** ([`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [`DeepSelect`](https://github.com/deepseek-ai/DeepSelect)) — Open model weights (MIT), architecture (CED MoE, CSA2, mHC, Engram, DSpark), and algorithmic foundations.
- **NVIDIA** ([DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/)) — Blackwell `GB10` (`sm_121a`) platform, CUDA 13.5 toolchain, TMA, and `kind::mxf8f6f4` block-scaled MMA.
- **Peryn Pool & Community Auditors** — Live mainnet/testnet pool stats, CoinMarketCap 30-day average `PRL` pricing feed, and reader audit feedback that directly sharpened our economic math and automated figure verification.

### Speedup Attribution Summary

| Optimization / Lesson | Tag | Upstream Source | Local Implementation | Status |
| :--- | :---: | :--- | :--- | :---: |
| 2×-rate SM121 MXFP8 MMA + Tensor Core BF16 peel | `[PEARL]` | `pearl-research-labs/pearl` (`zk-pow`) + NVIDIA `sm_121a` | `pearl/src/pearl_{gemm_sm121,ops,v3_sm121}.cu` | Shipped (`v0.1.0`) |
| Lossless TP=4 baseline (`v1.7`), `grouped_pq`, `sparkDash` bench | `[AI]` | `MiaAI-Lab` + `knapcio/ds41-fast` (`v0.9.0`) + `blaesus`/`Picom-code` | `scripts/patch_ds41f.py`, `patches/sparkdash-pearl/` | Shipped (`v0.5.0`) |
| Paced decode L2 prefetch redirected onto Pearl `B'`/`B_peel` | `[PEARL]` | `MiaAI-Lab` (`l2pf.cu`, crediting `TensorFold` & `sudoingX`) | `pearl/src/pearl_runtime.cpp`, `scripts/patch_ds41f.py` | Shipped (`v0.7.0`) |
| Quad-lane BLAKE3, packed `f32x2` NoisyQuant, `redux.sync` PreQuant, 384T WS V3/V4 idle | `[PEARL]` | `pearl-research-labs/pearl` (`simplify-miner`, `fp8-scheme`) | `pearl/include/pearl_blake3.cuh`, `pearl/src/pearl_{ops,gemm_sm121,v3_sm121}.cu` | Shipped (`v0.8.0`) |
| `fence.proxy.async` WAR fix, stride-17 `sExt`/`sJp`, `128×256` V4 WS, peel-on-AB-ring + TMA-store `sD` | `[PEARL]` | `pearl-research-labs/pearl` (`miner-optimizations@14db064a`) | `pearl/include/pearl_tma.cuh`, `pearl/src/pearl_{gemm_sm121,v3_sm121}.cu` | Shipped (`v0.9.0`) |
| Pair-interleaved SWAR NoisyQuant, Gram-factor B-peel, magic-bias PreQuant, adaptive `128–512 B` leaves, Duo BLAKE3, single-launch Merkle | `[PEARL]` | `pearl-research-labs/pearl` (`miner-optimizations@14db064a`) | `pearl/include/{pearl_blake3,pearl_nq_ptx}.cuh`, `pearl/src/pearl_ops.cu` | Shipped (`v0.9.0`) |
| Decoupled B-side staging (`commit_staged_b`), pinned key ring, hardened `HitSignal` + GPU atomic reset | `[PEARL]` | `pearl-research-labs/pearl` (`miner-optimizations` PR `#597`) | `pearl/include/pearl_{v4,runtime}.h`, `pearl/src/pearl_runtime.cpp` | Shipped (`v0.9.0`) |
| Tier A zero-repack switchless ring4, Pearl CPU affinity isolation, contiguous `attn_p64`, `GROUP_M=8` swizzle & decode-boundary B-commit | `[AI]` | `knapcio/ds41-fast` (`v0.17.0`, crediting `christopherowen`, `certhead`) | `patches/ds41-fast-tier-a.patch`, `scripts/build-ds41f-pearl.sh` | Shipped (`v0.9.0`) |

*(Full machine-readable metadata, exact file references, and rejected-experiment records live in [`docs/acknowledgements.json`](docs/acknowledgements.json).)*

---

## License

- Released under the [MIT License](LICENSE).
- Model weights: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT).
