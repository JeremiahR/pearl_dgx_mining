# `pearl_dgx_mining` — Release Pages & Benchmark Archive

Shareable, standalone release pages for every milestone of **`pearl_dgx_mining`** on **4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** serving **`DeepSeek-V4.1-Flash-1214`** (TP=4 switchless 200GbE RoCE ring) fused with **Pearl V3 INT7 & V4 FP8 Proof-of-Useful-Work (PoUW)**.

Every release page includes a **Plain-English Guide**, committed benchmark JSONs, and visual comparisons against Stock Mia and Mining-OFF baselines (see [`docs/RELEASE_CHECKLIST.md`](../RELEASE_CHECKLIST.md)).

> **Ground-Truth Audit Banner — Read [`Gemini's Honest Look at Pearl Overhead`](../GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md) & [`10-Repeat 6-Build Report`](../../benchmarks/goal10_6way_report.md):**
> Historical `v0.1.0`–`v0.3.5` release pages below preserve their original point-in-time 1-shot / live-repo snapshots (marked `†`). Our subsequent **10-repeat, zero-cache, frozen-prompt 6-build audit** (`300` requests, `reused = 0`) established the verified ground truth:
> - **True unconfounded `[PEARL]` overhead (`Build 3` vs `Build 4` / `Stock Mia`):** `+6.1% / +7.1%` 64K TTFT, `+3.3%` `C=1` `ms/step` (`-3.2%` `Norm tok/s`), `-5.1%` `c8_prefill` (`44.1 TF/s`), `~0.0%` `c8_distinct_code`, and **`0.0%` Binary OFF** (10/10 bit-exact SHA).
> - **Verified 10-repeat `75 W` Standalone Idle V3 (`mainnet`):** `PEARL_TMA=1` **`259.6 T-MAC/s`** (`+12.6%` vs `TMA=0`'s `230.6`) and **`1.821 TOP/s/W`** (`+14.1%` vs `1.595`).
> - **Network split:** V3 INT7 idle earns **live `mainnet`** shares; V4 FP8 inference PoUW runs on **`testnet2`** until mainnet activation.

![Verified 10-Repeat 6-Build AI Overhead and Attribution](../../assets/release-progression.svg)
![Verified 10-Repeat Mining Output and Power Efficiency](../../assets/efficiency-progression.svg)

---

## Release Progression (`v0.1.0` → `v0.9.2`)

| Release | Scope | Headline Milestone | Historical / Verified AI Metric | Useful FP8 (`testnet2`) | Live Idle (`mainnet`) / Power | Dedicated Page |
|---|:---:|---|---:|---:|---:|---|
| **[`v0.9.2`](v0.9.2.md)** | `[PEARL]+[AI]+[OPS]` | **Wave A+B Zero-Materialization Prefill (`-39–40%` `K=5120` Prep), Bug A/B/C Fixes (`cat4` `+14–33%`), Comm-Shadow Pre-Stage, Mia `v1.9.1` Rebase & Prefill-Only Default (`PEARL_DECODE_MINE=0`)** | `92K TTFT: +3.45%` (`6.97s`, `-1.09s`), `92K TTLT: +1.47%` (`$0.39/hr`), `C=8 mix: +0.27%`, `1.53B-in / 9.5M-out: +0.18%` (`+3.0m`) | **`311.1 TF`** @ 92K (`97.9%` kept, `0 ms` output tax) | **`702.3 TF/s`** 4× V4 (`+5.9%`) · **`289.59 T-MAC/s`** 75W V3 | [Read `v0.9.2` →](v0.9.2.md) |
| **[`v0.9.1`](v0.9.1.md)** | `[DOCS]+[AUDIT]` | **Prominent Top-of-Repo & `benchmarks/README.md` Tables vs. Fastest Non-Mining Codebase (`best(ds41-fast OFF, Mia v1.7 OFF)`), User Perception & `$/hr` of Wait (Excludes Unmined `c8_distinct_code`)** | `4K–128K: -3.5% to -5.4%` (`$0.21–$0.38/hr`), `256K: +0.0%` (free), `92K dec: +4.3%` (`$0.0004/hr`) | Same engine as `v0.9.0` | **`289.59 T-MAC/s`** (`$0.17/hr` gross idle) | [Read `v0.9.1` →](v0.9.1.md) |
| **[`v0.9.0`](v0.9.0.md)** | `[PEARL]+[AI]+[OPS]` | **Upstream Pearl `miner-optimizations` SM121 Port (`289.6 T-MAC/s` 75W Idle) + `ds41-fast` Tier A Synergy (Cuts Prefill Overhead in Half) & `sparkDash` Cost Compare TEE + Mining Revenue** | `92K TTFT: +4.48%` (`-59%` wait vs Pure-Pearl), `4K–128K: -2.9% to -4.0%`, `256K: +0.03%`, `c8_pf: +5.65%` (`-8.5%` medTTFT), `c8_code: -0.14%` | **`977.7 TF`** @ 256K (`45.35 TF/s` `C=8` pf) | **`289.59 T-MAC/s`** 75W V3 (`+11.6%`, `2.00 TOP/s/W`) · **`663 TF/s`** 4× V4 | [Read `v0.9.0` →](v0.9.0.md) |
| **[`v0.8.0`](v0.8.0.md)** | `[PEARL]` | **Upstream Pearl `simplify-miner` SM121 Silicon Port: Quad-Lane BLAKE3 (`-19% to -26%` Decode Prep), Packed `f32x2` NoisyQuant, `redux.sync` Prequant & Persistent WS V3/V4 Idle** | `92K TTFT: +7.7%` (`-24.5%` wait vs `v0.7.0`), `c8_pf: +6.2%`, `c8_mix: +3.5%`, `×4: -1.2%`, `×8: -1.9%` | **`1,052.3 TF`** @ 256K (`689.8 TF` `c8_mix`) | **`98.68 T-MAC/s`** V3 GEMM (`+12.3%`) · **`634 TF/s`** 4× V4 E2E | [Read `v0.8.0` →](v0.8.0.md) |
| **[`v0.7.0`](v0.7.0.md)** | `[PEARL]+[OPS]` | **Single-Binary `sm_121a` Prefill/Decode Alpha (`TOA wq_b` `cat4`, `.cs` Epilogue, `DSGB10_L2PF` Redirect), Live `sparkDash` Toggle, 4-Rank Watchdog & `spark-1` RAM Rescue** | `92K ms/step: +0.71%`, `128K: -5.5%` (`-50%` wait vs `v0.6.0`), `256K: -4.3%`, `×8: -1.9%`, `×16: +0.0%` | **`991.2 TF`** @ 256K (`45.3 TF/s` `C=8` pf) | **`0 B` spills** (`73.5 T-MAC/s` V3 E2E, `10.0 GiB/rank` KV unlocked) | [Read `v0.7.0` →](v0.7.0.md) |
| **[`v0.6.0`](v0.6.0.md)** | `[PEARL]+[AUDIT]` | **Blackwell `sm_121a` Pure-Pearl Silicon Pass (Fused `[wq_a;wkv]`, `STG.E.128`, PDL Split-K Decode, `0 B` Spills, Zero-Spike `B-prep`) + `526/526` Tested Figure Audit** | `64K: -10.2%` (`+0.61 s`, `-42%` wait), `256K: -5.3%` (`+1.36 s`), `92K ms/step: +2.24%` | **`991.2 TF`** @ 256K (`251.7 TF` @ 64K) | **`0 B` spills** (`89.7 T-MAC/s` V3 GEMM, `78%` margin verified) | [Read `v0.6.0` →](v0.6.0.md) |
| **[`v0.5.1`](v0.5.1.md)** | `[OPS]+[ECON]` | **Native Rust `pearl-watchdog` (`0` Crates), 30d Avg `PRL` Price Pipeline (`sparkDash` + Scripts), Live Batched-TEE `15B/mo` Discount Model & Attribution Cleanup** | Same engine as `v0.5.0` | Same as `v0.5.0` (`$0.082/1M TF` @ `$1.61` 30d avg) | **`259.6 T-MAC/s`** (`-3.2% to -5.2%` batched TEE @ 70% busy) | [Read `v0.5.1` →](v0.5.1.md) |
| **[`v0.5.0`](v0.5.0.md)** | `[AI]+[PEARL]` | **Upstream Mia `v1.7` (`TP=4 Lossless v19`), Exact `sparkDash` A/B Tables, CPU-15 Pin Fix (`+12–15%` Decode Recovery) & Self-Reporting Benchmarks** | `×4: 165.9` (`-1.4%`), `×8: 212.6` (`-2.0%`), `256K: 9,723` (`-7.1%`) | **`1,005.3 TF`** @ 256K (`236.4 TF` @ 64K) | **`259.6 T-MAC/s`** (`1.821 TOP/s/W`) | [Read `v0.5.0` →](v0.5.0.md) |
| **[`v0.4.1`](v0.4.1.md)** | `[AI]` | **PearlQuant `E8-3bit + RHT` Live Cold SSD Spill (`2.13×` Smaller, Lossy KV) + Standalone Synthetic Indexer Microbench** | Warm `15.4K` reload `328 ms` | — (`[AI]` only) | **`2.13×`** smaller 16K SSD spill | [Read `v0.4.1` →](v0.4.1.md) |
| **[`v0.4.0`](v0.4.0.md)** | `[AI]` | **Deterministic TP=4 Cross-Session SAM Drafter (`0.44 µs`, `0` Heap Allocs) + `C=1` Micro-Profiler** | `152.2 ctok/s` (`C=4` 1-shot repeat)† | — (`[AI]` only) | Hardware-checked `Cmd::sam_hash` | [Read `v0.4.0` →](v0.4.0.md) |
| **[`v0.3.5`](v0.3.5.md)** | `[PEARL]` | **Opt-In Shared FP8 Expert `[w1;w3]` PoUW (`+25.3%` Useful FP8 at `+5.0%` TTFT / `+4.2%` `c=8` pf cost) + Native `mxf4` Study** | `+5.0%` 64K TTFT (`+4.2%` `c=8` pf)† | **`386.7 TF`** (`43.9 TF/s`) | `0.243 TF/s/W` (1-shot, `2190 MHz`)† | [Read `v0.3.5` →](v0.3.5.md) |
| **[`v0.3.4`](v0.3.4.md)** | `[PEARL]` | **Production 3-Stage TMA 2D (Verified 10-rep `+12.6%` V3 Idle `259.6 T-MAC/s`, `1.821 TOP/s/W` `+14.1%`) + KPI Suite** | `-1.2%` TTFT vs `TMA=0` (`+7.1%` vs Stock) | `345.8 TF` (`44.1 TF/s`) | **`259.6 T-MAC/s`** (`1.821 TOP/s/W`) | [Read `v0.3.4` →](v0.3.4.md) |
| **[`v0.3.3`](v0.3.3.md)** | `[PEARL]` | **Uniform `2190 MHz` (`-24%` Power) · 3 GB10 `sm_121a` Experimental Tracks (`208.6 TF/s` 1-GPU TMA GEMM, $E_8$ KV, SAM)** | `122.5 tok/s` (1-shot draft-luck)† | `307.4 TF`† | **`118–179 W` (`-24%`)** | [Read `v0.3.3` →](v0.3.3.md) |
| **[`v0.3.2`](v0.3.2.md)** | `[PEARL]` | **Fused Zero-DRAM Idle Kernels (`+5.65%` V3 E2E) · `2.0 GiB` OOM Guard + SSH ControlMaster Watchdog · Zero-Drop Stratum** | — | `307.4 TF`† | `242.7 T-MAC/s` @ `74 W` (1-shot)† | [Read `v0.3.2` →](v0.3.2.md) |
| **[`v0.3.1`](v0.3.1.md)** | `[PEARL]` | **Closed-Loop `°C` Thermal-Target Profiles (`62 / 70 / 78°C`) & `sparkDash` Live Projected Earnings UI** | — | `311.9 TF`† | Deadband-locked `≤ 70°C` (`med ★`) | [Read `v0.3.1` →](v0.3.1.md) |
| **[`v0.3.0`](v0.3.0.md)** | `[PEARL]` | **+10.6% 2-Stream Ping-Pong Idle (`296.4 T-MAC/s` Uncapped Peak) · `-10.1 s` `c=4` Fix · Per-Rank Thermal Watchdog** | `121.1 tok/s` (1-shot draft-luck)† | `311.9 TF`† | `296.4 T-MAC/s` peak (`69.5°C` `med`) | [Read `v0.3.0` →](v0.3.0.md) |
| **[`v0.2.1`](v0.2.1.md)** | `[PEARL]` | **36-Trial 2×2 Factorial Economic Crossover & Empirical Switch-Off Frontier (`0.447` vs `0.582 J/TF` Pre-TMA)** | `N=3` `Wh` study | `312.0 TF`† | Duplex beats Idle by `23%` energy @ `c=1` | [Read `v0.2.1` →](v0.2.1.md) |
| **[`v0.2.0`](v0.2.0.md)** | `[PEARL]` | **10.25× More Useful FP8 PoUW (`312 TF`) · 100% Dense Attention · CUDA-Graph Decode Mining · `sparkDash` Patch** | `116–128 tok/s` (1-shot)† | **`312.0 TF`** (`10.25×`) | `38.8 TF/s` @ `+17.7 W` (1-shot)† | [Read `v0.2.0` →](v0.2.0.md) |
| **[`v0.1.0`](v0.1.0.md)** | `[PEARL]` | **Initial Public Release: Custom Blackwell GB10 `sm_121a` Pearl V3/V4 Kernels, TC Peel (`30–97×` Kernel) & 100-Layer PoUW** | `118+ tok/s` (`9.9%` cov, 1-shot)† | `30.4 TF`† | `~320 T-MAC/s` / `~590 TF/s` (slice ceil) | [Read `v0.1.0` →](v0.1.0.md) |

*`†` Legacy 1-shot / live-repo snapshot — superseded for inference overhead and sustained idle comparisons by the 10-repeat frozen-prompt audit in [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](../GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md) and [`benchmarks/goal10_6way_report.md`](../../benchmarks/goal10_6way_report.md).*

---

## Quick Navigation
- **Honest Overhead Guide (plain English):** [`../GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](../GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)
- **Verified 10-Repeat 6-Build Report:** [`../../benchmarks/goal10_6way_report.md`](../../benchmarks/goal10_6way_report.md)
- Full repository overview & quickstart: [../../README.md](../../README.md)
- Chronological changelog: [../../CHANGELOG.md](../../CHANGELOG.md)
- Raw committed benchmark JSONs: [../../benchmarks/](../../benchmarks/)
- Experimental GB10 `sm_121a` tracks: [../../experiments/](../../experiments/)
