# `pearl_dgx_mining` — Release Pages & Benchmark Archive

Shareable, standalone release pages for every milestone of **`pearl_dgx_mining`** on **4× NVIDIA DGX Spark (`GB10`, `sm_121a`)** serving **`DeepSeek-V4.1-Flash-1214`** (TP=4 switchless 200GbE RoCE ring) fused with **Pearl V3 INT7 & V4 FP8 Proof-of-Useful-Work (PoUW)**.

Every release page includes a **Plain-English Guide**, committed benchmark JSONs, and visual comparisons against Stock Mia and Mining-OFF baselines (see [`docs/RELEASE_CHECKLIST.md`](../RELEASE_CHECKLIST.md)).

![AI Speed and End-to-End Mining Overhead](../../assets/release-progression.svg)
![Mining Output, Power Savings and Hashrate per Watt](../../assets/efficiency-progression.svg)

---

## Release Progression (`v0.1.0` → `v0.4.1` Staged)

| Release | Headline Breakthrough | 64K Code / Coding | Useful FP8 / 64K | Live Cluster Idle / Power | Dedicated Page |
|---|---|---:|---:|---:|---|
| **[`v0.4.1`](v0.4.1.md)** *(Staged)* | **PearlQuant `E8-3bit + RHT` Live Cold Session Store (`2.13×` Smaller on Disk, Seamless GPU Unspill) & `8×` Faster 512K Indexer (`+7–9%` Higher Recall Than `MXFP4`!)** | Warm `15.4K` reload `328 ms` | `386.7 TF` | **`2.13×`** smaller 16K SSD spill | [Read `v0.4.1` →](v0.4.1.md) |
| **[`v0.4.0`](v0.4.0.md)** *(Staged)* | **Deterministic TP=4 Cross-Session SAM Drafter (`0.44 µs`, `0` Heap Allocs, `+6.1%` Live `C=4` Coding, `+57.6%` Repeat Hit) + `C=1` Micro-Profiler** | **`152.2 ctok/s`** (`C=4`, `+6.1%`) | `386.7 TF` | Hardware-checked `Cmd::sam_hash` | [Read `v0.4.0` →](v0.4.0.md) |
| **[`v0.3.5`](v0.3.5.md)** *(Staged)* | **Shared FP8 Expert `[w1;w3]` PoUW (`+25.3%` Useful FP8, `0.243 TF/s/W` Record!) + Native `mxf4` Empirical Study** | **`17.8s`** `c=1` · **`153.0s`** `c=8` | **`386.7 TF`** (`43.9 TF/s`) | **`0.243 TF/s/W`** (`+48%` vs `v0.2`!) | [Read `v0.3.5` →](v0.3.5.md) |
| **[`v0.3.4`](v0.3.4.md)** *(Staged)* | **Production 3-Stage TMA 2D (`+18.7%` Live V3 Idle `274.7 T-MAC/s`, `1.829 TOP/s/W` Record, `+14%` V4 E2E `631 TF/s`) + KPI Regression Suite** | **`-49 ms`** 64K TTFT · `9,808` ptok/s | `308.6 TF` (`36.5 TF/s`) | **`274.7 T-MAC/s`** (`1.829 TOP/s/W`!) | [Read `v0.3.4` →](v0.3.4.md) |
| **[`v0.3.3`](v0.3.3.md)** *(Published)* | **Uniform `2190 MHz` (`-24%` Power) · `122.5 tok/s` Record · Bit-Exact 3-Stage TMA 2D (`+11.5%`, `208.6 TF/s`) · PearlQuant $E_8$ KV & Empirical `C=1` Roadmap** | **`122.5 tok/s`** (`15.88 s`) | `307.4 TF` | **`118–179 W` (`-24%`)** · `208.6 TF/s` TMA | [Read `v0.3.3` →](v0.3.3.md) |
| **[`v0.3.2`](v0.3.2.md)** | **Fused Zero-DRAM Idle Kernels (`+5.65%` V3 E2E) · `2.0 GiB` OOM Guard + SSH ControlMaster Watchdog · Zero-Drop Stratum Buffering** | `122.5 tok/s` | `307.4 TF` | **`255.5 T-MAC/s`** quiet (`242.7` @ `74 W`) | [Read `v0.3.2` →](v0.3.2.md) |
| **[`v0.3.1`](v0.3.1.md)** | **Closed-Loop `°C` Thermal-Target Profiles (`62 / 70 / 78°C`) & `sparkDash` Live Projected Earnings UI** | `121.1 tok/s` | `311.9 TF` | Deadband-locked `≤ 70°C` (`med ★`) | [Read `v0.3.1` →](v0.3.1.md) |
| **[`v0.3.0`](v0.3.0.md)** | **+10.6% 2-Stream Ping-Pong Idle (`296.4 T-MAC/s`) · `121.1 tok/s` 64K Decode · `-10.1 s` `c=4` Fix · Per-Rank Thermal Watchdog** | `121.1 tok/s` (`16.05 s`) | `311.9 TF` | **`296.4 T-MAC/s`** (`69.5°C` `med`) | [Read `v0.3.0` →](v0.3.0.md) |
| **[`v0.2.1`](v0.2.1.md)** | **36-Trial 2×2 Factorial Economic Crossover & Empirical Switch-Off Frontier (`0.447` vs `0.582 J/TF`)** | `116–128 tok/s` | `312.0 TF` | Duplex beats Idle by `23%` energy @ `c=1` | [Read `v0.2.1` →](v0.2.1.md) |
| **[`v0.2.0`](v0.2.0.md)** | **10.25× More Useful FP8 PoUW (`312 TF`) · 100% Dense Attention · CUDA-Graph Decode Mining · Saturation/Power A/B · `sparkDash` Patch** | `116–128 tok/s` | **`312.0 TF`** (`10.25×`) | `38.8 TF/s` @ `+17.7 W` (`2.19 TF/s/ΔW`) | [Read `v0.2.0` →](v0.2.0.md) |
| **[`v0.1.0`](v0.1.0.md)** | **Initial Public Release: Custom Blackwell GB10 `sm_121a` Pearl V3/V4 Kernels, Tensor Core Peel (`30–97×`) & Zero-Sync 100-Layer PoUW** | `118+ tok/s` | `30.4 TF` | `~320 T-MAC/s` V3 / `~590 TF/s` V4 peak | [Read `v0.1.0` →](v0.1.0.md) |

---

## Quick Navigation
- Full repository overview & quickstart: [../../README.md](../../README.md)
- Chronological changelog: [../../CHANGELOG.md](../../CHANGELOG.md)
- Raw committed benchmark JSONs: [../../benchmarks/](../../benchmarks/)
- Experimental GB10 `sm_121a` tracks: [../../experiments/](../../experiments/)
