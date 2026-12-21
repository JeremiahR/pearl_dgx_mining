# Changelog

All notable changes to **`pearl_dgx_mining`** are documented in this file.

---

## [0.2.1] — 2026-12-22

### Added — 2×2 Factorial Economic Crossover Benchmark & Empirical Switch-Off Study
- **36-Trial Equal-Window 2×2 Crossover Experiment ([`scripts/bench_economic_crossover.py`](scripts/bench_economic_crossover.py), [`benchmarks/e2e_economic_crossover_v02.json`](benchmarks/e2e_economic_crossover_v02.json)):**
  - Replays identical cold-prefill workloads across equal `45.0 s` windows (`N=3` runs/cell) under all 4 modes (`pure_inference`, `duplex_only`, `standalone_idle_only`, `both_duplex_and_idle`) with **both duplex and standalone idle running Pearl V4 FP8 (`cert_version=4`)** and 2 Hz hardware-integrated NVML electricity (`Wh`/`kJ`) across all 4 DGX Sparks (`spark-1..4`).
  - Establishes the **exact rational operator switch-off order** as PRL revenue declines (`$0.145/kWh`):
    - **Low-util mixed (`~26%` active, `c=1`):** **Duplex beats standalone idle on energy (`0.447` vs `0.582 J/TF`, breakeven `$0.349` vs `$0.455/PRL`)** — rational operators switch off standalone idle *first* and keep duplex running.
    - **High-util prefill (`~67%` active, `c=4`):** **Dead heat (`0.529` vs `0.528 J/TF`, `$0.414` vs `$0.413/PRL`)** due to `512`-row interleaved prefill chunks dilating busy time (`30.1 s → 41.3 s`).
    - **High-util mixed (`~81%` active, `c=4` batched decode):** **Standalone idle wins (`0.520` vs `0.982 J/TF`, `$0.407` vs `$0.768/PRL`)** — rational operators switch off batched duplex decode *first*.
  - Formalizes the two empirical laws governing PoUW competitiveness (`J/TF_duplex < 0.53 J/TF` and `TF_duplex / Δt_busy > 550 TF/s` = `< 1.8 ms/TF` opportunity-cost ceiling) and documents two concrete `v0.3` engineering fixes uncovered by the test (`both` idle-contention during `2.3 GiB` swap / `testnet2` block prep, and `c=4` batched decode `R=16` latency dilation).
- **New Manuscript SVG Chart:** [`assets/economic-crossover-2x2.svg`](assets/economic-crossover-2x2.svg).
- **Improved Launcher Override Support (`start.sh`):** Added `PEARL_CONF` and `PEARL_SKIP_SETUP=1` environment variables for clean, reproducible multi-config benchmarking without modifying `scripts/pearl.conf`.
- **Empirical Idle Power-Cap Recommendation:** Documented `off` / `low` (`20%`) / `med` (`45–50%`, recommended sweet spot) / `high` (`100%`) profiles based on measured 4-Spark thermal & efficiency telemetry.

---

## [0.2.0] — 2026-12-22

### Added
- **10.25× More Useful FP8 PoUW (`30.44 TF → 312.04 TF` on 64K+ prompts):** Expanded prefill coverage from `9.9%` to **`100%` of dense FP8 attention** (`3.723 GFLOPs/prefill-token`: `wq_a`, `wkv`, 4-slice `TOA wq_b` with 4-way shared `A` reuse, and all `wo_b` sites with fused `sum4` FP32 epilogue).
- **55% VRAM-Slim `InferLayer` (`2.30× → 1.03×` weight VRAM):** Non-owning L1 FP8 pointers + shared `prep_st` scratch + `1.5 GiB` VRAM safety cap, registering **280 FP8 layers per Spark (1,120 cluster-wide)** while keeping the full **`10.00 GiB` KV session store** and `5–6 GiB` free RAM per Spark.
- **CUDA-Graph-Native Decode-Time FP8 PoUW:** Single-CTA double-buffered `cp.async` `k_decode_prep_a_fp8` + `BM=16, BN=128, BK=64` `k_pearl_decode_16x128x64` (`50.2–73.9 µs`, `142–209 GB/s` eff., 100% verified by Rust `zk-pow`) captured directly inside Mia's speculative decode CUDA graphs (`PEARL_DECODE_LAYER_STRIDE=2`, exact `(R % 4) == 0`), adding `0.94–2.01 TF` per 1,024-token response (`17.8×` on minimal prompts) while holding `116–128 tok/s` (`-1.2%` to `-1.5%` vs Stock Mia).
- **Faster Blackwell `sm_121a` Kernels:** Zero-DRAM-round-trip `launch_prequant_row_fp8_merkle` (`K=1280, 2048, 5120`) and double-buffered `cp.async` `k_noisy_quant_sm121_impl` (`+38%` on `wq_a`, `85.3–96.8 TF/s`/Spark on `TOA wq_b`, `82.6 TF/s`/Spark on `wo_b`).
- **Concurrent Saturation & 4-Spark NVML Power A/B Benchmarks:** [`scripts/bench_concurrent_saturation.py`](scripts/bench_concurrent_saturation.py), [`benchmarks/e2e_concurrent_v02_mining_{on,off}.json`](benchmarks/e2e_concurrent_v02_mining_on.json), plus full Plonky2/Starky ZK-STARK proof verification (`test_pearl_v4_e2e --zk`).
- **Turnkey `sparkDash` Pearl Mining Patch:** Sanitized patch bundle in [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) with live power slider, testnet-FP8 vs mainnet-INT7 split, live CoinMarketCap pricing, electricity cost net-out, and `p`-key anonymize mode.
- **New Visuals:** `assets/v02-tflops-and-overhead.svg`, `assets/concurrent-saturation-and-power.svg`, `assets/daily-yield-economics-4x-spark.svg`.

---

## [0.1.0] — 2026-12-22

### Added
- Initial public release of `pearl_dgx_mining` for 4× NVIDIA DGX Sparks (`GB10`, `sm_121a`) serving `DeepSeek-V4.1-Flash-1214` (TP=4 switchless 200GbE RoCE ring).
- Custom pure-CUDA SM121 V3 INT7 (`~320 T-MAC/s` cluster) and V4 FP8 (`~590 TF/s` cluster) idle kernels with overdamped NVML PI power controller (`0%..100%` live-adjustable, `< 2 ms` preemption).
- Tensor Core MXFP8 `k_noisy_quant_sm121` peel (`30×–97×` speedup), 1-warp/row zero-SMEM prequant, fused dual-root BLAKE3 Merkle trees, and zero-sync/zero-alloc inference hot path (`100` FP8 layers/Spark, `30.44 TF` on 82K prompts at `+0.04%` TTFT and `-1.4%` TTLT vs Stock Mia).
- ARMv9 native Rust `zk-pow` FFI staticlib (`pearl-proof-bridge/`) and zero-dependency `scripts/peryn-gateway.py` Stratum → Pearl JSON-RPC 2.0 gateway with failover and persistent share accounting.
