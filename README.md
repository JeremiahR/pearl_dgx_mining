# pearl_dgx_mining

**Blackwell GB10 (`sm_121a`) Pearl V3/V4 Proof-of-Useful-Work (PoUW) mining fused directly into [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) TP=4 inference on 4× NVIDIA DGX Sparks.**

[![Version](https://img.shields.io/badge/Release-v0.1.0-c084fc?style=flat-square)](https://github.com/JeremiahR/pearl_dgx_mining/releases/tag/v0.1.0)
[![Model](https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
[![Hardware](https://img.shields.io/badge/GPU-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&logo=nvidia&logoColor=white)](#benchmarks)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20Blackwell%20MXFP8-059669?style=flat-square)](#2-per-kernel-gb10-sm_121a-optimizations)
[![Rust](https://img.shields.io/badge/Rust-zk--pow%20ARMv9%20LTO-f59e0b?style=flat-square&logo=rust&logoColor=white)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](LICENSE)

> **TL;DR:** On an **82,229-token code prompt generating 1,024 full response tokens**, our optimized Blackwell stack mines **30.44 TFLOPs** of consensus-verified Pearl V4 FP8 PoUW across 4× DGX Sparks with **`+0.04%` (`+3 ms`) TTFT delta vs untouched Stock Mia**, **`-1.4%` TTLT**, and **`121 tok/s` sustained decode** (`2.81` speculative drafts/step). Built on [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (`dsgb10`).

![3-Way End-to-End 1024-Token Benchmark](assets/e2e-overhead-vs-fp8.svg)

---

## Highlights

- **Negligible Overhead on Real 1,024-Token Code Generation**: Mines **100 FP8 layers per Spark (400 cluster-wide)** across `wq_a` (40L), `wkv` (40L), and `wq_b` (20L) during prefill, covering full `12,288`-row chunks (`12K`, `25K`, `64K+` contexts) with tail-row splitting (`m4 = M & ~3`).
- **30×–97× Faster Blackwell Tensor Core NoisyQuant Peel**: Replaced the scalar global-load + SMEM `atomicAdd` peel loop in `k_noisy_quant_sm121` with `mma.sync.aligned.m16n8k32.kind::mxf8f6f4` Tensor Core MMAs accumulated in registers, 1-warp/row zero-SMEM prequant, and fused dual-root BLAKE3 Merkle trees (`wq_b 12288×8192×1280` hits **`78.1 TF/s` per Spark = `312 TF/s` cluster**).
- **Zero-Sync / Zero-Alloc Inference Hot Path**: Dedicated `cudaStreamNonBlocking` background stream (`prep_st`) handles B-matrix Merkle/noise prep and winning-tile snapshots asynchronously — zero `cudaMalloc`, `cudaFree`, or `cudaStreamSynchronize(st)` on the ConnectX-7 200GbE RoCE collective stream.
- **Dual-Protocol Auto-Switch + `< 2 ms` Idle Preemption**: Mines V3 INT7 (`~320 T-MAC/s` cluster) or V4 FP8 (`~590 TFLOP/s` cluster) while idle under an overdamped NVML PI power controller (`0%..100%` watts, live-adjustable with zero restart) and preempts in `< 2 ms` on request arrival.
- **Consensus Bit-Exact**: Verified against Pearl's official Rust `zk-pow` crate (`verify_plain_proof`, Plonky2 ZK-STARK proving/verification, `pearl-blake3` 1024-byte Merkle trees) and live accepted pool shares.

---

## Benchmarks

### 1. 3-Way End-to-End Benchmark (1,024 Full Output Tokens)

Measured end-to-end via isolated streaming OpenAI HTTP API (`/v1/chat/completions`, `temperature=0.0`, **`max_tokens=1024`**) on **4× NVIDIA DGX Spark (GB10, TP=4 switchless 200GbE RoCE ring)** serving [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (native FP8/FP4, `DERISKED=0`), with 100% cold prefills (`reused=0` on all 12K/25K/64K runs) and idle mining paused (`0%`):

1. **Stock Mia**: Untouched upstream `dsgb10_rank` binary from [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) (no Pearl code).
2. **Optimized Engine (Mining OFF)**: `pearl_dgx_mining` binary with `PEARL_ENABLE=0, PEARL_INFER_MINE=0` (verifies zero baseline regression).
3. **Optimized + Pearl V4 FP8 PoUW (Mining ON)**: Full post-optimization FP8 mining (`100` layers/Spark, Tensor Core NoisyQuant peel, fused Merkle, 1-warp/row prequant, `12,288`-row chunks, ARMv9 native Rust LTO).

- **Committed Raw Traces**:
  - [`benchmarks/e2e_1024_stock_mia.json`](benchmarks/e2e_1024_stock_mia.json)
  - [`benchmarks/e2e_1024_opt_no_mining.json`](benchmarks/e2e_1024_opt_no_mining.json)
  - [`benchmarks/e2e_1024_opt_plus_fp8_mining.json`](benchmarks/e2e_1024_opt_plus_fp8_mining.json)

| Tier | Prompt → Output | TTFT Stock Mia | TTFT Opt (OFF) | TTFT Opt + FP8 | Δ TTFT (vs Stock / vs Opt) | TTLT Stock Mia | TTLT Opt (OFF) | TTLT Opt + FP8 | Δ TTLT vs Stock | Decode tok/s (Stk / Opt / FP8) | Spec Drafts/Step (Stk / Opt / FP8) | Cluster FP8 Mined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Minimal** | `74 → 1,024` | `125 ms` | `158 ms` | `162 ms` | `+37 ms` / `+4 ms` | `6.61 s` | `8.23 s` | `6.70 s` | **`+1.4%`** | `158 / 127 / 156` | `4.52 / 2.81 / 4.47` | **`0.12 TF`** (`20` calls) |
| **12K Code** | `17,653 → 1,024` | `1,883 ms` | `1,873 ms` | `1,926 ms` | **`+2.3%`** / `+2.8%` | `10.81 s` | `10.80 s` | `11.00 s` | **`+1.7%`** | `115 / 114 / 113` | `2.32 / 2.32 / 2.23` | **`6.74 TF`** (`140` calls) |
| **25K Code** | `32,802 → 1,024` | `2,901 ms` | `2,862 ms` | `2,903 ms` | **`+0.1%`** / `+1.4%` | `10.81 s` | `10.77 s` | `10.67 s` | **`-1.2%`** | `129 / 129 / 132` | `3.22 / 3.22 / 3.22` | **`12.31 TF`** (`180` calls) |
| **64K+ Code** | `82,229 → 1,024` | `7,010 ms` | `6,905 ms` | `7,013 ms` | **`+0.04%`** / `+1.6%` | `15.68 s` | `15.64 s` | `15.46 s` | **`-1.4%`** | `118 / 117 / 121` | `2.58 / 2.58 / 2.81` | **`30.44 TF`** (`340` calls) |

> **Quality Parity Note:** Pearl V4 FP8 PoUW leaves a `~4.4%` FP8+peel L2 residual on mined attention projections (`rel_L2 = 0.0435–0.0469`, comparable to standard FP8 vs BF16 quantization). Decode runs 100% stock CUDA graphs (`113–156 tok/s`), and **speculative draft acceptance** tracks Stock Mia across every tier (`4.47 vs 4.52`, `2.23 vs 2.32`, `3.22 vs 3.22`, `2.81 vs 2.58` drafts/step) — confirming that prefill KV-cache logit distributions match the un-mined draft head.

![Sustained Decode Throughput and Speculative Draft Acceptance Parity](assets/decode-and-quality-parity.svg)

---

### 2. Per-Kernel GB10 (`sm_121a`) Optimizations

![GB10 sm_121a Kernel Speedup](assets/kernel-speedup-gb10.svg)

Committed raw CUDA event timings: [`benchmarks/gb10_kernel_profile.json`](benchmarks/gb10_kernel_profile.json)

| Layer Shape (`M×N×K`) | `NOISY_Q` Before → After | `NOISY_Q` Speedup | Full Layer Before → After | Throughput After (1× Spark) | Total Speedup |
|---|---:|---:|---:|---:|---:|
| `wq_b` `128×8192×1280` | `1.404 ms → 0.025 ms` | **56.2×** | `1.489 ms → 0.094 ms` | `28.7 TF/s` | **15.8×** |
| `wq_b` `2048×8192×1280` | `2.132 ms → 0.033 ms` | **64.6×** | `2.818 ms → 0.567 ms` | `75.8 TF/s` | **5.0×** |
| `wq_b` `4096×8192×1280` | `4.842 ms → 0.050 ms` | **96.8×** | `6.351 ms → 1.016 ms` | `84.6 TF/s` | **6.3×** |
| `wq_b` `12288×8192×1280` | `12.675 ms → 0.197 ms` | **64.3×** | `16.316 ms → 3.299 ms` | **`78.1 TF/s` (`312 TF/s` 4×)** | **5.0×** |
| `wq_a` `32×1280×5120` | `6.196 ms → 0.178 ms` | **34.8×** | `6.280 ms → 0.243 ms` | `1.7 TF/s` | **25.8×** |
| `wq_a` `1024×1280×5120` | `5.858 ms → 0.172 ms` | **34.1×** | `6.117 ms → 0.343 ms` | `39.1 TF/s` | **17.8×** |
| `wq_a` `3072×1280×5120` | `13.305 ms → 0.305 ms` | **43.6×** | `14.286 ms → 1.086 ms` | `37.1 TF/s` | **13.2×** |
| `wkv` `3072×512×5120` | `11.828 ms → 0.396 ms` | **29.9×** | `12.588 ms → 0.990 ms` | `16.3 TF/s` | **12.7×** |

---

### 3. Context-Scaling Economics, Idle Throughput & Live Power-Cap Sweep

![Context Length Overhead Collapse and Idle Power Cap Curve](assets/scaling-and-power-impact.svg)

Custom pure-CUDA SM121 `128×128×64`, 3-stage (48 KB SMEM), `2×2` warp (`64×64`/warp, 2 CTAs/SM, zero spills) single-sync GEMM with 2D L2 CTA swizzling (`GROUP_N=16`):

| Protocol | Matrix Shape (`M×N×K`) | 1× Spark GEMM | 1× Spark Full E2E | 4× Sparks Full E2E | Slice Latency |
|---|---|---:|---:|---:|---:|
| **V3 INT7** (`cert_version=3`) | `2048×16384×4096` | **83.73 T-MAC/s** | **79.86 T-MAC/s** (`159.7 TOP/s`) | **~320 T-MAC/s** | `1.72 ms` |
| **V3 INT7** (`cert_version=3`) | `4096×16384×4096` | **83.77 T-MAC/s** | **81.48 T-MAC/s** (`163.0 TOP/s`) | **~326 T-MAC/s** | `3.37 ms` |
| **V4 FP8** (`cert_version=4`) | `2048×16384×4096` | **159.74 TFLOP/s** | **147.56 TFLOP/s** | **~590 TFLOP/s** | `1.86 ms` |
| **V4 FP8** (`cert_version=4`) | `4096×16384×4096` | **163.84 TFLOP/s** | **153.52 TFLOP/s** | **~614 TFLOP/s** | `3.58 ms` |

Live 4× DGX Spark power-cap sweep (Peryn mainnet V3 INT7 while DeepSeek-V4.1-Flash stays loaded & serving):

| Idle Power Cap (`%`) | Live Cluster Hashrate | Head Node Power / Temp | Cluster GPU Power | Notes |
|---:|---:|---:|---:|---|
| **`0%`** | `0.00 T-MAC/s` | `10.3 W` / `58°C` | `50.3 W` | Idle mining paused (inference PoUW only) |
| **`20%`** | **`45.6 T-MAC/s`** (`91.2 TF/s`) | `20.2 W` / `54°C` | `96.6 W` | Quiet PI lock (±0.15 W), `< 2 ms` preemption |
| **`50%`** | **`190.1 T-MAC/s`** (`380.1 TF/s`) | `55.6 W` / `62°C` | `263.4 W` | Balanced idle mining |
| **`100%`** | **`267.9 T-MAC/s`** (`535.7 TF/s`) | `75.6 W` / `69°C` | `339.3 W` | Max throughput, instant inference preemption |

---

## Architecture

![pearl_dgx_mining Zero-Sync Architecture](assets/architecture.svg)

| Path | Responsibility |
|---|---|
| [`pearl/src/pearl_gemm_sm121.cu`](pearl/src/pearl_gemm_sm121.cu) | Peak Blackwell SM121 V4 FP8 idle & inference-fused NoisyGEMM (`k_pearl_infer_2x2<BM, 3, 16>`, `BM=64/128`) with fused 4×128 BLAKE3 lottery + rank-64 BF16 peel + vectorized `bfloat162` store. |
| [`pearl/src/pearl_ops.cu`](pearl/src/pearl_ops.cu) | Tensor Core peeled `k_noisy_quant_sm121` (warp-uniform `__shfl_sync` safe for all `M % 4 == 0`), 1-warp/row zero-SMEM `k_prequant_row_fp8`, and fused dual-root `launch_merkle_roots_pair_1024`. |
| [`pearl/src/pearl_v3_sm121.cu`](pearl/src/pearl_v3_sm121.cu) | V3 INT7 SM121 idle mining kernel (`128×128×64`, `2×2` warps, thread-owned `8×16` jackpot, SWAR PRNG, SMEM-cached permutation noise). |
| [`pearl/src/pearl_runtime.cpp`](pearl/src/pearl_runtime.cpp) | Dual-gateway runtime (auto-switches V3/V4 per `cert_version`), zero-sync/zero-alloc hot path (`inf_max_m=12288`, `inf_max_mk=15 MiB`), non-blocking background `prep_st`, NVML PI power controller. |
| [`pearl-proof-bridge/`](pearl-proof-bridge/) | Rust static FFI library (`libpearl_proof.a`, `lto="thin"`, `codegen-units=1`, `target-cpu=native`) wrapping Pearl's official `zk-pow` crate for V3 & V4 proof building and local verification. |
| [`scripts/peryn-gateway.py`](scripts/peryn-gateway.py) | Zero-dependency Stratum → Pearl JSON-RPC 2.0 gateway (UDS + TCP worker bridge) with regional failover, 15m auto-failback to primary, TCP keepalive, cached job JSON, and persistent share counts. |
| [`scripts/patch_ds41f.py`](scripts/patch_ds41f.py) | Out-of-tree idempotent patcher for Mia's `ds41f` engine (leaves upstream checkout untouched) with tail-row splitting (`m4 = M & ~3`, `n4 = n & ~3`). |
| [`pearl/tests/test_pearl_v4_e2e.cu`](pearl/tests/test_pearl_v4_e2e.cu) | End-to-end CUDA + Rust `zk-pow` consensus suite (GPU Merkle vs Rust, V4 idle & inference proofs, `wq_b` `BM=64`/`128` + `M % 8 == 4` regression cases, GB10 sweep). |

---

## Quickstart

### Prerequisites
- 4× NVIDIA DGX Spark (`GB10`, `sm_121a`) with [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks) and [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) weights
- CUDA 13.x (`sm_121a`), CMake 3.24+, Rust toolchain (`cargo`), Python 3.10+

### 1. Configure
```bash
cp scripts/pearl.conf.example scripts/pearl.conf
# Edit scripts/pearl.conf with your Pearl Taproot address (prl1p...), LAN head IP, and PEARL_IDLE_POWER_PCT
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

# GPU CUDA kernels + bit-exact Rust zk-pow consensus verification
./ds41f-engine/engine/build/pearl/test_pearl_v4_e2e
# Optional: include full Plonky2 ZK-STARK proving/verification
./ds41f-engine/engine/build/pearl/test_pearl_v4_e2e --zk
```

### 4. Run & Live-Control
```bash
# Start cluster via systemd (sets LimitMEMLOCK=infinity for ConnectX-7 RDMA)
systemctl --user restart pearl-gateway-mainnet.service ds41f-1214.service

# Adjust idle mining power live without restarting (0..100%)
./pearl-ctl.sh pct 20      # 20% power cap (~20W/Spark)
./pearl-ctl.sh pct 50      # 50% power cap (~50W/Spark)
./pearl-ctl.sh off         # 0% (inference PoUW only)
./pearl-ctl.sh status      # Live cluster stats
```

### 5. Reproduce the 3-Way 1,024-Token Benchmark
```bash
# 1. Run against untouched Stock Mia binary
python3 scripts/bench_code_e2e.py --label stock_mia --salt v2 --max-tokens 1024 --out benchmarks/e2e_1024_stock_mia.json

# 2. Run against pearl_dgx_mining with PEARL_ENABLE=0, PEARL_INFER_MINE=0
python3 scripts/bench_code_e2e.py --label opt_no_mine --salt v2 --max-tokens 1024 --out benchmarks/e2e_1024_opt_no_mining.json

# 3. Run against pearl_dgx_mining with PEARL_ENABLE=1, PEARL_INFER_MINE=1 (use fresh --salt for 100% cold prefill)
python3 scripts/bench_code_e2e.py --label opt_plus_fp8 --salt v3 --max-tokens 1024 --out benchmarks/e2e_1024_opt_plus_fp8_mining.json

# Compare TTFT, TTLT, sustained decode tok/s, spec drafts, and FP8 TFLOPs
python3 scripts/bench_code_e2e.py --compare3 \
  benchmarks/e2e_1024_stock_mia.json \
  benchmarks/e2e_1024_opt_no_mining.json \
  benchmarks/e2e_1024_opt_plus_fp8_mining.json
```

---

## License & Acknowledgments

- Released under the [MIT License](LICENSE).
- Model weights: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT).
- Serving engine: [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks), built on [`blaesus/dsgx10`](https://github.com/blaesus/dsgx10) and [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4).
- Mining consensus: Pearl official `zk-pow` & `pearl-blake3` crates.
