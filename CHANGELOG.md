# Changelog

All notable changes to **`pearl_dgx_mining`** are documented in this file.
For standalone shareable release pages with embedded charts and interpretation guides, see **[`docs/releases/`](docs/releases/README.md)**.

> **Methodology & Honesty Audit Note:** Historical entries for `v0.1.0`–`v0.3.5` preserve point-in-time 1-shot / live-repo measurements where speculative `drafts/step` variance and bundled `[AI]` flags occasionally masked real mining overhead. For our verified **10-repeat, zero-cache, frozen-prompt 6-build ground truth** (`+6.1% / +7.1%` 64K TTFT, `+3.3%` `C=1` `ms/step`, `-5.1%` `c8_prefill`, `~0.0%` `c8_distinct_code`, `0.0%` Binary OFF, `+12.6%` 75W V3 idle), see **[`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)** and **[`benchmarks/goal10_6way_report.md`](benchmarks/goal10_6way_report.md)**. Note also that V4 FP8 inference PoUW targets **`testnet2`**, while V3 INT7 idle mines **`mainnet`**.

---

## [0.9.2] — 2026-12-25

### Added & Improved — Wave A+B Zero-Materialization Prefill Prep, Mia `v1.9.1` Rebase, Prefill-Only Default (`PEARL_DECODE_MINE=0`) & Vision Watchdog Self-Healing ([`docs/releases/v0.9.2.md`](docs/releases/v0.9.2.md))
- **`[PEARL]` Zero-DRAM-Materialization Prefill Prep & L2 Cache Policy (`pearl/`):**
  - Added `write_codes = false` on `launch_prequant_row_fp8_merkle` and `launch_noisy_quant_from_fp8` (shape-gated at `M*K >= 8 MiB` via `PEARL_NOWRITE_MIN_BYTES`, L2-allocating `A'` stores, race-free lazy hit reconstruction via `kNonceRawFp8Bit` + `d_p_bcodes`), cutting `K=5120` prep **-39% to -40%** (`+13% to +16%` E2E).
  - Extended `self_close` Merkle closure to `la_red <= 1024` (`__noinline__ merkle_close_1tree_cta` + `S_LEAVES` warp overlap), collapsing `K=5120` & `TOA wq_b` from 3 launches → 1.
  - Fixed Bug A (`run_local_wqb` BF16 → FP8 in `scripts/patch_ds41f.py`), Bug B (mid-M `BK=128` `NoisyQuant` `-27% to -42%`), and Bug C (`cat4` `SPLIT_MODE=2` zero-div/zero-spill epilogue + quad-lane BLAKE3 lottery, flipping `cat4` from `-7.0%` slower to **`+14.1%` to `+32.7%` faster** than 4× unfused).
  - Added async `prestage_infer_a_fp8` comm-shadow hiding, `20 MiB` prefill workspace (`16384`-row full coverage), `least_prio` `prep_st`, `100 ms` gateway poll, `PEARL_INFER_MIN_M=64`, and **`PEARL_DECODE_MINE=0` default** (`0.00 ms` output bypass keeping **98.1%** of real-world inference PoUW TF).
  - Verified **100% Plonky2 ZK bit-exact** (`test_pearl_v4_e2e` + `test_pearl_v3_e2e` PASS) & clean same-engine A/B (full TF verified): `92K` TTFT **`+4.72%`** (`7.05 s` vs `6.73 s`, `345.2 TF`, `$0.32/hr`), `92K` Full Turn **`+1.90%`** (`$0.34/hr`), `C=8` Mixed **`+4.01%`** (`685.6 TF`), `C=8` `64K` **`+6.51%`** (`48.1 TF/s`), `C=8` Code **`+0.00%`**, real 6-day DGX history (`1.53B` input / `9.52M` output) weighted overhead **`+0.32%` (`+5.4 min` across `28.2 hrs`, `$0.24/hr`)**, and exclusive 4× V4 idle **`702.3 TFLOP/s` (`+5.9%`)**.
- **`[AI]+[OPS]` Mia `v1.9.1` (`42bba0e`) Rebase + Vision Encoder CUDA Self-Healing:**
  - Rebased Pearl V4 & `ds41-fast` Tier A onto Mia `v1.9.1` (paired 2-chunk prefill, `PREFILL_ROWS=16384`, 64-key FP4 `sparse_attn_p64`, `dsfront` DSML/tool smoothness) and added framed 1×1 PNG CUDA vision health probing + rootless `MADV_HUGEPAGE` compaction self-healing in `pearl-watchdog`.

---

## [0.9.1] — 2026-12-24

### Added & Improved — Prominent Headline Benchmarks & Wait-Pay Tables ([`docs/releases/v0.9.1.md`](docs/releases/v0.9.1.md), [`benchmarks/README.md`](benchmarks/README.md))
- **`[DOCS]+[AUDIT]` Top-of-Repo & `benchmarks/` Headline Tables vs. Fastest Non-Mining Codebase (`README.md`, `benchmarks/README.md`, `scripts/verify_repo_figures.py`):**
  - Promoted the `v0.9.x` **Prefill & Decode Overhead (`%`, `ms`/`s`), User Perception, and Revenue per Hour of Wait (`$/hr`)** tables right near the top of `README.md` and as the landing page of `benchmarks/README.md`, benchmarked strictly against our **fastest non-mining codebase per workload** (`best(ds41-fast Tier A OFF, Stock Mia v1.7 OFF)`).
  - Excluded unmined `c8_distinct_code` (`~0.0 TF` skipped at `R > 12`) from headline reporting so every row reflects active Pearl mining.
  - Added automated `verify_repo_figures.py` verification across every cell (`%`, `TF`, `$/hr of wait`) in both `README.md` and `benchmarks/README.md`.

---

## [0.9.0] — 2026-12-24

### Added & Improved — Upstream Pearl `miner-optimizations` SM121 Port (`289.6 T-MAC/s` 75 W Idle) + `ds41-fast` Tier A Synergy & `sparkDash` Cost Compare TEE + Mining Revenue ([`docs/releases/v0.9.0.md`](docs/releases/v0.9.0.md))
- **`[PEARL]` Upstream `pearl-research-labs/pearl` (`origin/miner-optimizations@14db064a`, PR `#597`/`#598`) SM121 Port (`pearl/`):**
  - **Mode B 4-Spark `75 W` `mainnet` V3 Idle (`PEARL_V3_WS=1`, 5 repeats):** **`289.59 T-MAC/s [289.07..290.26, sd=0.46]` (`579.2 TOP/s`, `290.6 W`, `77.2°C`, `2.00 TOP/s/W`)** — **`+11.6%`** over `v0.5.0`'s `259.6 T-MAC/s`, with **10/10 + Plonky2 ZK-STARK PASS**. V4 idle `k_pearl_mine_ws_tma_128x256` reached **`203.7 TFLOP/s` GEMM+Lot / `663.0 TFLOP/s` 4× E2E**.
  - Added [`pearl/include/pearl_nq_ptx.cuh`](pearl/include/pearl_nq_ptx.cuh) and ported `fence.proxy.async.shared::cta` WAR barrier, `prefetch.tensormap`, stride-17 `sExt`, pair-interleaved `F_self` + branchless 4-way SWAR strip, Split-K `BK=128` NoisyQuant, algebraic `32×32` Gram-factor B-side peel, 1-step Newton `rcp` + magic-bias `f32x2` PreQuant, adaptive `128/256/512/1024 B` A-tree leaves (`PEARL_ADAPTIVE_LEAF=1`), Duo & rolled BLAKE3 (`PEARL_DUO_B3=1`), single-pass aligned-subtree Merkle + self-resetting last-CTA closer, decoupled GPU B-prep staging (`commit_staged_b(st)` — eliminated `v0.8.0`'s `4K–32K` rotation stall), Dekker `seq_cst` capture quiesce gate, and hardened `HitSignal` + GPU atomic reset.
  - Cut quiet-GPU `decode_prep` another **`-12% to -16%`** (`18.1/19.0/22.0 µs` `wq_b`, `18.3/19.5/23.3 µs` `wo_b`) and `fused [wq_a; wkv] (3072)` to **`700.0 µs`** (`-7.6%` vs `v0.8.0`); Pure-`[PEARL]` `92K` TTLT improved to **`+4.88%`**, `c8_prefill_64k_1` to **`+5.93%`**, and `c8_distinct_code` to **`-0.05%`**.
- **`[AI]+[PEARL]` `knapcio/ds41-fast` (`v0.17.0`) Tier A Zero-Repack Patch ([`patches/ds41-fast-tier-a.patch`](patches/ds41-fast-tier-a.patch), `scripts/build-ds41f-pearl.sh`):**
  - Cleanly isolated 15-file patch (`APPLY_DS41_FAST_TIER_A=1` default, `0` for Pure-Pearl on unmodified Stock Mia `v1.7`): Pearl CPU affinity isolation off RDMA core 5 (`DSGB10_PEARL_CPU_ISOLATE=1`), dual-rail split `ring4` relay (`kNumWait=8`, `kSendLag=3`, `__nanosleep` backoff, `skip_self` AG/RS, 8-wide `__stcg`, per-peer unpack, 8 MiB `AG_PIECE`), contiguous `attn_p64_kernel` + L2 prefetch, `GROUP_M=8` prefill GEMM swizzle, `discard.global.L2` dead mHC scratch, coalesced `k_moe_up_96x192`, `DSGB10_BURST_CAP_US=12000`, `cert_head` PDL, `K7_PROTECT_MASK`, and decode-boundary `commit_staged_b(st)` + `PearlCaptureQuiesceGuard`.
  - **3/3 greedy `temp=0` SHA-256 bit-exact parity (`5f56f195a896b7e8`)** with Stock Mia `v1.7` OFF; Pure `[AI]` OFF beats Stock Mia on `92K` TTFT (`-1.13%`), TTLT (`-0.89%`), `ms/step` (`-0.47%`), `c8_prefill` (`-0.51%`, medTTFT `-13.8%`), and `c8_distinct_code` (`-0.23%`).
  - **Cuts Pearl-ON prefill overhead in half (full TF mined on every row):** `sparkDash` cold prefill `4K -2.87%` (`16.1 TF`), `8K -3.46%` (`20.4 TF`), `16K -3.92%` (`50.9 TF`), `32K -3.64%` (`117.0 TF`), `64K -3.77%` (`274.6 TF`), `128K -3.99%` (`480.4 TF`), **`256K +0.03%` (`977.7 TF`)**; frozen `92K` TTFT **`+4.48%`** (`-491 ms` / `-59%` wait vs Pure-Pearl's `+10.84%`, `345.8 TF`), TTLT **`+3.64%`**, `c8_prefill_64k_1` **`+5.65%`** (`45.35 TF/s`, medTTFT **`-8.5%`** faster than unmined Stock Mia!), and `c8_distinct_code` **`-0.14%`** (`240.25 tok/s`).
- **`[OPS]` `sparkDash` Cost Compare TEE + Live Pearl Mining Revenue (`patches/sparkdash-pearl/files/`):**
  - Added 13 live TEE/ZDR pricing models in `server/prices/ModelPrices.js` (including Phala RedPill GPU TEE `DeepSeek-V4.1-Flash-1214` `$0.30/$1.20/$0.006`), defaulted `CostPage` to **Auto — Best TEE** per-local-model attribution with a Per-Model TEE Attribution table, and wired live **Pearl Mining Revenue So Far** (`paid + unpaid @ 30d avg USD`) + Combined Fleet Value (`20/20` Vitest, `11/11` Node tests, `i18n:check`, `tsc` PASS).

---

## [0.8.0] — 2026-12-23

### Added & Improved — Upstream Pearl `simplify-miner` SM121 Silicon Port ([`docs/releases/v0.8.0.md`](docs/releases/v0.8.0.md))
- **`[PEARL]` Quad-Lane Cooperative BLAKE3 & `prmt.b32` / `LEA.HI` / `LOP3` PTX (`pearl/include/pearl_blake3.cuh`, `pearl/src/pearl_ops.cu`):**
  - Ported upstream `pearl-research-labs/pearl` (`origin/simplify-miner` `_blake3_lanes.py`) 4-lane warp-shuffle BLAKE3 (`4` state regs/lane, `prmt.b32` ROTR16/ROTR8, opaque `rot12` `shf.r.wrap.b32` enabling `LEA.HI`, 3-input `LOP3.LUT` XOR mux; verified 2,000/2,000 random vectors bit-exact) across decode prep (`PEARL_DEC_QUAD_B3=1`), Merkle reduce/finalize (`PEARL_MERKLE_QUAD_B3=1`), and prefill leaf kernels (`PEARL_PF_QUAD_B3=1`) with `0 B` spills.
  - Cut quiet-GPU decode prep **`-19% to -26%`** across all decode shapes (`wq_b M=4/8/12`: `23.7/24.9/28.6 → 20.6/21.6/25.2 µs`, total `96.4/97.5/101.7 µs`; `wo_b M=4/8/12`: `24.3/26.0/31.1 → 21.1/22.8/27.6 µs`, total `72.8/74.8/81.0 µs`) and prefill Merkle `-19% to -28%`.
- **`[PEARL]` Packed `f32x2` NoisyQuant & `max.bf16x2` / `redux.sync.max.u32` Prequant (`pearl/src/pearl_ops.cu`):**
  - Ported magic-bias `prmt.b32` `int8 → f32` dequant (`0x4B000000`), packed BF16 scale unpack (`0x1044`), and Blackwell `add/mul/fma.rn.f32x2` (`PEARL_NQ_F32X2=1`, `0 B` spills; opt-in `PEARL_NQ_F16_PEEL=0`), plus `max.bf16x2` + 1-instruction `redux.sync.max.u32` `amax` reductions + `__dp4a` sumsq across prequant kernels.
  - Single-binary `:8899` A/B (`315e13062603591d`, `idle=0%`, `reused=0`): cut `92K` cold prefill TTFT wait **`-24.5%`** vs `v0.7.0` (`+10.2% / +781 ms` → **`+7.7% / +590 ms`**), `92K` TTLT `+8.9% → +6.0%`, `c8_prefill_64k_1` to all-time best **`+6.2%`** (`60.98 s`, `44.9 TF/s`), `c8_mixed_16k_512` to **`+3.5%`** (`82.63 s`, mining `689.8 TF`), `sparkDash` multi-stream decode to **`×4 -1.2%`, `×8 -1.9%`, `×16 -0.6%`**, and warmed sample-2 prefill to **`+6.5%`** (`64K`) / **`+6.4%`** (`128K`).
- **`[PEARL]` Warp-Specialized Persistent `setmaxnreg` V3 & V4 Idle Kernels (`pearl/src/pearl_v3_sm121.cu`, `pearl/src/pearl_gemm_sm121.cu`):**
  - `k_v3_mine_ws_tma` (`PEARL_V3_WS=1`, 384 threads, `128×256×64` persistent 2× A-reuse + 2 async BLAKE3 warps): **`98.68 T-MAC/s` (`197.36 TOP/s`) GEMM+Lottery (`+12.3%` vs `v0.7.0`)**, 10/10 + Plonky2 ZK-STARK PASS.
  - `k_pearl_mine_ws_tma` (`PEARL_WS_MINE=1`, 384 threads, 4-stage TMA + async BLAKE3): **`197.6–198.5 TFLOP/s` GEMM+Lottery (`+8.5% to +9.7%` vs `v0.7.0`)**, `626.6–634.0 TFLOP/s` 4× E2E, `0 B` spills, `ALL TESTS PASSED!`. (`k_pearl_infer_ws_tma` kept opt-in via `PEARL_WS_GEMM=0`.)
- **`[OPS]` Live `sparkDash` Polling Fix:** Raised `pollIntervalMs` `1000 → 3000` and pointed `spark-2` to native LAN `sshd` (`192.168.1.64`), dropping `spark-4` CPU load from `20.09` (`1,030%` `tailscaled`) → `1.54` (`2.6%`).

---

## [0.7.0] — 2026-12-23

### Added & Improved — Single-Binary `sm_121a` Prefill/Decode Alpha, Live `sparkDash` Toggle & Cluster Memory Rescue ([`docs/releases/v0.7.0.md`](docs/releases/v0.7.0.md))
- **`[PEARL]` Prefill & Decode Silicon Alpha (Single Binary `a6d25b1578623870`, Isolated `:8899`, `idle=0%`, `--disk-gib 0`):**
  - Cut greedy `92K` `C=1` decode GPU step overhead by **`68%`** vs `v0.6.0` (`+2.24%` → **`+0.71%`**, `27.611 → 27.808 ms/step`, `Norm 105.39 → 104.65 tok/s`, mining `1,440` decode calls / `345.7 TF/req`) via `DSGB10_L2PF` decode L2 prefetch redirect to Pearl's active `d_b_prime`/`d_b_peel` buffers + `R=12` `ix_wqb` fix.
  - Cut `sparkDash` cold prefill wait across every context vs `v0.5.1` and `v0.6.0`: `4K` `-7.8%` (`+32.9 ms`), `8K` `-6.5%` (`+47.4 ms`), `16K` `-7.7%` (`+109.7 ms`), `32K` `-7.0%` (`+192.3 ms`), `64K` `-3.3%` headline (`+197.2 ms`; warmed sample 2 `+8.3%`), `128K` `-5.5%` (`+697.4 ms`, **cut in half** vs `v0.6.0`, `503.3 TF`), and `256K` `-4.3%` (`+1,090.4 ms`, `-43.1%` vs `v0.5.1`, `991.2 TF`).
  - Cut multi-stream `sparkDash` Prose decode overhead (`×4`: `-5.0% → -1.6%`, `×8`: `-3.2% → -1.9%`, `×16`: `-5.1% → +0.0%`) and `C=8` heavy bursts (`c8_prefill_64k_1`: `+7.8% → +6.6%` at `45.3 TF/s` / `2,769.0 TF`; `c8_mixed_16k_512`: `+8.1% → +6.6%`).
  - **Fused `TOA wq_b` `cat4 split4` (`32768×1280`, `180 → 130` layers):** `-252.1 µs` (`-11.4%`) at `Q=3072` and `-195.5 µs` (`-29.5%`) at `M=512` (`split4=PASS`, `zk=PASS`), plus `st.global.cs.v4.u32` streaming epilogue (`out_bytes >= 16 MiB`), prefill PDL, `RTILE=32` `2560` threshold, `0 B` spills across all V3 & V4 kernels (`73.50 T-MAC/s` V3 E2E fused / `294.0 T-MAC/s` 4×, 10/10 + Plonky2 ZK-STARK PASS).
- **`[OPS]` Live Zero-Restart `sparkDash` Inference Mining Toggle & True 4-Rank Telemetry (`patches/sparkdash-pearl/`, `pearl-watchdog/`, `pearl/src/pearl_runtime.cpp`, `pearl-ctl.sh`):**
  - Added live **Inference Mining: ON / OFF** button in `PearlMiningCard.tsx` & `MiningPage.tsx` (`POST /api/pearl/config { infer_mine }`), `./pearl-ctl.sh infer on|off`, 0.5 s fan-out across all 4 ranks, and CUDA-graph-safe `ld.global.cv.u32` decode bypass (`0 B` static SMEM, `94` regs).
  - Rust `pearl-watchdog` (`25/25` tests PASS) aggregates all 4 ranks' `pearl_stats_rank*.json` (`ranks_reporting: 4`) into `cluster_stats` for `sparkDash` (`12/12` Node tests PASS), fixed paused-idle power attribution, updated `PROFILE_CARDS`, and mtime-cached `secretsStore.js`.
- **`[OPS]` Cluster Memory Rescue (`+3.67 GiB` on `spark-1`, `10.00 GiB/rank` KV Unlocked) & Self-Healing Hardening:**
  - Relocated `4.50 GiB` Plonky2 `pearl-gateway-testnet*` from `spark-1` → `spark-4`, added two-tier `B-prep` rotation (proactive idle + expired inter-request catch-up), added `ring.barrier()` on `kCmdMineIdle` (fixing `spark-3` `10 s` idle backlog), `SO_RCVTIMEO = 20 s` on `submit_loop()`, `PEARL_STALE_JOB_TIMEOUT_S = 480`, gateway SIGTERM/`conn_epoch`/`transport.abort()` (`8/8` `test_peryn_gateway.py` PASS), `start.sh` transient-pct guard, and remote `:8338` infer bridge self-healing in `pearl-watchdog`.

---

## [0.6.0] — 2026-12-23

### Added & Improved — Blackwell `sm_121a` Pure-Pearl Silicon Pass & Tested Figure Verification ([`docs/releases/v0.6.0.md`](docs/releases/v0.6.0.md))
- **`[PEARL]` Prefill & Decode Overhead Cut (Unmodified Stock Mia `v1.7`, Isolated `:8899`, `DSGB10_SPILL_E8=0`):**
  - Cut cold prefill mining wait by **`29%–46%`** across `4K`, `16K`, `32K`, `64K`, and `256K` (`64K`: `+1.05 s / -15.7%` → **`+0.61 s / -10.2%`**, `251.7 TF/req`; `256K`: `+1.92 s / -7.1%` → **`+1.36 s / -5.3%`**, `991.2 TF/req`).
  - Cut `92K` `C=1` greedy decode GPU step overhead by **`~35%`** (`+3.3%–3.7%` → **`+2.24%`**, `27.811 → 28.435 ms/step`, exact `--rank0-log`) and isolated decode mining kernels by **`-18% to -31%`** (`51.1 → 35.6 µs` on `wq_b M=4`, `63.6 → 44.1 µs` on `wo_b M=12`).
  - **Fused `[wq_a; wkv]` `cat2 split2` layer (`N=1792, K=5120`):** Eliminates `wkv`'s entire `263 µs` NoisyQuant + finalize + 2nd GEMM launch (`-271 µs` / `-25.9%` per layer-chunk; saves `~9.6 MiB` VRAM; 180 registered layers).
  - **Blackwell `sm_121a` Prefill GEMM & Epilogue:** `BM=64` TMA, disjoint 2-deep TMA `wr_st` ring (eliminates L2 async-proxy race), 4-lane parallel lottery fold (`6.6×` fewer `SHFL`), SMEM-staged `STG.E.128` + `LDG.E.128.EF` `DO_SUM4` coalesced epilogue, and adaptive `GROUP=8` L2 CTA swizzle.
  - **Roofline Prefill A-Prep & Dual-Tree Merkle:** Streaming 256B-chunk `K=5120` Merkle (`4×` BLAKE3 parallelism), warp-independent `BK=128` NoisyQuant (`4×` fewer barriers: `160 → 40`), shape-aware small-`M` fallback, pre-transposed `d_f_b_t`, and Merkle+finalize collapsed from `12–16` launches → `2`.
  - **Blackwell PDL + 2-Kernel Multi-CTA Split-K Slim-L1I Decode Prep:** Shared `__noinline__` BLAKE3 (`7,376 → ~2,100` insns), fused BF16 RMSNorm A-prep, `94`-reg `k_pearl_decode_16x128x64` (`0` spills), and fixed hidden bug keeping 10 non-mined odd `wq_b` layers off Mia's fused `gemv_fp8_norm`.
  - **Lock-Free 4-Slot RCU Dispatch, 2-Stream Overlap & Zero-Interference `B-prep`:** Eliminated 300×/prompt `inf_cached_k` H2D/FFI thrash, added 2-stream `infer_prep_st` ping-pong overlap, ARMv9 `-mcpu=native` LSE atomics, and gated background `B-prep` behind active inference (eliminating `+2.60 s` mid-prefill block-rotation stalls).
  - **V3 Idle Zero-Spill (`pearl_v3_sm121.cu`):** Dropped register spills from `432 B` / `60 B` → **`0 B`** across every V3 & V4 kernel (`89.74 T-MAC/s` GEMM / `72.91 T-MAC/s` E2E, 10/10 + Plonky2 ZK-STARK PASS).
- **`[AUDIT]` Tested Repo-Wide Figure Verification (`scripts/verify_repo_figures.py`, `scripts/gen_economics_chart.py`, `scripts/test_*.py`):**
  - Fixed `91% → 78%` electricity margin (dynamically computed from `0.447 J/TF`) and `prl_per_day_per_tmac` JSON key lookup (`-$185.29/mo` bulk `15B/mo` batched-TEE rebate), replaced stale hand-written `daily-yield-economics-4x-spark.svg` with JSON-backed `gen_economics_chart.py`, removed silent fallbacks across pricing & chart scripts, fixed `sparkDash` `fleet.maxTempC` + watchdog enum bugs, auto-enabled `--rank0-log` in `bench_mia_vs_latest.py`, and verified **`526/526`** published figures + **`67/67`** Python tests + **`9/9`** `sparkDash` tests.

---

## [0.5.1] — 2026-12-23

### Added & Improved — Native Rust `pearl-watchdog`, 30-Day Average `PRL` Price Pipeline & Live Batched-TEE Economics ([`docs/releases/v0.5.1.md`](docs/releases/v0.5.1.md))
- **Native Zero-Dependency Rust `pearl-watchdog` ([`pearl-watchdog/`](pearl-watchdog/Cargo.toml), [`scripts/build-pearl-watchdog.sh`](scripts/build-pearl-watchdog.sh)):**
  - Rewrote [`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py) into a pure-`std` (0 external crates) Rust daemon (`~453–493 KiB` stripped release binary, compiles offline in `< 3 s`, 21/21 `cargo test` PASS) with 100% parity for closed-loop PD thermal control (`off / low / med / high`), derivative damping (`±0.4°C`), `2.0 GiB` unified-memory OOM guard, parallel SSH ControlMaster probing, mainnet/testnet2 gateway self-healing, `dsfront`/`vision` health checks, and exact 27-key `pearl_watchdog_status.json` schema. Deployed live on `spark-1`.
- **Automated 30-Day Average Pearl (`PRL`) Price Pipeline ([`scripts/fetch_prl_price.py`](scripts/fetch_prl_price.py), [`benchmarks/prl_price_30d.json`](benchmarks/prl_price_30d.json), [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/)):**
  - Pulls the rolling **30-day average `PRL` price** (`$1.6094/PRL` across 701 hourly CoinMarketCap points, `2026-11-23` → `2026-12-23`, with CoinGecko 30d & spot fallbacks) plus live Peryn network stats (`105.09 E-MAC/s`) and per-TF / per-workload USD earning estimates.
  - Updated [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) backend (`pearlMining.js`, 6h cached refresh, 8/8 `node --test` PASS) and React UI (`MiningPage.tsx`, `PearlMiningCard.tsx`) to compute all profit projections using the **30d average `PRL` price** (labeled `30d avg` alongside live spot).
  - Updated [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md) to pull & stamp the 30-day average `PRL` price + UTC window and live TEE pricing on every release.
- **Live DeepSeek-V4.1-Flash TEE & Batched-TEE Price Subsidy Script ([`scripts/fetch_tee_prices.py`](scripts/fetch_tee_prices.py), [`scripts/test_tee_prices.py`](scripts/test_tee_prices.py), [`benchmarks/tee_prices_live.json`](benchmarks/tee_prices_live.json)):**
  - Pulls live keyless TEE & batch pricing from OpenRouter (`Chutes :tee`, `Tinfoil :tee`, `Near AI :tee`, `Morph :batch`, `Sail :batch`) and Phala RedPill GPU TEE (`$0.30–$0.60/M` in, `$1.20–$1.45/M` out; 50%-batch est. `$0.15–$0.30/M` in, `$0.60–$0.725/M` out), and models realistic bulk `15B tok/mo` (`500M/day`) batched TEE fleet pass-through discounts at `50% / 70% / 90%` busy utilization (`-3.2% to -5.2%` / `-$185.29/mo` on `80/20` at `70%` busy / `30%` idle; `-1.3% to -2.4%` on `95/5`; `-0.08% to -0.16%` at `100%` busy V4 alone).
- **Mid-Technical [`README.md`](README.md) Polish:**
  - Added an upfront plain-English perceptible-impact gut takeaway, **3 clear rollout paths** (1: Idle mainnet today until FP8 activation; 2: Inference testnet today vs. Stock Mia; 3: Zero-inference-mining rollout that still improves on Stock Mia), explicit `[AI]` boost ON/OFF disclosures on every benchmark table, both sides of daily AI experience, and concrete 30d-avg USD earnings next to key `TF` / `TF/s` / `T-MAC/s` figures.

---

## [0.5.0] — 2026-12-23

### Added — Upstream Mia `v1.7` (`TP=4 Lossless v19`), Exact `sparkDash` A/B Tables, CPU-15 Pin Fix & Self-Reporting Benchmarks ([`docs/releases/v0.5.0.md`](docs/releases/v0.5.0.md))
- **`[AI]` Full Upstream Mia `v1.7` (`TP=4 lossless v19` / `9eff6b8`) Integration:**
  - Updated [`scripts/patch_ds41f.py`](scripts/patch_ds41f.py), [`scripts/patch_ds41f_e8_spill.py`](scripts/patch_ds41f_e8_spill.py), and [`scripts/build-ds41f-pearl.sh`](scripts/build-ds41f-pearl.sh) for Mia `v1.7`/`v19` (`m16` small-M MoE, `PF_AB_4K` + `WO_K0=1` + `DMR_RSB=4`, compact64 W2, 6-slot Direct-MR prefill, native `DSGB10_COPY_SAM=1`, `DSGB10_PF_SCRATCH=1`, and PR #21 `state_unspill` page-for-snapshot exchange).
  - Hooked Mia `v19`'s new `plan.grouped_pq` + `run_wo_grouped_pq_half` fast `wo_b` prefill path so Pearl continues mining **100% of dense FP8 attention** (mining **`1,005.3 TF` / >1 PFLOP** on a single 256K prompt).
  - Updated [`start.sh`](start.sh) to respect Mia `v1.7`'s lossless `DSGB10_COPY_SHARED=0` default, pass `PEARL_TMA=1` + `DSGB10_SPILL_E8=1`, and allow `DSGB10_BIN` overrides for clean binary A/B testing.
- **`[PEARL]` CPU-15 Pin Contention Fix (`scripts/patch_ds41f.py`):**
  - Moved `pearl_rt.start()`, layer prep, and deferred `m.spec_graphs()` **before** Mia's `pin_self(15)` in `engine/server/main.cpp` so Pearl's background `poll_thr` / Plonky2 `submit_thr` and CUDA graph capture never contend with CPU core 15. Cut graph capture time `9×` (`0.9 s → 0.1 s`, `3.5 s → 0.4 s`) and recovered **`+12%` to `+15%` short-decode throughput** (`×2: 105.0 → 118.4 tok/s`, `×4: 146.7 → 165.9 tok/s`, `×8: 193.9 → 212.6 tok/s`).
- **Exact `sparkDash` Performance Table A/B vs. Stock Mia `v1.7` (`scripts/bench_sparkdash_table.mjs`):**
  - Replicated Mia's exact `sparkDash` Decode (`Prose`, `temp=1.0`, `thinking on`, `×1..×16`) and Prefill (`4K..256K`) tables back-to-back on our 4× DGX Spark switchless ring (`2190 MHz`): **`-1.4%` to `-3.2%`** multi-stream decode (`×2: 118.4 vs 121.1`, `×4: 165.9 vs 168.3`, `×8: 212.6 vs 217.0`, `×16: 252.0 vs 260.3`), **`-6.6%`** (`+12 ms` TTFT) on `×1` (`81.8 vs 87.6 tok/s`), and **`9,722.5 tok/s` (`-7.1%` / `+1.92 s`) mining `1,005.3 TF`** at `256K` prefill (while beating Mia's published `v1.5.2` 200G-switch reference at `8K` and `32K` even with mining ON!).
  - Explicitly separated **Technical / Hardware Overhead** from **User-Observable Impact** across [`README.md`](README.md) and [`docs/releases/v0.5.0.md`](docs/releases/v0.5.0.md).
- **Self-Reporting Benchmark Progress & Live ETA Suite (`scripts/bench_status.py`, `scripts/bench_sparkdash_table.mjs`, `scripts/bench_mia_vs_latest.py`):**
  - Added atomic `/tmp/pearl_bench_progress.json` telemetry (`step/total`, `%`, elapsed, wall-clock ETA, rolling metrics) to all benchmark runners plus a live local/SSH watcher CLI (`python3 scripts/bench_status.py --host spark-1 -w 5`).
- **Home-Mining-First README Rewrite & Cluster Hardening:**
  - Rewrote [`README.md`](README.md) around home Pearl mining economics, cluster payoff, daily AI feel, and Pearl vs. DeepSeek AI engineering tracks.
  - Added a `LimitMEMLOCK=infinity` (`systemd-run --user`) remote worker fallback for Tailscale SSH clusters where `tailscaled` caps `ulimit -l` at 8 MiB (below Mia `v1.7`'s new 386 MiB Direct-MR buffer).

---

## [0.4.1] — 2026-12-22

### Added — `[AI]` PearlQuant `E8-3bit + RHT` Live Cold Session Store & Standalone 128K–1M Indexer Microbenchmark ([`docs/releases/v0.4.1.md`](docs/releases/v0.4.1.md))
- **`[AI]` Live Cold Session Store Codec (`experiments/kv_e8/e8_session_codec.cuh`, `scripts/patch_ds41f_e8_spill.py`, `DSGB10_SPILL_E8=1`):** Compressed live 16K coding sessions on disk **`53.6 → 25.1 MiB` (`2.13×`)** and short sessions **`9.3 → 4.9 MiB` (`1.91×`)**, reloaded cleanly across restart (`DSGB10E8` backward-compatible with `DSGB10K1`), and unspilled `15,360` cached tokens on GPU in `328 ms` with zero errors. *(Note: lossy KV compression `cos ≈ 0.986`, opt-in `[AI]` feature kept OFF in cold `--disk-gib 0` benchmarks.)*
- **`[AI]` Standalone Synthetic 128K–1M Indexer Microbenchmark (`experiments/kv_e8/bench_e8_session_and_indexer.cu`):** In standalone synthetic outlier tests (not wired into live `dsgb10` inference yet), `E8-3bit` (`50 B/key`) achieved `89.89%` vs `82.71%` Top-512 recall @ 128K (`7.06×` faster, `7.8 µs`), `85.16%` vs `78.47%` @ 512K (`8.08×` faster, `24.3 µs`), and `83.98%` vs `75.05%` @ 1M (`3.89×` faster).

---

## [0.4.0] — 2026-12-22

### Added — `[AI]` Deterministic TP=4 Cross-Session SAM Drafter & `C=1` Micro-Profiler ([`docs/releases/v0.4.0.md`](docs/releases/v0.4.0.md))
- **`[AI]` Cross-Session SAM (`experiments/c1_tree_ibgda/sam_cross_session.h`, `scripts/patch_ds41f_sam.py`, `DSGB10_COPY_SAM=1`, `DSGB10_COPY_SHARED=16`):** Two-bank `57 MiB` fixed-arena GSAM (`0` hot-path heap allocs, `0.44 µs` lookup, hardware-checked `Cmd::sam_hash` across ranks 0..3). In 1-shot verbatim-repeat tests (`SAM=1 + COPY_SHARED=16`), delivered `+6.1%` on live `C=4` concurrent coding (`143.4 → 152.2 ctok/s`) and `+57.6%` on a 12-token repeated micro-turn (`58.7 → 92.5 tok/s`) with zero rank divergence *(stateful `[AI]` feature kept OFF in cold identical-repeat benchmarks; see release page for full 1-shot variance notes)*.
- **`C=1` Decode Micro-Profiler (`scripts/profile_c1_decode.py`):** Per-row latency slope, draft histogram, turn breakdown, and SAM telemetry parser (`--self-test` PASS).

---

## [0.3.5] — 2026-12-22

### Added — Shared FP8 Expert `[w1;w3]` PoUW & Native `mxf4` Study ([`docs/releases/v0.3.5.md`](docs/releases/v0.3.5.md))
- **`[PEARL]` Opt-In Shared FP8 Expert PoUW (`PEARL_INFER_SHARED=1`, `sh13=20`, zero extra weight VRAM, `testnet2`):** Dual-pointer non-owning `[sh_w1; sh_w3]` (`1152×5120`) + fused SwiGLU boosts useful FP8 PoUW `+25.3%` (`308.6 → 386.7 TF` per 64K prompt; `36.5 → 43.9 TF/s` on `c=8` prefill) at a real latency cost of `+5.0%` 64K TTFT (`+371 ms`) and `+4.2%` `c=8` prefill wall time *(1-shot snapshot; `0.2432 TF/s/W` combines `2190 MHz` power drop + `SHARED=1`, and `-0.1 s` / `-2.4 s` on `c=1` / `c=8` mixed were 1-shot variance; default OFF in `goal10`)*.
- **Track 4 Native `mxf4`/`mxf8f6f4` `gemv_fp4` Study (`experiments/mxf4_gemv/bench_gemv_fp4_mxf4.cu`):** Proved Mia's `gemv_fp4` is already ~96% LPDDR5X DRAM-saturated (`334 µs` vs `322 µs` floor; native `mxf4`/`mxf8f6f4` reaches `306–316 µs`).

---

## [0.3.4] — 2026-12-22

### Added — Production 3-Stage TMA 2D & KPI Regression Suite ([`docs/releases/v0.3.4.md`](docs/releases/v0.3.4.md))
- **Production 3-Stage `48 KB` TMA 2D (`SWIZZLE_64B`) in Pearl V3 & V4 (`pearl/include/pearl_tma.cuh`, `pearl/src/pearl_gemm_sm121.cu`, `pearl/src/pearl_v3_sm121.cu`):**
  - Live 4-Spark V3 `mainnet` idle (`75 W` cap @ `2190 MHz`): verified **10-repeat steady-state median** jumped **`+12.6%`** (`230.6 → 259.6 T-MAC/s` = `519.2 TOP/s`) and **`+14.1%` efficiency** (`1.595 → 1.821 TOP/s/W` at equal `277.7 vs 281.6 W`) *(original 1-shot snapshot read `274.7 T-MAC/s` `+18.7%` at `300.4 W` vs `278.9 W` control)*.
  - Quiet-GPU V3 fused E2E microbenchmark jumped `+15.5%` (`245.6 → 283.6 T-MAC/s` 4×; `95.07 T-MAC/s` GEMM), V4 full E2E jumped `+13.9%` (`554 → 631 TF/s` 4×), 100% Plonky2 ZK-STARK verified.
  - Pure `[PEARL]` `PEARL_TMA=1` trimmed inference mining overhead vs `PEARL_TMA=0` Control (`-1.2%` 64K TTFT, `-0.8%` `ms/step`, `+1.8%` `c8_prefill` in 10-repeat `goal10`, while still trailing Stock Mia by `+7.1%` TTFT / `+3.3%` `ms/step` / `-5.1%` `c8_prefill`). *(Original 1-shot run also enabled `[AI]` `DSGB10_PF_SH_OVERLAP=1` + `DSGB10_PF_IDX_OVERLAP=1`; `DSGB10_CERT_FP4=8` and `DSGB10_AR_FUSE_RS=11` empirically rejected by gate.)*
- **Automated KPI Ledger & Regression Gate (`scripts/kpi_ledger.py`, `scripts/bench_kpi_suite.py`, `scripts/test_kpi_suite.py`, `benchmarks/kpi_ledger.json`):** 10/10 unit tests PASS.
- **Standalone 0-ULP `ds41f` L1 Prefill TMA Verifier (`experiments/tma_sm121/bench_prefill_fp8_tma.cu`):** Hybrid 2D(A)+4D-L1(B) TMA verified `0` bit mismatches (`+9.1%` to `+19.4%` speedup).

---

## [0.3.3] — 2026-12-22

### Added — Uniform `2190 MHz` (`-24%` Power) Isolated A/B, 3 GB10 `sm_121a` Experimental Tracks & Dedicated Release Pages
- **Isolated 4-Spark Live A/B Verification ([`benchmarks/v032_iso_e2e_1024_lossless.json`](benchmarks/v032_iso_e2e_1024_lossless.json), [`benchmarks/v032_iso_concurrent_lossless.json`](benchmarks/v032_iso_concurrent_lossless.json), [`benchmarks/v032_iso_e2e_1024_oea.json`](benchmarks/v032_iso_e2e_1024_oea.json)):**
  - **Historical 1-Shot `64k_code` Lossless Snapshot (`122.5 tok/s` raw):** *(Audit note: later 10-repeat frozen-prompt testing in [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md) showed this 1-shot raw `tok/s` was inflated by speculative `drafts/step` `2.96` vs Stock Mia's `2.58` and live-repo prompt drift; its `15.88 s` TTLT and `7.52 s` TTFT were actually slower than Stock Mia's `15.68 s` / `7.01 s`, and true `C=1` Pearl overhead is `+3.3%` `ms/step` / `+6.1–7.1%` TTFT.)*
  - **Uniform `2190 MHz` 4-Spark Power Savings (`-24%` Across Every Regime):** Slashed cluster power from `50.3 → 38.2 W` (quiet idle), `164.8 → 124.8 W` (`c=1`), `155.6 → 118.1 W` (`c=8` mixed, faster wall `150.7 → 149.4 s`), and `235.8 → 179.1 W` (`c=8` prefill) by eliminating wasted `TP=4` barrier heat on `spark-3/4`.
  - **Empirical `OEA=4,12,9` Verdict:** Keep **`OEA=off`** — approximate expert skipping only beat lossless on synthetic `minimal` (`133.7` vs `127.1`) while losing `-5%` on real `12k`/`64k` coding workloads by lowering speculative draft acceptance.
- **3 Independent GB10 `sm_121a` Experimental Tracks ([`experiments/`](experiments/), [`benchmarks/v033_experiments_gb10_quiet.json`](benchmarks/v033_experiments_gb10_quiet.json)):**
  - **Track 2 — Bit-Exact Blackwell `sm_121a` TMA 2D FP8 GEMM (`experiments/tma_sm121/bench_tma_sm121.cu`):** Verified `max_abs_diff = 0` against `cp.async` using 512B-aligned `CU_TENSOR_MAP_SWIZZLE_64B` SMEM; **`STAGES=3` (`48 KB`, 2 CTAs/SM) delivers `+8.6% to +12.1%` faster GEMMs across all DeepSeek prefill & Pearl V4 shapes (up to `208.6 TF/s` / `~834 TF/s` 4×)**, while proving `STAGES=4` (`64 KB`, 1 CTA/SM) hits GB10's 101 KB SMEM occupancy cliff (`-22% to -25%`).
  - **Track 1 — PearlQuant $E_8$ Lattice + Warp RHT + QJL KV & Indexer (`experiments/kv_e8/bench_kv_e8.cu`):** `E8-3bit + RHT` achieves **`1.44×` smaller cold KV than MXFP4 (`2.64×` vs FP8)** at **`cos = 0.98304`** (`14.72 dB` SQNR) and **`190.6 GB/s` (`0.35 ms`) decompress**; `E8-2bit` scans a **1M-context indexer in `48.4 µs` (`8.47×` faster, `368.1 GB/s`)**.
  - **Track 3 — IBGDA Probe + GPU Tree Verifier + Cross-Session SAM (`experiments/c1_tree_ibgda/`):** Empirically ruled out IBGDA on GB10 (PCIe UAR MMIO GPU-map blocked + pure CPU-proxy tax across 80 collectives is only **`0.086 ms/step` / `0.46%`**), verified exact 12-node GPU Tree Verifier (`2.29 µs/step`), quantified GB10's `~2.85 ms/row` verify slope, and demonstrated **Cross-Session SAM draft-16 lookups in `0.12 µs` (`0 ms` GPU cost, 100% lossless)**.
- **Dedicated Shareable Release Pages & New Visual ([`docs/releases/`](docs/releases/README.md), [`assets/v033-gb10-experiments-and-2190mhz.svg`](assets/v033-gb10-experiments-and-2190mhz.svg)):**
  - Added standalone shareable release pages for the entire history (**`v0.1.0` → `v0.3.3`**) with embedded charts, benchmark tables, and hardware interpretation guides.

---

## [0.3.2] — 2026-12-22

### Added — Fused Zero-DRAM Idle Kernels, Expanded Self-Healing & Telemetry Polish
- **Fused Zero-DRAM-Readback Idle Kernels & SM121 Micro-Optimizations ([`pearl/src/pearl_v3_sm121.cu`](pearl/src/pearl_v3_sm121.cu), [`pearl/src/pearl_ops.cu`](pearl/src/pearl_ops.cu), [`pearl/src/pearl_gemm_sm121.cu`](pearl/src/pearl_gemm_sm121.cu), [`pearl/src/pearl_runtime.cpp`](pearl/src/pearl_runtime.cpp)):**
  - **Fused `launch_v3_fill_i8_merkle` & `launch_fill_idle_a_merkle`:** Computes SWAR/triangular PRNG matrix fill + 1024-byte keyed BLAKE3 Merkle leaves (plus exact intra-warp row `(sumsq, amax)` for V4) in a single 16 KB-SMEM kernel with 100%-coalesced 128-byte aligned cache-line stores and **zero DRAM read-back** (cutting `idle_prep_st` DRAM traffic by 50%). Measured on GB10 (`4096×4096×4096`, `test_pearl_v3_e2e`): **`1.145 → 1.083 ms/iter` (`+5.75%` faster single-stream V3 E2E, `60.03 → 63.48 T-MAC/s`/Spark)**, verified 10/10 hits + Plonky2 ZK-STARK bit-exact.
  - **16-Row `k_v3_noise_add_16rows`:** Amortizes the 8 KB `s_perm` DRAM→SMEM load `4×` vs `k_v3_noise_add_4rows` and executes 64 BLAKE3 row-noise hashes in parallel (2 full warps).
  - **Unrolled V3 Jackpot Loop (`K % 2048 == 0`):** Eliminates the per-chunk runtime 16-way `switch (slot)` mux chain over `jp[0..15]`.
  - **4-Warp Parallel V4 BLAKE3 Epilogue & `512`-Row Interleaved Prefill Occupancy Fix:** Distributes lottery-tile hashing across all 4 warps in `k_pearl_mine_128x128x64_2x2` and `k_pearl_infer_2x2`, and routes narrow `512`-row interleaved prefill chunks (`m <= 512 && n <= 2048`, i.e., `wq_a`/`wkv`) to `BM=64` for `2×` higher CTA wave occupancy on GB10 SMs.
  - **Accurate Idle Rate Telemetry (`pearl_runtime.cpp`):** Tracks `last_idle_work_s` cleanly so displayed `tmac_s` decays to `0` during LLM inference pauses and resets the rate window after `>10 s` pauses without diluting resumed throughput.
- **Hardened Self-Healing Watchdog & Zero-Drop Stratum Gateway ([`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py), [`scripts/peryn-gateway.py`](scripts/peryn-gateway.py)):**
  - **Derivative-Damped, Inference-Aware & Memory-Guarded Watchdog:** Adds `±0.4°C` slope damping, `20 s` adjustment cooldown, `25 s` post-inference thermal grace, a **`2.0 GiB` unified-memory OOM safety guard** (pauses idle mining if any Spark's `MemAvailable < 2.0 GiB`), **SSH ControlMaster multiplexing** (eliminates ~25K fresh SSH handshakes/day), **testnet2 V4 inference gateway + bridge self-healing**, and live `dsfront` + `vision_encoder` health reporting in `pearl_watchdog_status.json`.
  - **Reconnect Share Buffering (`peryn-gateway.py`):** Buffers valid shares for up to `4 s` across transient pool EOF failovers/reconnects (with block-height staleness check) instead of immediately dropping them as `pool disconnected`, plus `420 s` read timeout aligned to Pearl's `194 s` block time.
- **`sparkDash` History & Live Activity Polish ([`patches/sparkdash-pearl/`](patches/sparkdash-pearl/)):**
  - Deduplicates persisted 5-minute history buckets by timestamp, tracks live `idleIters` & `inferCalls` activity accurately, and adds unit test coverage across `test_pearl_watchdog.py` (7/7), `test_peryn_gateway.py` (4/4), and `pearlMining.test.js`.

---

## [0.3.1] — 2026-12-22

### Changed — Closed-Loop Temperature-Target Profiles & `sparkDash` UI Polish
- **Temperature-First Closed-Loop Controller ([`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py), [`pearl-ctl.sh`](pearl-ctl.sh)):**
  - Replaced fixed-% profiles with **closed-loop `°C` thermal targets** that automatically ramp power up when GPUs have cool headroom, hold steady inside a `[target - 2°C, target + 1°C]` zero-oscillation deadband, and proportionally cool down when the hottest Spark exceeds target:
    - **`off`**: Idle mining off (`0%`, inference PoUW only)
    - **`low`**: Holds hottest Spark **`≤ 62°C`** (auto-tunes `0–50%`, crit `74°C`)
    - **`med` ★ *(Recommended)***: Holds hottest Spark **`≤ 70°C`** (auto-tunes `0–85%`, crit `80°C`)
    - **`high`**: Holds hottest Spark **`≤ 78°C`** (auto-tunes `0–100%`, crit `84°C`)
  - Watchdog wakes within `< 0.5 s` on profile/slider changes for instant response.
- **`sparkDash` Thermal Profile Cards + Live Projected Earnings ([`patches/sparkdash-pearl/`](patches/sparkdash-pearl/)):**
  - Added live **projected net earnings (`+$X.XX/d · +$XX/mo`)** after electricity cost directly onto each `Off / Low / Med ★ / High` card (fully integrated with `p`-key anonymize mode).
  - Removed redundant `%` preset chips, updated the preview panel to show the active **`Thermal Target ≤ XX°C`**, and added instant mtime-aware click sync in `pearlMining.js` so clicking any profile immediately updates every panel on the page with zero lag.
  - Dragging the power slider remains available as an optional **Manual % Override** (still protected by the `84°C` critical safety cutoff).

---

## [0.3.0] — 2026-12-22

### Added — Maximum Hashrate, Turnkey Thermal Profiles & Self-Healing Watchdog
- **+10.6% Higher Live 4-Spark Idle Hashrate (`267.9 → 296.4 T-MAC/s` = `592.9 TOP/s` V3 Mainnet):**
  - Implemented a **2-stream ping-pong async idle pipeline** (`idle_prep_st` + `st` with double-buffered A-slots and `ev_a_ready`/`ev_gemm_done` events) in [`pearl/src/pearl_runtime.cpp`](pearl/src/pearl_runtime.cpp) for **both V3 INT7 and V4 FP8**, overlapping `fill + Merkle + seed + noise` behind the active Tensor Core GEMM with zero per-iteration `cudaStreamSynchronize` stalls (`+7.7%` better cluster Watt efficiency: `0.790 → 0.851 T-MAC/s per W`).
  - Default `PEARL_IDLE_M=4096` for higher E2E GEMM amortization (`start.sh`, `pearl.conf.example`).
- **Memory Trim (`L=0..19` Active Layers) & `-10.1 s` Faster `c=4` Batched Mixed Decode** *(audit note: historical 1-shot `121.1 tok/s` raw 64K decode was inflated by `drafts/step` `2.58 → 2.93` while TTFT slowed `+8.5%`; true `C=1` Pearl overhead is `+3.3%` `ms/step` / `-3.2%` Norm tok/s; see [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md))*:
  - Trimmed unused CED-skipped `L=20..39` layers (`PEARL_REGISTER_LATE_LAYERS=0`, registering 200 active `L=0..19` FP8 layers/Spark while retaining **100% of dense FP8 prefill FLOPs = `311.88 TF` on 83.6K prompts**), reclaiming `~0.7–1.0 GiB` unified memory per Spark.
  - Added `PEARL_DECODE_MAX_M=12` (mines single-user & small-batch `R = 4, 8, 12` CUDA-graph steps while letting `c=4+` `R >= 16` batches fly on stock GEMV), slashing `c=4` high-util mixed median TTLT from **`44.5 s → 34.4 s` (`-10.1 s`, `-22.6%`)** while keeping `358.5 TF` mined.
- **Per-Rank Thermal Guard + Lightweight `pearl-watchdog.py` Daemon & Turnkey `off / low / med / high` Profiles:**
  - Fixed the hot-cluster imbalance where faster-boosting Sparks (`spark-3`/`spark-4` at `2405 MHz` vs `spark-1/2` at `2185 MHz`) hit `82.4°C / 80 W` while `rank 0` regulated only its own power. Every rank now enforces its own `PEARL_MAX_TEMP_C` guard independently without stalling cooler Sparks (`spark-3` dropped `-13°C` to `69.5°C` on `med`).
  - Added [`scripts/pearl-watchdog.py`](scripts/pearl-watchdog.py) (`--install-systemd` for `pearl-watchdog.service`) + unit suite [`scripts/test_pearl_watchdog.py`](scripts/test_pearl_watchdog.py) + `./pearl-ctl.sh profile <off|low|med|high>` (`med` = `45%` Recommended sweet spot: `144.7 T-MAC/s`, `211 W`, `63–71°C`), featuring `±5°C` hysteresis thermal backoff/recovery, manual-slider non-interference, and non-invasive gateway self-healing (restarts wedged gateway without restarting the 106 GiB LLM engine).
  - Added `PEARL_IDLE_RESUME_MS=250` agentic turn-gap hysteresis, `PEARL_STALE_JOB_TIMEOUT_S=180` runtime stale-job auto-pause, and tightened `scripts/peryn-gateway.py` silent-hang timeout from `240 s → 120 s`.
- **New Benchmark Artifacts & Visual:** `assets/v03-hashrate-and-thermals.svg`, `benchmarks/e2e_1024_v03_fp8_mining.json`, `benchmarks/v03_c4_mixed_check.json`, `benchmarks/v03_idle_profile_sweep.json`.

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
- **CUDA-Graph-Native Decode-Time FP8 PoUW:** Single-CTA double-buffered `cp.async` `k_decode_prep_a_fp8` + `BM=16, BN=128, BK=64` `k_pearl_decode_16x128x64` (`50.2–73.9 µs`, `142–209 GB/s` eff., 100% verified by Rust `zk-pow`) captured directly inside Mia's speculative decode CUDA graphs (`PEARL_DECODE_LAYER_STRIDE=2`, exact `(R % 4) == 0`), adding `0.94–2.01 TF` per 1,024-token response (`17.8×` on minimal prompts; 1-shot raw decode read `116–128 tok/s`; verified 10-repeat `C=1` hardware step overhead is `+3.3%` to `+4.2%` `ms/step`).
- **Faster Blackwell `sm_121a` Kernels:** Zero-DRAM-round-trip `launch_prequant_row_fp8_merkle` (`K=1280, 2048, 5120`) and double-buffered `cp.async` `k_noisy_quant_sm121_impl` (`+38%` on `wq_a`, `85.3–96.8 TF/s`/Spark on `TOA wq_b`, `82.6 TF/s`/Spark on `wo_b`).
- **Concurrent Saturation & 4-Spark NVML Power A/B Benchmarks:** [`scripts/bench_concurrent_saturation.py`](scripts/bench_concurrent_saturation.py), [`benchmarks/e2e_concurrent_v02_mining_{on,off}.json`](benchmarks/e2e_concurrent_v02_mining_on.json), plus full Plonky2/Starky ZK-STARK proof verification (`test_pearl_v4_e2e --zk`).
- **Turnkey `sparkDash` Pearl Mining Patch:** Sanitized patch bundle in [`patches/sparkdash-pearl/`](patches/sparkdash-pearl/) with live power slider, testnet-FP8 vs mainnet-INT7 split, live CoinMarketCap pricing, electricity cost net-out, and `p`-key anonymize mode.
- **New Visuals:** `assets/v02-tflops-and-overhead.svg`, `assets/concurrent-saturation-and-power.svg`, `assets/daily-yield-economics-4x-spark.svg`.

---

## [0.1.0] — 2026-12-22

### Added
- Initial public release of `pearl_dgx_mining` for 4× NVIDIA DGX Sparks (`GB10`, `sm_121a`) serving `DeepSeek-V4.1-Flash-1214` (TP=4 switchless 200GbE RoCE ring).
- Custom pure-CUDA SM121 V3 INT7 (`~320 T-MAC/s` cluster) and V4 FP8 (`~590 TF/s` cluster) idle kernels with overdamped NVML PI power controller (`0%..100%` live-adjustable, `< 2 ms` preemption).
- Tensor Core MXFP8 `k_noisy_quant_sm121` peel (`30×–97×` kernel speedup), 1-warp/row zero-SMEM prequant, fused dual-root BLAKE3 Merkle trees, and zero-sync/zero-alloc inference hot path (`100` FP8 layers/Spark = `9.9%` dense FP8 attention coverage, `30.44 TF` on 82K prompts; historical 1-shot `+0.04%` TTFT / `-1.4%` TTLT vs Stock Mia mixed `[AI]` prefill opts and `drafts/step` `2.58 → 2.81` variance; see [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)).
- ARMv9 native Rust `zk-pow` FFI staticlib (`pearl-proof-bridge/`) and zero-dependency `scripts/peryn-gateway.py` Stratum → Pearl JSON-RPC 2.0 gateway with failover and persistent share accounting.
