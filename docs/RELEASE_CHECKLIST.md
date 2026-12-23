# Point-Release Checklist (`pearl_dgx_mining`)

Every point release (`vX.Y.Z`) **must** follow this exact checklist so every milestone is easy to share, easy to understand in plain English, scientifically honest, and directly comparable against **Stock Mia**, **Binary OFF (`PEARL_ENABLE=0`)**, and **all prior releases**.

See **[`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md)** for the reporting standard (why raw `tok/s` without `ms/step` & `drafts/step` is invalid, and why `[PEARL]` optimizations must be measured separately from `[AI]` optimizations).

## Official North-Star Release KPIs
Track and chart all KPIs on every release where inference or mining kernels change (using **frozen static prompts**, **`--session-gib 0 --disk-gib 0`**, **`reused = 0`**, **1 warmup + 10 timed repeats**, reporting **medians + min–max ranges + stddev**):
0. **End-to-End Mining Overhead (`% TTFT`, `% ms/step`, `% Norm tok/s`, `% Wall Time` vs Stock Mia AND vs Binary OFF):**
   - Always report **`TTFT`** (draft-independent prefill), **`ms/step`**, **`drafts/step`** (explicitly flag `⚠` if `|Δdrafts/step| > 0.05`), and **`Norm tok/s`** (`StockMia_tok_per_step ÷ target_ms_per_step`). **Never claim a decode speedup from raw `tok/s` if `ms/step` regressed.**
   - Always separate **`[PEARL]`** changes from **`[AI]`** changes (6-build attribution matrix) and verify Binary-OFF (`PEARL_ENABLE=0`) bit-exact output SHA-256 parity with Stock Mia.
1. **`C=1` Decode Speed (`ms/step` & `Norm tok/s`):** Frozen `64k_code_frozen` (`mia_canonical_v1.json`, `sha256=435493710f73abc8`, `92,732` prompt tokens, `max_tokens=1024`, `temperature=0`). Stock Mia baseline: **`27.87 ms/step`**, **`1.82` drafts/step**, **`101.19` Norm tok/s**, **`7864.6 ms` TTFT**.
2. **`C=8` Multi-User Throughput (`ctok/s` & `ptok/s`):** Frozen `c8_distinct_code`, `c8_mixed_16k_512`, and `c8_prefill_64k_1` (tagged `[PEARL]` vs `[AI]`).
3. **Useful vs Useless Hashrate (with Network Labels!):**
   - **Useful Duplex (`V4 FP8`, label `testnet2` until mainnet activation):** `TF` per 64K prompt & sustained `TF/s` on `c8_prefill_64k_1`.
   - **Useless Standalone Idle (`V3 INT7`, `mainnet`):** 10-repeat steady-state `75 W`-cap `T-MAC/s` & `TOP/s` (measured strictly between inference requests, zero traffic). Clearly label any single-GPU kernel microbenchmark ceilings separately — never mix them onto the same axis as live 4-Spark cluster runs.
4. **4-Spark Cluster Power Draw (`Watts`) & Peak Temp (`°C`):** Mode A inference workloads and Mode B `75 W` sustained idle (noting whether `pearl-watchdog.py` was active).
5. **Hashrate per Watt (BOTH Useful & Useless, Separate Units!):**
   - **Useful (Duplex `V4 FP8`, `testnet2`):** `TF/s per Total W` (and integrated `Wh` / `J/TF` when measuring energy crossover).
   - **Useless (Standalone Idle `V3 INT7`, `mainnet`):** `TOP/s per Total W` and `TOP/s per ΔW` (10-repeat medians).

---

## Required Steps Per Point Release

1. **Verify & Commit Raw Benchmarks (`benchmarks/`):**
   - Run [`scripts/bench_mia_vs_latest.py`](../scripts/bench_mia_vs_latest.py) on isolated `:8899` (`--session-gib 0 --disk-gib 0 --no-cold-prefix`, `10` repeats) against frozen [`benchmarks/frozen_prompts/mia_canonical_v1.json`](../benchmarks/frozen_prompts/mia_canonical_v1.json), verifying `prompt_sha256`, `prompt_tokens=92732`, `reused=0`, and `PEARL_ENABLE=0` in `rank.0.log` for OFF baselines. Commit all raw JSON traces under [`benchmarks/`](../benchmarks/).
   - When introducing multiple `[AI]` flags, **ablate each flag individually** so a `C=8` win cannot hide a `C=1` regression.
   - Run all unit tests (`python3 -m unittest discover -s scripts -p "test_*.py" -v`, `python3 scripts/bench_mia_vs_latest.py --self-test`, `python3 scripts/fetch_prl_price.py --self-test`, `node --test patches/sparkdash-pearl/files/server/pearl/__tests__/pearlMining.test.js`) and CUDA/Rust consensus tests (`test_pearl_v3_e2e`, `test_pearl_v4_e2e --zk`) as applicable.
2. **Capture Live 30-Day Average `PRL` Price & Live TEE Pricing Snapshots (`benchmarks/prl_price_30d.json`, `benchmarks/tee_prices_live.json`):**
   - Run `python3 scripts/fetch_prl_price.py --out benchmarks/prl_price_30d.json --markdown` and `python3 scripts/fetch_tee_prices.py --out benchmarks/tee_prices_live.json --markdown` before building GitHub release notes and `docs/releases/vX.Y.Z.md`, and commit both updated JSONs.
   - **REQUIRED:** Whenever quoting USD mining revenue, profit, or per-workload (`TF` / `TF/s` / `T-MAC/s`) dollar estimates in release notes or charts, explicitly state that figures use the **30-day average `PRL` price** along with the **exact UTC date window (`YYYY-MM-DD..YYYY-MM-DD`)**, sample count, and live Peryn network hashrate/block reward from `benchmarks/prl_price_30d.json` (never cherry-pick intraday spot spikes, and clearly mark `V4 FP8` `TF` / `TF/s` USD figures as mainnet-parity estimates while on `testnet2`).
3. **Regenerate the Two Clean Progression Charts (`assets/release-progression.svg` & `assets/efficiency-progression.svg`):**
   - Update [`scripts/gen_release_charts.py`](../scripts/gen_release_charts.py) from the verified 10-repeat JSONs and run `python3 scripts/gen_release_charts.py`. Keep both charts airy and 3-second-readable (zero mixed axes, no raw-`tok/s` draft-luck claims, explicit `mainnet` vs `testnet2` labels).
4. **Write Dedicated Shareable Release Page (`docs/releases/vX.Y.Z.md`):**
   - **REQUIRED: Plain-English Interpretability Section** (*"What This Means in Plain English"*) AND an **"Honest Trade-Offs & Caveats"** section (overhead, determinism, thermals, network status, any regressions) linking [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).
   - Include embedded SVG chart(s), side-by-side 5-KPI tables vs Stock Mia & prior releases, the **30-day average `PRL` economics callout** (with exact UTC date window from `fetch_prl_price.py --markdown`), and exact reproduction commands.
   - Add the new release row to the master timeline in [`docs/releases/README.md`](releases/README.md).
5. **Update Top-Level Metadata & Publish:**
   - Bump [`VERSION`](../VERSION), update [`CHANGELOG.md`](../CHANGELOG.md) and [`README.md`](../README.md).
   - Commit cleanly, create an annotated tag (`git tag -a vX.Y.Z`), push `main` + tag to `origin`, publish a GitHub Release (`gh release create vX.Y.Z`) linking directly to `docs/releases/vX.Y.Z.md` and `assets/release-progression.svg`, and sync to `spark-1:~/code/fp8dgx4/`.
