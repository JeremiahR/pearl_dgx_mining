# Point-Release Checklist (`pearl_dgx_mining`)

Every point release (`vX.Y.Z`) **must** follow this exact checklist so every milestone is easy to share, easy to understand in plain English, and directly comparable against **Stock Mia**, **Mining-OFF**, and **all prior releases**.

## Official North-Star Release KPIs
Track and chart all KPIs on every release where inference or mining kernels change:
0. **End-to-End Mining Overhead (`% TTFT` & `% TTLT` vs Stock Mia; `% Wall Time` vs Mining OFF)** — Featured front-and-center in the top KPI strip so first-token latency (`TTFT`) and full-response completion (`TTLT`) overhead are both transparent at a glance.
1. **`C=1` Decode Speed (`tok/s`)** — Single-user interactive responsiveness (`64K+ Code` 1,024-token decode vs Stock Mia `118.0` & Opt OFF `117.2`).
2. **`C=8` Multi-User Throughput (`ctok/s` mixed & `ptok/s` prefill)** — Concurrent agent-fleet capacity (`c8_mixed_16k_512` & `c8_prefill_32k_16`).
3. **Useful vs Useless Hashrate** — Duplex FP8 PoUW (`TF` per 64K prompt & sustained `TF/s`) AND Standalone Idle (`T-MAC/s` V3 live & `TF/s` V4 kernel ceiling).
4. **4-Spark Cluster Power Draw (`Watts`)** — Quiet idle, `c=1`, `c=8` mixed, and `c=8` prefill average & peak Watts.
5. **Hashrate per Watt (BOTH Useful & Useless!)**:
   - **Useful (Duplex):** `TF/s per ΔW` (incremental Watt above pure inference — marginal PoUW efficiency) **and** `TF/s per Total W` (dual-purpose system efficiency).
   - **Useless (Standalone Idle):** `T-MAC/s per Total W` (and `per ΔW`) for V3 mainnet, and `TF/s per ΔW` (`= 1 / (J/TF)`) for V4 FP8.

---

## Required Steps Per Point Release

1. **Verify & Commit Raw Benchmarks (`benchmarks/`):**
   - Run clean, reproducible benchmarks (quiet-GPU microbenchmarks + isolated `:8899` A/B when touching inference) and commit raw JSON traces in [`benchmarks/`](../benchmarks/).
   - Run all unit tests (`test_pearl_watchdog.py`, `test_peryn_gateway.py`) and CUDA/Rust consensus tests (`test_pearl_v3_e2e`, `test_pearl_v4_e2e --zk`) as applicable.
2. **Regenerate the Two Clean Progression Charts (`assets/release-progression.svg` & `assets/efficiency-progression.svg`):**
   - Update [`scripts/gen_release_charts.py`](../scripts/gen_release_charts.py) with the new release's measured JSONs and run `python3 scripts/gen_release_charts.py`. Keep both charts airy and 3-second-readable (big numbers, 2 cards per image, zero mixed axes).
   - Add a dedicated release SVG chart in `assets/` whenever a release introduces a major new benchmark dimension.
3. **Write Dedicated Shareable Release Page (`docs/releases/vX.Y.Z.md`):**
   - **REQUIRED: Plain-English Interpretability Section** (*"What This Means in Plain English"*) right at the top — zero unexplained jargon, explaining what changed for a human user/operator, why the hardware behaved that way, and any tradeoffs.
   - Include embedded SVG chart(s), side-by-side 5-KPI tables vs Stock Mia & prior releases, and exact reproduction commands.
   - Add the new release row to the master timeline in [`docs/releases/README.md`](releases/README.md).
4. **Update Top-Level Metadata & Publish:**
   - Bump [`VERSION`](../VERSION), update [`CHANGELOG.md`](../CHANGELOG.md) and [`README.md`](../README.md).
   - Commit cleanly, create an annotated tag (`git tag -a vX.Y.Z`), push `main` + tag to `origin`, publish a GitHub Release (`gh release create vX.Y.Z`) linking directly to `docs/releases/vX.Y.Z.md` and `assets/release-progression.svg`, and sync to `spark-1:~/code/fp8dgx4/`.
