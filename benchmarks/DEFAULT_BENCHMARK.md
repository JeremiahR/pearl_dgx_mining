# Default Benchmark Standard (`pearl_dgx_mining`)

This document defines the **default benchmark suite, execution guardrails, and standard report format** for every release of `pearl_dgx_mining` (starting with `v0.9.2`).

## 1. Non-Negotiable Measurement Rules

1. **Same-engine baseline only:** Always compare Pearl ON against the **exact same compiled binary** with mining toggled OFF (`PEARL_ENABLE=0`) in the same isolated `:8899` session. Never compare a newer engine's ON run against an older engine's OFF run.
2. **Zero `0 TF` padding:** Pure decode-only benchmarks (`0 TF` mined when `PEARL_DECODE_MINE=0`) are omitted from Table 1 (verify `0.00%` wall delta separately, e.g. `c8_distinct_code`, and note it in the footnote).
3. **Mandatory TF coverage audit:** Every ON run must verify full prefill PoUW coverage — specifically:
   - `92K Frozen Code` (`64k_code_frozen`) **>= 330 TF** (exact target `345.2 TF`)
   - `8x Concurrent Mixed` (`c8_mixed_16k_512`) **>= 600 TF** (exact target `685.6 TF`)
   - `8x 64K Input Burst` (`c8_prefill_64k_1`) **>= 2,600 TF** (exact target `2,761.6 TF`)
   - Passing `--strict-tf` to [`scripts/report_release_overhead.py`](../scripts/report_release_overhead.py) enforces these thresholds automatically.
4. **Input & Output tokens named separately:** Always report production traffic as **Input** (with prefix cache hit % and uncached input) and **Output** tokens separately using [`benchmarks/dgx_6day_traffic_profile.json`](dgx_6day_traffic_profile.json).
5. **Two historical 6-day weighted columns:** Always report both **`6-Day Weighted (As Shipped)`** and **`6-Day Weighted (Prefill-Only)`** across `v0.3.4 -> latest` so prefill kernel gains remain apples-to-apples regardless of `PEARL_DECODE_MINE`.
6. **Zero disk/session cache reuse:** Isolated `:8899` benchmark runs MUST pass `--disk-gib 0 --session-gib 0` (`reused = 0`, `idle = 0%`, uniform `2190 MHz` clocks).
7. **100% Plonky2 ZK consensus:** Run `test_pearl_v4_e2e` and `test_pearl_v3_e2e` on every release before publishing numbers.

## 2. Safe Isolated `:8899` Cluster Execution Procedure

When taking down live `:8888` on `spark-1..4` for an isolated `:8899` A/B run:
1. **Stop BOTH watchdogs** before stopping `ds41f-1214.service` (and restore both in a `trap ... EXIT` handler):
   - `pearl-watchdog.service`
   - `spark-cluster-watchdog.timer` *(60s systemd timer that restarts `:8888` after 5 min if left enabled)*
2. Write multi-pass benchmark commands to `/tmp/run_default_bench.sh` on `spark-1` rather than piping via `ssh spark-1 'bash -s'` (internal `ssh` power probes drain stdin of `bash -s`).
3. Run the two suites back-to-back with the exact same binary (`OFF` then `ON`):
   - **SparkDash prefill/decode ladder:** `node scripts/bench_sparkdash_table.mjs` (`4K..64K` cold prefill + concurrency decode)
   - **Coding C=1..C=8 suite:** `python3 scripts/bench_coding_c1_c8.py` (`92K` frozen code TTFT/TTLT, `32K` mixed, `8x` mixed `16K+512`, `8x` `64K` burst)
   - **Exclusive 4x V4 idle:** standalone V4 FP8 exclusive idle measurement (`TF/s`)
4. Restore `ds41f-1214.service` (run `systemctl --user reset-failed ds41f-1214.service` first if needed), `pearl-watchdog.service`, and `spark-cluster-watchdog.timer`, then verify `http://127.0.0.1:8888/health == ok`.

## 3. Generate the Default Report

Reproduce the current default report (`v0.9.2`) anytime:

```bash
python3 scripts/report_release_overhead.py --strict-tf
```

Generate the identical default report for a new release (e.g. `v0.9.3`):

```bash
python3 scripts/report_release_overhead.py \
  --release v0.9.3 \
  --sparkdash-off benchmarks/v093_ds41fast_sparkdash_ai_off.json \
  --sparkdash-on  benchmarks/v093_ds41fast_sparkdash_pearl_on.json \
  --c1c8-off      benchmarks/v093_ds41fast_c1c8_ai_off.json \
  --c1c8-on       benchmarks/v093_ds41fast_c1c8_pearl_on.json \
  --idle-tfs      702.3 \
  --strict-tf
```

## 4. Standard Report Sections

Every release report and benchmark update uses these two exact tables:
1. **Table 1 — Benchmarks by Prompt Type** (`4K`, `8K`, `16K`, `32K`, `64K` Cold Input Prefill, `32K Mixed`, `92K Frozen Code TTFT`, `92K Full Turn`, `8x Concurrent Mixed`, `8x 64K Input Burst`, `4x Exclusive V4 Idle`, and **`Real 6-Day History (1.53B in / 9.5M out)`** with extra wait time and paid/hr of wait).
2. **Table 2 — Historical Release Progression (`v0.3.4 -> latest`)** with columns: `92K TTFT`, `64K Prefill`, `C=8 64K Burst`, `C=8 Mixed`, `Output Decode`, **`6-Day Weighted (As Shipped)`**, and **`6-Day Weighted (Prefill-Only)`**.
