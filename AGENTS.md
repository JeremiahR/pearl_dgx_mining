# Repository Guidelines (`pearl_dgx_mining`)

## Default Benchmark Standard
- The canonical benchmark suite and report format for every release is defined in [`benchmarks/DEFAULT_BENCHMARK.md`](benchmarks/DEFAULT_BENCHMARK.md) and generated via:
  ```bash
  python3 scripts/report_release_overhead.py --strict-tf
  ```
- **Always enforce:**
  1. Same-engine ON vs OFF comparison on isolated `:8899` (`--disk-gib 0 --session-gib 0`, `reused = 0`, `idle = 0%`).
  2. Omit `0 TF` unmined decode-only rows from Table 1 (never pad active mining tables with `0 TF` rows).
  3. Audit full TF coverage (`92K >= 330 TF`, `c8_mixed >= 600 TF`, `c8_prefill_64k_1 >= 2,600 TF`) using `--strict-tf`.
  4. Report Input and Output tokens separately against [`benchmarks/dgx_6day_traffic_profile.json`](benchmarks/dgx_6day_traffic_profile.json) and include **both** `6-Day Weighted (As Shipped)` and `6-Day Weighted (Prefill-Only)` in the historical progression table.

## Cluster Safety Guardrails (`spark-1..4`)
- Never restart or disrupt live `:8888` (`ds41f-1214.service`) without explicit user approval.
- Before any controlled `:8899` benchmark window on `spark-1`, stop **both** `pearl-watchdog.service` and `spark-cluster-watchdog.timer`, and restore both + `ds41f-1214.service` in a `trap ... EXIT` handler (`systemctl --user reset-failed ds41f-1214.service` before starting if needed).
- Write multi-pass remote benchmark scripts to `/tmp/run_*.sh` on `spark-1` instead of piping through `ssh spark-1 'bash -s'` (nested `ssh` power probes consume stdin).
- Keep `merkle_close_1tree_cta`, `merkle_reduce_{4,8}_cg`, and `merkle_parent_pair` marked `__noinline__` in `pearl/src/pearl_ops.cu` to avoid multi-minute `cicc` compile hangs.
