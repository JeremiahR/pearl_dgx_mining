# Point-Release Checklist (`pearl_dgx_mining`)

Every point release (`vX.Y.Z`) **must** follow this exact checklist so every milestone is easy to share, easy to understand in plain English, and directly comparable against Stock Mia, Mining-OFF, and all prior releases:

1. **Verify & Commit Raw Benchmarks (`benchmarks/`):**
   - Run clean, reproducible benchmarks (quiet-GPU microbenchmarks + isolated `:8899` A/B when touching inference) and commit raw JSON traces in [`benchmarks/`](../benchmarks/).
   - Run all unit tests (`test_pearl_watchdog.py`, `test_peryn_gateway.py`) and CUDA/Rust consensus tests (`test_pearl_v3_e2e`, `test_pearl_v4_e2e --zk`) as applicable.
2. **Update Multi-Release Progression Chart (`assets/release-progression.svg`):**
   - Add the new release's measured numbers to [`scripts/gen_release_charts.py`](../scripts/gen_release_charts.py) and re-run `python3 scripts/gen_release_charts.py` so the cross-release chart always shows **Stock Mia vs Optimized (OFF) vs every point release (ON)** side by side.
   - Add a dedicated release SVG chart in `assets/` whenever a release introduces a major new benchmark dimension.
3. **Write Dedicated Shareable Release Page (`docs/releases/vX.Y.Z.md`):**
   - **REQUIRED: Plain-English Interpretability Section** (*"What This Means in Plain English"*) right near the top — zero unexplained jargon, clearly explaining *what actually changed for a human user/operator*, *why the hardware behaved that way*, and *what tradeoffs exist*.
   - Include embedded SVG chart(s), side-by-side benchmark tables vs Stock Mia & previous releases, and exact reproduction commands.
   - Add the new release row to the timeline table in [`docs/releases/README.md`](releases/README.md).
4. **Update Top-Level Metadata & Publish:**
   - Bump [`VERSION`](../VERSION), update [`CHANGELOG.md`](../CHANGELOG.md) and [`README.md`](../README.md).
   - Commit cleanly, create an annotated tag (`git tag -a vX.Y.Z`), push `main` + tag to `origin`, publish a GitHub Release (`gh release create vX.Y.Z`) linking directly to `docs/releases/vX.Y.Z.md` and `assets/release-progression.svg`, and sync to `spark-1:~/code/fp8dgx4/`.
