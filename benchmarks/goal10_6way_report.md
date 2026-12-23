# Strictly Apples-to-Apples 6-Build Benchmark Report (`pearl_dgx_mining`)

- **Frozen Prompt Pack:** `mia_canonical_v1` (SHA-256 `435493710f73abc8`, 64K SHA-256 `16e878d6ecc72b2f`, pinned commit `54ec3b3`)
- **Targets (Same Session, `:8899`, `--session-gib 0 --disk-gib 0`, `temperature=0`, `idle=0%` in Mode A, 100% identical frozen prompts):** `stock_mia` (Baseline AI, bin `f16445d3e31f293b`) · `pearl_ctrl_tma0` (Pearl Baseline, bin `fe7e73589e681628`) · `pearl_opt_only` ([PEARL] Only, bin `fe7e73589e681628`) · `pearl_opt_off` (Pearl Binary OFF (0 TF), bin `fe7e73589e681628`) · `pearl_plus_ai_turbo` ([PEARL]+[AI], bin `fe7e73589e681628`) · `full_opt_mining_off` ([AI] Only (0 TF), bin `fe7e73589e681628`)

## Feature Attribution Grid (`[PEARL]` vs `[AI]`)

| Feature | Type | `1. stock_mia` | `2. pearl_no_opt` | `3. pearl_opt_only` | `4. pearl_opt_off` | `5. full_opt_mining_on` | `6. full_opt_mining_off` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Binary | — | Stock `40M` | Pearl `70M` | Pearl `70M` | Pearl `70M` | Pearl `70M` | Pearl `70M` |
| Pearl V4 FP8 Inference PoUW (`200` layers) | **`[PEARL]`** | OFF | ON | ON | OFF (`0 TF`) | ON | OFF (`0 TF`) |
| Pearl V3/V4 3-Stage TMA 2D (`PEARL_TMA=1`) + Fused Merkle + 4-Warp BLAKE3 | **`[PEARL]`** | OFF | OFF (`TMA=0`) | **ON** | OFF (`0 TF`) | **ON** | OFF (`0 TF`) |
| Blackwell TMA 2D/4D Prefill & Wide-64 + 48-SM Gate (`DSGB10_PF_TMA=1`) | **`[AI]`** | OFF | OFF | OFF | OFF | **ON** | **ON** |
| Prefill Stream Overlap (`PF_SH_OVERLAP=1`, `PF_IDX_OVERLAP=1`) | **`[AI]`** | OFF | OFF | OFF | OFF | **ON** | **ON** |
| Wide-64 `C=8` Unlock + Batched Certified FP8 Head (`CERT_BATCH=1`, `WIDE_HEAD=1`, `BATCH_MAX_STEP_US=0`, `BATCH_EXACT=0`) | **`[AI]`** | OFF | OFF | OFF | OFF | **ON** | **ON** |
| 48-SM `sparse_attn` Wave Sizing (`DSGB10_ATTN_WAVE=1`) | **`[AI]`** | OFF | OFF | OFF | OFF | **ON** | **ON** |
| Switchless Ring 4-Chunk Cut-Through (`RING_TURBO=1`) + 0-ULP `GEMV_ROOFLINE=2` | **`[AI]`** | OFF | OFF | OFF | OFF | **ON** | **ON** |

_Note: Stateful cross-session `SAM v2` (`DSGB10_COPY_SAM=2`) and cold SSD `E8` spill (`DSGB10_SPILL_E8=1`) are kept OFF in this 10-repeat identical-prompt Mode A matrix so repeats 2–10 cannot memorize repeat 1's output._

## Table 1 — Mode A: Inference (Duplex) Mode (`idle = 0%`, Greedy `temp = 0`)

| Workload | Target | Category | Ptok | TTFT ms (ΔStock) | TTLT ms (ΔStock) | Decode tok/s (ΔStock / ΔCtrl) | ms/step (ΔStock / ΔCtrl) | Drafts/step | **Norm tok/s*** | TF Mined (PF+Dec) | FP8 Calls (PF/Dec) | Power (W) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `64k_code_frozen` | **stock_mia** | Baseline AI | 92732 | 7864.6 (7847.4–7872.3) | 17954 (17936–17962) | 101.41 (101.27–101.48) | 27.87 (27.85–27.90) | 1.82 | **101.19** | 0.00 (0.0+0.00) | 0/0 | 146.73 |
| ↳ | **pearl_ctrl_tma0** | Pearl Baseline | 92732 | 8526.0 (8516.9–8541.8) (+8.4%) | 18412 (17257–18889) (+2.6%) | 103.50 (98.76–117.17) (+2.1% / +0.0%) | 29.03 (28.40–31.18) (+4.2% / +0.0%) | 2.00 (1.81–2.65) ⚠ | **97.15 (-4.0%)** | 345.75 (345.2+0.55) | 1740/1423 | 147.43 |
| ↳ | **pearl_opt_only** | [PEARL] Only | 92732 | 8425.3 (8412.3–9316.3) (+7.1%) | 18305 (17618–19535) (+2.0%) | 103.50 (99.59–111.32) (+2.1% / +0.0%) | 28.80 (27.99–29.80) (+3.3% / -0.8%) | 1.98 (1.78–2.31) ⚠ | **97.92 (-3.2%)** | 345.84 (345.2+0.64) | 1740/1640 | 150.17 |
| ↳ | **pearl_opt_off** | Pearl Binary OFF (0 TF) | 92732 | 7940.8 (7923.1–7955.1) (+1.0%) | 17999 (17987–18011) (+0.3%) | 101.72 (101.60–101.80) (+0.3% / -1.7%) | 27.78 (27.76–27.81) (-0.3% / -4.3%) | 1.82 | **101.50 (+0.3%)** | 0.00 (0.0+0.00) | 0/0 | 149.03 |
| ↳ | **pearl_plus_ai_turbo** | [PEARL]+[AI] | 92732 | 8470.8 (8462.9–8484.0) (+7.7%) | 18854 (18842–18879) (+5.0%) | 98.50 (98.32–98.63) (-2.9% / -4.8%) | 29.34 (29.30–29.39) (+5.3% / +1.1%) | 1.89 ⚠ | **96.12 (-5.0%)** | 345.85 (345.2+0.61) | 1740/1570 | 149.61 |
| ↳ | **full_opt_mining_off** | [AI] Only (0 TF) | 92732 | 7882.0 (7866.7–7885.8) (+0.2%) | 18186 (18159–18198) (+1.3%) | 99.27 (99.12–99.40) (-2.1% / -4.1%) | 28.71 (28.67–28.75) (+3.0% / -1.1%) | 1.85 | **98.24 (-2.9%)** | 0.00 (0.0+0.00) | 0/0 | 149.61 |

_*`Norm tok/s` = `StockMia_tok_per_step / (target_ms_per_step / 1000)` — compares pure hardware step speed independent of speculative draft luck. `⚠` marks `|Δdrafts/step| > 0.05`._

### Mode A — Concurrent Workloads (`idle = 0%`, Frozen Prompts, Verified `reused = 0` Cold)

| Workload | Target | Category | Wall (s) | Prefill ptok/s (ΔStock / ΔCtrl) | Agg ctok/s (ΔStock / ΔCtrl) | Stream tok/s | Med TTFT (ms) | Batch ms/step | Rows/step | Useful TF/s | Useful TF/s/W | Power (W) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c1_mixed_32k_512` | **stock_mia** | Baseline AI | 8.68 (8.66–8.72) | 5280 (5258–5292) | **58.97 (58.73–59.11)** | 107.81 (107.23–108.39) | 3942 (3933–3952) | — | — | 0.00 | — | 146.28 |
| ↳ | **pearl_ctrl_tma0** | Pearl Baseline | 9.11 (9.10–9.14) | 5032 (5014–5036) (-4.7% / +0.0%) | **56.20 (56.01–56.25) (-4.7% / +0.0%)** | 105.71 (104.93–106.00) | 4273 (4262–4281) | — | — | 18.78 (18.71–18.80) | 0.12935 | 145.17 |
| ↳ | **pearl_opt_only** | [PEARL] Only | 9.49 (9.19–9.51) | 4830 (4822–4987) (-8.5% / -4.0%) | **53.95 (53.86–55.70) (-8.5% / -4.0%)** | 96.94 (96.76–102.67) | 4221 (4212–4229) | — | — | 18.03 (18.00–18.61) | 0.1237 | 145.76 |
| ↳ | **pearl_opt_off** | Pearl Binary OFF (0 TF) | 8.71 (8.69–8.74) | 5265 (5243–5275) (-0.3% / +4.6%) | **58.81 (58.56–58.92) (-0.3% / +4.6%)** | 108.14 (107.35–108.54) | 3980 (3977–3987) | — | — | 0.00 | — | 148.0 |
| ↳ | **pearl_plus_ai_turbo** | [PEARL]+[AI] | 9.40 (9.39–9.42) | 4877 (4864–4884) (-7.6% / -3.1%) | **54.48 (54.33–54.55) (-7.6% / -3.1%)** | 99.19 (98.80–99.39) | 4246 (4239–4254) | — | — | 18.20 (18.14–18.22) | 0.12399 | 146.76 |
| ↳ | **full_opt_mining_off** | [AI] Only (0 TF) | 8.83 (8.82–8.89) | 5190 (5158–5197) (-1.7% / +3.1%) | **57.97 (57.61–58.05) (-1.7% / +3.1%)** | 104.65 (103.61–104.93) | 3950 (3939–3958) | — | — | 0.00 | — | 148.03 |
| `c8_mixed_16k_512` | **stock_mia** | Baseline AI | 80.58 (77.33–82.38) | 2296 (2246–2393) | **50.83 (49.72–52.97)** | 40.16 (37.84–40.88) | 45308 (41116–47203) | — | — | 0.00 | — | 131.65 |
| ↳ | **pearl_ctrl_tma0** | Pearl Baseline | 85.64 (81.60–89.94) | 2160 (2057–2267) (-5.9% / +0.0%) | **47.83 (45.54–50.20) (-5.9% / +0.0%)** | 33.92 (31.24–36.43) | 47896 (43828–51072) | — | — | 8.07 (7.68–8.47) | 0.06302 | 128.08 |
| ↳ | **pearl_opt_only** | [PEARL] Only | 85.47 (82.26–90.00) | 2165 (2056–2249) (-5.7% / +0.2%) | **47.92 (45.51–49.79) (-5.7% / +0.2%)** | 34.34 (30.58–37.72) | 47750 (42488–51191) | — | — | 8.09 (7.68–8.40) | 0.06289 | 128.59 |
| ↳ | **pearl_opt_off** | Pearl Binary OFF (0 TF) | 80.49 (77.12–82.11) | 2299 (2253–2399) (+0.1% / +6.4%) | **50.89 (49.88–53.11) (+0.1% / +6.4%)** | 39.59 (36.64–40.37) | 45150 (39947–46880) | — | — | 0.00 | — | 133.35 |
| ↳ | **pearl_plus_ai_turbo** | [PEARL]+[AI] | 85.19 (83.80–89.81) | 2172 (2060–2208) (-5.4% / +0.5%) | **48.08 (45.61–48.88) (-5.4% / +0.5%)** | 34.96 (28.91–37.42) | 47816 (46483–51494) | — | — | 8.11 (7.70–8.25) | 0.0623 | 130.22 |
| ↳ | **full_opt_mining_off** | [AI] Only (0 TF) | 79.11 (75.89–83.87) | 2339 (2206–2438) (+1.9% / +8.2%) | **51.77 (48.84–53.97) (+1.9% / +8.2%)** | 41.98 (38.28–44.88) | 44413 (39432–46825) | — | — | 0.00 | — | 136.42 |
| `c8_prefill_64k_1` | **stock_mia** | Baseline AI | 59.24 (59.19–59.26) | 12523 (12518–12533) | **0.14 (0.13–0.14)** | 297.96 (275.67–334.35) | 39030 (38988–39057) | — | — | 0.00 | — | 213.35 |
| ↳ | **pearl_ctrl_tma0** | Pearl Baseline | 63.54 (63.45–64.56) | 11675 (11491–11692) (-6.8% / +0.0%) | **0.13 (0.12–0.13) (-7.1% / +0.0%)** | 314.32 (277.62–346.42) | 41863 (41818–42677) | — | — | 43.43 (41.59–43.90) | 0.20531 | 211.53 |
| ↳ | **pearl_opt_only** | [PEARL] Only | 62.42 (62.38–62.45) | 11885 (11880–11893) (-5.1% / +1.8%) | **0.13 (-7.1% / +0.0%)** | 307.44 (288.36–335.94) | 41131 (41098–41183) | — | — | 44.13 (43.73–45.01) | 0.20777 | 212.41 |
| ↳ | **pearl_opt_off** | Pearl Binary OFF (0 TF) | 59.36 (59.30–59.42) | 12498 (12484–12511) (-0.2% / +7.1%) | **0.13 (-7.1% / +0.0%)** | 309.38 (274.80–335.98) | 38166 (38117–38198) | — | — | 0.00 | — | 213.67 |
| ↳ | **pearl_plus_ai_turbo** | [PEARL]+[AI] | 61.88 (61.84–62.76) | 11988 (11821–11996) (-4.3% / +2.7%) | **0.13 (-7.1% / +0.0%)** | 312.20 (273.51–339.34) | 39781 (39733–40656) | — | — | 44.62 (43.60–44.66) | 0.20848 | 214.03 |
| ↳ | **full_opt_mining_off** | [AI] Only (0 TF) | 58.91 (58.85–58.94) | 12594 (12587–12606) (+0.6% / +7.9%) | **0.14 (+0.0% / +7.7%)** | 300.65 (289.05–337.88) | 38810 (38762–38836) | — | — | 0.00 | — | 213.07 |
| `c8_distinct_code` | **stock_mia** | Baseline AI | 17.21 (17.17–17.32) | 10 (10–10) | **237.93 (236.46–238.61)** | 32.16 (31.77–32.40) | 551 (521–668) | 63.11 (62.86–63.49) | 15.7 (15.5–15.8) | 0.00 | — | 113.16 |
| ↳ | **pearl_ctrl_tma0** | Pearl Baseline | 17.16 (17.07–17.40) | 10 (10–10) (+0.0% / +0.0%) | **238.69 (235.37–240.02) (+0.3% / +0.0%)** | 31.98 (31.76–32.30) | 554 (539–667) | 62.95 (62.36–63.99) | 15.6 (15.4–15.8) | 0.02 (0.01–0.02) | 0.00015 | 113.25 |
| ↳ | **pearl_opt_only** | [PEARL] Only | 17.19 (17.04–19.49) | 10 (9–11) (+0.0% / +0.0%) | **238.33 (210.14–240.43) (+0.2% / -0.2%)** | 31.97 (28.06–32.41) | 557 (528–669) | 63.25 (62.66–72.16) | 15.7 (15.6–15.8) | 0.02 (0.01–0.10) | 0.00016 | 113.97 |
| ↳ | **pearl_opt_off** | Pearl Binary OFF (0 TF) | 17.22 (17.16–17.46) | 10 (10–10) (+0.0% / +0.0%) | **237.90 (234.61–238.70) (-0.0% / -0.3%)** | 32.05 (31.82–32.39) | 551 (536–648) | 63.29 (63.16–63.71) | 15.7 (15.6–15.8) | 0.00 | — | 113.94 |
| ↳ | **pearl_plus_ai_turbo** | [PEARL]+[AI] | 14.06 (13.89–15.23) | 13 (12–13) (+21.9% / +21.9%) | **291.38 (269.01–294.83) (+22.5% / +22.1%)** | 39.28 (36.22–39.83) | 553 (542–674) | 89.21 (87.26–96.74) | 28.9 (28.2–29.6) | 0.02 (0.02–0.02) | 0.00016 | 118.78 |
| ↳ | **full_opt_mining_off** | [AI] Only (0 TF) | 14.13 (13.87–14.33) | 13 (13–13) (+21.0% / +21.0%) | **289.85 (285.87–295.39) (+21.8% / +21.4%)** | 38.99 (38.63–39.71) | 537 (524–645) | 89.14 (86.90–91.27) | 28.6 (27.6–29.8) | 0.00 | — | 117.94 |

## Table 2 — Mode B: Standalone Idle V3 Mining (0 Inference Traffic, Exact 75 W Cap, 10 Repeats)

| Target | Category | Power Cap | Live V3 T-MAC/s (Δ vs Ctrl) | Equivalent TOP/s | Cluster Power (W) | Max Temp (°C) | **TOP/s per W** | **TOP/s per ΔW** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **stock_mia** | Baseline AI | N/A | 0.0 (no miner) | 0.0 | ~40 W | ~50°C | 0.000 | 0.000 |
| **pearl_ctrl_tma0** | Pearl Baseline | 75 W | **230.6 (217.1–235.3) ±6.9** | **461.2 (434.1–470.7)** | 281.6 (273.1–299.9) | 82.0 (79.0–82.9) | **1.595 (1.560–1.695)** | **1.861 (1.798–1.980)** |
| **pearl_opt_only** | [PEARL] Only | 75 W | **259.6 (240.5–266.3) ±9.3 (+12.6%)** | **519.2 (481.0–532.6)** | 277.7 (273.4–300.8) | 83.0 (80.7–84.6) | **1.821 (1.759–1.904) (+14.1%)** | **2.114 (2.038–2.221)** |

## Table 3 — Mode C: Live Between-Request Gap Mining (`75 W` Idle V3 ON During 10 s Gaps vs Mode A `idle = 0%`)

| Workload | Mode | TTFT ms (Δ vs idle=0%) | TTLT / Wall | Decode / Agg tok/s | ms/step (Δ) | Gap Idle V3 (T-MAC/s) | Gap Idle TF | Useful FP8 TF | Total Cluster Power (W) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `64k_code_frozen` | Mode A (`idle=0%`) | 8470.8 (8462.9–8484.0) | 18854 (18842–18879) ms | 98.50 (98.32–98.63) | 29.34 (29.30–29.39) | 0.0 | 0.0 | 345.8 (345.7–370.8) | 149.61 |
| ↳ | **Mode C (`75W` gaps)** | **7733.0 (7717.0–7745.3) (-8.7%)** | 17103 (16367–17595) ms | 109.45 (103.79–118.34) | 26.88 (26.29–28.53) (-8.4%) | **294.6 (292.7–296.4)** | **0.0 (0.0–5233.7)** | 345.7 (345.6–345.9) | 132.7 |
| `c1_mixed_32k_512` | Mode A (`idle=0%`) | 4246.4 (4238.8–4254.4) | 9.40 (9.39–9.42) s | 54.48 (54.33–54.55) | — | 0.0 | 0.0 | 171.0 (170.9–171.0) | 146.76 |
| ↳ | **Mode C (`75W` gaps)** | **3880.1 (3866.8–3883.9) (-8.6%)** | 8.26 (8.20–8.67) s | 61.98 (59.05–62.46) | — (—) | **290.5 (255.4–297.8)** | **5009.4 (4472.8–5625.1)** | 171.0 (170.9–171.0) | 247.26 |
| `c8_distinct_code` | Mode A (`idle=0%`) | 552.5 (541.5–674.4) | 14.06 (13.89–15.23) s | 291.38 (269.01–294.83) | 89.21 (87.26–96.74) | 0.0 | 0.0 | 0.3 (0.2–0.4) | 118.78 |
| ↳ | **Mode C (`75W` gaps)** | **558.7 (545.7–577.2) (+1.1%)** | 14.06 (13.87–14.28) s | 291.38 (286.79–295.22) | 88.72 (86.02–90.02) (-0.5%) | **282.7 (252.4–296.8)** | **4948.9 (4683.9–5262.3)** | 0.3 (0.2–0.4) | 207.75 |
_Note on Mode C `64k_code_frozen` / `c1_mixed_32k_512` (`-8.7%` TTFT & `-8.4%` ms/step vs Mode A on the exact same `dsgb10_rank` process): verified via in-engine `cudaEventElapsedTime` (`rank.0.log`: `layers 0-19` `8365 → 7614 ms`, `1`-row decode `20.09 → 18.19 ms`, `4`-chunk `32k` `4156 → 3782 ms`) while executing the identical `1740` FP8 prefill calls (`345.2 TF`). On DGX Spark (GB10 unified SoC), running `75 W` idle V3 GEMM bursts (`peak 331.9 W`) during the `10 s` gaps warms the SoC / LPDDR5X DVFS state compared to cold `C=1` inference (`~150 W`), making gap-mined requests run faster than cold Mode A._

### Key Pairwise Attribution Summary (10-Repeat Medians)

- **Binary Overhead Proof (`4 vs 1` — Pearl binary OFF vs Stock Mia):** 64K TTFT `+1.0%` · 64K ms/step `-0.3%` · C=8 Prefill `-0.2%` · C=8 Code `-0.0%` (bit-for-bit identical 64K output SHA-256 across all 10/10 repeats!)
- **Pure `[PEARL]` Opt Speedup (`3 vs 2` — Pearl TMA/BLAKE3 vs Unoptimized Pearl):** 64K TTFT `-1.2%` · 64K ms/step `-0.8%` · C=8 Prefill `+1.8%` · Standalone Idle V3 (`75 W`) `+12.6%` T-MAC/s (`+14.1%` TOP/s/W)
- **Unconfounded Pearl Mining Overhead (`3 vs 4` / `3 vs 1` — Pearl-Only Opts vs Mining OFF):** 64K TTFT `+6.1%` / `+7.1%` · 64K ms/step `+3.7%` / `+3.3%` · C=8 Prefill `-4.9%` / `-5.1%` · C=8 Code `+0.2%` / `+0.2%`
- **Pure General `[AI]` Speedup Mia Can Adopt (`6 vs 1` — Full Opts Mining OFF vs Stock Mia):** 64K TTFT `+0.2%` · 64K ms/step `+3.0%` *(unreleased C=1 decode flags — disabled in prod `start.sh`)* · C=8 Mixed `+1.9%` · C=8 Prefill `+0.6%` · **C=8 Distinct Code `+21.8%`**
- **Pearl Mining Overhead on Optimized AI (`5 vs 6` — Full Opts Mining ON vs OFF):** 64K TTFT `+7.5%` · 64K ms/step `+2.2%` · C=8 Prefill `-4.8%` · C=8 Code `+0.5%`
- **Net End-to-End Result (`5 vs 1` — Full Stack Mining ON vs Stock Mia):** 64K TTFT `+7.7%` · 64K ms/step `+5.3%` · C=8 Prefill `-4.3%` · **C=8 Distinct Code `+22.5%`** (while mining `345.8 TF`/req on 64K & `44.6 TF/s` on C=8 prefill on `testnet2`; Mode B/C Idle V3 mines `mainnet`!)

*Plain-English guide & honest weaknesses summary: [`docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md`](../docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).*

**Audit Check:** prompt_sha256=MATCH · prompt_tokens=EXACT MATCH · cold_reused=0 (ALL COLD) · ⚠ drafts/step drift (>0.05) flagged on: `64k_code_frozen` (pearl_ctrl_tma0): Δdrafts/step=+0.18, `64k_code_frozen` (pearl_opt_only): Δdrafts/step=+0.16, `64k_code_frozen` (pearl_plus_ai_turbo): Δdrafts/step=+0.07 — use `ms/step` & `Norm tok/s` for fair hardware comparison.
