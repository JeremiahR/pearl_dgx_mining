# `pearl_dgx_mining` Benchmarks — `v0.9.2` Same-Engine Actively-Mining Overhead & Historical Progression

*Default benchmark standard: [`DEFAULT_BENCHMARK.md`](DEFAULT_BENCHMARK.md). Reproduce every table below directly from committed JSON traces via **`python3 scripts/report_release_overhead.py --strict-tf`**. Zero `0 TF` / unmined rows are included in headline mining tables.*

## 0. Latest `v0.9.2` Live (`PEARL_DECODE_MINE=0`) — Strictly vs. Same-Engine Best Non-Mining (`Mia v1.9.1 + ds41-fast Tier A` OFF)

*Every row compares the exact same `v0.9.2` binary ON vs OFF on isolated `:8899` (`--disk-gib 0 --session-gib 0`, `idle = 0%`, `reused = 0`, 100% Plonky2 ZK bit-exact). Pure decode-only benchmarks (`0 TF`) are omitted (`PEARL_DECODE_MINE=0` skips memory-bound output decode at `0.00 ms` tax while keeping `98.1%` of real-world inference PoUW FLOPs from input prefill).*

| Actively Mining Benchmark (4× DGX Spark) | Best Non-Mining (`OFF`) | **`v0.9.2` Pearl ON** | Overhead & Extra Wait | Mined (`TF`) | **Paid / Hr of Wait** |
|---|---:|---:|---:|---:|---:|
| **4K Cold Input Prefill** | `13,303 ptok/s` (`402 ms`) | **`12,109 ptok/s`** (`434 ms`) | **`+8.0%`** (`+32 ms`) | `10.9 TF` | `$0.10/hr` |
| **8K Cold Input Prefill** | `13,568 ptok/s` (`698 ms`) | **`12,520 ptok/s`** (`749 ms`) | **`+7.4%`** (`+52 ms`) | `25.5 TF` | `$0.15/hr` |
| **16K Cold Input Prefill** | `13,907 ptok/s` (`1.27 s`) | **`13,139 ptok/s`** (`1.34 s`) | **`+5.5%`** (`+71 ms`) | `50.9 TF` | `$0.21/hr` |
| **32K Cold Input Prefill** | `14,339 ptok/s` (`2.38 s`) | **`13,791 ptok/s`** (`2.47 s`) | **`+3.9%`** (`+92 ms`) | `131.3 TF` | **`$0.42/hr`** |
| **64K Cold Input Prefill** | `6.72 s` (`14,293` peak) | **`6.99 s`** (`13,726` peak) | **`+4.0%`** (`+267 ms`) | `246.8 TF` | **`$0.27/hr`** |
| **32K Mixed (`C=1`, +512 out)**‡ | `8.01 s` (`3.42 s` TTFT) | **`8.18 s`** (`3.57 s` TTFT) | **`+2.1%` wall** (`+170 ms`) | `170.7 TF` | **`$0.30/hr`** |
| **92K Frozen Code TTFT** | `6.73 s` (`13,773 ptok/s`) | **`7.05 s`** (`13,152 ptok/s`) | **`+4.72%`** (`+318 ms`) | **`345.2 TF`** | **`$0.32/hr`** |
| **92K Full Turn (+1k out)**‡ | `15.97 s` | **`16.27 s`** | **`+1.90%`** (`+303 ms`) | **`345.2 TF`** | **`$0.34/hr`** |
| **8× Concurrent Mixed (`16K+512`)**‡ | `79.33 s` (`51.6 tok/s`) | **`82.51 s`** (`49.7 tok/s`) | **`+4.01%`** (`+3.18 s`) | `685.6 TF` (`8.3 TF/s`) | `$0.06/hr` |
| **8× 64K Input Burst (`8×92K`)** | `53.89 s` (`13,767 ptok/s`) | **`57.40 s`** (`12,926 ptok/s`) | **`+6.51%`** (`+3.51 s`) | **`2,761.6 TF`** (`48.1 TF/s`) | **`$0.23/hr`** |
| **4× Exclusive V4 Idle** | — | **`702.3 TF/s`** | `0 ms` (idle only) | `702.3 TF/s` | **`$0.21/hr`** gross |
| **Real 6-Day History (`1.53B` in / `9.5M` out)**†‡ | `28.24 hrs` active | **`28.33 hrs`** active†‡ | **`+4.1%` PF / `+0.32%` total** (**`+5.4 min`** / 6d) | **`267,697 TF`** (`98.1%`) | **`$0.24/hr`** |

### Historical Release Progression (`v0.3.4 → v0.9.2`, Each Strictly vs. Its Own Same-Session OFF)

| Release | 92K TTFT | 64K Prefill | C=8 64K Burst | C=8 Mixed | Output Decode | **6-Day Weighted (As Shipped)** | **6-Day Weighted (Prefill-Only)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v0.3.4`** *(3-stage TMA)* | `+7.13%` | — | `+5.37%` | `+6.06%` | `+3.35%` *(mined)* | **`+3.64%`** | **`+0.55%`** |
| **`v0.5.0`** *(Mia v1.7)* | — | `+18.29%` | — | — | `+1.88%` *(mined)* | **`+3.14%`** | **`+1.41%`** |
| **`v0.6.0`** *(SM121 pass)* | `+7.92%` | `+11.14%` | `+7.81%` | `+8.07%` | `+3.59%` *(mined)* | **`+3.92%`** | **`+0.61%`** |
| **`v0.7.0`** *(cat4 + L2PF)* | `+10.17%` | `+3.45%` | `+6.63%` | `+6.64%` | `+2.36%` *(mined)* | **`+2.96%`** | **`+0.78%`** |
| **`v0.8.0`** *(Quad BLAKE3)* | `+7.68%` | `+5.13%` | `+6.22%` | `+3.54%` | `+2.95%` *(mined)* | **`+3.31%`** | **`+0.59%`** |
| **`v0.9.0/1`** *(Tier A)* | `+5.67%` | `+1.76%` | `+6.20%` | `+4.88%` | `+3.95%` *(mined)* | **`+4.08%`** | **`+0.44%`** |
| **`v0.9.2`** *(Wave A+B, `DECODE=0`‡)* | **`+4.72%`** | **`+3.97%`** | **`+6.51%`** | **`+4.01%`** | *off (`0 TF`)*‡ | **`+0.33%`** (`-92%`) | **`+0.33%`** (`-25%` vs v0.9.1) |

*†6-Day profile saved in [`dgx_6day_traffic_profile.json`](dgx_6day_traffic_profile.json) (`Dec 19–25`: `1,529.3M` input @ `94.83%` cached = `79.0M` uncached + `9.52M` output @ `105.9 tok/s` avg). Raw `v0.9.2` traces: [`v092_ds41fast_sparkdash_ai_off.json`](v092_ds41fast_sparkdash_ai_off.json), [`v092_ds41fast_sparkdash_pearl_on.json`](v092_ds41fast_sparkdash_pearl_on.json), [`v092_ds41fast_c1c8_ai_off.json`](v092_ds41fast_c1c8_ai_off.json), [`v092_ds41fast_c1c8_pearl_on.json`](v092_ds41fast_c1c8_pearl_on.json), [`v092_bench_infer_breakdown_ws0.txt`](v092_bench_infer_breakdown_ws0.txt).*

---

## Prior Baseline Archive (`v0.9.1` Live Overhead vs. Fastest Non-Mining Codebase)

**Engine:** `v0.9.0` / `v0.9.1` (`[PEARL]` upstream `miner-optimizations@14db064a` + `[AI]` `knapcio/ds41-fast` Tier A zero-repack patch, `binary_sha256: 495e2c1e98201529`, **3/3 greedy `temp=0` SHA-256 bit-exact match** vs Stock Mia `v1.7` OFF) · **Baseline Rule:** Every row compares Pearl ON against the **fastest non-mining codebase we have for that exact workload** (`best(ds41-fast Tier A OFF, Stock Mia v1.7 OFF)` — tagged in column 2 so no `[AI]` speedup ever masks Pearl mining cost) · **Cluster:** 4× NVIDIA DGX Spark (`GB10`, `sm_121a`), switchless 200GbE RoCE ring, uniform `2190 MHz`, `idle = 0%`, `--disk-gib 0` (`reused = 0`) · **Pricing Basis:** **30-day average `$1.61/PRL`** (`$1.6094`, `2026-11-23..2026-12-23`, `105.09 E-MAC/s`, `$0.0819 / 1M TF`, mainnet-equivalent for V4 FP8).

*Note: Only workloads where Pearl inference mining is actively running are included below (high-batch decode runs above `PEARL_DECODE_MAX_M=12` where decode mining steps aside are omitted).*

---

## 1. Prefill — Where 99.8% of Inference Mining Revenue Comes From

*Live `v0.9.1` (`[PEARL]+[AI]` ON) vs. fastest non-mining baseline per row (same-session isolated `:8899`, raw traces: [`v090_sparkdash_mia_v17_off.json`](v090_sparkdash_mia_v17_off.json), [`v090_ds41fast_sparkdash_ai_off.json`](v090_ds41fast_sparkdash_ai_off.json), [`v090_ds41fast_sparkdash_pearl_on.json`](v090_ds41fast_sparkdash_pearl_on.json), [`v090_c1c8_mia_v17_off.json`](v090_c1c8_mia_v17_off.json), [`v090_ds41fast_c1c8_ai_off.json`](v090_ds41fast_c1c8_ai_off.json), [`v090_ds41fast_c1c8_pearl_on.json`](v090_ds41fast_c1c8_pearl_on.json)):*

| Workload | Fastest Non-Mining Baseline | `v0.9.1` Live (Pearl ON) | Overhead (`%` & Time) | User Perception | Mined (`TF`) | **Revenue / Hr of Wait** |
|---|---:|---:|---:|---|---:|---:|
| **`4K` Cold Prefill** | `12,297 ptok/s` (`436 ms`) *(`ds41-fast` OFF)* | `11,755 ptok/s` (`450 ms`) | **`-4.4%`** (`+14.4 ms`) | Imperceptible | `16.1 TF` | **`$0.33/hr`** |
| **`8K` Cold Prefill** | `12,877 ptok/s` (`736 ms`) *(Mia `v1.7` OFF)* | `12,432 ptok/s` (`761 ms`) | **`-3.5%`** (`+24.9 ms`) | Imperceptible | `20.4 TF` | **`$0.24/hr`** |
| **`16K` Cold Prefill** | `13,046 ptok/s` (`1.36 s`) *(`ds41-fast` OFF)* | `12,336 ptok/s` (`1.43 s`) | **`-5.4%`** (`+71.1 ms`) | Imperceptible | `50.9 TF` | **`$0.21/hr`** |
| **`32K` Cold Prefill** | `13,169 ptok/s` (`2.59 s`) *(`ds41-fast` OFF)* | `12,536 ptok/s` (`2.72 s`) | **`-4.8%`** (`+125 ms`) | Imperceptible | `117.0 TF` | **`$0.28/hr`** |
| **`64K` Cold Prefill** | `12,018 ptok/s` (`5.55 s`) *(Mia `v1.7` OFF)* | `11,565 ptok/s` (`5.77 s`) | **`-3.8%`** (`+216 ms`) | Barely noticeable | `274.6 TF` | **`$0.38/hr`** |
| **`92K` Frozen Code (TTFT)** | `7.62 s` *(`ds41-fast` OFF)* | `8.06 s` | **`+5.7%`** (`+432 ms`) | Slight beat before reply | `345.8 TF` | **`$0.24/hr`** |
| **`128K` Cold Prefill** | `11,511 ptok/s` (`11.49 s`) *(Mia `v1.7` OFF)* | `11,052 ptok/s` (`11.96 s`) | **`-4.0%`** (`+476 ms`) | Half-second extra pause | `480.4 TF` | **`$0.30/hr`** |
| **`256K` Cold Prefill *(n=1)*** | `11,088 ptok/s` (`23.74 s`) *(Mia `v1.7` OFF)* | `11,091 ptok/s` (`23.74 s`) | **`+0.0%`** (`-5.2 ms`, *single sample*) | Within run noise (`n=1`) | `977.7 TF` | *(`n=1`, `<0 ms`)* |
| **`C=8` `64K` Prefill Burst** | `12,938 ptok/s` (`57.34 s` wall) *(`ds41-fast` OFF)* | `12,183 ptok/s` (`60.89 s` wall) | **`+6.2%` wall** (`+3.55 s`), `+6.2%` med TTFT (`+2.0 s`) | Slight extra queue time | `2,761.6 TF` (`45.4 TF/s`) | **`$0.23/hr`** |
| **`C=8` Mixed (`16K+512`)** | `76.59 s` (`53.5 tok/s`) *(Mia `v1.7` OFF)* | `83.11 s` (`49.3 tok/s`) | **`+8.5%` wall** (`+6.52 s`) | Noticeable on saturated batch | `689.2 TF` (`8.3 TF/s`) | **`$0.03/hr`** |

---

## 2. Decode — Active Decode Mining Rows Only (Where Latency Exists, Revenue Is Near-Zero)

| Workload | Fastest Non-Mining Baseline | `v0.9.1` Live (Pearl ON) | Overhead (`%` & Time) | User Perception | Mined (`TF`) | **Revenue / Hr of Wait** |
|---|---:|---:|---:|---|---:|---:|
| **`92K` `C=1` Decode (1,024 tok)** | `102.9` norm (`27.51 ms/step`) *(`ds41-fast` OFF)* | `98.6` norm (`28.70 ms/step`) | **`+4.3%` step** (`+371 ms` / 1k tok) | Indistinguishable (`~100 tok/s`) | `0.55 TF` | **`$0.0004/hr`** |
| **`×1` Prose (`temp=1.0`)** | `85.9 tok/s` (`133 ms` TTFT) *(`ds41-fast` OFF)* | `86.7 tok/s` (`130 ms` TTFT) | **`+1.0%`** (`-0.06 s` / 512 tok, *`temp=1` noise*) | Indistinguishable | `0.24 TF` | *(`<0 ms`)* |
| **`×2` Prose** | `123.7 tok/s` (`63.4`/str) *(`ds41-fast` OFF)* | `119.0 tok/s` (`61.0`/str) | **`-3.8%`** (`+0.32 s` / 512 tok) | Indistinguishable | `0.44 TF` | **`$0.0004/hr`** |
| **`×4` Prose** | `173.1 tok/s` (`45.8`/str) *(`ds41-fast` OFF)* | `166.5 tok/s` (`44.8`/str) | **`-3.8%`** (`+0.26 s` / 512 tok) | Indistinguishable | `0.74 TF` | **`$0.0008/hr`** |
| **`×8` Prose** | `218.8 tok/s` (`30.6`/str) *(Mia `v1.7` OFF)* | `216.6 tok/s` (`30.6`/str) | **`-1.0%`** (`+0.01 s` / 512 tok) | Indistinguishable | `1.01 TF` | **`$0.05/hr`** |
| **`92K` `C=1` Full Request (TTLT)** | `17.55 s` *(`ds41-fast` OFF)* | `18.36 s` | **`+4.6%`** (`+803 ms` total) | Slight pause + identical stream | `345.8 TF` | **`$0.13/hr`** |

---

## 3. Standalone Mainnet V3 Idle Mining — Monthly Net Revenue & `v0.9.1` Boost (`$0.145/kWh`, `$1.61/PRL` 30d avg)

*Between prompts, `v0.9.1`'s warp-specialized persistent `PEARL_V3_WS=1` kernel lifts directly measured `75 W` Mode B idle **`+11.6%`** (`259.6 → 289.59 T-MAC/s`) and **`+9.4%` `TOP/s/ΔW`** (`2.114 → 2.312`, `77.2°C` max) with `0 ms` inference wait ([`v090_mode_b_v3_ws_75w.json`](v090_mode_b_v3_ws_75w.json)):*

| Power Profile | Active Rate (`T-MAC/s`) | Power (`ΔW` vs quiet) | **18h/day Net / Mo** *(Gross − Elec)* | **18h Net Boost vs Prior** | **24/7 Net / Mo** *(Gross − Elec)* |
|---|---:|---:|---:|---:|---:|
| **`med ≤ 70°C` *(Recommended, proj. `+9.4%` eff.)\**** | `207.9` *(was `190.1`)* | `263.4 W` (`+213.1 W`) | **`+$49.56/mo`** (`$66.24 − $16.69`) | **`+$5.67/mo` (`+12.9%`)** | **`+$66.08/mo`** (`$88.32 − $22.25`) |
| **`high 75 W` *(Measured Mode B, `v0.9.1` vs `v0.5.0`)*** | **`289.59`** *(was `259.6`)* | `290.6 W` (`+251.1 W`) | **`+$72.61/mo`** (`$92.27 − $19.66`) | **`+$8.55/mo` (`+13.4%`)** | **`+$96.81/mo`** (`$123.03 − $26.21`) |
| **`high 75 W` *(vs `v0.3.x` Pre-TMA `230.6`)*** | **`289.59`** *(was `230.6`)* | `290.6 W` (`+251.1 W`) | **`+$72.61/mo`** (`$92.27 − $19.66`) | **`+$18.09/mo` (`+33.2%`)** | **`+$96.81/mo`** (`$123.03 − $26.21`) |

*\*`high 75 W` (`289.59 T-MAC/s`) is directly measured across 5 repeats. `med ≤ 70°C` applies the conservative `+9.4%` `TOP/s/ΔW` V3_WS efficiency lift to the same `213.1 W` thermal envelope (the original `190.1 T-MAC/s` `med` run was pre-TMA `v0.3.1`; at full `v0.9.1` `2.312 TOP/s/ΔW`, `med` scales up to `~246 T-MAC/s` = `+$61.80/mo` net @ 18h/day).*

### Practical Takeaway
- **Prefill mining (`$0.21–$0.38/hr` of wait, free at `256K`):** Even against our fastest non-mining codebase on every row, prefill wait-pay still beats standalone `75 W` idle (`$0.17/hr` gross) while adding only `+14–432 ms` interactively on `4K–92K` prompts.
- **Decode mining (`$0.0003–$0.0008/hr` of wait):** Contributes `<0.2%` of total `TF` while adding ~half of `92K`'s total request latency (`+371 ms` of `+803 ms`). Setting `PEARL_DECODE_MINE=0` keeps **99.8% of the revenue** and lifts full `92K` request wait-pay from **`$0.13/hr` → `~$0.24/hr`**.

---

## Raw Traces & Reports in This Directory
- **Latest `v0.9.x` traces:** [`v090_mode_b_v3_ws_75w.json`](v090_mode_b_v3_ws_75w.json), [`v090_sparkdash_mia_v17_off.json`](v090_sparkdash_mia_v17_off.json), [`v090_sparkdash_pearl_on.json`](v090_sparkdash_pearl_on.json), [`v090_ds41fast_sparkdash_ai_off.json`](v090_ds41fast_sparkdash_ai_off.json), [`v090_ds41fast_sparkdash_pearl_on.json`](v090_ds41fast_sparkdash_pearl_on.json), [`v090_c1c8_mia_v17_off.json`](v090_c1c8_mia_v17_off.json), [`v090_c1c8_pearl_on.json`](v090_c1c8_pearl_on.json), [`v090_ds41fast_c1c8_ai_off.json`](v090_ds41fast_c1c8_ai_off.json), [`v090_ds41fast_c1c8_pearl_on.json`](v090_ds41fast_c1c8_pearl_on.json), [`v090_test_v3_e2e.txt`](v090_test_v3_e2e.txt), [`v090_test_v4_e2e_default.txt`](v090_test_v4_e2e_default.txt), [`v090_bench_infer_breakdown_ws0.txt`](v090_bench_infer_breakdown_ws0.txt)
- **Full `v0.9.0` attribution report (Pure-`[PEARL]` vs `[AI]` vs Combined):** [`../docs/releases/v0.9.0.md`](../docs/releases/v0.9.0.md)
- **10-repeat 6-build baseline audit:** [`goal10_6way_report.md`](goal10_6way_report.md)
- **30-day average `PRL` pricing & TEE snapshots:** [`prl_price_30d.json`](prl_price_30d.json), [`tee_prices_live.json`](tee_prices_live.json)
