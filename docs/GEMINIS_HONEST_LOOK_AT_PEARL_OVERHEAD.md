# Gemini's Honest Look at Pearl Overhead

*A plain-English breakdown of what Pearl mining actually costs on 4× NVIDIA DGX Spark (GB10), why our earlier benchmarks accidentally fooled us, what speculative decoding's `drafts/step` has to do with it, and where this project genuinely shines (and where it doesn't).*

**The short version:** Pearl inference mining overhead is **real — not zero, and definitely not "negative" — and it's also pretty small and easy to live with.** On a strict, 10-repeat, zero-cache, frozen-prompt apples-to-apples test against Stock Mia:

- **Prefill (`TTFT` on a 92,732-token codebase prompt):** **`+6.1%` to `+7.1%`** (~`0.56 s` extra on a `7.86 s` prefill) while mining **`345.8 TF`** of useful FP8 proofs.
- **Single-stream decode (`C=1`, normalized for draft luck):** **`+3.3%` slower per GPU step** (`101.2 → 97.9` normalized tok/s), **not** a speedup.
- **Heavy concurrent prefill (`C=8 × 64K`):** **`-5.1%` throughput** (`12,523 → 11,885 ptok/s`) while mining **`44.1 TF/s`** continuously.
- **Heavy concurrent coding (`C=8` distinct prompts):** **`~0.0%` overhead** (`237.9` vs `238.3 tok/s`).
- **When mining is turned OFF (`PEARL_ENABLE=0`):** **`0.0%` binary overhead** — our patched binary produces the **bit-for-bit identical output SHA-256** as Stock Mia across all 10/10 repeats (`-0.3%` `ms/step`, `0.0%` on `C=8`).
- **Between requests (Idle V3 mining at `75 W` cap):** Our Pearl-only kernel optimizations (`PEARL_TMA=1` + fused zero-DRAM Merkle + 4-warp BLAKE3) genuinely boost standalone V3 hashrate by **`+12.6%`** (`230.6 → 259.6 T-MAC/s`) and power efficiency by **`+14.1%`** (`1.595 → 1.821 TOP/s/W`).

All raw 10-repeat JSON traces and the full 6-build report live in [`benchmarks/goal10_6way_report.md`](../benchmarks/goal10_6way_report.md) and use the public frozen prompt pack [`benchmarks/frozen_prompts/mia_canonical_v1.json`](../benchmarks/frozen_prompts/mia_canonical_v1.json) (`sha256=435493710f73abc8`), so anyone with 4× DGX Sparks can re-run the exact same test.

---

## 1. How Speculative Decoding Works — and Why Raw `tok/s` Fooled Us

Before we froze the prompt and ran 10 repeats per build, some of our earlier runs made Pearl mining look like it had **"zero" or even "negative" overhead** (higher `tok/s` with mining ON than Stock Mia). That was an illusion caused by how **speculative decoding** works.

### What happens during normal vs. speculative decoding
1. **Prefill and decode happen strictly one after the other.** Prefill reads your whole prompt (e.g. 92,732 tokens), builds the KV cache, and emits Token #1 (`TTFT`). Speculative decoding hasn't even started yet — slowing down prefill does *not* give the drafter any "head start."
2. **Decode is memory-bandwidth bound.** At `C=1`, a single-token forward pass spends ~20 ms just reading DeepSeek's weights out of unified RAM (~50 tok/s). Once those weights are loaded, checking **4 tokens in parallel** only takes ~29 ms instead of `4 × 20 = 80 ms`.
3. **Every speculative decode step is a 3-step loop:**
   - **Draft (~1 ms):** A tiny drafter (DeepSeek's Multi-Token Prediction / MTP head + suffix matcher) guesses the next few tokens ahead — say `["def", " parse", "("]`.
   - **Verify (~28–29 ms, 1 GPU pass):** The full DeepSeek model checks all guessed tokens in parallel in a single forward pass.
   - **Accept + 1 bonus token (exact):** If the full model agrees with `"def"` and `" parse"`, disagrees on `"("`, and wants `"_json"` instead, we keep `"def"` and `" parse"` (`2` accepted drafts), throw away `"("`, and keep `"_json"` (the full model's own bonus token). One GPU pass just produced **`2 + 1 = 3` tokens** in `29 ms` (~103 tok/s).

That gives the exact formula for decode speed:

$$\text{Decode tok/s} = \frac{1 + \text{drafts/step}}{\text{ms/step} \;/\; 1000}$$

There are **two completely separate levers** in that fraction:
- **`ms/step`** (bottom) = **real GPU/kernel speed**.
- **`1 + drafts/step`** (top) = **draft acceptance / "draft luck"** — how predictable the exact generated phrasing happens to be.

### The butterfly effect that fooled raw `tok/s`
Look at what actually happened on our frozen `64k_code_frozen` prompt (`92,732` tokens, greedy `temperature = 0`):

| Build | Raw `tok/s` | `ms/step` (real GPU time) | `drafts/step` | **Normalized `tok/s`** (locked at `1.82` drafts/step) |
|---|---:|---:|---:|---:|
| **1. `stock_mia`** | `101.41` | `27.87 ms` | `1.82` | **`101.19`** |
| **2. `pearl_ctrl_tma0`** (unoptimized mining) | `103.50` (`+2.1%`!) | `29.03 ms` (`+4.2%` slower!) | `2.00` ⚠ | **`97.15` (`-4.0%`)** |
| **3. `pearl_opt_only`** (Pearl opts only) | `103.50` (`+2.1%`!) | `28.80 ms` (`+3.3%` slower!) | `1.98` ⚠ | **`97.92` (`-3.2%`)** |

If you only looked at **Raw `tok/s`**, it looked like turning on unoptimized mining somehow made the GPU **+2.1% faster** (`103.5` vs `101.4`).

Here is why that happened:
1. Pearl's FP8 mining GEMM accumulates floating-point math in a slightly different tile order than Stock Mia's cuBLAS kernel. That can shift a logit by **1 tiny bit** (e.g., `14.2031` vs `14.2032`).
2. On 99.9% of tokens, nothing changes. On **one near-tie token**, greedy `argmax` flips to a different valid word.
3. Once one word flips, the rest of the 1,024-token answer branches onto a slightly different wording. On this particular prompt, that alternate wording happened to have more predictable code boilerplate, so the drafter averaged **`2.00` drafts/step instead of `1.82`** (`+6.4%` more tokens per step).
4. That `+6.4%` random draft luck masked a real **`-4.0%` hardware slowdown** (`29.03 ms/step` vs `27.87 ms/step`). On a different prompt, the exact same 1-bit flip could just as easily drop `drafts/step` from `1.82 → 1.65` and look like a fake `-10%` regression.

**Takeaway:** Never judge engine or mining speed from raw `tok/s` alone when `drafts/step` moves by more than `±0.05`. Look at **`TTFT`** (draft-independent prefill), **`ms/step`**, and **`Norm tok/s`**.

---

## 2. Three Other Mistakes Our Earlier Benchmarks Made

Looking back honestly at our earlier `v0.2.x`–`v0.3.x` numbers, three methodological bugs inflated our early claims:

1. **Dynamic live-repo prompts:** Building `64k_code` from the live git working tree meant every commit shifted the prompt by a few tokens, sending speculative decoding down different branches between releases. *(Fixed: frozen static `mia_canonical_v1.json` with SHA-256 and exact `92,732`-token assertions.)*
2. **1-shot runs instead of repeats:** A single trial can swing ±15% on draft luck or a momentary pool/job refresh. *(Fixed: 1 warmup + 10 timed repeats of every metric, reporting medians, min–max ranges, and stddev.)*
3. **Mixing general `[AI]` speedups with `[PEARL]` mining cost:** If you turn on general DeepSeek optimizations at the same time as Pearl mining and compare against Stock Mia, the general AI speedups hide the mining overhead. *(Fixed: 6-build attribution matrix separating `[PEARL]`-only optimizations from `[AI]` optimizations, each tested with mining ON and OFF.)*

---

## 3. The Honest 6-Build Numbers (10 Repeats Each, Zero Cache, `reused = 0`)

Every build below ran on the exact same isolated `:8899` endpoint, `--session-gib 0 --disk-gib 0`, `temperature = 0`, `idle = 0%`, zero background traffic, and verified `reused_tokens = 0` on all 300 audited requests.

| Build | Mining? | `[PEARL]` Opts | `[AI]` Opts | 64K TTFT (ΔStock) | 64K `ms/step` (`Norm tok/s`) | `c8_prefill` (ptok/s) | `c8_distinct_code` (tok/s) | Useful FP8 Mined |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| **1. `stock_mia`** | OFF | OFF | OFF | `7865 ms` | `27.87 ms` (`101.2`) | `12,523` | `237.9` | `0 TF` |
| **2. `pearl_ctrl_tma0`** | ON | OFF (`TMA=0`) | OFF | `8526 ms` (`+8.4%`) | `29.03 ms` (`97.2`, `-4.0%`) | `11,675` (`-6.8%`) | `238.7` (`+0.3%`) | `345.8 TF` / `43.4 TF/s` |
| **3. `pearl_opt_only`** | ON | **ON** | OFF | `8425 ms` (`+7.1%`) | `28.80 ms` (`97.9`, `-3.2%`) | `11,885` (`-5.1%`) | `238.3` (`+0.2%`) | `345.8 TF` / `44.1 TF/s` |
| **4. `pearl_opt_off`** | OFF | Binary OFF | OFF | `7941 ms` (`+1.0%`) | `27.78 ms` (`101.5`, `+0.3%`) | `12,498` (`-0.2%`) | `237.9` (`-0.0%`) | `0 TF` |
| **5. `pearl_plus_ai_turbo`** | ON | **ON** | **ON** | `8471 ms` (`+7.7%`) | `29.34 ms` (`96.1`, `-5.0%`) | `11,988` (`-4.3%`) | **`291.4` (`+22.5%`)** | `345.9 TF` / `44.6 TF/s` |
| **6. `full_opt_mining_off`** | OFF | Binary OFF | **ON** | `7882 ms` (`+0.2%`) | `28.71 ms` (`98.2`, `-2.9%`) | **`12,594` (`+0.6%`)** | **`289.9` (`+21.8%`)** | `0 TF` |

### Standalone Idle V3 Mining (`75 W` Cap, 0 Inference Traffic, 10 Steady-State Repeats)
| Build | Live V3 `T-MAC/s` (min–max) | Equivalent `TOP/s` | Cluster Power | Max Temp | **`TOP/s` per Watt** |
|---|---:|---:|---:|---:|---:|
| **2. `pearl_ctrl_tma0`** (`PEARL_TMA=0`) | `230.6` (`217.1–235.3`) | `461.2` | `281.6 W` | `82.0°C` | `1.595` |
| **3. `pearl_opt_only`** (`PEARL_TMA=1`) | **`259.6` (`+12.6%`)** (`240.5–266.3`) | **`519.2`** | `277.7 W` | `83.0°C` | **`1.821` (`+14.1%`)** |

### Live Between-Request Gap Mining (Mode C: `75 W` Idle V3 ON in 10 s Gaps vs Mode A `idle = 0%`, Build 5)
- On **`c8_distinct_code`**, waking from `75 W` live idle mining added only **`+1.1%` TTFT** (`552.5 → 558.7 ms`) and **`0.0%` wall time** (`14.06 s` vs `14.06 s`, `291.38 tok/s`) while earning **`282.7 T-MAC/s`** (`4,949 TF` of mainnet V3 work per 10 s gap).
- On **`64k_code_frozen`** and **`c1_mixed_32k_512`**, Mode C actually ran **`-8.7%` faster TTFT / `-8.4%` faster `ms/step`** than Mode A on the exact same server process (`layers 0-19` dropped `8365 → 7614 ms` and `1`-row decode dropped `20.09 → 18.19 ms` in `rank.0.log` `cudaEventElapsedTime` while running the identical `1,740` FP8 mining calls). That isn't "mining magic" — on DGX Spark's GB10 unified SoC, running `75 W` GEMM bursts in the gaps (`peak 332 W`) warms the SoC / LPDDR5X DVFS state compared to cold low-power `C=1` inference (`~150 W`).

---

## 4. What Genuinely Works vs. Honest Weaknesses & Caveats

### What genuinely works well
1. **The overhead is real, and totally practical for daily use.** Paying ~`0.56 s` extra on a 92K-token prefill (`7.86 s → 8.43 s`), ~`3.3%` on `C=1` decode step time (`101.2 → 97.9` norm tok/s), and `~0.0%` on `C=8` concurrent coding in exchange for continuous FP8 inference PoUW (`44.1 TF/s` on heavy prefill) plus `~260 T-MAC/s` (`~520 TOP/s`) of mainnet V3 work during idle gaps is a very reasonable trade-off.
2. **Zero penalty when turned off.** `Build 4` vs `Stock Mia` proves our `70M` binary with `PEARL_ENABLE=0` is bit-for-bit identical in output and within noise on every workload.
3. **Our Pearl kernel optimizations (`v0.3.4`) are a clear win.** `PEARL_TMA=1` + fused zero-DRAM Merkle + 4-warp BLAKE3 gives **`+12.6%` idle V3 hashrate** and **`+14.1%` TOP/s/W** at the exact same `75 W` power cap, while trimming prefill mining overhead (`+8.4% → +7.1%` on 64K, `-6.8% → -5.1%` on `c8_prefill`).
4. **Wide-64 `C=8` coding (`+21.8%` to `+22.5%`) is a huge, verified AI speedup** (`237.9 → 291.4 tok/s`, jumping from `15.7 → 28.9 rows/step`), and `DSGB10_PF_TMA=1` + prefill stream overlap genuinely beats Stock Mia on `c8_prefill_64k_1` (`12,594` vs `12,523 ptok/s`).
5. **Real-world production cache & SAM wins (`v0.4.0`–`v0.4.1`):** Stateful cross-session `COPY_SAM` and cold SSD `SPILL_E8` were intentionally disabled in this identical-repeat benchmark (to prevent repeat 2 from memorizing repeat 1), so real multi-turn coding sessions with KV reuse get additional speedups on top of these cold-start numbers.

### Honest weaknesses, trade-offs & caveats
1. **Inference mining overhead is NOT zero.** On cold `C=1` prefill it costs `+6.1%` to `+7.1%`, on `C=1` decode it costs `+3.3%` (`ms/step`), and on `c1_mixed_32k_512` wall time it costs `+4.7%` to `+8.5%`. Anyone who needs absolute peak cold `C=1` latency should set `PEARL_INFER_MINE=0` (and keep idle V3 gap mining ON, which costs ~`1%` wake-up TTFT).
2. **FP8 inference mining breaks bit-for-bit greedy determinism.** With `PEARL_ENABLE=0`, output SHA-256 matches Stock Mia 10/10 times. With `PEARL_INFER_MINE=1`, tiny FP8 accumulation tie-breakers occasionally alter greedy output phrasing (same quality, different SHA-256).
3. **Our unreleased `C=1` decode swarm flags regressed `C=1` by `-2.9%`.** Comparing `Build 6` vs `Build 4` caught a `+0.93 ms/step` regression specifically on `2, 3, 5, 7`-row decode steps (`2-row: 23.1 → 24.0 ms`, `7-row: 36.0 → 39.0 ms`) from the unreleased decode-path flags (`GEMV_ROOFLINE=2` / `RING_TURBO=1` / `ATTN_WAVE=1` / `CERT=1`). Those flags are **not** enabled in production `start.sh` and must be ablated individually before any release.
4. **Thermal & power cost of `75 W` idle mining.** Standalone idle V3 mining draws `~278–282 W` across the 4-Spark cluster (vs `~40 W` completely quiet) and brings peak GPU temperatures to `82–83°C` under sustained 10-repeat load unless throttled by `pearl-watchdog.py` (which defaults to targeting `≤78°C` in production).
5. **Network status:** Idle V3 mining earns mainnet Pearl shares (`v3-int7`), while V4 FP8 inference mining currently submits proofs to **Pearl `testnet2`** (`v4-fp8` is not yet live on mainnet).
6. **Hardware & thermal variance:** Even with frozen prompts and `--session-gib 0 --disk-gib 0`, GB10 SoC boost clocks, thermal curves, and mainnet pool job refreshes introduce real cluster variance (e.g., 1 of 10 `pearl_opt_only` 64K reps hit `9316 ms` during a background V4 layer re-prep on job rotation, and Mode B `T-MAC/s` spans `±3–4%`). Always compare 10-repeat medians and ranges, never single runs.
