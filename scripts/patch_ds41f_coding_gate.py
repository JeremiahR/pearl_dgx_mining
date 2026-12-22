#!/usr/bin/env python3
"""Apply clean, idempotent Adaptive Coding Gate (DSGB10_ADAPTIVE_DRAFT=1) onto ds41f-engine.

Unlocks DRAFT_MAX=6..7 / DRAFT_MAXB=6..7 dynamically on hot coding/JSON/structured streaks while
capping cold high-entropy prose streaks at 3 drafts — 100% lossless and 100% TP=4 lockstep deterministic
(uses integer fixed-point EMA in thousandths of a token from broadcast SampleOut verdicts).

Hooks into:
  - engine/server/cmd.cpp   (AdaptiveDraftGate fixed-point EMA state machine in spec_loop & spec_batch_loop)
  - engine/model/spec.cu    (k_spec_dyn adaptive switch: 5-row DSpark on prose, 7-row DSpark on hot coding)

Zero overlap with scripts/patch_ds41f_sam.py (can be applied in either order).

Strictly gated by DSGB10_ADAPTIVE_DRAFT=1 (default 0 -> 0 overhead, bit-identical to upstream):
  DSGB10_DRAFT_MAX=7                # enable 7-row DSpark in solo spec_graph (existing engine knob)
  DSGB10_DRAFT_MAXB=7               # enable 7-row DSpark in batch spec_batch_graph (existing engine knob)
  DSGB10_ADAPTIVE_DRAFT=1           # enable adaptive acceptance-EMA coding gate (default 0)
  DSGB10_ADAPTIVE_HI_EMA=3.2        # accepted-drafts EMA to unlock hi_cap (6..7)
  DSGB10_ADAPTIVE_LO_EMA=1.2        # accepted-drafts EMA to cap prose to lo_cap (after 3 cold steps)
  DSGB10_ADAPTIVE_LO_CAP=3          # draft cap on cold prose streaks (2..5)
  DSGB10_ADAPTIVE_HI_CAP=7          # draft cap on hot coding streaks (5..7)
  DSGB10_ADAPTIVE_THRESH_SCALE=0.88 # gate threshold multiplier on hot coding streaks (0.50..1.20)
  DSGB10_ADAPTIVE_ALPHA=0.25        # EMA smoothing alpha (4-step response to code<->prose switches)

Usage:
  python3 scripts/patch_ds41f_coding_gate.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import sys
from pathlib import Path

MARKER = "DSGB10_ADAPTIVE_CODING_GATE_V1"


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str, dry_run: bool = False) -> str:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched ({marker})")
        return "skip"
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count == 0:
            raise RuntimeError(f"Anchor #{idx + 1} not found in {path}:\n{old[:260]}")
        if count > 1:
            raise RuntimeError(f"Anchor #{idx + 1} matched {count} times (ambiguous) in {path}:\n{old[:260]}")
        text = text.replace(old, new, 1)
    if dry_run:
        print(f"  [dry]  {path} ({len(replacements)} anchors verified for {marker})")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied for {marker})")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to derived ds41f-engine directory (containing engine/server/ and engine/model/)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    ds41f = Path(args.ds41f_dir).resolve()
    srv = ds41f / "engine" / "server"
    mdl = ds41f / "engine" / "model"
    for req in (srv / "cmd.cpp", mdl / "spec.cu"):
        if not req.is_file():
            raise SystemExit(f"ERROR: Missing {req}")

    if args.check:
        missing = [f.name for f in (srv / "cmd.cpp", mdl / "spec.cu") if MARKER not in f.read_text()]
        if missing:
            print(f"[unpatched] missing {MARKER} in: {', '.join(missing)}")
            sys.exit(1)
        print(f"[patched] all files carry {MARKER}")
        sys.exit(0)

    print(f"Patching Adaptive Coding Gate ({MARKER}) into {ds41f} ...")

    # 1. engine/server/cmd.cpp
    patch_file(
        srv / "cmd.cpp",
        [
            # 1a. Add AdaptiveDraftGate right after SpecRate::thresh()
            (
                "float SpecRate::thresh(const Cmd& c) const {\n"
                "  if (c.spec_gate != model::ops::kGateThresh) return (float)(tok / (ms > 0 ? ms : c.spec_row_ms[0]));\n"
                "  if (c.spec_thresh >= 0) return c.spec_thresh;\n"
                "  const double m = ms > 0 ? ms : c.spec_cost[0] + c.spec_cost[2];\n"
                "  return (float)(tok / m * c.spec_cost[1]);\n"
                "}\n\n"
                "namespace {",
                "float SpecRate::thresh(const Cmd& c) const {\n"
                "  if (c.spec_gate != model::ops::kGateThresh) return (float)(tok / (ms > 0 ? ms : c.spec_row_ms[0]));\n"
                "  if (c.spec_thresh >= 0) return c.spec_thresh;\n"
                "  const double m = ms > 0 ? ms : c.spec_cost[0] + c.spec_cost[2];\n"
                "  return (float)(tok / m * c.spec_cost[1]);\n"
                "}\n\n"
                "namespace {\n\n"
                "// DSGB10_ADAPTIVE_CODING_GATE_V1: 100% lossless, TP=4 deterministic integer fixed-point EMA coding gate.\n"
                "// Raises draft cap from 5 -> 7 automatically on hot coding/JSON/structured streaks (EMA >= 3.2 acc/step),\n"
                "// caps cold high-entropy prose streaks at lo_cap (3) after 3 cold steps, with instant full-accept escape.\n"
                "struct AdaptiveDraftKnobs {\n"
                "  bool on = false;\n"
                "  int hi_ema_m = 3200;     // 3.200 accepted drafts/step\n"
                "  int lo_ema_m = 1200;     // 1.200 accepted drafts/step\n"
                "  int lo_cap = 3;\n"
                "  int hi_cap = 7;\n"
                "  int alpha_m = 250;       // 0.250 EMA smoothing (4-step half-life)\n"
                "  float hot_scale = 0.88f; // threshold scale in hot coding tier (helps d6..d7 pass prose-trained cfmlp)\n"
                "  static const AdaptiveDraftKnobs& get() {\n"
                "    static const AdaptiveDraftKnobs k = [] {\n"
                "      AdaptiveDraftKnobs c;\n"
                "      auto env_i = [](const char* key, int d) {\n"
                "        const char* v = std::getenv(key);\n"
                "        return v && *v ? std::atoi(v) : d;\n"
                "      };\n"
                "      auto env_f = [](const char* key, float d) {\n"
                "        const char* v = std::getenv(key);\n"
                "        return v && *v ? (float)std::atof(v) : d;\n"
                "      };\n"
                "      c.on = env_i(\"DSGB10_ADAPTIVE_DRAFT\", 0) > 0;\n"
                "      c.hi_ema_m = std::clamp((int)(env_f(\"DSGB10_ADAPTIVE_HI_EMA\", 3.2f) * 1000.f + 0.5f), 1500, 6500);\n"
                "      c.lo_ema_m = std::clamp((int)(env_f(\"DSGB10_ADAPTIVE_LO_EMA\", 1.2f) * 1000.f + 0.5f), 300, c.hi_ema_m - 200);\n"
                "      c.lo_cap = std::clamp(env_i(\"DSGB10_ADAPTIVE_LO_CAP\", 3), 2, 5);\n"
                "      c.hi_cap = std::clamp(env_i(\"DSGB10_ADAPTIVE_HI_CAP\", (int)model::ops::kDrafts), 5, (int)model::ops::kDrafts);\n"
                "      c.alpha_m = std::clamp((int)(env_f(\"DSGB10_ADAPTIVE_ALPHA\", 0.25f) * 1000.f + 0.5f), 50, 500);\n"
                "      c.hot_scale = std::clamp(env_f(\"DSGB10_ADAPTIVE_THRESH_SCALE\", 0.88f), 0.50f, 1.20f);\n"
                "      return c;\n"
                "    }();\n"
                "    return k;\n"
                "  }\n"
                "};\n\n"
                "struct AdaptiveDraftGate {\n"
                "  int ema_m = 2500;  // neutral warmup seed (2.500)\n"
                "  int steps = 0;\n"
                "  int cold_streak = 0;\n"
                "  int last_acc = 0;\n"
                "  int last_ver = 0;\n"
                "  bool hot = false;\n"
                "  void init(double spec_tok, double spec_ms) {\n"
                "    if (spec_ms > 0.0) {\n"
                "      const double acc = std::max(0.0, spec_tok - 1.0);\n"
                "      ema_m = std::clamp((int)(acc * 1000.0 + 0.5), 0, 7000);\n"
                "      steps = 4;\n"
                "      const auto& k = AdaptiveDraftKnobs::get();\n"
                "      hot = (ema_m >= k.hi_ema_m);\n"
                "    } else {\n"
                "      ema_m = 2500, steps = 0, cold_streak = 0, last_acc = 0, last_ver = 0, hot = false;\n"
                "    }\n"
                "  }\n"
                "  void observe(int accepted, int verified) {\n"
                "    const auto& k = AdaptiveDraftKnobs::get();\n"
                "    if (!k.on || verified <= 0) return;\n"
                "    last_acc = accepted, last_ver = verified;\n"
                "    const int acc_m = std::clamp(accepted, 0, (int)model::ops::kDrafts) * 1000;\n"
                "    ++steps;\n"
                "    if (steps <= 4) {\n"
                "      ema_m = (steps == 1) ? acc_m : ((ema_m * (steps - 1) + acc_m + steps / 2) / steps);\n"
                "    } else {\n"
                "      ema_m = (ema_m * (1000 - k.alpha_m) + acc_m * k.alpha_m + 500) / 1000;\n"
                "    }\n"
                "    if (verified >= 2 && accepted >= verified) {\n"
                "      cold_streak = 0;\n"
                "      if (accepted >= 4 || ema_m >= k.hi_ema_m) hot = true;\n"
                "    } else if (ema_m >= k.hi_ema_m) {\n"
                "      cold_streak = 0;\n"
                "      hot = true;\n"
                "    } else {\n"
                "      if (ema_m < k.hi_ema_m - 400) hot = false;\n"
                "      if (steps >= 4 && ema_m < k.lo_ema_m) ++cold_streak;\n"
                "      else cold_streak = 0;\n"
                "    }\n"
                "  }\n"
                "  int draft_cap(int avail_cap) const {\n"
                "    const auto& k = AdaptiveDraftKnobs::get();\n"
                "    if (!k.on || avail_cap <= 0) return avail_cap;\n"
                "    const int hi = std::min(avail_cap, k.hi_cap);\n"
                "    const int mid = std::min(avail_cap, (int)dspark::kDraftModel);\n"
                "    const int lo = std::min(mid, k.lo_cap);\n"
                "    if (hot) return hi;\n"
                "    // Full-accept escape hatch: immediately expand out of cold/mid cap when 100% drafts accepted!\n"
                "    if (last_ver >= 2 && last_acc >= last_ver) {\n"
                "      return (last_acc >= 4) ? hi : std::min(hi, std::max(mid, last_ver + 2));\n"
                "    }\n"
                "    if (steps >= 4 && cold_streak >= 3 && ema_m < k.lo_ema_m) return lo;\n"
                "    return mid;\n"
                "  }\n"
                "  float thresh_scale() const {\n"
                "    const auto& k = AdaptiveDraftKnobs::get();\n"
                "    return (k.on && hot) ? k.hot_scale : 1.0f;\n"
                "  }\n"
                "};",
            ),
            # 1b. Hook AdaptiveDraftGate into spec_loop() (C=1 solo)
            (
                "  SpecRate rate{c.spec_tok, c.spec_ms};\n"
                "  static const int solo_net = std::getenv(\"DSGB10_SOLO_NET\") ? std::atoi(std::getenv(\"DSGB10_SOLO_NET\")) : 1;",
                "  SpecRate rate{c.spec_tok, c.spec_ms};\n"
                "  AdaptiveDraftGate agate;\n"
                "  agate.init(c.spec_tok, c.spec_ms);\n"
                "  static const int solo_net = std::getenv(\"DSGB10_SOLO_NET\") ? std::atoi(std::getenv(\"DSGB10_SOLO_NET\")) : 1;",
            ),
            (
                "  auto gate_of = [&] {\n"
                "    if (rgate) return relax_thresh;\n"
                "    const float sc = c_eff.spec_gate == model::ops::kGateNet ? solo_lam_scale : cf_alpha;\n"
                "    return rate.thresh(c_eff) * sc;\n"
                "  };\n"
                "  auto verify = [&](int bound) {\n"
                "    WatchdogGuard wg(wd);\n"
                "    cfg.thresh = gate_of();\n"
                "    e.gate(cfg.thresh);\n"
                "    return m.launch_verify(c.sp, cfg, std::min(bound, c.limit - 1));\n"
                "  };",
                "  const int solo_avail_cap = (c_eff.spec_drafts > 0 && AdaptiveDraftKnobs::get().on)\n"
                "                                 ? std::min((int)dspark::draft_rows(), std::max(c_eff.spec_drafts, (int)dspark::draft_rows()))\n"
                "                                 : c_eff.spec_drafts;\n"
                "  auto gate_of = [&] {\n"
                "    if (rgate) return relax_thresh;\n"
                "    const float sc = c_eff.spec_gate == model::ops::kGateNet ? solo_lam_scale : cf_alpha;\n"
                "    return rate.thresh(c_eff) * sc * agate.thresh_scale();\n"
                "  };\n"
                "  auto verify = [&](int bound) {\n"
                "    WatchdogGuard wg(wd);\n"
                "    cfg.max_drafts = agate.draft_cap(solo_avail_cap);\n"
                "    cfg.thresh = gate_of();\n"
                "    e.gate(cfg.thresh);\n"
                "    return m.launch_verify(c.sp, cfg, std::min(bound, c.limit - 1));\n"
                "  };",
            ),
            (
                "    rate.add(c_eff, o.rows, o.step_rows);\n"
                "    e.spec_tok = rate.tok, e.spec_ms = rate.ms;",
                "    rate.add(c_eff, o.rows, o.step_rows);\n"
                "    if (i > 0 || init_ver) agate.observe(o.rows - 1, o.step_rows - 1);\n"
                "    e.spec_tok = rate.tok, e.spec_ms = rate.ms;",
            ),
            # 1c. Hook AdaptiveDraftGate into spec_batch_loop() (C=2..16 concurrent)
            (
                "  std::vector<SpecRate> rate(n);",
                "  std::vector<SpecRate> rate(n);\n"
                "  std::vector<AdaptiveDraftGate> agate(n);",
            ),
            (
                "    rate[k] = SpecRate{x.spec_tok, x.spec_ms};",
                "    rate[k] = SpecRate{x.spec_tok, x.spec_ms};\n"
                "    agate[k].init(x.spec_tok, x.spec_ms);",
            ),
            (
                "    const int kDb = dspark::draft_rows_batch();  // blk7: the batch passes' rows\n"
                "    const int cap = !S ? 0 : budget ? std::min({kDb, c.spec_drafts, rows_cap - S})\n"
                "                                    : std::min({kDb, c.spec_drafts, (rows_cap - S) / S});",
                "    const int kDb = dspark::draft_rows_batch();  // blk7: the batch passes' rows\n"
                "    const int eff_drafts = (c.spec_drafts > 0 && AdaptiveDraftKnobs::get().on) ? std::max(c.spec_drafts, kDb) : c.spec_drafts;\n"
                "    const int cap = !S ? 0 : budget ? std::min({kDb, eff_drafts, rows_cap - S})\n"
                "                                    : std::min({kDb, eff_drafts, (rows_cap - S) / S});",
            ),
            (
                "      b.slot[k] = e[k].slot, b.sp[k] = e[k].sp, b.cap[k] = cap, b.pos_end[k] = pos_end[k];",
                "      b.slot[k] = e[k].slot, b.sp[k] = e[k].sp, b.cap[k] = agate[k].draft_cap(cap), b.pos_end[k] = pos_end[k];",
            ),
            (
                "      b.thresh[k] = (batch_gate && S >= 2 && !(c.spec_thresh >= 0.f)) ? agg_thresh : rate[k].thresh(c);",
                "      b.thresh[k] = ((batch_gate && S >= 2 && !(c.spec_thresh >= 0.f)) ? agg_thresh : rate[k].thresh(c)) * agate[k].thresh_scale();",
            ),
            (
                "        rate[k].add(c, er, sr);\n"
                "        if (src[k]) ++src[k]->idle;",
                "        rate[k].add(c, er, sr);\n"
                "        if (i > 0 || (any_resume && e[k].resume_rows > 1)) agate[k].observe(er - 1, sr - 1);\n"
                "        if (src[k]) ++src[k]->idle;",
            ),
        ],
        MARKER,
        dry_run=args.dry_run,
    )

    # 2. engine/model/spec.cu (adaptive k_spec_dyn driven by in->max_drafts > draft_lo when DSGB10_ADAPTIVE_DRAFT=1)
    patch_file(
        mdl / "spec.cu",
        [
            (
                "// blk7 (DSGB10_DRAFT_DYN=L): which draft pass this step runs: the long block after a step that accepted at least L\n"
                "// drafts (the text is being predicted well), else the model's own 5 rows.\n"
                "__global__ void k_spec_dyn(ops::SpecState* ss, cudaGraphConditionalHandle h, int L, int lo_nd, int hi_nd) {\n"
                "  if (threadIdx.x == 0) {\n"
                "    const bool use_hi = ss->count - 1 >= L;\n"
                "    ss->actual_nd = use_hi ? hi_nd : lo_nd;\n"
                "    cudaGraphSetConditional(h, use_hi ? 1u : 0u);\n"
                "  }\n"
                "}",
                "// blk7 (DSGB10_DRAFT_DYN=L) + DSGB10_ADAPTIVE_CODING_GATE_V1 (L < 0: driven by host EMA gate in->max_drafts):\n"
                "// Selects 5-row DSpark on prose/mixed vs 6..7-row DSpark on hot coding streaks. 100% TP=4 lockstep safe.\n"
                "__global__ void k_spec_dyn(const ops::StepIn* in, ops::SpecState* ss, cudaGraphConditionalHandle h, int L,\n"
                "                           int lo_nd, int hi_nd) {\n"
                "  if (threadIdx.x == 0) {\n"
                "    const bool use_hi = (L < 0) ? (in->max_drafts > lo_nd) : (ss->count - 1 >= L);\n"
                "    ss->actual_nd = use_hi ? hi_nd : lo_nd;\n"
                "    cudaGraphSetConditional(h, use_hi ? 1u : 0u);\n"
                "  }\n"
                "}",
            ),
            (
                "  static const int dynL = getenv(\"DSGB10_DRAFT_DYN\") ? atoi(getenv(\"DSGB10_DRAFT_DYN\")) : 0;\n"
                "  static const int draft_lo = getenv(\"DSGB10_DRAFT_LO\") ? atoi(getenv(\"DSGB10_DRAFT_LO\")) : dspark::kDraftModel;\n"
                "  if (dynL > 0 && dspark::draft_rows() > draft_lo) {  // blk7: a switch over two draft passes (draft_lo / the long block)\n"
                "    cudaGraphConditionalHandle hd;\n"
                "    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, 0, 0));\n"
                "    k_spec_dyn<<<1, 32, 0, st>>>(sp.ss, hd, dynL, draft_lo, dspark::draft_rows());",
                "  static const int dynL = [] {\n"
                "    if (const char* v = getenv(\"DSGB10_DRAFT_DYN\")) return atoi(v);\n"
                "    if (const char* a = getenv(\"DSGB10_ADAPTIVE_DRAFT\"); a && atoi(a) > 0) return -1;\n"
                "    return 0;\n"
                "  }();\n"
                "  static const int draft_lo = getenv(\"DSGB10_DRAFT_LO\") ? atoi(getenv(\"DSGB10_DRAFT_LO\")) : dspark::kDraftModel;\n"
                "  if (dynL != 0 && dspark::draft_rows() > draft_lo) {  // blk7 / adaptive coding gate switch\n"
                "    cudaGraphConditionalHandle hd;\n"
                "    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, 0, 0));\n"
                "    k_spec_dyn<<<1, 32, 0, st>>>(in_d, sp.ss, hd, dynL, draft_lo, dspark::draft_rows());",
            ),
        ],
        MARKER,
        dry_run=args.dry_run,
    )

    print("Done.")


if __name__ == "__main__":
    main()
