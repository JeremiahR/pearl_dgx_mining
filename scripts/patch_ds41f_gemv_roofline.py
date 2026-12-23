#!/usr/bin/env python3
"""Apply clean, idempotent Decode GEMV Roofline Geometry patch onto ds41f-engine/engine/model/model.cu.

Grounded in strictly-interleaved cold-L2 GB10 (sm_121a, 48 SMs, 273 GB/s LPDDR5X) kernel microbenchmark (NOT E2E):
  WARNING: NOT enabled in prod start.sh — DSGB10_GEMV_ROOFLINE=2 was part of the Build 6 bundle that
  regressed full-engine C=1 2..7-row decode by +0.93 ms/step (-2.9% Norm tok/s; see docs/GEMINIS_HONEST_LOOK_AT_PEARL_OVERHEAD.md).
  Requires isolated per-flag E2E ablation before production use.
  - wo_b (N=5120, K=2048, 40 layers/step):
      Stock mt=2, wk=16 (320 CTAs x 512T, 2 K-steps/warp = half a kU=4 batch): 44.6 us (229.1 GB/s) at M=4
      mt=1, wk=16 (640 CTAs x 512T, 0-ULP bit-exact):                          43.4 us (1.028x)     at M=4
      mt=1, wk=8  (640 CTAs x 256T, 6 CTAs/SM, full kU=4 batch/warp):          42.5 us (246.8 GB/s, 1.050x) at M=4,
                                                                               41.4 us (253.3 GB/s, 1.025x) at M=1
  - wq_b (N=8192, K=1280, 40 layers/step):
      Stock mt=2, wk=8 (R=2..8 via target_mt2 bit 2):                          41.4 us (253.4 GB/s)
      mt=1, wk=8 (1024 CTAs x 256T, 0-ULP bit-exact):                          40.3 us (260.3 GB/s, 1.028x)

Strictly gated by opt-in env var (default 0 -> 100% untouched stock code path):
  DSGB10_GEMV_ROOFLINE=1  # wo_b R=1..8 uses mt=1, wk=8 (lossless fp32 split-K); wq_b R=1..8 keeps mt=1, wk=8
  DSGB10_GEMV_ROOFLINE=2  # strict 0-ULP bit-exact: keeps wk=16 on wo_b and wk=8 on wq_b, mt=1 on both

Usage:
  python3 scripts/patch_ds41f_gemv_roofline.py <ds41f_dir> [--dry-run] [--check]
"""
import argparse
import sys
from pathlib import Path

MARKER = "DSGB10_GEMV_ROOFLINE_V050"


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
        print(f"  [dry]  {path} (all {len(replacements)} anchors verified)")
        return "dry"
    path.write_text(text)
    print(f"  [ok]   {path} ({len(replacements)} anchors applied)")
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ds41f_dir", help="Path to ds41f-engine directory (containing engine/model/model.cu)")
    ap.add_argument("--dry-run", action="store_true", help="Verify anchors without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 if already patched, 1 if unpatched")
    args = ap.parse_args()

    model_cu = Path(args.ds41f_dir).resolve() / "engine" / "model" / "model.cu"
    if not model_cu.is_file():
        raise SystemExit(f"ERROR: Missing {model_cu}")

    if args.check:
        if MARKER in model_cu.read_text():
            print(f"[check] {model_cu} is patched ({MARKER})")
            sys.exit(0)
        print(f"[check] {model_cu} is NOT patched")
        sys.exit(1)

    replacements = [
        # 1. Add gemv_roofline() helper right after target_mt2()
        (
            "int target_mt2() {\n"
            "  static const int v = getenv(\"DSGB10_TARGET_MT2\") ? atoi(getenv(\"DSGB10_TARGET_MT2\")) : 227;\n"
            "  return v & 227;\n"
            "}",
            "int target_mt2() {\n"
            "  static const int v = getenv(\"DSGB10_TARGET_MT2\") ? atoi(getenv(\"DSGB10_TARGET_MT2\")) : 227;\n"
            "  return v & 227;\n"
            "}\n"
            f"// {MARKER}: opt-in GB10 LPDDR5X decode GEMV geometry (0=off, 1=wo_b mt1/wk8 + wq_b mt1, 2=0-ULP mt1 only)\n"
            "int gemv_roofline() {\n"
            "  static const int v = getenv(\"DSGB10_GEMV_ROOFLINE\") ? atoi(getenv(\"DSGB10_GEMV_ROOFLINE\")) : 0;\n"
            "  return v;\n"
            "}",
        ),
        # 2. wq_b R=2..8: keep mt=1 when gemv_roofline() != 0
        (
            "    dsk::GemvCfg cq = c8k;\n"
            "    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;",
            "    dsk::GemvCfg cq = c8k;\n"
            "    if (!gemv_roofline() && (target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;",
        ),
        # 3. wo_b R=1..8: mt=1, wk=8 (mode 1) or 0-ULP mt=1, wk=16 (mode 2)
        (
            "      dsk::GemvCfg cb = c8;\n"
            "      if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) cb.mt = 2;\n"
            "      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, cb, st);",
            "      dsk::GemvCfg cb = c8;\n"
            "      const int gr = gemv_roofline();\n"
            "      if (gr && R >= 1 && R <= dsk::kLowRows) {\n"
            "        cb.mt = 1;\n"
            "        if (gr == 1) cb.wk = 8;\n"
            "      } else if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) {\n"
            "        cb.mt = 2;\n"
            "      }\n"
            "      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, cb, st);",
        ),
    ]

    patch_file(model_cu, replacements, MARKER, dry_run=args.dry_run)
    print(f"Done ({'dry-run' if args.dry_run else 'applied'}).")


if __name__ == "__main__":
    main()
