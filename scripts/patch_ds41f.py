#!/usr/bin/env python3
"""Apply clean, idempotent Pearl V4 FP8 mining integration onto a derived copy of Mia's ds41f-4xgx10-switchless."""
import os
import sys
from pathlib import Path


def patch_file(path: Path, replacements: list[tuple[str, str]], marker: str) -> None:
    text = path.read_text()
    if marker in text:
        print(f"  [skip] {path} already patched")
        return
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Expected anchor not found in {path}:\n{old[:200]}")
        text = text.replace(old, new)
    path.write_text(text)
    print(f"  [ok]   {path}")


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: patch_ds41f.py <ds41f_dir> <pearl_dir>", file=sys.stderr)
        sys.exit(1)
    ds41f = Path(sys.argv[1]).resolve()
    pearl_dir = Path(sys.argv[2]).resolve()
    eng = ds41f / "engine"

    # 1. engine/CMakeLists.txt: add pearl subdirectory & shared cudart
    patch_file(
        eng / "CMakeLists.txt",
        [
            (
                'set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo")',
                'set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -gencode arch=compute_121a,code=sm_121a --expt-relaxed-constexpr -lineinfo")\n'
                f'add_subdirectory("{pearl_dir}" "${{CMAKE_BINARY_DIR}}/pearl")  # PEARL_V4_FP8_INTEGRATION',
            )
        ],
        "PEARL_V4_FP8_INTEGRATION",
    )

    # 2. engine/model/CMakeLists.txt: link pearl_miner into dsmodel
    patch_file(
        eng / "model" / "CMakeLists.txt",
        [
            (
                "target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark)",
                "target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark pearl_miner)  # PEARL_V4_FP8",
            )
        ],
        "PEARL_V4_FP8",
    )

    # 3. engine/model/model.h: declare Pearl hooks on Model
    patch_file(
        eng / "model" / "model.h",
        [
            (
                "namespace model {",
                "namespace pearl { class PearlRuntime; }  // PEARL_V4_FP8\n\nnamespace model {",
            ),
            (
                "  void set_ctl(uint32_t v);",
                "  void set_ctl(uint32_t v);\n"
                "  void set_pearl(pearl::PearlRuntime* rt);\n"
                "  pearl::PearlRuntime* pearl() const;\n"
                "  int pearl_mine_idle_slice(int max_iters = 2);",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 4. engine/model/impl.h: add pearl_rt & wqa handles to Model::Impl
    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "#include <vector>",
                "#include <array>\n#include <vector>\n#include \"pearl_runtime.h\"  // PEARL_V4_FP8",
            ),
            (
                "  void engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot);",
                "  void engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot);\n"
                "  pearl::PearlRuntime* pearl_rt = nullptr;\n"
                "  std::array<int, kLayers> pearl_wqa_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();\n"
                "  std::array<int, kLayers> pearl_wkv_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();\n"
                "  std::array<int, kLayers> pearl_wqb_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();\n"
                "  std::array<std::array<int, kRanks>, 20> pearl_toa_wqb_handles = [] { std::array<std::array<int, kRanks>, 20> a; for (auto& r : a) r.fill(-1); return a; }();\n"
                "  std::array<std::array<int, kRanks>, kLayers> pearl_wob_handles = [] { std::array<std::array<int, kRanks>, kLayers> a; for (auto& r : a) r.fill(-1); return a; }();\n"
                "  void pearl_register_prefill_layers();",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 5. engine/model/model.cu: Model::set_pearl + touch_active + CUDA-graph-safe decode mining (wq_b & wo_b)
    model_cu_path = eng / "model" / "model.cu"
    model_cu_has_dec_idx_ov = "if (!dec_idx_ov) dsk::rmsnorm" in model_cu_path.read_text()
    if model_cu_has_dec_idx_ov:
        wqb_decode_old = (
            "  } else if (wide) {\n"
            "    if (!dec_idx_ov) dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));\n"
            "    dsk::gemm_fp8_p(oq, os, R, qseg, q_nseg, kQLora, st);\n"
            "  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)\n"
            "    if (!dec_idx_ov) dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy\n"
            "    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
            "      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, q_nseg, kQLora, c8k, st, sk_ix);\n"
            "    else\n"
            "      dsk::gemv_fp8_multi(oq, os, R, qseg, q_nseg, kQLora, c8k, st, sk_ix);\n"
            "  } else {\n"
            "    dsk::GemvCfg cq = c8k;\n"
            "    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
            "    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, q_nseg, kQLora, cq, st, nullptr, nullptr, nullptr,\n"
            "                       sk_ix);\n"
            "  }"
        )
        wqb_decode_new = (
            "  } else if (wide) {\n"
            "    if (!dec_idx_ov) dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));\n"
            "    const int r4 = R & ~3;\n"
            "    if (pearl_rt && pearl_wqb_handles[L] >= 0 && r4 > 0 &&\n"
            "        pearl_rt->try_decode_gemm_fp8(pearl_wqb_handles[L], oq, os, q, r4, st)) {\n"
            "      if (R > r4) {\n"
            "        const dsk::Fp8Seg qt{w.wqb, w.sqb, q + (size_t)r4 * kQ, kQ};\n"
            "        dsk::gemm_fp8_p(oq + (size_t)r4 * kQLora, os + (size_t)r4 * (kQLora / 32), R - r4, &qt, 1, kQLora, st);\n"
            "      }\n"
            "      if (q_nseg > 1) dsk::gemm_fp8_p(oq, os, R, &qseg[1], 1, kQLora, st);\n"
            "    } else {\n"
            "      dsk::gemm_fp8_p(oq, os, R, qseg, q_nseg, kQLora, st);\n"
            "    }\n"
            "  } else if (pearl_rt && pearl_rt->decode_enabled() && pearl_wqb_handles[L] >= 0 && R >= 4 && (R % 4) == 0 &&\n"
            "             pearl_rt->try_decode_gemm_rmsnorm(pearl_wqb_handles[L], qa, w.q_norm, kNormEps, q, R, st)) {\n"
            "    if (q_nseg > 1) {\n"
            "      if (R > dsk::kLowRows && unfused16()) {\n"
            "        dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, sb, norm_nt(c8k, R));\n"
            "        if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
            "          dsk::gemv_fp8_r16_mt2(oq, os, R, &qseg[1], 1, kQLora, c8k, sb, sk_ix);\n"
            "        else\n"
            "          dsk::gemv_fp8_multi(oq, os, R, &qseg[1], 1, kQLora, c8k, sb, sk_ix);\n"
            "      } else {\n"
            "        dsk::GemvCfg cq = c8k;\n"
            "        if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
            "        dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, &qseg[1], 1, kQLora, cq, sb, nullptr, nullptr, nullptr, sk_ix);\n"
            "      }\n"
            "    }\n"
            "  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)\n"
            "    if (!dec_idx_ov) dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy\n"
            "    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
            "      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, q_nseg, kQLora, c8k, st, sk_ix);\n"
            "    else\n"
            "      dsk::gemv_fp8_multi(oq, os, R, qseg, q_nseg, kQLora, c8k, st, sk_ix);\n"
            "  } else {\n"
            "    dsk::GemvCfg cq = c8k;\n"
            "    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
            "    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, q_nseg, kQLora, cq, st, nullptr, nullptr, nullptr,\n"
            "                       sk_ix);\n"
            "  }"
        )
    else:
        wqb_decode_old = (
            "  } else if (wide) {\n"
            "    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));\n"
            "    dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);\n"
            "  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)\n"
            "    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy\n"
            "    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
            "      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);\n"
            "    else\n"
            "      dsk::gemv_fp8_multi(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);\n"
            "  } else {\n"
            "    dsk::GemvCfg cq = c8k;\n"
            "    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
            "    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st, nullptr, nullptr, nullptr,\n"
            "                       sk_ix);\n"
            "  }"
        )
        wqb_decode_new = (
            "  } else if (wide) {\n"
            "    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));\n"
            "    const int r4 = R & ~3;\n"
            "    if (pearl_rt && pearl_wqb_handles[L] >= 0 && r4 > 0 &&\n"
            "        pearl_rt->try_decode_gemm_fp8(pearl_wqb_handles[L], oq, os, q, r4, st)) {\n"
            "      if (R > r4) {\n"
            "        const dsk::Fp8Seg qt{w.wqb, w.sqb, q + (size_t)r4 * kQ, kQ};\n"
            "        dsk::gemm_fp8_p(oq + (size_t)r4 * kQLora, os + (size_t)r4 * (kQLora / 32), R - r4, &qt, 1, kQLora, st);\n"
            "      }\n"
            "      if (idx_src(L)) dsk::gemm_fp8_p(oq, os, R, &qseg[1], 1, kQLora, st);\n"
            "    } else {\n"
            "      dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);\n"
            "    }\n"
            "  } else if (pearl_rt && pearl_rt->decode_enabled() && pearl_wqb_handles[L] >= 0 && R >= 4 && (R % 4) == 0 &&\n"
            "             pearl_rt->try_decode_gemm_rmsnorm(pearl_wqb_handles[L], qa, w.q_norm, kNormEps, q, R, st)) {\n"
            "    if (idx_src(L)) {\n"
            "      if (R > dsk::kLowRows && unfused16()) {\n"
            "        dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, sb, norm_nt(c8k, R));\n"
            "        if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
            "          dsk::gemv_fp8_r16_mt2(oq, os, R, &qseg[1], 1, kQLora, c8k, sb, sk_ix);\n"
            "        else\n"
            "          dsk::gemv_fp8_multi(oq, os, R, &qseg[1], 1, kQLora, c8k, sb, sk_ix);\n"
            "      } else {\n"
            "        dsk::GemvCfg cq = c8k;\n"
            "        if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
            "        dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, &qseg[1], 1, kQLora, cq, sb, nullptr, nullptr, nullptr, sk_ix);\n"
            "      }\n"
            "    }\n"
            "  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)\n"
            "    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy\n"
            "    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
            "      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);\n"
            "    else\n"
            "      dsk::gemv_fp8_multi(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st, sk_ix);\n"
            "  } else {\n"
            "    dsk::GemvCfg cq = c8k;\n"
            "    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
            "    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st, nullptr, nullptr, nullptr,\n"
            "                       sk_ix);\n"
            "  }"
        )
    patch_file(
        model_cu_path,
        [
            (
                "void Model::set_ctl(uint32_t v) { __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE); }",
                "void Model::set_ctl(uint32_t v) { __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE); }\n"
                "// PEARL_V4_FP8\n"
                "void Model::set_pearl(pearl::PearlRuntime* rt) {\n"
                "  d_->pearl_rt = rt;\n"
                "  if (rt && d_->pf) d_->pearl_register_prefill_layers();\n"
                "}\n"
                "pearl::PearlRuntime* Model::pearl() const { return d_->pearl_rt; }\n"
                "int Model::pearl_mine_idle_slice(int max_iters) {\n"
                "  return d_->pearl_rt ? d_->pearl_rt->run_idle_slice(d_->st, max_iters) : 50;\n"
                "}",
            ),
            (
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));",
                "  if (pearl_rt) pearl_rt->touch_active();\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));",
            ),
            (wqb_decode_old, wqb_decode_new),
            (
                "  } else if (wide) {\n"
                "    dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, oq, os, st);\n"
                "    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};\n"
                "    dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);\n"
                "  } else {\n"
                "    dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);\n"
                "    if ((target_mt2() & 64) && R > dsk::kLowRows && R <= kDecodeRows) {\n"
                "      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};\n"
                "      dsk::gemv_fp8_r16_mt2(oq, os, R, &bseg, 1, kOPart, c8, st);\n"
                "    } else {\n"
                "      dsk::GemvCfg cb = c8;\n"
                "      if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) cb.mt = 2;\n"
                "      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, cb, st);\n"
                "    }\n"
                "  }",
                "  } else if (wide) {\n"
                "    dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, oq, os, st);\n"
                "    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};\n"
                "    const int r4 = R & ~3;\n"
                "    if (pearl_rt && pearl_wob_handles[L][rank] >= 0 && r4 > 0 &&\n"
                "        pearl_rt->try_decode_gemm_fp8(pearl_wob_handles[L][rank], oq, os, part, r4, st)) {\n"
                "      if (R > r4) {\n"
                "        const dsk::Fp8Seg bt{w.wob, w.sob, part + (size_t)r4 * kDim, kDim};\n"
                "        dsk::gemm_fp8_p(oq + (size_t)r4 * kOPart, os + (size_t)r4 * (kOPart / 32), R - r4, &bt, 1, kOPart, st);\n"
                "      }\n"
                "    } else {\n"
                "      dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);\n"
                "    }\n"
                "  } else {\n"
                "    dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);\n"
                "    if (pearl_rt && pearl_wob_handles[L][rank] >= 0 && R >= 4 && (R % 4) == 0 &&\n"
                "        pearl_rt->try_decode_gemm_fp8(pearl_wob_handles[L][rank], oq, os, part, R, st)) {\n"
                "    } else if ((target_mt2() & 64) && R > dsk::kLowRows && R <= kDecodeRows) {\n"
                "      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};\n"
                "      dsk::gemv_fp8_r16_mt2(oq, os, R, &bseg, 1, kOPart, c8, st);\n"
                "    } else {\n"
                "      dsk::GemvCfg cb = c8;\n"
                "      if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) cb.mt = 2;\n"
                "      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, cb, st);\n"
                "    }\n"
                "  }",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 6. engine/model/prefill.cu: register VRAM-slim layers (wq_a, wkv, TOA wq_b, wq_b, wo_b) + mine all dense projections
    prefill_cu_path = eng / "model" / "prefill.cu"
    prefill_cu_text = prefill_cu_path.read_text()

    def _wob_grouped_pq_v18(ind: str) -> tuple[str, str]:
        old = (
            f"{ind}for (int k = plan.k0; k < kRanks - 1; ++k) {{\n"
            f"{ind}  const size_t oq_base = (size_t)k * n + off;\n"
            f"{ind}  const size_t part_base = (size_t)k * Q + off;\n"
            f"{ind}  const dsk::Fp8Seg bseg{{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                         p.part + part_base * kDim, kDim}};\n"
            f"{ind}  dsk::gemm_fp8_p(p.oq + oq_base * kOPart, p.os + oq_base * (kOPart / 32), nh, &bseg, 1, kOPart, st);\n"
            f"{ind}}}\n"
            f"{ind}constexpr int kl = kRanks - 1;\n"
            f"{ind}const size_t last_oq_base = (size_t)kl * n + off;\n"
            f"{ind}const dsk::Fp8Seg bseg{{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                       p.sub + (size_t)off * kDim, kDim}};\n"
            f"{ind}dsk::gemm_fp8_sum4_p(p.oq + last_oq_base * kOPart, p.os + last_oq_base * (kOPart / 32), nh, bseg, kOPart,\n"
            f"{ind}                     p.part + (size_t)off * kDim, (size_t)Q * kDim, st);"
        )
        new = (
            f"{ind}const int nh4 = nh & ~3;\n"
            f"{ind}bool wob_pipelined = false;\n"
            f"{ind}if (pearl_rt && nh4 > 0 && nslices >= 2 && nslices <= kRanks) {{\n"
            f"{ind}  pearl::PearlRuntime::InferFp8Slice slices[kRanks];\n"
            f"{ind}  bool all_reg = true;\n"
            f"{ind}  for (int s = 0; s < nslices; ++s) {{\n"
            f"{ind}    const int k = plan.k0 + s;\n"
            f"{ind}    const size_t oq_base = (size_t)k * n + off;\n"
            f"{ind}    const size_t part_base = (size_t)k * Q + off;\n"
            f"{ind}    const bool is_last = (k == kRanks - 1);\n"
            f"{ind}    slices[s].handle = pearl_wob_handles[L][k];\n"
            f"{ind}    slices[s].d_x_fp8 = p.oq + oq_base * kOPart;\n"
            f"{ind}    slices[s].d_x_ue8m0 = p.os + oq_base * (kOPart / 32);\n"
            f"{ind}    slices[s].d_out_bf16 = is_last ? (p.sub + (size_t)off * kDim) : (p.part + part_base * kDim);\n"
            f"{ind}    slices[s].d_sum3_part = is_last ? (p.part + (size_t)off * kDim) : nullptr;\n"
            f"{ind}    slices[s].sum3_slot = is_last ? ((size_t)Q * kDim) : 0;\n"
            f"{ind}    if (slices[s].handle < 0) all_reg = false;\n"
            f"{ind}  }}\n"
            f"{ind}  if (all_reg && pearl_rt->try_infer_gemm_fp8_pipelined(slices, nslices, nh4, st)) {{\n"
            f"{ind}    wob_pipelined = true;\n"
            f"{ind}    if (nh > nh4) {{\n"
            f"{ind}      for (int k = plan.k0; k < kRanks - 1; ++k) {{\n"
            f"{ind}        const size_t oq_base = (size_t)k * n + off;\n"
            f"{ind}        const size_t part_base = (size_t)k * Q + off;\n"
            f"{ind}        const dsk::Fp8Seg bseg_t{{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                                 p.part + (part_base + nh4) * kDim, kDim}};\n"
            f"{ind}        dsk::gemm_fp8_p(p.oq + (oq_base + nh4) * kOPart, p.os + (oq_base + nh4) * (kOPart / 32), nh - nh4, &bseg_t, 1, kOPart, st);\n"
            f"{ind}      }}\n"
            f"{ind}      constexpr int kl = kRanks - 1;\n"
            f"{ind}      const size_t last_oq_base = (size_t)kl * n + off;\n"
            f"{ind}      const dsk::Fp8Seg bseg_t{{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                               p.sub + (size_t)(off + nh4) * kDim, kDim}};\n"
            f"{ind}      dsk::gemm_fp8_sum4_p(p.oq + (last_oq_base + nh4) * kOPart, p.os + (last_oq_base + nh4) * (kOPart / 32), nh - nh4,\n"
            f"{ind}                           bseg_t, kOPart, p.part + (size_t)(off + nh4) * kDim, (size_t)Q * kDim, st);\n"
            f"{ind}    }}\n"
            f"{ind}  }}\n"
            f"{ind}}}\n"
            f"{ind}if (!wob_pipelined) {{\n"
            f"{ind}  for (int k = plan.k0; k < kRanks - 1; ++k) {{\n"
            f"{ind}    const size_t oq_base = (size_t)k * n + off;\n"
            f"{ind}    const size_t part_base = (size_t)k * Q + off;\n"
            f"{ind}    const dsk::Fp8Seg bseg{{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                           p.part + part_base * kDim, kDim}};\n"
            f"{ind}    if (pearl_rt && pearl_wob_handles[L][k] >= 0 && nh4 > 0 &&\n"
            f"{ind}        pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq + oq_base * kOPart,\n"
            f"{ind}                                     p.os + oq_base * (kOPart / 32), p.part + part_base * kDim, nh4, st, false)) {{\n"
            f"{ind}      if (nh > nh4) {{\n"
            f"{ind}        const dsk::Fp8Seg bseg_t{{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                                 p.part + (part_base + nh4) * kDim, kDim}};\n"
            f"{ind}        dsk::gemm_fp8_p(p.oq + (oq_base + nh4) * kOPart, p.os + (oq_base + nh4) * (kOPart / 32), nh - nh4, &bseg_t, 1, kOPart, st);\n"
            f"{ind}      }}\n"
            f"{ind}    }} else {{\n"
            f"{ind}      dsk::gemm_fp8_p(p.oq + oq_base * kOPart, p.os + oq_base * (kOPart / 32), nh, &bseg, 1, kOPart, st);\n"
            f"{ind}    }}\n"
            f"{ind}  }}\n"
            f"{ind}  constexpr int kl = kRanks - 1;\n"
            f"{ind}  const size_t last_oq_base = (size_t)kl * n + off;\n"
            f"{ind}  const dsk::Fp8Seg bseg{{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                         p.sub + (size_t)off * kDim, kDim}};\n"
            f"{ind}  if (pearl_rt && pearl_wob_handles[L][kl] >= 0 && nh4 > 0 &&\n"
            f"{ind}      pearl_rt->try_infer_gemm_fp8_sum4(pearl_wob_handles[L][kl], p.oq + last_oq_base * kOPart,\n"
            f"{ind}                                        p.os + last_oq_base * (kOPart / 32), p.sub + (size_t)off * kDim, nh4,\n"
            f"{ind}                                        p.part + (size_t)off * kDim, (size_t)Q * kDim, st)) {{\n"
            f"{ind}    if (nh > nh4) {{\n"
            f"{ind}      const dsk::Fp8Seg bseg_t{{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
            f"{ind}                               p.sub + (size_t)(off + nh4) * kDim, kDim}};\n"
            f"{ind}      dsk::gemm_fp8_sum4_p(p.oq + (last_oq_base + nh4) * kOPart, p.os + (last_oq_base + nh4) * (kOPart / 32), nh - nh4,\n"
            f"{ind}                           bseg_t, kOPart, p.part + (size_t)(off + nh4) * kDim, (size_t)Q * kDim, st);\n"
            f"{ind}    }}\n"
            f"{ind}  }} else {{\n"
            f"{ind}    dsk::gemm_fp8_sum4_p(p.oq + last_oq_base * kOPart, p.os + last_oq_base * (kOPart / 32), nh, bseg, kOPart,\n"
            f"{ind}                         p.part + (size_t)off * kDim, (size_t)Q * kDim, st);\n"
            f"{ind}  }}\n"
            f"{ind}}}"
        )
        return (old, new)

    wob_grouped_pq_repls: list[tuple[str, str]] = []
    if "const size_t oq_base = (size_t)k * n + off;" in prefill_cu_text:
        for ind in ("      ", "    "):
            pair = _wob_grouped_pq_v18(ind)
            if pair[0] in prefill_cu_text:
                wob_grouped_pq_repls.append(pair)
    else:
        wob_grouped_pq_repls.append(
            (
                "      for (int k = plan.k0; k < kRanks - 1; ++k) {\n"
                "        const size_t row_base = (size_t)k * Q + off;\n"
                "        const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                               p.part + row_base * kDim, kDim};\n"
                "        dsk::gemm_fp8_p(p.oq + row_base * kOPart, p.os + row_base * (kOPart / 32), Qh, &bseg, 1, kOPart, st);\n"
                "      }\n"
                "      constexpr int kl = kRanks - 1;\n"
                "      const size_t last_row_base = (size_t)kl * Q + off;\n"
                "      const dsk::Fp8Seg bseg{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
                "                             p.sub + (size_t)off * kDim, kDim};\n"
                "      dsk::gemm_fp8_sum4_p(p.oq + last_row_base * kOPart, p.os + last_row_base * (kOPart / 32), Qh, bseg, kOPart,\n"
                "                           p.part + (size_t)off * kDim, (size_t)Q * kDim, st);",
                "      const int q4 = Qh & ~3;\n"
                "      bool wob_pipelined = false;\n"
                "      if (pearl_rt && q4 > 0 && nslices >= 2 && nslices <= kRanks) {\n"
                "        pearl::PearlRuntime::InferFp8Slice slices[kRanks];\n"
                "        bool all_reg = true;\n"
                "        for (int s = 0; s < nslices; ++s) {\n"
                "          const int k = plan.k0 + s;\n"
                "          const size_t row_base = (size_t)k * Q + off;\n"
                "          const bool is_last = (k == kRanks - 1);\n"
                "          slices[s].handle = pearl_wob_handles[L][k];\n"
                "          slices[s].d_x_fp8 = p.oq + row_base * kOPart;\n"
                "          slices[s].d_x_ue8m0 = p.os + row_base * (kOPart / 32);\n"
                "          slices[s].d_out_bf16 = is_last ? (p.sub + (size_t)off * kDim) : (p.part + row_base * kDim);\n"
                "          slices[s].d_sum3_part = is_last ? (p.part + (size_t)off * kDim) : nullptr;\n"
                "          slices[s].sum3_slot = is_last ? ((size_t)Q * kDim) : 0;\n"
                "          if (slices[s].handle < 0) all_reg = false;\n"
                "        }\n"
                "        if (all_reg && pearl_rt->try_infer_gemm_fp8_pipelined(slices, nslices, q4, st)) {\n"
                "          wob_pipelined = true;\n"
                "          if (Qh > q4) {\n"
                "            for (int k = plan.k0; k < kRanks - 1; ++k) {\n"
                "              const size_t row_base = (size_t)k * Q + off;\n"
                "              const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                       p.part + (row_base + q4) * kDim, kDim};\n"
                "              dsk::gemm_fp8_p(p.oq + (row_base + q4) * kOPart, p.os + (row_base + q4) * (kOPart / 32), Qh - q4, &bseg_t, 1, kOPart, st);\n"
                "            }\n"
                "            constexpr int kl = kRanks - 1;\n"
                "            const size_t last_row_base = (size_t)kl * Q + off;\n"
                "            const dsk::Fp8Seg bseg_t{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
                "                                     p.sub + (size_t)(off + q4) * kDim, kDim};\n"
                "            dsk::gemm_fp8_sum4_p(p.oq + (last_row_base + q4) * kOPart, p.os + (last_row_base + q4) * (kOPart / 32), Qh - q4,\n"
                "                                 bseg_t, kOPart, p.part + (size_t)(off + q4) * kDim, (size_t)Q * kDim, st);\n"
                "          }\n"
                "        }\n"
                "      }\n"
                "      if (!wob_pipelined) {\n"
                "        for (int k = plan.k0; k < kRanks - 1; ++k) {\n"
                "          const size_t row_base = (size_t)k * Q + off;\n"
                "          const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                 p.part + row_base * kDim, kDim};\n"
                "          if (pearl_rt && pearl_wob_handles[L][k] >= 0 && q4 > 0 &&\n"
                "              pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq + row_base * kOPart,\n"
                "                                           p.os + row_base * (kOPart / 32), p.part + row_base * kDim, q4, st, false)) {\n"
                "            if (Qh > q4) {\n"
                "              const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                       p.part + (row_base + q4) * kDim, kDim};\n"
                "              dsk::gemm_fp8_p(p.oq + (row_base + q4) * kOPart, p.os + (row_base + q4) * (kOPart / 32), Qh - q4, &bseg_t, 1, kOPart, st);\n"
                "            }\n"
                "          } else {\n"
                "            dsk::gemm_fp8_p(p.oq + row_base * kOPart, p.os + row_base * (kOPart / 32), Qh, &bseg, 1, kOPart, st);\n"
                "          }\n"
                "        }\n"
                "        constexpr int kl = kRanks - 1;\n"
                "        const size_t last_row_base = (size_t)kl * Q + off;\n"
                "        const dsk::Fp8Seg bseg{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
                "                               p.sub + (size_t)off * kDim, kDim};\n"
                "        if (pearl_rt && pearl_wob_handles[L][kl] >= 0 && q4 > 0 &&\n"
                "            pearl_rt->try_infer_gemm_fp8_sum4(pearl_wob_handles[L][kl], p.oq + last_row_base * kOPart,\n"
                "                                              p.os + last_row_base * (kOPart / 32), p.sub + (size_t)off * kDim, q4,\n"
                "                                              p.part + (size_t)off * kDim, (size_t)Q * kDim, st)) {\n"
                "          if (Qh > q4) {\n"
                "            const dsk::Fp8Seg bseg_t{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
                "                                     p.sub + (size_t)(off + q4) * kDim, kDim};\n"
                "            dsk::gemm_fp8_sum4_p(p.oq + (last_row_base + q4) * kOPart, p.os + (last_row_base + q4) * (kOPart / 32), Qh - q4,\n"
                "                                 bseg_t, kOPart, p.part + (size_t)(off + q4) * kDim, (size_t)Q * kDim, st);\n"
                "          }\n"
                "        } else {\n"
                "          dsk::gemm_fp8_sum4_p(p.oq + last_row_base * kOPart, p.os + last_row_base * (kOPart / 32), Qh, bseg, kOPart,\n"
                "                               p.part + (size_t)off * kDim, (size_t)Q * kDim, st);\n"
                "        }\n"
                "      }",
            )
        )

    patch_file(
        prefill_cu_path,
        [
            (
                '      std::printf("rank 0: prefill token-owner attention skipped (min free %.2f GiB < 10.0 GiB; preserving session store)\\n",\n'
                "                  min_free / 1073741824.0);\n"
                "    }\n"
                "  }\n"
                "}",
                '      std::printf("rank 0: prefill token-owner attention skipped (min free %.2f GiB < 10.0 GiB; preserving session store)\\n",\n'
                "                  min_free / 1073741824.0);\n"
                "    }\n"
                "  }\n"
                "  if (pearl_rt) pearl_register_prefill_layers();  // PEARL_V4_FP8\n"
                "}\n\n"
                "void Model::Impl::pearl_register_prefill_layers() {\n"
                "  if (!pearl_rt || !pf) return;\n"
                "  const bool do_wkv = !std::getenv(\"PEARL_INFER_WKV\") || std::atoi(std::getenv(\"PEARL_INFER_WKV\")) != 0;\n"
                "  const bool do_wqb = !std::getenv(\"PEARL_INFER_WQB\") || std::atoi(std::getenv(\"PEARL_INFER_WQB\")) != 0;\n"
                "  const bool do_toa_wqb = !std::getenv(\"PEARL_INFER_TOA_WQB\") || std::atoi(std::getenv(\"PEARL_INFER_TOA_WQB\")) != 0;\n"
                "  const bool do_wob = !std::getenv(\"PEARL_INFER_WOB\") || std::atoi(std::getenv(\"PEARL_INFER_WOB\")) != 0;\n"
                "  const bool do_late = std::getenv(\"PEARL_REGISTER_LATE_LAYERS\") && std::atoi(std::getenv(\"PEARL_REGISTER_LATE_LAYERS\")) != 0;\n"
                "  const int reg_layers = do_late ? kLayers : std::min(kLayers, 20);\n"
                "  const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "  const size_t wob_b = (size_t)kDim * kOPart, sob_b = (size_t)(kDim / 32) * (kOPart / 32);\n"
                "  int reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_wob = 0;\n"
                "  for (int L = 0; L < reg_layers; ++L) {\n"
                "    const PLayer& g = pf->pl[L];\n"
                "    if (pearl_wqa_handles[L] < 0 && g.wqa && g.sqa) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqa, g.sqa, kQLora, kDim, st);\n"
                "      if (h >= 0) { pearl_wqa_handles[L] = h; ++reg_wqa; }\n"
                "    }\n"
                "    if (do_wkv && pearl_wkv_handles[L] < 0 && g.wkv && g.skv) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wkv, g.skv, kHead, kDim, st);\n"
                "      if (h >= 0) { pearl_wkv_handles[L] = h; ++reg_wkv; }\n"
                "    }\n"
                "    if (do_toa_wqb && L < 20 && pf->toa && g.wqb && g.sqb) {\n"
                "      for (int k = 0; k < kRanks; ++k) {\n"
                "        if (pearl_toa_wqb_handles[L][k] < 0) {\n"
                "          int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqb + k * wqb_b, g.sqb + k * sqb_b, kQ, kQLora, st);\n"
                "          if (h >= 0) { pearl_toa_wqb_handles[L][k] = h; ++reg_toa_wqb; }\n"
                "        }\n"
                "      }\n"
                "      if (pearl_wqb_handles[L] < 0 && pearl_toa_wqb_handles[L][rank] >= 0)\n"
                "        pearl_wqb_handles[L] = pearl_toa_wqb_handles[L][rank];  // zero-VRAM alias for decode!\n"
                "    } else if (do_wqb && pearl_wqb_handles[L] < 0 && lw[L].wqb && lw[L].sqb) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wqb, lw[L].sqb, kQ, kQLora, st);\n"
                "      if (h >= 0) { pearl_wqb_handles[L] = h; ++reg_wqb; }\n"
                "    }\n"
                "    if (do_wob && g.wob && g.sob) {\n"
                "      if (L < 20) {\n"
                "        for (int k = 0; k < kRanks; ++k) {\n"
                "          if (pearl_wob_handles[L][k] < 0) {\n"
                "            int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wob + k * wob_b, g.sob + k * sob_b, kDim, kOPart, st);\n"
                "            if (h >= 0) { pearl_wob_handles[L][k] = h; ++reg_wob; }\n"
                "          }\n"
                "        }\n"
                "      } else if (pearl_wob_handles[L][rank] < 0 && lw[L].wob && lw[L].sob) {\n"
                "        int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wob, lw[L].sob, kDim, kOPart, st);\n"
                "        if (h >= 0) { pearl_wob_handles[L][rank] = h; ++reg_wob; }\n"
                "      }\n"
                "    }\n"
                "  }\n"
                '  if (rank == 0 && (reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_a=%d wkv=%d wq_b=%d toa_wqb=%d wo_b=%d (total=%d)\\n",\n'
                "                reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_wob, reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob);\n"
                "}",
            ),
            (
                "    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},\n"
                "                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};\n"
                "    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);\n"
                "    if (pack_qkv) {",
                "    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},\n"
                "                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};\n"
                "    const int n4 = n & ~3;\n"
                "    const int nrem = n - n4;\n"
                "    const uint8_t* const yq_r0 = p.yq + (size_t)r0 * kDim;\n"
                "    const uint8_t* const ys_r0 = p.ys + (size_t)r0 * (kDim / 32);\n"
                "    bool wqa_mined = false, wkv_mined = false;\n"
                "    if (pearl_rt && n4 > 0 && pearl_wqa_handles[L] >= 0 && pearl_wkv_handles[L] >= 0) {\n"
                "      const int hs[2] = {pearl_wqa_handles[L], pearl_wkv_handles[L]};\n"
                "      bf16* const outs[2] = {p.qa + (size_t)r0 * kQLora, p.kvx + (size_t)r0 * kHead};\n"
                "      if (pearl_rt->try_infer_gemm_fp8_shared_a_batch(hs, outs, 2, yq_r0, ys_r0, n4, st)) {\n"
                "        wqa_mined = wkv_mined = true;\n"
                "      }\n"
                "    }\n"
                "    if (!wqa_mined && !wkv_mined && pearl_rt && n4 > 0) {\n"
                "      wqa_mined = (pearl_wqa_handles[L] >= 0 &&\n"
                "          pearl_rt->try_infer_gemm_fp8(pearl_wqa_handles[L], yq_r0, ys_r0, p.qa + (size_t)r0 * kQLora, n4, st, false));\n"
                "      wkv_mined = (pearl_wkv_handles[L] >= 0 &&\n"
                "          pearl_rt->try_infer_gemm_fp8(pearl_wkv_handles[L], yq_r0, ys_r0, p.kvx + (size_t)r0 * kHead, n4, st, wqa_mined));\n"
                "    }\n"
                "    if (wqa_mined && wkv_mined) {\n"
                "      if (nrem > 0) {\n"
                "        const dsk::Fp8Seg seg_t[2] = {{g.wqa, g.sqa, p.qa + (size_t)(r0 + n4) * kQLora, kQLora},\n"
                "                                      {g.wkv, g.skv, p.kvx + (size_t)(r0 + n4) * kHead, kHead}};\n"
                "        dsk::gemm_fp8_p(p.yq + (size_t)(r0 + n4) * kDim, p.ys + (size_t)(r0 + n4) * (kDim / 32), nrem, seg_t, 2, kDim, st);\n"
                "      }\n"
                "    } else if (wqa_mined) {\n"
                "      if (nrem > 0) {\n"
                "        const dsk::Fp8Seg seg_t0{g.wqa, g.sqa, p.qa + (size_t)(r0 + n4) * kQLora, kQLora};\n"
                "        dsk::gemm_fp8_p(p.yq + (size_t)(r0 + n4) * kDim, p.ys + (size_t)(r0 + n4) * (kDim / 32), nrem, &seg_t0, 1, kDim, st);\n"
                "      }\n"
                "      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &seg[1], 1, kDim, st);\n"
                "    } else if (wkv_mined) {\n"
                "      if (nrem > 0) {\n"
                "        const dsk::Fp8Seg seg_t1{g.wkv, g.skv, p.kvx + (size_t)(r0 + n4) * kHead, kHead};\n"
                "        dsk::gemm_fp8_p(p.yq + (size_t)(r0 + n4) * kDim, p.ys + (size_t)(r0 + n4) * (kDim / 32), nrem, &seg_t1, 1, kDim, st);\n"
                "      }\n"
                "      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &seg[0], 1, kDim, st);\n"
                "    } else {\n"
                "      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);\n"
                "    }\n"
                "    if (pack_qkv) {",
            ),
            (
                "  auto run_local_wqb = [&]() {\n"
                "    if (n <= 0) return;\n"
                "    const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "    const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;\n"
                "    const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);\n"
                "    for (int k = 0; k < kRanks; ++k) {\n"
                "      const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + (size_t)k * n * kQ, kQ};\n"
                "      dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);\n"
                "    }\n"
                "  };",
                "  auto run_local_wqb = [&]() {\n"
                "    if (n <= 0) return;\n"
                "    const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "    const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;\n"
                "    const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);\n"
                "    const int n4 = n & ~3;\n"
                "    if (pearl_rt && L < 20 && n4 > 0) {\n"
                "      int hs[kRanks];\n"
                "      bf16* outs[kRanks];\n"
                "      bool all_reg = true;\n"
                "      for (int k = 0; k < kRanks; ++k) {\n"
                "        hs[k] = pearl_toa_wqb_handles[L][k];\n"
                "        outs[k] = p.q + (size_t)k * n * kQ;\n"
                "        if (hs[k] < 0) all_reg = false;\n"
                "      }\n"
                "      if (all_reg && pearl_rt->try_infer_gemm_fp8_shared_a_batch(hs, outs, kRanks, qq_loc, qs_loc, n4, st)) {\n"
                "        if (n > n4) {\n"
                "          for (int k = 0; k < kRanks; ++k) {\n"
                "            const dsk::Fp8Seg qseg_t{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + ((size_t)k * n + n4) * kQ, kQ};\n"
                "            dsk::gemm_fp8_p(qq_loc + (size_t)n4 * kQLora, qs_loc + (size_t)n4 * (kQLora / 32), n - n4, &qseg_t, 1, kQLora, st);\n"
                "          }\n"
                "        }\n"
                "        return;\n"
                "      }\n"
                "    }\n"
                "    bool prev_mined = false;\n"
                "    for (int k = 0; k < kRanks; ++k) {\n"
                "      const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + (size_t)k * n * kQ, kQ};\n"
                "      if (pearl_rt && L < 20 && pearl_toa_wqb_handles[L][k] >= 0 && n4 > 0 &&\n"
                "          pearl_rt->try_infer_gemm_fp8(pearl_toa_wqb_handles[L][k], qq_loc, qs_loc,\n"
                "                                       p.q + (size_t)k * n * kQ, n4, st, prev_mined)) {\n"
                "        prev_mined = true;\n"
                "        if (n > n4) {\n"
                "          const dsk::Fp8Seg qseg_t{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + ((size_t)k * n + n4) * kQ, kQ};\n"
                "          dsk::gemm_fp8_p(qq_loc + (size_t)n4 * kQLora, qs_loc + (size_t)n4 * (kQLora / 32), n - n4, &qseg_t, 1, kQLora, st);\n"
                "        }\n"
                "      } else {\n"
                "        dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);\n"
                "      }\n"
                "    }\n"
                "  };",
            ),
            (
                "          if (plan.grouped_pq) {\n"
                "            for (int k = 0; k < plan.k0; ++k) {\n"
                "              dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
                "                                     g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
                "              const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                     p.part + (size_t)k * Q * kDim, kDim};\n"
                "              dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
                "            }\n"
                "          } else {\n"
                "            static const bool pf_sum4_fuse =\n"
                "                !std::getenv(\"DSGB10_PF_SUM4_FUSE\") || std::atoi(std::getenv(\"DSGB10_PF_SUM4_FUSE\")) != 0;\n"
                "            const bool fuse_s4 = pf_sum4_fuse && n >= 256;\n"
                "            for (int k = 0; k < kRanks; ++k) {\n"
                "              if (attn_fp8) {\n"
                "                dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
                "                                       g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
                "              } else if (pf_woa_fp8 && n >= 256) {\n"
                "                dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
                "                                    kOGroupRows, p.oq, p.os, st);\n"
                "              } else {\n"
                "                dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
                "                                kOGroupRows, nullptr, p.oq, p.os, st);\n"
                "              }\n"
                "              if (fuse_s4 && k == kRanks - 1) {\n"
                "                if (!plan.legacy_wob3) {\n"
                "                  const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,\n"
                "                                         g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};\n"
                "                  dsk::gemm_fp8_sum4_p(p.oq, p.os, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);\n"
                "                }\n"
                "              } else {\n"
                "                const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                       p.part + (size_t)k * Q * kDim, kDim};\n"
                "                dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
                "              }\n"
                "            }",
                "          if (plan.grouped_pq) {\n"
                "            const int n4 = n & ~3;\n"
                "            for (int k = 0; k < plan.k0; ++k) {\n"
                "              dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
                "                                     g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
                "              const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                     p.part + (size_t)k * Q * kDim, kDim};\n"
                "              if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
                "                  pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq, p.os,\n"
                "                                               p.part + (size_t)k * Q * kDim, n4, st, false)) {\n"
                "                if (n > n4) {\n"
                "                  const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
                "                                           g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                           p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
                "                  dsk::gemm_fp8_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4, &bseg_t, 1, kOPart, st);\n"
                "                }\n"
                "              } else {\n"
                "                dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
                "              }\n"
                "            }\n"
                "          } else {\n"
                "            static const bool pf_sum4_fuse =\n"
                "                !std::getenv(\"DSGB10_PF_SUM4_FUSE\") || std::atoi(std::getenv(\"DSGB10_PF_SUM4_FUSE\")) != 0;\n"
                "            const bool fuse_s4 = pf_sum4_fuse && n >= 256;\n"
                "            for (int k = 0; k < kRanks; ++k) {\n"
                "              if (attn_fp8) {\n"
                "                dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
                "                                       g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
                "              } else if (pf_woa_fp8 && n >= 256) {\n"
                "                dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
                "                                    kOGroupRows, p.oq, p.os, st);\n"
                "              } else {\n"
                "                dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
                "                                kOGroupRows, nullptr, p.oq, p.os, st);\n"
                "              }\n"
                "              const int n4 = n & ~3;\n"
                "              if (fuse_s4 && k == kRanks - 1) {\n"
                "                if (!plan.legacy_wob3) {\n"
                "                  const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,\n"
                "                                         g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};\n"
                "                  if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
                "                      pearl_rt->try_infer_gemm_fp8_sum4(pearl_wob_handles[L][k], p.oq, p.os, p.sub, n4,\n"
                "                                                        p.part, (size_t)Q * kDim, st)) {\n"
                "                    if (n > n4) {\n"
                "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
                "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                               p.sub + (size_t)n4 * kDim, kDim};\n"
                "                      dsk::gemm_fp8_sum4_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4,\n"
                "                                           bseg_t, kOPart, p.part + (size_t)n4 * kDim, (size_t)Q * kDim, st);\n"
                "                    }\n"
                "                  } else {\n"
                "                    dsk::gemm_fp8_sum4_p(p.oq, p.os, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);\n"
                "                  }\n"
                "                }\n"
                "              } else {\n"
                "                const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                       p.part + (size_t)k * Q * kDim, kDim};\n"
                "                if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
                "                    pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq, p.os,\n"
                "                                                 p.part + (size_t)k * Q * kDim, n4, st, false)) {\n"
                "                  if (n > n4) {\n"
                "                    const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
                "                                             g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                "                                             p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
                "                    dsk::gemm_fp8_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4, &bseg_t, 1, kOPart, st);\n"
                "                  }\n"
                "                } else {\n"
                "                  dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
                "                }\n"
                "              }\n"
                "            }",
            ),
            *wob_grouped_pq_repls,
            (
                "  if (!pack_qkv) {\n"
                "    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);\n"
                "    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);\n"
                "  }\n"
                "  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};\n"
                "  dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);",
                "  if (!pack_qkv) {\n"
                "    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);\n"
                "    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);\n"
                "  }\n"
                "  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};\n"
                "  const int m4 = M & ~3;\n"
                "  if (pearl_rt && pearl_wqb_handles[L] >= 0 && m4 > 0 &&\n"
                "      pearl_rt->try_infer_gemm_fp8(pearl_wqb_handles[L], p.qq, p.qs, p.q, m4, st, false)) {\n"
                "    if (M > m4) {\n"
                "      const dsk::Fp8Seg qseg_t{w.wqb, w.sqb, p.q + (size_t)m4 * kQ, kQ};\n"
                "      dsk::gemm_fp8_p(p.qq + (size_t)m4 * kQLora, p.qs + (size_t)m4 * (kQLora / 32), M - m4, &qseg_t, 1, kQLora, st);\n"
                "    }\n"
                "  } else {\n"
                "    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);\n"
                "  }",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 7. engine/server/cmd.h: add kCmdMineIdle = 23
    patch_file(
        eng / "server" / "cmd.h",
        [
            (
                "  kCmdPrefillPair = 22,  // two-session segmented cold exact prefill (DSGB10_PF_SEGMENT=2)",
                "  kCmdPrefillPair = 22,  // two-session segmented cold exact prefill (DSGB10_PF_SEGMENT=2)\n"
                "  kCmdMineIdle = 23,     // PEARL_V4_FP8: synchronized idle Pearl V4 FP8 mining slice across all 4 ranks",
            )
        ],
        "PEARL_V4_FP8",
    )

    # 8. engine/server/cmd.cpp: handle kCmdMineIdle on worker ranks 1..3
    patch_file(
        eng / "server" / "cmd.cpp",
        [
            (
                "    } else if (c.op == kCmdRows) {\n"
                "      wd.started = now_s();\n"
                "      m.wait(run_rows(m, c));\n"
                "      wd.started = 0;",
                "    } else if (c.op == kCmdRows) {\n"
                "      wd.started = now_s();\n"
                "      m.wait(run_rows(m, c));\n"
                "      wd.started = 0;\n"
                "    } else if (c.op == kCmdMineIdle) {  // PEARL_V4_FP8\n"
                "      wd.started = now_s();\n"
                "      if (m.pearl() && c.spec_thresh >= 0.0f) m.pearl()->set_idle_power_pct((double)c.spec_thresh);\n"
                "      m.pearl_mine_idle_slice(c.n > 0 ? c.n : 1);\n"
                "      ring.barrier();\n"
                "      wd.started = 0;",
            ),
            (
                '#include "server/cmd.h"',
                '#include "server/cmd.h"\n#include "pearl_runtime.h"',
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 9. engine/server/main.cpp: initialize PearlRuntime BEFORE m.spec_graphs() so decode graphs capture Pearl FP8 PoUW!
    patch_file(
        eng / "server" / "main.cpp",
        [
            (
                '#include "server/serve.h"',
                '#include "server/serve.h"\n#include "pearl_runtime.h"  // PEARL_V4_FP8',
            ),
            (
                "  if (a.mode == \"serve\") {\n"
                "    m.prepare_sample_graphs();\n"
                "    if (a.spec) m.spec_graphs();",
                "  if (a.mode == \"serve\") {\n"
                "    m.prepare_sample_graphs();\n"
                "    // PEARL_V4_FP8: defer m.spec_graphs() until after session store + Pearl layer registration/prep!",
            ),
            (
                "  ring.barrier();\n"
                "  pin_self(15);",
                "  // PEARL_V4_FP8: start PearlRuntime + capture spec_graphs BEFORE pin_self(15) so\n"
                "  // poll_thr/submit_thr (NVML + Plonky2) and graph capture never contend with CPU 15!\n"
                "  pearl::RuntimeConfig pearl_cfg = pearl::config_from_env(a.rank);\n"
                "  if (a.rank == 0) {\n"
                "    if (const char* r0 = std::getenv(\"PEARL_GATEWAY_RANK0_ADDR\"); r0 && *r0) pearl_cfg.gateway_addr = r0;\n"
                "    if (const char* ir0 = std::getenv(\"PEARL_INFER_GATEWAY_RANK0_ADDR\"); ir0 && *ir0) pearl_cfg.infer_gateway_addr = ir0;\n"
                "  }\n"
                "  pearl::PearlRuntime pearl_rt(pearl_cfg);\n"
                "  if (pearl_cfg.enabled) {\n"
                "    pearl_rt.start();\n"
                "    m.set_pearl(&pearl_rt);\n"
                "    if (pearl_cfg.infer_mine && pearl_cfg.infer_decode) {\n"
                "      bool ready = pearl_rt.wait_initial_ready(15.0);\n"
                "      if (a.rank == 0) std::printf(\"pearl[rank 0]: initial V4 layer prep %s before decode CUDA graph capture\\n\", ready ? \"READY\" : \"TIMED OUT\");\n"
                "    }\n"
                "  }\n"
                "  if (a.mode == \"serve\" && a.spec) {\n"
                "    ring.barrier();\n"
                "    m.spec_graphs();\n"
                "  }\n"
                "  ring.barrier();\n"
                "  pin_self(15);",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 9b. engine/model/spec.cu: call pearl_rt->touch_active() on all speculative decode launches
    patch_file(
        eng / "model" / "spec.cu",
        [
            (
                "uint64_t Model::launch_spec_batch(const SpecBatch& b) { return d_->launch_spec_batch(b); }\n"
                "uint64_t Model::launch_verify_batch(const SpecBatch& b) { return d_->launch_verify_batch(b); }",
                "uint64_t Model::launch_spec_batch(const SpecBatch& b) { if (d_->pearl_rt) d_->pearl_rt->touch_active(); return d_->launch_spec_batch(b); }  // PEARL_V4_FP8\n"
                "uint64_t Model::launch_verify_batch(const SpecBatch& b) { if (d_->pearl_rt) d_->pearl_rt->touch_active(); return d_->launch_verify_batch(b); }",
            ),
            (
                "uint64_t Model::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c, bool verify) {\n"
                "  return d_->launch_spec(R, pos0, tokens, sp, c, verify);\n"
                "}\n"
                "uint64_t Model::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {\n"
                "  return d_->launch_verify(sp, c, pos_bound);\n"
                "}",
                "uint64_t Model::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c, bool verify) {\n"
                "  if (d_->pearl_rt) d_->pearl_rt->touch_active();\n"
                "  return d_->launch_spec(R, pos0, tokens, sp, c, verify);\n"
                "}\n"
                "uint64_t Model::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {\n"
                "  if (d_->pearl_rt) d_->pearl_rt->touch_active();\n"
                "  return d_->launch_verify(sp, c, pos_bound);\n"
                "}",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 10. engine/server/serve.cpp: idle mining slice + live wattage hot-reload + stats JSON
    patch_file(
        eng / "server" / "serve.cpp",
        [
            (
                '#include "server/serve.h"',
                '#include "server/serve.h"\n#include "pearl_runtime.h"  // PEARL_V4_FP8',
            ),
            (
                "      } else if (io_.pop(e, rot_.empty() && reads_.empty() ? 250 : 0)) {",
                "      } else if (io_.pop(e, (rot_.empty() && reads_.empty()) ? pearl_idle_wait_ms() : 0)) {",
            ),
            (
                "        std::this_thread::sleep_for(std::chrono::milliseconds(2));\n"
                "      }\n"
                "    }",
                "        std::this_thread::sleep_for(std::chrono::milliseconds(2));\n"
                "      } else if (rot_.empty() && reads_.empty() && ready_.empty() && wait_.empty() && !owner_.active && pending_replay_serial_ == 0) {\n"
                "        pearl_idle_tick();\n"
                "      }\n"
                "    }",
            ),
            (
                "  int next_h_ = 1;",
                "  int pearl_sleep_ms_ = 20;\n"
                "  double pearl_last_log_s_ = 0.0;\n"
                "  double pearl_last_ctl_s_ = 0.0;\n"
                "  int pearl_idle_wait_ms() {\n"
                "    auto* pr = m_.pearl();\n"
                "    if (!pr || !pr->has_job()) return 200;\n"
                "    auto s = pr->stats();\n"
                "    if (s.idle_power_pct <= 0.0) return 200;\n"
                "    return std::clamp(pearl_sleep_ms_, 0, 200);\n"
                "  }\n"
                "  void pearl_idle_tick() {\n"
                "    auto* pr = m_.pearl();\n"
                "    if (!pr) return;\n"
                "    const double tnow = now_s();\n"
                "    if (tnow - pearl_last_ctl_s_ >= 0.5) {\n"
                "      pearl_last_ctl_s_ = tnow;\n"
                "      const char* home = std::getenv(\"HOME\") ? std::getenv(\"HOME\") : \"/tmp\";\n"
                "      std::string pct_path = std::string(home) + \"/dsgb10/service/run/pearl_idle_pct\";\n"
                "      if (FILE* f = std::fopen(pct_path.c_str(), \"r\")) {\n"
                "        char buf[64] = {};\n"
                "        if (std::fgets(buf, sizeof(buf), f)) {\n"
                "          if (std::strncmp(buf, \"max\", 3) == 0 || std::strncmp(buf, \"MAX\", 3) == 0)\n"
                "            pr->set_idle_power_pct(100.0);\n"
                "          else\n"
                "            pr->set_idle_power_pct(std::atof(buf));\n"
                "        }\n"
                "        std::fclose(f);\n"
                "      } else {\n"
                "        std::string ctl_path = std::string(home) + \"/dsgb10/service/run/pearl_idle_watts\";\n"
                "        if (FILE* f = std::fopen(ctl_path.c_str(), \"r\")) {\n"
                "          char buf[64] = {};\n"
                "          if (std::fgets(buf, sizeof(buf), f)) {\n"
                "            if (std::strncmp(buf, \"max\", 3) == 0 || std::strncmp(buf, \"MAX\", 3) == 0)\n"
                "              pr->set_idle_watts(-1.0);\n"
                "            else\n"
                "              pr->set_idle_watts(std::atof(buf));\n"
                "          }\n"
                "          std::fclose(f);\n"
                "        }\n"
                "      }\n"
                "    }\n"
                "    auto s0 = pr->stats();\n"
                "    if (pr->has_job() && s0.idle_power_pct > 0.0) {\n"
                "      Cmd c{};\n"
                "      c.op = kCmdMineIdle;\n"
                "      c.n = (s0.idle_power_pct >= 99.0) ? 4 : (s0.idle_power_pct >= 40.0) ? 2 : 1;\n"
                "      c.spec_thresh = (float)s0.idle_power_pct;\n"
                "      bcast(ring_, c);\n"
                "      wd_.started = now_s();\n"
                "      pearl_sleep_ms_ = m_.pearl_mine_idle_slice(c.n);\n"
                "      ring_.barrier();\n"
                "      wd_.started = 0;\n"
                "    }\n"
                "  }\n"
                "  int next_h_ = 1;",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 11. v0.3.5 Shared FP8 Expert PoUW ([w1; w3] -> 1152x5120, gated by PEARL_INFER_SHARED=1, default 0!)
    #     Uses a distinct marker "PEARL_V4_SHARED_FP8" so it applies cleanly to both fresh and v0.3.4-patched ds41f trees.
    patch_file(
        eng / "kernels" / "dsk.h",
        [
            (
                "void moe_shared_slice(const uint8_t* xq, const uint8_t* xs, int M_full, int M_slice, int row_off, int E,\n"
                "                      const MoeWeights& w, void* ws, cudaStream_t st);",
                "void moe_shared_slice(const uint8_t* xq, const uint8_t* xs, int M_full, int M_slice, int row_off, int E,\n"
                "                      const MoeWeights& w, void* ws, cudaStream_t st);\n"
                "// PEARL_V4_SHARED_FP8: expose carved shared-expert workspace pointers (zero extra VRAM, no pearl dep in dsk_kernels)\n"
                "void moe_shared_ptrs(void* ws, int M_full, int E, uint8_t** shq, uint8_t** shs, __nv_bfloat16** shout);",
            )
        ],
        "PEARL_V4_SHARED_FP8",
    )

    patch_file(
        eng / "kernels" / "prefill.cu",
        [
            (
                "void moe_shared_slice(const uint8_t* xq, const uint8_t* xs, int M_full, int M_slice, int row_off, int E,\n"
                "                      const MoeWeights& w, void* ws, cudaStream_t st) {\n"
                "  const MoePWs b = carve(ws, M_full, E);\n"
                "  gemm_fp8_swiglu_p(xq + (size_t)row_off * kDimP, xs + (size_t)row_off * (kDimP / 32), M_slice, w.sh_w1, w.sh_s1,\n"
                "                    w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, st);\n"
                "  const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout + (size_t)row_off * kDimP, kDimP};\n"
                "  gemm_fp8_p(b.shq, b.shs, M_slice, &sh2, 1, kInterP, st);\n"
                "}",
                "void moe_shared_ptrs(void* ws, int M_full, int E, uint8_t** shq, uint8_t** shs, __nv_bfloat16** shout) {  // PEARL_V4_SHARED_FP8\n"
                "  const MoePWs b = carve(ws, M_full, E);\n"
                "  if (shq) *shq = b.shq;\n"
                "  if (shs) *shs = b.shs;\n"
                "  if (shout) *shout = b.shout;\n"
                "}\n\n"
                "void moe_shared_slice(const uint8_t* xq, const uint8_t* xs, int M_full, int M_slice, int row_off, int E,\n"
                "                      const MoeWeights& w, void* ws, cudaStream_t st) {\n"
                "  const MoePWs b = carve(ws, M_full, E);\n"
                "  gemm_fp8_swiglu_p(xq + (size_t)row_off * kDimP, xs + (size_t)row_off * (kDimP / 32), M_slice, w.sh_w1, w.sh_s1,\n"
                "                    w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, st);\n"
                "  const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout + (size_t)row_off * kDimP, kDimP};\n"
                "  gemm_fp8_p(b.shq, b.shs, M_slice, &sh2, 1, kInterP, st);\n"
                "}",
            )
        ],
        "PEARL_V4_SHARED_FP8",
    )

    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "  std::array<std::array<int, kRanks>, kLayers> pearl_wob_handles = [] { std::array<std::array<int, kRanks>, kLayers> a; for (auto& r : a) r.fill(-1); return a; }();\n"
                "  void pearl_register_prefill_layers();",
                "  std::array<std::array<int, kRanks>, kLayers> pearl_wob_handles = [] { std::array<std::array<int, kRanks>, kLayers> a; for (auto& r : a) r.fill(-1); return a; }();\n"
                "  std::array<int, kLayers> pearl_sh13_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_SHARED_FP8\n"
                "  void pearl_register_prefill_layers();\n"
                "  void pearl_shared_slice(int L, int M, int M_slice, int row_off, cudaStream_t s_sh);",
            )
        ],
        "PEARL_V4_SHARED_FP8",
    )

    patch_file(
        eng / "model" / "prefill.cu",
        [
            (
                '  const bool do_wob = !std::getenv("PEARL_INFER_WOB") || std::atoi(std::getenv("PEARL_INFER_WOB")) != 0;\n'
                '  const bool do_late = std::getenv("PEARL_REGISTER_LATE_LAYERS") && std::atoi(std::getenv("PEARL_REGISTER_LATE_LAYERS")) != 0;\n'
                "  const int reg_layers = do_late ? kLayers : std::min(kLayers, 20);\n"
                "  const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "  const size_t wob_b = (size_t)kDim * kOPart, sob_b = (size_t)(kDim / 32) * (kOPart / 32);\n"
                "  int reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_wob = 0;",
                '  const bool do_wob = !std::getenv("PEARL_INFER_WOB") || std::atoi(std::getenv("PEARL_INFER_WOB")) != 0;\n'
                '  const bool do_shared = std::getenv("PEARL_INFER_SHARED") && std::atoi(std::getenv("PEARL_INFER_SHARED")) != 0;  // PEARL_V4_SHARED_FP8\n'
                '  const bool do_late = std::getenv("PEARL_REGISTER_LATE_LAYERS") && std::atoi(std::getenv("PEARL_REGISTER_LATE_LAYERS")) != 0;\n'
                "  const int reg_layers = do_late ? kLayers : std::min(kLayers, 20);\n"
                "  const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "  const size_t wob_b = (size_t)kDim * kOPart, sob_b = (size_t)(kDim / 32) * (kOPart / 32);\n"
                "  int reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_wob = 0, reg_sh13 = 0;",
            ),
            (
                "      } else if (pearl_wob_handles[L][rank] < 0 && lw[L].wob && lw[L].sob) {\n"
                "        int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wob, lw[L].sob, kDim, kOPart, st);\n"
                "        if (h >= 0) { pearl_wob_handles[L][rank] = h; ++reg_wob; }\n"
                "      }\n"
                "    }\n"
                "  }\n"
                '  if (rank == 0 && (reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_a=%d wkv=%d wq_b=%d toa_wqb=%d wo_b=%d (total=%d)\\n",\n'
                "                reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_wob, reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob);\n"
                "}",
                "      } else if (pearl_wob_handles[L][rank] < 0 && lw[L].wob && lw[L].sob) {\n"
                "        int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wob, lw[L].sob, kDim, kOPart, st);\n"
                "        if (h >= 0) { pearl_wob_handles[L][rank] = h; ++reg_wob; }\n"
                "      }\n"
                "    }\n"
                "    // Shared FP8 Expert [w1; w3]: 576+576 = 1152 (9*128) x 5120 (zero weight copy, Pearl V4 consensus-valid!)\n"
                "    // Note: sh_w2 has K = 576 < 1024 (zk-pow PublicParams::MIN_K), so sh_w2 stays on dsk::gemm_fp8_p.\n"
                "    if (do_shared && pearl_sh13_handles[L] < 0 && lw[L].moe.sh_w1 && lw[L].moe.sh_s1 &&\n"
                "        lw[L].moe.sh_w3 && lw[L].moe.sh_s3) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8_cat2(\n"
                "          L, lw[L].moe.sh_w1, lw[L].moe.sh_s1, kInterPart,\n"
                "          lw[L].moe.sh_w3, lw[L].moe.sh_s3, kInterPart, kDim, st);\n"
                "      if (h >= 0) { pearl_sh13_handles[L] = h; ++reg_sh13; }\n"
                "    }\n"
                "  }\n"
                '  if (rank == 0 && (reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_a=%d wkv=%d wq_b=%d toa_wqb=%d wo_b=%d sh13=%d (total=%d)\\n",\n'
                "                reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_wob, reg_sh13,\n"
                "                reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13);\n"
                "}\n\n"
                "void Model::Impl::pearl_shared_slice(int L, int M, int M_slice, int row_off, cudaStream_t s_sh) {\n"
                "  Prefill& p = *pf;\n"
                "  const LayerW& w = lw[L];\n"
                "  const int m4 = M_slice & ~3;\n"
                "  if (pearl_rt && pearl_sh13_handles[L] >= 0 && m4 > 0) {\n"
                "    uint8_t *shq = nullptr, *shs = nullptr;\n"
                "    bf16* shout = nullptr;\n"
                "    dsk::moe_shared_ptrs(p.moe_ws, M, kExperts, &shq, &shs, &shout);\n"
                "    const uint8_t* const xq_s = p.yq + (size_t)row_off * kDim;\n"
                "    const uint8_t* const xs_s = p.ys + (size_t)row_off * (kDim / 32);\n"
                "    bf16* const shout_s = shout + (size_t)row_off * kDim;\n"
                "    // Reuse shout_s [M_slice][5120] as temporary [chunk][1152] bf16 buffer (zero extra VRAM!)\n"
                "    if (pearl_rt->try_infer_gemm_fp8_swiglu(pearl_sh13_handles[L], xq_s, xs_s,\n"
                "                                            shout_s, shq, shs, m4, s_sh)) {\n"
                "      if (M_slice > m4) {\n"
                "        dsk::gemm_fp8_swiglu_p(xq_s + (size_t)m4 * kDim, xs_s + (size_t)m4 * (kDim / 32),\n"
                "                               M_slice - m4, w.moe.sh_w1, w.moe.sh_s1, w.moe.sh_w3, w.moe.sh_s3,\n"
                "                               kInterPart, kDim, shq + (size_t)m4 * kInterPart,\n"
                "                               shs + (size_t)m4 * (kInterPart / 32), s_sh);\n"
                "      }\n"
                "      const dsk::Fp8Seg sh2{w.moe.sh_w2, w.moe.sh_s2, shout_s, kDim};\n"
                "      dsk::gemm_fp8_p(shq, shs, M_slice, &sh2, 1, kInterPart, s_sh);\n"
                "      return;\n"
                "    }\n"
                "  }\n"
                "  dsk::moe_shared_slice(p.yq, p.ys, M, M_slice, row_off, kExperts, w.moe, p.moe_ws, s_sh);\n"
                "}",
            ),
            (
                "    dsk::moe_shared_slice(p.yq, p.ys, M, Mh, 0, kExperts, w.moe, p.moe_ws, st);\n"
                "    rs_join(p, st);  // ag(B) done; p.cs now free for sh(B) overlapped with FULL-M bkt+up!\n"
                "    if (prof) pev_rec(7, st);\n"
                "    // 3. Launch sh(B) on p.cs overlapped with FULL-M bkt+up on st (zero up split!)\n"
                "    cs_after(p, st, 2);\n"
                "    dsk::moe_shared_slice(p.yq, p.ys, M, M - Mh, Mh, kExperts, w.moe, p.moe_ws, p.cs);",
                "    pearl_shared_slice(L, M, Mh, 0, st);\n"
                "    rs_join(p, st);  // ag(B) done; p.cs now free for sh(B) overlapped with FULL-M bkt+up!\n"
                "    if (prof) pev_rec(7, st);\n"
                "    // 3. Launch sh(B) on p.cs overlapped with FULL-M bkt+up on st (zero up split!)\n"
                "    cs_after(p, st, 2);\n"
                "    pearl_shared_slice(L, M, M - Mh, Mh, p.cs);",
            ),
            (
                "  if (run_sh_ov) {\n"
                "    // Launch shared expert on p.cs right after ag_y finishes (needs only p.yq/p.ys), overlapping ag_r + bucketing + routed up!\n"
                "    mc.phases = 2;\n"
                "    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, p.cs, mc);\n"
                "  }",
                "  if (run_sh_ov) {\n"
                "    // Launch shared expert on p.cs right after ag_y finishes (needs only p.yq/p.ys), overlapping ag_r + bucketing + routed up!\n"
                "    pearl_shared_slice(L, M, M, 0, p.cs);\n"
                "  }",
            ),
            (
                "  } else {\n"
                "    mc.phases = 1 | 2 | 4;\n"
                "    mc.side = p.cs;\n"
                "    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);\n"
                "    mc.side = nullptr;\n"
                "  }",
                "  } else if (pearl_rt && pearl_sh13_handles[L] >= 0) {\n"
                "    cs_after(p, st, 2);\n"
                "    pearl_shared_slice(L, M, M, 0, p.cs);\n"
                "    mc.phases = 1 | 4;\n"
                "    mc.side = nullptr;\n"
                "    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);\n"
                "    rs_join(p, st);\n"
                "  } else {\n"
                "    mc.phases = 1 | 2 | 4;\n"
                "    mc.side = p.cs;\n"
                "    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);\n"
                "    mc.side = nullptr;\n"
                "  }",
            ),
        ],
        "PEARL_V4_SHARED_FP8",
    )

    # 12. Wave 2 Fused [wq_a; wkv] cat2 InferLayer (N = 1280 + 512 = 1792, K = 5120, PEARL_FUSE_WQ_WKV=1 default).
    #     Uses a distinct marker "PEARL_V4_FUSE_WQ_WKV" so it applies cleanly to both fresh and v0.3.5-patched ds41f trees.
    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "  std::array<int, kLayers> pearl_sh13_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_SHARED_FP8\n"
                "  void pearl_register_prefill_layers();",
                "  std::array<int, kLayers> pearl_sh13_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_SHARED_FP8\n"
                "  std::array<int, kLayers> pearl_wq_wkv_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_FUSE_WQ_WKV\n"
                "  void pearl_register_prefill_layers();",
            )
        ],
        "PEARL_V4_FUSE_WQ_WKV",
    )

    patch_file(
        eng / "model" / "prefill.cu",
        [
            (
                '  const bool do_wkv = !std::getenv("PEARL_INFER_WKV") || std::atoi(std::getenv("PEARL_INFER_WKV")) != 0;\n'
                '  const bool do_wqb = !std::getenv("PEARL_INFER_WQB") || std::atoi(std::getenv("PEARL_INFER_WQB")) != 0;\n'
                '  const bool do_toa_wqb = !std::getenv("PEARL_INFER_TOA_WQB") || std::atoi(std::getenv("PEARL_INFER_TOA_WQB")) != 0;\n'
                '  const bool do_wob = !std::getenv("PEARL_INFER_WOB") || std::atoi(std::getenv("PEARL_INFER_WOB")) != 0;\n'
                '  const bool do_shared = std::getenv("PEARL_INFER_SHARED") && std::atoi(std::getenv("PEARL_INFER_SHARED")) != 0;  // PEARL_V4_SHARED_FP8\n'
                '  const bool do_late = std::getenv("PEARL_REGISTER_LATE_LAYERS") && std::atoi(std::getenv("PEARL_REGISTER_LATE_LAYERS")) != 0;\n'
                "  const int reg_layers = do_late ? kLayers : std::min(kLayers, 20);\n"
                "  const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "  const size_t wob_b = (size_t)kDim * kOPart, sob_b = (size_t)(kDim / 32) * (kOPart / 32);\n"
                "  int reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_wob = 0, reg_sh13 = 0;\n"
                "  for (int L = 0; L < reg_layers; ++L) {\n"
                "    const PLayer& g = pf->pl[L];\n"
                "    if (pearl_wqa_handles[L] < 0 && g.wqa && g.sqa) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqa, g.sqa, kQLora, kDim, st);\n"
                "      if (h >= 0) { pearl_wqa_handles[L] = h; ++reg_wqa; }\n"
                "    }\n"
                "    if (do_wkv && pearl_wkv_handles[L] < 0 && g.wkv && g.skv) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wkv, g.skv, kHead, kDim, st);\n"
                "      if (h >= 0) { pearl_wkv_handles[L] = h; ++reg_wkv; }\n"
                "    }",
                '  const bool do_wkv = !std::getenv("PEARL_INFER_WKV") || std::atoi(std::getenv("PEARL_INFER_WKV")) != 0;\n'
                '  const bool do_fuse_wq_wkv = do_wkv && (!std::getenv("PEARL_FUSE_WQ_WKV") || std::atoi(std::getenv("PEARL_FUSE_WQ_WKV")) != 0);  // PEARL_V4_FUSE_WQ_WKV\n'
                '  const bool do_wqb = !std::getenv("PEARL_INFER_WQB") || std::atoi(std::getenv("PEARL_INFER_WQB")) != 0;\n'
                '  const bool do_toa_wqb = !std::getenv("PEARL_INFER_TOA_WQB") || std::atoi(std::getenv("PEARL_INFER_TOA_WQB")) != 0;\n'
                '  const bool do_wob = !std::getenv("PEARL_INFER_WOB") || std::atoi(std::getenv("PEARL_INFER_WOB")) != 0;\n'
                '  const bool do_shared = std::getenv("PEARL_INFER_SHARED") && std::atoi(std::getenv("PEARL_INFER_SHARED")) != 0;  // PEARL_V4_SHARED_FP8\n'
                '  const bool do_late = std::getenv("PEARL_REGISTER_LATE_LAYERS") && std::atoi(std::getenv("PEARL_REGISTER_LATE_LAYERS")) != 0;\n'
                "  const int reg_layers = do_late ? kLayers : std::min(kLayers, 20);\n"
                "  const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);\n"
                "  const size_t wob_b = (size_t)kDim * kOPart, sob_b = (size_t)(kDim / 32) * (kOPart / 32);\n"
                "  int reg_wq_wkv = 0, reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_wob = 0, reg_sh13 = 0;\n"
                "  for (int L = 0; L < reg_layers; ++L) {\n"
                "    const PLayer& g = pf->pl[L];\n"
                "    // Fused [wq_a; wkv] (N = 1280 + 512 = 1792, K = 5120): single cat2 InferLayer (zero extra weight VRAM;\n"
                "    // eliminates wkv's entire noisy_quant + finalize + 2nd GEMM launch). Decode only mines wq_b and wo_b.\n"
                "    if (do_fuse_wq_wkv && pearl_wq_wkv_handles[L] < 0 && g.wqa && g.sqa && g.wkv && g.skv) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8_cat2(L, g.wqa, g.sqa, kQLora, g.wkv, g.skv, kHead, kDim, st);\n"
                "      if (h >= 0) { pearl_wq_wkv_handles[L] = h; ++reg_wq_wkv; }\n"
                "    }\n"
                "    if (pearl_wq_wkv_handles[L] < 0) {\n"
                "      if (pearl_wqa_handles[L] < 0 && g.wqa && g.sqa) {\n"
                "        int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqa, g.sqa, kQLora, kDim, st);\n"
                "        if (h >= 0) { pearl_wqa_handles[L] = h; ++reg_wqa; }\n"
                "      }\n"
                "      if (do_wkv && pearl_wkv_handles[L] < 0 && g.wkv && g.skv) {\n"
                "        int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wkv, g.skv, kHead, kDim, st);\n"
                "        if (h >= 0) { pearl_wkv_handles[L] = h; ++reg_wkv; }\n"
                "      }\n"
                "    }",
            ),
            (
                '  if (rank == 0 && (reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_a=%d wkv=%d wq_b=%d toa_wqb=%d wo_b=%d sh13=%d (total=%d)\\n",\n'
                "                reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_wob, reg_sh13,\n"
                "                reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13);",
                '  if (rank == 0 && (reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_wkv=%d wq_a=%d wkv=%d wq_b=%d toa_wqb=%d wo_b=%d sh13=%d (total=%d)\\n",\n'
                "                reg_wq_wkv, reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_wob, reg_sh13,\n"
                "                reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13);",
            ),
            (
                "    bool wqa_mined = false, wkv_mined = false;\n"
                "    if (pearl_rt && n4 > 0 && pearl_wqa_handles[L] >= 0 && pearl_wkv_handles[L] >= 0) {\n"
                "      const int hs[2] = {pearl_wqa_handles[L], pearl_wkv_handles[L]};\n"
                "      bf16* const outs[2] = {p.qa + (size_t)r0 * kQLora, p.kvx + (size_t)r0 * kHead};\n"
                "      if (pearl_rt->try_infer_gemm_fp8_shared_a_batch(hs, outs, 2, yq_r0, ys_r0, n4, st)) {\n"
                "        wqa_mined = wkv_mined = true;\n"
                "      }\n"
                "    }",
                "    bool wqa_mined = false, wkv_mined = false;\n"
                "    if (pearl_rt && n4 > 0 && pearl_wq_wkv_handles[L] >= 0) {\n"
                "      if (pearl_rt->try_infer_gemm_fp8_split2(pearl_wq_wkv_handles[L], yq_r0, ys_r0,\n"
                "                                              p.qa + (size_t)r0 * kQLora, p.kvx + (size_t)r0 * kHead,\n"
                "                                              kQLora, n4, kQLora + kHead, kDim, st, true)) {\n"
                "        wqa_mined = wkv_mined = true;\n"
                "      }\n"
                "    }\n"
                "    if (!wqa_mined && !wkv_mined && pearl_rt && n4 > 0 && pearl_wqa_handles[L] >= 0 && pearl_wkv_handles[L] >= 0) {\n"
                "      const int hs[2] = {pearl_wqa_handles[L], pearl_wkv_handles[L]};\n"
                "      bf16* const outs[2] = {p.qa + (size_t)r0 * kQLora, p.kvx + (size_t)r0 * kHead};\n"
                "      if (pearl_rt->try_infer_gemm_fp8_shared_a_batch(hs, outs, 2, yq_r0, ys_r0, n4, st)) {\n"
                "        wqa_mined = wkv_mined = true;\n"
                "      }\n"
                "    }",
            ),
        ],
        "PEARL_V4_FUSE_WQ_WKV",
    )

    # 13. v0.7.0 Decode L2PF Redirection, R=12 ix_wqb Fix, Decode Quiesce Hook, and TOA wq_b cat4 split4 Wiring.
    #     Uses distinct marker "PEARL_V4_V070" so it applies cleanly to both fresh and v0.6.0-patched ds41f trees.
    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "  std::array<int, kLayers> pearl_wq_wkv_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_FUSE_WQ_WKV\n"
                "  void pearl_register_prefill_layers();",
                "  std::array<int, kLayers> pearl_wq_wkv_handles = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_FUSE_WQ_WKV\n"
                "  std::array<int, kLayers> pearl_toa_wqb4_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_V070\n"
                "  void pearl_register_prefill_layers();",
            )
        ],
        "PEARL_V4_V070",
    )

    model_cu_v070_replacements = [
        (
            "  if (pearl_rt) pearl_rt->touch_active();\n"
            "  const int slot = (int)(n % ops::kOutSlots);\n"
            "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));",
            "  if (pearl_rt) { pearl_rt->touch_active(); pearl_rt->wait_prep_quiesce(); }  // PEARL_V4_V070\n"
            "  const int slot = (int)(n % ops::kOutSlots);\n"
            "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));",
        ),
        (
            "  const dsk::L2pfTarget t[dsk::kL2pfTargets] = {\n"
            "      {{w.wqa, w.sqa, w.wkv, w.skv},\n"
            "       {(size_t)kQaPart * kDim, s8(kQaPart, kDim), (size_t)kKvPart * kDim, s8(kKvPart, kDim)}},\n"
            "      {{w.wqb, w.sqb, w.ix_wqb, w.ix_sqb}, {(size_t)kQ * kQLora, s8(kQ, kQLora), ix, ix ? s8(kIdxQ, kQLora) : 0}},\n"
            "      {{w.woa, w.soa}, {(size_t)kOPart * kWoaK, s8(kOPart, kWoaK)}},\n"
            "      {{w.wob, w.sob}, {(size_t)kDim * kOPart, s8(kDim, kOPart)}},\n"
            "      {{w.gate}, {(size_t)kExperts * kDim * 2}},\n"
            "      // the shared expert (FP8, this rank's intermediate columns); only a DSGB10_L2PF plan uses them\n"
            "      {{w.moe.sh_w1, w.moe.sh_s1, w.moe.sh_w3, w.moe.sh_s3},\n"
            "       {(size_t)kInterTile * kDim, s8(kInterTile, kDim), (size_t)kInterTile * kDim, s8(kInterTile, kDim)}},\n"
            "      {{w.moe.sh_w2, w.moe.sh_s2}, {(size_t)kDim * kInterTile, s8(kDim, kInterTile)}}};\n"
            "  fork(sc);",
            "  dsk::L2pfTarget t[dsk::kL2pfTargets] = {\n"
            "      {{w.wqa, w.sqa, w.wkv, w.skv},\n"
            "       {(size_t)kQaPart * kDim, s8(kQaPart, kDim), (size_t)kKvPart * kDim, s8(kKvPart, kDim)}},\n"
            "      {{w.wqb, w.sqb, w.ix_wqb, w.ix_sqb}, {(size_t)kQ * kQLora, s8(kQ, kQLora), ix, ix ? s8(kIdxQ, kQLora) : 0}},\n"
            "      {{w.woa, w.soa}, {(size_t)kOPart * kWoaK, s8(kOPart, kWoaK)}},\n"
            "      {{w.wob, w.sob}, {(size_t)kDim * kOPart, s8(kDim, kOPart)}},\n"
            "      {{w.gate}, {(size_t)kExperts * kDim * 2}},\n"
            "      // the shared expert (FP8, this rank's intermediate columns); only a DSGB10_L2PF plan uses them\n"
            "      {{w.moe.sh_w1, w.moe.sh_s1, w.moe.sh_w3, w.moe.sh_s3},\n"
            "       {(size_t)kInterTile * kDim, s8(kInterTile, kDim), (size_t)kInterTile * kDim, s8(kInterTile, kDim)}},\n"
            "      {{w.moe.sh_w2, w.moe.sh_s2}, {(size_t)kDim * kInterTile, s8(kDim, kInterTile)}}};\n"
            "  // PEARL_V4_V070: redirect L2 prefetch from unused Mia w.wqb/w.wob to Pearl's d_b_prime/d_b_peel on mined decode layers\n"
            "  static const bool pearl_l2pf_redir =\n"
            "      !std::getenv(\"PEARL_L2PF_REDIRECT\") || std::atoi(std::getenv(\"PEARL_L2PF_REDIRECT\")) != 0;\n"
            "  if (pearl_l2pf_redir && pearl_rt && pearl_rt->decode_enabled()) {\n"
            "    const int p_stride = pearl_rt->decode_layer_stride();\n"
            "    if (p_stride > 0 && (L % p_stride) == 0 && R >= 4 && R <= pearl_rt->decode_max_m() && (R % 4) == 0) {\n"
            "      if (pearl_wqb_handles[L] >= 0) {\n"
            "        const void *bp = nullptr, *bpeel = nullptr;\n"
            "        size_t bp_bytes = 0, bpeel_bytes = 0;\n"
            "        if (pearl_rt->get_layer_b_ptrs(pearl_wqb_handles[L], &bp, &bp_bytes, &bpeel, &bpeel_bytes) &&\n"
            "            bp && bp_bytes >= 16) {\n"
            "          t[dsk::kL2pfWqb].p[0] = bp;\n"
            "          t[dsk::kL2pfWqb].n[0] = bp_bytes;\n"
            "          t[dsk::kL2pfWqb].p[1] = (bpeel && bpeel_bytes >= 16) ? bpeel : nullptr;\n"
            "          t[dsk::kL2pfWqb].n[1] = (bpeel && bpeel_bytes >= 16) ? bpeel_bytes : 0;\n"
            "        }\n"
            "      }\n"
            "      if (pearl_wob_handles[L][rank] >= 0) {\n"
            "        const void *bp = nullptr, *bpeel = nullptr;\n"
            "        size_t bp_bytes = 0, bpeel_bytes = 0;\n"
            "        if (pearl_rt->get_layer_b_ptrs(pearl_wob_handles[L][rank], &bp, &bp_bytes, &bpeel, &bpeel_bytes) &&\n"
            "            bp && bp_bytes >= 16) {\n"
            "          t[dsk::kL2pfWob].p[0] = bp;\n"
            "          t[dsk::kL2pfWob].n[0] = bp_bytes;\n"
            "          t[dsk::kL2pfWob].p[1] = (bpeel && bpeel_bytes >= 16) ? bpeel : nullptr;\n"
            "          t[dsk::kL2pfWob].n[1] = (bpeel && bpeel_bytes >= 16) ? bpeel_bytes : 0;\n"
            "        }\n"
            "      }\n"
            "    }\n"
            "  }\n"
            "  fork(sc);",
        ),
    ]
    old_ix_wqb_bug = (
        "    if (idx_src(L)) {\n"
        "      dsk::GemvCfg cq = c8k;\n"
        "      if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
        "      dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, &qseg[1], 1, kQLora, cq, sb, nullptr, nullptr, nullptr, nullptr);\n"
        "    }"
    )
    if old_ix_wqb_bug in model_cu_path.read_text():
        model_cu_v070_replacements.append(
            (
                old_ix_wqb_bug,
                "    if (idx_src(L)) {\n"
                "      if (R > dsk::kLowRows && unfused16()) {\n"
                "        dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, sb, norm_nt(c8k, R));\n"
                "        if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)\n"
                "          dsk::gemv_fp8_r16_mt2(oq, os, R, &qseg[1], 1, kQLora, c8k, sb, sk_ix);\n"
                "        else\n"
                "          dsk::gemv_fp8_multi(oq, os, R, &qseg[1], 1, kQLora, c8k, sb, sk_ix);\n"
                "      } else {\n"
                "        dsk::GemvCfg cq = c8k;\n"
                "        if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;\n"
                "        dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, &qseg[1], 1, kQLora, cq, sb, nullptr, nullptr, nullptr, sk_ix);\n"
                "      }\n"
                "    }",
            )
        )
    patch_file(model_cu_path, model_cu_v070_replacements, "PEARL_V4_V070")

    patch_file(
        eng / "model" / "spec.cu",
        [
            (
                "  const cudaGraphExec_t e = spec_graph(scan_ctx(pos_last));\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
                "  const cudaGraphExec_t e = spec_graph(scan_ctx(pos_last));\n"
                "  if (pearl_rt) pearl_rt->wait_prep_quiesce();  // PEARL_V4_V070\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
            ),
            (
                "  const cudaGraphExec_t e = spec_graph(scan_ctx(std::min(pos_bound, opt.max_ctx - 1)));\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
                "  const cudaGraphExec_t e = spec_graph(scan_ctx(std::min(pos_bound, opt.max_ctx - 1)));\n"
                "  if (pearl_rt) pearl_rt->wait_prep_quiesce();\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
            ),
            (
                "  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(pos_last));\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
                "  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(pos_last));\n"
                "  if (pearl_rt) pearl_rt->wait_prep_quiesce();\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
            ),
            (
                "  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(std::min(b.pos_bound, opt.max_ctx - 1)), in.copy_on != 0);\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
                "  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(std::min(b.pos_bound, opt.max_ctx - 1)), in.copy_on != 0);\n"
                "  if (pearl_rt) pearl_rt->wait_prep_quiesce();\n"
                "  const int slot = (int)(n % ops::kOutSlots);\n"
                "  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));\n"
                "  CUDA_CHECK(cudaGraphLaunch(e, st));",
            ),
        ],
        "PEARL_V4_V070",
    )

    patch_file(
        eng / "model" / "prefill.cu",
        [
            (
                "  int reg_wq_wkv = 0, reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_wob = 0, reg_sh13 = 0;",
                "  int reg_wq_wkv = 0, reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_toa_wqb4 = 0, reg_wob = 0, reg_sh13 = 0;  // PEARL_V4_V070",
            ),
            (
                "    if (do_toa_wqb && L < 20 && pf->toa && g.wqb && g.sqb) {\n"
                "      for (int k = 0; k < kRanks; ++k) {\n"
                "        if (pearl_toa_wqb_handles[L][k] < 0) {\n"
                "          int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqb + k * wqb_b, g.sqb + k * sqb_b, kQ, kQLora, st);\n"
                "          if (h >= 0) { pearl_toa_wqb_handles[L][k] = h; ++reg_toa_wqb; }\n"
                "        }\n"
                "      }\n"
                "      if (pearl_wqb_handles[L] < 0 && pearl_toa_wqb_handles[L][rank] >= 0)\n"
                "        pearl_wqb_handles[L] = pearl_toa_wqb_handles[L][rank];  // zero-VRAM alias for decode!\n"
                "    } else if (do_wqb && pearl_wqb_handles[L] < 0 && lw[L].wqb && lw[L].sqb) {",
                "    if (do_toa_wqb && L < 20 && pf->toa && g.wqb && g.sqb) {\n"
                "      if (pearl_rt->fuse_toa_wqb() && kRanks == 4) {\n"
                "        if (pearl_toa_wqb4_h[L] < 0) {\n"
                "          int h = pearl_rt->register_infer_layer_fp8_cat4(\n"
                "              \"toa_wqb_L\" + std::to_string(L), g.wqb,\n"
                "              reinterpret_cast<const uint32_t*>(g.sqb), 4 * kQ, kQLora, kQ);\n"
                "          if (h >= 0) { pearl_toa_wqb4_h[L] = h; ++reg_toa_wqb4; }\n"
                "        }\n"
                "        const int dec_stride = pearl_rt->decode_layer_stride();\n"
                "        if (do_wqb && pearl_rt->decode_enabled() && dec_stride > 0 && (L % dec_stride) == 0 &&\n"
                "            pearl_wqb_handles[L] < 0 && lw[L].wqb && lw[L].sqb) {\n"
                "          int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wqb, lw[L].sqb, kQ, kQLora, st);\n"
                "          if (h >= 0) { pearl_wqb_handles[L] = h; ++reg_wqb; }\n"
                "        }\n"
                "      } else {\n"
                "        for (int k = 0; k < kRanks; ++k) {\n"
                "          if (pearl_toa_wqb_handles[L][k] < 0) {\n"
                "            int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqb + k * wqb_b, g.sqb + k * sqb_b, kQ, kQLora, st);\n"
                "            if (h >= 0) { pearl_toa_wqb_handles[L][k] = h; ++reg_toa_wqb; }\n"
                "          }\n"
                "        }\n"
                "        if (pearl_wqb_handles[L] < 0 && pearl_toa_wqb_handles[L][rank] >= 0)\n"
                "          pearl_wqb_handles[L] = pearl_toa_wqb_handles[L][rank];  // zero-VRAM alias for decode!\n"
                "      }\n"
                "    } else if (do_wqb && pearl_wqb_handles[L] < 0 && lw[L].wqb && lw[L].sqb) {",
            ),
            (
                '  if (rank == 0 && (reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_wkv=%d wq_a=%d wkv=%d wq_b=%d toa_wqb=%d wo_b=%d sh13=%d (total=%d)\\n",\n'
                "                reg_wq_wkv, reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_wob, reg_sh13,\n"
                "                reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_wob + reg_sh13);",
                '  if (rank == 0 && (reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_toa_wqb4 + reg_wob + reg_sh13) > 0)\n'
                '    std::printf("pearl[rank 0]: registered VRAM-slim FP8 layers: wq_wkv=%d wq_a=%d wkv=%d wq_b=%d toa_wqb=%d toa_wqb4=%d wo_b=%d sh13=%d (total=%d)\\n",\n'
                "                reg_wq_wkv, reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_toa_wqb4, reg_wob, reg_sh13,\n"
                "                reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_toa_wqb4 + reg_wob + reg_sh13);",
            ),
            (
                "    const int n4 = n & ~3;\n"
                "    if (pearl_rt && L < 20 && n4 > 0) {\n"
                "      int hs[kRanks];\n"
                "      bf16* outs[kRanks];",
                "    const int n4 = n & ~3;\n"
                "    if (pearl_rt && L < 20 && kRanks == 4 && pearl_toa_wqb4_h[L] >= 0 && n4 > 0) {\n"
                "      bf16* const out0 = p.q + (size_t)0 * n * kQ;\n"
                "      bf16* const out1 = p.q + (size_t)1 * n * kQ;\n"
                "      bf16* const out2 = p.q + (size_t)2 * n * kQ;\n"
                "      bf16* const out3 = p.q + (size_t)3 * n * kQ;\n"
                "      if (pearl_rt->try_infer_gemm_fp8_split4(pearl_toa_wqb4_h[L], n4, p.qr, out0, out1, out2, out3, kQ, st)) {\n"
                "        if (n > n4) {\n"
                "          for (int k = 0; k < kRanks; ++k) {\n"
                "            const dsk::Fp8Seg qseg_t{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + ((size_t)k * n + n4) * kQ, kQ};\n"
                "            dsk::gemm_fp8_p(qq_loc + (size_t)n4 * kQLora, qs_loc + (size_t)n4 * (kQLora / 32), n - n4, &qseg_t, 1, kQLora, st);\n"
                "          }\n"
                "        }\n"
                "        return;\n"
                "      }\n"
                "    }\n"
                "    if (pearl_rt && L < 20 && n4 > 0) {\n"
                "      int hs[kRanks];\n"
                "      bf16* outs[kRanks];",
            ),
            (
                "uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced,\n"
                "                        int lbeg, int lend) {\n"
                "  return d_->prefill(a, M, sp, handle, snaps, ced, lbeg, lend);\n"
                "}",
                "uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced,\n"
                "                        int lbeg, int lend) {\n"
                "  if (d_->pearl_rt) d_->pearl_rt->touch_active();  // PEARL_V4_V070\n"
                "  return d_->prefill(a, M, sp, handle, snaps, ced, lbeg, lend);\n"
                "}",
            ),
            (
                "  d_->prefill_pair(slot0, M0, handle0, sp0, slot1, M1, handle1, sp1, lbeg, lend, out0, out1);",
                "  if (d_->pearl_rt) d_->pearl_rt->touch_active();  // PEARL_V4_V070\n"
                "  d_->prefill_pair(slot0, M0, handle0, sp0, slot1, M1, handle1, sp1, lbeg, lend, out0, out1);",
            ),
            (
                "  return d_->prefill_ced_replay(P, sp, handle, snaps, lbeg, lend);",
                "  if (d_->pearl_rt) d_->pearl_rt->touch_active();  // PEARL_V4_V070\n"
                "  return d_->prefill_ced_replay(P, sp, handle, snaps, lbeg, lend);",
            ),
        ],
        "PEARL_V4_V070",
    )

    # 14. Wave A + Wave B: Bug A fix (run_local_wqb BF16 -> FP8 qq_loc/qs_loc), comm-shadow prestage_infer_a_fp8
    #     for TOA wq_b (hiding A-prep behind kv_write/compressor/allgather/indexer), and PEARL_INFER_SHARED_SHADOW_ONLY.
    #     Uses distinct marker "PEARL_V4_WAVE_AB" so it applies cleanly to both fresh and v0.7.0-patched ds41f trees.
    patch_file(
        eng / "model" / "prefill.cu",
        [
            (
                '      if (pearl_rt->try_infer_gemm_fp8_split4(pearl_toa_wqb4_h[L], n4, p.qr, out0, out1, out2, out3, kQ, st)) {',
                '      if (pearl_rt->try_infer_gemm_fp8_split4(pearl_toa_wqb4_h[L], n4, qq_loc, qs_loc, out0, out1, out2, out3, kQ, st)) {  // PEARL_V4_WAVE_AB',
            ),
            (
                "    if (pack_qkv) {\n"
                "      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);\n"
                "      dsk::act_quant(p.qr, n, kQLora, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), st);\n"
                "      attn::kv_write(U(p.kvx + (size_t)r0 * kHead), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);\n"
                "    }",
                "    if (pack_qkv) {\n"
                "      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);\n"
                "      dsk::act_quant(p.qr, n, kQLora, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), st);\n"
                "      if (pearl_rt && toa && !need_q_ag && L < 20 && (n & ~3) > 0) {\n"
                "        const int wqb_pre_h = (kRanks == 4 && pearl_toa_wqb4_h[L] >= 0) ? pearl_toa_wqb4_h[L] : pearl_toa_wqb_handles[L][0];\n"
                "        if (wqb_pre_h >= 0) {\n"
                "          pearl_rt->prestage_infer_a_fp8(wqb_pre_h, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), n & ~3, st);\n"
                "        }\n"
                "      }\n"
                "      attn::kv_write(U(p.kvx + (size_t)r0 * kHead), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);\n"
                "    }",
            ),
            (
                "  } else {\n"
                "    comm::allgather_multi(ch, ag, nag, st);\n"
                "    // the window: the 127 positions before the chunk (none in the replay), then the chunk's own keys.\n"
                "    // Overlap ring_copy (+ kv_write + compressor_emit_p when not packed/local) on p.cs with wq_b on st.\n"
                "    cs_after(p, st, 0);",
                "  } else {\n"
                "    comm::allgather_multi(ch, ag, nag, st);\n"
                "    if (pearl_rt && toa && need_q_ag && L < 20 && (n & ~3) > 0) {\n"
                "      const int wqb_pre_h = (kRanks == 4 && pearl_toa_wqb4_h[L] >= 0) ? pearl_toa_wqb4_h[L] : pearl_toa_wqb_handles[L][0];\n"
                "      if (wqb_pre_h >= 0) {\n"
                "        pearl_rt->prestage_infer_a_fp8(wqb_pre_h, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), n & ~3, st);\n"
                "      }\n"
                "    }\n"
                "    // the window: the 127 positions before the chunk (none in the replay), then the chunk's own keys.\n"
                "    // Overlap ring_copy (+ kv_write + compressor_emit_p when not packed/local) on p.cs with wq_b on st.\n"
                "    cs_after(p, st, 0);",
            ),
            (
                '  const bool do_shared = std::getenv("PEARL_INFER_SHARED") && std::atoi(std::getenv("PEARL_INFER_SHARED")) != 0;  // PEARL_V4_SHARED_FP8',
                '  const bool do_shared_shadow = std::getenv("PEARL_INFER_SHARED_SHADOW_ONLY") && std::atoi(std::getenv("PEARL_INFER_SHARED_SHADOW_ONLY")) != 0;\n'
                '  const bool do_shared = (std::getenv("PEARL_INFER_SHARED") && std::atoi(std::getenv("PEARL_INFER_SHARED")) != 0) || do_shared_shadow;  // PEARL_V4_SHARED_FP8',
            ),
            (
                "    pearl_shared_slice(L, M, Mh, 0, st);\n"
                "    rs_join(p, st);  // ag(B) done; p.cs now free for sh(B) overlapped with FULL-M bkt+up!\n"
                "    if (prof) pev_rec(7, st);\n"
                "    // 3. Launch sh(B) on p.cs overlapped with FULL-M bkt+up on st (zero up split!)\n"
                "    cs_after(p, st, 2);\n"
                "    pearl_shared_slice(L, M, M - Mh, Mh, p.cs);",
                "    if (pearl_rt && pearl_rt->infer_shared_shadow_only()) {\n"
                "      dsk::moe_shared_slice(p.yq, p.ys, M, Mh, 0, kExperts, w.moe, p.moe_ws, st);\n"
                "    } else {\n"
                "      pearl_shared_slice(L, M, Mh, 0, st);\n"
                "    }\n"
                "    rs_join(p, st);  // ag(B) done; p.cs now free for sh(B) overlapped with FULL-M bkt+up!\n"
                "    if (prof) pev_rec(7, st);\n"
                "    // 3. Launch sh(B) on p.cs overlapped with FULL-M bkt+up on st (zero up split!)\n"
                "    cs_after(p, st, 2);\n"
                "    pearl_shared_slice(L, M, M - Mh, Mh, p.cs);",
            ),
        ],
        "PEARL_V4_WAVE_AB",
    )

    # 15. Wave C: Comm-shadow prestage_infer_a_fp8 for fused [wq_a; wkv] (prefill_paired C0 after boundary_p +
    #     single-chunk ffn_p after boundary_p) and wo_b Half-1 Slice-0 (split Half-1 gemm_woa_fp8_pq_grouped_p
    #     ahead of run_abnd_gate(0) + launch_ag(0) in ffn_p plan.ab and ffn_front_ab_p).
    #     Uses distinct marker "PEARL_V4_WAVE_C" so it applies cleanly to both fresh and PEARL_V4_WAVE_AB trees.
    prefill_cu_post_ab = prefill_cu_path.read_text()
    wave_c_replacements: list[tuple[str, str]] = [
        (
            "    const int nL = L + 1 < kLayers && !next_is_engram ? L + 1 : -1;\n"
            "    boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,\n"
            "               p.a_comb);",
            "    const int nL = L + 1 < kLayers && !next_is_engram ? L + 1 : -1;\n"
            "    boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,\n"
            "               p.a_comb);\n"
            "    if (allow_pre_engram && bos2 < 0 && pearl_rt && nL >= 0 && nL < 20 && (n & ~3) > 0) {  // PEARL_V4_WAVE_C\n"
            "      const int wq_pre_h = (pearl_wq_wkv_handles[nL] >= 0) ? pearl_wq_wkv_handles[nL] : pearl_wqa_handles[nL];\n"
            "      if (wq_pre_h >= 0) {\n"
            "        pearl_rt->prestage_infer_a_fp8(wq_pre_h, p.yq + (size_t)r0 * kDim,\n"
            "                                       p.ys + (size_t)r0 * (kDim / 32), n & ~3, st);\n"
            "      }\n"
            "    }",
        ),
        (
            "  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;\n"
            "  boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,\n"
            "             p.a_comb);",
            "  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;\n"
            "  boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,\n"
            "             p.a_comb);\n"
            "  if (allow_pre_engram && bos2 < 0 && pearl_rt && nL >= 0 && nL < 20 && (n & ~3) > 0) {\n"
            "    const int wq_pre_h = (pearl_wq_wkv_handles[nL] >= 0) ? pearl_wq_wkv_handles[nL] : pearl_wqa_handles[nL];\n"
            "    if (wq_pre_h >= 0) {\n"
            "      pearl_rt->prestage_infer_a_fp8(wq_pre_h, p.yq + (size_t)r0 * kDim,\n"
            "                                     p.ys + (size_t)r0 * (kDim / 32), n & ~3, st);\n"
            "    }\n"
            "  }",
        ),
    ]
    # ffn_p (plan.ab) Half-1 wo_b Slice-0 comm-shadow pre-stage (disjoint p.oq/p.os rows [k*n + Qh .. k*n + Qh + nh1))
    ffn_ab_wo_def_old = (
        "    auto run_wo_grouped_pq_half = [&](int h) {\n"
        "      const PLayer& g = p.pl[L];\n"
        "      const int off = h * Qh;\n"
        "      const int nh = std::max(0, std::min(Qh, n - off));\n"
        "      if (nh <= 0) return;\n"
        "      const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);\n"
        "      const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);\n"
        "      const uint8_t* const os_all = oq_all + oq_all_sz;\n"
        "      const int nslices = kRanks - plan.k0;\n"
        "      dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, off, nh, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
        "                                     plan.k0, nslices, p.oq, p.os, st);"
    )
    ffn_ab_wo_def_new = (
        "    auto run_wo_grouped_pq_half = [&](int h, bool woa_done = false) {\n"
        "      const PLayer& g = p.pl[L];\n"
        "      const int off = h * Qh;\n"
        "      const int nh = std::max(0, std::min(Qh, n - off));\n"
        "      if (nh <= 0) return;\n"
        "      const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);\n"
        "      const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);\n"
        "      const uint8_t* const os_all = oq_all + oq_all_sz;\n"
        "      const int nslices = kRanks - plan.k0;\n"
        "      if (!woa_done) {\n"
        "        dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, off, nh, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
        "                                       plan.k0, nslices, p.oq, p.os, st);\n"
        "      }"
    )
    ffn_ab_wo_call_old = (
        "    if (plan.grouped_pq) run_wo_grouped_pq_half(0);\n"
        "    else if (plan.legacy_wo) run_wo_half(0);\n"
        "    else if (plan.legacy_wob3) run_wob3_half(0);\n"
        "    run_abnd_gate(0);\n"
        "    if (prof && (plan.legacy_wo || plan.grouped_pq)) pev_rec(4, st);\n"
        "    cs_after(p, st, 0);\n"
        "    launch_ag(0);\n"
        "    if (plan.grouped_pq) run_wo_grouped_pq_half(1);"
    )
    ffn_ab_wo_call_new = (
        "    bool wo1_pre = false;\n"
        "    if (plan.grouped_pq) {\n"
        "      run_wo_grouped_pq_half(0);\n"
        "      const int nh1 = std::max(0, std::min(Qh, n - Qh));\n"
        "      const int nh1_4 = nh1 & ~3;\n"
        "      static const bool hoist_wo1 = std::getenv(\"PEARL_HOIST_WOA_H1\") && std::atoi(std::getenv(\"PEARL_HOIST_WOA_H1\")) != 0;\n"
        "      if (hoist_wo1 && pearl_rt && pearl_rt->infer_mine_enabled() && L < 20 && nh1_4 > 0 && pearl_wob_handles[L][plan.k0] >= 0) {\n"
        "        const PLayer& g = p.pl[L];\n"
        "        const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);\n"
        "        const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);\n"
        "        const uint8_t* const os_all = oq_all + oq_all_sz;\n"
        "        const int nslices = kRanks - plan.k0;\n"
        "        dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, Qh, nh1, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
        "                                       plan.k0, nslices, p.oq, p.os, st);\n"
        "        const size_t oq_base1 = (size_t)plan.k0 * n + Qh;\n"
        "        pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][plan.k0], p.oq + oq_base1 * kOPart,\n"
        "                                       p.os + oq_base1 * (kOPart / 32), nh1_4, st);\n"
        "        wo1_pre = true;\n"
        "      }\n"
        "    }\n"
        "    else if (plan.legacy_wo) run_wo_half(0);\n"
        "    else if (plan.legacy_wob3) run_wob3_half(0);\n"
        "    run_abnd_gate(0);\n"
        "    if (prof && (plan.legacy_wo || plan.grouped_pq)) pev_rec(4, st);\n"
        "    cs_after(p, st, 0);\n"
        "    launch_ag(0);\n"
        "    if (plan.grouped_pq) run_wo_grouped_pq_half(1, wo1_pre);"
    )
    if ffn_ab_wo_def_old in prefill_cu_post_ab and ffn_ab_wo_call_old in prefill_cu_post_ab:
        wave_c_replacements.append((ffn_ab_wo_def_old, ffn_ab_wo_def_new))
        wave_c_replacements.append((ffn_ab_wo_call_old, ffn_ab_wo_call_new))

    # ffn_front_ab_p (prefill_paired) Half-1 wo_b Slice-0 comm-shadow pre-stage
    front_ab_wo_def_old = (
        "\n  auto run_wo_grouped_pq_half = [&](int h) {\n"
        "    const PLayer& g = p.pl[L];\n"
        "    const int off = h * Qh;\n"
        "    const int nh = std::max(0, std::min(Qh, n - off));\n"
        "    if (nh <= 0) return;\n"
        "    const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);\n"
        "    const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);\n"
        "    const uint8_t* const os_all = oq_all + oq_all_sz;\n"
        "    const int nslices = kRanks - plan.k0;\n"
        "    dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, off, nh, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
        "                                   plan.k0, nslices, p.oq, p.os, st);"
    )
    front_ab_wo_def_new = (
        "\n  auto run_wo_grouped_pq_half = [&](int h, bool woa_done = false) {\n"
        "    const PLayer& g = p.pl[L];\n"
        "    const int off = h * Qh;\n"
        "    const int nh = std::max(0, std::min(Qh, n - off));\n"
        "    if (nh <= 0) return;\n"
        "    const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);\n"
        "    const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);\n"
        "    const uint8_t* const os_all = oq_all + oq_all_sz;\n"
        "    const int nslices = kRanks - plan.k0;\n"
        "    if (!woa_done) {\n"
        "      dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, off, nh, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
        "                                     plan.k0, nslices, p.oq, p.os, st);\n"
        "    }"
    )
    front_ab_wo_call_old = (
        "\n  if (plan.grouped_pq) run_wo_grouped_pq_half(0);\n"
        "  else if (plan.legacy_wo) run_wo_half(0);\n"
        "  else if (plan.legacy_wob3) run_wob3_half(0);\n"
        "  run_abnd_gate(0);\n"
        "  cs_after(p, st, 0);\n"
        "  launch_ag(0);\n"
        "  if (plan.grouped_pq) run_wo_grouped_pq_half(1);"
    )
    front_ab_wo_call_new = (
        "\n  bool wo1_pre = false;\n"
        "  if (plan.grouped_pq) {\n"
        "    run_wo_grouped_pq_half(0);\n"
        "    const int nh1 = std::max(0, std::min(Qh, n - Qh));\n"
        "    const int nh1_4 = nh1 & ~3;\n"
        "    static const bool hoist_wo1 = std::getenv(\"PEARL_HOIST_WOA_H1\") && std::atoi(std::getenv(\"PEARL_HOIST_WOA_H1\")) != 0;\n"
        "    if (hoist_wo1 && pearl_rt && pearl_rt->infer_mine_enabled() && L < 20 && nh1_4 > 0 && pearl_wob_handles[L][plan.k0] >= 0) {\n"
        "      const PLayer& g = p.pl[L];\n"
        "      const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);\n"
        "      const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);\n"
        "      const uint8_t* const os_all = oq_all + oq_all_sz;\n"
        "      const int nslices = kRanks - plan.k0;\n"
        "      dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, Qh, nh1, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
        "                                     plan.k0, nslices, p.oq, p.os, st);\n"
        "      const size_t oq_base1 = (size_t)plan.k0 * n + Qh;\n"
        "      pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][plan.k0], p.oq + oq_base1 * kOPart,\n"
        "                                     p.os + oq_base1 * (kOPart / 32), nh1_4, st);\n"
        "      wo1_pre = true;\n"
        "    }\n"
        "  }\n"
        "  else if (plan.legacy_wo) run_wo_half(0);\n"
        "  else if (plan.legacy_wob3) run_wob3_half(0);\n"
        "  run_abnd_gate(0);\n"
        "  cs_after(p, st, 0);\n"
        "  launch_ag(0);\n"
        "  if (plan.grouped_pq) run_wo_grouped_pq_half(1, wo1_pre);"
    )
    if front_ab_wo_def_old in prefill_cu_post_ab and front_ab_wo_call_old in prefill_cu_post_ab:
        wave_c_replacements.append((front_ab_wo_def_old, front_ab_wo_def_new))
        wave_c_replacements.append((front_ab_wo_call_old, front_ab_wo_call_new))

    # prefill_paired C0 [wq_a; wkv] comm-shadow pre-stage (hides C0 nL A-prep behind C1 DMR+RS+boundary_p!)
    paired_c0_bnd_old = (
        "    use_half(0);\n"
        "    if (!dsk::moe_down_p24a_dmr_paired(ch, p.moe_ws, M0, M1, 0, kExperts, Q0, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1],\n"
        "                                       true, hq_perm0))\n"
        "      die(\"prefill_paired: dmr(C0) declined\");\n"
        "    boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);"
    )
    paired_c0_bnd_new = (
        "    use_half(0);\n"
        "    if (!dsk::moe_down_p24a_dmr_paired(ch, p.moe_ws, M0, M1, 0, kExperts, Q0, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1],\n"
        "                                       true, hq_perm0))\n"
        "      die(\"prefill_paired: dmr(C0) declined\");\n"
        "    boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);\n"
        "    if (pearl_rt && nL >= 0 && nL < 20 && (p.n & ~3) > 0) {\n"
        "      const int wq_pre_h = (pearl_wq_wkv_handles[nL] >= 0) ? pearl_wq_wkv_handles[nL] : pearl_wqa_handles[nL];\n"
        "      if (wq_pre_h >= 0) {\n"
        "        pearl_rt->prestage_infer_a_fp8(wq_pre_h, p.yq + (size_t)p.r0 * kDim,\n"
        "                                       p.ys + (size_t)p.r0 * (kDim / 32), p.n & ~3, st);\n"
        "      }\n"
        "    }"
    )
    if paired_c0_bnd_old in prefill_cu_post_ab:
        wave_c_replacements.append((paired_c0_bnd_old, paired_c0_bnd_new))

    patch_file(prefill_cu_path, wave_c_replacements, "PEARL_V4_WAVE_C")

    # 16. v0.10.0 Batch 1: 91.4% Prefill A-Prep Hiding + M=512 Woven-Chunk Batching + Decode-Gap B-Rotation Commit.
    #     - Hoists wo_a(H0) ahead of wo_b(k=0), pre-staging wo_b(k=0) behind wo_a(H0) AND wo_b H0[plan.k0] behind
    #       wo_b(k=0) GEMM via 2-slot ping-pong prestage_infer_a_fp8 (0 B extra VRAM, disjoint p.oq slices!).
    #     - Pre-stages C1 [wq_a; wkv] right after C0 H1 in ffn_front_ab_p (17/20 non-fresh layers, alias-free!).
    #     - Batches M=512 (Q=128) non-grouped 4-slice wo_b into disjoint p.oq slots + 2-slot prestage +
    #       try_infer_gemm_fp8_pipelined.
    #     - Note: stream-ordered commit_staged_b(st) on decode steps is applied by patches/ds41-fast-tier-a.patch.
    #     Uses distinct marker "PEARL_V4_BATCH1" for 2-pass idempotency on fresh and Wave-C-patched Mia v1.9.1 trees.
    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "  std::array<int, kLayers> pearl_toa_wqb4_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_V070\n"
                "  void pearl_register_prefill_layers();",
                "  std::array<int, kLayers> pearl_toa_wqb4_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_V070\n"
                "  bool pearl_woa_h0_hoisted = false;  // PEARL_V4_BATCH1\n"
                "  int pearl_c1_wq_pre_h = -1;\n"
                "  const uint8_t* pearl_c1_wq_pre_yq = nullptr;\n"
                "  const uint8_t* pearl_c1_wq_pre_ys = nullptr;\n"
                "  int pearl_c1_wq_pre_n = 0;\n"
                "  void pearl_register_prefill_layers();",
            )
        ],
        "PEARL_V4_BATCH1",
    )

    prefill_cu_post_c = prefill_cu_path.read_text()
    batch1_replacements: list[tuple[str, str]] = [
        (
            "void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {\n"
            "  NVTX_RANGE(\"attn L%02d\", L);",
            "void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {\n"
            "  NVTX_RANGE(\"attn L%02d\", L);\n"
            "  pearl_woa_h0_hoisted = false;  // PEARL_V4_BATCH1",
        ),
        (
            "          if (plan.grouped_pq) {\n"
            "            const int n4 = n & ~3;\n"
            "            for (int k = 0; k < plan.k0; ++k) {\n"
            "              dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                     g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
            "              const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                     p.part + (size_t)k * Q * kDim, kDim};\n"
            "              if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
            "                  pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq, p.os,\n"
            "                                               p.part + (size_t)k * Q * kDim, n4, st, false)) {\n"
            "                if (n > n4) {\n"
            "                  const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                           g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                           p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                  dsk::gemm_fp8_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4, &bseg_t, 1, kOPart, st);\n"
            "                }\n"
            "              } else {\n"
            "                dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
            "              }\n"
            "            }\n"
            "          } else {\n"
            "            static const bool pf_sum4_fuse =\n"
            "                !std::getenv(\"DSGB10_PF_SUM4_FUSE\") || std::atoi(std::getenv(\"DSGB10_PF_SUM4_FUSE\")) != 0;\n"
            "            const bool fuse_s4 = pf_sum4_fuse && n >= 256;\n"
            "            for (int k = 0; k < kRanks; ++k) {\n"
            "              if (attn_fp8) {\n"
            "                dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                       g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
            "              } else if (pf_woa_fp8 && n >= 256) {\n"
            "                dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                    kOGroupRows, p.oq, p.os, st);\n"
            "              } else {\n"
            "                dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                kOGroupRows, nullptr, p.oq, p.os, st);\n"
            "              }\n"
            "              const int n4 = n & ~3;\n"
            "              if (fuse_s4 && k == kRanks - 1) {\n"
            "                if (!plan.legacy_wob3) {\n"
            "                  const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                         g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};\n"
            "                  if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
            "                      pearl_rt->try_infer_gemm_fp8_sum4(pearl_wob_handles[L][k], p.oq, p.os, p.sub, n4,\n"
            "                                                        p.part, (size_t)Q * kDim, st)) {\n"
            "                    if (n > n4) {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.sub + (size_t)n4 * kDim, kDim};\n"
            "                      dsk::gemm_fp8_sum4_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4,\n"
            "                                           bseg_t, kOPart, p.part + (size_t)n4 * kDim, (size_t)Q * kDim, st);\n"
            "                    }\n"
            "                  } else {\n"
            "                    dsk::gemm_fp8_sum4_p(p.oq, p.os, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);\n"
            "                  }\n"
            "                }\n"
            "              } else {\n"
            "                const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                       p.part + (size_t)k * Q * kDim, kDim};\n"
            "                if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
            "                    pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq, p.os,\n"
            "                                                 p.part + (size_t)k * Q * kDim, n4, st, false)) {\n"
            "                  if (n > n4) {\n"
            "                    const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                             g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                             p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                    dsk::gemm_fp8_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4, &bseg_t, 1, kOPart, st);\n"
            "                  }\n"
            "                } else {\n"
            "                  dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
            "                }\n"
            "              }\n"
            "            }\n"
            "            if (!fuse_s4) dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);\n"
            "          }",
            "          if (plan.grouped_pq) {\n"
            "            const int n4 = n & ~3;\n"
            "            const int Qh_hoist = Q / 2;\n"
            "            const int nh0 = std::max(0, std::min(Qh_hoist, n));\n"
            "            const int nh0_4 = nh0 & ~3;\n"
            "            const int nslices = kRanks - plan.k0;\n"
            "            for (int k = 0; k < plan.k0; ++k) {\n"
            "              dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                     g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
            "              // PEARL_V4_BATCH1: hoist wo_a(H0) ahead of wo_b(k=plan.k0-1) GEMM (disjoint p.oq[k>=plan.k0]):\n"
            "              //   1) pre-stage wo_b(k=0) behind hoisted wo_a(H0) (slot A)\n"
            "              //   2) hoist wo_a(H0) on st (writes p.oq[plan.k0*n .. kRanks*n), disjoint from p.oq[0..n)!)\n"
            "              //   3) pre-stage wo_b H0[plan.k0] behind wo_b(k=0) GEMM (slot B via 2-slot ping-pong!)\n"
            "              static const bool hoist_wo0 = std::getenv(\"PEARL_HOIST_WOA_H0\") && std::atoi(std::getenv(\"PEARL_HOIST_WOA_H0\")) != 0;\n"
            "              if (hoist_wo0 && k == plan.k0 - 1 && plan.k0 >= 1 && nslices >= 1 && L < 20 &&\n"
            "                  pearl_rt && pearl_rt->infer_mine_enabled() && n4 > 0 && nh0_4 > 0 &&\n"
            "                  pearl_wob_handles[L][k] >= 0) {\n"
            "                pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][k], p.oq, p.os, n4, st);\n"
            "                dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, 0, nh0, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,\n"
            "                                               plan.k0, nslices, p.oq, p.os, st);\n"
            "                pearl_woa_h0_hoisted = true;\n"
            "                if (pearl_wob_handles[L][plan.k0] >= 0) {\n"
            "                  const size_t oq_base0 = (size_t)plan.k0 * n;\n"
            "                  pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][plan.k0], p.oq + oq_base0 * kOPart,\n"
            "                                                 p.os + oq_base0 * (kOPart / 32), nh0_4, st);\n"
            "                }\n"
            "              }\n"
            "              const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                     p.part + (size_t)k * Q * kDim, kDim};\n"
            "              if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
            "                  pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq, p.os,\n"
            "                                               p.part + (size_t)k * Q * kDim, n4, st, false)) {\n"
            "                if (n > n4) {\n"
            "                  const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                           g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                           p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                  dsk::gemm_fp8_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4, &bseg_t, 1, kOPart, st);\n"
            "                }\n"
            "              } else {\n"
            "                dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
            "              }\n"
            "            }\n"
            "          } else {\n"
            "            static const bool pf_sum4_fuse =\n"
            "                !std::getenv(\"DSGB10_PF_SUM4_FUSE\") || std::atoi(std::getenv(\"DSGB10_PF_SUM4_FUSE\")) != 0;\n"
            "            const bool fuse_s4 = pf_sum4_fuse && n >= 256;\n"
            "            const int n4 = n & ~3;\n"
            "            // PEARL_V4_BATCH1: M=512 (Q=128) & non-grouped woven-chunk 4-slice wo_b batching.\n"
            "            // p.oq/p.os hold padded >= kRanks*n rows, so all kRanks wo_a slices land in disjoint slots,\n"
            "            // slices 0 & 1 pre-stage behind wo_a(1..3) via 2-slot ping-pong, and wo_b runs pipelined!\n"
            "            bool all_wob_reg = (!plan.legacy_wob3 && pearl_rt && pearl_rt->infer_mine_enabled() && L < 20 && n4 > 0 && kRanks >= 2);\n"
            "            for (int k = 0; all_wob_reg && k < kRanks; ++k) {\n"
            "              if (pearl_wob_handles[L][k] < 0) all_wob_reg = false;\n"
            "            }\n"
            "            if (all_wob_reg) {\n"
            "              pearl::PearlRuntime::InferFp8Slice slices[kRanks];\n"
            "              for (int k = 0; k < kRanks; ++k) {\n"
            "                uint8_t* const oq_k = p.oq + (size_t)k * n * kOPart;\n"
            "                uint8_t* const os_k = p.os + (size_t)k * n * (kOPart / 32);\n"
            "                if (attn_fp8) {\n"
            "                  dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                         g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, oq_k, os_k, st);\n"
            "                } else if (pf_woa_fp8 && n >= 256) {\n"
            "                  dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                      kOGroupRows, oq_k, os_k, st);\n"
            "                } else {\n"
            "                  dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                  kOGroupRows, nullptr, oq_k, os_k, st);\n"
            "                }\n"
            "                if (k < 2) {\n"
            "                  pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][k], oq_k, os_k, n4, st);\n"
            "                }\n"
            "                const bool is_s4 = (fuse_s4 && k == kRanks - 1);\n"
            "                slices[k].handle = pearl_wob_handles[L][k];\n"
            "                slices[k].d_x_fp8 = oq_k;\n"
            "                slices[k].d_x_ue8m0 = os_k;\n"
            "                slices[k].d_out_bf16 = is_s4 ? p.sub : (p.part + (size_t)k * Q * kDim);\n"
            "                slices[k].d_sum3_part = is_s4 ? p.part : nullptr;\n"
            "                slices[k].sum3_slot = is_s4 ? ((size_t)Q * kDim) : 0;\n"
            "              }\n"
            "              if (pearl_rt->try_infer_gemm_fp8_pipelined(slices, kRanks, n4, st)) {\n"
            "                if (n > n4) {\n"
            "                  for (int k = 0; k < kRanks; ++k) {\n"
            "                    const uint8_t* const oq_kt = p.oq + ((size_t)k * n + n4) * kOPart;\n"
            "                    const uint8_t* const os_kt = p.os + ((size_t)k * n + n4) * (kOPart / 32);\n"
            "                    if (fuse_s4 && k == kRanks - 1) {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.sub + (size_t)n4 * kDim, kDim};\n"
            "                      dsk::gemm_fp8_sum4_p(oq_kt, os_kt, n - n4, bseg_t, kOPart,\n"
            "                                           p.part + (size_t)n4 * kDim, (size_t)Q * kDim, st);\n"
            "                    } else {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                      dsk::gemm_fp8_p(oq_kt, os_kt, n - n4, &bseg_t, 1, kOPart, st);\n"
            "                    }\n"
            "                  }\n"
            "                }\n"
            "              } else {\n"
            "                for (int k = 0; k < kRanks; ++k) {\n"
            "                  const uint8_t* const oq_k = p.oq + (size_t)k * n * kOPart;\n"
            "                  const uint8_t* const os_k = p.os + (size_t)k * n * (kOPart / 32);\n"
            "                  if (fuse_s4 && k == kRanks - 1) {\n"
            "                    const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                           g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};\n"
            "                    dsk::gemm_fp8_sum4_p(oq_k, os_k, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);\n"
            "                  } else {\n"
            "                    const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                           g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                           p.part + (size_t)k * Q * kDim, kDim};\n"
            "                    dsk::gemm_fp8_p(oq_k, os_k, n, &bseg, 1, kOPart, st);\n"
            "                  }\n"
            "                }\n"
            "              }\n"
            "            } else {\n"
            "              for (int k = 0; k < kRanks; ++k) {\n"
            "                if (attn_fp8) {\n"
            "                  dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                         g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);\n"
            "                } else if (pf_woa_fp8 && n >= 256) {\n"
            "                  dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                      kOGroupRows, p.oq, p.os, st);\n"
            "                } else {\n"
            "                  dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                  kOGroupRows, nullptr, p.oq, p.os, st);\n"
            "                }\n"
            "                if (fuse_s4 && k == kRanks - 1) {\n"
            "                  if (!plan.legacy_wob3) {\n"
            "                    const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                           g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};\n"
            "                    if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
            "                        pearl_rt->try_infer_gemm_fp8_sum4(pearl_wob_handles[L][k], p.oq, p.os, p.sub, n4,\n"
            "                                                          p.part, (size_t)Q * kDim, st)) {\n"
            "                      if (n > n4) {\n"
            "                        const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                                 g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                                 p.sub + (size_t)n4 * kDim, kDim};\n"
            "                        dsk::gemm_fp8_sum4_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4,\n"
            "                                             bseg_t, kOPart, p.part + (size_t)n4 * kDim, (size_t)Q * kDim, st);\n"
            "                      }\n"
            "                    } else {\n"
            "                      dsk::gemm_fp8_sum4_p(p.oq, p.os, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);\n"
            "                    }\n"
            "                  }\n"
            "                } else {\n"
            "                  const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                         p.part + (size_t)k * Q * kDim, kDim};\n"
            "                  if (pearl_rt && pearl_wob_handles[L][k] >= 0 && n4 > 0 &&\n"
            "                      pearl_rt->try_infer_gemm_fp8(pearl_wob_handles[L][k], p.oq, p.os,\n"
            "                                                   p.part + (size_t)k * Q * kDim, n4, st, false)) {\n"
            "                    if (n > n4) {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                      dsk::gemm_fp8_p(p.oq + (size_t)n4 * kOPart, p.os + (size_t)n4 * (kOPart / 32), n - n4, &bseg_t, 1, kOPart, st);\n"
            "                    }\n"
            "                  } else {\n"
            "                    dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);\n"
            "                  }\n"
            "                }\n"
            "              }\n"
            "            }\n"
            "            if (!fuse_s4) dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);\n"
            "          }",
        ),
    ]
    # ffn_p (plan.ab): skip re-running wo_a(H0) when hoisted ahead of wo_b(k=0)
    ffn_ab_h0_old = (
        "    bool wo1_pre = false;\n"
        "    if (plan.grouped_pq) {\n"
        "      run_wo_grouped_pq_half(0);"
    )
    ffn_ab_h0_new = (
        "    bool wo1_pre = false;\n"
        "    if (plan.grouped_pq) {\n"
        "      const bool wo0_pre = pearl_woa_h0_hoisted;\n"
        "      pearl_woa_h0_hoisted = false;\n"
        "      run_wo_grouped_pq_half(0, wo0_pre);"
    )
    if ffn_ab_h0_old in prefill_cu_post_c:
        batch1_replacements.append((ffn_ab_h0_old, ffn_ab_h0_new))

    # ffn_front_ab_p (prefill_paired): skip hoisted wo_a(H0) + pre-stage C1 [wq_a; wkv] right after C0 H1!
    front_ab_h0_old = (
        "\n  bool wo1_pre = false;\n"
        "  if (plan.grouped_pq) {\n"
        "    run_wo_grouped_pq_half(0);"
    )
    front_ab_h0_new = (
        "\n  bool wo1_pre = false;\n"
        "  if (plan.grouped_pq) {\n"
        "    const bool wo0_pre = pearl_woa_h0_hoisted;\n"
        "    pearl_woa_h0_hoisted = false;\n"
        "    run_wo_grouped_pq_half(0, wo0_pre);"
    )
    front_ab_c1_old = (
        "  if (plan.grouped_pq) run_wo_grouped_pq_half(1, wo1_pre);\n"
        "  else if (plan.legacy_wo) run_wo_half(1);\n"
        "  else if (plan.legacy_wob3) run_wob3_half(1);\n"
        "  run_abnd_gate(1);"
    )
    front_ab_c1_new = (
        "  if (plan.grouped_pq) run_wo_grouped_pq_half(1, wo1_pre);\n"
        "  else if (plan.legacy_wo) run_wo_half(1);\n"
        "  else if (plan.legacy_wob3) run_wob3_half(1);\n"
        "  if (pearl_rt && pearl_c1_wq_pre_h >= 0) {\n"
        "    pearl_rt->prestage_infer_a_fp8(pearl_c1_wq_pre_h, pearl_c1_wq_pre_yq, pearl_c1_wq_pre_ys, pearl_c1_wq_pre_n, st);\n"
        "    pearl_c1_wq_pre_h = -1;\n"
        "  }\n"
        "  run_abnd_gate(1);"
    )
    paired_c1_arm_old = (
        "    attention_p(L, a0, M0, snaps0);\n"
        "    ffn_front_ab_p(L, M0, async_ag0);"
    )
    paired_c1_arm_new = (
        "    attention_p(L, a0, M0, snaps0);\n"
        "    pearl_c1_wq_pre_h = -1;\n"
        "    static const bool pre_c1_wq = std::getenv(\"PEARL_PRESTAGE_C1\") && std::atoi(std::getenv(\"PEARL_PRESTAGE_C1\")) != 0;\n"
        "    if (pre_c1_wq && !fresh && pearl_rt && pearl_rt->infer_mine_enabled() && L < 20 && (n1 & ~3) > 0) {\n"
        "      const int wq_pre_h = (pearl_wq_wkv_handles[L] >= 0) ? pearl_wq_wkv_handles[L] : pearl_wqa_handles[L];\n"
        "      if (wq_pre_h >= 0) {\n"
        "        pearl_c1_wq_pre_h = wq_pre_h;\n"
        "        pearl_c1_wq_pre_yq = yq0 + ((size_t)M0 + (size_t)r0_1) * kDim;\n"
        "        pearl_c1_wq_pre_ys = ys0 + ((size_t)M0 + (size_t)r0_1) * (kDim / 32);\n"
        "        pearl_c1_wq_pre_n = n1 & ~3;\n"
        "      }\n"
        "    }\n"
        "    ffn_front_ab_p(L, M0, async_ag0);\n"
        "    pearl_c1_wq_pre_h = -1;"
    )
    if front_ab_h0_old in prefill_cu_post_c:
        batch1_replacements.append((front_ab_h0_old, front_ab_h0_new))
    if front_ab_c1_old in prefill_cu_post_c:
        batch1_replacements.append((front_ab_c1_old, front_ab_c1_new))
    if paired_c1_arm_old in prefill_cu_post_c:
        batch1_replacements.append((paired_c1_arm_old, paired_c1_arm_new))

    patch_file(prefill_cu_path, batch1_replacements, "PEARL_V4_BATCH1")

    # 13. v0.11.0 wo_b K-concatenation (cat3_K K=6144 + sum2 & cat4_K K=8192):
    #     Fuses 3 or 4 wo_b slices along K into ONE Pearl V4 GEMM (100% lossless, 100% ZK-PoW legal, 0 extra weight copy!).
    patch_file(
        eng / "model" / "impl.h",
        [
            (
                "  std::array<int, kLayers> pearl_toa_wqb4_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_V070\n",
                "  std::array<int, kLayers> pearl_toa_wqb4_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_V070\n"
                "  std::array<int, kLayers> pearl_wob_cat3k_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_WOB_CATK\n"
                "  std::array<int, kLayers> pearl_wob_cat4k_h = [] { std::array<int, kLayers> a; a.fill(-1); return a; }();  // PEARL_V4_WOB_CATK\n",
            )
        ],
        "PEARL_V4_WOB_CATK",
    )

    wob_catk_replacements: list[tuple[str, str]] = [
        (
            "  int reg_wq_wkv = 0, reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_toa_wqb4 = 0, reg_wob = 0, reg_sh13 = 0;  // PEARL_V4_V070\n",
            "  int reg_wq_wkv = 0, reg_wqa = 0, reg_wkv = 0, reg_wqb = 0, reg_toa_wqb = 0, reg_toa_wqb4 = 0, reg_wob = 0, reg_wob3k = 0, reg_wob4k = 0, reg_sh13 = 0;  // PEARL_V4_WOB_CATK\n",
        ),
        (
            "    if (do_wob && g.wob && g.sob) {\n"
            "      if (L < 20) {\n"
            "        for (int k = 0; k < kRanks; ++k) {\n"
            "          if (pearl_wob_handles[L][k] < 0) {\n"
            "            int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wob + k * wob_b, g.sob + k * sob_b, kDim, kOPart, st);\n"
            "            if (h >= 0) { pearl_wob_handles[L][k] = h; ++reg_wob; }\n"
            "          }\n"
            "        }\n"
            "      } else if (pearl_wob_handles[L][rank] < 0 && lw[L].wob && lw[L].sob) {\n"
            "        int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wob, lw[L].sob, kDim, kOPart, st);\n"
            "        if (h >= 0) { pearl_wob_handles[L][rank] = h; ++reg_wob; }\n"
            "      }\n"
            "    }",
            "    if (do_wob && g.wob && g.sob) {\n"
            "      if (L < 20) {\n"
            "        if (pearl_rt->fuse_wob_k() && kRanks == 4) {\n"
            "          if (pearl_wob_handles[L][0] < 0) {\n"
            "            int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wob, g.sob, kDim, kOPart, st);\n"
            "            if (h >= 0) { pearl_wob_handles[L][0] = h; ++reg_wob; }\n"
            "          }\n"
            "          if (pearl_wob_cat3k_h[L] < 0) {\n"
            "            int h = pearl_rt->register_infer_layer_l1_fp8_catk(L, g.wob + wob_b, g.sob + sob_b, kDim, kOPart, 3, st);\n"
            "            if (h >= 0) { pearl_wob_cat3k_h[L] = h; ++reg_wob3k; }\n"
            "          }\n"
            "          if (pearl_wob_cat4k_h[L] < 0) {\n"
            "            int h = pearl_rt->register_infer_layer_l1_fp8_catk(L, g.wob, g.sob, kDim, kOPart, 4, st);\n"
            "            if (h >= 0) { pearl_wob_cat4k_h[L] = h; ++reg_wob4k; }\n"
            "          }\n"
            "          const int dec_stride = pearl_rt->decode_layer_stride();\n"
            "          if (rank != 0 && pearl_rt->decode_enabled() && dec_stride > 0 && (L % dec_stride) == 0 &&\n"
            "              pearl_wob_handles[L][rank] < 0 && lw[L].wob && lw[L].sob) {\n"
            "            int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wob, lw[L].sob, kDim, kOPart, st);\n"
            "            if (h >= 0) { pearl_wob_handles[L][rank] = h; ++reg_wob; }\n"
            "          }\n"
            "        } else {\n"
            "          for (int k = 0; k < kRanks; ++k) {\n"
            "            if (pearl_wob_handles[L][k] < 0) {\n"
            "              int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wob + k * wob_b, g.sob + k * sob_b, kDim, kOPart, st);\n"
            "              if (h >= 0) { pearl_wob_handles[L][k] = h; ++reg_wob; }\n"
            "            }\n"
            "          }\n"
            "        }\n"
            "      } else if (pearl_wob_handles[L][rank] < 0 && lw[L].wob && lw[L].sob) {\n"
            "        int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wob, lw[L].sob, kDim, kOPart, st);\n"
            "        if (h >= 0) { pearl_wob_handles[L][rank] = h; ++reg_wob; }\n"
            "      }\n"
            "    }",
        ),
        (
            "  if (rank == 0 && (reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_toa_wqb4 + reg_wob + reg_sh13) > 0)\n"
            "    std::printf(\"pearl[rank 0]: registered VRAM-slim FP8 layers: wq_wkv=%d wq_a=%d wkv=%d wq_b=%d toa_wqb=%d toa_wqb4=%d wo_b=%d sh13=%d (total=%d)\\n\",\n"
            "                reg_wq_wkv, reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_toa_wqb4, reg_wob, reg_sh13,\n"
            "                reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_toa_wqb4 + reg_wob + reg_sh13);",
            "  if (rank == 0 && (reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_toa_wqb4 + reg_wob + reg_wob3k + reg_wob4k + reg_sh13) > 0)\n"
            "    std::printf(\"pearl[rank 0]: registered VRAM-slim FP8 layers: wq_wkv=%d wq_a=%d wkv=%d wq_b=%d toa_wqb=%d toa_wqb4=%d wo_b=%d wo_b3k=%d wo_b4k=%d sh13=%d (total=%d)\\n\",\n"
            "                reg_wq_wkv, reg_wqa, reg_wkv, reg_wqb, reg_toa_wqb, reg_toa_wqb4, reg_wob, reg_wob3k, reg_wob4k, reg_sh13,\n"
            "                reg_wq_wkv + reg_wqa + reg_wkv + reg_wqb + reg_toa_wqb + reg_toa_wqb4 + reg_wob + reg_wob3k + reg_wob4k + reg_sh13);",
        ),
        (
            "            const bool fuse_s4 = pf_sum4_fuse && n >= 256;\n"
            "            const int n4 = n & ~3;\n"
            "            // PEARL_V4_BATCH1: M=512 (Q=128) & non-grouped woven-chunk 4-slice wo_b batching.\n"
            "            // p.oq/p.os hold padded >= kRanks*n rows, so all kRanks wo_a slices land in disjoint slots,\n"
            "            // slices 0 & 1 pre-stage behind wo_a(1..3) via 2-slot ping-pong, and wo_b runs pipelined!\n"
            "            bool all_wob_reg = (!plan.legacy_wob3 && pearl_rt && pearl_rt->infer_mine_enabled() && L < 20 && n4 > 0 && kRanks >= 2);\n"
            "            for (int k = 0; all_wob_reg && k < kRanks; ++k) {\n"
            "              if (pearl_wob_handles[L][k] < 0) all_wob_reg = false;\n"
            "            }\n"
            "            if (all_wob_reg) {\n"
            "              pearl::PearlRuntime::InferFp8Slice slices[kRanks];\n"
            "              for (int k = 0; k < kRanks; ++k) {\n"
            "                uint8_t* const oq_k = p.oq + (size_t)k * n * kOPart;\n"
            "                uint8_t* const os_k = p.os + (size_t)k * n * (kOPart / 32);\n"
            "                if (attn_fp8) {\n"
            "                  dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                         g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, oq_k, os_k, st);\n"
            "                } else if (pf_woa_fp8 && n >= 256) {\n"
            "                  dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                      kOGroupRows, oq_k, os_k, st);\n"
            "                } else {\n"
            "                  dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                  kOGroupRows, nullptr, oq_k, os_k, st);\n"
            "                }\n"
            "                if (k < 2) {\n"
            "                  pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][k], oq_k, os_k, n4, st);\n"
            "                }\n"
            "                const bool is_s4 = (fuse_s4 && k == kRanks - 1);\n"
            "                slices[k].handle = pearl_wob_handles[L][k];\n"
            "                slices[k].d_x_fp8 = oq_k;\n"
            "                slices[k].d_x_ue8m0 = os_k;\n"
            "                slices[k].d_out_bf16 = is_s4 ? p.sub : (p.part + (size_t)k * Q * kDim);\n"
            "                slices[k].d_sum3_part = is_s4 ? p.part : nullptr;\n"
            "                slices[k].sum3_slot = is_s4 ? ((size_t)Q * kDim) : 0;\n"
            "              }\n"
            "              if (pearl_rt->try_infer_gemm_fp8_pipelined(slices, kRanks, n4, st)) {\n"
            "                if (n > n4) {\n"
            "                  for (int k = 0; k < kRanks; ++k) {\n"
            "                    const uint8_t* const oq_kt = p.oq + ((size_t)k * n + n4) * kOPart;\n"
            "                    const uint8_t* const os_kt = p.os + ((size_t)k * n + n4) * (kOPart / 32);\n"
            "                    if (fuse_s4 && k == kRanks - 1) {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.sub + (size_t)n4 * kDim, kDim};\n"
            "                      dsk::gemm_fp8_sum4_p(oq_kt, os_kt, n - n4, bseg_t, kOPart,\n"
            "                                           p.part + (size_t)n4 * kDim, (size_t)Q * kDim, st);\n"
            "                    } else {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                      dsk::gemm_fp8_p(oq_kt, os_kt, n - n4, &bseg_t, 1, kOPart, st);\n"
            "                    }\n"
            "                  }\n"
            "                }\n"
            "              } else {",
            "            const bool fuse_s4 = pf_sum4_fuse && n >= 256;\n"
            "            bool wob_sub_done = fuse_s4;\n"
            "            const int n4 = n & ~3;\n"
            "            // PEARL_V4_WOB_CATK: Fuse all 4 wo_b slices along K (K=8192) into ONE Pearl V4 GEMM directly into p.sub\n"
            "            // (zero p.part writes/reads, zero sum4, 4x fewer peels/epilogues/launches, 100% lossless!).\n"
            "            const bool use_cat4k = (!plan.legacy_wob3 && pearl_rt && pearl_rt->infer_mine_enabled() &&\n"
            "                                    L < 20 && n4 > 0 && kRanks == 4 && pearl_wob_cat4k_h[L] >= 0);\n"
            "            bool all_wob_reg = (!use_cat4k && !plan.legacy_wob3 && pearl_rt && pearl_rt->infer_mine_enabled() && L < 20 && n4 > 0 && kRanks >= 2);\n"
            "            for (int k = 0; all_wob_reg && k < kRanks; ++k) {\n"
            "              if (pearl_wob_handles[L][k] < 0) all_wob_reg = false;\n"
            "            }\n"
            "            if (use_cat4k || all_wob_reg) {\n"
            "              pearl::PearlRuntime::InferFp8Slice slices[kRanks];\n"
            "              for (int k = 0; k < kRanks; ++k) {\n"
            "                uint8_t* const oq_k = p.oq + (size_t)k * n * kOPart;\n"
            "                uint8_t* const os_k = p.os + (size_t)k * n * (kOPart / 32);\n"
            "                if (attn_fp8) {\n"
            "                  dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,\n"
            "                                         g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, oq_k, os_k, st);\n"
            "                } else if (pf_woa_fp8 && n >= 256) {\n"
            "                  dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                      kOGroupRows, oq_k, os_k, st);\n"
            "                } else {\n"
            "                  dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,\n"
            "                                  kOGroupRows, nullptr, oq_k, os_k, st);\n"
            "                }\n"
            "                if (!use_cat4k && k < 2) {\n"
            "                  pearl_rt->prestage_infer_a_fp8(pearl_wob_handles[L][k], oq_k, os_k, n4, st);\n"
            "                }\n"
            "                const bool is_s4 = (fuse_s4 && k == kRanks - 1);\n"
            "                slices[k].handle = pearl_wob_handles[L][k];\n"
            "                slices[k].d_x_fp8 = oq_k;\n"
            "                slices[k].d_x_ue8m0 = os_k;\n"
            "                slices[k].d_out_bf16 = is_s4 ? p.sub : (p.part + (size_t)k * Q * kDim);\n"
            "                slices[k].d_sum3_part = is_s4 ? p.part : nullptr;\n"
            "                slices[k].sum3_slot = is_s4 ? ((size_t)Q * kDim) : 0;\n"
            "              }\n"
            "              bool wob_ok = false;\n"
            "              if (use_cat4k && pearl_rt->try_infer_gemm_fp8_catk(pearl_wob_cat4k_h[L], p.oq, p.os, (size_t)n, p.sub, n4, nullptr, st)) {\n"
            "                wob_ok = true;\n"
            "                wob_sub_done = true;\n"
            "              } else if (!use_cat4k && pearl_rt->try_infer_gemm_fp8_pipelined(slices, kRanks, n4, st)) {\n"
            "                wob_ok = true;\n"
            "              }\n"
            "              if (wob_ok) {\n"
            "                if (n > n4) {\n"
            "                  for (int k = 0; k < kRanks; ++k) {\n"
            "                    const uint8_t* const oq_kt = p.oq + ((size_t)k * n + n4) * kOPart;\n"
            "                    const uint8_t* const os_kt = p.os + ((size_t)k * n + n4) * (kOPart / 32);\n"
            "                    if (wob_sub_done && k == kRanks - 1) {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.sub + (size_t)n4 * kDim, kDim};\n"
            "                      dsk::gemm_fp8_sum4_p(oq_kt, os_kt, n - n4, bseg_t, kOPart,\n"
            "                                           p.part + (size_t)n4 * kDim, (size_t)Q * kDim, st);\n"
            "                    } else {\n"
            "                      const dsk::Fp8Seg bseg_t{g.wob + (size_t)k * kDim * kOPart,\n"
            "                                               g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
            "                                               p.part + ((size_t)k * Q + n4) * kDim, kDim};\n"
            "                      dsk::gemm_fp8_p(oq_kt, os_kt, n - n4, &bseg_t, 1, kOPart, st);\n"
            "                    }\n"
            "                  }\n"
            "                }\n"
            "              } else {",
        ),
        (
            "            if (!fuse_s4) dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);",
            "            if (!wob_sub_done) dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);",
        ),
    ]
    for ind in ("      ", "    "):
        wob_catk_replacements.append(
            (
                f"{ind}const int nh4 = nh & ~3;\n"
                f"{ind}bool wob_pipelined = false;\n"
                f"{ind}if (pearl_rt && nh4 > 0 && nslices >= 2 && nslices <= kRanks) {{\n",
                f"{ind}const int nh4 = nh & ~3;\n"
                f"{ind}bool wob_pipelined = false;\n"
                f"{ind}if (pearl_rt && nh4 > 0 && L < 20) {{\n"
                f"{ind}  if (nslices == 3 && plan.k0 == 1 && pearl_wob_cat3k_h[L] >= 0) {{\n"
                f"{ind}    const size_t oq_base1 = (size_t)1 * n + off;\n"
                f"{ind}    if (pearl_rt->try_infer_gemm_fp8_catk(pearl_wob_cat3k_h[L], p.oq + oq_base1 * kOPart,\n"
                f"{ind}                                          p.os + oq_base1 * (kOPart / 32), (size_t)n,\n"
                f"{ind}                                          p.sub + (size_t)off * kDim, nh4, p.part + (size_t)off * kDim, st)) {{\n"
                f"{ind}      wob_pipelined = true;\n"
                f"{ind}      if (nh > nh4) {{\n"
                f"{ind}        for (int k = plan.k0; k < kRanks - 1; ++k) {{\n"
                f"{ind}          const size_t oq_base = (size_t)k * n + off;\n"
                f"{ind}          const size_t part_base = (size_t)k * Q + off;\n"
                f"{ind}          const dsk::Fp8Seg bseg_t{{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                f"{ind}                                   p.part + (part_base + nh4) * kDim, kDim}};\n"
                f"{ind}          dsk::gemm_fp8_p(p.oq + (oq_base + nh4) * kOPart, p.os + (oq_base + nh4) * (kOPart / 32), nh - nh4, &bseg_t, 1, kOPart, st);\n"
                f"{ind}        }}\n"
                f"{ind}        constexpr int kl = kRanks - 1;\n"
                f"{ind}        const size_t last_oq_base = (size_t)kl * n + off;\n"
                f"{ind}        const dsk::Fp8Seg bseg_t{{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
                f"{ind}                                 p.sub + (size_t)(off + nh4) * kDim, kDim}};\n"
                f"{ind}        dsk::gemm_fp8_sum4_p(p.oq + (last_oq_base + nh4) * kOPart, p.os + (last_oq_base + nh4) * (kOPart / 32), nh - nh4,\n"
                f"{ind}                             bseg_t, kOPart, p.part + (size_t)(off + nh4) * kDim, (size_t)Q * kDim, st);\n"
                f"{ind}      }}\n"
                f"{ind}    }}\n"
                f"{ind}  }} else if (nslices == 4 && plan.k0 == 0 && pearl_wob_cat4k_h[L] >= 0) {{\n"
                f"{ind}    const size_t oq_base0 = (size_t)off;\n"
                f"{ind}    if (pearl_rt->try_infer_gemm_fp8_catk(pearl_wob_cat4k_h[L], p.oq + oq_base0 * kOPart,\n"
                f"{ind}                                          p.os + oq_base0 * (kOPart / 32), (size_t)n,\n"
                f"{ind}                                          p.sub + (size_t)off * kDim, nh4, nullptr, st)) {{\n"
                f"{ind}      wob_pipelined = true;\n"
                f"{ind}      if (nh > nh4) {{\n"
                f"{ind}        for (int k = 0; k < kRanks - 1; ++k) {{\n"
                f"{ind}          const size_t oq_base = (size_t)k * n + off;\n"
                f"{ind}          const size_t part_base = (size_t)k * Q + off;\n"
                f"{ind}          const dsk::Fp8Seg bseg_t{{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),\n"
                f"{ind}                                   p.part + (part_base + nh4) * kDim, kDim}};\n"
                f"{ind}          dsk::gemm_fp8_p(p.oq + (oq_base + nh4) * kOPart, p.os + (oq_base + nh4) * (kOPart / 32), nh - nh4, &bseg_t, 1, kOPart, st);\n"
                f"{ind}        }}\n"
                f"{ind}        constexpr int kl = kRanks - 1;\n"
                f"{ind}        const size_t last_oq_base = (size_t)kl * n + off;\n"
                f"{ind}        const dsk::Fp8Seg bseg_t{{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),\n"
                f"{ind}                                 p.sub + (size_t)(off + nh4) * kDim, kDim}};\n"
                f"{ind}        dsk::gemm_fp8_sum4_p(p.oq + (last_oq_base + nh4) * kOPart, p.os + (last_oq_base + nh4) * (kOPart / 32), nh - nh4,\n"
                f"{ind}                             bseg_t, kOPart, p.part + (size_t)(off + nh4) * kDim, (size_t)Q * kDim, st);\n"
                f"{ind}      }}\n"
                f"{ind}    }}\n"
                f"{ind}  }}\n"
                f"{ind}}}\n"
                f"{ind}if (!wob_pipelined && pearl_rt && nh4 > 0 && nslices >= 2 && nslices <= kRanks) {{\n",
            )
        )
    patch_file(prefill_cu_path, wob_catk_replacements, "PEARL_V4_WOB_CATK")

    print("All ds41f patches applied cleanly!")


if __name__ == "__main__":
    main()
