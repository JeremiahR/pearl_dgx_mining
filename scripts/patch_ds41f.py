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
                "  void pearl_register_prefill_layers();",
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 5. engine/model/model.cu: implement Model::set_pearl / pearl / pearl_mine_idle_slice
    patch_file(
        eng / "model" / "model.cu",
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
            )
        ],
        "PEARL_V4_FP8",
    )

    # 6. engine/model/prefill.cu: register wq_a layers + mine during prefill attention_p / attention_p_pair
    patch_file(
        eng / "model" / "prefill.cu",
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
                "  int reg_wqa = 0, reg_wkv = 0, reg_wqb = 0;\n"
                "  for (int L = 0; L < kLayers; ++L) {\n"
                "    const PLayer& g = pf->pl[L];\n"
                "    if (pearl_wqa_handles[L] < 0 && g.wqa && g.sqa) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wqa, g.sqa, kQLora, kDim, st);\n"
                "      if (h >= 0) { pearl_wqa_handles[L] = h; ++reg_wqa; }\n"
                "    }\n"
                "    if (do_wkv && pearl_wkv_handles[L] < 0 && g.wkv && g.skv) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, g.wkv, g.skv, kHead, kDim, st);\n"
                "      if (h >= 0) { pearl_wkv_handles[L] = h; ++reg_wkv; }\n"
                "    }\n"
                "    if (do_wqb && L >= 20 && pearl_wqb_handles[L] < 0 && lw[L].wqb && lw[L].sqb) {\n"
                "      int h = pearl_rt->register_infer_layer_l1_fp8(L, lw[L].wqb, lw[L].sqb, kQ, kQLora, st);\n"
                "      if (h >= 0) { pearl_wqb_handles[L] = h; ++reg_wqb; }\n"
                "    }\n"
                "  }\n"
                '  if (rank == 0 && (reg_wqa + reg_wkv + reg_wqb) > 0) std::printf("pearl[rank 0]: registered FP8 infer layers: wq_a=%d wkv=%d wq_b=%d\\n", reg_wqa, reg_wkv, reg_wqb);\n'
                "}",
            ),
            (
                "    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},\n"
                "                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};\n"
                "    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);",
                "    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},\n"
                "                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};\n"
                "    const int n4 = n & ~3;\n"
                "    const int nrem = n - n4;\n"
                "    const uint8_t* const yq_r0 = p.yq + (size_t)r0 * kDim;\n"
                "    const uint8_t* const ys_r0 = p.ys + (size_t)r0 * (kDim / 32);\n"
                "    bool wqa_mined = (pearl_rt && pearl_wqa_handles[L] >= 0 && n4 > 0 &&\n"
                "        pearl_rt->try_infer_gemm_fp8(pearl_wqa_handles[L], yq_r0, ys_r0, p.qa + (size_t)r0 * kQLora, n4, st, false));\n"
                "    bool wkv_mined = (pearl_rt && pearl_wkv_handles[L] >= 0 && n4 > 0 &&\n"
                "        pearl_rt->try_infer_gemm_fp8(pearl_wkv_handles[L], yq_r0, ys_r0, p.kvx + (size_t)r0 * kHead, n4, st, wqa_mined));\n"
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
                "    }",
            ),
            (
                "  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};\n"
                "  dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);",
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
                "      wd.started = 0;",
            ),
            (
                '#include "server/cmd.h"',
                '#include "server/cmd.h"\n#include "pearl_runtime.h"',
            ),
        ],
        "PEARL_V4_FP8",
    )

    # 9. engine/server/main.cpp: initialize PearlRuntime on all 4 ranks
    patch_file(
        eng / "server" / "main.cpp",
        [
            (
                '#include "server/serve.h"',
                '#include "server/serve.h"\n#include "pearl_runtime.h"  // PEARL_V4_FP8',
            ),
            (
                "  Watchdog wd(a.step_timeout_s, ring);",
                "  pearl::RuntimeConfig pearl_cfg = pearl::config_from_env(a.rank);\n"
                "  if (a.rank == 0) {\n"
                "    if (const char* r0 = std::getenv(\"PEARL_GATEWAY_RANK0_ADDR\"); r0 && *r0) pearl_cfg.gateway_addr = r0;\n"
                "    if (const char* ir0 = std::getenv(\"PEARL_INFER_GATEWAY_RANK0_ADDR\"); ir0 && *ir0) pearl_cfg.infer_gateway_addr = ir0;\n"
                "  }\n"
                "  pearl::PearlRuntime pearl_rt(pearl_cfg);\n"
                "  if (pearl_cfg.enabled) {\n"
                "    pearl_rt.start();\n"
                "    m.set_pearl(&pearl_rt);\n"
                "  }\n"
                "  Watchdog wd(a.step_timeout_s, ring);",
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
                "      c.n = (s0.idle_power_pct >= 99.0) ? 4 : (s0.idle_power_pct >= 55.0) ? 2 : 1;\n"
                "      c.spec_thresh = (float)s0.idle_power_pct;\n"
                "      bcast(ring_, c);\n"
                "      wd_.started = now_s();\n"
                "      pearl_sleep_ms_ = m_.pearl_mine_idle_slice(c.n);\n"
                "      wd_.started = 0;\n"
                "    }\n"
                "  }\n"
                "  int next_h_ = 1;",
            ),
        ],
        "PEARL_V4_FP8",
    )

    print("All ds41f patches applied cleanly!")


if __name__ == "__main__":
    main()
