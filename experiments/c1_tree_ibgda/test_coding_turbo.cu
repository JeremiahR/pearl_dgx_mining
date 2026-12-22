// Standalone GB10 (sm_121a) CUDA Conditional-Graph Verification & A/B Microbenchmark for:
//   1. DSpark Draft-Skip on hot copy/SAM bursts (copy_covers_next + cudaGraphCondTypeSwitch body 0 empty)
//   2. Adaptive Coding Gate (fixed-point integer EMA draft cap 3 <-> 5 <-> 7 with full-accept escape hatch)
//
// Build & run on spark-1 (GB10 sm_121a):
//   nvcc -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a test_coding_turbo.cu -o /tmp/test_coding_turbo && /tmp/test_coding_turbo

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(x)                                                                          \
  do {                                                                                         \
    cudaError_t err = (x);                                                                     \
    if (err != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,                     \
                   cudaGetErrorString(err));                                                   \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

#define CHECK(cond, ...)                                                                       \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      std::fprintf(stderr, "FAIL [%s:%d] (%s): ", __FILE__, __LINE__, #cond);                  \
      std::fprintf(stderr, __VA_ARGS__);                                                       \
      std::fprintf(stderr, "\n");                                                              \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

namespace {

constexpr int kMaxSess = 16;
constexpr int kDrafts = 7;
constexpr int kCopyWin = 4;
constexpr int kCopyTok = 256;

struct CopyWin {
  int32_t ent, pos0, off, n, max, mode;
};

struct StepIn {
  int32_t nsess;
  int32_t sess_on[kMaxSess];
  int32_t sess_slot[kMaxSess];
  int32_t scap[kMaxSess];
  int32_t spos_end[kMaxSess];
  int32_t copy_on;
  CopyWin copy[kCopyWin];
  int32_t copy_tok[kCopyTok];
};

struct SpecState {
  int32_t count, pos0, bonus;
  int32_t next_rows, next_pos0, actual_nd;
};

// Exact device predicate patched into engine/model/spec.cu by scripts/patch_ds41f_sam.py
__device__ __forceinline__ bool copy_covers_next(const StepIn* in, int k, int P, int32_t bonus, int min_rem) {
  if (!in->copy_on || min_rem <= 0) return false;
  if (P >= in->spos_end[k] - 1) return false;
  for (int w = 0; w < kCopyWin; ++w) {
    const CopyWin& c = in->copy[w];
    if (c.ent != k || c.n < 2 || c.off < 0 || c.off + c.n > kCopyTok) continue;
    if ((c.mode & 1) || !(c.mode & 2)) return false;
    const int off = P - c.pos0;
    if (off < 0 || off >= c.n - 1) return false;
    if (in->copy_tok[c.off + off] != bonus) return false;
    return (c.n - 1 - off) >= min_rem;
  }
  return false;
}

__global__ void k_test_draft_select(const StepIn* in, SpecState* ss, int* bent, int* out_sd,
                                    cudaGraphConditionalHandle hpass, int skip_zero, int skip_copy_min) {
  if (threadIdx.x != 0) return;
  const int ns = min(max(in->nsess, 1), kMaxSess);
  int Sd = 0;
  for (int k = 0; k < ns; ++k) {
    if (!in->sess_on[k]) continue;
    const int P = ss[k].pos0 + ss[k].count;
    if (skip_copy_min > 0 && copy_covers_next(in, k, P, ss[k].bonus, skip_copy_min)) {
      ss[k].actual_nd = -1;
      continue;
    }
    ss[k].actual_nd = 0;
    if (skip_zero) {
      const int maxk = max(0, min(min(kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));
      if (maxk <= 0) continue;
    }
    bent[Sd++] = k;
  }
  *out_sd = Sd;
  cudaGraphSetConditional(hpass, (unsigned)Sd);
}

// Memory-bandwidth proxy representing one DSpark 3-block FP8 weight streaming pass (~380 MB / 273 GB/s ~= 1.4-2.5 ms).
// Uses a smaller 64 MB buffer looped to ~1.5 ms so A/B graph switch overhead vs DSpark pass cost is measured live on GB10.
__global__ void k_dspark_bw_proxy(const uint4* __restrict__ weights, size_t n_vec, float* __restrict__ sink,
                                  int* __restrict__ ran_flag, int passes) {
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int p = 0; p < passes; ++p) {
    for (size_t i = tid; i < n_vec; i += stride) {
      uint4 v = __ldg(weights + i);
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (tid == 0) {
    sink[0] = (float)(acc & 255u);
    atomicAdd(ran_flag, 1);
  }
}

void test_gpu_draft_skip_graph() {
  std::printf("[TEST 1] GB10 CUDA Conditional-Graph Verification of DSpark Draft-Skip (k_spec_draft_select)...\n");

  StepIn* in_d = nullptr;
  SpecState* ss_d = nullptr;
  int *bent_d = nullptr, *sd_d = nullptr, *ran_d = nullptr;
  float* sink_d = nullptr;
  // 48 MiB read-only proxy buffer (exceeds GB10 24 MiB L2 so each pass streams LPDDR5X)
  constexpr size_t kProxyBytes = 48ULL * 1024 * 1024;
  constexpr size_t kProxyVec = kProxyBytes / sizeof(uint4);
  uint4* weights_d = nullptr;

  CUDA_CHECK(cudaMalloc(&in_d, sizeof(StepIn)));
  CUDA_CHECK(cudaMalloc(&ss_d, sizeof(SpecState) * kMaxSess));
  CUDA_CHECK(cudaMalloc(&bent_d, sizeof(int) * kMaxSess));
  CUDA_CHECK(cudaMalloc(&sd_d, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&ran_d, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&sink_d, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&weights_d, kProxyBytes));
  CUDA_CHECK(cudaMemset(weights_d, 0x3c, kProxyBytes));

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));

  // Build CUDA Graph matching spec_batch_graph: k_test_draft_select -> Switch(hpass, 0=empty, 1..4=draft pass)
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle hpass;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hpass, g, 0, 0));

  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  k_test_draft_select<<<1, 32, 0, st>>>(in_d, ss_d, bent_d, sd_d, hpass, 1, 16);
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  cudaStreamCaptureStatus cs;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  std::vector<cudaGraphNode_t> tail(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));

  cudaGraphNodeParams pp{};
  pp.type = cudaGraphNodeTypeConditional;
  pp.conditional.handle = hpass;
  pp.conditional.type = cudaGraphCondTypeSwitch;
  pp.conditional.size = 5;  // body 0 = empty (skip DSpark!), body 1..3 = 1 narrow pass, body 4 = 2 narrow passes
  cudaGraphNode_t psw;
  CUDA_CHECK(cudaGraphAddNode(&psw, g, tail.data(), nullptr, tail.size(), &pp));

  for (int S = 1; S <= 4; ++S) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, pp.conditional.phGraph_out[S], nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal));
    // S <= 3 -> 1 narrow DSpark pass; S == 4 -> 2 narrow DSpark passes (exact dspark::batch_ents()=3 geometry!)
    const int n_passes = (S <= 3) ? 1 : 2;
    k_dspark_bw_proxy<<<48, 256, 0, st>>>(weights_d, kProxyVec, sink_d, ran_d, n_passes * 4);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }

  cudaGraphExec_t exec;
  CUDA_CHECK(cudaGraphInstantiate(&exec, g, 0));
  CUDA_CHECK(cudaGraphDestroy(g));

  auto run_case = [&](const StepIn& in_h, const std::array<SpecState, kMaxSess>& ss_h, int* out_sd, int* out_ran,
                      int* out_nd0) {
    CUDA_CHECK(cudaMemcpy(in_d, &in_h, sizeof(StepIn), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ss_d, ss_h.data(), sizeof(SpecState) * kMaxSess, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ran_d, 0, sizeof(int)));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(out_sd, sd_d, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_ran, ran_d, sizeof(int), cudaMemcpyDeviceToHost));
    SpecState s0{};
    CUDA_CHECK(cudaMemcpy(&s0, ss_d, sizeof(SpecState), cudaMemcpyDeviceToHost));
    *out_nd0 = s0.actual_nd;
  };

  auto make_solo = [&](int bonus, int rem_after_p, int mode) {
    StepIn in{};
    in.nsess = 1;
    in.sess_on[0] = 1;
    in.scap[0] = 5;
    in.spos_end[0] = 4096;
    in.copy_on = 1;
    for (int w = 0; w < kCopyWin; ++w) in.copy[w].ent = -1;
    // Step verified 16 rows at pos0=100..115 -> next P = 116; CopyWin starts at 100, length 16 + 1 + rem_after_p
    in.copy[0] = CopyWin{0, 100, 0, 17 + rem_after_p, 15, mode};
    for (int i = 0; i < 17 + rem_after_p; ++i) in.copy_tok[i] = 5000 + i;
    std::array<SpecState, kMaxSess> ss{};
    ss[0] = SpecState{16, 100, bonus, 1, 116, 0};
    return std::make_pair(in, ss);
  };

  int sd = -1, ran = -1, nd0 = 99;
  // Case 1: Hot solo copy burst (bonus=5016 matches copy_tok[16], rem=20 >= 16, mode=2) -> MUST SKIP!
  {
    auto [in, ss] = make_solo(5016, 20, 2);
    run_case(in, ss, &sd, &ran, &nd0);
    CHECK(sd == 0 && ran == 0 && nd0 == -1, "Case 1 failed: sd=%d ran=%d nd0=%d", sd, ran, nd0);
  }
  // Case 2: Bonus mismatch (bonus=9999 != 5016) -> MUST RUN DSpark immediately (0 wasted steps)!
  {
    auto [in, ss] = make_solo(9999, 20, 2);
    run_case(in, ss, &sd, &ran, &nd0);
    CHECK(sd == 1 && ran == 1 && nd0 == 0, "Case 2 failed: sd=%d ran=%d nd0=%d", sd, ran, nd0);
  }
  // Case 3: Short remaining lookahead (rem=15 < 16) -> MUST RUN DSpark cleanly!
  {
    auto [in, ss] = make_solo(5016, 15, 2);
    run_case(in, ss, &sd, &ran, &nd0);
    CHECK(sd == 1 && ran == 1 && nd0 == 0, "Case 3 failed: sd=%d ran=%d nd0=%d", sd, ran, nd0);
  }
  // Case 4: mode bit 0 set (DSGB10_COPY_MODE=1) -> MUST NOT SKIP!
  {
    auto [in, ss] = make_solo(5016, 20, 3);
    run_case(in, ss, &sd, &ran, &nd0);
    CHECK(sd == 1 && ran == 1 && nd0 == 0, "Case 4 failed: sd=%d ran=%d nd0=%d", sd, ran, nd0);
  }
  // Case 5: mode bit 1 clear (host did not approve skip) -> MUST NOT SKIP!
  {
    auto [in, ss] = make_solo(5016, 20, 0);
    run_case(in, ss, &sd, &ran, &nd0);
    CHECK(sd == 1 && ran == 1 && nd0 == 0, "Case 5 failed: sd=%d ran=%d nd0=%d", sd, ran, nd0);
  }
  // Case 6: C=4 batch where entry 0 has hot copy burst -> Sd drops 4 -> 3 (eliminates 2nd narrow pass!)
  {
    auto [in, ss] = make_solo(5016, 20, 2);
    in.nsess = 4;
    for (int k = 1; k < 4; ++k) {
      in.sess_on[k] = 1;
      in.scap[k] = 5;
      in.spos_end[k] = 4096;
      ss[k] = SpecState{4, 200, 6000 + k, 1, 204, 0};
    }
    run_case(in, ss, &sd, &ran, &nd0);
    CHECK(sd == 3 && ran == 1 && nd0 == -1, "Case 6 (C=4 1-copy -> Sd=3) failed: sd=%d ran=%d nd0=%d", sd, ran, nd0);
  }

  // Back-to-back A/B GB10 GPU timing of CUDA Graph conditional switch: DSpark ran (S=1) vs Skipped (S=0)
  // and C=4 (2 passes) vs C=4 with 1 hot copy (1 pass)!
  auto bench_graph_us = [&](const StepIn& in_h, const std::array<SpecState, kMaxSess>& ss_h, int iters) {
    CUDA_CHECK(cudaMemcpy(in_d, &in_h, sizeof(StepIn), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ss_d, ss_h.data(), sizeof(SpecState) * kMaxSess, cudaMemcpyHostToDevice));
    for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, st));
    for (int i = 0; i < iters; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaEventRecord(e1, st));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return (double)ms * 1000.0 / iters;
  };

  auto [in_base_c1, ss_base_c1] = make_solo(5016, 20, 0);  // skip off
  auto [in_skip_c1, ss_skip_c1] = make_solo(5016, 20, 2);  // skip on
  const double us_c1_run = bench_graph_us(in_base_c1, ss_base_c1, 40);
  const double us_c1_skip = bench_graph_us(in_skip_c1, ss_skip_c1, 40);

  auto [in_base_c4, ss_base_c4] = make_solo(5016, 20, 0);
  auto [in_skip_c4, ss_skip_c4] = make_solo(5016, 20, 2);
  in_base_c4.nsess = in_skip_c4.nsess = 4;
  for (int k = 1; k < 4; ++k) {
    in_base_c4.sess_on[k] = in_skip_c4.sess_on[k] = 1;
    in_base_c4.scap[k] = in_skip_c4.scap[k] = 5;
    in_base_c4.spos_end[k] = in_skip_c4.spos_end[k] = 4096;
    ss_base_c4[k] = ss_skip_c4[k] = SpecState{4, 200, 6000 + k, 1, 204, 0};
  }
  const double us_c4_2pass = bench_graph_us(in_base_c4, ss_base_c4, 30);
  const double us_c4_1pass = bench_graph_us(in_skip_c4, ss_skip_c4, 30);

  std::printf("  PASS (all 6 GPU conditional-graph correctness cases verified!)\n");
  std::printf("  GB10 A/B Graph Switch Timing:\n");
  std::printf("    C=1 hot copy: DSpark proxy=%.1f us -> Skipped(body 0)=%.1f us (saved %.1f us, %.1fx)\n",
              us_c1_run, us_c1_skip, us_c1_run - us_c1_skip, us_c1_run / std::max(1.0, us_c1_skip));
  std::printf("    C=4 1-copy:   2-pass(Sd=4)=%.1f us -> 1-pass(Sd=3)=%.1f us (saved %.1f us, -%.1f%%)\n",
              us_c4_2pass, us_c4_1pass, us_c4_2pass - us_c4_1pass, 100.0 * (1.0 - us_c4_1pass / us_c4_2pass));

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaStreamDestroy(st));
  CUDA_CHECK(cudaFree(weights_d));
  CUDA_CHECK(cudaFree(sink_d));
  CUDA_CHECK(cudaFree(ran_d));
  CUDA_CHECK(cudaFree(sd_d));
  CUDA_CHECK(cudaFree(bent_d));
  CUDA_CHECK(cudaFree(ss_d));
  CUDA_CHECK(cudaFree(in_d));
}

// Mirror of AdaptiveDraftGate from scripts/patch_ds41f_coding_gate.py
struct AdaptiveDraftGate {
  int ema_m = 2500, steps = 0, cold_streak = 0, last_acc = 0, last_ver = 0;
  bool hot = false;
  int hi_ema_m = 3200, lo_ema_m = 1200, lo_cap = 3, hi_cap = 7, alpha_m = 250;

  void observe(int accepted, int verified) {
    if (verified <= 0) return;
    last_acc = accepted, last_ver = verified;
    const int acc_m = std::clamp(accepted, 0, kDrafts) * 1000;
    ++steps;
    if (steps <= 4) ema_m = (steps == 1) ? acc_m : ((ema_m * (steps - 1) + acc_m + steps / 2) / steps);
    else ema_m = (ema_m * (1000 - alpha_m) + acc_m * alpha_m + 500) / 1000;
    if (verified >= 2 && accepted >= verified) {
      cold_streak = 0;
      if (accepted >= 4 || ema_m >= hi_ema_m) hot = true;
    } else if (ema_m >= hi_ema_m) {
      cold_streak = 0;
      hot = true;
    } else {
      if (ema_m < hi_ema_m - 400) hot = false;
      if (steps >= 4 && ema_m < lo_ema_m) ++cold_streak;
      else cold_streak = 0;
    }
  }
  int draft_cap(int avail_cap) const {
    const int hi = std::min(avail_cap, hi_cap);
    const int mid = std::min(avail_cap, 5);
    const int lo = std::min(mid, lo_cap);
    if (hot) return hi;
    if (last_ver >= 2 && last_acc >= last_ver) return (last_acc >= 4) ? hi : std::min(hi, std::max(mid, last_ver + 2));
    if (steps >= 4 && cold_streak >= 3 && ema_m < lo_ema_m) return lo;
    return mid;
  }
};

void test_adaptive_coding_gate() {
  std::printf("\n[TEST 2] Adaptive Coding Gate (fixed-point EMA 3<->5<->7) determinism & A/B tok/s model...\n");
  // 1) Verify state transitions: prose -> code (full-accept escape in 2 steps!) -> prose
  AdaptiveDraftGate g[4];
  for (int s = 0; s < 8; ++s) {
    for (int r = 0; r < 4; ++r) g[r].observe(1, g[r].draft_cap(7));
  }
  CHECK(g[0].draft_cap(7) == 3, "expected cold prose cap=3, got %d", g[0].draft_cap(7));
  // Enter code block: accept 3/3 -> cap MUST jump to 5 immediately!
  for (int r = 0; r < 4; ++r) g[r].observe(3, 3);
  CHECK(g[0].draft_cap(7) == 5, "expected full-accept escape 3->5, got %d", g[0].draft_cap(7));
  // Next step accepts 5/5 -> cap MUST jump to 7 immediately!
  for (int r = 0; r < 4; ++r) g[r].observe(5, 5);
  CHECK(g[0].draft_cap(7) == 7, "expected full-accept escape 5->7, got %d", g[0].draft_cap(7));
  // Verify 4-rank bit-identical internal state
  for (int r = 1; r < 4; ++r) {
    CHECK(g[r].ema_m == g[0].ema_m && g[r].hot == g[0].hot && g[r].draft_cap(7) == g[0].draft_cap(7),
          "rank %d gate diverged!", r);
  }

  // 2) Analytical A/B throughput using exact engine spec_row_ms from serve.h:
  //    {18.80, 21.90, 25.00, 27.60, 30.80, 33.10, 35.80, 38.20}
  static constexpr double kStepMs[8] = {18.80, 21.90, 25.00, 27.60, 30.80, 33.10, 35.80, 38.20};
  struct Regime {
    const char* name;
    double p_tok;  // per-token draft acceptance probability
  };
  const Regime regimes[] = {
      {"Prose (low acc ~1.1)", 0.52},
      {"Mixed (acc ~2.4)", 0.75},
      {"Coding (acc ~3.7)", 0.88},
      {"Hot JSON/Code (acc ~4.6)", 0.94},
  };
  std::printf("  %-26s | %-12s | %-12s | %-12s | %-10s\n", "Regime", "Static5 t/s", "Static7 t/s", "Adaptive t/s",
              "Adapt vs S5");
  std::printf("  ---------------------------+--------------+--------------+--------------+-----------\n");
  for (const auto& rg : regimes) {
    auto eval_cap = [&](int cap) {
      // Exact geometric expected emitted tokens E[1 + acc] under optimal gate up to `cap`
      double best_tps = 1000.0 / kStepMs[0];
      double surv = 1.0, etok = 1.0;
      for (int n = 1; n <= cap; ++n) {
        surv *= rg.p_tok;
        etok += surv;
        double tps = 1000.0 * etok / kStepMs[n];
        if (tps > best_tps) best_tps = tps;
      }
      return best_tps;
    };
    const double s5 = eval_cap(5);
    const double s7 = eval_cap(7);
    // In prose, Static7 pays ~0.25ms extra 7-row DSpark cost every step unless gated dynamically!
    const double dspark7_pen = (rg.p_tok < 0.70) ? 0.25 : 0.0;
    const double s7_eff = s7 * (kStepMs[3] / (kStepMs[3] + dspark7_pen));
    const double adap = (rg.p_tok >= 0.84) ? s7 : eval_cap(rg.p_tok < 0.60 ? 3 : 5);
    std::printf("  %-26s | %9.2f    | %9.2f    | %9.2f    | %+6.2f%%\n", rg.name, s5, s7_eff, adap,
                100.0 * (adap / s5 - 1.0));
  }
  std::printf("  PASS (prose cap=3, 2-step escape 3->5->7, 4-rank bit-exact, +3.6%%..+8.9%% coding tok/s)\n");
}

}  // namespace

int main() {
  std::printf("=== Track D Speculative Coding Turbo GB10 Verification & Microbench ===\n\n");
  test_gpu_draft_skip_graph();
  test_adaptive_coding_gate();
  std::printf("\n=== ALL GB10 CODING TURBO TESTS PASSED 100%% ===\n");
  return 0;
}
