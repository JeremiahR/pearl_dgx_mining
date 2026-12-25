#pragma once
#include "pearl_v3.h"
#include "pearl_v4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <string>

namespace pearl {

struct RuntimeConfig {
  bool enabled = true;
  int rank = 0;
  std::string gateway_addr = "unix:///tmp/pearlgw-mainnet.sock";  // or "tcp://<head-ip>:8337"
  std::string network = "mainnet";                                // "mainnet" or "testnet2"
  std::string pool_name = "Peryn";
  std::string wallet_addr = "";
  std::string stats_dir = "";  // if non-empty, writes pearl_stats_rank{rank}.json every 2s

  // Optional secondary V4 FP8 gateway for live inference PoUW (e.g. testnet2 while mainnet is V3 INT7)
  std::string infer_gateway_addr = "";  // e.g. "unix:///tmp/pearlgw-testnet.sock" or "tcp://<head-ip>:8338"
  std::string infer_network = "testnet2";

  // Configurable idle ("useless") mining power cap:
  //   idle_power_pct in [0.0, 100.0]:
  //     0.0   = disabled when idle (inference-only)
  //     20.0  = 20% of max_power_w (~20W/Spark)
  //     100.0 = uncapped full-throttle (~95W/Spark)
  double max_power_w = 100.0;
  double idle_power_pct = 20.0;
  double idle_watts = 20.0;  // derived from idle_power_pct * max_power_w / 100 (or -1 if pct >= 100)
  double max_temp_c = 78.0;  // per-rank thermal guard ceiling (cools hot Sparks without stalling cool ones)
  double idle_resume_ms = 250.0;      // turn-gap hysteresis after inference before resuming idle mining
  double stale_job_timeout_s = 480.0; // auto-pause idle mining if no fresh gateway job arrives

  // Idle matrix dimensions (M=4096 gives +2-4% higher E2E V3/V4 throughput with 2-stream ping-pong overlap!)
  int idle_m = 4096;
  int idle_n = 16384;
  int idle_k = 4096;

  // Inference mining (during DeepSeek-V4.1-Flash prefill & decode dense FP8 GEMMs when cert_version == 4)
  bool infer_mine = true;
  int infer_min_m = 64;
  int infer_layer_stride = 1;
  bool infer_wkv = true;
  bool infer_wqb = true;
  bool infer_toa_wqb = true;
  bool infer_wob = true;
  bool infer_shared = false;             // shared FP8 expert [w1; w3] (PEARL_INFER_SHARED=1, default 0 until A/B verified)
  bool infer_shared_shadow_only = false; // mine ONLY background sh(B) on p.cs (PEARL_INFER_SHARED_SHADOW_ONLY=1)
  bool fuse_wq_wkv = true;               // fused [wq_a; wkv] cat2 InferLayer (1792x5120, PEARL_FUSE_WQ_WKV, default 1)
  bool fuse_toa_wqb = true;              // fused 4x TOA wq_b cat4 InferLayer (32768x1280, PEARL_FUSE_TOA_WQB, default 1)
  bool fuse_wob_k = true;                // fused wo_b cat3_K (6144) + sum2 & cat4_K (8192) (PEARL_FUSE_WOB_K, default 1)
  int int8_peel_mode = 0;                // tiled INT8 rank-64 peel: 0=off(BF16), 1=cat4/K<=1280, 2=all prefill (PEARL_INT8_PEEL)
  bool nowrite_a = true;                 // skip d_fa_codes/d_fa_scales DRAM writes on FP8 prefill (PEARL_NOWRITE_A, default 1)
  int prestage = 1;                      // async comm-shadow A-prep pre-staging: 0=off, 1=smart (m<=512, default), 2=all (PEARL_PRESTAGE)
  bool infer_decode = true;
  int infer_decode_stride = 2;
  int infer_decode_max_m = 12;        // skip c=4+ batched R>=16 decode to avoid latency dilation
  bool register_late_layers = false;  // L=20..39 skipped by CED during prefill (~1.05 GiB VRAM saved!)
  int infer_overlap = 1;              // 2-stream overlap policy: 0=off, 1=shape-aware (default), 2=force all (PEARL_INFER_OVERLAP)
  bool infer_prep_hiprio = false;     // normal-priority infer_prep_st avoids preempting GEMM warps on GB10 (PEARL_INFER_PREP_HIPRIO)
};

struct MiningStats {
  uint64_t idle_iters = 0;
  uint64_t infer_calls = 0;
  uint64_t decode_calls = 0;
  double total_tflops_done = 0.0;
  double idle_tflops_done = 0.0;
  double infer_tflops_done = 0.0;
  double prefill_tflops_done = 0.0;
  double decode_tflops_done = 0.0;
  double recent_tflops_s = 0.0;
  double recent_tmac_s = 0.0;  // 1 T-MAC/s = 2 TFLOP/s (Peryn & Pearl V3 standard unit)
  uint64_t hits_found = 0;
  uint64_t proofs_submitted = 0;
  uint64_t proofs_accepted = 0;
  uint64_t proofs_rejected = 0;
  double gpu_power_w = 0.0;
  double gpu_temp_c = 0.0;
  double idle_duty = 0.0;
  double idle_watts_cap = 0.0;
  double idle_power_pct = 0.0;
  double max_power_w = 100.0;
  bool thermal_throttled = false;
  double job_age_s = -1.0;
  bool gateway_connected = false;
  uint32_t cert_version = 0;
  bool infer_gateway_connected = false;
  uint32_t infer_cert_version = 0;
  std::string infer_network;
  bool infer_mine_enabled = true;
  uint32_t infer_layers_registered = 0;
  uint64_t infer_proofs_submitted = 0;
  uint64_t infer_proofs_accepted = 0;
  uint64_t infer_proofs_rejected = 0;
};

// Parse RuntimeConfig from environment variables (PEARL_*).
RuntimeConfig config_from_env(int rank);

class PearlRuntime {
 public:
  explicit PearlRuntime(const RuntimeConfig& cfg);
  ~PearlRuntime();

  PearlRuntime(const PearlRuntime&) = delete;
  PearlRuntime& operator=(const PearlRuntime&) = delete;

  // Start background gateway polling + NVML telemetry + async proof submitter.
  bool start();
  void stop();

  // Idle mining slice: executes up to `max_iters` on `st` for active V3 (cert_version==3)
  // OR V4 (cert_version==4) job, respecting NVML power-% cap.
  // Returns milliseconds the caller should sleep before next idle check (0 if full speed).
  int run_idle_slice(cudaStream_t st, int max_iters = 1);

  // Register a Mia L1 FP8 weight matrix (e.g. layer L's wq_a: N x K) for V4 FP8 inference mining.
  int register_infer_layer_l1_fp8(int layer_id, const uint8_t* d_l1_fp8, const uint8_t* d_ue8m0_scales,
                                  int n, int k, cudaStream_t st);

  // Register two vertically-concatenated Mia L1 FP8 weight matrices ([n0, k] and [n1, k]) as a single
  // logical [(n0 + n1), k] Pearl V4 layer with ZERO extra weight VRAM copy (e.g. shared expert [w1; w3] -> 1152x5120).
  int register_infer_layer_l1_fp8_cat2(int layer_id,
                                       const uint8_t* d_l1_fp8_0, const uint8_t* d_ue8m0_0, int n0,
                                       const uint8_t* d_l1_fp8_1, const uint8_t* d_ue8m0_1, int n1,
                                       int k, cudaStream_t st);

  // Register a contiguous 4x-stacked Mia L1 FP8 weight matrix (e.g. TOA wq_b 32768x1280 with n_slice=8192)
  // as a single logical [n_total, k] Pearl V4 InferLayer (1 A-prep + 1 NoisyQuant + 1 TMA split4 GEMM!).
  int register_infer_layer_fp8_cat4(const std::string& name, const uint8_t* d_b_fp8, const uint32_t* d_b_scale,
                                    int n_total, int k, int n_slice = 8192);
  int register_infer_layer_fp8_cat4(const std::string& name, const uint8_t* d_b_fp8, const uint8_t* d_b_scale,
                                    int n_total, int k, int n_slice = 8192);

  // Register `k_slices` horizontally-concatenated Mia L1 FP8 weight matrices (each [n, k_slice] stored contiguously
  // back-to-back at d_l1_fp8_base, e.g. wo_b cat3_K [5120x6144] or cat4_K [5120x8192]) as ONE logical [n, k_slices*k_slice]
  // Pearl V4 InferLayer (100% lossless, 100% consensus-legal since K <= 65536, 0 extra weight VRAM copy!).
  int register_infer_layer_l1_fp8_catk(int layer_id, const uint8_t* d_l1_fp8_base, const uint8_t* d_ue8m0_base,
                                       int n, int k_slice, int k_slices, cudaStream_t st);

  // Async comm-shadow pre-stage of A-prep (prequant+Merkle+noisy_quant) on infer_prep_st after wait_st completes.
  // When the immediately following try_infer_gemm_fp8* / split4 / pipelined matches (handle, d_x_fp8, d_x_ue8m0, m),
  // it waits on ev_prestage_ready and jumps straight into launch_infer_gemm_sm121* (0 us prep on critical path!).
  bool prestage_infer_a_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                            int m, cudaStream_t wait_st);

  // Attempt to run a Pearl-mined V4 FP8 inference GEMM for a registered layer.
  // If reuse_prev_a is true and (d_x_bf16, m, k, header) match the immediately preceding call,
  // reuses prequantized A and its Merkle roots (zero extra prequant/Merkle overhead for shared inputs like wq_a+wkv!).
  bool try_infer_gemm(int handle, const __nv_bfloat16* d_x_bf16, __nv_bfloat16* d_out_bf16,
                      int m, cudaStream_t st, bool reuse_prev_a = false);

  // Same as try_infer_gemm, but takes row-major FP8 E4M3 activations [m][k] + ue8m0 [m][k/32] directly (2x less bandwidth).
  bool try_infer_gemm_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                          __nv_bfloat16* d_out_bf16, int m, cudaStream_t st, bool reuse_prev_a = false);

  // Same as try_infer_gemm_fp8, but fuses + sum3_part[0] + sum3_part[1] + sum3_part[2] into d_out_bf16 (for wo_b k=3!).
  bool try_infer_gemm_fp8_sum4(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                               __nv_bfloat16* d_out_bf16, int m,
                               const __nv_bfloat16* d_sum3_part, size_t sum3_slot, cudaStream_t st);

  // Run a fused K-concatenated Pearl-mined V4 FP8 inference GEMM (e.g. wo_b cat3_K K=6144 + sum2(p.part[0]),
  // or wo_b cat4_K K=8192 with d_sum_part == nullptr!).
  // Reads `k / 2048` horizontal 2048-col FP8 activation slices spaced by `slice_stride_rows` rows in (d_x_fp8, d_x_ue8m0)
  // with ZERO extra copy, and optionally fuses + d_sum_part[m, n] (sum2) directly into d_out_bf16!
  bool try_infer_gemm_fp8_catk(int handle, const uint8_t* d_x_fp8_base, const uint8_t* d_x_ue8m0_base,
                               size_t slice_stride_rows, __nv_bfloat16* d_out_bf16, int m,
                               const __nv_bfloat16* d_sum_part, cudaStream_t st);

  // Run a fused dual-output Pearl-mined V4 FP8 inference GEMM (e.g. cat2 [wq_a; wkv] with N=1280+512=1792, K=5120).
  // Runs prequant+Merkle, noisy_quant, and infer_gemm ONCE, routing cols [0, split_n) -> d_out_0 [m, split_n]
  // and cols [split_n, n) -> d_out_1 [m, n - split_n]. Requires split_n % 128 == 0 and n % 128 == 0.
  bool try_infer_gemm_fp8_split2(int handle, const uint8_t* d_a_fp8, const uint8_t* d_a_ue8m0,
                                 __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                 int split_n, int m, int n, int k, cudaStream_t st,
                                 bool is_prefill = true);

  // Run a fused 4-output Pearl-mined V4 FP8 inference GEMM (e.g. cat4 TOA wq_b 32768x1280 with n_slice=8192).
  // Single A-prep + single NoisyQuant + single TMA GEMM writing CTA-uniformly into d_out{0..3}[m, out_ld_per_slice].
  bool try_infer_gemm_fp8_split4(int handle, int m, const void* d_x_bf16,
                                 void* d_out0_bf16, void* d_out1_bf16,
                                 void* d_out2_bf16, void* d_out3_bf16,
                                 int out_ld_per_slice, cudaStream_t stream);
  bool try_infer_gemm_fp8_split4(int handle, int m, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                 void* d_out0_bf16, void* d_out1_bf16,
                                 void* d_out2_bf16, void* d_out3_bf16,
                                 int out_ld_per_slice, cudaStream_t stream);
  bool try_infer_gemm_fp8_split4(int handle, const uint8_t* d_a_fp8, const uint8_t* d_a_ue8m0,
                                 __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                 __nv_bfloat16* d_out_2, __nv_bfloat16* d_out_3,
                                 int split_stride, int m, int n, int k, cudaStream_t st,
                                 bool is_prefill = true);

  // Descriptor for one slice in a pipelined independent-A FP8 inference batch (e.g., wo_b grouped_pq 3-4 slices).
  struct InferFp8Slice {
    int handle = -1;
    const uint8_t* d_x_fp8 = nullptr;
    const uint8_t* d_x_ue8m0 = nullptr;
    __nv_bfloat16* d_out_bf16 = nullptr;
    const __nv_bfloat16* d_sum3_part = nullptr;  // optional fused + part[0..2] (for wo_b final slice)
    size_t sum3_slot = 0;
  };

  // Run a batch of `count` Pearl-mined V4 FP8 inference GEMMs sharing the exact same FP8 input
  // (d_x_fp8, d_x_ue8m0) of shape [m, K] (e.g. wq_a+wkv [count=2] and TOA wq_b [count=4]).
  // Runs prequant+Merkle once on `st`, then overlaps finalize+noisy_quant(slice s+1) on `infer_prep_st`
  // with infer_gemm(slice s) on `st` via 2-slot ping-pong buffers & lightweight CUDA events (zero host sync!).
  // Returns true iff ALL `count` slices were executed (atomic all-or-nothing pre-validation).
  bool try_infer_gemm_fp8_shared_a_batch(const int* handles, __nv_bfloat16* const* d_outs, int count,
                                         const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                         int m, cudaStream_t st);

  // Run a batch of `count` Pearl-mined V4 FP8 inference GEMMs whose FP8 inputs are already materialized
  // in distinct buffers (e.g. wo_b grouped_pq 3-4 slices, with optional sum4 on the final slice).
  // Overlaps prequant+Merkle+finalize+noisy_quant(slice s+1) on `infer_prep_st` with infer_gemm(slice s)
  // on `st` via 2-slot ping-pong buffers & lightweight CUDA events (zero host sync!).
  // Returns true iff ALL `count` slices were executed (atomic all-or-nothing pre-validation).
  bool try_infer_gemm_fp8_pipelined(const InferFp8Slice* slices, int count, int m, cudaStream_t st);

  // Run Pearl-mined concatenated [w1; w3] FP8 GEMM into caller-provided BF16 scratch `d_tmp_bf16`
  // (size >= min(m, max_chunk) * (2 * n_inter) bf16 elements, e.g. MoePWs::shout), followed by
  // bit-exact SwiGLU + per-32 act_quant into d_hq [m][n_inter] E4M3 and d_hs [m][n_inter/32] UE8M0.
  // Automatically balanced-chunks large m so ZERO extra Pearl workspace VRAM is needed.
  bool try_infer_gemm_fp8_swiglu(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                 __nv_bfloat16* d_tmp_bf16, uint8_t* d_hq, uint8_t* d_hs,
                                 int m, cudaStream_t st);

  // CUDA-graph-safe decode FP8 PoUW mining (m = 4, 8, 12, 16, ..., 64; zero host copies, zero syncs, zero allocs!).
  bool try_decode_gemm_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                           __nv_bfloat16* d_out_bf16, int m, cudaStream_t st);

  // CUDA-graph-safe decode FP8 PoUW mining with fused BF16 RMSNorm prologue (zero separate rmsnorm launch/DRAM round-trip!).
  bool try_decode_gemm_rmsnorm(int handle, const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
                               __nv_bfloat16* d_out_bf16, int m, cudaStream_t st);

  // Record active inference/decode execution so background ancestor rotation waits for an idle gap.
  void touch_active();

  // Wait up to timeout_s for initial V4 job + all registered layers to be prepared on prep_st.
  bool wait_initial_ready(double timeout_s = 15.0);

  // Query prepared B-side device pointers & exact byte sizes (for L2 prefetching during decode).
  // Returns true iff layer exists, b_ready == true, and d_b_prime != nullptr.
  bool get_layer_b_ptrs(int handle, const void** b_prime_out, size_t* b_prime_bytes_out,
                        const void** b_peel_out, size_t* b_peel_bytes_out) const;

  // Block until any in-flight single-layer background B-prep on prep_st finishes (1 relaxed atomic load fast path).
  void wait_prep_quiesce() const;

  // Process-wide CUDA graph capture admission gate: pauses background prep_st launches for the capture window.
  void begin_capture_quiesce();
  void end_capture_quiesce();

  // Stream-ordered commit of any background-staged B-side layer rotation onto `st` (1 relaxed atomic load fast path).
  // Eliminates in-place weight overwrite races against captured CUDA decode graphs and refreshes expired per-layer bounds.
  void commit_staged_b(cudaStream_t st);

  // True if decode mining is enabled and configured.
  bool decode_enabled() const;
  int decode_layer_stride() const;
  int decode_max_m() const;
  bool fuse_toa_wqb() const;
  bool fuse_wob_k() const;
  bool infer_shared_shadow_only() const;

  // True if a live V3 or V4 mining job is active.
  bool has_job() const;
  // Backward-compatible alias (returns has_job() so serve.cpp idle loop works for both V3 and V4).
  bool has_fp8_job() const { return has_job(); }

  // Snapshot live stats.
  MiningStats stats() const;

  // Dynamically update idle power cap at runtime (by % of max_power_w or direct watts).
  void set_idle_power_pct(double pct);
  void set_idle_watts(double watts);

  // Dynamically toggle inference PoUW mining at runtime (zero-restart prefill + CUDA-graph-safe decode bypass).
  void set_infer_mine_enabled(bool enabled);
  bool infer_mine_enabled() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace pearl
