// End-to-End Integration & CUDA-Graph Verification Test against the REAL patched
// ds41f-engine/engine/kernels/prefill.cu (compiled into prefill_patched.o).
//
// Tests ALL 5 patched entry points:
//   1. dsk::gemm_fp8_p        (single-seg & 2-seg, M = 20, 24, 32, 40, 44, 52, 64, 100, 300)
//   2. dsk::gemm_fp8_swiglu_p (N=576, K=5120, M = 24, 52, 300)
//   3. dsk::gemm_fp8_sum4_p   (N=5120, K=2048, M = 300)
//   4. dsk::gemm_woa_p        (N=2048, K=4096, grp=1024, both yb + q/qs, M = 24, 44, 256)
//   5. dsk::gemm_bf16_p       (router gate N=384, K=5120, M = 24, 44, 64)
//
// Also verifies COLD-FIRST-CALL CUDA Graph capture (cudaStreamCaptureModeGlobal) + 50x replay!
//
// Usage:
//   DSGB10_PF_TMA=0 ./test_patched_prefill_e2e /tmp/turbo_tma_pf/ref_dump.bin
//   DSGB10_PF_TMA=1 ./test_patched_prefill_e2e /tmp/turbo_tma_pf/tma_dump.bin
//   cmp /tmp/turbo_tma_pf/ref_dump.bin /tmp/turbo_tma_pf/tma_dump.bin

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels/dsk.h"

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t _e = (x);                                                                       \
    if (_e != cudaSuccess) {                                                                    \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                             \
    }                                                                                           \
  } while (0)

namespace {

void fill_fp8(std::vector<uint8_t>& v, uint32_t seed) {
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    v[i] = static_cast<uint8_t>(0x24 + (x % 24)) | ((x & 0x100u) ? 0x80u : 0u);
  }
}

void fill_scale(std::vector<uint8_t>& v, uint32_t seed) {
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t x = static_cast<uint32_t>(i) * 1103515245u + seed;
    v[i] = static_cast<uint8_t>(123 + ((x >> 8) % 9));
  }
}

void fill_bf16(std::vector<uint16_t>& v, uint32_t seed) {
  for (size_t i = 0; i < v.size(); ++i) {
    uint32_t x = static_cast<uint32_t>(i) * 1664525u + seed;
    v[i] = static_cast<uint16_t>(0x3b80 + ((x >> 4) % 256)) ^ ((x & 0x1000u) ? 0x8000u : 0u);
  }
}

void dump_device(FILE* f, const void* d_ptr, size_t bytes) {
  std::vector<uint8_t> h(bytes);
  CK(cudaMemcpy(h.data(), d_ptr, bytes, cudaMemcpyDeviceToHost));
  if (std::fwrite(h.data(), 1, bytes, f) != bytes) {
    std::fprintf(stderr, "fwrite failed\n");
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <out_dump.bin>\n", argv[0]);
    return 2;
  }
  CK(cudaFree(0));
  FILE* f = std::fopen(argv[1], "wb");
  if (!f) {
    std::perror("fopen");
    return 1;
  }

  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));

  // Allocate generous deterministic buffers
  const int maxM = 300, maxN = 8192, maxK = 5120;
  std::vector<uint8_t> h_xq((size_t)maxM * maxK), h_xs((size_t)maxM * maxK / 32);
  std::vector<uint8_t> h_w0((size_t)maxN * maxK), h_s0((size_t)(maxN / 32) * (maxK / 32));
  std::vector<uint8_t> h_w1((size_t)4096 * maxK), h_s1((size_t)(4096 / 32) * (maxK / 32));
  std::vector<uint16_t> h_bfx((size_t)maxM * 8192), h_bfw((size_t)512 * maxK);
  std::vector<uint16_t> h_part((size_t)3 * maxM * 5120);
  fill_fp8(h_xq, 1); fill_scale(h_xs, 2);
  fill_fp8(h_w0, 3); fill_scale(h_s0, 4);
  fill_fp8(h_w1, 5); fill_scale(h_s1, 6);
  fill_bf16(h_bfx, 7); fill_bf16(h_bfw, 8); fill_bf16(h_part, 9);

  uint8_t *d_xq, *d_xs, *d_w0, *d_s0, *d_w1, *d_s1, *d_hq, *d_hs;
  __nv_bfloat16 *d_bfx, *d_y0, *d_y1, *d_part;
  uint8_t* d_bfw;
  float* d_yf;
  CK(cudaMalloc(&d_xq, h_xq.size())); CK(cudaMalloc(&d_xs, h_xs.size()));
  CK(cudaMalloc(&d_w0, h_w0.size())); CK(cudaMalloc(&d_s0, h_s0.size()));
  CK(cudaMalloc(&d_w1, h_w1.size())); CK(cudaMalloc(&d_s1, h_s1.size()));
  CK(cudaMalloc(&d_hq, (size_t)maxM * 2048)); CK(cudaMalloc(&d_hs, (size_t)maxM * 2048 / 32));
  CK(cudaMalloc(&d_bfx, h_bfx.size() * 2)); CK(cudaMalloc(&d_bfw, h_bfw.size() * 2));
  CK(cudaMalloc(&d_y0, (size_t)maxM * maxN * 2)); CK(cudaMalloc(&d_y1, (size_t)maxM * 4096 * 2));
  CK(cudaMalloc(&d_part, h_part.size() * 2));
  CK(cudaMalloc(&d_yf, (size_t)maxM * 512 * 4));

  CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_w0, h_w0.data(), h_w0.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_s0, h_s0.data(), h_s0.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_s1, h_s1.data(), h_s1.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_bfx, h_bfx.data(), h_bfx.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_bfw, h_bfw.data(), h_bfw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_part, h_part.data(), h_part.size() * 2, cudaMemcpyHostToDevice));

  // CRITICAL: Run COLD-FIRST-CALL INSIDE cudaStreamBeginCapture (cudaStreamCaptureModeGlobal)!
  // Captures ALL wide-64 C=8 shapes in a single CUDA Graph and replays it 50x!
  {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));

    // Wide-64 M=44 2-seg wq_a+wkv (320+128, K=5120) -> hits TMA 64x32!
    const dsk::Fp8Seg seg_qkv[2] = {{d_w0, d_s0, d_y0, 320, 0}, {d_w1, d_s1, d_y1, 128, 0}};
    dsk::gemm_fp8_p(d_xq, d_xs, 44, seg_qkv, 2, 5120, st);

    // Wide-64 M=52 wq_b (8192, K=1280) -> hits TMA 64x128!
    const dsk::Fp8Seg seg_qb = {d_w0, d_s0, d_y0, 8192, 0};
    dsk::gemm_fp8_p(d_xq, d_xs, 52, &seg_qb, 1, 1280, st);

    // Wide-64 M=48 wo_b (5120, K=2048) -> hits TMA 64x64!
    const dsk::Fp8Seg seg_ob = {d_w0, d_s0, d_y0, 5120, 0};
    dsk::gemm_fp8_p(d_xq, d_xs, 48, &seg_ob, 1, 2048, st);

    // Wide-64 M=52 SwiGLU sh_w1/sh_w3 (576, K=5120) -> hits TMA 64x64 SwiGLU!
    dsk::gemm_fp8_swiglu_p(d_xq, d_xs, 52, d_w0, d_s0, d_w1, d_s1, 576, 5120, d_hq, d_hs, st);

    // Wide-64 M=44 wo_a (2048, K=4096, grp=1024) -> hits TMA 64x32 wo_a!
    dsk::gemm_woa_p(d_bfx, 44, d_w0, d_s0, 2048, 4096, 1024, d_y1, d_hq, d_hs, st);

    // Wide-64 M=44 router gate (384, K=5120) -> hits 32x16 bf16!
    dsk::gemm_bf16_p(d_bfx, 44, d_bfw, 384, 5120, d_yf, st);

    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    for (int rep = 0; rep < 50; ++rep) {
      CK(cudaGraphLaunch(exec, st));
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));

    // Dump final graph outputs for bit-exact check
    dump_device(f, d_y0, (size_t)48 * 5120 * 2);
    dump_device(f, d_y1, (size_t)44 * 2048 * 2);
    dump_device(f, d_hq, (size_t)44 * 2048);
    dump_device(f, d_hs, (size_t)44 * 2048 / 32);
    dump_device(f, d_yf, (size_t)44 * 384 * 4);
  }

  // Now test EVERY individual dispatch regime directly & dump every byte!
  struct Case { int M, N, K; };
  Case fp8_cases[] = {
      {20, 448, 5120},   // M<=32 narrow (fallback cp32x32)
      {24, 3072, 1280},  // M<=32 med (TMA 32x64)
      {28, 8192, 1280},  // M<=32 wide (TMA 32x128)
      {32, 5120, 2048},  // M=32 wide (TMA 32x128)
      {40, 1280, 5120},  // 32<M<=64 narrow (TMA 64x32)
      {48, 5120, 1536},  // 32<M<=64 med (TMA 64x64)
      {64, 8192, 1280},  // M=64 wide (TMA 64x128)
      {100, 5120, 2048}, // 64<M<=128 (TMA 128x64)
      {100, 8192, 1280}, // 64<M<=128 wide (TMA 128x128)
      {300, 1280, 5120}, // M>128 prefill (TMA 128x128)
      {300, 448, 5120},  // M>128 N%128!=0 (TMA 128x64)
  };
  for (const auto& c : fp8_cases) {
    CK(cudaMemsetAsync(d_y0, 0, (size_t)c.M * c.N * 2, st));
    const dsk::Fp8Seg s = {d_w0, d_s0, d_y0, c.N, 0};
    dsk::gemm_fp8_p(d_xq, d_xs, c.M, &s, 1, c.K, st);
    CK(cudaStreamSynchronize(st));
    dump_device(f, d_y0, (size_t)c.M * c.N * 2);
  }

  // 2-segment wq_b + ix_wqb (8192 + 4096, K=1280) at M=48
  {
    const dsk::Fp8Seg segs[2] = {{d_w0, d_s0, d_y0, 8192, 0}, {d_w1, d_s1, d_y1, 4096, 0}};
    dsk::gemm_fp8_p(d_xq, d_xs, 48, segs, 2, 1280, st);
    CK(cudaStreamSynchronize(st));
    dump_device(f, d_y0, (size_t)48 * 8192 * 2);
    dump_device(f, d_y1, (size_t)48 * 4096 * 2);
  }

  // SwiGLU across M=24, 52, 300
  for (int M : {24, 52, 300}) {
    dsk::gemm_fp8_swiglu_p(d_xq, d_xs, M, d_w0, d_s0, d_w1, d_s1, 576, 5120, d_hq, d_hs, st);
    CK(cudaStreamSynchronize(st));
    dump_device(f, d_hq, (size_t)M * 576);
    dump_device(f, d_hs, (size_t)M * 576 / 32);
  }

  // gemm_fp8_sum4_p at M=300
  {
    const dsk::Fp8Seg s = {d_w0, d_s0, d_y0, 5120, 0};
    dsk::gemm_fp8_sum4_p(d_xq, d_xs, 300, s, 2048, d_part, (size_t)300 * 5120, st);
    CK(cudaStreamSynchronize(st));
    dump_device(f, d_y0, (size_t)300 * 5120 * 2);
  }

  // gemm_woa_p across M=24, 44, 256 (both yb and q/qs!)
  for (int M : {24, 44, 256}) {
    dsk::gemm_woa_p(d_bfx, M, d_w0, d_s0, 2048, 4096, 1024, d_y1, d_hq, d_hs, st);
    CK(cudaStreamSynchronize(st));
    dump_device(f, d_y1, (size_t)M * 2048 * 2);
    dump_device(f, d_hq, (size_t)M * 2048);
    dump_device(f, d_hs, (size_t)M * 2048 / 32);
  }

  // gemm_bf16_p router gate across M=24, 44, 64
  for (int M : {24, 44, 64}) {
    dsk::gemm_bf16_p(d_bfx, M, d_bfw, 384, 5120, d_yf, st);
    CK(cudaStreamSynchronize(st));
    dump_device(f, d_yf, (size_t)M * 384 * 4);
  }

  std::fclose(f);
  CK(cudaStreamDestroy(st));
  CK(cudaFree(d_xq)); CK(cudaFree(d_xs)); CK(cudaFree(d_w0)); CK(cudaFree(d_s0));
  CK(cudaFree(d_w1)); CK(cudaFree(d_s1)); CK(cudaFree(d_hq)); CK(cudaFree(d_hs));
  CK(cudaFree(d_bfx)); CK(cudaFree(d_bfw)); CK(cudaFree(d_y0)); CK(cudaFree(d_y1));
  CK(cudaFree(d_part)); CK(cudaFree(d_yf));
  std::printf("OK: wrote %s (DSGB10_PF_TMA=%s)\n", argv[1],
              std::getenv("DSGB10_PF_TMA") ? std::getenv("DSGB10_PF_TMA") : "unset");
  return 0;
}
