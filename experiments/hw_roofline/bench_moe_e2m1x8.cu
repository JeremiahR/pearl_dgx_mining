// Quick GB10 (sm_121a) strictly-interleaved A/B for moe.cu's exact FP4 decode inner loop:
//   Baseline: 2x e2m1x4_expand (20 ALU insns) + shift-mask mma_e4m3_e2m1 (current moe.cu lines 160 & 206)
//   Opt     : e2m1x8_expand (4 ALU insns) + hardware mma_e4m3_e2m1_bid (0 shift-mask, 0-ULP bit-exact!)

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %d: %s\n", __LINE__, cudaGetErrorString(_e)); exit(1); } } while (0)

__device__ __forceinline__ uint4 ldg_stream128(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_stream32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x4_expand(uint32_t v16) {
  uint32_t p = __byte_perm(v16, 0, 0x1100);
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}
__device__ __forceinline__ void e2m1x8_expand(uint32_t pk, uint32_t& b0, uint32_t& b1) {
  const uint32_t lo = (pk & 0x0F0F0F0Fu) << 2;
  const uint32_t hi = (pk & 0xF0F0F0F0u) >> 2;
  b0 = __byte_perm(lo, hi, 0x5140u);
  b1 = __byte_perm(lo, hi, 0x7362u);
}
__device__ __forceinline__ void mma_e4m3_e2m1(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
template <uint16_t BID_B>
__device__ __forceinline__ void mma_e4m3_e2m1_bid(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb), "h"(BID_B), "h"((uint16_t)0));
}

template <bool OPT, int G_GROUPS>
__global__ void __launch_bounds__(256) k_moe_dec_ab(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    float* __restrict__ out, int ntiles) {
  // Simulates moe.cu up/down: 8 warps/CTA, each tile = 16 rows x 5120 K (80 steps of 64)
  constexpr int P = 80;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tid_tile = blockIdx.x * 8 + warp;
  if (tid_tile >= ntiles) return;
  const uint8_t* wp = W + ((size_t)tid_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S + ((size_t)tid_tile * P * 8 + g) * 4;

  float c[G_GROUPS][2][4] = {};
  for (int p = 0; p < P; ++p) {
    uint4 w = ldg_stream128(wp + p * 512);
    uint32_t sc = ldg_stream32(sp + p * 32);
#pragma unroll
    for (int gr = 0; gr < G_GROUPS; ++gr) {
      const uint2 a0 = __ldg(reinterpret_cast<const uint2*>(xq + ((gr * 16 + g) * 5120) + (2 * p) * 32 + 8 * t));
      const uint2 a1 = __ldg(reinterpret_cast<const uint2*>(xq + ((gr * 16 + g) * 5120) + (2 * p + 1) * 32 + 8 * t));
      const uint2 a0h = __ldg(reinterpret_cast<const uint2*>(xq + ((gr * 16 + g + 8) * 5120) + (2 * p) * 32 + 8 * t));
      const uint2 a1h = __ldg(reinterpret_cast<const uint2*>(xq + ((gr * 16 + g + 8) * 5120) + (2 * p + 1) * 32 + 8 * t));
      const uint32_t sfa0 = __ldg(xs + (gr * 16 + g + 8 * (lane & 1)) * 160 + 2 * p);
      const uint32_t sfa1 = __ldg(xs + (gr * 16 + g + 8 * (lane & 1)) * 160 + 2 * p + 1);
      if constexpr (OPT) {
        uint32_t b0, b1;
        e2m1x8_expand(w.x, b0, b1); mma_e4m3_e2m1_bid<0>(c[gr][0], a0.x, a0h.x, a0.y, a0h.y, b0, b1, sfa0, sc);
        e2m1x8_expand(w.y, b0, b1); mma_e4m3_e2m1_bid<1>(c[gr][0], a1.x, a1h.x, a1.y, a1h.y, b0, b1, sfa1, sc);
        e2m1x8_expand(w.z, b0, b1); mma_e4m3_e2m1_bid<2>(c[gr][1], a0.x, a0h.x, a0.y, a0h.y, b0, b1, sfa0, sc);
        e2m1x8_expand(w.w, b0, b1); mma_e4m3_e2m1_bid<3>(c[gr][1], a1.x, a1h.x, a1.y, a1h.y, b0, b1, sfa1, sc);
      } else {
        mma_e4m3_e2m1(c[gr][0], a0.x, a0h.x, a0.y, a0h.y, e2m1x4_expand(w.x & 0xFFFFu), e2m1x4_expand(w.x >> 16), sfa0, sc & 0xFFu);
        mma_e4m3_e2m1(c[gr][0], a1.x, a1h.x, a1.y, a1h.y, e2m1x4_expand(w.y & 0xFFFFu), e2m1x4_expand(w.y >> 16), sfa1, (sc >> 8) & 0xFFu);
        mma_e4m3_e2m1(c[gr][1], a0.x, a0h.x, a0.y, a0h.y, e2m1x4_expand(w.z & 0xFFFFu), e2m1x4_expand(w.z >> 16), sfa0, (sc >> 16) & 0xFFu);
        mma_e4m3_e2m1(c[gr][1], a1.x, a1h.x, a1.y, a1h.y, e2m1x4_expand(w.w & 0xFFFFu), e2m1x4_expand(w.w >> 16), sfa1, sc >> 24);
      }
    }
  }
  out[tid_tile * 32 + lane] = c[0][0][0] + c[G_GROUPS - 1][1][3];
}

int main() {
  // 16 experts * 36 tiles * 2 (w1+w3) = 1152 tiles (~47 MB FP4 weights, cold in LPDDR5X!)
  constexpr int NT = 2304;  // ~94 MB (32 experts W1+W3)
  uint8_t *xq, *xs, *W, *S;
  float *o0, *o1;
  CK(cudaMalloc(&xq, 64 * 5120));
  CK(cudaMalloc(&xs, 64 * 160));
  CK(cudaMalloc(&W, (size_t)NT * 80 * 512));
  CK(cudaMalloc(&S, (size_t)NT * 80 * 32));
  CK(cudaMalloc(&o0, (size_t)NT * 32 * 4));
  CK(cudaMalloc(&o1, (size_t)NT * 32 * 4));
  CK(cudaMemset(xq, 0x38, 64 * 5120));
  CK(cudaMemset(xs, 127, 64 * 160));
  CK(cudaMemset(W, 0x5A, (size_t)NT * 80 * 512));
  CK(cudaMemset(S, 126, (size_t)NT * 80 * 32));

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  auto run_ab = [&](auto fn0, auto fn1, const char* lbl) {
    fn0(); fn1(); CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h0(NT * 32), h1(NT * 32);
    CK(cudaMemcpy(h0.data(), o0, h0.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h1.data(), o1, h1.size() * 4, cudaMemcpyDeviceToHost));
    int diff = 0;
    for (size_t i = 0; i < h0.size(); ++i) diff += (h0[i] != h1[i]);
    constexpr int IT = 25;
    std::vector<float> t0(IT), t1(IT);
    for (int i = -5; i < IT; ++i) {
      float m0, m1;
      CK(cudaEventRecord(e0)); fn0(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&m0, e0, e1));
      CK(cudaEventRecord(e0)); fn1(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&m1, e0, e1));
      if (i >= 0) { t0[i] = m0 * 1000.f; t1[i] = m1 * 1000.f; }
    }
    std::sort(t0.begin(), t0.end()); std::sort(t1.begin(), t1.end());
    double bytes = (double)NT * 80 * (512 + 32);
    printf("  %-18s | p20: base=%6.1f us (%5.1f GB/s) opt=%6.1f us (%5.1f GB/s, %5.3fx) | med: %5.3fx | bit_diff=%d\n",
           lbl, t0[5], bytes / (t0[5] * 1e3), t1[5], bytes / (t1[5] * 1e3), t0[5] / t1[5], t0[12] / t1[12], diff);
  };
  printf("=== moe.cu e2m1x4_expand vs e2m1x8_expand+bid (NT=%d, 100 MB FP4) ===\n", NT);
  run_ab([&] { k_moe_dec_ab<false, 1><<<NT / 8, 256>>>(xq, xs, W, S, o0, NT); },
         [&] { k_moe_dec_ab<true,  1><<<NT / 8, 256>>>(xq, xs, W, S, o1, NT); }, "G=1 (R<=16)");
  run_ab([&] { k_moe_dec_ab<false, 2><<<NT / 8, 256>>>(xq, xs, W, S, o0, NT); },
         [&] { k_moe_dec_ab<true,  2><<<NT / 8, 256>>>(xq, xs, W, S, o1, NT); }, "G=2 (R=17..32)");
  run_ab([&] { k_moe_dec_ab<false, 4><<<NT / 8, 256>>>(xq, xs, W, S, o0, NT); },
         [&] { k_moe_dec_ab<true,  4><<<NT / 8, 256>>>(xq, xs, W, S, o1, NT); }, "G=4 (R=33..64)");
  return 0;
}
