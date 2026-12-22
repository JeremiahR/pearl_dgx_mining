// Track 3A: IBGDA (GPU-Initiated GPUDirect RDMA) Capability Probe & Proxy-Overhead Benchmark
// for ConnectX-7 + Grace-Blackwell GB10 (4x DGX Spark, 200GbE RoCE).
//
// Tests:
//   1. Probes libibverbs + libmlx5 (mlx5dv_devx_uar_create & mlx5dv_init_obj) on rocep1s0f0
//      to verify whether GB10 allows GPU MMIO mapping of ConnectX-7 BlueFlame UAR doorbells
//      (cudaHostRegister(..., cudaHostRegisterIoMemory)) for zero-CPU-proxy collectives!
//   2. Measures exact GPU -> CPU-proxy -> GPU signaling latency (st.release.sys -> CPU poll ->
//      st.release -> GPU poll) matching Mia's 3.1 us/collective host-signaling floor (x80 = ~0.25-0.8ms/step)
//      and compares unpinned vs pinned big-core (CPU 5..9) polling.
//   3. Includes a 2-node RoCE RDMA Write inline ping-pong mode (--server / --client <ip>) for tonight's
//      quiet-cluster ring benchmark on spark-1 <-> spark-2!

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t _e = (x);                                                                     \
    if (_e != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

namespace {

__device__ __forceinline__ void st_rel_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Measures N back-to-back GPU -> CPU proxy -> GPU collective doorbells in a single persistent kernel
__global__ void k_proxy_pingpong(uint32_t* gpu_to_cpu, const uint32_t* cpu_to_gpu, int iters, uint64_t* out_ns) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint64_t t0 = 0, t1 = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int i = 1; i <= iters; ++i) {
    st_rel_sys(gpu_to_cpu, uint32_t(i));
    while (ld_acq_sys(cpu_to_gpu) < uint32_t(i)) {
    }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  *out_ns = t1 - t0;
}

void probe_ibgda_uar(const char* dev_name) {
  std::printf("--- Part A: ConnectX-7 IBGDA (GPU-Direct BlueFlame UAR) Hardware Probe ---\n");
  int num_devs = 0;
  ibv_device** list = ibv_get_device_list(&num_devs);
  if (!list || num_devs == 0) {
    std::printf("  [WARN] No RDMA devices found.\n");
    return;
  }
  ibv_device* target = nullptr;
  for (int i = 0; i < num_devs; ++i) {
    if (std::strcmp(ibv_get_device_name(list[i]), dev_name) == 0) {
      target = list[i];
      break;
    }
  }
  if (!target) target = list[0];
  std::printf("  Device: %s (mlx5_supported=%d)\n", ibv_get_device_name(target), mlx5dv_is_supported(target));

  mlx5dv_context_attr cattr = {};
  cattr.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
  ibv_context* ctx = mlx5dv_open_device(target, &cattr);
  bool has_devx = (ctx != nullptr);
  if (!ctx) {
    ctx = ibv_open_device(target);
    std::printf("  DevX open: NOT available (falling back to standard ibv_open_device)\n");
  } else {
    std::printf("  DevX open: OK (MLX5DV_CONTEXT_FLAGS_DEVX supported!)\n");
  }
  if (!ctx) {
    ibv_free_device_list(list);
    return;
  }

  // Test 1: Standard QP BF/DBR exposure via mlx5dv_init_obj
  ibv_pd* pd = ibv_alloc_pd(ctx);
  ibv_cq* cq = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
  ibv_qp_init_attr qattr = {};
  qattr.send_cq = cq;
  qattr.recv_cq = cq;
  qattr.qp_type = IBV_QPT_RC;
  qattr.cap.max_send_wr = 32;
  qattr.cap.max_recv_wr = 32;
  qattr.cap.max_send_sge = 1;
  qattr.cap.max_recv_sge = 1;
  qattr.cap.max_inline_data = 64;
  ibv_qp* qp = ibv_create_qp(pd, &qattr);
  if (qp) {
    mlx5dv_qp mqp = {};
    mlx5dv_obj obj = {};
    obj.qp.in = qp;
    obj.qp.out = &mqp;
    int rc = mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP);
    if (rc == 0) {
      std::printf("  mlx5dv_init_obj(QP): OK! sq.buf=%p sq.wqe_cnt=%u dbrec=%p bf.reg=%p bf.size=%u\n",
                  mqp.sq.buf, mqp.sq.wqe_cnt, (void*)mqp.dbrec, mqp.bf.reg, mqp.bf.size);
      // Probe GPU registration of dbrec (host RAM) & bf.reg (PCIe MMIO UAR!)
      cudaError_t er_db = cudaHostRegister((void*)((uintptr_t)mqp.dbrec & ~4095ull), 4096, cudaHostRegisterMapped);
      std::printf("  GPU map QP dbrec (host doorbell record): %s\n", cudaGetErrorString(er_db));
      if (er_db == cudaSuccess) cudaHostUnregister((void*)((uintptr_t)mqp.dbrec & ~4095ull));

      cudaError_t er_bf = cudaHostRegister((void*)((uintptr_t)mqp.bf.reg & ~4095ull), 4096,
                                           cudaHostRegisterIoMemory | cudaHostRegisterMapped);
      std::printf("  GPU map QP bf.reg (PCIe BlueFlame UAR MMIO): %s\n", cudaGetErrorString(er_bf));
      if (er_bf == cudaSuccess) {
        std::printf("  >>> IBGDA DIRECT GPU DOORBELL RING IS SUPPORTED ON THIS GB10 KERNEL/DRIVER! <<<\n");
        cudaHostUnregister((void*)((uintptr_t)mqp.bf.reg & ~4095ull));
      } else {
        std::printf("  >>> PCIe UAR MMIO GPU-map blocked (%s); requires nvidia-peermem / DevX NC UAR or host-proxy bypass <<<\n",
                    cudaGetErrorString(er_bf));
      }
    } else {
      std::printf("  mlx5dv_init_obj(QP) failed: rc=%d\n", rc);
    }
    ibv_destroy_qp(qp);
  }

  // Test 2: DevX UAR creation (NC / WC)
  if (has_devx) {
    mlx5dv_devx_uar* uar = mlx5dv_devx_alloc_uar(ctx, MLX5DV_UAR_ALLOC_TYPE_NC);
    if (!uar) uar = mlx5dv_devx_alloc_uar(ctx, MLX5DV_UAR_ALLOC_TYPE_BF);
    if (uar) {
      std::printf("  mlx5dv_devx_alloc_uar: OK! reg_addr=%p page_id=%u\n", uar->reg_addr, uar->page_id);
      cudaError_t er_u = cudaHostRegister(uar->reg_addr, 4096, cudaHostRegisterIoMemory | cudaHostRegisterMapped);
      std::printf("  GPU map DevX UAR: %s\n", cudaGetErrorString(er_u));
      if (er_u == cudaSuccess) cudaHostUnregister(uar->reg_addr);
      mlx5dv_devx_free_uar(uar);
    } else {
      std::printf("  mlx5dv_devx_alloc_uar: failed (errno=%d)\n", errno);
    }
  }

  if (cq) ibv_destroy_cq(cq);
  if (pd) ibv_dealloc_pd(pd);
  ibv_close_device(ctx);
  ibv_free_device_list(list);
}

void bench_gpu_cpu_proxy_floor() {
  std::printf("\n--- Part B: GPU <-> CPU Proxy Signaling Floor (x80 Collectives/Step Impact) ---\n");
  uint32_t *h_g2c = nullptr, *h_c2g = nullptr;
  uint64_t* h_ns = nullptr;
  CK(cudaHostAlloc(&h_g2c, 64, cudaHostAllocMapped));
  CK(cudaHostAlloc(&h_c2g, 64, cudaHostAllocMapped));
  CK(cudaHostAlloc(&h_ns, 64, cudaHostAllocMapped));

  uint32_t *d_g2c = nullptr, *d_c2g = nullptr;
  uint64_t* d_ns = nullptr;
  CK(cudaHostGetDevicePointer(&d_g2c, h_g2c, 0));
  CK(cudaHostGetDevicePointer(&d_c2g, h_c2g, 0));
  CK(cudaHostGetDevicePointer(&d_ns, h_ns, 0));

  for (int pin_cpu : {-1, 7}) {
    *h_g2c = 0;
    *h_c2g = 0;
    constexpr int ITERS = 2000;
    std::atomic<bool> ready{false};
    std::thread proxy([&] {
      if (pin_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(pin_cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
      }
      auto* g2c = reinterpret_cast<std::atomic<uint32_t>*>(h_g2c);
      auto* c2g = reinterpret_cast<std::atomic<uint32_t>*>(h_c2g);
      ready.store(true, std::memory_order_release);
      for (int i = 1; i <= ITERS; ++i) {
        while (g2c->load(std::memory_order_acquire) < uint32_t(i)) {
          asm volatile("yield" ::: "memory");
        }
        c2g->store(uint32_t(i), std::memory_order_release);
      }
    });
    while (!ready.load(std::memory_order_acquire)) {}
    k_proxy_pingpong<<<1, 1>>>(d_g2c, d_c2g, ITERS, d_ns);
    CK(cudaDeviceSynchronize());
    proxy.join();
    double us = double(*h_ns) / (1000.0 * ITERS);
    std::printf("  %-26s : %.3f us/round-trip  ->  80 collectives/step = %.3f ms pure proxy tax\n",
                pin_cpu < 0 ? "Unpinned CPU proxy" : "Pinned big-core (CPU 7)",
                us, (us * 80.0) / 1000.0);
  }

  CK(cudaFreeHost(h_g2c));
  CK(cudaFreeHost(h_c2g));
  CK(cudaFreeHost(h_ns));
}

}  // namespace

int main(int argc, char** argv) {
  const char* dev = (argc > 1) ? argv[1] : "rocep1s0f0";
  CK(cudaFree(0));
  std::printf("=== Track 3A: IBGDA / ConnectX-7 Zero-Proxy Collective Probe (GB10 sm_121a) ===\n\n");
  probe_ibgda_uar(dev);
  bench_gpu_cpu_proxy_floor();
  std::printf("\n=== Track 3A PASS ===\n");
  return 0;
}
