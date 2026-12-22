// Track E1: Real ConnectX-7 + GB10 Switchless Ring Proxy & RDMA Microbenchmark
//
// Safe standalone benchmark on spark-1 (uses CPU core 7, private QPs/MRs, self-loopback RoCE v2;
// does NOT touch ds41f-1214.service, cores 5-6, or external links).
//
// Measures back-to-back A/B on real ConnectX-7 (rocep1s0f0/f1, roceP2p1s0f0/f1) + Cortex-X925 + GB10:
//   Part 1: ConnectX-7 hardware probe (max_inline_data up to 956 B, ibv_alloc_td lockless Thread Domain)
//   Part 2: Proxy spin-loop overhead: 4x plain-PD ibv_poll_cq vs 4x TD ibv_poll_cq vs inflight_sig-guarded (0 polls)
//   Part 3: Real GB10 GPU -> CPU Proxy -> GPU doorbell latency (cuMemCreate HOST_NUMA) with 4-CQ poll vs guarded poll
//   Part 4: Real ConnectX-7 RDMA Write latency & ibv_post_send CPU cost:
//           Plain PD vs Lockless TD, inline 16..512 B vs DMA, and 1-chunk vs 2/4-chunk Cut-Through Relay!

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                                                     \
  do {                                                                                            \
    cudaError_t _e = (x);                                                                         \
    if (_e != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                               \
    }                                                                                             \
  } while (0)

#define CU_CK(x)                                                               \
  do {                                                                         \
    CUresult _r = (x);                                                         \
    if (_r != CUDA_SUCCESS) {                                                  \
      const char* _s = "?";                                                    \
      cuGetErrorString(_r, &_s);                                               \
      std::fprintf(stderr, "CU error %s:%d: %s\n", __FILE__, __LINE__, _s);    \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

inline void pin_cpu(int cpu) {
  cpu_set_t cs;
  CPU_ZERO(&cs);
  CPU_SET(cpu, &cs);
  pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
}

struct alignas(64) Flag {
  uint64_t seq;
  uint32_t nbytes;
  uint32_t op;
  uint32_t pad[12];
};

struct HostRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

HostRegion alloc_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  CU_CK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostRegion R;
  R.size = (bytes + gran - 1) / gran * gran;
  CU_CK(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  CU_CK(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  CU_CK(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  CK(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CU_CK(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = (void*)va;
  std::memset(R.ptr, 0, R.size);
  return R;
}

void free_region(HostRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap((CUdeviceptr)R.ptr, R.size);
  cuMemAddressFree((CUdeviceptr)R.ptr, R.size);
  cuMemRelease(R.handle);
  R = HostRegion{};
}

struct LoopLink {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_td* td = nullptr;
  ibv_pd* ppd = nullptr;  // parent domain (or pd if !use_td)
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  uint32_t max_inline = 0;
  bool connected = false;
};

int find_rocev2_gid(ibv_context* ctx, int tbl_len) {
  // Prefer RoCE v2 IPv4-mapped GID
  for (int i = 0; i < tbl_len; ++i) {
    ibv_gid_entry e{};
    if (ibv_query_gid_ex(ctx, 1, i, &e, 0) == 0 && e.gid_type == IBV_GID_TYPE_ROCE_V2) {
      bool is_v4 = true;
      for (int b = 0; b < 10; ++b) is_v4 &= (e.gid.raw[b] == 0);
      if (is_v4 && e.gid.raw[10] == 0xff && e.gid.raw[11] == 0xff) return i;
    }
  }
  for (int i = 0; i < tbl_len; ++i) {
    ibv_gid_entry e{};
    if (ibv_query_gid_ex(ctx, 1, i, &e, 0) == 0 && e.gid_type == IBV_GID_TYPE_ROCE_V2) return i;
  }
  return -1;
}

bool open_loop_link(LoopLink& L, const char* devname, void* region, size_t bytes, bool use_td, uint32_t req_inline,
                    bool connect_self) {
  int ndev = 0;
  ibv_device** list = ibv_get_device_list(&ndev);
  for (int i = 0; i < ndev; ++i) {
    if (std::strcmp(ibv_get_device_name(list[i]), devname) == 0) {
      L.ctx = ibv_open_device(list[i]);
      break;
    }
  }
  ibv_free_device_list(list);
  if (!L.ctx) return false;
  L.pd = ibv_alloc_pd(L.ctx);
  if (!L.pd) return false;
  L.ppd = L.pd;
  if (use_td) {
    ibv_td_init_attr td_attr{};
    L.td = ibv_alloc_td(L.ctx, &td_attr);
    if (L.td) {
      ibv_parent_domain_init_attr pda{};
      pda.pd = L.pd;
      pda.td = L.td;
      pda.comp_mask = 0;
      L.ppd = ibv_alloc_parent_domain(L.ctx, &pda);
      if (!L.ppd) L.ppd = L.pd;
    }
  }
  // Use ibv_create_cq_ex with parent_domain when use_td so CQ is also lockless!
  if (use_td && L.ppd != L.pd) {
    ibv_cq_init_attr_ex cqa{};
    cqa.cqe = 2048;
    cqa.comp_mask = IBV_CQ_INIT_ATTR_MASK_PD;
    cqa.parent_domain = L.ppd;
    ibv_cq_ex* cqex = ibv_create_cq_ex(L.ctx, &cqa);
    L.cq = cqex ? ibv_cq_ex_to_cq(cqex) : ibv_create_cq(L.ctx, 2048, nullptr, nullptr, 0);
  } else {
    L.cq = ibv_create_cq(L.ctx, 2048, nullptr, nullptr, 0);
  }
  if (!L.cq) return false;

  ibv_qp_init_attr qia{};
  qia.send_cq = L.cq;
  qia.recv_cq = L.cq;
  qia.qp_type = IBV_QPT_RC;
  qia.sq_sig_all = 0;
  qia.cap.max_send_wr = 128;
  qia.cap.max_recv_wr = 1;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = req_inline;
  L.qp = ibv_create_qp(L.ppd, &qia);
  if (!L.qp) { std::fprintf(stderr, "  [%s] create_qp(inl=%u) failed: %s\n", devname, req_inline, strerror(errno)); return false; }
  L.max_inline = qia.cap.max_inline_data;

  if (region && bytes) {
    L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!L.mr) { std::fprintf(stderr, "  [%s] ibv_reg_mr failed: %s\n", devname, strerror(errno)); return false; }
  }

  if (connect_self) {
    ibv_port_attr pa{};
    if (ibv_query_port(L.ctx, 1, &pa)) { std::fprintf(stderr, "  [%s] query_port failed\n", devname); return false; }
    int gidx = find_rocev2_gid(L.ctx, pa.gid_tbl_len);
    if (gidx < 0) { std::fprintf(stderr, "  [%s] no rocev2 gid found (tbl=%d)\n", devname, pa.gid_tbl_len); return false; }
    ibv_gid gid{};
    if (ibv_query_gid(L.ctx, 1, gidx, &gid)) { std::fprintf(stderr, "  [%s] query_gid(%d) failed\n", devname, gidx); return false; }

    ibv_qp_attr at{};
    at.qp_state = IBV_QPS_INIT;
    at.pkey_index = 0;
    at.port_num = 1;
    at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
    if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
      std::fprintf(stderr, "  [%s] qp INIT failed: %s\n", devname, strerror(errno));
      return false;
    }

    std::memset(&at, 0, sizeof(at));
    at.qp_state = IBV_QPS_RTR;
    at.path_mtu = pa.active_mtu;
    at.dest_qp_num = L.qp->qp_num;
    at.rq_psn = 0;
    at.max_dest_rd_atomic = 1;
    at.min_rnr_timer = 12;
    at.ah_attr.is_global = 1;
    at.ah_attr.grh.dgid = gid;
    at.ah_attr.grh.sgid_index = gidx;
    at.ah_attr.grh.hop_limit = 1;
    at.ah_attr.port_num = 1;
    if (ibv_modify_qp(L.qp, &at,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
      std::fprintf(stderr, "  [%s] qp RTR failed (gidx=%d): %s\n", devname, gidx, strerror(errno));
      return false;
    }

    std::memset(&at, 0, sizeof(at));
    at.qp_state = IBV_QPS_RTS;
    at.timeout = 14;
    at.retry_cnt = 7;
    at.rnr_retry = 7;
    at.sq_psn = 0;
    at.max_rd_atomic = 1;
    if (ibv_modify_qp(L.qp, &at,
                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                          IBV_QP_MAX_QP_RD_ATOMIC)) {
      std::fprintf(stderr, "  [%s] qp RTS failed: %s\n", devname, strerror(errno));
      return false;
    }
    L.connected = true;
  }
  return true;
}

void close_loop_link(LoopLink& L) {
  if (L.qp) ibv_destroy_qp(L.qp);
  if (L.mr) ibv_dereg_mr(L.mr);
  if (L.cq) ibv_destroy_cq(L.cq);
  if (L.ppd && L.ppd != L.pd) ibv_dealloc_pd(L.ppd);
  if (L.td) ibv_dealloc_td(L.td);
  if (L.pd) ibv_dealloc_pd(L.pd);
  if (L.ctx) ibv_close_device(L.ctx);
  L = LoopLink{};
}

// GPU doorbell ping-pong kernel matching ring_dev.cuh
__device__ __forceinline__ uint64_t ld_acq_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__global__ void k_gpu_doorbell_pp(Flag* post_f, Flag* wait_f, int iters, uint64_t* out_ns) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint64_t t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  for (int i = 1; i <= iters; ++i) {
    st_rel_sys(&post_f->seq, (uint64_t)i);
    while (ld_acq_sys(&wait_f->seq) < (uint64_t)i) {
    }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  *out_ns = t1 - t0;
}

double bench_rdma_write_rtt_us(LoopLink& L, uint8_t* src, uint8_t* dst, uint32_t len, bool use_inline, int iters,
                               double& post_cpu_ns_out) {
  ibv_send_wr wr{};
  ibv_sge sg{};
  sg.addr = (uint64_t)src;
  sg.length = len;
  sg.lkey = L.mr->lkey;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.sg_list = &sg;
  wr.num_sge = 1;
  wr.send_flags = IBV_SEND_SIGNALED | (use_inline ? IBV_SEND_INLINE : 0);
  wr.wr.rdma.remote_addr = (uint64_t)dst;
  wr.wr.rdma.rkey = L.mr->rkey;

  std::vector<double> rtts(iters), posts(iters);
  ibv_wc wc{};
  for (int i = -50; i < iters; ++i) {
    ibv_send_wr* bad = nullptr;
    uint64_t t0 = now_ns();
    int e = ibv_post_send(L.qp, &wr, &bad);
    uint64_t t1 = now_ns();
    if (e) {
      std::fprintf(stderr, "ibv_post_send err=%d (%s) len=%u inline=%d\n", e, strerror(e), len, (int)use_inline);
      std::exit(1);
    }
    while (ibv_poll_cq(L.cq, 1, &wc) == 0) {
    }
    uint64_t t2 = now_ns();
    if (wc.status != IBV_WC_SUCCESS) {
      std::fprintf(stderr, "wc err=%s\n", ibv_wc_status_str(wc.status));
      std::exit(1);
    }
    if (i >= 0) {
      posts[i] = (double)(t1 - t0);
      rtts[i] = (double)(t2 - t0) / 1e3;
    }
  }
  std::sort(rtts.begin(), rtts.end());
  std::sort(posts.begin(), posts.end());
  post_cpu_ns_out = posts[iters / 2];
  return rtts[iters / 2];
}

// 2-hop relay simulation on real ConnectX-7 loopback QP:
//   Hop 1: writes A (a_len) into mid_buf in K chunks (1 single post_chain!) + per-chunk flag f_cut[c]
//   Hop 2: as each f_cut[c] arrives, immediately posts relay chunk c into dst_buf (final chunk sets f_opp)
//   Measures exact wall time from Hop 1 post until f_opp lands!
double bench_cut_through_2hop_us(LoopLink& L0, LoopLink& L1, uint8_t* src, uint8_t* mid, uint8_t* dst,
                                 Flag* f_cut, Flag* f_opp, uint32_t a_len, int K_chunks, int iters) {
  std::vector<double> ts(iters);
  uint64_t seq = 1;
  uint32_t chunk_sz = ((a_len / K_chunks) + 63u) & ~63u;
  for (int it = -20; it < iters; ++it) {
    uint64_t s = seq++;
    ibv_send_wr wr[16]{};
    ibv_sge sg[16]{};
    Flag fl[8]{};
    int nw = 0;
    for (int c = 0; c < K_chunks; ++c) {
      uint32_t off = c * chunk_sz;
      uint32_t len = (c + 1 == K_chunks) ? (a_len - off) : chunk_sz;
      // Data WR
      sg[nw].addr = (uint64_t)(src + off);
      sg[nw].length = len;
      sg[nw].lkey = L0.mr->lkey;
      wr[nw].opcode = IBV_WR_RDMA_WRITE;
      wr[nw].sg_list = &sg[nw];
      wr[nw].num_sge = 1;
      wr[nw].send_flags = len <= L0.max_inline ? IBV_SEND_INLINE : 0;
      wr[nw].wr.rdma.remote_addr = (uint64_t)(mid + off);
      wr[nw].wr.rdma.rkey = L0.mr->rkey;
      nw++;
      // Flag WR (inline)
      fl[c].seq = s;
      fl[c].nbytes = a_len;
      sg[nw].addr = (uint64_t)&fl[c];
      sg[nw].length = 16;
      wr[nw].opcode = IBV_WR_RDMA_WRITE;
      wr[nw].sg_list = &sg[nw];
      wr[nw].num_sge = 1;
      wr[nw].send_flags = IBV_SEND_INLINE | ((c + 1 == K_chunks) ? IBV_SEND_SIGNALED : 0);
      wr[nw].wr.rdma.remote_addr = (uint64_t)&f_cut[c];
      wr[nw].wr.rdma.rkey = L0.mr->rkey;
      nw++;
    }
    for (int i = 0; i + 1 < nw; ++i) wr[i].next = &wr[i + 1];

    uint64_t t0 = now_ns();
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(L0.qp, wr, &bad)) {
      std::fprintf(stderr, "hop1 post failed\n");
      std::exit(1);
    }

    // Relay loop: watch f_cut[c] and immediately forward chunk c on L1!
    for (int c = 0; c < K_chunks; ++c) {
      while (__atomic_load_n(&f_cut[c].seq, __ATOMIC_ACQUIRE) < s) {
      }
      asm volatile("dmb osh" ::: "memory");
      uint32_t off = c * chunk_sz;
      uint32_t len = (c + 1 == K_chunks) ? (a_len - off) : chunk_sz;
      ibv_send_wr rwr[2]{};
      ibv_sge rsg[2]{};
      Flag rfl{};
      rsg[0].addr = (uint64_t)(mid + off);
      rsg[0].length = len;
      rsg[0].lkey = L1.mr->lkey;
      rwr[0].opcode = IBV_WR_RDMA_WRITE;
      rwr[0].sg_list = &rsg[0];
      rwr[0].num_sge = 1;
      rwr[0].send_flags = len <= L1.max_inline ? IBV_SEND_INLINE : 0;
      rwr[0].wr.rdma.remote_addr = (uint64_t)(dst + off);
      rwr[0].wr.rdma.rkey = L1.mr->rkey;
      int rn = 1;
      if (c + 1 == K_chunks) {
        rfl.seq = s;
        rfl.nbytes = a_len;
        rsg[1].addr = (uint64_t)&rfl;
        rsg[1].length = 16;
        rwr[1].opcode = IBV_WR_RDMA_WRITE;
        rwr[1].sg_list = &rsg[1];
        rwr[1].num_sge = 1;
        rwr[1].send_flags = IBV_SEND_INLINE | IBV_SEND_SIGNALED;
        rwr[1].wr.rdma.remote_addr = (uint64_t)f_opp;
        rwr[1].wr.rdma.rkey = L1.mr->rkey;
        rwr[0].next = &rwr[1];
        rn = 2;
      } else {
        rwr[0].next = nullptr;
      }
      (void)rn;
      if (ibv_post_send(L1.qp, rwr, &bad)) {
        std::fprintf(stderr, "hop2 post failed\n");
        std::exit(1);
      }
    }
    while (__atomic_load_n(&f_opp->seq, __ATOMIC_ACQUIRE) < s) {
    }
    uint64_t t1 = now_ns();
    // Drain the 2 CQEs (L0 + L1)
    ibv_wc wc{};
    while (ibv_poll_cq(L0.cq, 1, &wc) == 0) {}
    while (ibv_poll_cq(L1.cq, 1, &wc) == 0) {}
    if (it >= 0) ts[it] = (double)(t1 - t0) / 1e3;
  }
  std::sort(ts.begin(), ts.end());
  return ts[iters / 2];
}

}  // namespace

int main() {
  pin_cpu(7);  // X925 core 7 (live ds41f proxy uses cores 5-6)
  CK(cudaFree(nullptr));
  CU_CK(cuInit(0));
  std::printf("=== Track E1: ConnectX-7 + GB10 Switchless Ring Proxy & RDMA Microbenchmark (CPU 7) ===\n\n");

  // Part 1: Probe max_inline_data & Thread Domain support on rocep1s0f0
  std::printf("--- Part 1: ConnectX-7 Hardware Probe (rocep1s0f0) ---\n");
  for (uint32_t inl : {256u, 512u, 768u, 956u, 1024u}) {
    LoopLink tmp{};
    bool ok = open_loop_link(tmp, "rocep1s0f0", nullptr, 0, true, inl, false);
    std::printf("  req_inline=%4u -> %s (actual max_inline=%u, td=%s)\n",
                inl, ok ? "OK" : "FAIL", ok ? tmp.max_inline : 0u,
                (ok && tmp.ppd != tmp.pd) ? "LOCKLESS_TD" : "plain_pd");
    close_loop_link(tmp);
  }

  // Allocate cuMemCreate HOST_NUMA region (exact ring.cpp allocator; 2 MiB fits ulimit -l!)
  const size_t reg_bytes = 2ull << 20;
  HostRegion reg = alloc_region(reg_bytes);
  uint8_t* base = (uint8_t*)reg.ptr;

  // Open all 4 NICs (plain PD vs TD) for Part 2 & 3 (no MR needed yet)
  const char* devs[4] = {"rocep1s0f0", "roceP2p1s0f0", "rocep1s0f1", "roceP2p1s0f1"};
  LoopLink plain[4]{}, td[4]{};
  for (int i = 0; i < 4; ++i) {
    if (!open_loop_link(plain[i], devs[i], nullptr, 0, false, 256, false)) {
      std::fprintf(stderr, "Failed to open plain link %s\n", devs[i]);
      return 1;
    }
    if (!open_loop_link(td[i], devs[i], nullptr, 0, true, 256, false)) {
      std::fprintf(stderr, "Failed to open TD link %s\n", devs[i]);
      return 1;
    }
  }

  // Part 2: Idle 4-CQ Polling Cost (exact ring.cpp proxy_loop lines 1207-1210!)
  std::printf("\n--- Part 2: Proxy Spin-Loop Cost (4 CQs per iteration, 2M iterations) ---\n");
  {
    constexpr int N = 2000000;
    ibv_wc wc[16];
    volatile int dummy = 0;
    uint64_t t0 = now_ns();
    for (int i = 0; i < N; ++i) {
      for (int k = 0; k < 4; ++k) dummy += ibv_poll_cq(plain[k].cq, 16, wc);
    }
    uint64_t t1 = now_ns();
    for (int i = 0; i < N; ++i) {
      for (int k = 0; k < 4; ++k) dummy += ibv_poll_cq(td[k].cq, 16, wc);
    }
    uint64_t t2 = now_ns();
    // Guarded poll (inflight_sig == 0 on all 4 CQs + 3 LDAR flag loads matching proxy_loop)
    Flag* f0 = (Flag*)(base + 0);
    Flag* f1 = (Flag*)(base + 64);
    Flag* f2 = (Flag*)(base + 128);
    int inflight[4] = {0, 0, 0, 0};
    uint64_t sink = 0;
    uint64_t t3 = now_ns();
    for (int i = 0; i < N; ++i) {
      sink += __atomic_load_n(&f0->seq, __ATOMIC_ACQUIRE);
      sink += __atomic_load_n(&f1->seq, __ATOMIC_ACQUIRE);
      sink += __atomic_load_n(&f2->seq, __ATOMIC_ACQUIRE);
      for (int k = 0; k < 4; ++k)
        if (inflight[k]) dummy += ibv_poll_cq(td[k].cq, 16, wc);
    }
    uint64_t t4 = now_ns();
    (void)sink;
    std::printf("  [C0 Plain-PD 4x ibv_poll_cq] : %6.1f ns / spin-iter\n", (double)(t1 - t0) / N);
    std::printf("  [C1 Lockless-TD 4x poll_cq ] : %6.1f ns / spin-iter (%.2fx)\n", (double)(t2 - t1) / N, (double)(t1 - t0) / (t2 - t1));
    std::printf("  [C2 Guarded (inflight==0)  ] : %6.1f ns / spin-iter (%.2fx vs C0!)\n", (double)(t4 - t3) / N, (double)(t1 - t0) / (t4 - t3));
  }

  // Part 3: GPU -> CPU Proxy -> GPU Doorbell Ping-Pong (exact ring_dev.cuh)
  std::printf("\n--- Part 3: GB10 GPU -> CPU Proxy -> GPU Doorbell Latency (2000 collectives) ---\n");
  {
    Flag* post_f = (Flag*)(base + 4096);
    Flag* wait_f = (Flag*)(base + 4096 + 64);
    uint64_t* d_ns = nullptr;
    CK(cudaMalloc(&d_ns, sizeof(uint64_t)));
    constexpr int ITERS = 2000;
    for (int mode = 0; mode < 3; ++mode) {
      post_f->seq = 0;
      wait_f->seq = 0;
      std::atomic<bool> stop{false};
      std::thread thr([&] {
        pin_cpu(8);  // X925 core 8
        uint64_t next = 1;
        ibv_wc wc[16];
        while (!stop.load(std::memory_order_relaxed)) {
          if (__atomic_load_n(&post_f->seq, __ATOMIC_ACQUIRE) == next) {
            asm volatile("dmb osh" ::: "memory");
            __atomic_store_n(&wait_f->seq, next, __ATOMIC_RELEASE);
            next++;
          }
          if (mode == 0) {
            for (int k = 0; k < 4; ++k) ibv_poll_cq(plain[k].cq, 16, wc);
          } else if (mode == 1) {
            for (int k = 0; k < 4; ++k) ibv_poll_cq(td[k].cq, 16, wc);
          }
          // mode == 2: inflight_sig == 0 -> no CQ poll!
        }
      });
      k_gpu_doorbell_pp<<<1, 32>>>(post_f, wait_f, ITERS, d_ns);
      CK(cudaDeviceSynchronize());
      stop.store(true);
      thr.join();
      uint64_t ns = 0;
      CK(cudaMemcpy(&ns, d_ns, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      const char* lbl = mode == 0 ? "P0_Baseline(4x plain CQ)" : mode == 1 ? "P1_TD(4x lockless CQ)" : "P2_Guarded(0 idle CQ)";
      std::printf("  %-26s : %.3f us / round-trip (x80 collectives = %.3f ms/step)\n",
                  lbl, (double)ns / (ITERS * 1000.0), (double)ns / (ITERS * 1e6) * 80.0);
    }
    CK(cudaFree(d_ns));
  }

  // Close plain[1..3] and td[2..3] before Part 4/5 so locked mem stays tiny (ulimit -l = 8 MiB)
  for (int i = 1; i < 4; ++i) close_loop_link(plain[i]);
  for (int i = 2; i < 4; ++i) close_loop_link(td[i]);
  // Re-open plain[0], td[0], td[1] with MR + self-loopback
  close_loop_link(plain[0]);
  close_loop_link(td[0]);
  close_loop_link(td[1]);
  if (!open_loop_link(plain[0], devs[0], base, reg_bytes, false, 256, true) ||
      !open_loop_link(td[0], devs[0], base, reg_bytes, true, 768, true) ||
      !open_loop_link(td[1], devs[1], base, reg_bytes, true, 768, true)) {
    std::fprintf(stderr, "Failed to open self-loopback QPs for Part 4/5\n");
    return 1;
  }

  // Part 4: Real ConnectX-7 Self-Loopback RDMA Write (Plain vs TD, Inline vs DMA)
  std::printf("\n--- Part 4: ConnectX-7 Self-Loopback RDMA Write (Plain PD vs Lockless TD, Inline vs DMA) ---\n");
  uint8_t* src = base + (64 << 10);
  uint8_t* mid = base + (704 << 10);
  uint8_t* dst = base + (1344 << 10);
  std::memset(src, 0xAB, 640 << 10);
  for (uint32_t len : {16u, 64u, 256u, 512u, 768u, 1024u, 5120u, 20480u, 81920u}) {
    double p_plain = 0, p_td = 0, p_inl = 0;
    bool can_inl_plain = len <= plain[0].max_inline;
    bool can_inl_td = len <= td[0].max_inline;
    double r_plain = bench_rdma_write_rtt_us(plain[0], src, dst, len, can_inl_plain, 500, p_plain);
    double r_td = bench_rdma_write_rtt_us(td[0], src, dst, len, can_inl_plain, 500, p_td);
    double r_td_inl = (can_inl_td && !can_inl_plain)
                          ? bench_rdma_write_rtt_us(td[0], src, dst, len, true, 500, p_inl)
                          : 0.0;
    std::printf("  len=%6u B | Plain: post=%4.0f ns rtt=%5.2f us | TD: post=%4.0f ns rtt=%5.2f us (%.2fx post)",
                len, p_plain, r_plain, p_td, r_td, p_plain / std::max(1.0, p_td));
    if (r_td_inl > 0.0) std::printf(" | TD+INLINE: post=%4.0f ns rtt=%5.2f us (%.2fx rtt!)", p_inl, r_td_inl, r_td / r_td_inl);
    std::printf("\n");
  }

  // Part 5: 2-Hop Switchless Relay: 1-chunk Store-and-Forward vs 2-chunk & 4-chunk Cut-Through Pipelining
  std::printf("\n--- Part 5: 2-Hop Switchless Relay (D0 -> D1) 1-Chunk Store&Fwd vs 2/4-Chunk Cut-Through ---\n");
  Flag* f_cut = (Flag*)(base + 8192);
  Flag* f_opp = (Flag*)(base + 8192 + 512);
  for (uint32_t a_len : {5120u, 10240u, 20480u, 40960u, 81920u, 163840u, 327680u, 655360u}) {
    std::memset(f_cut, 0, 512);
    std::memset(f_opp, 0, 64);
    double t1 = bench_cut_through_2hop_us(td[0], td[1], src, mid, dst, f_cut, f_opp, a_len, 1, 200);
    std::memset(f_cut, 0, 512);
    std::memset(f_opp, 0, 64);
    double t2 = bench_cut_through_2hop_us(td[0], td[1], src, mid, dst, f_cut, f_opp, a_len, 2, 200);
    std::memset(f_cut, 0, 512);
    std::memset(f_opp, 0, 64);
    double t4 = bench_cut_through_2hop_us(td[0], td[1], src, mid, dst, f_cut, f_opp, a_len, 4, 200);
    std::printf("  A=%7u B (all-exch n=%7u B) | K=1: %6.2f us | K=2: %6.2f us (%5.3fx) | K=4: %6.2f us (%5.3fx)\n",
                a_len, a_len * 2, t1, t2, t1 / t2, t4, t1 / t4);
  }

  for (int i = 0; i < 4; ++i) {
    close_loop_link(plain[i]);
    close_loop_link(td[i]);
  }
  free_region(reg);
  return 0;
}
