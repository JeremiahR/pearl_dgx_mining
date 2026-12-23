#include "pearl_runtime.h"
#include "pearl_proof.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace pearl {

namespace {

#define PEARL_CUDA_CHECK(x)                                                                    \
  do {                                                                                         \
    cudaError_t _e = (x);                                                                      \
    if (_e != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "pearl: CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                   cudaGetErrorString(_e));                                                    \
    }                                                                                          \
  } while (0)

double now_s() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static int b64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

static bool b64_decode(const std::string& in, std::vector<uint8_t>& out) {
  out.clear();
  out.reserve((in.size() * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    int d = b64_val(c);
    if (d < 0) continue;
    val = (val << 6) + uint32_t(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(uint8_t((val >> valb) & 0xFFu));
      valb -= 8;
    }
  }
  return true;
}

static bool dec_to_u256_le(const std::string& dec, uint8_t out32[32]) {
  std::memset(out32, 0, 32);
  bool any = false;
  for (char c : dec) {
    if (c < '0' || c > '9') continue;
    any = true;
    uint32_t carry = uint32_t(c - '0');
    for (int i = 0; i < 32; ++i) {
      uint32_t v = uint32_t(out32[i]) * 10u + carry;
      out32[i] = uint8_t(v & 0xFFu);
      carry = v >> 8;
    }
  }
  return any;
}

static bool json_extract_string(const std::string& js, const std::string& key, std::string& val) {
  std::string pat = "\"" + key + "\"";
  size_t p = js.find(pat);
  if (p == std::string::npos) return false;
  p = js.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  p = js.find('"', p + 1);
  if (p == std::string::npos) return false;
  size_t q = js.find('"', p + 1);
  if (q == std::string::npos) return false;
  val = js.substr(p + 1, q - p - 1);
  return true;
}

static bool json_extract_uint_str(const std::string& js, const std::string& key, std::string& digits) {
  std::string pat = "\"" + key + "\"";
  size_t p = js.find(pat);
  if (p == std::string::npos) return false;
  p = js.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < js.size() && (js[p] == ' ' || js[p] == '\t')) ++p;
  size_t q = p;
  while (q < js.size() && js[q] >= '0' && js[q] <= '9') ++q;
  if (q == p) return false;
  digits = js.substr(p, q - p);
  return true;
}

static bool json_extract_string_array(const std::string& js, const std::string& key, std::vector<std::string>& out) {
  out.clear();
  std::string pat = "\"" + key + "\"";
  size_t p = js.find(pat);
  if (p == std::string::npos) return false;
  p = js.find('[', p + pat.size());
  if (p == std::string::npos) return false;
  size_t end = js.find(']', p + 1);
  if (end == std::string::npos) return false;
  size_t cur = p + 1;
  while (cur < end) {
    size_t s = js.find('"', cur);
    if (s == std::string::npos || s >= end) break;
    size_t e = js.find('"', s + 1);
    if (e == std::string::npos || e >= end) break;
    out.push_back(js.substr(s + 1, e - s - 1));
    cur = e + 1;
  }
  return !out.empty();
}

// ---------------- Dynamic NVML Power & Temp Monitor ----------------

class NvmlMonitor {
 public:
  NvmlMonitor() {
    lib_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!lib_) lib_ = dlopen("libnvidia-ml.so", RTLD_LAZY);
    if (!lib_) return;
    init_fn_ = reinterpret_cast<int (*)()>(dlsym(lib_, "nvmlInit_v2"));
    shutdown_fn_ = reinterpret_cast<int (*)()>(dlsym(lib_, "nvmlShutdown"));
    get_handle_fn_ = reinterpret_cast<int (*)(unsigned int, void**)>(dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
    get_power_fn_ = reinterpret_cast<int (*)(void*, unsigned int*)>(dlsym(lib_, "nvmlDeviceGetPowerUsage"));
    get_temp_fn_ = reinterpret_cast<int (*)(void*, int, unsigned int*)>(dlsym(lib_, "nvmlDeviceGetTemperature"));
    if (init_fn_ && get_handle_fn_ && get_power_fn_ && init_fn_() == 0) {
      if (get_handle_fn_(0, &dev_) == 0) ok_ = true;
    }
  }
  ~NvmlMonitor() {
    if (ok_ && shutdown_fn_) shutdown_fn_();
    if (lib_) dlclose(lib_);
  }
  bool sample(double& watts, double& temp_c) const {
    if (!ok_) return false;
    unsigned int mw = 0, tc = 0;
    if (get_power_fn_(dev_, &mw) == 0) watts = double(mw) * 1e-3;
    if (get_temp_fn_ && get_temp_fn_(dev_, 0, &tc) == 0) temp_c = double(tc);
    return true;
  }

 private:
  void* lib_ = nullptr;
  void* dev_ = nullptr;
  bool ok_ = false;
  int (*init_fn_)() = nullptr;
  int (*shutdown_fn_)() = nullptr;
  int (*get_handle_fn_)(unsigned int, void**) = nullptr;
  int (*get_power_fn_)(void*, unsigned int*) = nullptr;
  int (*get_temp_fn_)(void*, int, unsigned int*) = nullptr;
};

// ---------------- Gateway JSON-RPC Transport (UDS or TCP) ----------------

static int connect_gateway(const std::string& addr, int rcv_timeout_s = 3, int snd_timeout_s = 3) {
  if (addr.rfind("unix://", 0) == 0) {
    std::string path = addr.substr(7);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv_rcv {rcv_timeout_s, 0};
    struct timeval tv_snd {snd_timeout_s, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_rcv, sizeof(tv_rcv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv_snd, sizeof(tv_snd));
    sockaddr_un su{};
    su.sun_family = AF_UNIX;
    std::strncpy(su.sun_path, path.c_str(), sizeof(su.sun_path) - 1);
    if (connect(fd, reinterpret_cast<sockaddr*>(&su), sizeof(su)) != 0) {
      close(fd);
      return -1;
    }
    return fd;
  }
  std::string hp = (addr.rfind("tcp://", 0) == 0) ? addr.substr(6) : addr;
  size_t colon = hp.rfind(':');
  if (colon == std::string::npos) return -1;
  std::string host = hp.substr(0, colon);
  std::string port = hp.substr(colon + 1);
  addrinfo hints{}, *res = nullptr;
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) return -1;
  int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
  if (fd >= 0) {
    struct timeval tv_rcv {rcv_timeout_s, 0};
    struct timeval tv_snd {snd_timeout_s, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv_rcv, sizeof(tv_rcv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv_snd, sizeof(tv_snd));
    if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
      close(fd);
      fd = -1;
    }
  }
  freeaddrinfo(res);
  return fd;
}

static bool send_all(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, data + off, len - off, MSG_NOSIGNAL);
    if (n <= 0) return false;
    off += size_t(n);
  }
  return true;
}

static bool recv_line(int fd, std::string& line) {
  line.clear();
  char buf[4096];
  while (true) {
    ssize_t n = recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) return !line.empty();
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[i] == '\n') return true;
      line.push_back(buf[i]);
    }
    if (line.size() > 8 * 1024 * 1024) return false;
  }
}

struct GatewayJob {
  bool valid = false;
  uint32_t cert_version = 0;
  uint8_t header76[76] = {};
  uint8_t target32_le[32] = {};
  uint32_t share_nbits = 0;
  std::string target_dec;
  std::string header_b64;
  std::vector<std::string> ancestor_b64s;
  uint8_t ancestors[4][108] = {};
  uint32_t num_ancestors = 0;
  uint64_t job_seq = 0;
  double rx_s = 0.0;
};

struct PendingHit {
  GatewayJob job;
  bool is_v3 = false;
  bool is_idle = true;
  bool from_infer_gw = false;
  std::string submit_gateway_addr;

  // V4 fields
  uint32_t ancestor_index = 0;
  HitRecord hit{};
  std::vector<int8_t> a_codes;
  std::vector<uint16_t> a_scales;
  const std::vector<int8_t>* b_codes_ref = nullptr;
  const std::vector<uint16_t>* b_scales_ref = nullptr;
  std::vector<int8_t> b_codes_copy;
  std::vector<uint16_t> b_scales_copy;

  // V3 fields
  uint32_t v3_m = 0, v3_n = 0, v3_k = 0;
  V3HitRecord v3_hit{};
};

struct InferLayer {
  int layer_id = -1;
  int n = 0;
  int k = 0;
  // Non-owning pointers to Mia's permanently resident L1 FP8 weights & ue8m0 scales.
  // Eliminating permanent d_b_codes/d_b_scales cuts per-layer Pearl VRAM by 55% (re-derived on prep_st only on rotation/hit!).
  const uint8_t* src_l1_fp8 = nullptr;
  const uint8_t* src_ue8m0 = nullptr;
  // Optional second vertically-concatenated L1 FP8 matrix (rows [n_split, n)) for zero-VRAM [w1; w3] / [wq_a; wkv] fusion!
  const uint8_t* src_l1_fp8_2 = nullptr;
  const uint8_t* src_ue8m0_2 = nullptr;
  int n_split = 0;
  // Optional 4-way split stride (e.g. 8192 for contiguous 4x-stacked TOA wq_b 32768x1280 cat4 InferLayer).
  int split_stride = 0;
  std::string name;

  std::atomic<bool> b_ready{false};
  uint8_t prepared_ancestor[108] = {};
  uint32_t key_b[8] = {};
  uint32_t hb[8] = {};
  uint32_t seed_b[8] = {};
  uint32_t nk_b[8] = {};
  uint32_t* d_hb = nullptr;
  uint32_t* d_seed_b = nullptr;
  uint32_t* d_nk_b = nullptr;
  uint8_t* d_f_a = nullptr;
  uint8_t* d_f_b = nullptr;
  uint8_t* d_f_b_t = nullptr;  // [K/64][32][64] tiled-transposed f_b for zero-gather TC_PEEL_A!
  uint8_t* d_b_prime = nullptr;
  __nv_bfloat16* d_b_peel = nullptr;
  float* d_inv_alpha_b = nullptr;
  // Lock-free hot-path ancestor cache: packs (snap_seq << 4) | (anc_idx & 0xF), where 0xF = miss.
  // Invalidated to 0 when b_ready drops during background ancestor rotation.
  std::atomic<uint64_t> cached_anc_pack{0};
};

}  // namespace

RuntimeConfig config_from_env(int rank) {
  RuntimeConfig c;
  c.rank = rank;
  if (const char* v = std::getenv("PEARL_ENABLE")) c.enabled = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_NETWORK")) c.network = v;
  if (const char* v = std::getenv("PEARL_POOL_NAME")) c.pool_name = v;
  if (const char* v = std::getenv("PEARL_MINING_ADDRESS")) c.wallet_addr = v;
  if (const char* v = std::getenv("PEARL_GATEWAY_ADDR")) {
    c.gateway_addr = v;
  } else {
    c.gateway_addr = (c.network == "mainnet") ? "unix:///tmp/pearlgw-mainnet.sock"
                                              : "unix:///tmp/pearlgw-testnet.sock";
  }
  if (const char* v = std::getenv("PEARL_INFER_GATEWAY_ADDR")) {
    c.infer_gateway_addr = v;
  }
  if (const char* v = std::getenv("PEARL_INFER_NETWORK")) {
    c.infer_network = v;
  }
  if (const char* v = std::getenv("PEARL_STATS_DIR")) {
    c.stats_dir = v;
  } else if (const char* home = std::getenv("HOME")) {
    c.stats_dir = std::string(home) + "/dsgb10/service/run";
  }
  if (const char* v = std::getenv("PEARL_MAX_POWER_W")) {
    c.max_power_w = std::clamp(std::atof(v), 20.0, 250.0);
  }
  if (const char* v = std::getenv("PEARL_IDLE_POWER_PCT")) {
    c.idle_power_pct = std::clamp(std::atof(v), 0.0, 100.0);
    c.idle_watts = (c.idle_power_pct >= 99.5) ? -1.0 : (c.idle_power_pct <= 0.0 ? 0.0 : c.max_power_w * c.idle_power_pct / 100.0);
  } else if (const char* v = std::getenv("PEARL_IDLE_WATTS")) {
    if (std::strcmp(v, "max") == 0 || std::strcmp(v, "MAX") == 0) {
      c.idle_watts = -1.0;
      c.idle_power_pct = 100.0;
    } else {
      c.idle_watts = std::max(0.0, std::atof(v));
      c.idle_power_pct = std::clamp(100.0 * c.idle_watts / c.max_power_w, 0.0, 100.0);
    }
  } else {
    c.idle_power_pct = 20.0;
    c.idle_watts = c.max_power_w * 0.20;
  }
  if (const char* v = std::getenv("PEARL_MAX_TEMP_C")) c.max_temp_c = std::atof(v);
  if (const char* v = std::getenv("PEARL_IDLE_RESUME_MS")) c.idle_resume_ms = std::max(0.0, std::atof(v));
  if (const char* v = std::getenv("PEARL_STALE_JOB_TIMEOUT_S")) c.stale_job_timeout_s = std::max(30.0, std::atof(v));
  if (const char* v = std::getenv("PEARL_IDLE_M")) c.idle_m = std::atoi(v);
  if (const char* v = std::getenv("PEARL_IDLE_N")) c.idle_n = std::atoi(v);
  if (const char* v = std::getenv("PEARL_IDLE_K")) c.idle_k = std::atoi(v);
  if (const char* v = std::getenv("PEARL_INFER_MINE")) c.infer_mine = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_INFER_MIN_M")) c.infer_min_m = std::atoi(v);
  if (const char* v = std::getenv("PEARL_INFER_LAYER_STRIDE")) c.infer_layer_stride = std::max(1, std::atoi(v));
  if (const char* v = std::getenv("PEARL_INFER_WKV")) c.infer_wkv = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_INFER_WQB")) c.infer_wqb = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_INFER_TOA_WQB")) c.infer_toa_wqb = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_INFER_WOB")) c.infer_wob = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_INFER_SHARED")) c.infer_shared = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_FUSE_WQ_WKV")) c.fuse_wq_wkv = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_FUSE_TOA_WQB")) c.fuse_toa_wqb = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_DECODE_MINE")) c.infer_decode = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_DECODE_LAYER_STRIDE")) c.infer_decode_stride = std::max(1, std::atoi(v));
  if (const char* v = std::getenv("PEARL_DECODE_MAX_M")) c.infer_decode_max_m = std::max(4, std::atoi(v));
  if (const char* v = std::getenv("PEARL_REGISTER_LATE_LAYERS")) c.register_late_layers = (std::atoi(v) != 0);
  if (const char* v = std::getenv("PEARL_INFER_OVERLAP")) c.infer_overlap = std::clamp(std::atoi(v), 0, 2);
  if (const char* v = std::getenv("PEARL_INFER_PREP_HIPRIO")) c.infer_prep_hiprio = (std::atoi(v) != 0);
  return c;
}

struct PearlRuntime::Impl {
  RuntimeConfig cfg;
  NvmlMonitor nvml;
  std::atomic<bool> stop_flag{false};
  std::atomic<double> idle_watts_cap{20.0};
  std::atomic<double> idle_power_pct{20.0};
  std::atomic<bool> infer_mine_enabled{true};
  double last_ctl_poll_s = 0.0;

  mutable std::mutex job_mu;
  GatewayJob cur_job;
  bool gw_connected = false;
  GatewayJob infer_job;
  bool infer_gw_connected = false;

  std::thread poll_thr;
  std::thread submit_thr;

  std::mutex hit_mu;
  std::condition_variable hit_cv;
  std::deque<PendingHit> hit_q;

  std::atomic<uint64_t> idle_iters{0};
  std::atomic<uint64_t> infer_calls{0};
  std::atomic<double> idle_tflops_done{0.0};
  std::atomic<double> infer_tflops_done{0.0};
  std::atomic<double> recent_tflops_s{0.0};
  std::atomic<uint64_t> hits_found{0};
  std::atomic<uint64_t> proofs_submitted{0};
  std::atomic<uint64_t> proofs_accepted{0};
  std::atomic<uint64_t> proofs_rejected{0};
  std::atomic<uint64_t> infer_proofs_submitted{0};
  std::atomic<uint64_t> infer_proofs_accepted{0};
  std::atomic<uint64_t> infer_proofs_rejected{0};
  std::atomic<double> gpu_power_w{0.0};
  std::atomic<double> gpu_temp_c{0.0};
  std::atomic<double> idle_duty{0.0};
  std::atomic<bool> thermal_throttled{false};

  // Power controller state (PI + EMA filter)
  double duty_ema = 0.18;
  double pw_ema = 10.0;
  double last_power_sample_s = 0.0;
  double last_rate_window_s = 0.0;
  double last_rate_tflops = 0.0;
  double last_stats_write_s = 0.0;
  double last_work_s = 0.0;
  std::atomic<double> last_idle_work_s{0.0};
  double work_ms_accum = 0.0;

  // Shared / V4 Idle GPU state
  bool idle_alloc = false;
  uint8_t idle_pinned_ancestor[108] = {};
  bool idle_b_ready = false;
  uint8_t idle_last_header[76] = {};
  bool idle_a_scales_ready = false;
  uint64_t idle_nonce = 1;
  uint32_t idle_key_b[8] = {}, idle_hb[8] = {}, idle_seed_b[8] = {}, idle_nk_b[8] = {};
  std::vector<int8_t> h_idle_b_codes;
  std::vector<uint16_t> h_idle_b_scales;

  // V3 Idle state (reuses d_ia_codes, d_ib_codes, d_ia_prime as a_noised, d_ib_prime as b_noised, d_iscr!)
  bool v3_b_ready = false;
  uint8_t v3_last_header[76] = {};
  uint8_t v3_last_target[32] = {};
  uint8_t v3_job_key[32] = {};
  uint8_t v3_b_seed[32] = {};
  uint8_t v3_bound_h[32] = {};
  std::vector<int8_t> h_v3_b_codes;
  uint16_t* d_v3_perm = nullptr;
  uint32_t* d_v3_job_key = nullptr;
  uint32_t* d_v3_b_seed = nullptr;
  uint32_t* d_v3_a_seed[2] = {};
  uint32_t* d_v3_bound = nullptr;
  V3HitRecord* d_v3_hit[2] = {};
  V3HitRecord* h_v3_hit[2] = {};

  // Ping-pong 2-stream idle pipeline (idle_prep_st overlaps A-prep with GEMM on st!)
  cudaStream_t idle_prep_st = nullptr;
  cudaEvent_t ev_a_ready[2] = {};
  cudaEvent_t ev_gemm_done[2] = {};

  int8_t *d_ia_codes[2] = {}, *d_ia_snap = nullptr, *d_ib_codes = nullptr;
  uint16_t *d_ia_scales = nullptr, *d_ib_scales = nullptr;
  float *d_ia_ssq[2] = {}, *d_ia_amax[2] = {}, *d_ib_ssq = nullptr, *d_ib_amax = nullptr;
  uint8_t *d_ia_prime[2] = {}, *d_ib_prime = nullptr, *d_ifa = nullptr, *d_ifb = nullptr;
  uint32_t *d_ika = nullptr, *d_ikb = nullptr, *d_isb = nullptr, *d_inkb = nullptr, *d_ihb = nullptr, *d_ibnd = nullptr;
  uint32_t *d_irac[2] = {}, *d_iras = nullptr, *d_irbc = nullptr, *d_irbs = nullptr, *d_iscr = nullptr;
  DeviceAKeys* d_iak[2] = {};
  HitRecord* h_ihit = nullptr;

  // Inference workspace (V4 FP8 — 100% pre-allocated at startup, zero-sync/zero-alloc/zero-lock hot path!)
  static constexpr size_t kMaxInferLayers = 512;
  std::mutex layers_mu;
  std::unique_ptr<InferLayer> layers[kMaxInferLayers];
  std::atomic<size_t> layers_count{0};
  std::atomic<int> infer_in_flight{0};
  std::atomic<double> last_infer_call_s{0.0};
  // Syscall-free hot-path activity counter observed lazily by poll_loop() & run_idle_slice().
  std::atomic<uint64_t> infer_activity_gen{0};
  std::atomic<uint64_t> last_observed_infer_gen{0};
  bool infer_prep_logged = false;

  // Lock-free 4-slot RCU snapshot of the active V4 inference job (POD, zero heap allocs, pre-uploaded device keys!).
  // Published exclusively by poll_loop() after cudaStreamSynchronize(prep_st) so the hot path is wait-free (~5 ns).
  static constexpr int kSnapSlots = 4;
  struct ActiveInferJob {
    bool valid = false;
    bool using_infer_gw = false;
    uint64_t seq = 0;  // strictly monotonic (> 0 when valid)
    uint8_t header76[76] = {};
    uint8_t target32_le[32] = {};
    uint8_t ancestors[4][108] = {};
    uint32_t num_ancestors = 0;
    uint32_t* d_ka = nullptr;
    uint32_t* d_bnd_1280 = nullptr;
    uint32_t* d_bnd_2048 = nullptr;
    uint32_t* d_bnd_5120 = nullptr;
  };
  ActiveInferJob infer_snaps[kSnapSlots];
  std::atomic<int> active_infer_idx{-1};
  uint64_t next_active_infer_seq = 1;
  std::atomic<bool> prep_ws_ready{false};

  // Dedicated non-blocking background stream & shared scratch for InferLayer B-prep and hit snapshotting
  cudaStream_t prep_st = nullptr;
  mutable std::mutex prep_st_mu;
  std::atomic<bool> prep_busy{false};
  mutable std::mutex prep_busy_mu;
  mutable std::condition_variable prep_busy_cv;
  size_t prep_max_n = 0;
  size_t prep_max_nk = 0;
  int8_t* d_p_bcodes = nullptr;
  uint16_t* d_p_bscales = nullptr;
  float *d_p_bssq = nullptr, *d_p_bamax = nullptr;
  uint32_t *d_p_kb = nullptr, *d_p_rac = nullptr, *d_p_ras = nullptr, *d_p_scr = nullptr;

  // Fixed-address device buffers for CUDA-graph-safe decode mining (updated asynchronously on prep_st)
  uint32_t *d_dec_ka = nullptr, *d_dec_bnd_1280 = nullptr, *d_dec_bnd_2048 = nullptr, *d_dec_bnd_5120 = nullptr;
  DecodeStats* h_dec_stats = nullptr;
  DecodeStats* d_dec_stats = nullptr;
  std::atomic<bool> dec_job_ready{false};
  uint8_t dec_synced_hdr[76] = {};
  uint8_t dec_synced_tgt[32] = {};

  // 2-stream ping-pong inference A-prep pipeline:
  //   - infer_prep_st is ALWAYS normal-priority (2-st(norm), never preempts GEMM warps on wo_b 3x/4x sum4!)
  //   - infer_prep_hi_st is optionally created only when user forces PEARL_INFER_PREP_HIPRIO=1
  cudaStream_t infer_prep_st = nullptr;
  cudaStream_t infer_prep_hi_st = nullptr;
  cudaEvent_t ev_inf_a_base = nullptr;
  cudaEvent_t ev_inf_a_ready[2] = {};
  cudaEvent_t ev_inf_gemm_done[2] = {};

  size_t inf_max_m = 0;
  size_t inf_max_mk = 0;
  int8_t *d_fa_codes[2] = {}, *d_fa_snap = nullptr;
  uint16_t *d_fa_scales[2] = {}, *d_fa_scales_snap = nullptr;
  float *d_fa_ssq[2] = {}, *d_fa_amax[2] = {}, *d_fa_inva[2] = {};
  uint8_t *d_fa_prime[2] = {};
  __nv_bfloat16* d_fa_peel[2] = {};
  uint32_t *d_fbnd = nullptr;
  uint8_t* h_fbnd_pinned = nullptr;
  uint32_t *d_frac[2] = {}, *d_fras[2] = {}, *d_fscr[2] = {};
  DeviceAKeys* d_fak[2] = {};
  HitRecord* h_fhit = nullptr;
  uint64_t infer_nonce = 1;

  // Snapshot of active inference job for async hit draining in poll_loop() (updated solely by poll_loop!)
  std::mutex inf_snap_mu;
  GatewayJob inf_snap_job;
  bool inf_snap_using_gw = false;
  uint64_t inf_snap_seq = 0;

  // Fallback bound cache for rare non-standard K (not in {1280, 2048, 5120}) & shared-A reuse cache
  uint64_t inf_fallback_bnd_seq = 0;
  int inf_fallback_bnd_k = 0;
  const void* inf_prev_x = nullptr;
  int inf_prev_m = 0;
  int inf_prev_k = 0;
  uint64_t inf_prev_seq = 0;

  explicit Impl(const RuntimeConfig& c) : cfg(c) {
    set_power_pct(c.idle_power_pct);
    infer_mine_enabled.store(c.infer_mine, std::memory_order_relaxed);
    idle_nonce = 1ull + uint64_t(c.rank) * 0x100000000ull + uint64_t(std::chrono::steady_clock::now().time_since_epoch().count() & 0xFFFFFFull);
  }

  ~Impl() {
    stop();
    free_gpu();
  }

  void set_power_pct(double pct) {
    pct = std::clamp(pct, 0.0, 100.0);
    double prev = idle_power_pct.exchange(pct, std::memory_order_relaxed);
    double w = (pct >= 99.5) ? -1.0 : (pct <= 0.0 ? 0.0 : cfg.max_power_w * pct / 100.0);
    idle_watts_cap.store(w, std::memory_order_relaxed);
    if (std::fabs(pct - prev) > 0.5) {
      if (w < 0.0) duty_ema = 1.0;
      else if (w == 0.0) duty_ema = 0.0;
      else duty_ema = std::clamp((w - 8.0) / std::max(20.0, cfg.max_power_w - 10.0), 0.015, 1.0);
    }
  }

  void set_watts(double watts) {
    if (watts < 0.0) {
      set_power_pct(100.0);
    } else if (watts == 0.0) {
      set_power_pct(0.0);
    } else {
      set_power_pct(std::clamp(100.0 * watts / cfg.max_power_w, 0.0, 100.0));
    }
  }

  bool set_infer_mine_enabled(bool enabled) {
    bool prev = infer_mine_enabled.exchange(enabled, std::memory_order_acq_rel);
    if (h_dec_stats) {
      __atomic_store_n(&h_dec_stats->mine_disabled, enabled ? 0u : 1u, __ATOMIC_RELEASE);
    }
    if (prev != enabled) {
      std::printf("pearl[rank %d]: live inference mining toggled %s (layers=%zu)\n",
                  cfg.rank, enabled ? "ON" : "OFF",
                  layers_count.load(std::memory_order_relaxed));
      return true;
    }
    return false;
  }

  void poll_infer_mine_ctl(double tnow) {
    if (cfg.stats_dir.empty() || (tnow - last_ctl_poll_s) < 0.5) return;
    last_ctl_poll_s = tnow;
    const std::string p = cfg.stats_dir + "/pearl_infer_mine";
    if (FILE* f = std::fopen(p.c_str(), "r")) {
      char buf[32] = {};
      if (std::fgets(buf, sizeof(buf), f)) {
        const char* s = buf;
        while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
        if (*s != '\0') {
          bool on = !(s[0] == '0' || s[0] == 'f' || s[0] == 'F' ||
                      std::strncmp(s, "off", 3) == 0 || std::strncmp(s, "OFF", 3) == 0);
          if (set_infer_mine_enabled(on)) {
            last_stats_write_s = tnow;
            write_stats_json();
          }
        }
      }
      std::fclose(f);
    }
  }

  void free_gpu() {
    auto freep = [](auto*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    for (int s = 0; s < 2; ++s) {
      freep(d_ia_codes[s]); freep(d_ia_ssq[s]); freep(d_ia_amax[s]);
      freep(d_ia_prime[s]); freep(d_irac[s]); freep(d_iak[s]);
      freep(d_v3_a_seed[s]); freep(d_v3_hit[s]);
      if (h_v3_hit[s]) { cudaFreeHost(h_v3_hit[s]); h_v3_hit[s] = nullptr; }
      if (ev_a_ready[s]) { cudaEventDestroy(ev_a_ready[s]); ev_a_ready[s] = nullptr; }
      if (ev_gemm_done[s]) { cudaEventDestroy(ev_gemm_done[s]); ev_gemm_done[s] = nullptr; }
    }
    if (idle_prep_st) { cudaStreamDestroy(idle_prep_st); idle_prep_st = nullptr; }
    freep(d_ia_snap); freep(d_ib_codes);
    freep(d_ia_scales); freep(d_ib_scales);
    freep(d_ib_ssq); freep(d_ib_amax);
    freep(d_ib_prime); freep(d_ifa); freep(d_ifb);
    freep(d_ika); freep(d_ikb); freep(d_isb); freep(d_inkb); freep(d_ihb); freep(d_ibnd);
    freep(d_iras); freep(d_irbc); freep(d_irbs); freep(d_iscr);
    freep(d_v3_perm); freep(d_v3_job_key); freep(d_v3_b_seed);
    freep(d_v3_bound);
    if (h_ihit) { cudaFreeHost(h_ihit); h_ihit = nullptr; }

    size_t n_layers = layers_count.load(std::memory_order_acquire);
    for (size_t i = 0; i < n_layers; ++i) {
      if (auto& L = layers[i]) {
        freep(L->d_hb); freep(L->d_seed_b); freep(L->d_nk_b);
        freep(L->d_f_a); freep(L->d_f_b); freep(L->d_f_b_t); freep(L->d_b_prime); freep(L->d_b_peel); freep(L->d_inv_alpha_b);
        L.reset();
      }
    }
    layers_count.store(0, std::memory_order_release);
    active_infer_idx.store(-1, std::memory_order_release);
    prep_ws_ready.store(false, std::memory_order_release);
    if (prep_st) { cudaStreamDestroy(prep_st); prep_st = nullptr; }
    freep(d_p_bcodes); freep(d_p_bscales); freep(d_p_bssq); freep(d_p_bamax);
    freep(d_p_kb); freep(d_p_rac); freep(d_p_ras); freep(d_p_scr);
    freep(d_dec_ka); freep(d_dec_bnd_1280); freep(d_dec_bnd_2048); freep(d_dec_bnd_5120);
    for (int i = 0; i < kSnapSlots; ++i) {
      infer_snaps[i].valid = false;
      freep(infer_snaps[i].d_ka);
      freep(infer_snaps[i].d_bnd_1280);
      freep(infer_snaps[i].d_bnd_2048);
      freep(infer_snaps[i].d_bnd_5120);
    }
    if (h_dec_stats) { cudaFreeHost(h_dec_stats); h_dec_stats = nullptr; d_dec_stats = nullptr; }
    dec_job_ready.store(false, std::memory_order_relaxed);
    prep_max_n = 0;
    prep_max_nk = 0;
    if (infer_prep_st) { cudaStreamDestroy(infer_prep_st); infer_prep_st = nullptr; }
    if (infer_prep_hi_st) { cudaStreamDestroy(infer_prep_hi_st); infer_prep_hi_st = nullptr; }
    if (ev_inf_a_base) { cudaEventDestroy(ev_inf_a_base); ev_inf_a_base = nullptr; }
    for (int s = 0; s < 2; ++s) {
      if (ev_inf_a_ready[s]) { cudaEventDestroy(ev_inf_a_ready[s]); ev_inf_a_ready[s] = nullptr; }
      if (ev_inf_gemm_done[s]) { cudaEventDestroy(ev_inf_gemm_done[s]); ev_inf_gemm_done[s] = nullptr; }
      freep(d_fa_codes[s]); freep(d_fa_scales[s]);
      freep(d_fa_ssq[s]); freep(d_fa_amax[s]); freep(d_fa_inva[s]);
      freep(d_fa_prime[s]); freep(d_fa_peel[s]);
      freep(d_frac[s]); freep(d_fras[s]); freep(d_fscr[s]); freep(d_fak[s]);
    }
    freep(d_fa_snap); freep(d_fa_scales_snap); freep(d_fbnd);
    if (h_fbnd_pinned) { cudaFreeHost(h_fbnd_pinned); h_fbnd_pinned = nullptr; }
    if (h_fhit) { cudaFreeHost(h_fhit); h_fhit = nullptr; }
    inf_max_m = 0;
    inf_max_mk = 0;
    idle_alloc = false;
  }

  void write_stats_json() const {
    if (cfg.stats_dir.empty()) return;
    MiningStats st = stats();
    double tnow = now_s();
    // Decay displayed idle rate cleanly to 0 if no idle mining slice ran in the last 3s
    // (e.g. while paused for LLM inference, so stale pre-inference tmac_s is never reported).
    double last_idle = last_idle_work_s.load(std::memory_order_relaxed);
    double rate_tf = (last_idle <= 0.0 || (tnow - last_idle) > 3.0) ? 0.0 : st.recent_tflops_s;
    double rate_tm = rate_tf * 0.5;
    long long unix_ts = (long long)std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    auto write_one = [&](const std::string& path) {
      std::string tmp = path + ".tmp";
      if (FILE* f = std::fopen(tmp.c_str(), "w")) {
        std::fprintf(
            f,
            "{\"rank\":%d,\"ts\":%lld,\"gateway_connected\":%s,\"cert_version\":%u,"
            "\"protocol\":\"%s\",\"network\":\"%s\",\"pool\":\"%s\",\"wallet\":\"%s\","
            "\"tmac_s\":%.3f,\"tflops_s\":%.3f,\"cluster_est_tmac_s\":%.3f,\"cluster_est_tflops_s\":%.3f,"
            "\"total_tflops\":%.3f,\"idle_tflops\":%.3f,\"infer_tflops\":%.3f,"
            "\"prefill_tflops\":%.3f,\"decode_tflops\":%.3f,"
            "\"idle_iters\":%llu,\"infer_calls\":%llu,\"decode_calls\":%llu,"
            "\"gpu_power_w\":%.2f,\"gpu_temp_c\":%.1f,\"max_power_w\":%.1f,"
            "\"idle_power_pct\":%.1f,\"idle_watts_cap\":%.2f,\"idle_duty\":%.4f,"
            "\"thermal_throttled\":%s,\"job_age_s\":%.1f,"
            "\"hits_found\":%llu,\"proofs_submitted\":%llu,\"proofs_accepted\":%llu,\"proofs_rejected\":%llu,"
            "\"infer_mine_enabled\":%s,\"infer_layers_registered\":%u,"
            "\"infer_gateway_connected\":%s,\"infer_network\":\"%s\",\"infer_cert_version\":%u,"
            "\"infer_proofs_submitted\":%llu,\"infer_proofs_accepted\":%llu,\"infer_proofs_rejected\":%llu}\n",
            cfg.rank, unix_ts, st.gateway_connected ? "true" : "false", st.cert_version,
            st.cert_version == 4 ? "v4-fp8" : (st.cert_version == 3 ? "v3-int7" : "idle"),
            cfg.network.c_str(), cfg.pool_name.c_str(), cfg.wallet_addr.c_str(),
            rate_tm, rate_tf, rate_tm * 4.0, rate_tf * 4.0,
            st.total_tflops_done, st.idle_tflops_done, st.infer_tflops_done,
            st.prefill_tflops_done, st.decode_tflops_done,
            (unsigned long long)st.idle_iters, (unsigned long long)st.infer_calls,
            (unsigned long long)st.decode_calls,
            st.gpu_power_w, st.gpu_temp_c, st.max_power_w,
            st.idle_power_pct, st.idle_watts_cap, st.idle_duty,
            st.thermal_throttled ? "true" : "false", st.job_age_s,
            (unsigned long long)st.hits_found, (unsigned long long)st.proofs_submitted,
            (unsigned long long)st.proofs_accepted, (unsigned long long)st.proofs_rejected,
            st.infer_mine_enabled ? "true" : "false", st.infer_layers_registered,
            st.infer_gateway_connected ? "true" : "false", st.infer_network.c_str(), st.infer_cert_version,
            (unsigned long long)st.infer_proofs_submitted, (unsigned long long)st.infer_proofs_accepted,
            (unsigned long long)st.infer_proofs_rejected);
        std::fclose(f);
        std::rename(tmp.c_str(), path.c_str());
      }
    };
    mkdir(cfg.stats_dir.c_str(), 0755);
    write_one(cfg.stats_dir + "/pearl_stats_rank" + std::to_string(cfg.rank) + ".json");
    if (cfg.rank == 0) write_one(cfg.stats_dir + "/pearl_stats.json");
  }

  bool start() {
    if (!cfg.enabled) return false;
    stop_flag.store(false);
    last_rate_window_s = now_s();
    poll_thr = std::thread([this] { poll_loop(); });
    submit_thr = std::thread([this] { submit_loop(); });
    std::printf("pearl[rank %d]: started (net=%s gateway=%s infer_gw=%s[%s] idle_pct=%.0f%% [%.1fW/%.0fW] infer=%d min_m=%d fuse_qkv=%d fuse_wqb=%d ov=%d hiprio=%d shape=%dx%dx%d)\n",
                cfg.rank, cfg.network.c_str(), cfg.gateway_addr.c_str(),
                cfg.infer_gateway_addr.empty() ? "same" : cfg.infer_gateway_addr.c_str(),
                cfg.infer_network.c_str(),
                cfg.idle_power_pct, cfg.idle_watts, cfg.max_power_w,
                cfg.infer_mine ? 1 : 0, cfg.infer_min_m,
                cfg.fuse_wq_wkv ? 1 : 0, cfg.fuse_toa_wqb ? 1 : 0, cfg.infer_overlap, cfg.infer_prep_hiprio ? 1 : 0,
                cfg.idle_m, cfg.idle_n, cfg.idle_k);
    return true;
  }

  void stop() {
    stop_flag.store(true);
    hit_cv.notify_all();
    if (poll_thr.joinable()) poll_thr.join();
    if (submit_thr.joinable()) submit_thr.join();
  }

  void poll_one_gateway(int& fd, const std::string& addr, uint64_t& req_id,
                        GatewayJob& dst_job, bool& dst_conn) {
    if (addr.empty()) return;
    if (fd < 0) {
      fd = connect_gateway(addr, 3, 3);
      if (fd < 0) {
        std::lock_guard<std::mutex> lk(job_mu);
        dst_conn = false;
        dst_job.valid = false;
        return;
      }
    }
    std::string req = "{\"jsonrpc\":\"2.0\",\"method\":\"getMiningInfo\",\"params\":{},\"id\":" +
                      std::to_string(req_id++) + "}\n";
    std::string resp;
    if (!send_all(fd, req.data(), req.size()) || !recv_line(fd, resp)) {
      close(fd);
      fd = -1;
      std::lock_guard<std::mutex> lk(job_mu);
      dst_conn = false;
      return;
    }

    std::string hdr_b64, tgt_dec, cv_str;
    std::vector<std::string> anc_b64s;
    bool parsed = json_extract_string(resp, "incomplete_header_bytes", hdr_b64) &&
                  json_extract_uint_str(resp, "target", tgt_dec) &&
                  json_extract_uint_str(resp, "cert_version", cv_str);
    if (parsed) {
      json_extract_string_array(resp, "ancestor_headers", anc_b64s);
      std::vector<uint8_t> hbytes;
      b64_decode(hdr_b64, hbytes);
      uint8_t tgt32[32];
      if (hbytes.size() == 76 && dec_to_u256_le(tgt_dec, tgt32)) {
        GatewayJob nj;
        nj.valid = true;
        nj.cert_version = (uint32_t)std::strtoul(cv_str.c_str(), nullptr, 10);
        std::memcpy(nj.header76, hbytes.data(), 76);
        std::memcpy(nj.target32_le, tgt32, 32);
        nj.share_nbits = pearl_target_to_nbits(tgt32);
        nj.target_dec = tgt_dec;
        nj.header_b64 = hdr_b64;
        nj.ancestor_b64s = anc_b64s;
        nj.num_ancestors = (uint32_t)std::min<size_t>(anc_b64s.size(), 4);
        for (uint32_t i = 0; i < nj.num_ancestors; ++i) {
          std::vector<uint8_t> ab;
          b64_decode(anc_b64s[i], ab);
          if (ab.size() == 108) std::memcpy(nj.ancestors[i], ab.data(), 108);
        }
        std::lock_guard<std::mutex> lk(job_mu);
        dst_conn = true;
        bool changed = !dst_job.valid || dst_job.cert_version != nj.cert_version ||
                       std::memcmp(dst_job.header76, nj.header76, 76) != 0 ||
                       std::memcmp(dst_job.target32_le, nj.target32_le, 32) != 0;
        nj.job_seq = changed ? (dst_job.job_seq + 1) : dst_job.job_seq;
        nj.rx_s = changed ? now_s() : (dst_job.rx_s > 0.0 ? dst_job.rx_s : now_s());
        dst_job = std::move(nj);
      }
    } else {
      std::lock_guard<std::mutex> lk(job_mu);
      dst_conn = true;
      dst_job.valid = false;
    }
  }

  void sync_infer_activity_ts(double tnow) {
    uint64_t g = infer_activity_gen.load(std::memory_order_acquire);
    uint64_t prev = last_observed_infer_gen.load(std::memory_order_relaxed);
    if (g != prev && last_observed_infer_gen.compare_exchange_strong(prev, g, std::memory_order_acq_rel)) {
      last_infer_call_s.store(tnow, std::memory_order_release);
    }
  }

  void poll_loop() {
    cudaSetDevice(0);
    int fd = -1;
    int infer_fd = -1;
    uint64_t req_id = 1;
    double last_infer_poll_s = 0.0;
    while (!stop_flag.load()) {
      double pw = 0.0, tc = 0.0;
      if (nvml.sample(pw, tc)) {
        gpu_power_w.store(pw, std::memory_order_relaxed);
        gpu_temp_c.store(tc, std::memory_order_relaxed);
      }
      double tnow = now_s();
      sync_infer_activity_ts(tnow);
      poll_infer_mine_ctl(tnow);
      if (tnow - last_stats_write_s >= 2.0) {
        last_stats_write_s = tnow;
        write_stats_json();
      }

      const bool infer_on = infer_mine_enabled.load(std::memory_order_acquire);
      if (cfg.infer_mine && infer_on) {
        drain_infer_hit_bg();
      }
      poll_one_gateway(fd, cfg.gateway_addr, req_id, cur_job, gw_connected);
      if (cfg.infer_mine && !cfg.infer_gateway_addr.empty() &&
          cfg.infer_gateway_addr != cfg.gateway_addr &&
          (infer_fd >= 0 || tnow - last_infer_poll_s >= 2.0)) {
        last_infer_poll_s = tnow;
        poll_one_gateway(infer_fd, cfg.infer_gateway_addr, req_id, infer_job, infer_gw_connected);
      }

      if (cfg.infer_mine && infer_mine_enabled.load(std::memory_order_acquire)) {
        drain_infer_hit_bg();
        sync_active_infer_job_bg();
        prepare_infer_layers_bg();
      }

      int sleeps = (fd < 0 && infer_fd < 0) ? 20 : 4;
      for (int i = 0; i < sleeps && !stop_flag.load(); ++i) {
        double ts_i = now_s();
        sync_infer_activity_ts(ts_i);
        poll_infer_mine_ctl(ts_i);
        if (cfg.infer_mine && infer_mine_enabled.load(std::memory_order_acquire) &&
            h_fhit && __atomic_load_n(&h_fhit->found, __ATOMIC_ACQUIRE) != 0) {
          drain_infer_hit_bg();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    }
    if (fd >= 0) close(fd);
    if (infer_fd >= 0) close(infer_fd);
  }

  void submit_loop() {
    while (true) {
      PendingHit ph;
      {
        std::unique_lock<std::mutex> lk(hit_mu);
        hit_cv.wait(lk, [&] { return stop_flag.load() || !hit_q.empty(); });
        if (stop_flag.load() && hit_q.empty()) break;
        ph = std::move(hit_q.front());
        hit_q.pop_front();
      }

      // Drop stale hits before spending CPU building Merkle proofs
      {
        std::lock_guard<std::mutex> lk(job_mu);
        const GatewayJob& ref_job = ph.from_infer_gw ? infer_job : cur_job;
        if (ref_job.valid && std::memcmp(ref_job.header76, ph.job.header76, 76) != 0) {
          continue;
        }
      }

      char *b64 = nullptr, *err = nullptr;
      int rc = -1;
      if (ph.is_v3) {
        uint32_t r_idx[kV3TileH], c_idx[kV3TileW];
        for (uint32_t i = 0; i < kV3TileH; ++i) r_idx[i] = ph.v3_hit.row_base + kV3RowPattern[i];
        for (uint32_t i = 0; i < kV3TileW; ++i) c_idx[i] = ph.v3_hit.col_base + kV3ColPattern[i];
        PearlV3ProofRequest req{};
        req.header76 = ph.job.header76;
        req.cert_version = ph.job.cert_version;
        req.nbits_override = ph.job.share_nbits;
        req.m = ph.v3_m;
        req.n = ph.v3_n;
        req.k = ph.v3_k;
        req.rank = kV3NoiseRank;
        req.a_i8 = ph.a_codes.data();
        req.b_i8 = ph.b_codes_copy.data();
        req.row_indices = r_idx;
        req.n_rows = kV3TileH;
        req.col_indices = c_idx;
        req.n_cols = kV3TileW;
        req.run_zk_prove_test = 0;
        rc = pearl_v3_build_and_verify_proof(&req, &b64, &err);
      } else {
        const int8_t* bc = ph.b_codes_ref ? ph.b_codes_ref->data() : ph.b_codes_copy.data();
        const uint16_t* bs = ph.b_scales_ref ? ph.b_scales_ref->data() : ph.b_scales_copy.data();
        PearlV4ProofRequest req{};
        req.proposed_header76 = ph.job.header76;
        req.ancestor_headers = &ph.job.ancestors[0][0];
        req.num_ancestors = ph.job.num_ancestors;
        req.ancestor_index = ph.ancestor_index;
        req.nbits_override = ph.job.share_nbits;
        req.m = ph.hit.m;
        req.n = ph.hit.n;
        req.k = ph.hit.k;
        req.r = 32;
        req.hash_id_a = kHashId1024;
        req.hash_id_b = kHashId1024;
        req.tile_rows = ph.hit.ltile_rows;
        req.tile_cols = ph.hit.ltile_cols;
        req.tile_row_idx = ph.hit.tile_row;
        req.tile_col_idx = ph.hit.tile_col;
        req.a_codes = ph.a_codes.data();
        req.a_scales = ph.a_scales.data();
        req.b_codes = bc;
        req.b_scales = bs;
        req.run_zk_prove_test = 0;
        rc = pearl_v4_build_and_verify_proof(&req, &b64, &err);
      }

      if (rc != 0) {
        proofs_rejected.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "pearl[rank %d]: local v%u verify failed (gpu_h=%08x%08x%08x%08x rb=%u cb=%u): %s\n",
                     cfg.rank, ph.job.cert_version,
                     ph.v3_hit.hash[7], ph.v3_hit.hash[6], ph.v3_hit.hash[5], ph.v3_hit.hash[4],
                     ph.v3_hit.row_base, ph.v3_hit.col_base, err ? err : "unknown");
        if (err) pearl_v4_free_string(err);
        continue;
      }

      std::ostringstream os;
      os << "{\"jsonrpc\":\"2.0\",\"method\":\"submitPlainProof\",\"params\":{"
         << "\"plain_proof\":\"" << b64 << "\","
         << "\"mining_job\":{"
         << "\"incomplete_header_bytes\":\"" << ph.job.header_b64 << "\","
         << "\"target\":" << ph.job.target_dec << ","
         << "\"cert_version\":" << ph.job.cert_version;
      if (!ph.job.ancestor_b64s.empty()) {
        os << ",\"ancestor_headers\":[";
        for (size_t i = 0; i < ph.job.ancestor_b64s.size(); ++i) {
          if (i) os << ",";
          os << "\"" << ph.job.ancestor_b64s[i] << "\"";
        }
        os << "]";
      }
      os << "}},\"id\":1}\n";
      pearl_v4_free_string(b64);

      std::string payload = os.str();
      const std::string& target_gw = ph.submit_gateway_addr.empty() ? cfg.gateway_addr : ph.submit_gateway_addr;
      if (ph.is_idle) proofs_submitted.fetch_add(1, std::memory_order_relaxed);
      else infer_proofs_submitted.fetch_add(1, std::memory_order_relaxed);
      // Use 20s SO_RCVTIMEO for submitPlainProof so gateway 4s reconnect wait / 15s pool timeout never causes false disconnects!
      int fd = connect_gateway(target_gw, 20, 5);
      std::string resp;
      if (fd >= 0 && send_all(fd, payload.data(), payload.size()) && recv_line(fd, resp)) {
        close(fd);
        if (resp.find("\"result\"") != std::string::npos) {
          if (ph.is_idle) proofs_accepted.fetch_add(1, std::memory_order_relaxed);
          else infer_proofs_accepted.fetch_add(1, std::memory_order_relaxed);
          std::printf("pearl[rank %d]: SHARE/PROOF ACCEPTED BY GATEWAY (%s)! (v%u mode=%s total_acc=%llu infer_acc=%llu)\n",
                      cfg.rank, target_gw.c_str(), ph.job.cert_version, ph.is_idle ? "idle" : "infer",
                      (unsigned long long)proofs_accepted.load(std::memory_order_relaxed),
                      (unsigned long long)infer_proofs_accepted.load(std::memory_order_relaxed));
        } else {
          // Stale job rejection is normal during fast block transitions; still count it
          if (resp.find("stale job") == std::string::npos) {
            if (ph.is_idle) proofs_rejected.fetch_add(1, std::memory_order_relaxed);
            else infer_proofs_rejected.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "pearl[rank %d]: gateway (%s) rejected proof: %s\n", cfg.rank, target_gw.c_str(), resp.c_str());
          }
        }
      } else {
        if (fd >= 0) close(fd);
        if (ph.is_idle) proofs_rejected.fetch_add(1, std::memory_order_relaxed);
        else infer_proofs_rejected.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "pearl[rank %d]: failed sending proof to gateway %s\n",
                     cfg.rank, target_gw.c_str());
      }
    }
  }

  static uint32_t find_or_pin_ancestor(const GatewayJob& job, uint8_t pinned[108], bool& ready) {
    if (ready) {
      for (uint32_t i = 0; i < job.num_ancestors; ++i) {
        if (std::memcmp(pinned, job.ancestors[i], 108) == 0) return i;
      }
    }
    std::memcpy(pinned, job.ancestors[0], 108);
    ready = false;
    return 0;
  }

  bool ensure_idle_alloc() {
    if (idle_alloc) return true;
    int M = cfg.idle_m, N = cfg.idle_n, K = cfg.idle_k;
    size_t ab = (size_t)M * K, bb = (size_t)N * K;
    size_t asc = (size_t)M * (K / 8), bsc = (size_t)N * (K / 8);
    size_t ml = (std::max(ab, bb) + 1023) / 1024;
    auto alloc_ok = [](auto** p, size_t sz) -> bool {
      cudaError_t e = cudaMalloc(p, sz);
      if (e != cudaSuccess) {
        *p = nullptr;
        std::fprintf(stderr, "pearl: idle cudaMalloc(%zu) failed: %s\n", sz, cudaGetErrorString(e));
        return false;
      }
      return true;
    };
    bool ok = alloc_ok(&d_ia_codes[0], ab) && alloc_ok(&d_ia_codes[1], ab) &&
              alloc_ok(&d_ia_snap, ab) && alloc_ok(&d_ib_codes, bb) &&
              alloc_ok(&d_ia_scales, asc * 2) && alloc_ok(&d_ib_scales, bsc * 2) &&
              alloc_ok(&d_ia_ssq[0], (size_t)M * 4) && alloc_ok(&d_ia_ssq[1], (size_t)M * 4) &&
              alloc_ok(&d_ia_amax[0], (size_t)M * 4) && alloc_ok(&d_ia_amax[1], (size_t)M * 4) &&
              alloc_ok(&d_ib_ssq, (size_t)N * 4) && alloc_ok(&d_ib_amax, (size_t)N * 4) &&
              alloc_ok(&d_ia_prime[0], ab) && alloc_ok(&d_ia_prime[1], ab) && alloc_ok(&d_ib_prime, bb) &&
              alloc_ok(&d_ifa, (size_t)K * 32) && alloc_ok(&d_ifb, (size_t)K * 32) &&
              alloc_ok(&d_ika, 32) && alloc_ok(&d_ikb, 32) && alloc_ok(&d_isb, 32) &&
              alloc_ok(&d_inkb, 32) && alloc_ok(&d_ihb, 32) && alloc_ok(&d_ibnd, 32) &&
              alloc_ok(&d_irac[0], 32) && alloc_ok(&d_irac[1], 32) && alloc_ok(&d_iras, 32) &&
              alloc_ok(&d_irbc, 32) && alloc_ok(&d_irbs, 32) && alloc_ok(&d_iscr, 2 * ml * 32) &&
              alloc_ok(&d_iak[0], sizeof(DeviceAKeys)) && alloc_ok(&d_iak[1], sizeof(DeviceAKeys)) &&
              alloc_ok(&d_v3_perm, (size_t)K * sizeof(uint16_t)) &&
              alloc_ok(&d_v3_job_key, 32) && alloc_ok(&d_v3_b_seed, 32) &&
              alloc_ok(&d_v3_a_seed[0], 32) && alloc_ok(&d_v3_a_seed[1], 32) &&
              alloc_ok(&d_v3_bound, 32) &&
              alloc_ok(&d_v3_hit[0], sizeof(V3HitRecord)) && alloc_ok(&d_v3_hit[1], sizeof(V3HitRecord));
    if (ok && cudaMallocHost(&h_ihit, sizeof(HitRecord)) != cudaSuccess) { h_ihit = nullptr; ok = false; }
    for (int s = 0; s < 2 && ok; ++s) {
      if (cudaMallocHost(&h_v3_hit[s], sizeof(V3HitRecord)) != cudaSuccess) { h_v3_hit[s] = nullptr; ok = false; }
      if (ok && cudaEventCreateWithFlags(&ev_a_ready[s], cudaEventDisableTiming) != cudaSuccess) ok = false;
      if (ok && cudaEventCreateWithFlags(&ev_gemm_done[s], cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (ok && cudaStreamCreateWithFlags(&idle_prep_st, cudaStreamNonBlocking) != cudaSuccess) {
      idle_prep_st = nullptr;
      ok = false;
    }
    if (!ok) {
      free_gpu();
      return false;
    }
    std::memset(h_ihit, 0, sizeof(HitRecord));
    std::memset(h_v3_hit[0], 0, sizeof(V3HitRecord));
    std::memset(h_v3_hit[1], 0, sizeof(V3HitRecord));
    launch_fill_unit_scales(d_ia_scales, asc, 0);
    launch_fill_unit_scales(d_ib_scales, bsc, 0);
    idle_alloc = true;
    return true;
  }

  int apply_power_controller(double work_ms, double tnow) {
    const double cap_w = idle_watts_cap.load(std::memory_order_relaxed);
    if (cap_w == 0.0) {
      idle_duty.store(0.0, std::memory_order_relaxed);
      return 50;
    }
    if (cap_w < 0.0) {
      double tc = gpu_temp_c.load(std::memory_order_relaxed);
      if (tc > cfg.max_temp_c) {
        idle_duty.store(0.5, std::memory_order_relaxed);
        return std::max(2, int(work_ms));
      }
      idle_duty.store(1.0, std::memory_order_relaxed);
      return 0;
    }

    if (tnow - last_power_sample_s >= 0.25) {
      double pw = 0.0, tc = 0.0;
      if (nvml.sample(pw, tc)) {
        gpu_power_w.store(pw, std::memory_order_relaxed);
        gpu_temp_c.store(tc, std::memory_order_relaxed);
        const bool first_sample = (last_power_sample_s == 0.0);
        const double dt = first_sample ? 0.25 : std::clamp(tnow - last_power_sample_s, 0.05, 0.60);
        pw_ema = first_sample ? pw : (0.60 * pw_ema + 0.40 * pw);
        last_power_sample_s = tnow;
        double span = std::max(30.0, cfg.max_power_w - 8.0);
        double err = (cap_w - pw_ema) / span;
        // Deadband of ±0.8W prevents micro-hunting around the setpoint
        if (std::fabs(cap_w - pw_ema) < 0.8 && tc <= cfg.max_temp_c) err = 0.0;
        if (tc > cfg.max_temp_c) err = std::min(err, -0.35);
        // Overdamped dt-scaled integral tracking (immune to 300ms NVML power-averaging lag)
        double step = std::clamp(0.24 * dt * err, -0.025, 0.025);
        duty_ema = std::clamp(duty_ema + step, 0.015, 1.0);
      }
    }
    idle_duty.store(duty_ema, std::memory_order_relaxed);
    if (duty_ema >= 0.99) return 0;
    int sleep_ms = int(std::round(work_ms * (1.0 - duty_ema) / duty_ema));
    return std::clamp(sleep_ms, 0, 200);
  }

  int run_idle_v3_slice(const GatewayJob& job, cudaStream_t st, int max_iters) {
    const int M = cfg.idle_m, N = cfg.idle_n, K = cfg.idle_k;
    const size_t ab = (size_t)M * K, bb = (size_t)N * K;

    // Rebuild static B and job_key when header changes (once per block or stratum job!)
    bool header_changed = !v3_b_ready || std::memcmp(v3_last_header, job.header76, 76) != 0;
    bool target_changed = header_changed || std::memcmp(v3_last_target, job.target32_le, 32) != 0;

    if (target_changed) {
      std::memcpy(v3_last_target, job.target32_le, 32);
      pearl_v3_compute_bound(job.target32_le, kV3TileH, kV3TileW, K, kV3NoiseRank, v3_bound_h);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_v3_bound, v3_bound_h, 32, cudaMemcpyHostToDevice, st));
    }

    if (header_changed) {
      std::memcpy(v3_last_header, job.header76, 76);
      pearl_v3_job_key(job.header76, K, kV3NoiseRank, kV3RowPattern, kV3TileH,
                       kV3ColPattern, kV3TileW, v3_job_key);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_v3_job_key, v3_job_key, 32, cudaMemcpyHostToDevice, st));

      uint64_t b_seed_rng = 0xB300000000000000ull ^ (uint64_t(cfg.rank) << 40) ^ idle_nonce++;
      launch_v3_fill_i8_merkle(d_ib_codes, N, K, b_seed_rng, d_v3_job_key, d_iscr, d_irbc, st);
      PEARL_CUDA_CHECK(cudaStreamSynchronize(st));

      uint8_t raw_hb[32];
      h_v3_b_codes.resize(bb);
      PEARL_CUDA_CHECK(cudaMemcpy(raw_hb, d_irbc, 32, cudaMemcpyDeviceToHost));
      PEARL_CUDA_CHECK(cudaMemcpy(h_v3_b_codes.data(), d_ib_codes, bb, cudaMemcpyDeviceToHost));
      pearl_v3_derive_seeds(v3_job_key, nullptr, raw_hb, M, N, job.cert_version, v3_b_seed, nullptr);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_v3_b_seed, v3_b_seed, 32, cudaMemcpyHostToDevice, st));
      launch_v3_noise_add(d_ib_codes, reinterpret_cast<int8_t*>(d_ib_prime), d_v3_perm,
                          d_v3_b_seed, N, K, false, st);
      PEARL_CUDA_CHECK(cudaStreamSynchronize(st));
      v3_b_ready = true;
    }

    auto submit_v3_hit = [&](int slot) {
      hits_found.fetch_add(1, std::memory_order_relaxed);
      bool enqueue = true;
      {
        std::lock_guard<std::mutex> lk(hit_mu);
        if (hit_q.size() >= 4) enqueue = false;
      }
      if (enqueue) {
        PendingHit ph;
        ph.job = job;
        ph.is_v3 = true;
        ph.is_idle = true;
        ph.v3_m = M;
        ph.v3_n = N;
        ph.v3_k = K;
        ph.v3_hit = *h_v3_hit[slot];
        ph.a_codes.resize(ab);
        ph.b_codes_copy = h_v3_b_codes;
        PEARL_CUDA_CHECK(cudaMemcpy(ph.a_codes.data(), d_ia_codes[slot], ab, cudaMemcpyDeviceToHost));
        {
          std::lock_guard<std::mutex> lk(hit_mu);
          hit_q.push_back(std::move(ph));
        }
        hit_cv.notify_one();
      }
    };

    auto prep_v3_a = [&](int slot) {
      PEARL_CUDA_CHECK(cudaMemsetAsync(d_v3_hit[slot], 0, sizeof(V3HitRecord), idle_prep_st));
      uint64_t a_rng = (uint64_t(cfg.rank) << 56) ^ (idle_nonce++ * 0x9e3779b97f4a7c15ull);
      launch_v3_fill_i8_merkle(d_ia_codes[slot], M, K, a_rng, d_v3_job_key, d_iscr, d_irac[slot], idle_prep_st);
      launch_v3_derive_a_seed(d_irac[slot], d_v3_b_seed, M, job.cert_version, d_v3_a_seed[slot], idle_prep_st);
      launch_v3_noise_add(d_ia_codes[slot], reinterpret_cast<int8_t*>(d_ia_prime[slot]), d_v3_perm,
                          d_v3_a_seed[slot], M, K, true, idle_prep_st);
      PEARL_CUDA_CHECK(cudaEventRecord(ev_a_ready[slot], idle_prep_st));
    };

    // Ping-pong 2-stream V3 idle loop: overlaps A-prep on idle_prep_st with GEMM on st (zero per-iter sync stall!)
    const double t0 = now_s();
    int iters_done = 0;
    bool hit_found = false;
    bool pending_slot[2] = {false, false};
    prep_v3_a(0);
    for (int it = 0; it < max_iters; ++it) {
      const int cur = it & 1;
      const int nxt = cur ^ 1;
      PEARL_CUDA_CHECK(cudaStreamWaitEvent(st, ev_a_ready[cur], 0));
      launch_v3_mine_sm121(reinterpret_cast<const int8_t*>(d_ia_prime[cur]),
                           reinterpret_cast<const int8_t*>(d_ib_prime),
                           d_v3_a_seed[cur], d_v3_bound, d_v3_hit[cur], M, N, K, st);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(h_v3_hit[cur], d_v3_hit[cur], sizeof(V3HitRecord), cudaMemcpyDeviceToHost, st));
      PEARL_CUDA_CHECK(cudaEventRecord(ev_gemm_done[cur], st));
      pending_slot[cur] = true;
      ++iters_done;

      if (it + 1 < max_iters) {
        if (pending_slot[nxt]) {
          PEARL_CUDA_CHECK(cudaEventSynchronize(ev_gemm_done[nxt]));
          pending_slot[nxt] = false;
          if (h_v3_hit[nxt]->found) {
            submit_v3_hit(nxt);
            hit_found = true;
            break;
          }
        }
        prep_v3_a(nxt);
      }
    }
    PEARL_CUDA_CHECK(cudaStreamSynchronize(st));
    if (!hit_found) {
      for (int s = 0; s < 2; ++s) {
        if (pending_slot[s] && h_v3_hit[s]->found) {
          submit_v3_hit(s);
          break;
        }
      }
    }
    const double tnow = now_s();
    const double work_ms = (tnow - t0) * 1e3;
    last_work_s = tnow;
    last_idle_work_s.store(tnow, std::memory_order_relaxed);

    const double batch_tf = double(iters_done) * 2.0 * double(M) * double(N) * double(K) * 1e-12;
    idle_iters.fetch_add(uint64_t(iters_done), std::memory_order_relaxed);
    double prev_itf = idle_tflops_done.load(std::memory_order_relaxed);
    double new_itf = prev_itf + batch_tf;
    idle_tflops_done.store(new_itf, std::memory_order_relaxed);

    // If resuming after a long inference pause (>10s), reset rate window so dt isn't diluted
    if (tnow - last_rate_window_s > 10.0) {
      last_rate_window_s = t0;
      last_rate_tflops = prev_itf;
      work_ms_accum = 0.0;
    }
    work_ms_accum += work_ms;
    if (tnow - last_rate_window_s >= 1.0) {
      double dt = tnow - last_rate_window_s;
      recent_tflops_s.store(std::max(0.0, (new_itf - last_rate_tflops) / dt), std::memory_order_relaxed);
      if (cfg.rank != 0) {
        idle_duty.store(std::clamp((work_ms_accum * 1e-3) / dt, 0.0, 1.0), std::memory_order_relaxed);
      }
      work_ms_accum = 0.0;
      last_rate_tflops = new_itf;
      last_rate_window_s = tnow;
    }

    if (cfg.rank != 0) return 0;
    return apply_power_controller(work_ms, tnow);
  }

  int run_idle_slice(cudaStream_t st, int max_iters) {
    if (!cfg.enabled) return 50;
    const double cap_w = idle_watts_cap.load(std::memory_order_relaxed);
    if (cap_w == 0.0) {
      idle_duty.store(0.0, std::memory_order_relaxed);
      thermal_throttled.store(false, std::memory_order_relaxed);
      return 50;
    }

    // Agentic turn-gap hysteresis: avoid firing idle bursts right between back-to-back tool/chat turns
    const double t_chk = now_s();
    sync_infer_activity_ts(t_chk);
    const double last_inf = last_infer_call_s.load(std::memory_order_acquire);
    if (cfg.idle_resume_ms > 0.0 && last_inf > 0.0 && (t_chk - last_inf) * 1e3 < cfg.idle_resume_ms) {
      return 25;
    }

    // Per-rank thermal guard: protects hotter Sparks (e.g. spark-3/4) independently without stalling cooler ones!
    const double local_tc = gpu_temp_c.load(std::memory_order_relaxed);
    int effective_iters = std::max(1, max_iters);
    if (local_tc >= cfg.max_temp_c + 2.0) {
      thermal_throttled.store(true, std::memory_order_relaxed);
      idle_duty.store(0.0, std::memory_order_relaxed);
      return (cfg.rank == 0) ? 20 : 0;
    } else if (local_tc >= cfg.max_temp_c) {
      thermal_throttled.store(true, std::memory_order_relaxed);
      effective_iters = std::max(1, max_iters / 2);
    } else {
      thermal_throttled.store(false, std::memory_order_relaxed);
    }

    GatewayJob job;
    {
      std::lock_guard<std::mutex> lk(job_mu);
      if (!cur_job.valid) {
        idle_duty.store(0.0, std::memory_order_relaxed);
        return 50;
      }
      if (cur_job.cert_version == 4 && cur_job.num_ancestors == 0) {
        idle_duty.store(0.0, std::memory_order_relaxed);
        return 50;
      }
      if (cur_job.cert_version != 3 && cur_job.cert_version != 4) {
        idle_duty.store(0.0, std::memory_order_relaxed);
        return 50;
      }
      // Stale-job guard: never burn GPU power hashing a wedged/dead pool template
      if (cur_job.rx_s > 0.0 && (t_chk - cur_job.rx_s) > cfg.stale_job_timeout_s) {
        idle_duty.store(0.0, std::memory_order_relaxed);
        return 200;
      }
      job = cur_job;
    }

    if (!ensure_idle_alloc()) return 250;

    if (job.cert_version == 3) {
      return run_idle_v3_slice(job, st, effective_iters);
    }

    // ---- V4 FP8 Idle Path (2-stream ping-pong pipelined) ----
    const int M = cfg.idle_m, N = cfg.idle_n, K = cfg.idle_k;
    const size_t ab = (size_t)M * K, bb = (size_t)N * K;
    const size_t asc = (size_t)M * (K / 8), bsc = (size_t)N * (K / 8);

    uint32_t anc_idx = find_or_pin_ancestor(job, idle_pinned_ancestor, idle_b_ready);
    if (!idle_b_ready) {
      uint8_t kb[32];
      pearl_v4_key_b(idle_pinned_ancestor, kb);
      std::memcpy(idle_key_b, kb, 32);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_ikb, kb, 32, cudaMemcpyHostToDevice, st));

      uint64_t b_seed = 0xB10C000000000000ull ^ (uint64_t(cfg.rank) << 40) ^ idle_nonce++;
      launch_fill_idle_a_merkle(d_ib_codes, d_ib_ssq, d_ib_amax, N, K, b_seed, d_ikb, d_iscr, d_irbc, st);
      launch_merkle_root_1024(d_ib_scales, bsc * 2, d_ikb, d_iscr, d_irbs, st);
      PEARL_CUDA_CHECK(cudaStreamSynchronize(st));

      uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
      h_idle_b_codes.resize(bb);
      h_idle_b_scales.assign(bsc, 0x3F80u);
      PEARL_CUDA_CHECK(cudaMemcpy(h_rbc, d_irbc, 32, cudaMemcpyDeviceToHost));
      PEARL_CUDA_CHECK(cudaMemcpy(h_rbs, d_irbs, 32, cudaMemcpyDeviceToHost));
      PEARL_CUDA_CHECK(cudaMemcpy(h_idle_b_codes.data(), d_ib_codes, bb, cudaMemcpyDeviceToHost));
      pearl_v4_operand_digest(h_rbc, h_rbs, kb, hb);
      pearl_v4_seed_b(hb, kb, K, 32, N, kHashId1024, 128, sb, nkb);
      std::memcpy(idle_hb, hb, 32);
      std::memcpy(idle_seed_b, sb, 32);
      std::memcpy(idle_nk_b, nkb, 32);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_ihb, hb, 32, cudaMemcpyHostToDevice, st));
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_isb, sb, 32, cudaMemcpyHostToDevice, st));
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_inkb, nkb, 32, cudaMemcpyHostToDevice, st));
      launch_generate_noise_lines(d_inkb, 0, 1, d_ifa, K, st);
      launch_generate_noise_lines(d_inkb, 1, 1, d_ifb, K, st);
      launch_noisy_quant(d_ib_codes, nullptr, d_ib_ssq, d_ib_amax, d_inkb, 1, d_ifb, nullptr,
                         d_ib_prime, nullptr, nullptr, nullptr, N, K, st);
      PEARL_CUDA_CHECK(cudaStreamSynchronize(st));
      idle_b_ready = true;
    }

    if (!idle_a_scales_ready || std::memcmp(idle_last_header, job.header76, 76) != 0) {
      std::memcpy(idle_last_header, job.header76, 76);
      uint8_t ka[32], bnd[32];
      pearl_v4_key_a(job.header76, ka);
      pearl_v4_compute_bound(job.target32_le, 4, 128, K, bnd);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_ika, ka, 32, cudaMemcpyHostToDevice, st));
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_ibnd, bnd, 32, cudaMemcpyHostToDevice, st));
      launch_merkle_root_1024(d_ia_scales, asc * 2, d_ika, d_iscr, d_iras, st);
      PEARL_CUDA_CHECK(cudaStreamSynchronize(st));
      idle_a_scales_ready = true;
    }

    auto prep_v4_a = [&](int slot) {
      uint64_t a_seed = (uint64_t(cfg.rank) << 56) ^ (idle_nonce++ * 0x9e3779b97f4a7c15ull);
      launch_fill_idle_a_merkle(d_ia_codes[slot], d_ia_ssq[slot], d_ia_amax[slot], M, K, a_seed,
                                d_ika, d_iscr, d_irac[slot], idle_prep_st);
      launch_finalize_a_keys(d_irac[slot], d_iras, d_ika, d_isb, M, kHashId1024, 4, d_iak[slot], idle_prep_st);
      launch_noisy_quant(d_ia_codes[slot], nullptr, d_ia_ssq[slot], d_ia_amax[slot],
                         d_iak[slot]->noise_key_a, 0, d_ifa, nullptr,
                         d_ia_prime[slot], nullptr, nullptr, nullptr, M, K, idle_prep_st);
      PEARL_CUDA_CHECK(cudaEventRecord(ev_a_ready[slot], idle_prep_st));
    };

    const double t0 = now_s();
    prep_v4_a(0);
    for (int it = 0; it < effective_iters; ++it) {
      const int cur = it & 1;
      const int nxt = cur ^ 1;
      PEARL_CUDA_CHECK(cudaStreamWaitEvent(st, ev_a_ready[cur], 0));
      launch_mine_gemm_sm121(d_ia_prime[cur], d_ib_prime, M, N, K, d_iak[cur], d_ihb, d_ibnd,
                             uint32_t(idle_nonce), 0xFFFFFFFFu, h_ihit, d_ia_snap, d_ia_codes[cur], st);
      PEARL_CUDA_CHECK(cudaEventRecord(ev_gemm_done[cur], st));
      if (it + 1 < effective_iters) {
        if (it >= 1) PEARL_CUDA_CHECK(cudaStreamWaitEvent(idle_prep_st, ev_gemm_done[nxt], 0));
        prep_v4_a(nxt);
      }
    }
    PEARL_CUDA_CHECK(cudaStreamSynchronize(st));
    const double tnow = now_s();
    const double work_ms = (tnow - t0) * 1e3;
    last_work_s = tnow;
    last_idle_work_s.store(tnow, std::memory_order_relaxed);

    const double batch_tf = double(effective_iters) * 2.0 * double(M) * double(N) * double(K) * 1e-12;
    idle_iters.fetch_add(uint64_t(effective_iters), std::memory_order_relaxed);
    double prev_itf = idle_tflops_done.load(std::memory_order_relaxed);
    double new_itf = prev_itf + batch_tf;
    idle_tflops_done.store(new_itf, std::memory_order_relaxed);

    if (tnow - last_rate_window_s > 10.0) {
      last_rate_window_s = t0;
      last_rate_tflops = prev_itf;
      work_ms_accum = 0.0;
    }
    work_ms_accum += work_ms;
    if (tnow - last_rate_window_s >= 1.0) {
      double dt = tnow - last_rate_window_s;
      recent_tflops_s.store(std::max(0.0, (new_itf - last_rate_tflops) / dt), std::memory_order_relaxed);
      if (cfg.rank != 0) {
        idle_duty.store(std::clamp((work_ms_accum * 1e-3) / dt, 0.0, 1.0), std::memory_order_relaxed);
      }
      work_ms_accum = 0.0;
      last_rate_tflops = new_itf;
      last_rate_window_s = tnow;
    }

    if (h_ihit->found) {
      hits_found.fetch_add(1, std::memory_order_relaxed);
      PendingHit ph;
      ph.job = job;
      ph.is_v3 = false;
      ph.ancestor_index = anc_idx;
      ph.hit = *h_ihit;
      ph.is_idle = true;
      ph.a_codes.resize(ab);
      ph.a_scales.assign(asc, 0x3F80u);
      ph.b_codes_copy = h_idle_b_codes;
      ph.b_scales_copy = h_idle_b_scales;
      PEARL_CUDA_CHECK(cudaMemcpy(ph.a_codes.data(), d_ia_snap, ab, cudaMemcpyDeviceToHost));
      h_ihit->found = 0;
      h_ihit->lock = 0;
      {
        std::lock_guard<std::mutex> lk(hit_mu);
        if (hit_q.size() < 4) hit_q.push_back(std::move(ph));
      }
      hit_cv.notify_one();
    }

    if (cfg.rank != 0) return 0;
    return apply_power_controller(work_ms, tnow);
  }

  void ensure_infer_ws_startup(size_t need_m, size_t need_mk, size_t need_prep_n, size_t need_prep_nk) {
    // Called ONLY at startup during register_infer_layer_l1_fp8 — NEVER on the hot inference path!
    if (!prep_st) {
      warm_ops_smem_attributes();
      warm_gemm_smem_attributes();
      PEARL_CUDA_CHECK(cudaStreamCreateWithFlags(&prep_st, cudaStreamNonBlocking));
      PEARL_CUDA_CHECK(cudaMalloc(&d_p_kb, 32));
      PEARL_CUDA_CHECK(cudaMalloc(&d_p_rac, 32));
      PEARL_CUDA_CHECK(cudaMalloc(&d_p_ras, 32));
      PEARL_CUDA_CHECK(cudaMalloc(&d_dec_ka, 32));
      PEARL_CUDA_CHECK(cudaMalloc(&d_dec_bnd_1280, 32));
      PEARL_CUDA_CHECK(cudaMalloc(&d_dec_bnd_2048, 32));
      PEARL_CUDA_CHECK(cudaMalloc(&d_dec_bnd_5120, 32));
      for (int i = 0; i < kSnapSlots; ++i) {
        PEARL_CUDA_CHECK(cudaMalloc(&infer_snaps[i].d_ka, 32));
        PEARL_CUDA_CHECK(cudaMalloc(&infer_snaps[i].d_bnd_1280, 32));
        PEARL_CUDA_CHECK(cudaMalloc(&infer_snaps[i].d_bnd_2048, 32));
        PEARL_CUDA_CHECK(cudaMalloc(&infer_snaps[i].d_bnd_5120, 32));
      }
      PEARL_CUDA_CHECK(cudaHostAlloc(&h_dec_stats, sizeof(DecodeStats), cudaHostAllocMapped));
      std::memset(h_dec_stats, 0, sizeof(DecodeStats));
      h_dec_stats->mine_disabled = infer_mine_enabled.load(std::memory_order_acquire) ? 0u : 1u;
      PEARL_CUDA_CHECK(cudaHostGetDevicePointer(&d_dec_stats, h_dec_stats, 0));

      // Dedicated non-blocking 2-stream ping-pong inference A-prep stream (normal priority) & lightweight events.
      // Only create optional high-priority stream when user explicitly sets PEARL_INFER_PREP_HIPRIO=1.
      PEARL_CUDA_CHECK(cudaStreamCreateWithFlags(&infer_prep_st, cudaStreamNonBlocking));
      if (cfg.infer_prep_hiprio) {
        int least_prio = 0, greatest_prio = 0;
        if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess && greatest_prio < 0) {
          PEARL_CUDA_CHECK(cudaStreamCreateWithPriority(&infer_prep_hi_st, cudaStreamNonBlocking, greatest_prio));
        }
      }
      PEARL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_inf_a_base, cudaEventDisableTiming));
      for (int s = 0; s < 2; ++s) {
        PEARL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_inf_a_ready[s], cudaEventDisableTiming));
        PEARL_CUDA_CHECK(cudaEventCreateWithFlags(&ev_inf_gemm_done[s], cudaEventDisableTiming));
      }
    }
    if (need_prep_n > prep_max_n || need_prep_nk > prep_max_nk) {
      std::lock_guard<std::mutex> p_lk(prep_st_mu);
      if (need_prep_n > prep_max_n || need_prep_nk > prep_max_nk) {
        auto freep = [](auto*& p) {
          if (p) { cudaFree(p); p = nullptr; }
        };
        freep(d_p_bcodes); freep(d_p_bscales); freep(d_p_bssq); freep(d_p_bamax); freep(d_p_scr);
        prep_max_n = std::max<size_t>(need_prep_n, 8192ull);
        prep_max_nk = std::max<size_t>(need_prep_nk, 10485760ull);  // grows cleanly to 32768*1280 (40 MiB) for cat4!
        size_t ml = (prep_max_nk + 1023) / 1024;
        size_t mls = (((prep_max_nk / 8) * 2) + 1023) / 1024;
        PEARL_CUDA_CHECK(cudaMalloc(&d_p_bcodes, prep_max_nk));
        PEARL_CUDA_CHECK(cudaMalloc(&d_p_bscales, (prep_max_nk / 8) * 2));
        PEARL_CUDA_CHECK(cudaMalloc(&d_p_bssq, prep_max_n * 4));
        PEARL_CUDA_CHECK(cudaMalloc(&d_p_bamax, prep_max_n * 4));
        PEARL_CUDA_CHECK(cudaMalloc(&d_p_scr, 2 * (ml + mls) * 32));
      }
    }
    size_t target_m = std::max<size_t>(need_m, 12288ull);
    size_t target_mk = std::max<size_t>(need_mk, 15728640ull);  // 3072*5120 == 12288*1280 == 15 MiB (covers full --prefill-rows 12288 chunks!)
    if (d_fa_codes[0] && target_m <= inf_max_m && target_mk <= inf_max_mk) {
      prep_ws_ready.store(true, std::memory_order_release);
      return;
    }
    auto freep = [](auto*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    for (int s = 0; s < 2; ++s) {
      freep(d_fa_codes[s]); freep(d_fa_scales[s]);
      freep(d_fa_ssq[s]); freep(d_fa_amax[s]); freep(d_fa_inva[s]);
      freep(d_fa_prime[s]); freep(d_fa_peel[s]); freep(d_fscr[s]);
    }
    freep(d_fa_snap); freep(d_fa_scales_snap);
    if (!d_fbnd) {
      PEARL_CUDA_CHECK(cudaMalloc(&d_fbnd, 32));
      PEARL_CUDA_CHECK(cudaMallocHost(&h_fbnd_pinned, 32));
      std::memset(h_fbnd_pinned, 0, 32);
      for (int s = 0; s < 2; ++s) {
        PEARL_CUDA_CHECK(cudaMalloc(&d_frac[s], 32));
        PEARL_CUDA_CHECK(cudaMalloc(&d_fras[s], 32));
        PEARL_CUDA_CHECK(cudaMalloc(&d_fak[s], sizeof(DeviceAKeys)));
      }
      PEARL_CUDA_CHECK(cudaMallocHost(&h_fhit, sizeof(HitRecord)));
      std::memset(h_fhit, 0, sizeof(HitRecord));
    }
    inf_max_m = target_m;
    inf_max_mk = target_mk;
    size_t ml = (inf_max_mk + 1023) / 1024;
    size_t mls = (((inf_max_mk / 8) * 2) + 1023) / 1024;
    for (int s = 0; s < 2; ++s) {
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_codes[s], inf_max_mk));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_scales[s], (inf_max_mk / 8) * 2));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_ssq[s], inf_max_m * 4));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_amax[s], inf_max_m * 4));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_inva[s], inf_max_m * 4));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_prime[s], inf_max_mk));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fa_peel[s], inf_max_m * 64 * 2));
      PEARL_CUDA_CHECK(cudaMalloc(&d_fscr[s], 2 * (ml + mls) * 32));
    }
    PEARL_CUDA_CHECK(cudaMalloc(&d_fa_snap, inf_max_mk));
    PEARL_CUDA_CHECK(cudaMalloc(&d_fa_scales_snap, (inf_max_mk / 8) * 2));
    prep_ws_ready.store(true, std::memory_order_release);
  }

  void prequant_layer_b(const InferLayer* L, cudaStream_t s) {
    if (L->src_l1_fp8_2 && L->src_ue8m0_2 && L->n_split > 0) {
      launch_prequant_mia_l1_fp8_cat2(L->src_l1_fp8, L->src_ue8m0, L->src_l1_fp8_2, L->src_ue8m0_2,
                                      L->n_split, d_p_bcodes, d_p_bscales, d_p_bssq, d_p_bamax, L->n, L->k, s);
    } else {
      launch_prequant_mia_l1_fp8(L->src_l1_fp8, L->src_ue8m0, d_p_bcodes, d_p_bscales,
                                 d_p_bssq, d_p_bamax, L->n, L->k, s);
    }
  }

  static int parse_layer_id_from_name(const std::string& name) {
    for (size_t i = 0; i < name.size(); ++i) {
      if (name[i] >= '0' && name[i] <= '9') {
        int v = 0;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
          v = v * 10 + (name[i] - '0');
          ++i;
        }
        return v;
      }
    }
    return 0;
  }

  int register_infer_layer_l1_fp8_impl(int layer_id,
                                       const uint8_t* d_l1_fp8_0, const uint8_t* d_ue8m0_0,
                                       const uint8_t* d_l1_fp8_1, const uint8_t* d_ue8m0_1,
                                       int n_split, int n, int k, cudaStream_t /*st*/,
                                       int split_stride = 0, const std::string& name = std::string()) {
    if (!cfg.enabled || !cfg.infer_mine) return -1;
    if ((layer_id % cfg.infer_layer_stride) != 0) return -1;
    // Pearl V4 consensus enforces k >= PublicParams::MIN_K (1024), 32 | k (and SM121 GEMM uses 64 | k, 128 | n).
    if (!d_l1_fp8_0 || !d_ue8m0_0 || n <= 0 || n % 128 != 0 || k % 64 != 0 || k < 1024) return -1;
    if (d_l1_fp8_1 != nullptr) {
      if (!d_ue8m0_1 || n_split <= 0 || n_split >= n || (n_split % 32) != 0 || ((n - n_split) % 32) != 0) return -1;
    }
    if (split_stride > 0) {
      if ((split_stride % 128) != 0 || n != 4 * split_stride) return -1;
    }

    std::lock_guard<std::mutex> lk(layers_mu);
    size_t cur_cnt = layers_count.load(std::memory_order_relaxed);
    if (cur_cnt >= kMaxInferLayers) return -1;

    size_t bb = (size_t)n * k;
    size_t need_bytes = bb + (size_t)n * 132ull + (size_t)k * 64ull + 4096ull;
    // VRAM safety reserve: preserve >= 1.5 GiB free so session store & OS never starve!
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      if (free_b < need_bytes + (1536ull << 20)) {
        static bool logged_cap = false;
        if (!logged_cap && cfg.rank == 0) {
          logged_cap = true;
          std::printf("pearl[rank 0]: VRAM safety cap reached at %zu layers (%.2f GiB free); skipping remaining layers\n",
                      cur_cnt, free_b / 1073741824.0);
        }
        return -1;
      }
    }

    // Keep A-side ping-pong workspace sized for activations (<= 12288 rows, 15 MiB) while B-side prep scratch
    // grows to accommodate large contiguous B layers (e.g. cat4 TOA wq_b 32768x1280 = 40 MiB)!
    ensure_infer_ws_startup(12288ull, 15728640ull, (size_t)n, bb);

    auto L = std::make_unique<InferLayer>();
    L->layer_id = layer_id;
    L->n = n;
    L->k = k;
    L->src_l1_fp8 = d_l1_fp8_0;
    L->src_ue8m0 = d_ue8m0_0;
    L->src_l1_fp8_2 = d_l1_fp8_1;
    L->src_ue8m0_2 = d_ue8m0_1;
    L->n_split = d_l1_fp8_1 ? n_split : 0;
    L->split_stride = split_stride;
    L->name = name;

    PEARL_CUDA_CHECK(cudaMalloc(&L->d_hb, 32));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_seed_b, 32));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_nk_b, 32));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_f_a, (size_t)k * 32));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_f_b, (size_t)k * 32));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_f_b_t, (size_t)k * 32));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_b_prime, bb));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_b_peel, (size_t)n * 64 * 2));
    PEARL_CUDA_CHECK(cudaMalloc(&L->d_inv_alpha_b, (size_t)n * 4));

    int handle = (int)cur_cnt;
    layers[cur_cnt] = std::move(L);
    layers_count.store(cur_cnt + 1, std::memory_order_release);
    return handle;
  }

  int register_infer_layer_l1_fp8(int layer_id, const uint8_t* d_l1_fp8, const uint8_t* d_ue8m0_scales,
                                  int n, int k, cudaStream_t st) {
    return register_infer_layer_l1_fp8_impl(layer_id, d_l1_fp8, d_ue8m0_scales, nullptr, nullptr, 0, n, k, st);
  }

  int register_infer_layer_l1_fp8_cat2(int layer_id,
                                       const uint8_t* d_l1_fp8_0, const uint8_t* d_ue8m0_0, int n0,
                                       const uint8_t* d_l1_fp8_1, const uint8_t* d_ue8m0_1, int n1,
                                       int k, cudaStream_t st) {
    if (!d_l1_fp8_1 || !d_ue8m0_1 || n0 <= 0 || n1 <= 0) return -1;
    return register_infer_layer_l1_fp8_impl(layer_id, d_l1_fp8_0, d_ue8m0_0, d_l1_fp8_1, d_ue8m0_1, n0, n0 + n1, k, st);
  }

  int register_infer_layer_fp8_cat4(const std::string& name, const uint8_t* d_b_fp8, const uint8_t* d_b_scale,
                                    int n_total, int k, int n_slice) {
    if (!d_b_fp8 || !d_b_scale || n_slice <= 0 || (n_slice % 128) != 0 || n_total != 4 * n_slice) return -1;
    const int layer_id = parse_layer_id_from_name(name);
    return register_infer_layer_l1_fp8_impl(layer_id, d_b_fp8, d_b_scale, nullptr, nullptr, 0, n_total, k, nullptr,
                                            n_slice, name);
  }

  void sync_active_infer_job_bg() {
    if (!prep_ws_ready.load(std::memory_order_acquire) || !prep_st || !d_dec_ka) return;
    GatewayJob job;
    bool using_infer_gw = false;
    {
      std::lock_guard<std::mutex> lk(job_mu);
      if (cur_job.valid && cur_job.cert_version == 4 && cur_job.num_ancestors > 0) {
        job = cur_job;
        using_infer_gw = false;
      } else if (infer_job.valid && infer_job.cert_version == 4 && infer_job.num_ancestors > 0) {
        job = infer_job;
        using_infer_gw = true;
      } else {
        active_infer_idx.store(-1, std::memory_order_release);
        dec_job_ready.store(false, std::memory_order_release);
        return;
      }
    }

    const int cur_idx = active_infer_idx.load(std::memory_order_relaxed);
    if (cur_idx >= 0 && dec_job_ready.load(std::memory_order_relaxed)) {
      const ActiveInferJob& cur = infer_snaps[cur_idx];
      bool same = cur.valid && cur.using_infer_gw == using_infer_gw &&
                  cur.num_ancestors == job.num_ancestors &&
                  std::memcmp(cur.header76, job.header76, 76) == 0 &&
                  std::memcmp(cur.target32_le, job.target32_le, 32) == 0;
      for (uint32_t a = 0; same && a < job.num_ancestors; ++a) {
        if (std::memcmp(cur.ancestors[a], job.ancestors[a], 108) != 0) same = false;
      }
      if (same) return;
    }

    uint8_t ka[32], b1280[32], b2048[32], b5120[32];
    pearl_v4_key_a(job.header76, ka);
    pearl_v4_compute_bound(job.target32_le, 4, 128, 1280, b1280);
    pearl_v4_compute_bound(job.target32_le, 4, 128, 2048, b2048);
    pearl_v4_compute_bound(job.target32_le, 4, 128, 5120, b5120);

    const int next_idx = (cur_idx < 0) ? 0 : ((cur_idx + 1) & (kSnapSlots - 1));
    ActiveInferJob& dst = infer_snaps[next_idx];

    // Upload both fixed-address decode keys (for captured CUDA graphs) and RCU snapshot keys on prep_st.
    PEARL_CUDA_CHECK(cudaMemcpyAsync(d_dec_ka, ka, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(d_dec_bnd_1280, b1280, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(d_dec_bnd_2048, b2048, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(d_dec_bnd_5120, b5120, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(dst.d_ka, ka, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(dst.d_bnd_1280, b1280, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(dst.d_bnd_2048, b2048, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(dst.d_bnd_5120, b5120, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaStreamSynchronize(prep_st));

    dst.valid = true;
    dst.using_infer_gw = using_infer_gw;
    dst.seq = next_active_infer_seq++;
    std::memcpy(dst.header76, job.header76, 76);
    std::memcpy(dst.target32_le, job.target32_le, 32);
    dst.num_ancestors = job.num_ancestors;
    for (uint32_t a = 0; a < job.num_ancestors && a < 4; ++a) {
      std::memcpy(dst.ancestors[a], job.ancestors[a], 108);
    }
    std::memcpy(dec_synced_hdr, job.header76, 76);
    std::memcpy(dec_synced_tgt, job.target32_le, 32);

    {
      std::lock_guard<std::mutex> lk(inf_snap_mu);
      inf_snap_job = job;
      inf_snap_using_gw = using_infer_gw;
      inf_snap_seq = dst.seq;
    }
    // Publish atomically: readers on CPU core 15 immediately observe valid keys with ZERO locks/copies!
    active_infer_idx.store(next_idx, std::memory_order_release);
    dec_job_ready.store(true, std::memory_order_release);
  }

  struct PrepBusyGuard {
    std::atomic<bool>& busy;
    std::mutex& mu;
    std::condition_variable& cv;
    PrepBusyGuard(std::atomic<bool>& b, std::mutex& m, std::condition_variable& c) : busy(b), mu(m), cv(c) {
      std::lock_guard<std::mutex> lk(mu);
      busy.store(true, std::memory_order_release);
    }
    ~PrepBusyGuard() {
      {
        std::lock_guard<std::mutex> lk(mu);
        busy.store(false, std::memory_order_release);
      }
      cv.notify_all();
    }
  };

  void wait_prep_quiesce() const {
    if (!prep_busy.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(prep_busy_mu);
    prep_busy_cv.wait(lk, [&] { return !prep_busy.load(std::memory_order_acquire); });
  }

  bool get_layer_b_ptrs(int handle, const void** b_prime_out, size_t* b_prime_bytes_out,
                        const void** b_peel_out, size_t* b_peel_bytes_out) const {
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    const InferLayer* L = layers[handle].get();
    if (!L || !L->b_ready.load(std::memory_order_acquire) || !L->d_b_prime) return false;
    if (b_prime_out) *b_prime_out = static_cast<const void*>(L->d_b_prime);
    if (b_prime_bytes_out) *b_prime_bytes_out = (size_t)L->n * (size_t)L->k;
    if (b_peel_out) *b_peel_out = static_cast<const void*>(L->d_b_peel);
    if (b_peel_bytes_out) {
      *b_peel_bytes_out = L->d_b_peel ? ((size_t)L->n * (size_t)kPeelCols * sizeof(__nv_bfloat16)) : 0ull;
    }
    return true;
  }

  void drain_infer_hit_bg() {
    if (!h_fhit || !prep_st || !d_p_bcodes) return;
    if (__atomic_load_n(&h_fhit->found, __ATOMIC_ACQUIRE) == 0u) return;

    HitRecord hit = *h_fhit;
    GatewayJob job;
    bool using_infer_gw = false;
    uint32_t anc_idx = 0;
    {
      std::lock_guard<std::mutex> lk(inf_snap_mu);
      job = inf_snap_job;
      using_infer_gw = inf_snap_using_gw;
    }

    size_t n_layers = layers_count.load(std::memory_order_acquire);
    int handle = (int)hit.layer_id;
    bool valid = job.valid && handle >= 0 && (size_t)handle < n_layers && layers[handle] != nullptr;
    if (valid) {
      InferLayer* L = layers[handle].get();
      // Match exact ancestor index for L->prepared_ancestor (critical for CUDA-graph decode hits!)
      bool anc_found = false;
      for (uint32_t a = 0; a < job.num_ancestors; ++a) {
        if (std::memcmp(L->prepared_ancestor, job.ancestors[a], 108) == 0) {
          anc_idx = a;
          anc_found = true;
          break;
        }
      }
      size_t ab = (size_t)hit.m * hit.k;
      size_t asc = (size_t)hit.m * (hit.k / 8);
      size_t bb = (size_t)L->n * L->k;
      size_t bsc = (size_t)L->n * (L->k / 8);
      if (anc_found && ab > 0 && ab <= inf_max_mk &&
          (int)hit.n == L->n && (int)hit.k == L->k && L->src_l1_fp8 && L->src_ue8m0) {
        std::lock_guard<std::mutex> p_lk(prep_st_mu);
        if (bb <= prep_max_nk) {
          PrepBusyGuard p_guard(prep_busy, prep_busy_mu, prep_busy_cv);
          hits_found.fetch_add(1, std::memory_order_relaxed);
          PendingHit ph;
          ph.job = job;
          ph.is_v3 = false;
          ph.ancestor_index = anc_idx;
          ph.hit = hit;
          ph.is_idle = false;
          ph.from_infer_gw = using_infer_gw;
          ph.submit_gateway_addr = using_infer_gw ? cfg.infer_gateway_addr : cfg.gateway_addr;
          ph.a_codes.resize(ab);
          ph.a_scales.resize(asc);
          ph.b_codes_copy.resize(bb);
          ph.b_scales_copy.resize(bsc);
          // Re-derive bit-exact B codes/scales from immutable Mia L1 FP8 weights on prep_st (only on rare hit!)
          prequant_layer_b(L, prep_st);
          PEARL_CUDA_CHECK(cudaMemcpyAsync(ph.a_codes.data(), d_fa_snap, ab, cudaMemcpyDeviceToHost, prep_st));
          PEARL_CUDA_CHECK(cudaMemcpyAsync(ph.a_scales.data(), d_fa_scales_snap, asc * 2, cudaMemcpyDeviceToHost, prep_st));
          PEARL_CUDA_CHECK(cudaMemcpyAsync(ph.b_codes_copy.data(), d_p_bcodes, bb, cudaMemcpyDeviceToHost, prep_st));
          PEARL_CUDA_CHECK(cudaMemcpyAsync(ph.b_scales_copy.data(), d_p_bscales, bsc * 2, cudaMemcpyDeviceToHost, prep_st));
          PEARL_CUDA_CHECK(cudaStreamSynchronize(prep_st));
          {
            std::lock_guard<std::mutex> lk(hit_mu);
            if (hit_q.size() < 4) hit_q.push_back(std::move(ph));
          }
          hit_cv.notify_one();
        }
      }
    }
    __atomic_store_n(&h_fhit->found, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&h_fhit->lock, 0u, __ATOMIC_RELEASE);
  }

  bool prepare_one_layer_gpu(InferLayer* L, const GatewayJob& job, bool was_ready) {
    std::lock_guard<std::mutex> p_lk(prep_st_mu);
    const int n = L->n, k = L->k;
    if ((size_t)n > prep_max_n || (size_t)n * k > prep_max_nk || !d_p_scr || !d_p_bcodes) return false;
    PrepBusyGuard p_guard(prep_busy, prep_busy_mu, prep_busy_cv);
    if (was_ready) {
      L->b_ready.store(false, std::memory_order_release);
    }
    L->cached_anc_pack.store(0, std::memory_order_relaxed);
    std::memcpy(L->prepared_ancestor, job.ancestors[0], 108);
    uint8_t kb[32];
    pearl_v4_key_b(L->prepared_ancestor, kb);
    std::memcpy(L->key_b, kb, 32);

    // Use prep_st exclusively (NEVER default stream 0 or inference stream st!)
    PEARL_CUDA_CHECK(cudaMemcpyAsync(d_p_kb, kb, 32, cudaMemcpyHostToDevice, prep_st));
    prequant_layer_b(L, prep_st);
    launch_merkle_roots_pair_1024(d_p_bcodes, (size_t)n * k, d_p_bscales, (size_t)n * (k / 8) * 2,
                                  d_p_kb, d_p_scr, d_p_rac, d_p_ras, prep_st);
    uint8_t h_rbc[32], h_rbs[32], hb[32], sb[32], nkb[32];
    PEARL_CUDA_CHECK(cudaMemcpyAsync(h_rbc, d_p_rac, 32, cudaMemcpyDeviceToHost, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(h_rbs, d_p_ras, 32, cudaMemcpyDeviceToHost, prep_st));
    PEARL_CUDA_CHECK(cudaStreamSynchronize(prep_st));

    pearl_v4_operand_digest(h_rbc, h_rbs, kb, hb);
    pearl_v4_seed_b(hb, kb, k, 32, n, kHashId1024, 128, sb, nkb);
    std::memcpy(L->hb, hb, 32);
    std::memcpy(L->seed_b, sb, 32);
    std::memcpy(L->nk_b, nkb, 32);
    PEARL_CUDA_CHECK(cudaMemcpyAsync(L->d_hb, hb, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(L->d_seed_b, sb, 32, cudaMemcpyHostToDevice, prep_st));
    PEARL_CUDA_CHECK(cudaMemcpyAsync(L->d_nk_b, nkb, 32, cudaMemcpyHostToDevice, prep_st));
    launch_generate_noise_lines(L->d_nk_b, 0, 1, L->d_f_a, k, prep_st);
    launch_generate_noise_lines(L->d_nk_b, 1, 1, L->d_f_b, k, prep_st, L->d_f_b_t);
    launch_noisy_quant(d_p_bcodes, d_p_bscales, d_p_bssq, d_p_bamax, L->d_nk_b, 1,
                       L->d_f_b, L->d_f_a, L->d_b_prime, nullptr, L->d_inv_alpha_b, L->d_b_peel, n, k, prep_st);
    PEARL_CUDA_CHECK(cudaStreamSynchronize(prep_st));
    L->b_ready.store(true, std::memory_order_release);
    return true;
  }

  void prepare_infer_layers_bg() {
    size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (n_layers == 0 || !prep_ws_ready.load(std::memory_order_acquire) || !prep_st) return;

    GatewayJob job;
    {
      std::lock_guard<std::mutex> lk(job_mu);
      if (cur_job.valid && cur_job.cert_version == 4 && cur_job.num_ancestors > 0) {
        job = cur_job;
      } else if (infer_job.valid && infer_job.cert_version == 4 && infer_job.num_ancestors > 0) {
        job = infer_job;
      } else {
        return;
      }
    }

    int newly_prepared = 0;
    for (size_t i = 0; i < n_layers && !stop_flag.load(); ++i) {
      InferLayer* L = layers[i].get();
      if (!L || !L->src_l1_fp8 || !L->src_ue8m0) continue;
      const bool was_ready = L->b_ready.load(std::memory_order_acquire);
      uint32_t anc_idx = UINT32_MAX;
      if (was_ready) {
        for (uint32_t a = 0; a < job.num_ancestors; ++a) {
          if (std::memcmp(L->prepared_ancestor, job.ancestors[a], 108) == 0) {
            anc_idx = a;
            break;
          }
        }
        // Fresh (anc_idx 0 or 1): still valid for >= 3 blocks, leave untouched.
        if (anc_idx < 2) continue;
      }
      // Yield B-prep whenever live inference is active or recently active:
      // - Initial startup warmup (!was_ready): yield only during active inference (< 0.25 s).
      // - Expired layer (was_ready && anc_idx == UINT32_MAX): require >= 0.60 s quiet gap between
      //   requests and cap to 16 layers/tick (~20 ms on prep_st) so continuous workloads stay mined
      //   without colliding with active prefill/decode.
      // - Proactive refresh (was_ready && anc_idx >= 2, still valid for 1-2 blocks): only refresh
      //   during true quiet idle (>= 3.0 s), capped at 8 layers/tick, so idle gaps keep all 130
      //   layers ahead of expiry with zero user impact.
      const bool is_proactive = was_ready && anc_idx != UINT32_MAX;
      {
        const double tnow = now_s();
        sync_infer_activity_ts(tnow);
        const double idle_s = tnow - last_infer_call_s.load(std::memory_order_acquire);
        const double min_idle_s = !was_ready ? 0.25 : (is_proactive ? 3.0 : 0.60);
        if (infer_in_flight.load(std::memory_order_acquire) > 0) break;
        if (idle_s < min_idle_s) {
          if (is_proactive) continue;
          break;
        }
        const int max_per_tick = !was_ready ? 1000 : (is_proactive ? 8 : 16);
        if (newly_prepared >= max_per_tick) {
          if (is_proactive) continue;
          break;
        }
      }
      if (prepare_one_layer_gpu(L, job, was_ready)) {
        ++newly_prepared;
      }
    }
    if (newly_prepared > 0 && cfg.rank == 0) {
      size_t ready_cnt = 0;
      for (size_t i = 0; i < n_layers; ++i) {
        if (layers[i] && layers[i]->b_ready.load(std::memory_order_relaxed)) ++ready_cnt;
      }
      if (!infer_prep_logged || ready_cnt == n_layers) {
        infer_prep_logged = true;
        std::printf("pearl[rank 0]: prepared +%d (%zu/%zu) VRAM-slim FP8 infer layers on background stream (prefill + decode ready)\n",
                    newly_prepared, ready_cnt, n_layers);
      }
    }
  }

  struct InFlightGuard {
    std::atomic<int>& cnt;
    std::atomic<uint64_t>& gen;
    InFlightGuard(std::atomic<int>& c, std::atomic<uint64_t>& g) : cnt(c), gen(g) {
      cnt.fetch_add(1, std::memory_order_acq_rel);
    }
    ~InFlightGuard() {
      gen.fetch_add(1, std::memory_order_release);
      cnt.fetch_sub(1, std::memory_order_acq_rel);
    }
  };

  inline const ActiveInferJob* load_active_infer_job() const {
    const int idx = active_infer_idx.load(std::memory_order_acquire);
    if (idx < 0) return nullptr;
    const ActiveInferJob* snap = &infer_snaps[idx];
    return snap->valid ? snap : nullptr;
  }

  static inline uint32_t lookup_anc_idx_fast(InferLayer* L, const ActiveInferJob* snap) {
    const uint64_t seq = snap->seq;
    const uint64_t pack = L->cached_anc_pack.load(std::memory_order_relaxed);
    if ((pack >> 4) == seq) {
      const uint32_t c = uint32_t(pack & 0xFu);
      return (c < 4u) ? c : UINT32_MAX;
    }
    uint32_t found = 0xFu;
    for (uint32_t a = 0; a < snap->num_ancestors; ++a) {
      if (std::memcmp(L->prepared_ancestor, snap->ancestors[a], 108) == 0) {
        found = a;
        break;
      }
    }
    L->cached_anc_pack.store((seq << 4) | uint64_t(found), std::memory_order_relaxed);
    return (found < 4u) ? found : UINT32_MAX;
  }

  inline const uint32_t* resolve_infer_bound(const ActiveInferJob* snap, int k, cudaStream_t st) {
    if (k == 1280) return snap->d_bnd_1280;
    if (k == 2048) return snap->d_bnd_2048;
    if (k == 5120) return snap->d_bnd_5120;
    if (inf_fallback_bnd_seq != snap->seq || inf_fallback_bnd_k != k) {
      pearl_v4_compute_bound(snap->target32_le, 4, 128, k, h_fbnd_pinned);
      PEARL_CUDA_CHECK(cudaMemcpyAsync(d_fbnd, h_fbnd_pinned, 32, cudaMemcpyHostToDevice, st));
      inf_fallback_bnd_seq = snap->seq;
      inf_fallback_bnd_k = k;
    }
    return d_fbnd;
  }

  bool try_infer_gemm_impl(int handle, const __nv_bfloat16* d_x_bf16,
                           const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                           __nv_bfloat16* d_out_bf16, int m, cudaStream_t st, bool reuse_prev_a,
                           const __nv_bfloat16* d_sum3_part = nullptr, size_t sum3_slot = 0,
                           __nv_bfloat16* d_out_1 = nullptr, int split_n = 0,
                           bool is_prefill = true) {
    // STRICTLY ZERO-SYNC, ZERO-ALLOC, ZERO-LOCK, ZERO-SYSCALL HOT PATH!
    if (!cfg.enabled || !cfg.infer_mine || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0]) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    const int min_m = is_prefill ? cfg.infer_min_m : 4;
    if (m < min_m || (m % 4) != 0) return false;

    const ActiveInferJob* snap = load_active_infer_job();
    if (!snap) return false;

    InferLayer* L = layers[handle].get();
    if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;

    const int n = L->n, k = L->k;
    if ((size_t)m > inf_max_m || (size_t)m * (size_t)k > inf_max_mk) return false;

    InFlightGuard guard(infer_in_flight, infer_activity_gen);
    if (!L->b_ready.load(std::memory_order_acquire)) return false;
    if (lookup_anc_idx_fast(L, snap) == UINT32_MAX) return false;

    const uint32_t* const d_ka = snap->d_ka;
    const uint32_t* const d_bnd = resolve_infer_bound(snap, k, st);

    const void* x_key = d_x_bf16 ? static_cast<const void*>(d_x_bf16) : static_cast<const void*>(d_x_fp8);
    const size_t ab = (size_t)m * (size_t)k, asc = (size_t)m * (size_t)(k >> 3);
    const bool a_reused = reuse_prev_a && inf_prev_x == x_key && inf_prev_m == m &&
                          inf_prev_k == k && inf_prev_seq == snap->seq;
    if (!a_reused) {
      if (d_x_bf16) {
        launch_prequant_bf16(d_x_bf16, d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], m, k, st);
        launch_merkle_roots_pair_1024(d_fa_codes[0], ab, d_fa_scales[0], asc * 2, d_ka, d_fscr[0],
                                      d_frac[0], d_fras[0], st,
                                      L->d_seed_b, (uint32_t)m, kHashId1024, 4, d_fak[0]);
      } else {
        // Track C1 + Track 2: Fused row-FP8 prequant + SMEM Blake3 leaves + multi-level Merkle + fused finalize_a_keys!
        launch_prequant_row_fp8_merkle(d_x_fp8, d_x_ue8m0, d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                       d_ka, d_fscr[0], d_frac[0], d_fras[0], m, k, st,
                                       L->d_seed_b, kHashId1024, 4, d_fak[0]);
      }
      inf_prev_x = x_key;
      inf_prev_m = m;
      inf_prev_k = k;
      inf_prev_seq = snap->seq;
    } else {
      launch_finalize_a_keys(d_frac[0], d_fras[0], d_ka, L->d_seed_b, m, kHashId1024, 4, d_fak[0], st);
    }
    launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                       L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, k, st,
                       /*f_other_tiled_t=*/true);
    // Pass handle (not L->layer_id) so drain_infer_hit_bg() resolves exact layer!
    launch_infer_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel, d_fa_inva[0], L->d_inv_alpha_b,
                            d_out_bf16, m, n, k, d_fak[0], L->d_hb, d_bnd,
                            uint32_t(infer_nonce++), uint32_t(handle), h_fhit,
                            d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st,
                            d_sum3_part, sum3_slot, nullptr, d_out_1, split_n);

    infer_calls.fetch_add(1, std::memory_order_relaxed);
    const double inf_tf = 2.0 * double(m) * double(n) * double(k) * 1e-12;
    infer_tflops_done.store(infer_tflops_done.load(std::memory_order_relaxed) + inf_tf, std::memory_order_relaxed);
    return true;
  }

  bool try_infer_gemm_fp8_shared_a_batch(const int* handles, __nv_bfloat16* const* d_outs, int count,
                                         const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                         int m, cudaStream_t st) {
    // STRICTLY ZERO-SYNC, ZERO-ALLOC, ZERO-LOCK, ZERO-SYSCALL 2-STREAM PING-PONG SHARED-A BATCH!
    static constexpr int kMaxBatch = 16;
    if (count <= 0 || count > kMaxBatch || !handles || !d_outs || !d_x_fp8 || !d_x_ue8m0) return false;
    if (count == 1) {
      return try_infer_gemm_impl(handles[0], nullptr, d_x_fp8, d_x_ue8m0, d_outs[0], m, st, false);
    }
    if (!cfg.enabled || !cfg.infer_mine || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0]) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (m < cfg.infer_min_m || (m % 4) != 0) return false;

    const ActiveInferJob* snap = load_active_infer_job();
    if (!snap) return false;

    InFlightGuard guard(infer_in_flight, infer_activity_gen);

    InferLayer* ls[kMaxBatch];
    int k0 = 0;
    for (int s = 0; s < count; ++s) {
      const int h = handles[s];
      if (h < 0 || (size_t)h >= n_layers || !d_outs[s]) return false;
      InferLayer* L = layers[h].get();
      if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;
      if (s == 0) k0 = L->k;
      else if (L->k != k0) return false;
      if (lookup_anc_idx_fast(L, snap) == UINT32_MAX) return false;
      ls[s] = L;
    }
    if ((size_t)m > inf_max_m || (size_t)m * (size_t)k0 > inf_max_mk) return false;

    const uint32_t* const d_ka = snap->d_ka;
    const uint32_t* const d_bnd = resolve_infer_bound(snap, k0, st);

    // Compute prequant + dual Merkle roots + slice-0 finalize_a_keys ONCE into slot 0 on `st`
    launch_prequant_row_fp8_merkle(d_x_fp8, d_x_ue8m0, d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                   d_ka, d_fscr[0], d_frac[0], d_fras[0], m, k0, st,
                                   ls[0]->d_seed_b, kHashId1024, 4, d_fak[0]);
    inf_prev_x = static_cast<const void*>(d_x_fp8);
    inf_prev_m = m;
    inf_prev_k = k0;
    inf_prev_seq = snap->seq;

    double batch_tf = 0.0;
    // Shape-aware 2-stream overlap policy (PEARL_INFER_OVERLAP: 0=off, 1=smart, 2=force all):
    //   - m <= 1024: enable 2-stream overlap for all multi-slice ops (+8% to +32% wins on GB10).
    //   - m > 1024: use 1-stream serial by default (avoids L2 thrashing & warp preemption on GB10,
    //               saving -40 to -55 ms on 92K) unless user explicitly forces PEARL_INFER_PREP_HIPRIO=1!
    bool do_overlap = false;
    cudaStream_t p_st = (cfg.infer_prep_hiprio && infer_prep_hi_st) ? infer_prep_hi_st : infer_prep_st;
    if (p_st) {
      if (cfg.infer_overlap >= 2) {
        do_overlap = true;
      } else if (cfg.infer_overlap == 1) {
        do_overlap = (m <= 1024) || cfg.infer_prep_hiprio;
      }
    }
    if (do_overlap) {
      // Signal p_st that shared base A (codes/scales/stats/roots) and d_ka/d_bnd are ready
      PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_a_base, st));

      // Slice 0 noisy_quant runs directly on `st` into slot 0 (finalize_a_keys already fused above!)
      launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                         ls[0]->d_f_a, ls[0]->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, k0, st,
                         /*f_other_tiled_t=*/true);

      for (int s = 0; s < count; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        InferLayer* L = ls[s];
        if (s > 0) {
          PEARL_CUDA_CHECK(cudaStreamWaitEvent(st, ev_inf_a_ready[cur], 0));
        }
        launch_infer_gemm_sm121(d_fa_prime[cur], L->d_b_prime, d_fa_peel[cur], L->d_b_peel,
                                d_fa_inva[cur], L->d_inv_alpha_b, d_outs[s], m, L->n, k0,
                                d_fak[cur], L->d_hb, d_bnd,
                                uint32_t(infer_nonce++), uint32_t(handles[s]), h_fhit,
                                d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st,
                                nullptr, 0, nullptr);
        batch_tf += 2.0 * double(m) * double(L->n) * double(k0) * 1e-12;
        if (s + 2 < count) {
          PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_gemm_done[cur], st));
        }
        if (s + 1 < count) {
          InferLayer* Ln = ls[s + 1];
          if (s == 0) {
            PEARL_CUDA_CHECK(cudaStreamWaitEvent(p_st, ev_inf_a_base, 0));
          } else {
            PEARL_CUDA_CHECK(cudaStreamWaitEvent(p_st, ev_inf_gemm_done[nxt], 0));
          }
          launch_finalize_a_keys(d_frac[0], d_fras[0], d_ka, Ln->d_seed_b, m, kHashId1024, 4, d_fak[nxt], p_st);
          launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[nxt]->noise_key_a, 0,
                             Ln->d_f_a, Ln->d_f_b_t, d_fa_prime[nxt], nullptr, d_fa_inva[nxt], d_fa_peel[nxt],
                             m, k0, p_st, /*f_other_tiled_t=*/true);
          PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_a_ready[nxt], p_st));
        }
      }
    } else {
      // Serial fallback when PEARL_INFER_OVERLAP=0 (for clean A/B benchmarking)
      for (int s = 0; s < count; ++s) {
        InferLayer* L = ls[s];
        if (s > 0) {
          launch_finalize_a_keys(d_frac[0], d_fras[0], d_ka, L->d_seed_b, m, kHashId1024, 4, d_fak[0], st);
        }
        launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                           L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, k0, st,
                           /*f_other_tiled_t=*/true);
        launch_infer_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                                d_fa_inva[0], L->d_inv_alpha_b, d_outs[s], m, L->n, k0,
                                d_fak[0], L->d_hb, d_bnd,
                                uint32_t(infer_nonce++), uint32_t(handles[s]), h_fhit,
                                d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st,
                                nullptr, 0, nullptr);
        batch_tf += 2.0 * double(m) * double(L->n) * double(k0) * 1e-12;
      }
    }

    infer_calls.fetch_add(uint64_t(count), std::memory_order_relaxed);
    infer_tflops_done.store(infer_tflops_done.load(std::memory_order_relaxed) + batch_tf, std::memory_order_relaxed);
    return true;
  }

  bool try_infer_gemm_fp8_pipelined(const PearlRuntime::InferFp8Slice* slices, int count, int m, cudaStream_t st) {
    // STRICTLY ZERO-SYNC, ZERO-ALLOC, ZERO-LOCK, ZERO-SYSCALL 2-STREAM PING-PONG INDEPENDENT-A BATCH!
    static constexpr int kMaxBatch = 16;
    if (count <= 0 || count > kMaxBatch || !slices) return false;
    if (count == 1) {
      return try_infer_gemm_impl(slices[0].handle, nullptr, slices[0].d_x_fp8, slices[0].d_x_ue8m0,
                                 slices[0].d_out_bf16, m, st, false, slices[0].d_sum3_part, slices[0].sum3_slot);
    }
    if (!cfg.enabled || !cfg.infer_mine || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0]) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (m < cfg.infer_min_m || (m % 4) != 0) return false;

    const ActiveInferJob* snap = load_active_infer_job();
    if (!snap) return false;

    InFlightGuard guard(infer_in_flight, infer_activity_gen);

    InferLayer* ls[kMaxBatch];
    const uint32_t* d_bnds[kMaxBatch];
    bool has_mixed_nonstd_k = false;
    int nonstd_k = 0;
    for (int s = 0; s < count; ++s) {
      const auto& sl = slices[s];
      if (sl.handle < 0 || (size_t)sl.handle >= n_layers || !sl.d_x_fp8 || !sl.d_x_ue8m0 || !sl.d_out_bf16) {
        return false;
      }
      InferLayer* L = layers[sl.handle].get();
      if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;
      if ((size_t)m > inf_max_m || (size_t)m * (size_t)L->k > inf_max_mk) return false;
      if (lookup_anc_idx_fast(L, snap) == UINT32_MAX) return false;
      ls[s] = L;
      if (L->k != 1280 && L->k != 2048 && L->k != 5120) {
        if (nonstd_k == 0) nonstd_k = L->k;
        else if (nonstd_k != L->k) has_mixed_nonstd_k = true;
      }
    }

    const uint32_t* const d_ka = snap->d_ka;
    // Invalidate shared-A cache since independent-A batch overwrites slot 0 and slot 1.
    inf_prev_x = nullptr;

    double batch_tf = 0.0;
    // Shape-aware 2-stream overlap policy (PEARL_INFER_OVERLAP: 0=off, 1=smart, 2=force all):
    //   ALWAYS uses normal-priority infer_prep_st (2-st(norm), NEVER hiprio!) for wo_b 3x/4x sum4
    //   so A-prep fills tail-wave SM bubbles without preempting active TMA GEMM warps!
    bool do_overlap = false;
    if (infer_prep_st && !has_mixed_nonstd_k) {
      if (cfg.infer_overlap >= 1) {
        do_overlap = true;
      }
    }
    if (do_overlap) {
      for (int s = 0; s < count; ++s) {
        d_bnds[s] = resolve_infer_bound(snap, ls[s]->k, st);
      }
      // All slice inputs are already materialized on `st` before entry; signal infer_prep_st immediately!
      PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_a_base, st));

      // Slice 0 full A-prep on `st` into slot 0 (fused Merkle+finalize_a_keys + zero-gather d_f_b_t!)
      {
        InferLayer* L0 = ls[0];
        launch_prequant_row_fp8_merkle(slices[0].d_x_fp8, slices[0].d_x_ue8m0,
                                       d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                       d_ka, d_fscr[0], d_frac[0], d_fras[0], m, L0->k, st,
                                       L0->d_seed_b, kHashId1024, 4, d_fak[0]);
        launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                           L0->d_f_a, L0->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, L0->k, st,
                           /*f_other_tiled_t=*/true);
      }

      for (int s = 0; s < count; ++s) {
        const int cur = s & 1;
        const int nxt = cur ^ 1;
        InferLayer* L = ls[s];
        const auto& sl = slices[s];
        if (s > 0) {
          PEARL_CUDA_CHECK(cudaStreamWaitEvent(st, ev_inf_a_ready[cur], 0));
        }
        launch_infer_gemm_sm121(d_fa_prime[cur], L->d_b_prime, d_fa_peel[cur], L->d_b_peel,
                                d_fa_inva[cur], L->d_inv_alpha_b, sl.d_out_bf16, m, L->n, L->k,
                                d_fak[cur], L->d_hb, d_bnds[s],
                                uint32_t(infer_nonce++), uint32_t(sl.handle), h_fhit,
                                d_fa_snap, d_fa_codes[cur], d_fa_scales_snap, d_fa_scales[cur], st,
                                sl.d_sum3_part, sl.sum3_slot, nullptr);
        batch_tf += 2.0 * double(m) * double(L->n) * double(L->k) * 1e-12;
        if (s + 2 < count) {
          PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_gemm_done[cur], st));
        }
        if (s + 1 < count) {
          InferLayer* Ln = ls[s + 1];
          const auto& sln = slices[s + 1];
          if (s == 0) {
            PEARL_CUDA_CHECK(cudaStreamWaitEvent(infer_prep_st, ev_inf_a_base, 0));
          } else {
            PEARL_CUDA_CHECK(cudaStreamWaitEvent(infer_prep_st, ev_inf_gemm_done[nxt], 0));
          }
          launch_prequant_row_fp8_merkle(sln.d_x_fp8, sln.d_x_ue8m0,
                                         d_fa_codes[nxt], d_fa_scales[nxt], d_fa_ssq[nxt], d_fa_amax[nxt],
                                         d_ka, d_fscr[nxt], d_frac[nxt], d_fras[nxt], m, Ln->k, infer_prep_st,
                                         Ln->d_seed_b, kHashId1024, 4, d_fak[nxt]);
          launch_noisy_quant(d_fa_codes[nxt], d_fa_scales[nxt], d_fa_ssq[nxt], d_fa_amax[nxt],
                             d_fak[nxt]->noise_key_a, 0, Ln->d_f_a, Ln->d_f_b_t,
                             d_fa_prime[nxt], nullptr, d_fa_inva[nxt], d_fa_peel[nxt], m, Ln->k, infer_prep_st,
                             /*f_other_tiled_t=*/true);
          PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_a_ready[nxt], infer_prep_st));
        }
      }
    } else {
      // Serial fallback when PEARL_INFER_OVERLAP=0 or mixed non-standard K
      for (int s = 0; s < count; ++s) {
        InferLayer* L = ls[s];
        const auto& sl = slices[s];
        const uint32_t* const d_bnd = resolve_infer_bound(snap, L->k, st);
        launch_prequant_row_fp8_merkle(sl.d_x_fp8, sl.d_x_ue8m0,
                                       d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                       d_ka, d_fscr[0], d_frac[0], d_fras[0], m, L->k, st,
                                       L->d_seed_b, kHashId1024, 4, d_fak[0]);
        launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                           L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, L->k, st,
                           /*f_other_tiled_t=*/true);
        launch_infer_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                                d_fa_inva[0], L->d_inv_alpha_b, sl.d_out_bf16, m, L->n, L->k,
                                d_fak[0], L->d_hb, d_bnd,
                                uint32_t(infer_nonce++), uint32_t(sl.handle), h_fhit,
                                d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st,
                                sl.d_sum3_part, sl.sum3_slot, nullptr);
        batch_tf += 2.0 * double(m) * double(L->n) * double(L->k) * 1e-12;
      }
    }

    infer_calls.fetch_add(uint64_t(count), std::memory_order_relaxed);
    infer_tflops_done.store(infer_tflops_done.load(std::memory_order_relaxed) + batch_tf, std::memory_order_relaxed);
    return true;
  }

  bool try_infer_gemm(int handle, const __nv_bfloat16* d_x_bf16, __nv_bfloat16* d_out_bf16,
                      int m, cudaStream_t st, bool reuse_prev_a = false) {
    return try_infer_gemm_impl(handle, d_x_bf16, nullptr, nullptr, d_out_bf16, m, st, reuse_prev_a);
  }

  bool try_infer_gemm_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                          __nv_bfloat16* d_out_bf16, int m, cudaStream_t st, bool reuse_prev_a = false) {
    return try_infer_gemm_impl(handle, nullptr, d_x_fp8, d_x_ue8m0, d_out_bf16, m, st, reuse_prev_a);
  }

  bool try_infer_gemm_fp8_sum4(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                               __nv_bfloat16* d_out_bf16, int m,
                               const __nv_bfloat16* d_sum3_part, size_t sum3_slot, cudaStream_t st) {
    return try_infer_gemm_impl(handle, nullptr, d_x_fp8, d_x_ue8m0, d_out_bf16, m, st, false,
                               d_sum3_part, sum3_slot);
  }

  bool try_infer_gemm_fp8_split2(int handle, const uint8_t* d_a_fp8, const uint8_t* d_a_ue8m0,
                                 __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                 int split_n, int m, int n, int k, cudaStream_t st,
                                 bool is_prefill = true) {
    if (!cfg.enabled || !cfg.infer_mine || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0]) return false;
    if (!d_a_fp8 || !d_a_ue8m0 || !d_out_0 || !d_out_1) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    const int min_m = is_prefill ? cfg.infer_min_m : 4;
    if (m < min_m || (m % 4) != 0) return false;
    // split_n must be a multiple of BN=128 so each CTA writes purely to d_out_0 (stride split_n)
    // or d_out_1 (stride n - split_n, offset col - split_n) with zero cross-boundary branching!
    if (split_n <= 0 || split_n >= n || (split_n % 128) != 0 || (n % 128) != 0) return false;

    const InferLayer* L = layers[handle].get();
    if (!L || L->n != n || L->k != k) return false;
    if (L->n_split > 0 && L->n_split != split_n) return false;

    return try_infer_gemm_impl(handle, nullptr, d_a_fp8, d_a_ue8m0, d_out_0, m, st, false,
                               nullptr, 0, d_out_1, split_n, is_prefill);
  }

  bool try_infer_gemm_split4_impl(int handle, const __nv_bfloat16* d_x_bf16,
                                  const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                  __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                  __nv_bfloat16* d_out_2, __nv_bfloat16* d_out_3,
                                  int split_stride, int out_ld_per_slice,
                                  int m, cudaStream_t st, bool is_prefill = true) {
    // STRICTLY ZERO-SYNC, ZERO-ALLOC, ZERO-LOCK, ZERO-SYSCALL HOT PATH (1 A-prep + 1 NQ + 1 TMA split4 GEMM)!
    if (!cfg.enabled || !cfg.infer_mine || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0]) return false;
    if ((!d_x_bf16 && (!d_x_fp8 || !d_x_ue8m0)) || !d_out_0 || !d_out_1 || !d_out_2 || !d_out_3) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    const int min_m = is_prefill ? cfg.infer_min_m : 4;
    if (m < min_m || (m % 4) != 0) return false;

    const ActiveInferJob* snap = load_active_infer_job();
    if (!snap) return false;

    InferLayer* L = layers[handle].get();
    if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;

    const int n = L->n, k = L->k;
    const int stride = (split_stride > 0) ? split_stride : L->split_stride;
    if (stride <= 0 || (stride % 128) != 0 || n != 4 * stride) return false;
    const int ld = (out_ld_per_slice > 0) ? out_ld_per_slice : stride;
    if (ld < stride) return false;
    if ((size_t)m > inf_max_m || (size_t)m * (size_t)k > inf_max_mk) return false;

    InFlightGuard guard(infer_in_flight, infer_activity_gen);
    if (!L->b_ready.load(std::memory_order_acquire)) return false;
    if (lookup_anc_idx_fast(L, snap) == UINT32_MAX) return false;

    const uint32_t* const d_ka = snap->d_ka;
    const uint32_t* const d_bnd = resolve_infer_bound(snap, k, st);

    const void* x_key = d_x_bf16 ? static_cast<const void*>(d_x_bf16) : static_cast<const void*>(d_x_fp8);
    const size_t ab = (size_t)m * (size_t)k, asc = (size_t)m * (size_t)(k >> 3);
    if (d_x_bf16) {
      launch_prequant_bf16(d_x_bf16, d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], m, k, st);
      launch_merkle_roots_pair_1024(d_fa_codes[0], ab, d_fa_scales[0], asc * 2, d_ka, d_fscr[0],
                                    d_frac[0], d_fras[0], st,
                                    L->d_seed_b, (uint32_t)m, kHashId1024, 4, d_fak[0]);
    } else {
      launch_prequant_row_fp8_merkle(d_x_fp8, d_x_ue8m0, d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                     d_ka, d_fscr[0], d_frac[0], d_fras[0], m, k, st,
                                     L->d_seed_b, kHashId1024, 4, d_fak[0]);
    }
    inf_prev_x = x_key;
    inf_prev_m = m;
    inf_prev_k = k;
    inf_prev_seq = snap->seq;

    launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                       L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, k, st,
                       /*f_other_tiled_t=*/true);
    launch_infer_gemm_sm121_split4(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                                   d_fa_inva[0], L->d_inv_alpha_b,
                                   d_out_0, d_out_1, d_out_2, d_out_3,
                                   stride, ld, m, n, k,
                                   d_fak[0], L->d_hb, d_bnd,
                                   uint32_t(infer_nonce++), uint32_t(handle), h_fhit,
                                   d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st, nullptr);

    infer_calls.fetch_add(1, std::memory_order_relaxed);
    const double inf_tf = 2.0 * double(m) * double(n) * double(k) * 1e-12;
    infer_tflops_done.store(infer_tflops_done.load(std::memory_order_relaxed) + inf_tf, std::memory_order_relaxed);
    return true;
  }

  bool try_infer_gemm_fp8_swiglu(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                 __nv_bfloat16* d_tmp_bf16, uint8_t* d_hq, uint8_t* d_hs,
                                 int m, cudaStream_t st) {
    // STRICTLY ZERO-SYNC, ZERO-ALLOC, ZERO-LOCK HOT PATH: runs concatenated [w1; w3] Pearl V4 GEMM + SwiGLU + act_quant!
    // When m > max_chunk (nchunks >= 2), pipelines chunk ci+1 A-prep on infer_prep_st with chunk ci GEMM+SwiGLU on st!
    if (!cfg.enabled || !cfg.infer_mine || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0]) return false;
    if (!d_x_fp8 || !d_x_ue8m0 || !d_tmp_bf16 || !d_hq || !d_hs) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    if (m < cfg.infer_min_m || (m % 4) != 0) return false;

    const ActiveInferJob* snap = load_active_infer_job();
    if (!snap) return false;

    InferLayer* L = layers[handle].get();
    if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;
    const int n_inter = L->n_split;
    const int n = L->n;
    const int k = L->k;
    if (n_inter <= 0 || n != 2 * n_inter || (n_inter % 32) != 0) return false;

    // Pre-validate balanced chunk sizes so large M (e.g. 4096..12288) fits inside existing inf_max_mk (ZERO extra VRAM)
    const size_t max_rows_cap = std::min<size_t>(inf_max_m, inf_max_mk / (size_t)k);
    const int max_chunk = (int)(max_rows_cap & ~size_t(3));
    if (max_chunk < std::max(4, cfg.infer_min_m)) return false;
    const int split_cap = (max_chunk >= 8) ? (max_chunk - 4) : max_chunk;
    const int nchunks = (m <= max_chunk) ? 1 : ((m + split_cap - 1) / split_cap);
    for (int ci = 0; ci < nchunks; ++ci) {
      const int off = (ci == 0) ? 0 : (((ci * m) / nchunks) & ~3);
      const int end = (ci + 1 == nchunks) ? m : ((((ci + 1) * m) / nchunks) & ~3);
      const int cm = end - off;
      if (cm < cfg.infer_min_m || cm > max_chunk || (cm % 4) != 0) return false;
    }

    InFlightGuard guard(infer_in_flight, infer_activity_gen);
    if (!L->b_ready.load(std::memory_order_acquire)) return false;
    if (lookup_anc_idx_fast(L, snap) == UINT32_MAX) return false;

    const uint32_t* const d_ka = snap->d_ka;
    const uint32_t* const d_bnd = resolve_infer_bound(snap, k, st);
    inf_prev_x = nullptr;

    auto chunk_bounds = [&](int ci, int& off, int& cm) {
      off = (ci == 0) ? 0 : (((ci * m) / nchunks) & ~3);
      const int end = (ci + 1 == nchunks) ? m : ((((ci + 1) * m) / nchunks) & ~3);
      cm = end - off;
    };

    const bool do_swiglu_ov = (nchunks >= 2 && infer_prep_st) &&
                              (cfg.infer_overlap >= 2 ||
                               (cfg.infer_overlap == 1 && ((m / nchunks) <= 1024 || nchunks >= 4)));
    if (do_swiglu_ov) {
      PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_a_base, st));
      int off0 = 0, cm0 = 0;
      chunk_bounds(0, off0, cm0);
      launch_prequant_row_fp8_merkle(d_x_fp8 + (size_t)off0 * (size_t)k,
                                     d_x_ue8m0 + (size_t)off0 * (size_t)(k >> 5),
                                     d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                     d_ka, d_fscr[0], d_frac[0], d_fras[0], cm0, k, st,
                                     L->d_seed_b, kHashId1024, 4, d_fak[0]);
      launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                         L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], cm0, k, st,
                         /*f_other_tiled_t=*/true);

      for (int ci = 0; ci < nchunks; ++ci) {
        const int cur = ci & 1;
        const int nxt = cur ^ 1;
        int off = 0, cm = 0;
        chunk_bounds(ci, off, cm);
        if (ci > 0) {
          PEARL_CUDA_CHECK(cudaStreamWaitEvent(st, ev_inf_a_ready[cur], 0));
        }
        launch_infer_gemm_sm121(d_fa_prime[cur], L->d_b_prime, d_fa_peel[cur], L->d_b_peel,
                                d_fa_inva[cur], L->d_inv_alpha_b, d_tmp_bf16, cm, n, k,
                                d_fak[cur], L->d_hb, d_bnd,
                                uint32_t(infer_nonce++), uint32_t(handle), h_fhit,
                                d_fa_snap, d_fa_codes[cur], d_fa_scales_snap, d_fa_scales[cur], st,
                                nullptr, 0, nullptr);
        if (ci + 2 < nchunks) {
          PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_gemm_done[cur], st));
        }
        launch_swiglu_act_quant_bf16_to_fp8(d_tmp_bf16,
                                            d_hq + (size_t)off * (size_t)n_inter,
                                            d_hs + (size_t)off * (size_t)(n_inter >> 5),
                                            cm, n_inter, st);
        if (ci + 1 < nchunks) {
          int offn = 0, cmn = 0;
          chunk_bounds(ci + 1, offn, cmn);
          if (ci == 0) {
            PEARL_CUDA_CHECK(cudaStreamWaitEvent(infer_prep_st, ev_inf_a_base, 0));
          } else {
            PEARL_CUDA_CHECK(cudaStreamWaitEvent(infer_prep_st, ev_inf_gemm_done[nxt], 0));
          }
          launch_prequant_row_fp8_merkle(d_x_fp8 + (size_t)offn * (size_t)k,
                                         d_x_ue8m0 + (size_t)offn * (size_t)(k >> 5),
                                         d_fa_codes[nxt], d_fa_scales[nxt], d_fa_ssq[nxt], d_fa_amax[nxt],
                                         d_ka, d_fscr[nxt], d_frac[nxt], d_fras[nxt], cmn, k, infer_prep_st,
                                         L->d_seed_b, kHashId1024, 4, d_fak[nxt]);
          launch_noisy_quant(d_fa_codes[nxt], d_fa_scales[nxt], d_fa_ssq[nxt], d_fa_amax[nxt],
                             d_fak[nxt]->noise_key_a, 0, L->d_f_a, L->d_f_b_t,
                             d_fa_prime[nxt], nullptr, d_fa_inva[nxt], d_fa_peel[nxt], cmn, k, infer_prep_st,
                             /*f_other_tiled_t=*/true);
          PEARL_CUDA_CHECK(cudaEventRecord(ev_inf_a_ready[nxt], infer_prep_st));
        }
      }
    } else {
      for (int ci = 0; ci < nchunks; ++ci) {
        int off = 0, cm = 0;
        chunk_bounds(ci, off, cm);
        launch_prequant_row_fp8_merkle(d_x_fp8 + (size_t)off * (size_t)k,
                                       d_x_ue8m0 + (size_t)off * (size_t)(k >> 5),
                                       d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                       d_ka, d_fscr[0], d_frac[0], d_fras[0], cm, k, st,
                                       L->d_seed_b, kHashId1024, 4, d_fak[0]);
        launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                           L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], cm, k, st,
                           /*f_other_tiled_t=*/true);
        launch_infer_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                                d_fa_inva[0], L->d_inv_alpha_b, d_tmp_bf16, cm, n, k,
                                d_fak[0], L->d_hb, d_bnd,
                                uint32_t(infer_nonce++), uint32_t(handle), h_fhit,
                                d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st,
                                nullptr, 0, nullptr);
        launch_swiglu_act_quant_bf16_to_fp8(d_tmp_bf16,
                                            d_hq + (size_t)off * (size_t)n_inter,
                                            d_hs + (size_t)off * (size_t)(n_inter >> 5),
                                            cm, n_inter, st);
      }
    }

    infer_calls.fetch_add(uint64_t(nchunks), std::memory_order_relaxed);
    const double total_tf = 2.0 * double(m) * double(n) * double(k) * 1e-12;
    infer_tflops_done.store(infer_tflops_done.load(std::memory_order_relaxed) + total_tf, std::memory_order_relaxed);
    return true;
  }

  bool try_decode_gemm_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                           __nv_bfloat16* d_out_bf16, int m, cudaStream_t st) {
    // 100% CUDA-GRAPH-CAPTURABLE: zero host memcpy, zero mutexes, zero allocs, zero syncs, zero syscalls!
    if (!cfg.enabled || !cfg.infer_mine || !cfg.infer_decode || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0] || !d_dec_ka) return false;
    if (!dec_job_ready.load(std::memory_order_acquire)) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    if (m < 4 || m > cfg.infer_decode_max_m || (m % 4) != 0) return false;

    InferLayer* L = layers[handle].get();
    if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;
    if ((L->layer_id % cfg.infer_decode_stride) != 0) return false;

    const int n = L->n, k = L->k;
    if ((size_t)m > inf_max_m || (size_t)m * (size_t)k > inf_max_mk) return false;
    const uint32_t* d_bnd = (k == 1280) ? d_dec_bnd_1280
                          : (k == 2048) ? d_dec_bnd_2048
                          : (k == 5120) ? d_dec_bnd_5120
                                        : nullptr;
    if (!d_bnd) return false;

    inf_prev_x = nullptr;
    infer_activity_gen.fetch_add(1, std::memory_order_release);

    if (m <= 16 && (size_t)m * (size_t)k <= 32768ull) {
      // Track B: fused decode path (slim-L1I 256T / PDL multi-CTA A-prep with d_f_b_t + BM=16 BN=128 BK=64 decode GEMM!)
      const bool use_fb_t = (L->d_f_b_t != nullptr);
      launch_decode_prep_a_fp8(d_x_fp8, d_x_ue8m0, d_fa_codes[0], d_fa_scales[0],
                               d_dec_ka, L->d_seed_b, L->d_f_a, use_fb_t ? L->d_f_b_t : L->d_f_b,
                               d_fak[0], d_fa_prime[0], d_fa_inva[0], d_fa_peel[0], m, k, st,
                               use_fb_t, d_fscr[0], d_dec_stats);
      launch_decode_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                               d_fa_inva[0], L->d_inv_alpha_b, d_out_bf16, m, n, k,
                               d_fak[0], L->d_hb, d_bnd, uint32_t(handle), h_fhit,
                               d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0],
                               d_dec_stats, st);
    } else {
      // Wide/batch decode (m = 20..64): fused prequant-Merkle-finalize + zero-gather noisy_quant + BM=64 TMA GEMM!
      launch_prequant_row_fp8_merkle(d_x_fp8, d_x_ue8m0, d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0],
                                     d_dec_ka, d_fscr[0], d_frac[0], d_fras[0], m, k, st,
                                     L->d_seed_b, kHashId1024, 4, d_fak[0]);
      launch_noisy_quant(d_fa_codes[0], d_fa_scales[0], d_fa_ssq[0], d_fa_amax[0], d_fak[0]->noise_key_a, 0,
                         L->d_f_a, L->d_f_b_t, d_fa_prime[0], nullptr, d_fa_inva[0], d_fa_peel[0], m, k, st,
                         /*f_other_tiled_t=*/true);
      launch_infer_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                              d_fa_inva[0], L->d_inv_alpha_b, d_out_bf16, m, n, k,
                              d_fak[0], L->d_hb, d_bnd, 0u, uint32_t(handle), h_fhit,
                              d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0], st,
                              nullptr, 0, d_dec_stats);
    }
    return true;
  }

  bool try_decode_gemm_rmsnorm(int handle, const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w, float eps,
                               __nv_bfloat16* d_out_bf16, int m, cudaStream_t st) {
    // 100% CUDA-GRAPH-CAPTURABLE: fuses RMSNorm + A-prep + PDL -> decode GEMM (zero rmsnorm launch/DRAM round-trip!).
    if (!cfg.enabled || !cfg.infer_mine || !cfg.infer_decode || !infer_mine_enabled.load(std::memory_order_relaxed) || !d_fa_codes[0] || !d_dec_ka) return false;
    if (!d_x_bf16 || !d_norm_w || !dec_job_ready.load(std::memory_order_acquire)) return false;
    const size_t n_layers = layers_count.load(std::memory_order_acquire);
    if (handle < 0 || (size_t)handle >= n_layers) return false;
    if (m < 4 || m > cfg.infer_decode_max_m || m > 16 || (m % 4) != 0) return false;

    InferLayer* L = layers[handle].get();
    if (!L || !L->b_ready.load(std::memory_order_acquire)) return false;
    if ((L->layer_id % cfg.infer_decode_stride) != 0) return false;

    const int n = L->n, k = L->k;
    if ((size_t)m > inf_max_m || (size_t)m * (size_t)k > 32768ull || (size_t)m * (size_t)k > inf_max_mk) return false;
    const uint32_t* d_bnd = (k == 1280) ? d_dec_bnd_1280
                          : (k == 2048) ? d_dec_bnd_2048
                          : (k == 5120) ? d_dec_bnd_5120
                                        : nullptr;
    if (!d_bnd) return false;

    inf_prev_x = nullptr;
    infer_activity_gen.fetch_add(1, std::memory_order_release);
    const bool use_fb_t = (L->d_f_b_t != nullptr);
    launch_decode_prep_a_rmsnorm(d_x_bf16, d_norm_w, eps, d_fa_codes[0], d_fa_scales[0],
                                 d_dec_ka, L->d_seed_b, L->d_f_a, use_fb_t ? L->d_f_b_t : L->d_f_b,
                                 d_fak[0], d_fa_prime[0], d_fa_inva[0], d_fa_peel[0], m, k, st,
                                 use_fb_t, d_fscr[0], d_dec_stats);
    launch_decode_gemm_sm121(d_fa_prime[0], L->d_b_prime, d_fa_peel[0], L->d_b_peel,
                             d_fa_inva[0], L->d_inv_alpha_b, d_out_bf16, m, n, k,
                             d_fak[0], L->d_hb, d_bnd, uint32_t(handle), h_fhit,
                             d_fa_snap, d_fa_codes[0], d_fa_scales_snap, d_fa_scales[0],
                             d_dec_stats, st);
    return true;
  }

  void touch_active() {
    last_infer_call_s.store(now_s(), std::memory_order_release);
  }

  bool wait_initial_ready(double timeout_s) {
    if (!cfg.enabled || !cfg.infer_mine) return false;
    const double deadline = now_s() + timeout_s;
    while (!stop_flag.load() && now_s() < deadline) {
      size_t n_layers = layers_count.load(std::memory_order_acquire);
      if (n_layers > 0 && dec_job_ready.load(std::memory_order_acquire)) {
        size_t ready_cnt = 0;
        for (size_t i = 0; i < n_layers; ++i) {
          if (layers[i] && layers[i]->b_ready.load(std::memory_order_acquire)) ++ready_cnt;
        }
        if (ready_cnt == n_layers) return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return false;
  }

  MiningStats stats() const {
    MiningStats s;
    s.idle_iters = idle_iters.load(std::memory_order_relaxed);
    uint64_t dec_c = h_dec_stats ? __atomic_load_n(&h_dec_stats->calls, __ATOMIC_RELAXED) : 0ull;
    double dec_tf = h_dec_stats ? (double(__atomic_load_n(&h_dec_stats->total_flops, __ATOMIC_RELAXED)) * 1e-12) : 0.0;
    double pf_tf = infer_tflops_done.load(std::memory_order_relaxed);
    s.decode_calls = dec_c;
    s.infer_calls = infer_calls.load(std::memory_order_relaxed) + dec_c;
    s.idle_tflops_done = idle_tflops_done.load(std::memory_order_relaxed);
    s.prefill_tflops_done = pf_tf;
    s.decode_tflops_done = dec_tf;
    s.infer_tflops_done = pf_tf + dec_tf;
    s.total_tflops_done = s.idle_tflops_done + s.infer_tflops_done;
    s.recent_tflops_s = recent_tflops_s.load(std::memory_order_relaxed);
    s.recent_tmac_s = s.recent_tflops_s * 0.5;
    s.hits_found = hits_found.load(std::memory_order_relaxed);
    s.proofs_submitted = proofs_submitted.load(std::memory_order_relaxed);
    s.proofs_accepted = proofs_accepted.load(std::memory_order_relaxed);
    s.proofs_rejected = proofs_rejected.load(std::memory_order_relaxed);
    s.infer_proofs_submitted = infer_proofs_submitted.load(std::memory_order_relaxed);
    s.infer_proofs_accepted = infer_proofs_accepted.load(std::memory_order_relaxed);
    s.infer_proofs_rejected = infer_proofs_rejected.load(std::memory_order_relaxed);
    s.gpu_power_w = gpu_power_w.load(std::memory_order_relaxed);
    s.gpu_temp_c = gpu_temp_c.load(std::memory_order_relaxed);
    s.idle_duty = idle_duty.load(std::memory_order_relaxed);
    s.idle_watts_cap = idle_watts_cap.load(std::memory_order_relaxed);
    s.idle_power_pct = idle_power_pct.load(std::memory_order_relaxed);
    s.max_power_w = cfg.max_power_w;
    s.thermal_throttled = thermal_throttled.load(std::memory_order_relaxed);
    s.infer_mine_enabled = cfg.enabled && infer_mine_enabled.load(std::memory_order_relaxed);
    s.infer_layers_registered = static_cast<uint32_t>(layers_count.load(std::memory_order_relaxed));
    std::lock_guard<std::mutex> lk(job_mu);
    s.gateway_connected = gw_connected;
    s.cert_version = cur_job.valid ? cur_job.cert_version : 0;
    s.job_age_s = (cur_job.valid && cur_job.rx_s > 0.0) ? std::max(0.0, now_s() - cur_job.rx_s) : -1.0;
    if (cur_job.valid && cur_job.cert_version == 4) {
      s.infer_gateway_connected = gw_connected;
      s.infer_cert_version = 4;
      s.infer_network = cfg.network;
    } else {
      s.infer_gateway_connected = infer_gw_connected;
      s.infer_cert_version = infer_job.valid ? infer_job.cert_version : 0;
      s.infer_network = cfg.infer_gateway_addr.empty() ? cfg.network : cfg.infer_network;
    }
    return s;
  }
};

PearlRuntime::PearlRuntime(const RuntimeConfig& cfg) : impl_(new Impl(cfg)) {}
PearlRuntime::~PearlRuntime() { delete impl_; }
bool PearlRuntime::start() { return impl_->start(); }
void PearlRuntime::stop() { impl_->stop(); }
int PearlRuntime::run_idle_slice(cudaStream_t st, int max_iters) { return impl_->run_idle_slice(st, max_iters); }
int PearlRuntime::register_infer_layer_l1_fp8(int layer_id, const uint8_t* d_l1_fp8, const uint8_t* d_ue8m0_scales,
                                              int n, int k, cudaStream_t st) {
  return impl_->register_infer_layer_l1_fp8(layer_id, d_l1_fp8, d_ue8m0_scales, n, k, st);
}
int PearlRuntime::register_infer_layer_l1_fp8_cat2(int layer_id,
                                                   const uint8_t* d_l1_fp8_0, const uint8_t* d_ue8m0_0, int n0,
                                                   const uint8_t* d_l1_fp8_1, const uint8_t* d_ue8m0_1, int n1,
                                                   int k, cudaStream_t st) {
  return impl_->register_infer_layer_l1_fp8_cat2(layer_id, d_l1_fp8_0, d_ue8m0_0, n0, d_l1_fp8_1, d_ue8m0_1, n1, k, st);
}
int PearlRuntime::register_infer_layer_fp8_cat4(const std::string& name, const uint8_t* d_b_fp8, const uint32_t* d_b_scale,
                                                int n_total, int k, int n_slice) {
  return impl_->register_infer_layer_fp8_cat4(name, d_b_fp8, reinterpret_cast<const uint8_t*>(d_b_scale),
                                              n_total, k, n_slice);
}
int PearlRuntime::register_infer_layer_fp8_cat4(const std::string& name, const uint8_t* d_b_fp8, const uint8_t* d_b_scale,
                                                int n_total, int k, int n_slice) {
  return impl_->register_infer_layer_fp8_cat4(name, d_b_fp8, d_b_scale, n_total, k, n_slice);
}
bool PearlRuntime::try_infer_gemm(int handle, const __nv_bfloat16* d_x_bf16, __nv_bfloat16* d_out_bf16,
                                  int m, cudaStream_t st, bool reuse_prev_a) {
  return impl_->try_infer_gemm(handle, d_x_bf16, d_out_bf16, m, st, reuse_prev_a);
}
bool PearlRuntime::try_infer_gemm_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                      __nv_bfloat16* d_out_bf16, int m, cudaStream_t st, bool reuse_prev_a) {
  return impl_->try_infer_gemm_fp8(handle, d_x_fp8, d_x_ue8m0, d_out_bf16, m, st, reuse_prev_a);
}
bool PearlRuntime::try_infer_gemm_fp8_sum4(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                           __nv_bfloat16* d_out_bf16, int m,
                                           const __nv_bfloat16* d_sum3_part, size_t sum3_slot, cudaStream_t st) {
  return impl_->try_infer_gemm_fp8_sum4(handle, d_x_fp8, d_x_ue8m0, d_out_bf16, m, d_sum3_part, sum3_slot, st);
}
bool PearlRuntime::try_infer_gemm_fp8_split2(int handle, const uint8_t* d_a_fp8, const uint8_t* d_a_ue8m0,
                                             __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                             int split_n, int m, int n, int k, cudaStream_t st,
                                             bool is_prefill) {
  return impl_->try_infer_gemm_fp8_split2(handle, d_a_fp8, d_a_ue8m0, d_out_0, d_out_1,
                                          split_n, m, n, k, st, is_prefill);
}
bool PearlRuntime::try_infer_gemm_fp8_split4(int handle, int m, const void* d_x_bf16,
                                             void* d_out0_bf16, void* d_out1_bf16,
                                             void* d_out2_bf16, void* d_out3_bf16,
                                             int out_ld_per_slice, cudaStream_t stream) {
  return impl_->try_infer_gemm_split4_impl(
      handle, reinterpret_cast<const __nv_bfloat16*>(d_x_bf16), nullptr, nullptr,
      reinterpret_cast<__nv_bfloat16*>(d_out0_bf16), reinterpret_cast<__nv_bfloat16*>(d_out1_bf16),
      reinterpret_cast<__nv_bfloat16*>(d_out2_bf16), reinterpret_cast<__nv_bfloat16*>(d_out3_bf16),
      0, out_ld_per_slice, m, stream, true);
}
bool PearlRuntime::try_infer_gemm_fp8_split4(int handle, int m, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                             void* d_out0_bf16, void* d_out1_bf16,
                                             void* d_out2_bf16, void* d_out3_bf16,
                                             int out_ld_per_slice, cudaStream_t stream) {
  return impl_->try_infer_gemm_split4_impl(
      handle, nullptr, d_x_fp8, d_x_ue8m0,
      reinterpret_cast<__nv_bfloat16*>(d_out0_bf16), reinterpret_cast<__nv_bfloat16*>(d_out1_bf16),
      reinterpret_cast<__nv_bfloat16*>(d_out2_bf16), reinterpret_cast<__nv_bfloat16*>(d_out3_bf16),
      0, out_ld_per_slice, m, stream, true);
}
bool PearlRuntime::try_infer_gemm_fp8_split4(int handle, const uint8_t* d_a_fp8, const uint8_t* d_a_ue8m0,
                                             __nv_bfloat16* d_out_0, __nv_bfloat16* d_out_1,
                                             __nv_bfloat16* d_out_2, __nv_bfloat16* d_out_3,
                                             int split_stride, int m, int n, int k, cudaStream_t st,
                                             bool is_prefill) {
  const size_t n_layers = impl_->layers_count.load(std::memory_order_acquire);
  if (handle < 0 || (size_t)handle >= n_layers) return false;
  const InferLayer* L = impl_->layers[handle].get();
  if (!L || L->n != n || L->k != k) return false;
  return impl_->try_infer_gemm_split4_impl(
      handle, nullptr, d_a_fp8, d_a_ue8m0,
      d_out_0, d_out_1, d_out_2, d_out_3,
      split_stride, split_stride, m, st, is_prefill);
}
bool PearlRuntime::try_infer_gemm_fp8_shared_a_batch(const int* handles, __nv_bfloat16* const* d_outs, int count,
                                                     const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                                     int m, cudaStream_t st) {
  return impl_->try_infer_gemm_fp8_shared_a_batch(handles, d_outs, count, d_x_fp8, d_x_ue8m0, m, st);
}
bool PearlRuntime::try_infer_gemm_fp8_pipelined(const InferFp8Slice* slices, int count, int m, cudaStream_t st) {
  return impl_->try_infer_gemm_fp8_pipelined(slices, count, m, st);
}
bool PearlRuntime::try_infer_gemm_fp8_swiglu(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                             __nv_bfloat16* d_tmp_bf16, uint8_t* d_hq, uint8_t* d_hs,
                                             int m, cudaStream_t st) {
  return impl_->try_infer_gemm_fp8_swiglu(handle, d_x_fp8, d_x_ue8m0, d_tmp_bf16, d_hq, d_hs, m, st);
}
bool PearlRuntime::try_decode_gemm_fp8(int handle, const uint8_t* d_x_fp8, const uint8_t* d_x_ue8m0,
                                       __nv_bfloat16* d_out_bf16, int m, cudaStream_t st) {
  return impl_->try_decode_gemm_fp8(handle, d_x_fp8, d_x_ue8m0, d_out_bf16, m, st);
}
bool PearlRuntime::try_decode_gemm_rmsnorm(int handle, const __nv_bfloat16* d_x_bf16, const __nv_bfloat16* d_norm_w,
                                           float eps, __nv_bfloat16* d_out_bf16, int m, cudaStream_t st) {
  return impl_->try_decode_gemm_rmsnorm(handle, d_x_bf16, d_norm_w, eps, d_out_bf16, m, st);
}
void PearlRuntime::touch_active() { impl_->touch_active(); }
bool PearlRuntime::wait_initial_ready(double timeout_s) { return impl_->wait_initial_ready(timeout_s); }
bool PearlRuntime::get_layer_b_ptrs(int handle, const void** b_prime_out, size_t* b_prime_bytes_out,
                                    const void** b_peel_out, size_t* b_peel_bytes_out) const {
  return impl_->get_layer_b_ptrs(handle, b_prime_out, b_prime_bytes_out, b_peel_out, b_peel_bytes_out);
}
void PearlRuntime::wait_prep_quiesce() const { impl_->wait_prep_quiesce(); }
bool PearlRuntime::decode_enabled() const {
  return impl_->cfg.enabled && impl_->cfg.infer_mine && impl_->cfg.infer_decode &&
         impl_->infer_mine_enabled.load(std::memory_order_relaxed);
}
int PearlRuntime::decode_layer_stride() const { return impl_->cfg.infer_decode_stride; }
int PearlRuntime::decode_max_m() const { return impl_->cfg.infer_decode_max_m; }
bool PearlRuntime::fuse_toa_wqb() const { return impl_->cfg.fuse_toa_wqb; }
bool PearlRuntime::has_job() const {
  std::lock_guard<std::mutex> lk(impl_->job_mu);
  if (!impl_->cur_job.valid) return false;
  if (impl_->cur_job.cert_version == 3) return true;
  if (impl_->cur_job.cert_version == 4) return impl_->cur_job.num_ancestors > 0;
  return false;
}
MiningStats PearlRuntime::stats() const { return impl_->stats(); }
void PearlRuntime::set_idle_power_pct(double pct) { impl_->set_power_pct(pct); }
void PearlRuntime::set_idle_watts(double watts) { impl_->set_watts(watts); }
void PearlRuntime::set_infer_mine_enabled(bool enabled) { impl_->set_infer_mine_enabled(enabled); }
bool PearlRuntime::infer_mine_enabled() const {
  return impl_->cfg.enabled && impl_->infer_mine_enabled.load(std::memory_order_relaxed);
}

}  // namespace pearl
