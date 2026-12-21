#include "pearl_runtime.h"

#include <cuda_runtime.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

int main(int argc, char** argv) {
  std::signal(SIGINT, on_sig);
  std::signal(SIGTERM, on_sig);

  int rank = 0;
  double duration_s = 0.0;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) rank = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) duration_s = std::atof(argv[++i]);
    else if (std::strcmp(argv[i], "--idle-pct") == 0 && i + 1 < argc) {
      setenv("PEARL_IDLE_POWER_PCT", argv[++i], 1);
    } else if (std::strcmp(argv[i], "--idle-watts") == 0 && i + 1 < argc) {
      setenv("PEARL_IDLE_WATTS", argv[++i], 1);
    } else if (std::strcmp(argv[i], "--gateway") == 0 && i + 1 < argc) {
      setenv("PEARL_GATEWAY_ADDR", argv[++i], 1);
    } else if (std::strcmp(argv[i], "--network") == 0 && i + 1 < argc) {
      setenv("PEARL_NETWORK", argv[++i], 1);
    }
  }

  pearl::RuntimeConfig cfg = pearl::config_from_env(rank);
  pearl::PearlRuntime rt(cfg);
  if (!rt.start()) {
    std::fprintf(stderr, "pearl-fp8-miner: disabled or failed to start\n");
    return 1;
  }

  cudaStream_t st = nullptr;
  cudaStreamCreate(&st);

  auto t_start = std::chrono::steady_clock::now();
  auto t_log = t_start;
  while (!g_stop) {
    int sleep_ms = rt.run_idle_slice(st, 1);
    if (sleep_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - t_start).count();
    if (std::chrono::duration<double>(now - t_log).count() >= 2.0) {
      auto s = rt.stats();
      std::printf("[rank %d | %5.1fs] gw=%s v%u | rate=%5.1f T-MAC/s (%5.1f TFLOP/s) | "
                  "power=%5.1fW (pct=%.0f%% cap=%.0fW duty=%.0f%%) temp=%.0fC | hits=%llu sub=%llu acc=%llu rej=%llu\n",
                  rank, el, s.gateway_connected ? "up" : "down", s.cert_version,
                  s.recent_tmac_s, s.recent_tflops_s,
                  s.gpu_power_w, s.idle_power_pct, s.idle_watts_cap, s.idle_duty * 100.0, s.gpu_temp_c,
                  (unsigned long long)s.hits_found, (unsigned long long)s.proofs_submitted,
                  (unsigned long long)s.proofs_accepted, (unsigned long long)s.proofs_rejected);
      std::fflush(stdout);
      t_log = now;
    }
    if (duration_s > 0.0 && el >= duration_s) break;
  }

  auto s = rt.stats();
  std::printf("FINAL[rank %d]: total=%.1f TFLOP rate=%.1f T-MAC/s (%.1f TFLOP/s) power=%.1fW hits=%llu acc=%llu\n",
              rank, s.total_tflops_done, s.recent_tmac_s, s.recent_tflops_s, s.gpu_power_w,
              (unsigned long long)s.hits_found, (unsigned long long)s.proofs_accepted);
  rt.stop();
  cudaStreamDestroy(st);
  return 0;
}
