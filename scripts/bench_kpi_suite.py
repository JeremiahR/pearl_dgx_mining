#!/usr/bin/env python3
"""Zero-dependency KPI Benchmark Orchestrator for pearl_dgx_mining on 4x DGX Sparks (GB10 sm_121a).

Modes:
  --preflight    Check 4-Spark clocks (2184-2190 MHz), temps (<72C), MemAvailable (>=3.5 GiB),
                 and zero active traffic on :8888.
  --micro        Pause idle mining (profile off), run multi-trial (--trials N, default 3) quiet-GPU
                 microbenchmarks (test_pearl_v3_e2e, test_pearl_v4_e2e, bench_tma_sm121,
                 bench_kv_e8, bench_spec_tree), compute median + IQR jitter %, restore profile high.
  --isolated-ab  Stop spark-cluster-watchdog.timer + production :8888, launch isolated 127.0.0.1:8899
                 via systemd-run (NEVER --wait!), wait for /health, run bench_code_e2e.py + greedy
                 lossless parity check + bench_concurrent_saturation.py, record into kpi_ledger.py,
                 and ALWAYS restore :8888 + spark-cluster-watchdog.timer + profile high in finally:.
  --idle-v3      Run a clean 30s live 4-Spark V3 idle sample (verifying requests_running == 0),
                 collecting 1 Hz NVML watts, temps, clocks, and T-MAC/s -> TOP/s/W and TOP/s/dW.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import kpi_ledger  # noqa: E402

SPARK_HOSTS = ["spark-1", "spark-2", "spark-3", "spark-4"]
PROD_BASE_URL = "http://127.0.0.1:8888"
ISO_BASE_URL = "http://127.0.0.1:8899"
STATS_JSON = Path.home() / "dsgb10/service/run/pearl_stats.json"
PROFILE_FILE = Path.home() / "dsgb10/service/run/pearl_profile"

# Regexes for metrics & microbenchmark parsers
RE_PROM_RUNNING = re.compile(r"^(?:[a-zA-Z0-9_]+:)?requests_running\s+([\d.eE+-]+)\s*$", re.MULTILINE)
RE_PROM_WAITING = re.compile(r"^(?:[a-zA-Z0-9_]+:)?requests_waiting\s+([\d.eE+-]+)\s*$", re.MULTILINE)
RE_MEM_AVAIL = re.compile(r"^MemAvailable:\s+(\d+)\s+kB", re.MULTILINE)

RE_V3_GEMM = re.compile(r"GEMM\+Lottery:\s*([\d.]+)\s*ms/iter\s*->\s*([\d.]+)\s*T-MAC/s")
RE_V3_UNFUSED = re.compile(
    r"E2E \(unfused\):\s*([\d.]+)\s*ms/iter\s*->\s*([\d.]+)\s*T-MAC/s\s*\(([\d.]+)\s*TOP/s\)\s*\[4x Sparks\s*=\s*([\d.]+)\s*T-MAC/s\]"
)
RE_V3_FUSED = re.compile(
    r"E2E \(fused\):\s*([\d.]+)\s*ms/iter\s*->\s*([\d.]+)\s*T-MAC/s\s*\(([\d.]+)\s*TOP/s\)\s*\[4x Sparks\s*=\s*([\d.]+)\s*T-MAC/s\]"
)
RE_V4_BEST = re.compile(
    r"4096x16384x4096\s+\[BEST E2E[^\]]*\]\s*=\s*([\d.]+)\s*ms\s*->\s*([\d.]+)\s*TFLOP/s\s*\(4x Sparks:\s*([\d.]+)\s*TFLOP/s\)"
)
RE_TMA_4096 = re.compile(
    r"Pearl V4 Idle \(4096x16384x4096\)\s*\|\s*cp\.async\(3s\)=\s*([\d.]+)\s*TF/s[^|]*\|\s*TMA\(3s\)=\s*([\d.]+)\s*\|\s*TMA\(4s\)=\s*([\d.]+)"
)
RE_TMA_WO_B = re.compile(
    r"DS41F wo_b\s*\([^)]+\)\s*\|\s*cp\.async\(3s\)=\s*([\d.]+)\s*TF/s[^|]*\|\s*TMA\(3s\)=\s*([\d.]+)"
)
RE_TMA_TOA_QB = re.compile(
    r"DS41F TOA_qb\s*\([^)]+\)\s*\|\s*cp\.async\(3s\)=\s*([\d.]+)\s*TF/s[^|]*\|\s*TMA\(3s\)=\s*([\d.]+)"
)
RE_E8_3BIT = re.compile(
    r"E8-3bit \+ RHT\s*\|[^|]+\|\s*SQNR=\s*([\d.]+)\s*dB\s*cos=([\d.]+)\s*\|[^|]*decomp=\s*([\d.]+)\s*GB/s"
)
RE_E8_1M = re.compile(
    r"T=524288\s*\(1024K ctx\):[^|]*\|\s*E8-2bit=\s*([\d.]+)\s*us\s*\(([\d.]+)x faster"
)
RE_TREE_US = re.compile(r"GPU Tree Verifier kernel latency:\s*([\d.]+)\s*us/step")
RE_SAM_US = re.compile(r"draft-16 lookup\s*=\s*([\d.]+)\s*us")


class RunResult:
    """Lightweight subprocess result container (friendly for mocks & tests)."""

    def __init__(self, returncode: int, stdout: str = "", stderr: str = "", elapsed_s: float = 0.0):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.elapsed_s = elapsed_s


def default_exec_cmd(
    cmd: list[str],
    timeout: float = 180.0,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> RunResult:
    t0 = time.monotonic()
    p = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=timeout,
        cwd=str(cwd) if cwd else None,
        env=env,
    )
    return RunResult(p.returncode, p.stdout, p.stderr, round(time.monotonic() - t0, 3))


def default_http_get(url: str, timeout: float = 3.0) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return int(e.code), e.read().decode("utf-8", errors="replace")
    except Exception:
        return 0, ""


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolation percentile (p in [0, 1]) matching numpy/Tukey continuous quantiles."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * p
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[int(k)]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize_trials(values: list[float]) -> dict[str, float]:
    """Compute median, Q1, Q3, IQR, IQR jitter %, min, and max across multi-trial runs."""
    if not values:
        return {}
    sv = sorted(float(v) for v in values)
    med = _percentile(sv, 0.5)
    q1 = _percentile(sv, 0.25)
    q3 = _percentile(sv, 0.75)
    iqr = q3 - q1
    jitter_pct = (iqr / abs(med)) * 100.0 if med != 0.0 else 0.0
    return {
        "n": len(sv),
        "median": round(med, 3),
        "q1": round(q1, 3),
        "q3": round(q3, 3),
        "iqr": round(iqr, 3),
        "iqr_jitter_pct": round(jitter_pct, 2),
        "min": round(sv[0], 3),
        "max": round(sv[-1], 3),
    }


def parse_metrics_traffic(metrics_text: str) -> tuple[int | None, int | None]:
    """Parse Prometheus `requests_running` and `requests_waiting` gauges from /metrics."""
    m_run = RE_PROM_RUNNING.search(metrics_text)
    m_wait = RE_PROM_WAITING.search(metrics_text)
    running = int(round(float(m_run.group(1)))) if m_run else None
    waiting = int(round(float(m_wait.group(1)))) if m_wait else None
    return running, waiting


def query_spark_telemetry(
    hosts: list[str] | None = None,
    exec_cmd: Callable[..., RunResult] = default_exec_cmd,
    local_hostname: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Query GPU clock (MHz), temp (C), power (W), util (%), and MemAvailable (GiB) across Sparks."""
    host_list = hosts or SPARK_HOSTS
    local = local_hostname or socket.gethostname()
    remote_script = (
        "nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw,utilization.gpu "
        "--format=csv,noheader,nounits && grep -m1 '^MemAvailable:' /proc/meminfo"
    )

    def _one(host: str) -> tuple[str, dict[str, Any]]:
        if host == local or host == "localhost":
            cmd = ["bash", "-lc", remote_script]
        else:
            cmd = ["ssh", "-o", "ConnectTimeout=4", "-o", "BatchMode=yes", host, remote_script]
        try:
            r = exec_cmd(cmd, timeout=8.0)
            if r.returncode != 0:
                return host, {"ok": False, "error": (r.stderr or r.stdout or f"rc={r.returncode}").strip()}
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if not lines:
                return host, {"ok": False, "error": "empty telemetry output"}
            gpu_parts = [p.strip() for p in lines[0].split(",")]
            clock_mhz = float(gpu_parts[0])
            temp_c = float(gpu_parts[1])
            power_w = float(gpu_parts[2])
            util_pct = float(gpu_parts[3]) if len(gpu_parts) > 3 else 0.0
            m_mem = RE_MEM_AVAIL.search(r.stdout)
            mem_gib = round(int(m_mem.group(1)) / (1024.0 * 1024.0), 2) if m_mem else None
            return host, {
                "ok": True,
                "clock_mhz": round(clock_mhz, 1),
                "temp_c": round(temp_c, 1),
                "power_w": round(power_w, 2),
                "util_pct": round(util_pct, 1),
                "mem_avail_gib": mem_gib,
            }
        except Exception as exc:
            return host, {"ok": False, "error": str(exc)}

    out: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(host_list))) as ex:
        for host, rec in ex.map(_one, host_list):
            out[host] = rec
    return out


def run_preflight(
    hosts: list[str] | None = None,
    min_clock_mhz: float = 2184.0,
    max_clock_mhz: float = 2190.0,
    max_temp_c: float = 72.0,
    min_mem_gib: float = 3.5,
    metrics_url: str = f"{PROD_BASE_URL}/metrics",
    require_service_up: bool = False,
    allow_clock_drift: bool = False,
    exec_cmd: Callable[..., RunResult] = default_exec_cmd,
    http_get: Callable[..., tuple[int, str]] = default_http_get,
    local_hostname: str | None = None,
) -> dict[str, Any]:
    """Run 4-Spark hardware & traffic pre-flight check before starting any benchmark."""
    host_list = hosts or SPARK_HOSTS
    nodes = query_spark_telemetry(host_list, exec_cmd=exec_cmd, local_hostname=local_hostname)
    failures: list[str] = []

    for h in host_list:
        info = nodes.get(h, {"ok": False, "error": "missing"})
        if not info.get("ok"):
            failures.append(f"{h}: telemetry failed ({info.get('error', 'unknown')})")
            continue
        clk = info["clock_mhz"]
        tc = info["temp_c"]
        mem = info.get("mem_avail_gib")
        if not allow_clock_drift and not (min_clock_mhz <= clk <= max_clock_mhz):
            failures.append(
                f"{h}: GPU clock {clk:.0f} MHz outside [{min_clock_mhz:.0f}, {max_clock_mhz:.0f}] MHz "
                f"(lock with `sudo nvidia-smi -lgc 2190,2190`)"
            )
        if tc >= max_temp_c:
            failures.append(f"{h}: GPU temp {tc:.1f}C >= {max_temp_c:.1f}C limit")
        if mem is None or mem < min_mem_gib:
            failures.append(f"{h}: MemAvailable {mem} GiB < {min_mem_gib:.2f} GiB minimum")

    code, body = http_get(metrics_url, timeout=3.0)
    service_up = code == 200
    running, waiting = parse_metrics_traffic(body) if service_up else (None, None)
    if service_up:
        if (running or 0) > 0 or (waiting or 0) > 0:
            failures.append(
                f"external traffic active on {metrics_url}: requests_running={running}, requests_waiting={waiting}"
            )
    elif require_service_up:
        failures.append(f"service unreachable at {metrics_url} (HTTP {code})")

    return {
        "ok": len(failures) == 0,
        "ts": int(time.time()),
        "nodes": nodes,
        "traffic": {
            "metrics_url": metrics_url,
            "service_up": service_up,
            "requests_running": running,
            "requests_waiting": waiting,
        },
        "failures": failures,
    }


def print_preflight(pf: dict[str, Any]) -> None:
    print("=== PRE-FLIGHT CHECK (4x DGX Sparks) ===", flush=True)
    for host, info in pf["nodes"].items():
        if not info.get("ok"):
            print(f"  {host:<8} ERROR: {info.get('error')}", flush=True)
        else:
            print(
                f"  {host:<8} clock={info['clock_mhz']:>6.0f} MHz | temp={info['temp_c']:>4.1f}C | "
                f"pwr={info['power_w']:>5.1f}W | MemAvail={info.get('mem_avail_gib', 0):>5.2f} GiB",
                flush=True,
            )
    tr = pf["traffic"]
    print(
        f"  Traffic  service_up={tr['service_up']} requests_running={tr['requests_running']} "
        f"requests_waiting={tr['requests_waiting']}",
        flush=True,
    )
    if pf["ok"]:
        print("  Pre-flight: PASS", flush=True)
    else:
        for f in pf["failures"]:
            print(f"  [FAIL] {f}", flush=True)


def parse_micro_stdout(name: str, stdout: str, returncode: int) -> dict[str, Any]:
    """Parse key performance metrics & consensus pass flags from a microbenchmark trial's stdout."""
    metrics: dict[str, float] = {}
    zk_ok: bool | None = None

    if name == "test_pearl_v3_e2e":
        if m := RE_V3_GEMM.search(stdout):
            metrics["v3_gemm_ms"] = float(m.group(1))
            metrics["v3_gemm_tmac_s"] = float(m.group(2))
        if m := RE_V3_UNFUSED.search(stdout):
            metrics["v3_unfused_ms"] = float(m.group(1))
            metrics["v3_unfused_tmac_s"] = float(m.group(2))
            metrics["v3_unfused_4x_tmac_s"] = float(m.group(4))
        if m := RE_V3_FUSED.search(stdout):
            metrics["v3_fused_ms"] = float(m.group(1))
            metrics["v3_fused_tmac_s"] = float(m.group(2))
            metrics["v3_fused_tops_s"] = float(m.group(3))
            metrics["v3_4x_tmac_s"] = float(m.group(4))
        zk_ok = returncode == 0 and "[FAIL]" not in stdout and "PASS #" in stdout

    elif name == "test_pearl_v4_e2e":
        if m := RE_V4_BEST.search(stdout):
            metrics["v4_4096_e2e_ms"] = float(m.group(1))
            metrics["v4_4096_e2e_tfs"] = float(m.group(2))
            metrics["v4_4x_tfs"] = float(m.group(3))
        zk_ok = returncode == 0 and "ALL TESTS PASSED!" in stdout and "[FAIL]" not in stdout

    elif name == "bench_tma_sm121":
        if m := RE_TMA_4096.search(stdout):
            metrics["cp_async_4096_tfs"] = float(m.group(1))
            metrics["tma_3s_4096_tfs"] = float(m.group(2))
            metrics["tma_4s_4096_tfs"] = float(m.group(3))
            metrics["tma_3s_4096_4x_tfs"] = round(4.0 * float(m.group(2)), 2)
        if m := RE_TMA_WO_B.search(stdout):
            metrics["tma_3s_wo_b_tfs"] = float(m.group(2))
        if m := RE_TMA_TOA_QB.search(stdout):
            metrics["tma_3s_toa_qb_tfs"] = float(m.group(2))
        zk_ok = returncode == 0 and "BIT-EXACT PASS!" in stdout

    elif name == "bench_kv_e8":
        if m := RE_E8_3BIT.search(stdout):
            metrics["e8_3bit_sqnr_db"] = float(m.group(1))
            metrics["e8_3bit_cos"] = float(m.group(2))
            metrics["e8_3bit_decomp_gbs"] = float(m.group(3))
        if m := RE_E8_1M.search(stdout):
            metrics["e8_2bit_1m_us"] = float(m.group(1))
            metrics["e8_2bit_1m_speedup"] = float(m.group(2))

    elif name == "bench_spec_tree":
        if m := RE_TREE_US.search(stdout):
            metrics["tree_verify_us"] = float(m.group(1))
        if m := RE_SAM_US.search(stdout):
            metrics["sam_lookup_us"] = float(m.group(1))
        zk_ok = returncode == 0 and "EXACT PASS!" in stdout

    return {"metrics": metrics, "zk_ok": zk_ok}


def default_micro_binaries(root: Path = ROOT) -> list[tuple[str, Path, list[str]]]:
    pearl_build = root / "ds41f-engine" / "engine" / "build" / "pearl"
    exp_build = root / "experiments" / "build"
    return [
        ("test_pearl_v3_e2e", pearl_build / "test_pearl_v3_e2e", []),
        ("test_pearl_v4_e2e", pearl_build / "test_pearl_v4_e2e", ["--zk"]),
        ("bench_tma_sm121", exp_build / "bench_tma_sm121", []),
        ("bench_kv_e8", exp_build / "bench_kv_e8", []),
        ("bench_spec_tree", exp_build / "bench_spec_tree", []),
    ]


def run_micro_suite(
    trials: int = 3,
    root: Path = ROOT,
    only: set[str] | None = None,
    settle_s: float = 2.0,
    restore_profile: str = "high",
    v4_zk_first_trial_only: bool = True,
    out_path: Path | None = None,
    exec_cmd: Callable[..., RunResult] = default_exec_cmd,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Pause idle mining (profile off), run multi-trial quiet-GPU microbenchmarks, restore profile high."""
    pearl_ctl = root / "pearl-ctl.sh"
    results: dict[str, Any] = {}
    zk_checks: list[bool] = []

    print(f"Pausing idle mining (`{pearl_ctl} profile off`) for quiet-GPU microbenchmarks...", flush=True)
    try:
        exec_cmd([str(pearl_ctl), "profile", "off"], timeout=15.0)
        if settle_s > 0:
            sleep_fn(settle_s)
        for name, exe, first_args in default_micro_binaries(root):
            if only and name not in only:
                continue
            if not exe.exists():
                print(f"  [SKIP] {name}: binary not found at {exe}", flush=True)
                results[name] = {"ok": False, "skipped": True, "error": f"missing binary: {exe}"}
                continue

            trial_rows: list[dict[str, Any]] = []
            series: dict[str, list[float]] = {}
            all_ok = True

            for t_idx in range(1, trials + 1):
                extra = first_args if (t_idx == 1 or not v4_zk_first_trial_only) else []
                cmd = [str(exe)] + extra
                r = exec_cmd(cmd, timeout=240.0)
                parsed = parse_micro_stdout(name, r.stdout, r.returncode)
                ok = r.returncode == 0 and (parsed["zk_ok"] is not False)
                all_ok = all_ok and ok
                if parsed["zk_ok"] is not None:
                    zk_checks.append(bool(parsed["zk_ok"]))

                for k, v in parsed["metrics"].items():
                    series.setdefault(k, []).append(v)

                trial_rows.append(
                    {
                        "trial": t_idx,
                        "args": extra,
                        "rc": r.returncode,
                        "ok": ok,
                        "elapsed_s": r.elapsed_s,
                        "metrics": parsed["metrics"],
                        "zk_ok": parsed["zk_ok"],
                    }
                )
                print(
                    f"  [{name:<18}] trial {t_idx}/{trials} rc={r.returncode} "
                    f"({r.elapsed_s:.2f}s) metrics={parsed['metrics']}",
                    flush=True,
                )

            summary = {k: summarize_trials(vs) for k, vs in series.items()}
            results[name] = {
                "ok": all_ok,
                "binary": str(exe),
                "trials": trial_rows,
                "summary": summary,
            }
            for k, st in summary.items():
                warn = " [HIGH JITTER!]" if st["iqr_jitter_pct"] > 3.0 else ""
                print(
                    f"    -> {k:<24} median={st['median']:>8.3f} "
                    f"(IQR={st['iqr']:.3f}, jitter={st['iqr_jitter_pct']:.2f}%){warn}",
                    flush=True,
                )
    finally:
        try:
            print(f"Restoring idle mining profile (`{pearl_ctl} profile {restore_profile}`)...", flush=True)
            exec_cmd([str(pearl_ctl), "profile", restore_profile], timeout=15.0)
        except Exception as exc:
            print(f"WARNING: failed to restore profile {restore_profile}: {exc}", file=sys.stderr, flush=True)

    payload = {
        "mode": "micro",
        "timestamp": kpi_ledger.utc_iso_now(),
        "ts": int(time.time()),
        "git_commit": kpi_ledger.detect_git_commit(root),
        "trials": trials,
        "zk_proof_ok": all(zk_checks) if zk_checks else True,
        "benchmarks": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved microbenchmark report to {out_path}", flush=True)
    return payload


def wait_for_health(
    base_url: str,
    timeout_s: float = 480.0,
    poll_s: float = 2.0,
    unit_name: str | None = None,
    http_get: Callable[..., tuple[int, str]] = default_http_get,
    exec_cmd: Callable[..., RunResult] = default_exec_cmd,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll `<base_url>/health` until HTTP 200 or timeout (failing fast if systemd unit crashes)."""
    url = f"{base_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        code, _ = http_get(url, timeout=3.0)
        if code == 200:
            return True
        if unit_name:
            r = exec_cmd(["systemctl", "--user", "is-failed", unit_name], timeout=5.0)
            if r.returncode == 0 or r.stdout.strip() == "failed":
                raise RuntimeError(f"systemd unit {unit_name} entered failed state while waiting for {url}")
        sleep_fn(poll_s)
    return False


def build_isolated_systemd_cmd(
    root: Path = ROOT,
    port: int = 8899,
    listen_addrs: str = "127.0.0.1",
    unit_name: str = "ds41f-bench",
    extra_env: dict[str, str] | None = None,
) -> list[str]:
    """Construct the non-blocking systemd-run command (NEVER --wait!) for isolated :8899 A/B."""
    env_map: dict[str, str] = {
        "LISTEN_ADDRS": listen_addrs,
        "PORT": str(port),
        "SKIP_SMOKE": "1",
        "PEARL_SKIP_SETUP": "1",
        "PEARL_IDLE_POWER_PCT": "0",
    }
    if extra_env:
        env_map.update(extra_env)

    cmd = [
        "systemd-run",
        "--user",
        f"--unit={unit_name}",
        "-p",
        "Type=oneshot",
        "-p",
        "RemainAfterExit=yes",
        "-p",
        "KillMode=none",
        "-p",
        "LimitMEMLOCK=infinity",
        "-p",
        f"WorkingDirectory={root}",
    ]
    for k, v in env_map.items():
        cmd.append(f"--setenv={k}={v}")
    cmd.extend(["/usr/bin/bash", "./start-switchless.sh", "restart"])
    return cmd


def run_isolated_ab(
    label: str,
    root: Path = ROOT,
    ledger_path: Path = kpi_ledger.DEFAULT_LEDGER_PATH,
    baseline_id: str = "v0.3.3",
    baseline_e2e_path: Path | None = None,
    off_concurrent_path: Path | None = None,
    micro_path: Path | None = None,
    idle_v3_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
    max_tokens: int = 1024,
    salt: str = "v2",
    conc_salt: str = "sat1",
    api_key: str = "",
    skip_concurrent: bool = False,
    tolerance_pct: float = 1.5,
    health_timeout_s: float = 480.0,
    restore_profile: str = "high",
    wait_restore: bool = True,
    e2e_out: Path | None = None,
    conc_out: Path | None = None,
    notes: str = "",
    exec_cmd: Callable[..., RunResult] = default_exec_cmd,
    http_get: Callable[..., tuple[int, str]] = default_http_get,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run an isolated 127.0.0.1:8899 A/B benchmark with guaranteed watchdog + :8888 restoration."""
    bench_dir = root / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    safe_lbl = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label)
    e2e_out_path = e2e_out or (bench_dir / f"iso_e2e_{safe_lbl}.json")
    conc_out_path = conc_out or (bench_dir / f"iso_conc_{safe_lbl}.json")
    iso_url = f"{ISO_BASE_URL}/v1/chat/completions"
    pearl_ctl = root / "pearl-ctl.sh"

    parity_report: dict[str, Any] | None = None
    entry: dict[str, Any] | None = None
    gate_res: dict[str, Any] | None = None

    print("=== ISOLATED :8899 A/B BENCHMARK ===", flush=True)
    print("  [1/6] Stopping spark-cluster-watchdog.timer and production ds41f-1214.service...", flush=True)
    try:
        exec_cmd(["systemctl", "--user", "stop", "spark-cluster-watchdog.timer"], timeout=20.0)
        exec_cmd([str(pearl_ctl), "profile", "off"], timeout=15.0)
        exec_cmd(["systemctl", "--user", "stop", "ds41f-1214.service"], timeout=180.0)
        # Ensure any stale previous ds41f-bench unit is cleared before systemd-run
        exec_cmd(["systemctl", "--user", "stop", "ds41f-bench.service"], timeout=30.0)
        exec_cmd(["systemctl", "--user", "reset-failed", "ds41f-bench.service"], timeout=15.0)
        sleep_fn(2.0)

        print("  [2/6] Launching isolated 127.0.0.1:8899 via systemd-run (non-blocking)...", flush=True)
        launch_cmd = build_isolated_systemd_cmd(root=root, port=8899, extra_env=extra_env)
        lr = exec_cmd(launch_cmd, timeout=60.0)
        if lr.returncode != 0:
            raise RuntimeError(f"systemd-run ds41f-bench failed (rc={lr.returncode}): {lr.stderr.strip()}")

        print(f"  [3/6] Waiting for {ISO_BASE_URL}/health (timeout {health_timeout_s:.0f}s)...", flush=True)
        if not wait_for_health(
            ISO_BASE_URL,
            timeout_s=health_timeout_s,
            poll_s=2.0,
            unit_name="ds41f-bench.service",
            http_get=http_get,
            exec_cmd=exec_cmd,
            sleep_fn=sleep_fn,
        ):
            raise TimeoutError(f"Isolated server did not become healthy at {ISO_BASE_URL}/health within {health_timeout_s}s")

        print(f"  [4/6] Running bench_code_e2e.py -> {e2e_out_path}...", flush=True)
        e2e_cmd = [
            sys.executable,
            str(root / "scripts" / "bench_code_e2e.py"),
            "--label",
            label,
            "--url",
            iso_url,
            "--max-tokens",
            str(max_tokens),
            "--salt",
            salt,
            "--out",
            str(e2e_out_path),
        ]
        if api_key:
            e2e_cmd.extend(["--api-key", api_key])
        er = exec_cmd(e2e_cmd, timeout=900.0, cwd=root)
        if er.returncode != 0:
            raise RuntimeError(f"bench_code_e2e.py failed (rc={er.returncode}): {er.stderr.strip()}")

        # Greedy lossless output parity check against baseline E2E JSON
        if baseline_e2e_path is not None and baseline_e2e_path.exists() and e2e_out_path.exists():
            parity_report = kpi_ledger.check_lossless_parity(
                json.loads(e2e_out_path.read_text(encoding="utf-8")),
                json.loads(baseline_e2e_path.read_text(encoding="utf-8")),
            )
            print(
                f"  [PARITY] exact={parity_report['exact_tiers']}/{parity_report['compared_tiers']} "
                f"ok={parity_report['ok']}",
                flush=True,
            )

        actual_conc_path: Path | None = None
        if not skip_concurrent:
            print(f"  [5/6] Running bench_concurrent_saturation.py -> {conc_out_path}...", flush=True)
            conc_cmd = [
                sys.executable,
                str(root / "scripts" / "bench_concurrent_saturation.py"),
                "--label",
                label,
                "--url",
                iso_url,
                "--salt",
                conc_salt,
                "--out",
                str(conc_out_path),
            ]
            if api_key:
                conc_cmd.extend(["--api-key", api_key])
            cr = exec_cmd(conc_cmd, timeout=1200.0, cwd=root)
            if cr.returncode != 0:
                raise RuntimeError(f"bench_concurrent_saturation.py failed (rc={cr.returncode}): {cr.stderr.strip()}")
            actual_conc_path = conc_out_path

        print(f"  [6/6] Recording `{label}` into {ledger_path}...", flush=True)
        entry, gate_res = kpi_ledger.record_run(
            run_id=label,
            ledger_path=ledger_path,
            e2e_path=e2e_out_path if e2e_out_path.exists() else None,
            concurrent_path=actual_conc_path if (actual_conc_path and actual_conc_path.exists()) else None,
            off_concurrent_path=off_concurrent_path,
            micro_path=micro_path,
            idle_v3_path=idle_v3_path,
            baseline_e2e_path=baseline_e2e_path if (baseline_e2e_path and baseline_e2e_path.exists()) else None,
            env_knobs=extra_env or {},
            baseline_id=baseline_id,
            tolerance_pct=tolerance_pct,
            notes=notes,
        )
    finally:
        print("=== RESTORING PRODUCTION :8888 + WATCHDOG + IDLE MINING ===", flush=True)
        # Each cleanup step is isolated so one failure can NEVER skip restoring production!
        for desc, cmd, tmo in [
            ("Stop isolated cluster (./stop.sh)", ["/usr/bin/bash", str(root / "stop.sh")], 120.0),
            ("Stop ds41f-bench.service", ["systemctl", "--user", "stop", "ds41f-bench.service"], 60.0),
            ("Reset failed ds41f-bench.service", ["systemctl", "--user", "reset-failed", "ds41f-bench.service"], 15.0),
            ("Reset failed ds41f-1214.service", ["systemctl", "--user", "reset-failed", "ds41f-1214.service"], 15.0),
            ("Start production ds41f-1214.service", ["systemctl", "--user", "start", "ds41f-1214.service"], 300.0),
            ("Start spark-cluster-watchdog.timer", ["systemctl", "--user", "start", "spark-cluster-watchdog.timer"], 20.0),
            (f"Restore pearl-ctl.sh profile {restore_profile}", [str(pearl_ctl), "profile", restore_profile], 15.0),
        ]:
            try:
                print(f"  [RESTORE] {desc}...", flush=True)
                exec_cmd(cmd, timeout=tmo, cwd=root)
            except Exception as exc:
                print(f"  [WARN] Restore step failed ({desc}): {exc}", file=sys.stderr, flush=True)

        if wait_restore:
            try:
                ok = wait_for_health(
                    PROD_BASE_URL,
                    timeout_s=300.0,
                    poll_s=2.0,
                    http_get=http_get,
                    exec_cmd=exec_cmd,
                    sleep_fn=sleep_fn,
                )
                print(f"  [RESTORE] Production {PROD_BASE_URL}/health -> {'OK' if ok else 'TIMEOUT'}", flush=True)
            except Exception as exc:
                print(f"  [WARN] Production health check failed: {exc}", file=sys.stderr, flush=True)

    return {
        "mode": "isolated-ab",
        "label": label,
        "e2e_out": str(e2e_out_path),
        "conc_out": str(conc_out_path) if not skip_concurrent else None,
        "parity_report": parity_report,
        "entry": entry,
        "gate": gate_res,
    }


def _read_pearl_stats(path: Path = STATS_JSON) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def run_idle_v3_sample(
    duration_s: int = 30,
    quiet_idle_w: float | None = None,
    hosts: list[str] | None = None,
    metrics_url: str = f"{PROD_BASE_URL}/metrics",
    stats_path: Path = STATS_JSON,
    ledger_path: Path = kpi_ledger.DEFAULT_LEDGER_PATH,
    out_path: Path | None = None,
    allow_contaminated: bool = False,
    exec_cmd: Callable[..., RunResult] = default_exec_cmd,
    http_get: Callable[..., tuple[int, str]] = default_http_get,
    read_stats: Callable[[], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    local_hostname: str | None = None,
) -> dict[str, Any]:
    """Run a clean 30s live 4-Spark V3 idle sample (when requests_running == 0) at 1 Hz."""
    host_list = hosts or SPARK_HOSTS
    stats_fn = read_stats or (lambda: _read_pearl_stats(stats_path))

    # Determine quiet idle baseline W if not explicitly passed
    if quiet_idle_w is None:
        ledger = kpi_ledger.load_ledger(ledger_path)
        v33 = kpi_ledger.find_run(ledger, "v0.3.3")
        quiet_idle_w = float((v33 or {}).get("kpis", {}).get("pwr_idle_w") or 38.19)

    # Confirm zero active requests before starting window
    code, body = http_get(metrics_url, timeout=3.0)
    if code == 200:
        running, waiting = parse_metrics_traffic(body)
        if ((running or 0) > 0 or (waiting or 0) > 0) and not allow_contaminated:
            raise RuntimeError(
                f"Cannot sample idle-v3: active traffic on {metrics_url} (running={running}, waiting={waiting})"
            )

    st_start = stats_fn()
    t_start = monotonic_fn()
    samples: list[dict[str, Any]] = []
    contaminated = False

    print(f"=== LIVE 4-SPARK V3 IDLE SAMPLE ({duration_s}s @ 1 Hz, quiet_base={quiet_idle_w:.2f}W) ===", flush=True)
    for sec in range(duration_s):
        tick0 = monotonic_fn()
        code, body = http_get(metrics_url, timeout=2.0)
        running = 0
        if code == 200:
            r_val, _ = parse_metrics_traffic(body)
            running = r_val or 0
            if running > 0:
                contaminated = True
                if not allow_contaminated:
                    raise RuntimeError(
                        f"Idle V3 sample contaminated at t={sec}s: requests_running={running}"
                    )

        nodes = query_spark_telemetry(host_list, exec_cmd=exec_cmd, local_hostname=local_hostname)
        st = stats_fn()
        valid_w = [v["power_w"] for v in nodes.values() if v.get("ok")]
        cluster_w = round(sum(valid_w), 2) if len(valid_w) == len(host_list) else None
        max_tc = max((v["temp_c"] for v in nodes.values() if v.get("ok")), default=0.0)
        clocks = {h: v["clock_mhz"] for h, v in nodes.items() if v.get("ok")}
        tmac_est = float(st.get("cluster_est_tmac_s") or (4.0 * float(st.get("tmac_s") or 0.0)))

        samples.append(
            {
                "sec": sec,
                "cluster_w": cluster_w,
                "per_spark_w": {h: v["power_w"] for h, v in nodes.items() if v.get("ok")},
                "max_temp_c": max_tc,
                "clocks_mhz": clocks,
                "cluster_est_tmac_s": round(tmac_est, 2),
                "idle_duty": float(st.get("idle_duty") or 0.0),
                "requests_running": running,
            }
        )
        rem = 1.0 - (monotonic_fn() - tick0)
        if sec + 1 < duration_s and rem > 0:
            sleep_fn(rem)

    elapsed_s = max(1.0, monotonic_fn() - t_start)
    st_end = stats_fn()

    # Exact integrated cluster T-MAC/s from rank-0 idle_tflops delta (1 T-MAC = 2 TOP, x4 Sparks)
    d_idle_tf = float(st_end.get("idle_tflops") or 0.0) - float(st_start.get("idle_tflops") or 0.0)
    est_tmacs = [s["cluster_est_tmac_s"] for s in samples if s["cluster_est_tmac_s"] > 0]
    tmac_mean = statistics.mean(est_tmacs) if est_tmacs else 0.0
    tmac_integrated = (4.0 * d_idle_tf) / (2.0 * elapsed_s) if d_idle_tf > 0 else None
    cluster_tmac_s = round(tmac_integrated if tmac_integrated is not None else tmac_mean, 2)
    cluster_tops_s = round(2.0 * cluster_tmac_s, 2)

    valid_cw = [s["cluster_w"] for s in samples if s["cluster_w"] is not None]
    cluster_avg_w = round(statistics.mean(valid_cw), 2) if valid_cw else 0.0
    cluster_peak_w = round(max(valid_cw), 2) if valid_cw else 0.0
    per_spark_avg_w: dict[str, float] = {}
    for h in host_list:
        vals = [s["per_spark_w"][h] for s in samples if h in s["per_spark_w"]]
        if vals:
            per_spark_avg_w[h] = round(statistics.mean(vals), 2)
    max_temp_c = round(max((s["max_temp_c"] for s in samples), default=0.0), 1)
    duties = [s["idle_duty"] for s in samples if s["idle_duty"] > 0]
    idle_duty_mean = round(statistics.mean(duties), 4) if duties else 0.0

    tops_per_w = round(cluster_tops_s / cluster_avg_w, 3) if cluster_avg_w > 0 else None
    dw = cluster_avg_w - quiet_idle_w
    tops_per_dw = round(cluster_tops_s / dw, 3) if dw > 1.0 else None
    tmac_per_w = round(cluster_tmac_s / cluster_avg_w, 3) if cluster_avg_w > 0 else None
    tmac_per_dw = round(cluster_tmac_s / dw, 3) if dw > 1.0 else None

    payload = {
        "mode": "idle-v3",
        "timestamp": kpi_ledger.utc_iso_now(),
        "ts": int(time.time()),
        "duration_s": round(elapsed_s, 2),
        "samples_count": len(samples),
        "contaminated": contaminated,
        "cert_version": st_end.get("cert_version", st_start.get("cert_version")),
        "protocol": st_end.get("protocol", st_start.get("protocol", "v3-int7")),
        "idle_duty_mean": idle_duty_mean,
        "quiet_idle_w": round(quiet_idle_w, 2),
        "cluster_tmac_s": cluster_tmac_s,
        "cluster_tmac_s_mean": round(tmac_mean, 2),
        "cluster_tmac_s_integrated": round(tmac_integrated, 2) if tmac_integrated is not None else None,
        "cluster_tops_s": cluster_tops_s,
        "cluster_avg_w": cluster_avg_w,
        "cluster_peak_w": cluster_peak_w,
        "delta_w": round(dw, 2),
        "per_spark_avg_w": per_spark_avg_w,
        "max_temp_c": max_temp_c,
        "useless_tops_per_w": tops_per_w,
        "useless_tops_per_dw": tops_per_dw,
        "tmac_s_per_w": tmac_per_w,
        "tmac_s_per_dw": tmac_per_dw,
        "proofs_submitted_delta": int(st_end.get("proofs_submitted") or 0) - int(st_start.get("proofs_submitted") or 0),
        "proofs_accepted_delta": int(st_end.get("proofs_accepted") or 0) - int(st_start.get("proofs_accepted") or 0),
        "samples": samples,
    }
    print(
        f"  Result: {cluster_tmac_s:.1f} T-MAC/s ({cluster_tops_s:.1f} TOP/s) @ "
        f"{cluster_avg_w:.1f}W (peak {cluster_peak_w:.1f}W, dW={dw:.1f}W, maxTemp={max_temp_c:.1f}C) -> "
        f"{tops_per_w} TOP/s/W | {tops_per_dw} TOP/s/dW",
        flush=True,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved idle-v3 sample to {out_path}", flush=True)
    return payload


def _parse_env_list(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Invalid --env {item!r}: expected KEY=VALUE")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Clean isolated KPI benchmark orchestrator for 4x DGX Sparks")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Run 4-Spark hardware & zero-traffic pre-flight check")
    mode.add_argument("--micro", action="store_true", help="Run multi-trial quiet-GPU microbenchmarks")
    mode.add_argument("--isolated-ab", action="store_true", help="Run isolated 127.0.0.1:8899 E2E + concurrent A/B")
    mode.add_argument("--idle-v3", action="store_true", help="Run clean 30s live 4-Spark V3 idle power/hashrate sample")

    # Pre-flight knobs
    ap.add_argument("--skip-preflight", action="store_true", help="Skip pre-flight check (not recommended)")
    ap.add_argument("--allow-clock-drift", action="store_true", help="Allow GPU clocks outside 2184-2190 MHz")
    ap.add_argument("--min-clock", type=float, default=2184.0)
    ap.add_argument("--max-clock", type=float, default=2190.0)
    ap.add_argument("--max-temp", type=float, default=72.0)
    ap.add_argument("--min-mem-gib", type=float, default=3.5)

    # Shared / ledger knobs
    ap.add_argument("--label", default="", help="Candidate run label / ID")
    ap.add_argument("--out", default="", help="Output JSON path (for --micro / --idle-v3)")
    ap.add_argument("--ledger", default=str(kpi_ledger.DEFAULT_LEDGER_PATH))
    ap.add_argument("--baseline", default="v0.3.3", help="Baseline run ID in KPI ledger (default: v0.3.3)")
    ap.add_argument("--tolerance", type=float, default=1.5, help="Regression gate tolerance %% (default: 1.5)")
    ap.add_argument("--restore-profile", default="high", help="Idle profile to restore in finally: (default: high)")
    ap.add_argument("--record", action="store_true", help="Record --micro or --idle-v3 results directly into ledger")
    ap.add_argument("--notes", default="")

    # --micro knobs
    ap.add_argument("--trials", type=int, default=3, help="Number of trials per microbenchmark (default: 3)")
    ap.add_argument("--only", default="", help="Comma-separated microbenchmarks to run")
    ap.add_argument("--settle-s", type=float, default=2.0)

    # --isolated-ab knobs
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env override for isolated :8899")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--salt", default="v2")
    ap.add_argument("--conc-salt", default="sat1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--api-key-file", default="")
    ap.add_argument("--baseline-e2e", default=str(ROOT / "benchmarks" / "v032_iso_e2e_1024_lossless.json"))
    ap.add_argument("--off-concurrent", default="")
    ap.add_argument("--micro-json", default="")
    ap.add_argument("--idle-v3-json", default="")
    ap.add_argument("--skip-concurrent", action="store_true")
    ap.add_argument("--health-timeout", type=float, default=480.0)
    ap.add_argument("--no-wait-restore", action="store_true")

    # --idle-v3 knobs
    ap.add_argument("--duration", type=int, default=30, help="Live V3 idle sample duration in seconds (default: 30)")
    ap.add_argument("--quiet-idle-w", type=float, default=None, help="Quiet 0%% idle baseline cluster Watts")
    ap.add_argument("--allow-contaminated", action="store_true")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    ts = int(time.time())
    label = args.label or f"cand_{ts}"

    if args.preflight:
        pf = run_preflight(
            min_clock_mhz=args.min_clock,
            max_clock_mhz=args.max_clock,
            max_temp_c=args.max_temp,
            min_mem_gib=args.min_mem_gib,
            allow_clock_drift=args.allow_clock_drift,
        )
        print_preflight(pf)
        return 0 if pf["ok"] else 1

    if not args.skip_preflight:
        pf = run_preflight(
            min_clock_mhz=args.min_clock,
            max_clock_mhz=args.max_clock,
            max_temp_c=args.max_temp,
            min_mem_gib=args.min_mem_gib,
            require_service_up=args.idle_v3,
            allow_clock_drift=args.allow_clock_drift,
        )
        print_preflight(pf)
        if not pf["ok"]:
            print("Aborting: pre-flight check failed. Fix hardware/traffic state or pass --skip-preflight.", file=sys.stderr)
            return 1

    if args.micro:
        out_p = Path(args.out) if args.out else (ROOT / "benchmarks" / f"micro_{label}.json")
        only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
        payload = run_micro_suite(
            trials=args.trials,
            root=ROOT,
            only=only_set,
            settle_s=args.settle_s,
            restore_profile=args.restore_profile,
            out_path=out_p,
        )
        if args.record:
            kpi_ledger.record_run(
                run_id=label,
                ledger_path=Path(args.ledger),
                micro_path=out_p,
                baseline_id=args.baseline,
                tolerance_pct=args.tolerance,
                notes=args.notes or f"Quiet-GPU microbench ({args.trials} trials)",
            )
        return 0 if payload.get("zk_proof_ok", True) else 2

    if args.isolated_ab:
        api_key = args.api_key
        if not api_key and args.api_key_file:
            api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip()
        res = run_isolated_ab(
            label=label,
            root=ROOT,
            ledger_path=Path(args.ledger),
            baseline_id=args.baseline,
            baseline_e2e_path=Path(args.baseline_e2e) if args.baseline_e2e else None,
            off_concurrent_path=Path(args.off_concurrent) if args.off_concurrent else None,
            micro_path=Path(args.micro_json) if args.micro_json else None,
            idle_v3_path=Path(args.idle_v3_json) if args.idle_v3_json else None,
            extra_env=_parse_env_list(args.env),
            max_tokens=args.max_tokens,
            salt=args.salt,
            conc_salt=args.conc_salt,
            api_key=api_key,
            skip_concurrent=args.skip_concurrent,
            tolerance_pct=args.tolerance,
            health_timeout_s=args.health_timeout,
            restore_profile=args.restore_profile,
            wait_restore=not args.no_wait_restore,
            notes=args.notes,
        )
        ledger = kpi_ledger.load_ledger(Path(args.ledger))
        print("\n" + kpi_ledger.format_markdown_report(ledger, baseline_id=args.baseline), end="")
        gate = res.get("gate") or {}
        return int(gate.get("exit_code", 0))

    if args.idle_v3:
        out_p = Path(args.out) if args.out else (ROOT / "benchmarks" / f"idle_v3_{label}.json")
        run_idle_v3_sample(
            duration_s=args.duration,
            quiet_idle_w=args.quiet_idle_w,
            ledger_path=Path(args.ledger),
            out_path=out_p,
            allow_contaminated=args.allow_contaminated,
        )
        if args.record:
            kpi_ledger.record_run(
                run_id=label,
                ledger_path=Path(args.ledger),
                idle_v3_path=out_p,
                baseline_id=args.baseline,
                tolerance_pct=args.tolerance,
                notes=args.notes or f"Live {args.duration}s 4-Spark V3 idle sample",
            )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
