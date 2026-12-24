#!/usr/bin/env python3
"""Lightweight, zero-dependency closed-loop thermal controller & self-healer for 4x DGX Spark Pearl mining.

Temperature-first idle profiles (auto-tunes live GPU power % to hold the hottest Spark at target °C):
  - off  : Idle mining off (0%, inference PoUW only)
  - low  : Target <= 62°C (whisper-quiet, cool desk cluster; auto-ramps 0..50%)
  - med  : Target <= 70°C (RECOMMENDED longevity/hashrate sweet spot; auto-ramps 0..85%)
  - high : Target <= 78°C (max safe hashrate; auto-ramps 0..100%)

Also supports manual fixed-% override via `pearl-ctl.sh pct <0-100>` or sparkDash slider (still
protected by the 84°C critical safety cutoff), and auto-heals a wedged Stratum gateway (>150s stale
job or >60s disconnected) WITHOUT restarting the 106 GiB DeepSeek LLM engine.
"""
import argparse
import concurrent.futures
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RUN_DIR = Path.home() / "dsgb10/service/run"
PCT_FILE = RUN_DIR / "pearl_idle_pct"
PROFILE_FILE = RUN_DIR / "pearl_profile"
GW_STATS_FILE = RUN_DIR / "pearl_gateway_stats.json"
STATS_FILE = RUN_DIR / "pearl_stats.json"
STATUS_FILE = RUN_DIR / "pearl_watchdog_status.json"

PROFILES = {
    "off": {
        "target_temp_c": 0.0,
        "crit_temp_c": 82.0,
        "seed_pct": 0,
        "max_pct": 0,
        "impact": "Inference PoUW only (idle mining off, zero idle fan noise)",
        "recommended": False,
    },
    "low": {
        "target_temp_c": 62.0,
        "crit_temp_c": 74.0,
        "seed_pct": 20,
        "max_pct": 50,
        "impact": "Cool & whisper-quiet — holds hottest Spark <= 62°C (auto-tunes power %)",
        "recommended": False,
    },
    "med": {
        "target_temp_c": 70.0,
        "crit_temp_c": 80.0,
        "seed_pct": 45,
        "max_pct": 85,
        "impact": "Recommended sweet spot — holds hottest Spark <= 70°C (auto-tunes power %)",
        "recommended": True,
    },
    "high": {
        "target_temp_c": 78.0,
        "crit_temp_c": 84.0,
        "seed_pct": 75,
        "max_pct": 100,
        "impact": "Max safe hashrate — holds hottest Spark <= 78°C (up to 100% power)",
        "recommended": False,
    },
}


class WatchdogController:
    """Closed-loop thermal controller + gateway self-healing state machine."""

    def __init__(
        self,
        profile: str = "med",
        deadband_low_c: float = 2.5,
        deadband_high_c: float = 1.5,
        adjust_cooldown_s: float = 20.0,
        post_infer_grace_s: float = 25.0,
        stale_job_s: float = 480.0,
        gw_disconnect_s: float = 60.0,
        gw_restart_cooldown_s: float = 300.0,
        vision_unhealthy_s: float = 30.0,
        vision_restart_cooldown_s: float = 180.0,
        min_mem_gib: float = 2.0,
    ):
        self.deadband_low_c = deadband_low_c
        self.deadband_high_c = deadband_high_c
        self.adjust_cooldown_s = adjust_cooldown_s
        self.post_infer_grace_s = post_infer_grace_s
        self.stale_job_s = stale_job_s
        self.gw_disconnect_s = gw_disconnect_s
        self.gw_restart_cooldown_s = gw_restart_cooldown_s
        self.vision_unhealthy_s = vision_unhealthy_s
        self.vision_restart_cooldown_s = vision_restart_cooldown_s
        self.min_mem_gib = min_mem_gib

        self.mode = "thermal"  # "thermal" (profile-driven) or "manual" (fixed slider %)
        self.profile_name = profile if profile in PROFILES else "med"
        p = PROFILES[self.profile_name]
        self.target_temp_c = float(p["target_temp_c"])
        self.crit_temp_c = float(p["crit_temp_c"])
        self.max_pct = int(p["max_pct"])
        self.target_pct = int(p["seed_pct"])
        self.effective_pct = int(p["seed_pct"])

        self.thermal_state = "idle_off" if self.profile_name == "off" else "tracking"
        self.last_action = f"initialized ({self.profile_name})"
        self.last_action_ts = 0.0
        self.last_adjust_ts = 0.0
        self.last_infer_ts = 0.0
        self.prev_max_t: float | None = None
        self.gw_unhealthy_since = 0.0
        self.last_gw_restart_ts = 0.0
        self.gw_restarts = 0
        self.infer_gw_unhealthy_since = 0.0
        self.last_infer_gw_restart_ts = 0.0
        self.infer_gw_restarts = 0
        self.vision_unhealthy_since = 0.0
        self.last_vision_restart_ts = 0.0
        self.vision_restarts = 0
        self.thermal_adjustments = 0

    def apply_profile(self, name: str, now_ts: float, keep_current_pct: bool = False) -> int:
        if name not in PROFILES:
            return self.effective_pct
        p = PROFILES[name]
        self.mode = "thermal"
        self.profile_name = name
        self.target_temp_c = float(p["target_temp_c"])
        self.crit_temp_c = float(p["crit_temp_c"])
        self.max_pct = int(p["max_pct"])
        self.target_pct = int(p["seed_pct"])
        if name == "off":
            self.effective_pct = 0
            self.thermal_state = "idle_off"
        elif keep_current_pct and self.effective_pct > 0:
            self.effective_pct = min(self.max_pct, self.effective_pct)
        else:
            self.effective_pct = int(p["seed_pct"])
        self.last_action = (
            f"profile->{name} (off)"
            if name == "off"
            else f"profile->{name} (target <={self.target_temp_c:.0f}C, start {self.effective_pct}%)"
        )
        self.last_action_ts = now_ts
        self.last_adjust_ts = now_ts
        self.prev_max_t = None
        return self.effective_pct

    def apply_manual_pct(self, pct: int, now_ts: float) -> None:
        pct = max(0, min(100, int(pct)))
        self.mode = "manual"
        self.profile_name = "off" if pct == 0 else "custom"
        self.target_pct = pct
        self.effective_pct = pct
        self.target_temp_c = 0.0
        self.crit_temp_c = 84.0
        self.max_pct = pct
        self.thermal_state = "idle_off" if pct == 0 else "manual"
        self.last_action = f"manual_pct->{pct}% (crit guard 84C)"
        self.last_action_ts = now_ts

    def step_thermal(
        self,
        spark_temps_c: dict[str, float],
        now_ts: float,
        infer_active: bool = False,
        min_mem_avail_gib: float | None = None,
        mem_tight_host: str = "",
    ) -> tuple[int, bool]:
        """Derivative-damped, inference-aware & memory-guarded closed-loop thermal control.
        Steers effective_pct smoothly to hold the hottest Spark at <= target_temp_c
        without sawtooth oscillation or ratcheting idle to 0% during LLM inference bursts.
        Returns (new_effective_pct, changed).
        """
        if not spark_temps_c:
            return self.effective_pct, False

        hottest_host = max(spark_temps_c, key=lambda k: spark_temps_c[k])
        max_t = spark_temps_c[hottest_host]
        prev = self.effective_pct
        slope = (max_t - self.prev_max_t) if self.prev_max_t is not None else 0.0
        self.prev_max_t = max_t

        # Off profile
        if self.profile_name == "off" or (self.mode == "manual" and self.target_pct <= 0):
            self.thermal_state = "idle_off"
            self.effective_pct = 0
            return 0, (self.effective_pct != prev)

        # Universal critical safety cutoff (always active, even during inference)
        if max_t >= self.crit_temp_c:
            self.thermal_state = "critical_cutoff"
            self.effective_pct = 0
            if self.effective_pct != prev:
                self.thermal_adjustments += 1
                self.last_adjust_ts = now_ts
                self.last_action = f"crit_cutoff: {hottest_host}={max_t:.1f}C >= {self.crit_temp_c:.0f}C -> 0%"
                self.last_action_ts = now_ts
            return self.effective_pct, (self.effective_pct != prev)

        # Unified-memory OOM safety guard: pause idle mining if any Spark drops below min_mem_gib
        if min_mem_avail_gib is not None and min_mem_avail_gib < self.min_mem_gib:
            self.thermal_state = "mem_guard"
            self.effective_pct = 0
            if self.effective_pct != prev:
                self.thermal_adjustments += 1
                self.last_adjust_ts = now_ts
                who = mem_tight_host or "cluster"
                self.last_action = (
                    f"mem_guard: {who} MemAvailable={min_mem_avail_gib:.2f}GiB < {self.min_mem_gib:.1f}GiB -> 0%"
                )
                self.last_action_ts = now_ts
            return self.effective_pct, (self.effective_pct != prev)
        if (
            self.thermal_state == "mem_guard"
            and min_mem_avail_gib is not None
            and min_mem_avail_gib < (self.min_mem_gib + 1.0)
        ):
            return self.effective_pct, False

        # Manual fixed-% mode: hold user's exact % unless crit_temp_c tripped
        if self.mode == "manual":
            if self.effective_pct < self.target_pct and max_t <= (self.crit_temp_c - 6.0):
                self.effective_pct = min(self.target_pct, self.effective_pct + 10)
                self.thermal_state = "recovering"
                self.last_adjust_ts = now_ts
                self.last_action = f"manual_recover: {hottest_host}={max_t:.1f}C -> {self.effective_pct}%"
                self.last_action_ts = now_ts
                return self.effective_pct, True
            self.thermal_state = "manual"
            return self.effective_pct, False

        # During active LLM inference, the engine already pauses idle mining.
        # Freeze effective_pct instead of letting prefill heat ratchet idle down to 0%.
        if infer_active:
            self.last_infer_ts = now_ts
            self.thermal_state = "infer_yield"
            return self.effective_pct, False

        # Closed-loop PD thermal profile control around target_temp_c
        err = max_t - self.target_temp_c
        if err > self.deadband_high_c:
            # Brief cooldown grace right after inference so residual prefill heat settles first
            if self.last_infer_ts > 0.0 and (now_ts - self.last_infer_ts) < self.post_infer_grace_s:
                self.thermal_state = "post_infer_cool"
                return self.effective_pct, False
            # Derivative damping: if already cooling by >=0.4C since last tick, hold steady
            if slope <= -0.4:
                self.thermal_state = "cooling_hold"
                return self.effective_pct, False
            if self.last_adjust_ts > 0.0 and (now_ts - self.last_adjust_ts) < self.adjust_cooldown_s:
                self.thermal_state = "cooling"
                return self.effective_pct, False
            step = max(2, min(7, int(round(err * 1.5))))
            self.effective_pct = max(0, self.effective_pct - step)
            self.thermal_state = "cooling"
            if self.effective_pct != prev:
                self.thermal_adjustments += 1
                self.last_adjust_ts = now_ts
                self.last_action = (
                    f"thermal_down: {hottest_host}={max_t:.1f}C > {self.target_temp_c:.0f}C "
                    f"-> {prev}%->{self.effective_pct}%"
                )
                self.last_action_ts = now_ts
        elif err < -self.deadband_low_c:
            # Derivative damping: if already warming by >=0.4C since last tick, hold steady
            if slope >= 0.4:
                self.thermal_state = "ramping_hold"
                return self.effective_pct, False
            if self.effective_pct < self.max_pct:
                if self.last_adjust_ts > 0.0 and (now_ts - self.last_adjust_ts) < self.adjust_cooldown_s:
                    self.thermal_state = "ramping"
                    return self.effective_pct, False
                step = max(1, min(5, int(round((-err) * 0.9))))
                self.effective_pct = min(self.max_pct, self.effective_pct + step)
                self.thermal_state = "ramping"
                if self.effective_pct != prev:
                    self.thermal_adjustments += 1
                    self.last_adjust_ts = now_ts
                    self.last_action = (
                        f"thermal_up: {hottest_host}={max_t:.1f}C < {self.target_temp_c:.0f}C "
                        f"-> {prev}%->{self.effective_pct}%"
                    )
                    self.last_action_ts = now_ts
            else:
                self.thermal_state = "at_cap"
        else:
            # Locked inside [target - 2.5C, target + 1.5C]: zero oscillation!
            self.thermal_state = "locked"

        return self.effective_pct, (self.effective_pct != prev)

    def check_gateway_heal(self, gw_stats: dict | None, now_ts: float) -> tuple[bool, str]:
        """Return (should_restart_gateway, reason) without touching the LLM engine."""
        if not gw_stats:
            return False, ""
        connected = bool(gw_stats.get("connected", False))
        job_age = gw_stats.get("job_age_s")
        file_ts = float(gw_stats.get("ts", 0) or 0)
        file_stale = (file_ts > 0 and (now_ts - file_ts) > self.stale_job_s)

        reason = ""
        if not connected:
            if self.gw_unhealthy_since == 0.0:
                self.gw_unhealthy_since = now_ts
            elif (now_ts - self.gw_unhealthy_since) >= self.gw_disconnect_s:
                reason = f"gateway disconnected for {int(now_ts - self.gw_unhealthy_since)}s"
        elif job_age is not None and float(job_age) > self.stale_job_s:
            reason = f"gateway job stale ({float(job_age):.0f}s > {self.stale_job_s:.0f}s)"
        elif file_stale:
            reason = f"gateway stats frozen ({int(now_ts - file_ts)}s)"
        else:
            self.gw_unhealthy_since = 0.0
            return False, ""

        if reason and (now_ts - self.last_gw_restart_ts) >= self.gw_restart_cooldown_s:
            self.last_gw_restart_ts = now_ts
            self.gw_unhealthy_since = 0.0
            self.gw_restarts += 1
            self.last_action = f"self_heal_gateway: {reason}"
            self.last_action_ts = now_ts
            return True, reason
        return False, ""

    def check_infer_gateway_heal(self, pearl_stats: dict | None, now_ts: float) -> tuple[bool, str]:
        """Return (should_restart_infer_gateway, reason) if the V4 FP8 inference gateway wedges."""
        if not pearl_stats or not pearl_stats.get("infer_network"):
            return False, ""
        connected = bool(pearl_stats.get("infer_gateway_connected", True))
        if not connected:
            if self.infer_gw_unhealthy_since == 0.0:
                self.infer_gw_unhealthy_since = now_ts
            elif (now_ts - self.infer_gw_unhealthy_since) >= self.gw_disconnect_s:
                if (now_ts - self.last_infer_gw_restart_ts) >= self.gw_restart_cooldown_s:
                    dur = int(now_ts - self.infer_gw_unhealthy_since)
                    self.last_infer_gw_restart_ts = now_ts
                    self.infer_gw_unhealthy_since = 0.0
                    self.infer_gw_restarts += 1
                    reason = f"infer gateway ({pearl_stats.get('infer_network')}) disconnected for {dur}s"
                    self.last_action = f"self_heal_infer_gateway: {reason}"
                    self.last_action_ts = now_ts
                    return True, reason
        else:
            self.infer_gw_unhealthy_since = 0.0
        return False, ""

    def check_vision_heal(self, vision_healthy: bool, vision_err: str, now_ts: float) -> tuple[bool, str]:
        """Return (should_restart_vision, reason) if vision_encoder.py fails real CUDA/image probes."""
        if vision_healthy:
            self.vision_unhealthy_since = 0.0
            return False, ""
        if self.vision_unhealthy_since == 0.0:
            self.vision_unhealthy_since = now_ts
            return False, ""
        dur = now_ts - self.vision_unhealthy_since
        cooldown_ok = (
            self.last_vision_restart_ts == 0.0
            or (now_ts - self.last_vision_restart_ts) >= self.vision_restart_cooldown_s
        )
        if dur >= self.vision_unhealthy_s and cooldown_ok:
            self.last_vision_restart_ts = now_ts
            self.vision_unhealthy_since = 0.0
            self.vision_restarts += 1
            detail = (vision_err or "").strip()
            reason = (
                f"vision encoder unhealthy for {int(dur)}s ({detail})"
                if detail
                else f"vision encoder unhealthy for {int(dur)}s"
            )
            self.last_action = f"self_heal_vision: {reason}"
            self.last_action_ts = now_ts
            return True, reason
        return False, ""


def sample_cluster_telemetry(hosts: list[str]) -> dict[str, dict]:
    """Read GPU temp, power, clock & MemAvailable across all cluster nodes via pooled SSH ControlMaster."""
    def _one(host: str):
        query = (
            "nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.gr "
            "--format=csv,noheader,nounits | head -n1; "
            "awk '/^MemAvailable:/{printf \"MEM_MIB=%d\\n\", int($2/1024)}' /proc/meminfo"
        )
        cmd = (
            ["bash", "-lc", query]
            if host in ("localhost", "127.0.0.1", hosts[0])
            else [
                "ssh",
                "-o", "ConnectTimeout=2",
                "-o", "BatchMode=yes",
                "-o", "ControlMaster=auto",
                "-o", "ControlPersist=300",
                "-o", "ControlPath=/tmp/pearl-wd-%r@%h",
                host,
                query,
            ]
        )
        try:
            out = subprocess.check_output(cmd, text=True, timeout=4).strip()
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            parts = [p.strip() for p in lines[0].split(",")]
            mem_gib = None
            for ln in lines[1:]:
                if ln.startswith("MEM_MIB="):
                    mem_gib = round(float(ln.split("=", 1)[1]) / 1024.0, 2)
            entry = {
                "power_w": round(float(parts[0]), 2),
                "temp_c": round(float(parts[1]), 1),
                "clock_mhz": int(float(parts[2])) if len(parts) > 2 else 0,
            }
            if mem_gib is not None:
                entry["mem_avail_gib"] = mem_gib
            return host, entry
        except Exception:
            return host, None

    res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        for host, d in ex.map(_one, hosts):
            if d is not None:
                res[host] = d
    return res


_VISION_PROBE_PAYLOAD = (
    b'{"images":[{"data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}]}'
)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf.extend(chunk)
    return bytes(buf)


def check_vision_health(host: str, port: int, timeout: float = 5.0) -> tuple[bool, str]:
    """Send a framed 1x1 PNG probe to vision_encoder.py and verify ok=true (catches CUDA OOM)."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(struct.pack("<I", len(_VISION_PROBE_PAYLOAD)) + _VISION_PROBE_PAYLOAD)
            (hdr_len,) = struct.unpack("<I", _recv_exact(s, 4))
            if hdr_len == 0 or hdr_len > 1_048_576:
                return False, f"invalid reply header length {hdr_len}"
            hdr = json.loads(_recv_exact(s, hdr_len).decode("utf-8", errors="replace"))
            try:
                (data_len,) = struct.unpack("<Q", _recv_exact(s, 8))
                rem = min(data_len, 16 * 1024 * 1024)
                while rem > 0:
                    c = s.recv(min(rem, 65536))
                    if not c:
                        break
                    rem -= len(c)
            except OSError:
                pass
        if hdr.get("ok") is True:
            return True, ""
        err = str(hdr.get("error") or "vision encoder returned ok=false").splitlines()[0].strip()[:160]
        return False, err
    except Exception as e:
        return False, f"vision probe failed: {e}"


def heal_vision_encoder(vision_host: str, bind_host: str, bind_port: int) -> None:
    """Non-invasively defragment zone Normal (rootless MADV_HUGEPAGE) and restart vision_encoder.py."""
    script = f"""set -u
sudo -n sh -c 'echo 1 > /proc/sys/vm/compact_memory' >/dev/null 2>&1 || true
python3 - <<'PY' >/dev/null 2>&1 || true
import ctypes
def free_blocks():
    in_normal = False
    with open("/proc/zoneinfo") as f:
        for line in f:
            if line.startswith("Node "):
                in_normal = "zone   Normal" in line or line.rstrip().endswith("Normal")
            elif in_normal and "nr_free_pages_blocks" in line:
                return int(line.split()[-1])
    return 999999
if free_blocks() < 8192:
    libc = ctypes.CDLL("libc.so.6")
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    sz = 256 * 1024 * 1024
    addr = libc.mmap(None, sz, 3, 0x22, -1, 0)
    if addr and addr != ctypes.c_void_p(-1).value:
        try:
            libc.madvise(addr, sz, 14)
            for off in range(0, sz, 2 * 1024 * 1024):
                ctypes.c_ubyte.from_address(addr + off).value = 1
        finally:
            libc.munmap(addr, sz)
PY
d="$HOME/dsgb10/vision"
mkdir -p "$d/run" "$d/logs"
if [ -f "$d/run/vision.pid" ]; then
  p=$(cat "$d/run/vision.pid" 2>/dev/null || true)
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
    kill -TERM "$p" 2>/dev/null || true
    for _ in 1 2 3 4 5 6; do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$p" 2>/dev/null || true
  fi
fi
python3 - <<'PY' >/dev/null 2>&1 || true
import os, signal
skip = {{os.getpid(), os.getppid()}}
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in skip:
        continue
    try:
        argv = open(f"/proc/{{pid}}/cmdline", "rb").read().split(b"\x00")
        if argv and b"python" in os.path.basename(argv[0]) and any(b"vision_encoder.py" in a for a in argv[1:]):
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
PY
sleep 0.5
cd "$HOME" || exit 1
if [ -s "$d/run/vision.cmd" ]; then
  vcmd=$(cat "$d/run/vision.cmd")
  setsid nohup sh -c "exec $vcmd" > "$d/logs/vision.log" 2>&1 < /dev/null &
else
  setsid nohup "$HOME/venvs/vision/bin/python" -u dsgb10/vision/code/vision_encoder.py \\
    --model "$d/model" --host "{bind_host}" --port "{bind_port}" \\
    --max-images 50 --max-rows 55000 --cache-mb 2048 > "$d/logs/vision.log" 2>&1 < /dev/null &
fi
echo $! > "$d/run/vision.pid"
"""
    cmd = (
        ["bash", "-c", script]
        if vision_host in ("", "localhost", "127.0.0.1")
        else [
            "ssh",
            "-o", "ConnectTimeout=2",
            "-o", "BatchMode=yes",
            "-o", "ControlMaster=auto",
            "-o", "ControlPersist=300",
            "-o", "ControlPath=/tmp/pearl-wd-%r@%h",
            vision_host,
            script,
        ]
    )
    subprocess.run(cmd, timeout=20, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def check_tcp_port(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def check_inference_health(metrics_url: str = "http://127.0.0.1:8888/metrics") -> tuple[bool, bool]:
    """Return (dsfront_healthy, infer_active) from local DeepSeek-V4.1-Flash metrics."""
    try:
        with urllib.request.urlopen(metrics_url, timeout=0.6) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        active = False
        for line in text.splitlines():
            if line.startswith("tensorfold:requests_running ") or line.startswith("tensorfold:requests_waiting "):
                parts = line.split()
                if len(parts) >= 2 and float(parts[1]) > 0:
                    active = True
                    break
        return True, active
    except Exception:
        return False, False


def check_inference_active(metrics_url: str = "http://127.0.0.1:8888/metrics") -> bool:
    _, active = check_inference_health(metrics_url)
    return active


def read_int_file(path: Path) -> int | None:
    try:
        raw = path.read_text().strip()
        if raw.lower() == "max":
            return 100
        return int(round(float(raw)))
    except Exception:
        return None


def write_pct_file(pct: int) -> None:
    PCT_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(PCT_FILE) + ".tmp")
    tmp.write_text(f"{int(pct)}\n")
    os.replace(tmp, PCT_FILE)


def install_systemd(hosts: str, interval_s: float) -> None:
    svc_dir = Path.home() / ".config/systemd/user"
    svc_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    svc_path = svc_dir / "pearl-watchdog.service"
    svc_path.write_text(
        f"""[Unit]
Description=Pearl 4x DGX Spark Closed-Loop Thermal & Self-Healing Watchdog
After=network-online.target ds41f-1214.service

[Service]
Type=simple
ExecStart=/usr/bin/python3 -u {script} --hosts {hosts} --interval {interval_s}
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
"""
    )
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    subprocess.run(["systemctl", "--user", "enable", "--now", "pearl-watchdog.service"], check=False)
    print(f"Installed & started {svc_path}")


def main():
    ap = argparse.ArgumentParser(description="Pearl 4x DGX Spark closed-loop thermal & self-healing watchdog")
    ap.add_argument("--hosts", default="spark-1,spark-2,spark-3,spark-4",
                    help="Comma-separated cluster hostnames (first is local head node)")
    ap.add_argument("--interval", type=float, default=10.0, help="Polling interval in seconds")
    ap.add_argument("--gw-service", default="pearl-gateway-mainnet.service",
                    help="Systemd user unit to restart if gateway wedges")
    ap.add_argument("--vision-addr", default=os.environ.get("PEARL_VISION_ADDR", "10.99.0.2:18950"),
                    help="Vision encoder host:port for CUDA health probes")
    ap.add_argument("--vision-host", default=os.environ.get("PEARL_VISION_HOST", "spark-2"),
                    help="SSH host for remote vision encoder self-heal")
    ap.add_argument("--once", action="store_true", help="Run a single telemetry + decision cycle and exit")
    ap.add_argument("--install-systemd", action="store_true", help="Install and enable pearl-watchdog.service")
    args = ap.parse_args()

    if args.install_systemd:
        install_systemd(args.hosts, args.interval)
        return

    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    stop_flag = False

    def _sig(_s, _f):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    init_prof = PROFILE_FILE.read_text().strip().lower() if PROFILE_FILE.exists() else "med"
    ctrl = WatchdogController(profile=init_prof if init_prof in PROFILES else "med")
    last_prof_mtime = PROFILE_FILE.stat().st_mtime if PROFILE_FILE.exists() else 0.0
    disk_pct = read_int_file(PCT_FILE)
    if disk_pct is not None:
        if PROFILE_FILE.exists() and init_prof in PROFILES:
            ctrl.effective_pct = 0 if init_prof == "off" else min(ctrl.max_pct, max(0, disk_pct))
        else:
            ctrl.apply_manual_pct(disk_pct, time.time())
    last_written_pct = read_int_file(PCT_FILE)
    last_pct_mtime = PCT_FILE.stat().st_mtime if PCT_FILE.exists() else 0.0

    print(
        f"pearl-watchdog: started (mode={ctrl.mode}, profile={ctrl.profile_name}, "
        f"target_temp<={ctrl.target_temp_c:.0f}C, eff={ctrl.effective_pct}%, max={ctrl.max_pct}%)",
        flush=True,
    )

    while not stop_flag:
        now = time.time()

        # 1. Detect profile changes from sparkDash or pearl-ctl.sh profile <off|low|med|high>
        if PROFILE_FILE.exists():
            pmt = PROFILE_FILE.stat().st_mtime
            if pmt != last_prof_mtime:
                last_prof_mtime = pmt
                pname = PROFILE_FILE.read_text().strip().lower()
                if pname in PROFILES:
                    new_pct = ctrl.apply_profile(pname, now, keep_current_pct=False)
                    write_pct_file(new_pct)
                    last_written_pct = new_pct
                    last_pct_mtime = PCT_FILE.stat().st_mtime
                    print(f"pearl-watchdog: {ctrl.last_action}", flush=True)

        # 2. Detect manual pct slider changes from sparkDash / pearl-ctl.sh pct
        if PCT_FILE.exists():
            mt = PCT_FILE.stat().st_mtime
            if mt != last_pct_mtime:
                last_pct_mtime = mt
                cur_disk = read_int_file(PCT_FILE)
                if cur_disk is not None and cur_disk != last_written_pct:
                    ctrl.apply_manual_pct(cur_disk, now)
                    last_written_pct = cur_disk
                    print(f"pearl-watchdog: {ctrl.last_action}", flush=True)

        # 3. Sample all 4 Sparks & run derivative-damped, inference-aware & memory-guarded thermal control
        telem = sample_cluster_telemetry(hosts)
        temps = {h: v["temp_c"] for h, v in telem.items()}
        mems = {h: v["mem_avail_gib"] for h, v in telem.items() if "mem_avail_gib" in v}
        mem_tight_host = min(mems, key=lambda k: mems[k]) if mems else ""
        min_mem_gib = mems[mem_tight_host] if mem_tight_host else None
        dsfront_healthy, infer_active = check_inference_health()
        v_host, v_port_s = args.vision_addr.rsplit(":", 1)
        v_port = int(v_port_s)
        vision_healthy, vision_err = check_vision_health(v_host, v_port)
        new_pct, changed = ctrl.step_thermal(
            temps,
            now,
            infer_active=infer_active,
            min_mem_avail_gib=min_mem_gib,
            mem_tight_host=mem_tight_host,
        )
        if changed:
            write_pct_file(new_pct)
            last_written_pct = new_pct
            last_pct_mtime = PCT_FILE.stat().st_mtime
            print(f"pearl-watchdog: {ctrl.last_action}", flush=True)

        # 4. Check mainnet & testnet2 gateway self-healing (never touches the 106 GiB LLM engine!)
        gw_stats = None
        if GW_STATS_FILE.exists():
            try:
                gw_stats = json.loads(GW_STATS_FILE.read_text())
            except Exception:
                gw_stats = None
        should_heal, reason = ctrl.check_gateway_heal(gw_stats, now)
        if should_heal:
            print(f"pearl-watchdog: SELF-HEALING {args.gw_service} ({reason})", flush=True)
            subprocess.run(["systemctl", "--user", "restart", args.gw_service], check=False)

        pearl_stats = None
        if STATS_FILE.exists():
            try:
                pearl_stats = json.loads(STATS_FILE.read_text())
            except Exception:
                pearl_stats = None
        should_heal_inf, inf_reason = ctrl.check_infer_gateway_heal(pearl_stats, now)
        if should_heal_inf:
            print(f"pearl-watchdog: SELF-HEALING testnet2 gateway + bridge ({inf_reason})", flush=True)
            subprocess.run(
                [
                    "systemctl",
                    "--user",
                    "restart",
                    "pearl-gateway-testnet.service",
                    "pearl-gateway-bridge-testnet.service",
                ],
                check=False,
            )

        should_heal_vis, vis_reason = ctrl.check_vision_heal(vision_healthy, vision_err, now)
        if should_heal_vis:
            print(f"pearl-watchdog: SELF-HEALING vision encoder ({vis_reason})", flush=True)
            heal_vision_encoder(args.vision_host, v_host, v_port)

        # 5. Write atomic status JSON for pearl-ctl.sh & sparkDash
        hottest_host = max(temps, key=lambda k: temps[k]) if temps else ""
        hottest_temp = temps[hottest_host] if hottest_host else 0.0
        cluster_w = round(sum(v["power_w"] for v in telem.values()), 2)
        prof_impact = PROFILES[ctrl.profile_name]["impact"] if ctrl.profile_name in PROFILES else f"Manual fixed {ctrl.target_pct}%"
        status = {
            "ts": int(now),
            "mode": ctrl.mode,
            "profile": ctrl.profile_name,
            "recommended_profile": "med",
            "profile_impact": prof_impact,
            "target_temp_c": ctrl.target_temp_c,
            "warn_temp_c": ctrl.target_temp_c,
            "crit_temp_c": ctrl.crit_temp_c,
            "max_pct": ctrl.max_pct,
            "target_idle_pct": ctrl.target_pct,
            "effective_idle_pct": ctrl.effective_pct,
            "thermal_state": ctrl.thermal_state,
            "infer_active": infer_active,
            "dsfront_healthy": dsfront_healthy,
            "vision_healthy": vision_healthy,
            "vision_error": vision_err,
            "hottest_spark": hottest_host,
            "hottest_temp_c": hottest_temp,
            "min_mem_avail_gib": min_mem_gib,
            "mem_tight_spark": mem_tight_host,
            "cluster_power_w": cluster_w,
            "sparks": telem,
            "thermal_adjustments": ctrl.thermal_adjustments,
            "thermal_backoffs": ctrl.thermal_adjustments,
            "gateway_restarts": ctrl.gw_restarts,
            "infer_gateway_restarts": ctrl.infer_gw_restarts,
            "vision_restarts": ctrl.vision_restarts,
            "last_action": ctrl.last_action,
            "last_action_ts": int(ctrl.last_action_ts),
        }
        try:
            STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(str(STATUS_FILE) + ".tmp")
            tmp.write_text(json.dumps(status, indent=2) + "\n")
            os.replace(tmp, STATUS_FILE)
        except Exception:
            pass

        if args.once:
            print(json.dumps(status, indent=2))
            break

        deadline = time.time() + args.interval
        while not stop_flag and time.time() < deadline:
            # Wake up immediately (<0.5s) if user clicks a thermal profile or moves the slider!
            if PROFILE_FILE.exists() and PROFILE_FILE.stat().st_mtime != last_prof_mtime:
                break
            if PCT_FILE.exists() and PCT_FILE.stat().st_mtime != last_pct_mtime:
                break
            time.sleep(min(0.4, max(0.0, deadline - time.time())))


if __name__ == "__main__":
    main()
