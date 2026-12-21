#!/usr/bin/env python3
"""Lightweight, zero-dependency thermal-aware watchdog & self-healer for 4x DGX Spark Pearl mining.

Features:
  - Turnkey idle profiles (off / low / med [Recommended] / high) with machine-impact guidance
  - Continuous 4-Spark GPU temperature & power monitoring (protects warmer units like spark-3/4)
  - Smooth hysteresis thermal backoff (-10% at warn_temp_c, 0% at crit_temp_c, +5% recovery at warn-5C)
  - Non-invasive user-override tracking (never fights manual `pearl-ctl.sh pct` or sparkDash slider)
  - Gateway self-healing: auto-restarts `pearl-gateway-mainnet.service` if wedged (>150s stale job
    or >60s disconnected) WITHOUT disturbing the 106 GiB DeepSeek LLM engine
  - Writes atomic JSON telemetry to ~/dsgb10/service/run/pearl_watchdog_status.json
"""
import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

RUN_DIR = Path.home() / "dsgb10/service/run"
PCT_FILE = RUN_DIR / "pearl_idle_pct"
PROFILE_FILE = RUN_DIR / "pearl_profile"
GW_STATS_FILE = RUN_DIR / "pearl_gateway_stats.json"
STATUS_FILE = RUN_DIR / "pearl_watchdog_status.json"

PROFILES = {
    "off": {
        "target_pct": 0,
        "warn_temp_c": 70.0,
        "crit_temp_c": 82.0,
        "impact": "Zero idle load (~45-50W cluster, ~50C, inference PoUW only)",
        "recommended": False,
    },
    "low": {
        "target_pct": 20,
        "warn_temp_c": 68.0,
        "crit_temp_c": 78.0,
        "impact": "Whisper-quiet (~97W cluster, ~54C, zero thermal wear)",
        "recommended": False,
    },
    "med": {
        "target_pct": 45,
        "warn_temp_c": 75.0,
        "crit_temp_c": 82.0,
        "impact": "Recommended sweet spot (~230W cluster, ~62-66C, ~71% max hashrate, offsets power bill)",
        "recommended": True,
    },
    "high": {
        "target_pct": 100,
        "warn_temp_c": 80.0,
        "crit_temp_c": 84.0,
        "impact": "Max throughput (~340W cluster, ~70-80C, active thermal backoff enabled)",
        "recommended": False,
    },
}


class WatchdogController:
    """Pure state machine for thermal backoff, hysteresis recovery, and gateway self-healing."""

    def __init__(
        self,
        profile: str = "med",
        hysteresis_c: float = 5.0,
        step_down_pct: int = 10,
        step_up_pct: int = 5,
        min_active_pct: int = 10,
        stale_job_s: float = 150.0,
        gw_disconnect_s: float = 60.0,
        gw_restart_cooldown_s: float = 300.0,
    ):
        self.hysteresis_c = hysteresis_c
        self.step_down_pct = step_down_pct
        self.step_up_pct = step_up_pct
        self.min_active_pct = min_active_pct
        self.stale_job_s = stale_job_s
        self.gw_disconnect_s = gw_disconnect_s
        self.gw_restart_cooldown_s = gw_restart_cooldown_s

        self.profile_name = profile if profile in PROFILES else "med"
        p = PROFILES[self.profile_name]
        self.target_pct = int(p["target_pct"])
        self.effective_pct = int(p["target_pct"])
        self.warn_temp_c = float(p["warn_temp_c"])
        self.crit_temp_c = float(p["crit_temp_c"])

        self.thermal_state = "cool"
        self.last_action = "initialized"
        self.last_action_ts = 0.0
        self.gw_unhealthy_since = 0.0
        self.last_gw_restart_ts = 0.0
        self.gw_restarts = 0
        self.thermal_backoffs = 0

    def apply_profile(self, name: str, now_ts: float) -> int:
        if name not in PROFILES:
            return self.effective_pct
        p = PROFILES[name]
        self.profile_name = name
        self.target_pct = int(p["target_pct"])
        self.effective_pct = int(p["target_pct"])
        self.warn_temp_c = float(p["warn_temp_c"])
        self.crit_temp_c = float(p["crit_temp_c"])
        self.last_action = f"profile->{name} ({self.target_pct}%)"
        self.last_action_ts = now_ts
        return self.effective_pct

    def apply_manual_pct(self, pct: int, now_ts: float) -> None:
        pct = max(0, min(100, int(pct)))
        self.target_pct = pct
        self.effective_pct = pct
        # Infer closest profile thresholds for custom slider values
        if pct == 0:
            self.profile_name = "off"
        elif pct <= 25:
            self.profile_name = "low"
        elif pct <= 60:
            self.profile_name = "med"
        else:
            self.profile_name = "high"
        p = PROFILES[self.profile_name]
        self.warn_temp_c = float(p["warn_temp_c"])
        self.crit_temp_c = float(p["crit_temp_c"])
        self.last_action = f"manual_pct->{pct}% (bounds={self.profile_name})"
        self.last_action_ts = now_ts

    def step_thermal(self, spark_temps_c: dict[str, float], now_ts: float) -> tuple[int, bool]:
        """Compute next effective idle_pct from all Sparks' GPU temperatures.
        Returns (new_effective_pct, changed).
        """
        if not spark_temps_c:
            return self.effective_pct, False

        hottest_host = max(spark_temps_c, key=lambda k: spark_temps_c[k])
        max_t = spark_temps_c[hottest_host]

        if self.target_pct <= 0:
            self.thermal_state = "idle_off"
            if self.effective_pct != 0:
                self.effective_pct = 0
                return 0, True
            return 0, False

        prev = self.effective_pct
        if max_t >= self.crit_temp_c:
            self.thermal_state = "critical_cutoff"
            self.effective_pct = 0
            if self.effective_pct != prev:
                self.thermal_backoffs += 1
                self.last_action = f"crit_cutoff: {hottest_host}={max_t:.1f}C >= {self.crit_temp_c:.0f}C -> 0%"
                self.last_action_ts = now_ts
        elif max_t >= self.warn_temp_c:
            self.thermal_state = "throttled"
            floor = min(self.min_active_pct, self.target_pct)
            self.effective_pct = max(floor, self.effective_pct - self.step_down_pct)
            if self.effective_pct != prev:
                self.thermal_backoffs += 1
                self.last_action = (
                    f"thermal_backoff: {hottest_host}={max_t:.1f}C >= {self.warn_temp_c:.0f}C "
                    f"-> {prev}%->{self.effective_pct}%"
                )
                self.last_action_ts = now_ts
        elif max_t <= (self.warn_temp_c - self.hysteresis_c):
            if self.effective_pct < self.target_pct:
                self.thermal_state = "recovering"
                self.effective_pct = min(self.target_pct, self.effective_pct + self.step_up_pct)
                self.last_action = (
                    f"thermal_recover: {hottest_host}={max_t:.1f}C <= {self.warn_temp_c - self.hysteresis_c:.0f}C "
                    f"-> {prev}%->{self.effective_pct}%"
                )
                self.last_action_ts = now_ts
            else:
                self.thermal_state = "cool"
        else:
            # Inside hysteresis deadband [warn-5C, warn): hold steady!
            self.thermal_state = "warm_hold" if self.effective_pct < self.target_pct else "warm"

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


def sample_cluster_telemetry(hosts: list[str]) -> dict[str, dict]:
    """Read GPU temp & power across all cluster nodes in parallel via nvidia-smi."""
    def _one(host: str):
        query = "nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.gr --format=csv,noheader,nounits"
        cmd = (
            ["bash", "-lc", query]
            if host in ("localhost", "127.0.0.1", hosts[0])
            else ["ssh", "-o", "ConnectTimeout=2", "-o", "BatchMode=yes", host, query]
        )
        try:
            out = subprocess.check_output(cmd, text=True, timeout=4).strip()
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return host, {
                "power_w": round(float(parts[0]), 2),
                "temp_c": round(float(parts[1]), 1),
                "clock_mhz": int(float(parts[2])) if len(parts) > 2 else 0,
            }
        except Exception:
            return host, None

    res = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        for host, d in ex.map(_one, hosts):
            if d is not None:
                res[host] = d
    return res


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
Description=Pearl 4x DGX Spark Thermal & Self-Healing Watchdog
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
    ap = argparse.ArgumentParser(description="Pearl 4x DGX Spark thermal & self-healing watchdog")
    ap.add_argument("--hosts", default="spark-1,spark-2,spark-3,spark-4",
                    help="Comma-separated cluster hostnames (first is local head node)")
    ap.add_argument("--interval", type=float, default=10.0, help="Polling interval in seconds")
    ap.add_argument("--gw-service", default="pearl-gateway-mainnet.service",
                    help="Systemd user unit to restart if gateway wedges")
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

    # Seed initial profile/pct from disk if present
    init_prof = PROFILE_FILE.read_text().strip().lower() if PROFILE_FILE.exists() else "med"
    ctrl = WatchdogController(profile=init_prof if init_prof in PROFILES else "med")
    last_prof_mtime = PROFILE_FILE.stat().st_mtime if PROFILE_FILE.exists() else 0.0
    disk_pct = read_int_file(PCT_FILE)
    if disk_pct is not None and not PROFILE_FILE.exists():
        ctrl.apply_manual_pct(disk_pct, time.time())
    last_written_pct = read_int_file(PCT_FILE)
    last_pct_mtime = PCT_FILE.stat().st_mtime if PCT_FILE.exists() else 0.0

    print(
        f"pearl-watchdog: started (hosts={hosts}, profile={ctrl.profile_name}, "
        f"target={ctrl.target_pct}%, warn={ctrl.warn_temp_c}C, crit={ctrl.crit_temp_c}C)",
        flush=True,
    )

    while not stop_flag:
        now = time.time()

        # 1. Detect profile changes from pearl-ctl.sh profile <off|low|med|high>
        if PROFILE_FILE.exists():
            pmt = PROFILE_FILE.stat().st_mtime
            if pmt != last_prof_mtime:
                last_prof_mtime = pmt
                pname = PROFILE_FILE.read_text().strip().lower()
                if pname in PROFILES:
                    new_pct = ctrl.apply_profile(pname, now)
                    write_pct_file(new_pct)
                    last_written_pct = new_pct
                    last_pct_mtime = PCT_FILE.stat().st_mtime
                    print(f"pearl-watchdog: applied profile '{pname}' -> {new_pct}%", flush=True)

        # 2. Detect manual pct slider changes from sparkDash / pearl-ctl.sh pct
        if PCT_FILE.exists():
            mt = PCT_FILE.stat().st_mtime
            if mt != last_pct_mtime:
                last_pct_mtime = mt
                cur_disk = read_int_file(PCT_FILE)
                if cur_disk is not None and cur_disk != last_written_pct:
                    ctrl.apply_manual_pct(cur_disk, now)
                    last_written_pct = cur_disk
                    print(f"pearl-watchdog: detected manual pct -> {cur_disk}% (bounds={ctrl.profile_name})", flush=True)

        # 3. Sample all 4 Sparks & apply thermal hysteresis guard
        telem = sample_cluster_telemetry(hosts)
        temps = {h: v["temp_c"] for h, v in telem.items()}
        new_pct, changed = ctrl.step_thermal(temps, now)
        if changed:
            write_pct_file(new_pct)
            last_written_pct = new_pct
            last_pct_mtime = PCT_FILE.stat().st_mtime
            print(f"pearl-watchdog: {ctrl.last_action}", flush=True)

        # 4. Check gateway self-healing (never touches the LLM engine!)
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

        # 5. Write atomic status JSON for pearl-ctl.sh status & sparkDash
        hottest_host = max(temps, key=lambda k: temps[k]) if temps else ""
        hottest_temp = temps[hottest_host] if hottest_host else 0.0
        cluster_w = round(sum(v["power_w"] for v in telem.values()), 2)
        status = {
            "ts": int(now),
            "profile": ctrl.profile_name,
            "recommended_profile": "med",
            "profile_impact": PROFILES[ctrl.profile_name]["impact"],
            "target_idle_pct": ctrl.target_pct,
            "effective_idle_pct": ctrl.effective_pct,
            "warn_temp_c": ctrl.warn_temp_c,
            "crit_temp_c": ctrl.crit_temp_c,
            "thermal_state": ctrl.thermal_state,
            "hottest_spark": hottest_host,
            "hottest_temp_c": hottest_temp,
            "cluster_power_w": cluster_w,
            "sparks": telem,
            "thermal_backoffs": ctrl.thermal_backoffs,
            "gateway_restarts": ctrl.gw_restarts,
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

        # Interruptible sleep
        deadline = time.time() + args.interval
        while not stop_flag and time.time() < deadline:
            time.sleep(min(0.5, max(0.0, deadline - time.time())))


if __name__ == "__main__":
    main()
