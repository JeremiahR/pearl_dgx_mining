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
        deadband_low_c: float = 2.0,
        deadband_high_c: float = 1.0,
        stale_job_s: float = 150.0,
        gw_disconnect_s: float = 60.0,
        gw_restart_cooldown_s: float = 300.0,
    ):
        self.deadband_low_c = deadband_low_c
        self.deadband_high_c = deadband_high_c
        self.stale_job_s = stale_job_s
        self.gw_disconnect_s = gw_disconnect_s
        self.gw_restart_cooldown_s = gw_restart_cooldown_s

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
        self.gw_unhealthy_since = 0.0
        self.last_gw_restart_ts = 0.0
        self.gw_restarts = 0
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

    def step_thermal(self, spark_temps_c: dict[str, float], now_ts: float) -> tuple[int, bool]:
        """Closed-loop thermal control: steer effective_pct to keep hottest Spark at <= target_temp_c.
        Returns (new_effective_pct, changed).
        """
        if not spark_temps_c:
            return self.effective_pct, False

        hottest_host = max(spark_temps_c, key=lambda k: spark_temps_c[k])
        max_t = spark_temps_c[hottest_host]
        prev = self.effective_pct

        # Off profile
        if self.profile_name == "off" or (self.mode == "manual" and self.target_pct <= 0):
            self.thermal_state = "idle_off"
            self.effective_pct = 0
            return 0, (self.effective_pct != prev)

        # Universal critical safety cutoff
        if max_t >= self.crit_temp_c:
            self.thermal_state = "critical_cutoff"
            self.effective_pct = 0
            if self.effective_pct != prev:
                self.thermal_adjustments += 1
                self.last_action = f"crit_cutoff: {hottest_host}={max_t:.1f}C >= {self.crit_temp_c:.0f}C -> 0%"
                self.last_action_ts = now_ts
            return self.effective_pct, (self.effective_pct != prev)

        # Manual fixed-% mode: hold user's exact % unless crit_temp_c tripped
        if self.mode == "manual":
            if self.effective_pct < self.target_pct and max_t <= (self.crit_temp_c - 6.0):
                self.effective_pct = min(self.target_pct, self.effective_pct + 10)
                self.thermal_state = "recovering"
                self.last_action = f"manual_recover: {hottest_host}={max_t:.1f}C -> {self.effective_pct}%"
                self.last_action_ts = now_ts
                return self.effective_pct, True
            self.thermal_state = "manual"
            return self.effective_pct, False

        # Closed-loop thermal profile control around target_temp_c
        err = max_t - self.target_temp_c
        if err > self.deadband_high_c:
            # Too warm -> proportional step down (3%..15%)
            step = max(3, min(15, int(round(err * 2.5))))
            self.effective_pct = max(0, self.effective_pct - step)
            self.thermal_state = "cooling"
            if self.effective_pct != prev:
                self.thermal_adjustments += 1
                self.last_action = (
                    f"thermal_down: {hottest_host}={max_t:.1f}C > {self.target_temp_c:.0f}C "
                    f"-> {prev}%->{self.effective_pct}%"
                )
                self.last_action_ts = now_ts
        elif err < -self.deadband_low_c:
            # Cool headroom -> proportional step up (2%..8%) toward max_pct!
            if self.effective_pct < self.max_pct:
                step = max(2, min(8, int(round((-err) * 1.2))))
                self.effective_pct = min(self.max_pct, self.effective_pct + step)
                self.thermal_state = "ramping"
                if self.effective_pct != prev:
                    self.thermal_adjustments += 1
                    self.last_action = (
                        f"thermal_up: {hottest_host}={max_t:.1f}C < {self.target_temp_c:.0f}C "
                        f"-> {prev}%->{self.effective_pct}%"
                    )
                    self.last_action_ts = now_ts
            else:
                self.thermal_state = "at_cap"
        else:
            # Locked inside [target - 2C, target + 1C]: zero oscillation!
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

        # 3. Sample all 4 Sparks & run closed-loop thermal control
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
            "hottest_spark": hottest_host,
            "hottest_temp_c": hottest_temp,
            "cluster_power_w": cluster_w,
            "sparks": telem,
            "thermal_adjustments": ctrl.thermal_adjustments,
            "thermal_backoffs": ctrl.thermal_adjustments,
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
