//! Pearl 4x DGX Spark Closed-Loop Thermal & Self-Healing Watchdog (Rust).
//!
//! Pure `std`, zero external crate dependencies, 100% schema & state-machine parity with
//! `scripts/pearl-watchdog.py` so `pearl-ctl.sh` and `sparkDash` work seamlessly.

mod cluster;
mod controller;
mod json_mini;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cluster::{
    aggregate_cluster_stats, check_inference_health, check_tcp_port, check_vision_health,
    heal_infer_gateway, heal_mainnet_gateway, heal_vision_encoder, sample_cluster_telemetry,
    SparkTelemetry,
};
use controller::{get_profile, WatchdogController};
use json_mini::{parse as parse_json, JsonValue};

#[cfg(unix)]
mod signals {
    use std::sync::atomic::{AtomicBool, Ordering};

    static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;

    extern "C" fn handle_signal(_sig: i32) {
        STOP_REQUESTED.store(true, Ordering::SeqCst);
    }

    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }

    pub fn install() {
        unsafe {
            signal(SIGINT, handle_signal);
            signal(SIGTERM, handle_signal);
        }
    }

    pub fn should_stop() -> bool {
        STOP_REQUESTED.load(Ordering::SeqCst)
    }
}

#[cfg(not(unix))]
mod signals {
    pub fn install() {}
    pub fn should_stop() -> bool {
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Args {
    hosts: Vec<String>,
    hosts_raw: String,
    interval: f64,
    once: bool,
    run_dir: PathBuf,
    gateway_script: Option<PathBuf>,
    gw_service: String,
    profile: Option<String>,
    metrics_url: String,
    vision_addr: String,
    vision_host: Option<String>,
    infer_bridge_addr: String,
    infer_gateway_host: Option<String>,
    install_systemd: bool,
}

impl Args {
    fn default_run_dir() -> PathBuf {
        if let Ok(dir) = env::var("PEARL_RUN_DIR") {
            if !dir.trim().is_empty() {
                return PathBuf::from(dir);
            }
        }
        let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        PathBuf::from(home).join("dsgb10/service/run")
    }

    fn parse_from<I, S>(iter: I) -> Result<Option<Self>, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut hosts_raw = "spark-1,spark-2,spark-3,spark-4".to_string();
        let mut interval = 10.0f64;
        let mut once = false;
        let mut run_dir = Self::default_run_dir();
        let mut gateway_script: Option<PathBuf> = None;
        let mut gw_service = "pearl-gateway-mainnet.service".to_string();
        let mut profile: Option<String> = None;
        let mut metrics_url = "http://127.0.0.1:8888/metrics".to_string();
        let mut vision_addr = env::var("PEARL_VISION_ADDR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "10.99.0.2:18950".to_string());
        let mut vision_host = env::var("PEARL_VISION_HOST")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut infer_bridge_addr = env::var("PEARL_INFER_BRIDGE_ADDR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "127.0.0.1:8338".to_string());
        let mut infer_gateway_host = env::var("PEARL_INFER_GATEWAY_HOST")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let mut install_systemd = false;

        let raw_args: Vec<String> = iter.into_iter().map(|s| s.as_ref().to_string()).collect();
        let mut i = 1;
        while i < raw_args.len() {
            let arg = &raw_args[i];
            let (flag, inline_val) = match arg.split_once('=') {
                Some((k, v)) => (k, Some(v.to_string())),
                None => (arg.as_str(), None),
            };

            let mut next_val = |flag_name: &str| -> Result<String, String> {
                if let Some(v) = inline_val.clone() {
                    Ok(v)
                } else {
                    i += 1;
                    raw_args
                        .get(i)
                        .cloned()
                        .ok_or_else(|| format!("missing value for {flag_name}"))
                }
            };

            match flag {
                "-h" | "--help" => {
                    print_help();
                    return Ok(None);
                }
                "-V" | "--version" => {
                    println!("pearl-watchdog {}", env!("CARGO_PKG_VERSION"));
                    return Ok(None);
                }
                "--hosts" => {
                    hosts_raw = next_val("--hosts")?;
                }
                "--interval" => {
                    let v = next_val("--interval")?;
                    interval = v
                        .parse::<f64>()
                        .map_err(|_| format!("invalid --interval '{v}'"))?;
                    if !interval.is_finite() || interval <= 0.0 {
                        return Err("--interval must be a positive number".to_string());
                    }
                }
                "--once" => {
                    once = true;
                }
                "--run-dir" => {
                    run_dir = PathBuf::from(next_val("--run-dir")?);
                }
                "--gateway-script" => {
                    gateway_script = Some(PathBuf::from(next_val("--gateway-script")?));
                }
                "--gw-service" => {
                    gw_service = next_val("--gw-service")?;
                }
                "--profile" => {
                    let p = next_val("--profile")?.trim().to_lowercase();
                    if get_profile(&p).is_none() {
                        return Err(format!(
                            "invalid --profile '{p}' (expected one of: off, low, med, high)"
                        ));
                    }
                    profile = Some(p);
                }
                "--metrics-url" => {
                    metrics_url = next_val("--metrics-url")?;
                }
                "--vision-addr" => {
                    vision_addr = next_val("--vision-addr")?;
                }
                "--vision-host" => {
                    let h = next_val("--vision-host")?.trim().to_string();
                    vision_host = if h.is_empty() { None } else { Some(h) };
                }
                "--infer-bridge-addr" => {
                    infer_bridge_addr = next_val("--infer-bridge-addr")?;
                }
                "--infer-gateway-host" => {
                    let h = next_val("--infer-gateway-host")?.trim().to_string();
                    infer_gateway_host = if h.is_empty() { None } else { Some(h) };
                }
                "--install-systemd" => {
                    install_systemd = true;
                }
                other => {
                    return Err(format!("unknown argument '{other}' (try --help)"));
                }
            }
            i += 1;
        }

        let hosts: Vec<String> = hosts_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();

        Ok(Some(Args {
            hosts,
            hosts_raw,
            interval,
            once,
            run_dir,
            gateway_script,
            gw_service,
            profile,
            metrics_url,
            vision_addr,
            vision_host,
            infer_bridge_addr,
            infer_gateway_host,
            install_systemd,
        }))
    }
}

fn print_help() {
    println!(
        "\
pearl-watchdog {} — Closed-loop thermal controller & self-healer for 4x DGX Spark Pearl mining

USAGE:
  pearl-watchdog [OPTIONS]

OPTIONS:
  --hosts <LIST>             Comma-separated cluster hostnames (default: spark-1,spark-2,spark-3,spark-4)
  --interval <SECS>          Polling interval in seconds (default: 10.0)
  --once                     Run a single telemetry + decision cycle, print status JSON, and exit
  --run-dir <PATH>           Runtime state directory (default: $PEARL_RUN_DIR or ~/dsgb10/service/run)
  --profile <NAME>           Startup thermal profile override: off | low | med | high
  --gateway-script <PATH>    Fallback path to peryn-gateway.py when systemd unit is unavailable
  --gw-service <UNIT>        Systemd user unit for mainnet gateway (default: pearl-gateway-mainnet.service)
  --metrics-url <URL>        dsfront metrics endpoint (default: http://127.0.0.1:8888/metrics)
  --vision-addr <HOST:PORT>  Vision encoder address for CUDA health probes (default: $PEARL_VISION_ADDR or 10.99.0.2:18950)
  --vision-host <H>          SSH host for remote vision encoder self-heal (default: $PEARL_VISION_HOST or parsed from vision addr)
  --infer-bridge-addr <ADDR> Infer gateway bridge TCP address (default: $PEARL_INFER_BRIDGE_ADDR or 127.0.0.1:8338)
  --infer-gateway-host <H>   SSH host for remote infer gateway self-heal (default: $PEARL_INFER_GATEWAY_HOST or parsed from bridge addr)
  --install-systemd          Install and start ~/.config/systemd/user/pearl-watchdog.service
  -V, --version              Print version
  -h, --help                 Print this help message",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Debug, Clone)]
struct RunPaths {
    pct_file: PathBuf,
    profile_file: PathBuf,
    gw_stats_file: PathBuf,
    stats_file: PathBuf,
    status_file: PathBuf,
}

impl RunPaths {
    fn new(run_dir: &Path) -> Self {
        Self {
            pct_file: run_dir.join("pearl_idle_pct"),
            profile_file: run_dir.join("pearl_profile"),
            gw_stats_file: run_dir.join("pearl_gateway_stats.json"),
            stats_file: run_dir.join("pearl_stats.json"),
            status_file: run_dir.join("pearl_watchdog_status.json"),
        }
    }
}

fn now_unix_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).ok()?.modified().ok()
}

fn read_int_file(path: &Path) -> Option<i32> {
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("max") {
        return Some(100);
    }
    let val: f64 = trimmed.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some(val.round() as i32)
}

fn write_atomic(path: &Path, contents: &str) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp_path = PathBuf::from(tmp);
    fs::write(&tmp_path, contents)?;
    fs::rename(&tmp_path, path)?;
    Ok(())
}

fn write_pct_file(path: &Path, pct: i32) -> io::Result<()> {
    write_atomic(path, &format!("{pct}\n"))
}

fn read_json_file(path: &Path) -> Option<JsonValue> {
    let text = fs::read_to_string(path).ok()?;
    parse_json(&text).ok()
}

struct RunDirSync {
    paths: RunPaths,
    last_prof_mtime: Option<SystemTime>,
    last_pct_mtime: Option<SystemTime>,
    last_written_pct: Option<i32>,
}

impl RunDirSync {
    fn initialize(
        paths: RunPaths,
        cli_profile: Option<&str>,
        now_ts: f64,
    ) -> (WatchdogController, Self) {
        let disk_prof = fs::read_to_string(&paths.profile_file)
            .ok()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| get_profile(s).is_some());

        let init_prof = cli_profile
            .filter(|p| get_profile(p).is_some())
            .map(String::from)
            .or_else(|| disk_prof.clone())
            .unwrap_or_else(|| "med".to_string());

        let mut ctrl = WatchdogController::new(&init_prof);

        if cli_profile.is_some() {
            let _ = write_atomic(&paths.profile_file, &format!("{init_prof}\n"));
            let _ = write_pct_file(&paths.pct_file, ctrl.effective_pct);
        } else if let Some(disk_pct) = read_int_file(&paths.pct_file) {
            if disk_prof.is_some() {
                ctrl.effective_pct = if init_prof == "off" {
                    0
                } else {
                    ctrl.max_pct.min(disk_pct.max(0))
                };
            } else {
                ctrl.apply_manual_pct(disk_pct, now_ts);
            }
        }

        let last_prof_mtime = file_mtime(&paths.profile_file);
        let last_written_pct = read_int_file(&paths.pct_file);
        let last_pct_mtime = file_mtime(&paths.pct_file);

        (
            ctrl,
            Self {
                paths,
                last_prof_mtime,
                last_pct_mtime,
                last_written_pct,
            },
        )
    }

    /// Detect external profile or manual slider edits made by `sparkDash` or `pearl-ctl.sh`.
    fn sync_external_edits(&mut self, ctrl: &mut WatchdogController, now_ts: f64) -> Vec<String> {
        let mut logs = Vec::new();

        // 1. Detect profile changes from sparkDash or pearl-ctl.sh profile <off|low|med|high>
        let cur_prof_mtime = file_mtime(&self.paths.profile_file);
        if cur_prof_mtime.is_some() && cur_prof_mtime != self.last_prof_mtime {
            self.last_prof_mtime = cur_prof_mtime;
            if let Ok(raw) = fs::read_to_string(&self.paths.profile_file) {
                let pname = raw.trim().to_lowercase();
                if get_profile(&pname).is_some() {
                    let new_pct = ctrl.apply_profile(&pname, now_ts, false);
                    let _ = write_pct_file(&self.paths.pct_file, new_pct);
                    self.last_written_pct = Some(new_pct);
                    self.last_pct_mtime = file_mtime(&self.paths.pct_file);
                    logs.push(ctrl.last_action.clone());
                }
            }
        }

        // 2. Detect manual pct slider changes from sparkDash / pearl-ctl.sh pct
        let cur_pct_mtime = file_mtime(&self.paths.pct_file);
        if cur_pct_mtime.is_some() && cur_pct_mtime != self.last_pct_mtime {
            self.last_pct_mtime = cur_pct_mtime;
            if let Some(cur_disk) = read_int_file(&self.paths.pct_file) {
                if Some(cur_disk) != self.last_written_pct {
                    ctrl.apply_manual_pct(cur_disk, now_ts);
                    self.last_written_pct = Some(cur_disk);
                    logs.push(ctrl.last_action.clone());
                }
            }
        }

        logs
    }

    fn record_pct_write(&mut self, pct: i32) {
        let _ = write_pct_file(&self.paths.pct_file, pct);
        self.last_written_pct = Some(pct);
        self.last_pct_mtime = file_mtime(&self.paths.pct_file);
    }

    fn has_external_change(&self) -> bool {
        let prof_changed = {
            let m = file_mtime(&self.paths.profile_file);
            m.is_some() && m != self.last_prof_mtime
        };
        let pct_changed = {
            let m = file_mtime(&self.paths.pct_file);
            m.is_some() && m != self.last_pct_mtime
        };
        prof_changed || pct_changed
    }
}

fn round_2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn build_status_json(
    now_ts: f64,
    ctrl: &WatchdogController,
    telem: &BTreeMap<String, SparkTelemetry>,
    infer_active: bool,
    dsfront_healthy: bool,
    vision_healthy: bool,
    vision_err: &str,
    infer_bridge_healthy: bool,
    min_mem_gib: Option<f64>,
    mem_tight_host: &str,
) -> JsonValue {
    let mut hottest_host = String::new();
    let mut hottest_temp = 0.0f64;
    let mut best_t = f64::NEG_INFINITY;
    let mut power_sum = 0.0f64;

    let mut sparks_entries = Vec::with_capacity(telem.len());
    for (host, t) in telem {
        if t.temp_c > best_t {
            best_t = t.temp_c;
            hottest_host = host.clone();
            hottest_temp = t.temp_c;
        }
        power_sum += t.power_w;
        sparks_entries.push((host.clone(), t.to_json()));
    }

    let cluster_w = round_2(power_sum);
    let cluster_stats = aggregate_cluster_stats(telem, now_ts, 20.0);
    let min_mem_json = match min_mem_gib {
        Some(v) => JsonValue::Float(v),
        None => JsonValue::Null,
    };

    JsonValue::obj(vec![
        ("ts", JsonValue::Int(now_ts as i64)),
        ("mode", JsonValue::Str(ctrl.mode.clone())),
        ("profile", JsonValue::Str(ctrl.profile_name.clone())),
        ("recommended_profile", JsonValue::Str("med".to_string())),
        ("profile_impact", JsonValue::Str(ctrl.profile_impact())),
        ("target_temp_c", JsonValue::Float(ctrl.target_temp_c)),
        ("warn_temp_c", JsonValue::Float(ctrl.target_temp_c)),
        ("crit_temp_c", JsonValue::Float(ctrl.crit_temp_c)),
        ("max_pct", JsonValue::Int(ctrl.max_pct as i64)),
        ("target_idle_pct", JsonValue::Int(ctrl.target_pct as i64)),
        ("effective_idle_pct", JsonValue::Int(ctrl.effective_pct as i64)),
        ("thermal_state", JsonValue::Str(ctrl.thermal_state.clone())),
        ("infer_active", JsonValue::Bool(infer_active)),
        ("dsfront_healthy", JsonValue::Bool(dsfront_healthy)),
        ("vision_healthy", JsonValue::Bool(vision_healthy)),
        ("vision_error", JsonValue::Str(vision_err.to_string())),
        ("infer_bridge_healthy", JsonValue::Bool(infer_bridge_healthy)),
        ("hottest_spark", JsonValue::Str(hottest_host)),
        ("hottest_temp_c", JsonValue::Float(hottest_temp)),
        ("min_mem_avail_gib", min_mem_json),
        ("mem_tight_spark", JsonValue::Str(mem_tight_host.to_string())),
        ("cluster_power_w", JsonValue::Float(cluster_w)),
        ("cluster_stats", cluster_stats.to_json()),
        ("sparks", JsonValue::Object(sparks_entries)),
        (
            "thermal_adjustments",
            JsonValue::Int(ctrl.thermal_adjustments as i64),
        ),
        (
            "thermal_backoffs",
            JsonValue::Int(ctrl.thermal_adjustments as i64),
        ),
        ("gateway_restarts", JsonValue::Int(ctrl.gw_restarts as i64)),
        (
            "infer_gateway_restarts",
            JsonValue::Int(ctrl.infer_gw_restarts as i64),
        ),
        (
            "vision_restarts",
            JsonValue::Int(ctrl.vision_restarts as i64),
        ),
        ("last_action", JsonValue::Str(ctrl.last_action.clone())),
        ("last_action_ts", JsonValue::Int(ctrl.last_action_ts as i64)),
    ])
}

fn install_systemd(args: &Args) -> io::Result<()> {
    let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let svc_dir = PathBuf::from(home).join(".config/systemd/user");
    fs::create_dir_all(&svc_dir)?;
    let exe = env::current_exe()?;
    let svc_path = svc_dir.join("pearl-watchdog.service");

    let mut exec_cmd = format!(
        "{} --hosts {} --interval {} --run-dir {} --gw-service {}",
        exe.display(),
        args.hosts_raw,
        args.interval,
        args.run_dir.display(),
        args.gw_service
    );
    if let Some(ref script) = args.gateway_script {
        exec_cmd.push_str(&format!(" --gateway-script {}", script.display()));
    }
    if let Some(ref prof) = args.profile {
        exec_cmd.push_str(&format!(" --profile {prof}"));
    }
    if args.vision_addr != "10.99.0.2:18950" {
        exec_cmd.push_str(&format!(" --vision-addr {}", args.vision_addr));
    }
    if let Some(ref host) = args.vision_host {
        exec_cmd.push_str(&format!(" --vision-host {host}"));
    }
    if args.infer_bridge_addr != "127.0.0.1:8338" {
        exec_cmd.push_str(&format!(" --infer-bridge-addr {}", args.infer_bridge_addr));
    }
    if let Some(ref host) = args.infer_gateway_host {
        exec_cmd.push_str(&format!(" --infer-gateway-host {host}"));
    }

    let unit = format!(
        "[Unit]\n\
Description=Pearl 4x DGX Spark Closed-Loop Thermal & Self-Healing Watchdog (Rust)\n\
After=network-online.target ds41f-1214.service\n\
\n\
[Service]\n\
Type=simple\n\
ExecStart={exec_cmd}\n\
Restart=always\n\
RestartSec=5\n\
\n\
[Install]\n\
WantedBy=default.target\n"
    );
    fs::write(&svc_path, unit)?;
    let _ = Command::new("systemctl")
        .args(["--user", "daemon-reload"])
        .status();
    let _ = Command::new("systemctl")
        .args(["--user", "enable", "pearl-watchdog.service"])
        .status();
    let _ = Command::new("systemctl")
        .args(["--user", "restart", "pearl-watchdog.service"])
        .status();
    println!("Installed & restarted {}", svc_path.display());
    Ok(())
}

fn log_line(msg: &str) {
    let stdout = io::stdout();
    let mut handle = stdout.lock();
    let _ = writeln!(handle, "{msg}");
    let _ = handle.flush();
}

fn main() {
    let args = match Args::parse_from(env::args()) {
        Ok(Some(a)) => a,
        Ok(None) => return,
        Err(e) => {
            eprintln!("pearl-watchdog: error: {e}");
            std::process::exit(2);
        }
    };

    if args.install_systemd {
        if let Err(e) = install_systemd(&args) {
            eprintln!("pearl-watchdog: failed to install systemd unit: {e}");
            std::process::exit(1);
        }
        return;
    }

    signals::install();

    let paths = RunPaths::new(&args.run_dir);
    let (mut ctrl, mut sync) =
        RunDirSync::initialize(paths, args.profile.as_deref(), now_unix_f64());

    log_line(&format!(
        "pearl-watchdog: started (mode={}, profile={}, target_temp<={:.0}C, eff={}%, max={}%)",
        ctrl.mode, ctrl.profile_name, ctrl.target_temp_c, ctrl.effective_pct, ctrl.max_pct
    ));

    let mut last_vision_deep_probe_ts = 0.0f64;
    let mut cached_vision_healthy = false;
    let mut cached_vision_err = String::new();

    while !signals::should_stop() {
        let now = now_unix_f64();

        // 1 & 2. Detect profile or manual pct edits from sparkDash / pearl-ctl.sh
        for action in sync.sync_external_edits(&mut ctrl, now) {
            log_line(&format!("pearl-watchdog: {action}"));
        }

        // 3. Sample all Sparks in parallel & run derivative-damped, inference-aware, memory-guarded thermal control
        let telem = sample_cluster_telemetry(&args.hosts, &args.run_dir);
        let temps: BTreeMap<String, f64> =
            telem.iter().map(|(h, v)| (h.clone(), v.temp_c)).collect();

        let mut mem_tight_host = String::new();
        let mut min_mem_gib: Option<f64> = None;
        for (h, v) in &telem {
            if let Some(m) = v.mem_avail_gib {
                if min_mem_gib.map(|cur| m < cur).unwrap_or(true) {
                    min_mem_gib = Some(m);
                    mem_tight_host = h.clone();
                }
            }
        }

        let (dsfront_healthy, infer_active) = check_inference_health(&args.metrics_url);
        let need_deep_vision_probe = args.once
            || last_vision_deep_probe_ts == 0.0
            || !cached_vision_healthy
            || (now - last_vision_deep_probe_ts) >= 30.0
            || !check_tcp_port(&args.vision_addr, Duration::from_millis(400));
        let (vision_healthy, vision_err) = if need_deep_vision_probe {
            last_vision_deep_probe_ts = now;
            let res = check_vision_health(&args.vision_addr, Duration::from_secs(5));
            cached_vision_healthy = res.0;
            cached_vision_err = res.1.clone();
            res
        } else {
            (cached_vision_healthy, cached_vision_err.clone())
        };
        let infer_bridge_healthy =
            check_tcp_port(&args.infer_bridge_addr, Duration::from_millis(400));

        let (new_pct, changed) = ctrl.step_thermal(
            &temps,
            now,
            infer_active,
            min_mem_gib,
            &mem_tight_host,
        );
        if changed {
            sync.record_pct_write(new_pct);
            log_line(&format!("pearl-watchdog: {}", ctrl.last_action));
        }

        // 4. Non-invasive self-healing of mainnet Stratum gateway & testnet2 inference gateway
        let gw_stats = read_json_file(&sync.paths.gw_stats_file);
        let (should_heal, reason) = ctrl.check_gateway_heal(gw_stats.as_ref(), now);
        if should_heal {
            log_line(&format!(
                "pearl-watchdog: SELF-HEALING {} ({reason})",
                args.gw_service
            ));
            heal_mainnet_gateway(&args.gw_service, args.gateway_script.as_deref());
        }

        let pearl_stats = read_json_file(&sync.paths.stats_file);
        let (should_heal_inf, inf_reason) =
            ctrl.check_infer_gateway_heal(pearl_stats.as_ref(), infer_bridge_healthy, now);
        if should_heal_inf {
            log_line(&format!(
                "pearl-watchdog: SELF-HEALING testnet2 gateway + bridge ({inf_reason})"
            ));
            heal_infer_gateway(&args.infer_bridge_addr, args.infer_gateway_host.as_deref());
        }

        let (should_heal_vis, vis_reason) =
            ctrl.check_vision_heal(vision_healthy, &vision_err, now);
        if should_heal_vis {
            log_line(&format!(
                "pearl-watchdog: SELF-HEALING vision encoder ({vis_reason})"
            ));
            heal_vision_encoder(&args.vision_addr, args.vision_host.as_deref());
            last_vision_deep_probe_ts = 0.0;
        }

        // 5. Write atomic status JSON for pearl-ctl.sh & sparkDash
        let status = build_status_json(
            now,
            &ctrl,
            &telem,
            infer_active,
            dsfront_healthy,
            vision_healthy,
            &vision_err,
            infer_bridge_healthy,
            min_mem_gib,
            &mem_tight_host,
        );
        let pretty = status.to_pretty_string();
        let _ = write_atomic(&sync.paths.status_file, &format!("{pretty}\n"));

        if args.once {
            println!("{pretty}");
            break;
        }

        // Responsive sleep: wake up within <=0.4s on signal or external profile/pct edit
        let deadline = now_unix_f64() + args.interval;
        while !signals::should_stop() {
            let cur = now_unix_f64();
            if cur >= deadline {
                break;
            }
            if sync.has_external_change() {
                break;
            }
            let rem = (deadline - cur).clamp(0.0, 0.4);
            thread::sleep(Duration::from_secs_f64(rem));
        }
    }

    if signals::should_stop() {
        log_line("pearl-watchdog: received shutdown signal, exiting cleanly");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::RankPearlStats;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = env::temp_dir().join(format!("pearl-wd-test-{label}-{pid}-{id}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cli_args_parsing_parity() {
        let args = Args::parse_from([
            "pearl-watchdog",
            "--hosts",
            "spark-1,spark-2,spark-3,spark-4",
            "--interval=5.5",
            "--once",
            "--run-dir",
            "/tmp/custom-run",
            "--gateway-script",
            "/home/u/scripts/peryn-gateway.py",
            "--profile",
            "high",
        ])
        .unwrap()
        .unwrap();

        assert_eq!(
            args.hosts,
            vec!["spark-1", "spark-2", "spark-3", "spark-4"]
        );
        assert_eq!(args.interval, 5.5);
        assert!(args.once);
        assert_eq!(args.run_dir, PathBuf::from("/tmp/custom-run"));
        assert_eq!(
            args.gateway_script,
            Some(PathBuf::from("/home/u/scripts/peryn-gateway.py"))
        );
        assert_eq!(args.profile.as_deref(), Some("high"));
    }

    #[test]
    fn cli_rejects_invalid_profile_or_interval() {
        assert!(Args::parse_from(["pearl-watchdog", "--profile", "turbo"]).is_err());
        assert!(Args::parse_from(["pearl-watchdog", "--interval", "-1"]).is_err());
    }

    #[test]
    fn status_json_schema_exact_parity() {
        let mut ctrl = WatchdogController::new("med");
        let mut telem = BTreeMap::new();
        telem.insert(
            "spark-1".to_string(),
            SparkTelemetry {
                power_w: 45.25,
                temp_c: 66.0,
                clock_mhz: 2100,
                mem_avail_gib: Some(18.5),
                pearl_stats: Some(RankPearlStats {
                    ts: 1766464995.0,
                    tmac_s: 36.2,
                    infer_tflops: 10.5,
                    infer_calls: 120,
                    infer_proofs_submitted: 3,
                    infer_proofs_accepted: 3,
                }),
            },
        );
        telem.insert(
            "spark-3".to_string(),
            SparkTelemetry {
                power_w: 48.75,
                temp_c: 69.5,
                clock_mhz: 2150,
                mem_avail_gib: Some(14.25),
                pearl_stats: Some(RankPearlStats {
                    ts: 1766464996.0,
                    tmac_s: 38.8,
                    infer_tflops: 11.25,
                    infer_calls: 125,
                    infer_proofs_submitted: 4,
                    infer_proofs_accepted: 3,
                }),
            },
        );
        let temps: BTreeMap<String, f64> =
            telem.iter().map(|(h, v)| (h.clone(), v.temp_c)).collect();
        let _ = ctrl.step_thermal(&temps, 1000.0, false, Some(14.25), "spark-3");

        let status = build_status_json(
            1766465000.9,
            &ctrl,
            &telem,
            false,
            true,
            true,
            "",
            true,
            Some(14.25),
            "spark-3",
        );
        let text = status.to_pretty_string();
        let parsed = parse_json(&text).expect("valid JSON");

        // Verify every key consumed by pearl-ctl.sh and sparkDash pearlMining.js
        let expected_keys = [
            "ts",
            "mode",
            "profile",
            "recommended_profile",
            "profile_impact",
            "target_temp_c",
            "warn_temp_c",
            "crit_temp_c",
            "max_pct",
            "target_idle_pct",
            "effective_idle_pct",
            "thermal_state",
            "infer_active",
            "dsfront_healthy",
            "vision_healthy",
            "vision_error",
            "infer_bridge_healthy",
            "hottest_spark",
            "hottest_temp_c",
            "min_mem_avail_gib",
            "mem_tight_spark",
            "cluster_power_w",
            "cluster_stats",
            "sparks",
            "thermal_adjustments",
            "thermal_backoffs",
            "gateway_restarts",
            "infer_gateway_restarts",
            "vision_restarts",
            "last_action",
            "last_action_ts",
        ];
        for key in expected_keys {
            assert!(parsed.get(key).is_some(), "missing key '{key}'");
        }
        assert_eq!(parsed.get("ts").and_then(JsonValue::as_i64), Some(1766465000));
        assert_eq!(parsed.get("mode").and_then(JsonValue::as_str), Some("thermal"));
        assert_eq!(parsed.get("profile").and_then(JsonValue::as_str), Some("med"));
        assert_eq!(
            parsed.get("recommended_profile").and_then(JsonValue::as_str),
            Some("med")
        );
        assert_eq!(
            parsed.get("thermal_state").and_then(JsonValue::as_str),
            Some("locked")
        );
        assert_eq!(
            parsed.get("hottest_spark").and_then(JsonValue::as_str),
            Some("spark-3")
        );
        assert_eq!(
            parsed.get("hottest_temp_c").and_then(JsonValue::as_f64),
            Some(69.5)
        );
        assert_eq!(
            parsed.get("cluster_power_w").and_then(JsonValue::as_f64),
            Some(94.0)
        );
        assert_eq!(
            parsed.get("min_mem_avail_gib").and_then(JsonValue::as_f64),
            Some(14.25)
        );
        assert_eq!(
            parsed
                .get("infer_bridge_healthy")
                .and_then(JsonValue::as_bool),
            Some(true)
        );
        let cs = parsed.get("cluster_stats").expect("cluster_stats");
        assert_eq!(cs.get("ranks_reporting").and_then(JsonValue::as_i64), Some(2));
        assert_eq!(cs.get("cluster_tmac_s").and_then(JsonValue::as_f64), Some(75.0));
        assert_eq!(
            cs.get("cluster_infer_tflops").and_then(JsonValue::as_f64),
            Some(21.75)
        );
        assert_eq!(
            cs.get("cluster_infer_calls").and_then(JsonValue::as_i64),
            Some(245)
        );
        assert_eq!(
            cs.get("cluster_infer_proofs_submitted")
                .and_then(JsonValue::as_i64),
            Some(7)
        );
        assert_eq!(
            cs.get("cluster_infer_proofs_accepted")
                .and_then(JsonValue::as_i64),
            Some(6)
        );
        let per_rank = cs.get("per_rank_tmac_s").expect("per_rank_tmac_s");
        assert_eq!(per_rank.get("spark-1").and_then(JsonValue::as_f64), Some(36.2));
        assert_eq!(per_rank.get("spark-3").and_then(JsonValue::as_f64), Some(38.8));
    }

    #[test]
    fn status_json_4_rank_cluster_stats_full_fleet() {
        let ctrl = WatchdogController::new("med");
        let now = 1766466000.0;
        let mut telem = BTreeMap::new();
        for (host, tmac, tf, calls, sub, acc) in [
            ("spark-1", 40.0, 25.0, 100, 4, 4),
            ("spark-2", 35.5, 24.5, 98, 5, 4),
            ("spark-3", 28.0, 25.25, 101, 3, 3),
            ("spark-4", 41.25, 25.75, 103, 6, 5),
        ] {
            telem.insert(
                host.to_string(),
                SparkTelemetry {
                    power_w: 50.0,
                    temp_c: 66.0,
                    clock_mhz: 2100,
                    mem_avail_gib: Some(16.0),
                    pearl_stats: Some(RankPearlStats {
                        ts: now - 5.0,
                        tmac_s: tmac,
                        infer_tflops: tf,
                        infer_calls: calls,
                        infer_proofs_submitted: sub,
                        infer_proofs_accepted: acc,
                    }),
                },
            );
        }
        let status = build_status_json(now, &ctrl, &telem, false, true, true, "", false, Some(16.0), "spark-1");
        let parsed = parse_json(&status.to_pretty_string()).expect("valid JSON");
        assert_eq!(
            parsed
                .get("infer_bridge_healthy")
                .and_then(JsonValue::as_bool),
            Some(false)
        );
        let cs = parsed.get("cluster_stats").expect("cluster_stats");
        assert_eq!(cs.get("ranks_reporting").and_then(JsonValue::as_i64), Some(4));
        // 40 + 35.5 + 28 + 41.25 = 144.75 (NOT 40 * 4 = 160!)
        assert_eq!(cs.get("cluster_tmac_s").and_then(JsonValue::as_f64), Some(144.75));
        assert_eq!(cs.get("cluster_infer_tflops").and_then(JsonValue::as_f64), Some(100.5));
        assert_eq!(cs.get("cluster_infer_calls").and_then(JsonValue::as_i64), Some(402));
        assert_eq!(cs.get("cluster_infer_proofs_submitted").and_then(JsonValue::as_i64), Some(18));
        assert_eq!(cs.get("cluster_infer_proofs_accepted").and_then(JsonValue::as_i64), Some(16));
    }

    #[test]
    fn file_sync_detects_profile_and_manual_pct_edits() {
        let dir = unique_temp_dir("sync");
        let paths = RunPaths::new(&dir);
        write_atomic(&paths.profile_file, "med\n").unwrap();
        write_atomic(&paths.pct_file, "45\n").unwrap();

        let (mut ctrl, mut sync) = RunDirSync::initialize(paths.clone(), None, 100.0);
        assert_eq!(ctrl.mode, "thermal");
        assert_eq!(ctrl.profile_name, "med");
        assert_eq!(ctrl.effective_pct, 45);
        assert!(!sync.has_external_change());

        // Sleep briefly so filesystem mtime ticks forward cleanly
        thread::sleep(Duration::from_millis(15));

        // Simulate `pearl-ctl.sh pct 30` external edit
        write_atomic(&paths.pct_file, "30\n").unwrap();
        assert!(sync.has_external_change());
        let logs = sync.sync_external_edits(&mut ctrl, 110.0);
        assert_eq!(logs.len(), 1);
        assert_eq!(ctrl.mode, "manual");
        assert_eq!(ctrl.profile_name, "custom");
        assert_eq!(ctrl.effective_pct, 30);
        assert_eq!(ctrl.crit_temp_c, 84.0);

        thread::sleep(Duration::from_millis(15));

        // Simulate `pearl-ctl.sh profile low` (writes pct first, then profile)
        write_atomic(&paths.pct_file, "20\n").unwrap();
        write_atomic(&paths.profile_file, "low\n").unwrap();
        let logs2 = sync.sync_external_edits(&mut ctrl, 120.0);
        assert_eq!(logs2.len(), 1);
        assert_eq!(ctrl.mode, "thermal");
        assert_eq!(ctrl.profile_name, "low");
        assert_eq!(ctrl.effective_pct, 20);
        assert_eq!(read_int_file(&paths.pct_file), Some(20));

        // Check "max" literal parsing in pearl_idle_pct
        thread::sleep(Duration::from_millis(15));
        write_atomic(&paths.pct_file, "max\n").unwrap();
        let _ = sync.sync_external_edits(&mut ctrl, 130.0);
        assert_eq!(ctrl.mode, "manual");
        assert_eq!(ctrl.effective_pct, 100);

        let _ = fs::remove_dir_all(&dir);
    }
}
