//! Parallel cluster telemetry probing (local nvidia-smi + /proc/meminfo & SSH ControlMaster),
//! live dsfront HTTP health/metrics check, vision encoder TCP probe, and non-invasive gateway healing.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::json_mini::JsonValue;

#[derive(Debug, Clone, PartialEq)]
pub struct SparkTelemetry {
    pub power_w: f64,
    pub temp_c: f64,
    pub clock_mhz: i64,
    pub mem_avail_gib: Option<f64>,
}

impl SparkTelemetry {
    pub fn to_json(&self) -> JsonValue {
        let mut entries = vec![
            ("power_w".to_string(), JsonValue::Float(self.power_w)),
            ("temp_c".to_string(), JsonValue::Float(self.temp_c)),
            ("clock_mhz".to_string(), JsonValue::Int(self.clock_mhz)),
        ];
        if let Some(mem) = self.mem_avail_gib {
            entries.push(("mem_avail_gib".to_string(), JsonValue::Float(mem)));
        }
        JsonValue::Object(entries)
    }
}

fn round_decimals(v: f64, places: i32) -> f64 {
    let factor = 10f64.powi(places);
    (v * factor).round() / factor
}

/// Parse `/proc/meminfo` text to extract `MemAvailable` in GiB (rounded to 2 decimals),
/// matching `awk '/^MemAvailable:/{printf "MEM_MIB=%d\n", int($2/1024)}'` -> `round(mib / 1024.0, 2)`.
pub fn parse_proc_meminfo(contents: &str) -> Option<f64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            let mib = (kb / 1024) as f64;
            return Some(round_decimals(mib / 1024.0, 2));
        }
    }
    None
}

fn read_local_mem_avail_gib() -> Option<f64> {
    let contents = fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo(&contents)
}

/// Parse output from `nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.gr --format=csv,noheader,nounits`
/// plus optional trailing `MEM_MIB=<int>` line.
pub fn parse_probe_output(raw: &str, fallback_mem_gib: Option<f64>) -> Option<SparkTelemetry> {
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let first = lines.first()?;
    let parts: Vec<&str> = first.split(',').map(str::trim).collect();
    if parts.len() < 2 {
        return None;
    }
    let power_w = round_decimals(parts[0].parse::<f64>().ok()?, 2);
    let temp_c = round_decimals(parts[1].parse::<f64>().ok()?, 1);
    let clock_mhz = if parts.len() > 2 {
        parts[2].parse::<f64>().ok().map(|v| v as i64).unwrap_or(0)
    } else {
        0
    };

    let mut mem_avail_gib = fallback_mem_gib;
    for line in &lines[1..] {
        if let Some(val) = line.strip_prefix("MEM_MIB=") {
            if let Ok(mib) = val.trim().parse::<f64>() {
                mem_avail_gib = Some(round_decimals(mib / 1024.0, 2));
            }
        }
    }

    Some(SparkTelemetry {
        power_w,
        temp_c,
        clock_mhz,
        mem_avail_gib,
    })
}

/// Run a child command with a strict wall-clock timeout and collect stdout without pipe deadlock.
pub fn run_command_with_timeout(cmd: &mut Command, timeout: Duration) -> Option<String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::null());
    let mut child = cmd.spawn().ok()?;
    let mut stdout_pipe = child.stdout.take()?;

    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stdout_pipe.read_to_end(&mut buf);
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => break None,
        }
    };

    let bytes = reader.join().ok()?;
    let st = status?;
    if !st.success() {
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn ssh_control_path() -> String {
    if let Ok(home) = std::env::var("HOME") {
        let dir = PathBuf::from(&home).join(".ssh").join("sockets");
        if ensure_socket_dir(&dir) {
            return format!("{}/pearl-wd-%r@%h", dir.display());
        }
    }
    "/tmp/pearl-wd-%r@%h".to_string()
}

fn ensure_socket_dir(dir: &Path) -> bool {
    if dir.is_dir() {
        return true;
    }
    if fs::create_dir_all(dir).is_err() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    true
}

fn probe_single_host(host: &str, is_local: bool, ctrl_path: &str) -> Option<SparkTelemetry> {
    let timeout = Duration::from_secs(4);
    if is_local {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=power.draw,temperature.gpu,clocks.gr",
            "--format=csv,noheader,nounits",
        ]);
        let out = run_command_with_timeout(&mut cmd, timeout)?;
        let mem = read_local_mem_avail_gib();
        parse_probe_output(&out, mem)
    } else {
        let query = "nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.gr --format=csv,noheader,nounits | head -n1; awk '/^MemAvailable:/{printf \"MEM_MIB=%d\\n\", int($2/1024)}' /proc/meminfo";
        let mut cmd = Command::new("ssh");
        cmd.args([
            "-o",
            "ConnectTimeout=2",
            "-o",
            "BatchMode=yes",
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=300",
            "-o",
            &format!("ControlPath={ctrl_path}"),
            host,
            query,
        ]);
        let out = run_command_with_timeout(&mut cmd, timeout)?;
        parse_probe_output(&out, None)
    }
}

/// Probe all hosts concurrently in parallel threads.
pub fn sample_cluster_telemetry(hosts: &[String]) -> BTreeMap<String, SparkTelemetry> {
    if hosts.is_empty() {
        return BTreeMap::new();
    }
    let ctrl_path = ssh_control_path();
    let first_host = hosts.first().map(String::as_str).unwrap_or("");

    let results: Vec<(String, Option<SparkTelemetry>)> = thread::scope(|s| {
        let handles: Vec<_> = hosts
            .iter()
            .map(|host| {
                let is_local = host == "localhost" || host == "127.0.0.1" || host == first_host;
                let ctrl = ctrl_path.as_str();
                s.spawn(move || (host.clone(), probe_single_host(host, is_local, ctrl)))
            })
            .collect();

        handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect()
    });

    let mut map = BTreeMap::new();
    for (host, telem) in results {
        if let Some(t) = telem {
            map.insert(host, t);
        }
    }
    map
}

/// Non-blocking TCP reachability check (e.g., vision encoder at `10.99.0.2:18950`).
pub fn check_tcp_port(addr: &str, timeout: Duration) -> bool {
    let Ok(mut addrs) = addr.to_socket_addrs() else {
        return false;
    };
    let Some(sock) = addrs.next() else {
        return false;
    };
    TcpStream::connect_timeout(&sock, timeout).is_ok()
}

/// Minimal pure-std HTTP/1.1 GET returning `(status_code, body)`.
fn http_get(url: &str, timeout: Duration) -> Option<(u16, String)> {
    let stripped = url.strip_prefix("http://")?;
    let (host_port, path) = match stripped.find('/') {
        Some(idx) => (&stripped[..idx], &stripped[idx..]),
        None => (stripped, "/"),
    };
    let addr_str = if host_port.contains(':') {
        host_port.to_string()
    } else {
        format!("{host_port}:80")
    };
    let sock = addr_str.to_socket_addrs().ok()?.next()?;
    let mut stream = TcpStream::connect_timeout(&sock, timeout).ok()?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\nUser-Agent: pearl-watchdog/0.1\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;

    let mut raw = Vec::with_capacity(4096);
    let _ = stream.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw);
    let (headers, body) = match text.split_once("\r\n\r\n") {
        Some((h, b)) => (h, b),
        None => match text.split_once("\n\n") {
            Some((h, b)) => (h, b),
            None => return None,
        },
    };
    let status_line = headers.lines().next()?;
    let code: u16 = status_line.split_whitespace().nth(1)?.parse().ok()?;
    Some((code, body.to_string()))
}

fn metrics_indicates_active(body: &str) -> bool {
    for line in body.lines() {
        if line.starts_with("tensorfold:requests_running ")
            || line.starts_with("tensorfold:requests_waiting ")
        {
            if let Some(val_str) = line.split_whitespace().nth(1) {
                if let Ok(v) = val_str.parse::<f64>() {
                    if v > 0.0 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn replace_url_path(url: &str, new_path: &str) -> Option<String> {
    let rest = url.strip_prefix("http://")?;
    let host_port = match rest.find('/') {
        Some(idx) => &rest[..idx],
        None => rest,
    };
    Some(format!("http://{host_port}{new_path}"))
}

/// Return `(dsfront_healthy, infer_active)` from local DeepSeek-V4.1-Flash `/metrics`,
/// falling back to `/health` on the same host:port if `/metrics` is unavailable.
pub fn check_inference_health(metrics_url: &str) -> (bool, bool) {
    let timeout = Duration::from_millis(600);
    if let Some((code, body)) = http_get(metrics_url, timeout) {
        if (200..300).contains(&code) {
            return (true, metrics_indicates_active(&body));
        }
    }
    if let Some(health_url) = replace_url_path(metrics_url, "/health") {
        if let Some((code, _)) = http_get(&health_url, timeout) {
            if (200..300).contains(&code) {
                return (true, false);
            }
        }
    }
    (false, false)
}

/// Non-invasive self-heal of mainnet Stratum gateway (`peryn-gateway.py` + TCP bridge).
/// Never restarts the LLM engine.
pub fn heal_mainnet_gateway(gw_service: &str, gateway_script: Option<&Path>) {
    let mut services = vec![gw_service.to_string()];
    // If a standalone mainnet TCP bridge unit is active alongside pearl-gateway-mainnet, heal both.
    let bridge_unit = "pearl-gateway-bridge-mainnet.service";
    if gw_service != bridge_unit {
        let active = Command::new("systemctl")
            .args(["--user", "is-active", "--quiet", bridge_unit])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if active {
            services.push(bridge_unit.to_string());
        }
    }

    let mut args = vec!["--user", "restart"];
    let refs: Vec<&str> = services.iter().map(String::as_str).collect();
    args.extend(refs);

    let ok = Command::new("systemctl")
        .args(&args)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !ok {
        if let Some(script) = gateway_script {
            if script.exists() {
                let _ = Command::new("python3")
                    .arg(script)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn();
            }
        }
    }
}

/// Non-invasive self-heal of testnet2 inference gateway + TCP bridge.
pub fn heal_infer_gateway() {
    let _ = Command::new("systemctl")
        .args([
            "--user",
            "restart",
            "pearl-gateway-testnet.service",
            "pearl-gateway-bridge-testnet.service",
        ])
        .status();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn parse_proc_meminfo_exact() {
        let sample = "\
MemTotal:       131072000 kB
MemFree:          8192000 kB
MemAvailable:    16384000 kB
Buffers:           512000 kB
";
        // 16384000 / 1024 = 16000 MiB; 16000 / 1024.0 = 15.625 -> 15.63 GiB
        assert_eq!(parse_proc_meminfo(sample), Some(15.63));
    }

    #[test]
    fn parse_probe_output_remote_and_local() {
        let remote_out = "45.62, 68, 2100\nMEM_MIB=14592\n";
        let t = parse_probe_output(remote_out, None).expect("parsed");
        assert_eq!(t.power_w, 45.62);
        assert_eq!(t.temp_c, 68.0);
        assert_eq!(t.clock_mhz, 2100);
        assert_eq!(t.mem_avail_gib, Some(14.25));

        let local_out = "12.5, 44, 300\n";
        let t2 = parse_probe_output(local_out, Some(22.5)).expect("parsed");
        assert_eq!(t2.power_w, 12.5);
        assert_eq!(t2.temp_c, 44.0);
        assert_eq!(t2.clock_mhz, 300);
        assert_eq!(t2.mem_avail_gib, Some(22.5));
    }

    #[test]
    fn check_tcp_port_and_http_inference_health() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().unwrap().port();
        let addr = format!("127.0.0.1:{port}");
        let url = format!("http://127.0.0.1:{port}/metrics");

        let handle = thread::spawn(move || {
            // 1st request: TCP probe
            if let Ok((_s, _)) = listener.accept() {}
            // 2nd request: /metrics with running request
            if let Ok((mut s, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 61\r\n\r\n# HELP\ntensorfold:requests_running 2\ntensorfold:requests_waiting 0\n";
                let _ = s.write_all(resp.as_bytes());
            }
            // 3rd request: /metrics returns 404 -> fallback to /health
            if let Ok((mut s, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n";
                let _ = s.write_all(resp.as_bytes());
            }
            if let Ok((mut s, _)) = listener.accept() {
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok";
                let _ = s.write_all(resp.as_bytes());
            }
        });

        assert!(check_tcp_port(&addr, Duration::from_millis(300)));
        assert_eq!(check_inference_health(&url), (true, true));
        assert_eq!(check_inference_health(&url), (true, false));

        handle.join().unwrap();
    }

    #[test]
    fn command_timeout_kills_slow_process() {
        let mut cmd = Command::new("sleep");
        cmd.arg("5");
        let start = Instant::now();
        let res = run_command_with_timeout(&mut cmd, Duration::from_millis(120));
        assert!(res.is_none());
        assert!(start.elapsed() < Duration::from_secs(2));
    }
}
