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

use crate::json_mini::{parse as parse_json, JsonValue};

#[derive(Debug, Clone, PartialEq)]
pub struct RankPearlStats {
    pub ts: f64,
    pub tmac_s: f64,
    pub infer_tflops: f64,
    pub infer_calls: i64,
    pub infer_proofs_submitted: i64,
    pub infer_proofs_accepted: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SparkTelemetry {
    pub power_w: f64,
    pub temp_c: f64,
    pub clock_mhz: i64,
    pub mem_avail_gib: Option<f64>,
    pub pearl_stats: Option<RankPearlStats>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClusterStats {
    pub ranks_reporting: usize,
    pub cluster_tmac_s: f64,
    pub cluster_infer_tflops: f64,
    pub cluster_infer_calls: i64,
    pub cluster_infer_proofs_submitted: i64,
    pub cluster_infer_proofs_accepted: i64,
    pub per_rank_tmac_s: BTreeMap<String, f64>,
}

impl ClusterStats {
    pub fn to_json(&self) -> JsonValue {
        let per_rank: Vec<(String, JsonValue)> = self
            .per_rank_tmac_s
            .iter()
            .map(|(host, tmac)| (host.clone(), JsonValue::Float(*tmac)))
            .collect();
        JsonValue::obj(vec![
            ("ranks_reporting", JsonValue::Int(self.ranks_reporting as i64)),
            ("cluster_tmac_s", JsonValue::Float(self.cluster_tmac_s)),
            (
                "cluster_infer_tflops",
                JsonValue::Float(self.cluster_infer_tflops),
            ),
            ("cluster_infer_calls", JsonValue::Int(self.cluster_infer_calls)),
            (
                "cluster_infer_proofs_submitted",
                JsonValue::Int(self.cluster_infer_proofs_submitted),
            ),
            (
                "cluster_infer_proofs_accepted",
                JsonValue::Int(self.cluster_infer_proofs_accepted),
            ),
            ("per_rank_tmac_s", JsonValue::Object(per_rank)),
        ])
    }
}

/// Sum per-rank `pearl_stats.json` metrics across all fresh ranks (`now_ts - ts <= max_age_s`).
pub fn aggregate_cluster_stats(
    telem: &BTreeMap<String, SparkTelemetry>,
    now_ts: f64,
    max_age_s: f64,
) -> ClusterStats {
    let mut ranks_reporting = 0usize;
    let mut cluster_tmac_s = 0.0f64;
    let mut cluster_infer_tflops = 0.0f64;
    let mut cluster_infer_calls = 0i64;
    let mut cluster_infer_proofs_submitted = 0i64;
    let mut cluster_infer_proofs_accepted = 0i64;
    let mut per_rank_tmac_s = BTreeMap::new();

    for (host, t) in telem {
        if let Some(ref s) = t.pearl_stats {
            if (now_ts - s.ts) <= max_age_s {
                ranks_reporting += 1;
                cluster_tmac_s += s.tmac_s;
                cluster_infer_tflops += s.infer_tflops;
                cluster_infer_calls += s.infer_calls;
                cluster_infer_proofs_submitted += s.infer_proofs_submitted;
                cluster_infer_proofs_accepted += s.infer_proofs_accepted;
                per_rank_tmac_s.insert(host.clone(), round_decimals(s.tmac_s, 2));
            }
        }
    }

    ClusterStats {
        ranks_reporting,
        cluster_tmac_s: round_decimals(cluster_tmac_s, 2),
        cluster_infer_tflops: round_decimals(cluster_infer_tflops, 3),
        cluster_infer_calls,
        cluster_infer_proofs_submitted,
        cluster_infer_proofs_accepted,
        per_rank_tmac_s,
    }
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

/// Parse a single Spark's `pearl_stats.json` payload for 4-rank aggregation.
pub fn parse_rank_pearl_stats(raw_json: &str) -> Option<RankPearlStats> {
    let trimmed = raw_json.trim();
    if trimmed.is_empty() {
        return None;
    }
    let v = parse_json(trimmed).ok()?;
    let ts = v.get("ts").and_then(JsonValue::as_f64)?;
    if !ts.is_finite() || ts <= 0.0 {
        return None;
    }
    let non_neg_f64 = |key: &str| -> f64 {
        v.get(key)
            .and_then(JsonValue::as_f64)
            .filter(|x| x.is_finite() && *x >= 0.0)
            .unwrap_or(0.0)
    };
    let non_neg_i64 = |key: &str| -> i64 {
        v.get(key)
            .and_then(JsonValue::as_f64)
            .filter(|x| x.is_finite() && *x >= 0.0)
            .map(|x| x.round() as i64)
            .unwrap_or(0)
    };
    Some(RankPearlStats {
        ts,
        tmac_s: round_decimals(non_neg_f64("tmac_s"), 2),
        infer_tflops: round_decimals(non_neg_f64("infer_tflops"), 3),
        infer_calls: non_neg_i64("infer_calls"),
        infer_proofs_submitted: non_neg_i64("infer_proofs_submitted"),
        infer_proofs_accepted: non_neg_i64("infer_proofs_accepted"),
    })
}

fn read_local_pearl_stats(run_dir: &Path) -> Option<RankPearlStats> {
    let raw = fs::read_to_string(run_dir.join("pearl_stats.json")).ok()?;
    parse_rank_pearl_stats(&raw)
}

/// Parse output from `nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.gr --format=csv,noheader,nounits`
/// plus optional trailing `MEM_MIB=<int>` line and optional `PEARL_STATS_BEGIN`..`PEARL_STATS_END` JSON block.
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
    let mut in_stats = false;
    let mut stats_buf = String::new();
    for line in &lines[1..] {
        if *line == "PEARL_STATS_BEGIN" {
            in_stats = true;
            stats_buf.clear();
            continue;
        }
        if *line == "PEARL_STATS_END" {
            in_stats = false;
            continue;
        }
        if in_stats {
            stats_buf.push_str(line);
            stats_buf.push('\n');
            continue;
        }
        if let Some(val) = line.strip_prefix("MEM_MIB=") {
            if let Ok(mib) = val.trim().parse::<f64>() {
                mem_avail_gib = Some(round_decimals(mib / 1024.0, 2));
            }
        }
    }

    let pearl_stats = parse_rank_pearl_stats(&stats_buf);

    Some(SparkTelemetry {
        power_w,
        temp_c,
        clock_mhz,
        mem_avail_gib,
        pearl_stats,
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

/// Build hardened SSH ControlMaster arguments with aggressive keepalive so dead mux sockets fail fast.
pub fn build_ssh_control_args(ctrl_path: &str) -> Vec<String> {
    vec![
        "-o".to_string(),
        "ConnectTimeout=2".to_string(),
        "-o".to_string(),
        "BatchMode=yes".to_string(),
        "-o".to_string(),
        "ControlMaster=auto".to_string(),
        "-o".to_string(),
        "ControlPersist=300".to_string(),
        "-o".to_string(),
        "ServerAliveInterval=5".to_string(),
        "-o".to_string(),
        "ServerAliveCountMax=2".to_string(),
        "-o".to_string(),
        format!("ControlPath={ctrl_path}"),
    ]
}

/// Single remote SSH probe command: collects GPU power/temp/clock, MemAvailable, and the newest pearl_stats[_rank*].json in one round-trip.
pub const REMOTE_PROBE_QUERY: &str = "nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.gr --format=csv,noheader,nounits | head -n1; awk '/^MemAvailable:/{printf \"MEM_MIB=%d\\n\", int($2/1024)}' /proc/meminfo; sf=$(ls -t ~/dsgb10/service/run/pearl_stats_rank*.json ~/dsgb10/service/run/pearl_stats.json 2>/dev/null | head -n1); if [ -n \"$sf\" ] && [ -r \"$sf\" ]; then printf 'PEARL_STATS_BEGIN\\n'; cat \"$sf\" 2>/dev/null || true; printf '\\nPEARL_STATS_END\\n'; fi";

fn probe_single_host(
    host: &str,
    is_local: bool,
    ctrl_path: &str,
    run_dir: &Path,
) -> Option<SparkTelemetry> {
    let timeout = Duration::from_secs(4);
    if is_local {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=power.draw,temperature.gpu,clocks.gr",
            "--format=csv,noheader,nounits",
        ]);
        let out = run_command_with_timeout(&mut cmd, timeout)?;
        let mem = read_local_mem_avail_gib();
        let mut telem = parse_probe_output(&out, mem)?;
        telem.pearl_stats = read_local_pearl_stats(run_dir);
        Some(telem)
    } else {
        let mut cmd = Command::new("ssh");
        cmd.args(build_ssh_control_args(ctrl_path));
        cmd.args([host, REMOTE_PROBE_QUERY]);
        let out = run_command_with_timeout(&mut cmd, timeout)?;
        parse_probe_output(&out, None)
    }
}

/// Probe all hosts concurrently in parallel threads.
pub fn sample_cluster_telemetry(
    hosts: &[String],
    run_dir: &Path,
) -> BTreeMap<String, SparkTelemetry> {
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
                s.spawn(move || (host.clone(), probe_single_host(host, is_local, ctrl, run_dir)))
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

/// Minimal valid 1x1 RGB PNG (base64) for verifying that the vision encoder can actually
/// decode/encode an image on CUDA rather than merely accepting TCP connections after a failed warm-up.
const VISION_PROBE_PAYLOAD: &[u8] = br#"{"images":[{"data":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}]}"#;

/// End-to-end framed vision protocol probe against `vision_encoder.py`.
/// Returns `(true, "")` when the encoder replies `{"ok": true, ...}`, or `(false, reason)` on
/// connection error, timeout, protocol failure, or `{"ok": false, "error": "..."}` (e.g. CUDA OOM).
pub fn check_vision_health(addr: &str, timeout: Duration) -> (bool, String) {
    let clean = addr.trim().strip_prefix("tcp://").unwrap_or(addr.trim());
    let sock = match clean.to_socket_addrs().ok().and_then(|mut it| it.next()) {
        Some(s) => s,
        None => return (false, format!("invalid vision address '{clean}'")),
    };
    let mut stream = match TcpStream::connect_timeout(&sock, timeout) {
        Ok(s) => s,
        Err(e) => return (false, format!("TCP connect failed: {e}")),
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req_len = (VISION_PROBE_PAYLOAD.len() as u32).to_le_bytes();
    if let Err(e) = stream
        .write_all(&req_len)
        .and_then(|_| stream.write_all(VISION_PROBE_PAYLOAD))
    {
        return (false, format!("request write failed: {e}"));
    }

    let mut hdr_len_buf = [0u8; 4];
    if let Err(e) = stream.read_exact(&mut hdr_len_buf) {
        return (false, format!("reply header length failed: {e}"));
    }
    let hdr_len = u32::from_le_bytes(hdr_len_buf) as usize;
    if hdr_len == 0 || hdr_len > 1_048_576 {
        return (false, format!("invalid reply header length {hdr_len}"));
    }

    let mut hdr_buf = vec![0u8; hdr_len];
    if let Err(e) = stream.read_exact(&mut hdr_buf) {
        return (false, format!("reply header read failed: {e}"));
    }

    // Drain the trailing u64 data_len + bf16 embedding bytes so vision_encoder.py completes
    // sendall() cleanly without logging BrokenPipeError.
    let mut data_len_buf = [0u8; 8];
    if stream.read_exact(&mut data_len_buf).is_ok() {
        let mut rem = u64::from_le_bytes(data_len_buf).min(16 * 1024 * 1024) as usize;
        let mut sink = [0u8; 65536];
        while rem > 0 {
            let want = rem.min(sink.len());
            match stream.read(&mut sink[..want]) {
                Ok(0) | Err(_) => break,
                Ok(n) => rem -= n,
            }
        }
    }

    let hdr_str = String::from_utf8_lossy(&hdr_buf);
    let parsed = match parse_json(&hdr_str) {
        Ok(v) => v,
        Err(_) => return (false, "invalid JSON reply from vision encoder".to_string()),
    };
    if parsed.get("ok").and_then(JsonValue::as_bool) == Some(true) {
        return (true, String::new());
    }
    let err = parsed
        .get("error")
        .and_then(JsonValue::as_str)
        .unwrap_or("vision encoder returned ok=false");
    let first_line = err.lines().next().unwrap_or(err).trim();
    let concise: String = first_line.chars().take(160).collect();
    (false, concise)
}

/// Resolve the SSH host for healing the vision encoder.
/// Returns `None` when the encoder runs locally (`127.0.0.1`/`localhost`), or `Some(host)` when remote.
pub fn resolve_vision_ssh_target(
    vision_addr: &str,
    explicit_host: Option<&str>,
) -> Option<String> {
    resolve_infer_gateway_ssh_target(vision_addr, explicit_host)
}

/// Split `host:port` (stripping optional `tcp://`) into `(host, port)`.
fn split_host_port(addr: &str, default_port: u16) -> (String, u16) {
    let clean = addr.trim().strip_prefix("tcp://").unwrap_or(addr.trim());
    if let Some((h, p)) = clean.rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            return (h.to_string(), port);
        }
    }
    (clean.to_string(), default_port)
}

/// Non-invasive self-heal of the remote (or local) vision side-encoder (`vision_encoder.py`).
/// Never touches `dsgb10_rank` or `dsfront`.
///
/// Steps on the vision host:
/// 1. Defragment `zone Normal` into contiguous 2 MiB pageblocks (best-effort `sudo -n` compaction,
///    plus rootless `MADV_HUGEPAGE` 256 MiB direct compaction whenever `nr_free_pages_blocks < 8192`)
///    so NVIDIA GB10 `cuDevicePrimaryCtxRetain` (`kgrctxAllocMainCtxBuffer`) succeeds without OOM.
/// 2. Stop the wedged/unhealthy `vision_encoder.py` process cleanly.
/// 3. Relaunch `vision_encoder.py` detached using `~/dsgb10/vision/run/vision.cmd` (or defaults).
pub fn heal_vision_encoder(vision_addr: &str, explicit_host: Option<&str>) {
    let (bind_host, bind_port) = split_host_port(vision_addr, 18950);
    let script = format!(
        r#"set -u
# 1. Best-effort compaction (passwordless sudo if configured, plus rootless MADV_HUGEPAGE fallback)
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
# 2. Stop wedged vision_encoder.py cleanly (inspect /proc/*/cmdline so we never kill our own shell)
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
# 3. Relaunch detached with stdout/stderr/stdin closed so SSH returns immediately
cd "$HOME" || exit 1
if [ -s "$d/run/vision.cmd" ]; then
  vcmd=$(cat "$d/run/vision.cmd")
  setsid nohup sh -c "exec $vcmd" > "$d/logs/vision.log" 2>&1 < /dev/null &
else
  setsid nohup "$HOME/venvs/vision/bin/python" -u dsgb10/vision/code/vision_encoder.py \
    --model "$d/model" --host "{bind_host}" --port "{bind_port}" \
    --max-images 50 --max-rows 55000 --cache-mb 2048 > "$d/logs/vision.log" 2>&1 < /dev/null &
fi
echo $! > "$d/run/vision.pid"
"#
    );

    if let Some(remote_host) = resolve_vision_ssh_target(vision_addr, explicit_host) {
        let ctrl_path = ssh_control_path();
        let mut cmd = Command::new("ssh");
        cmd.args(build_ssh_control_args(&ctrl_path));
        cmd.args([remote_host.as_str(), script.as_str()]);
        let _ = run_command_with_timeout(&mut cmd, Duration::from_secs(20));
    } else {
        let mut cmd = Command::new("bash");
        cmd.args(["-c", script.as_str()]);
        let _ = run_command_with_timeout(&mut cmd, Duration::from_secs(20));
    }
}

/// Non-blocking TCP reachability check (e.g., vision encoder at `10.99.0.2:18950` or infer bridge `192.168.1.33:8338`).
pub fn check_tcp_port(addr: &str, timeout: Duration) -> bool {
    let clean = addr.trim().strip_prefix("tcp://").unwrap_or(addr.trim());
    let Ok(mut addrs) = clean.to_socket_addrs() else {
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

fn is_local_host_name(host: &str) -> bool {
    let h = host.trim();
    h.is_empty()
        || h.eq_ignore_ascii_case("localhost")
        || h == "127.0.0.1"
        || h == "::1"
        || h == "0.0.0.0"
}

/// Resolve the SSH target host for healing the testnet2 infer gateway + bridge.
/// Returns `None` when the gateway runs locally (`127.0.0.1`/`localhost`), or `Some(host)` when remote.
pub fn resolve_infer_gateway_ssh_target(
    bridge_addr: &str,
    explicit_host: Option<&str>,
) -> Option<String> {
    if let Some(h) = explicit_host.map(str::trim).filter(|s| !s.is_empty()) {
        return if is_local_host_name(h) {
            None
        } else {
            Some(h.to_string())
        };
    }
    let clean = bridge_addr
        .trim()
        .strip_prefix("tcp://")
        .unwrap_or(bridge_addr.trim());
    let host = if let Some(rest) = clean.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else if let Some((h, _port)) = clean.rsplit_once(':') {
        h
    } else {
        clean
    };
    if is_local_host_name(host) {
        None
    } else {
        Some(host.to_string())
    }
}

/// Non-invasive self-heal of testnet2 inference gateway + TCP bridge (locally or over SSH when remote).
pub fn heal_infer_gateway(bridge_addr: &str, explicit_host: Option<&str>) {
    if let Some(remote_host) = resolve_infer_gateway_ssh_target(bridge_addr, explicit_host) {
        let ctrl_path = ssh_control_path();
        let mut cmd = Command::new("ssh");
        cmd.args(build_ssh_control_args(&ctrl_path));
        cmd.args([
            remote_host.as_str(),
            "systemctl --user restart pearl-gateway-testnet.service pearl-gateway-bridge-testnet.service",
        ]);
        let _ = run_command_with_timeout(&mut cmd, Duration::from_secs(10));
    } else {
        let _ = Command::new("systemctl")
            .args([
                "--user",
                "restart",
                "pearl-gateway-testnet.service",
                "pearl-gateway-bridge-testnet.service",
            ])
            .status();
    }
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

    #[test]
    fn ssh_control_args_include_server_alive_keepalive() {
        let args = build_ssh_control_args("/tmp/pearl-wd-%r@%h");
        let joined = args.join(" ");
        assert!(joined.contains("-o ServerAliveInterval=5"));
        assert!(joined.contains("-o ServerAliveCountMax=2"));
        assert!(joined.contains("-o ControlMaster=auto"));
        assert!(joined.contains("-o ControlPath=/tmp/pearl-wd-%r@%h"));
        assert!(REMOTE_PROBE_QUERY.contains("pearl_stats.json"));
    }

    #[test]
    fn parse_probe_output_with_pearl_stats_and_aggregate_4_ranks() {
        let now = 1766465000.0;
        let s1 = parse_probe_output(
            "45.1, 64, 2100\nMEM_MIB=16384\nPEARL_STATS_BEGIN\n{\"ts\":1766464995,\"tmac_s\":36.5,\"infer_tflops\":12.25,\"infer_calls\":100,\"infer_proofs_submitted\":4,\"infer_proofs_accepted\":3}\nPEARL_STATS_END\n",
            None,
        )
        .unwrap();
        let s2 = parse_probe_output(
            "46.2, 65, 2110\nMEM_MIB=15360\nPEARL_STATS_BEGIN\n{\"ts\":1766464990,\"tmac_s\":38.2,\"infer_tflops\":12.50,\"infer_calls\":102,\"infer_proofs_submitted\":5,\"infer_proofs_accepted\":5}\nPEARL_STATS_END\n",
            None,
        )
        .unwrap();
        let s3 = parse_probe_output(
            "47.0, 68, 2090\nMEM_MIB=14336\nPEARL_STATS_BEGIN\n{\"ts\":1766464985,\"tmac_s\":34.8,\"infer_tflops\":11.75,\"infer_calls\":98,\"infer_proofs_submitted\":3,\"infer_proofs_accepted\":3}\nPEARL_STATS_END\n",
            None,
        )
        .unwrap();
        // Stale rank (ts 35s old > 20s) must be excluded from cluster_stats
        let s4_stale = parse_probe_output(
            "44.0, 63, 2050\nMEM_MIB=15000\nPEARL_STATS_BEGIN\n{\"ts\":1766464965,\"tmac_s\":40.0,\"infer_tflops\":99.0,\"infer_calls\":999,\"infer_proofs_submitted\":9,\"infer_proofs_accepted\":9}\nPEARL_STATS_END\n",
            None,
        )
        .unwrap();

        let mut telem = BTreeMap::new();
        telem.insert("spark-1".to_string(), s1);
        telem.insert("spark-2".to_string(), s2);
        telem.insert("spark-3".to_string(), s3);
        telem.insert("spark-4".to_string(), s4_stale);

        let agg = aggregate_cluster_stats(&telem, now, 20.0);
        assert_eq!(agg.ranks_reporting, 3);
        assert_eq!(agg.cluster_tmac_s, 109.5);
        assert_eq!(agg.cluster_infer_tflops, 36.5);
        assert_eq!(agg.cluster_infer_calls, 300);
        assert_eq!(agg.cluster_infer_proofs_submitted, 12);
        assert_eq!(agg.cluster_infer_proofs_accepted, 11);
        assert_eq!(agg.per_rank_tmac_s.len(), 3);
        assert_eq!(agg.per_rank_tmac_s.get("spark-1"), Some(&36.5));
        assert_eq!(agg.per_rank_tmac_s.get("spark-2"), Some(&38.2));
        assert_eq!(agg.per_rank_tmac_s.get("spark-3"), Some(&34.8));
        assert!(!agg.per_rank_tmac_s.contains_key("spark-4"));

        let j = agg.to_json();
        assert_eq!(j.get("ranks_reporting").and_then(JsonValue::as_i64), Some(3));
        assert_eq!(j.get("cluster_tmac_s").and_then(JsonValue::as_f64), Some(109.5));
        assert_eq!(
            j.get("cluster_infer_calls").and_then(JsonValue::as_i64),
            Some(300)
        );
        let per = j.get("per_rank_tmac_s").expect("per_rank_tmac_s");
        assert_eq!(per.get("spark-2").and_then(JsonValue::as_f64), Some(38.2));
    }

    #[test]
    fn resolve_infer_gateway_ssh_target_local_and_remote() {
        assert_eq!(resolve_infer_gateway_ssh_target("127.0.0.1:8338", None), None);
        assert_eq!(resolve_infer_gateway_ssh_target("localhost:8338", None), None);
        assert_eq!(
            resolve_infer_gateway_ssh_target("192.168.1.33:8338", None).as_deref(),
            Some("192.168.1.33")
        );
        assert_eq!(
            resolve_infer_gateway_ssh_target("tcp://192.168.1.33:8338", None).as_deref(),
            Some("192.168.1.33")
        );
        assert_eq!(
            resolve_infer_gateway_ssh_target("192.168.1.33:8338", Some("spark-4")).as_deref(),
            Some("spark-4")
        );
        assert_eq!(
            resolve_infer_gateway_ssh_target("192.168.1.33:8338", Some("localhost")),
            None
        );
    }

    #[test]
    fn check_vision_health_handles_ok_and_cuda_oom() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let port = listener.local_addr().unwrap().port();
        let addr = format!("127.0.0.1:{port}");

        let handle = thread::spawn(move || {
            // 1st probe: healthy reply with 16 dummy embedding bytes
            if let Ok((mut s, _)) = listener.accept() {
                let mut len_b = [0u8; 4];
                s.read_exact(&mut len_b).unwrap();
                let req_len = u32::from_le_bytes(len_b) as usize;
                let mut req = vec![0u8; req_len];
                s.read_exact(&mut req).unwrap();
                let hdr = br#"{"ok":true,"images":[{"rows":184}]}"#;
                let data = [0u8; 16];
                s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
                s.write_all(hdr).unwrap();
                s.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
                s.write_all(&data).unwrap();
            }
            // 2nd probe: CUDA OOM error reply (mimics failed warm-up on fragmented GB10)
            if let Ok((mut s, _)) = listener.accept() {
                let mut len_b = [0u8; 4];
                s.read_exact(&mut len_b).unwrap();
                let req_len = u32::from_le_bytes(len_b) as usize;
                let mut req = vec![0u8; req_len];
                s.read_exact(&mut req).unwrap();
                let hdr = br#"{"ok":false,"error":"CUDA error: out of memory\nReturning 2 from cuDevicePrimaryCtxRetain"}"#;
                s.write_all(&(hdr.len() as u32).to_le_bytes()).unwrap();
                s.write_all(hdr).unwrap();
                s.write_all(&0u64.to_le_bytes()).unwrap();
            }
        });

        let (ok1, err1) = check_vision_health(&addr, Duration::from_secs(2));
        assert!(ok1);
        assert!(err1.is_empty());

        let (ok2, err2) = check_vision_health(&addr, Duration::from_secs(2));
        assert!(!ok2);
        assert_eq!(err2, "CUDA error: out of memory");

        handle.join().unwrap();

        assert_eq!(
            resolve_vision_ssh_target("10.99.0.2:18950", Some("spark-2")).as_deref(),
            Some("spark-2")
        );
        assert_eq!(resolve_vision_ssh_target("127.0.0.1:18950", None), None);
    }
}
