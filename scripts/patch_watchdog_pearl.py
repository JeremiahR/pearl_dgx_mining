#!/usr/bin/env python3
"""Idempotently add Pearl mainnet/testnet2 + sparkDash self-healing checks to spark-cluster-watchdog."""
from pathlib import Path

HELPER = '''
def unix_rpc_ok(sock_path: str, timeout: float = 3.0) -> bool:
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(sock_path)
        s.sendall(b'{"jsonrpc":"2.0","method":"getMiningInfo","params":{},"id":1}\\n')
        data = s.recv(4096)
        s.close()
        return b"incomplete_header_bytes" in data
    except Exception:
        return False


def check_pearl_stack(st: dict, now: float) -> None:
    """Monitor & self-heal Pearl mainnet/testnet2 gateways, bridge, and sparkDash-pearl."""
    def heal(key: str, unit: str, ok: bool, label: str, cooldown: int = 120) -> None:
        fails = st.setdefault("pearl_fails", {})
        restarts = st.setdefault("pearl_restarts", {})
        if ok:
            if fails.get(key, 0) >= 2:
                notify(f"Pearl stack recovered: {label} ({unit})")
            fails[key] = 0
            return
        fails[key] = fails.get(key, 0) + 1
        if fails[key] >= 2 and (now - restarts.get(key, 0)) >= cooldown:
            notify(f"Pearl stack unhealthy: {label} -> auto-restarting {unit}")
            restarts[key] = now
            run(["systemctl", "--user", "reset-failed", unit], timeout=10)
            run(["systemctl", "--user", "restart", unit], timeout=20)
            fails[key] = 0

    # 1. Mainnet Peryn gateway (:8337 + fresh connected stats)
    gw_ok = tcp_ok("127.0.0.1", 8337, timeout=3.0)
    try:
        gws = json.loads((Path.home() / "dsgb10/service/run/pearl_gateway_stats.json").read_text())
        if (now - float(gws.get("ts", 0))) > 60 or not gws.get("connected"):
            gw_ok = False
    except Exception:
        gw_ok = False
    heal("mainnet_gw", "pearl-gateway-mainnet.service", gw_ok, "Peryn mainnet gateway")

    # 2. Testnet2 V4 FP8 node + gateway (/tmp/pearlgw-testnet.sock live cert_version=4 job)
    t_node_ok = run(["systemctl", "--user", "is-active", "pearld-testnet.service"], timeout=5).returncode == 0
    heal("testnet_node", "pearld-testnet.service", t_node_ok, "Pearl testnet2 node")
    t_gw_ok = unix_rpc_ok("/tmp/pearlgw-testnet.sock", timeout=3.0)
    heal("testnet_gw", "pearl-gateway-testnet.service", t_gw_ok, "Pearl testnet2 FP8 gateway")

    # 3. Testnet2 multi-Spark TCP bridge (:8338)
    heal("testnet_bridge", "pearl-gateway-bridge-testnet.service", tcp_ok("127.0.0.1", 8338, timeout=3.0), "Pearl testnet2 bridge :8338")

    # 4. sparkDash-pearl dashboard (:5555)
    heal("sparkdash", "sparkdash.service", http_ok("http://127.0.0.1:5555/api/pearl/status", timeout=5.0), "sparkDash-pearl :5555")
'''

def main() -> None:
    wd = Path.home() / ".local/bin/spark-cluster-watchdog"
    src = wd.read_text(encoding="utf-8")
    if "def check_pearl_stack(" in src:
        print("spark-cluster-watchdog already has check_pearl_stack")
        return
    anchor = "    # 7. Periodic RDMA & GPU thermal telemetry (every 5 min)\n    check_telemetry(st, now)"
    assert anchor in src, "Expected anchor not found in spark-cluster-watchdog"
    src = src.replace("def check_telemetry(", HELPER + "\n\ndef check_telemetry(", 1)
    src = src.replace(
        anchor,
        anchor + "\n\n    # 8. Pearl mainnet + testnet2 FP8 + sparkDash self-healing\n    check_pearl_stack(st, now)",
        1,
    )
    wd.write_text(src, encoding="utf-8")
    print("Patched spark-cluster-watchdog cleanly")


if __name__ == "__main__":
    main()
