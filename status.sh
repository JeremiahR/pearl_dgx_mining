#!/usr/bin/env bash
# Unified status for 4x DGX Spark DeepSeek-V4.1-Flash + Pearl V3/V4 mining cluster.
set -euo pipefail

MIA_REPO="${MIA_REPO:-$HOME/code/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks}"
STATS_JSON="$HOME/dsgb10/service/run/pearl_stats.json"

echo "=== DeepSeek-V4.1-Flash Cluster ==="
"${MIA_REPO}/status.sh" 2>&1 || true

echo ""
echo "=== Pearl Mining Telemetry (4x DGX Sparks) ==="
if [[ -f "${STATS_JSON}" ]]; then
  python3 - "${STATS_JSON}" "$HOME/dsgb10/service/run/pearl_infer_mine" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1]))
ctl_path = sys.argv[2]
infer_on = d.get("infer_mine_enabled", True)
if os.path.exists(ctl_path):
    raw = open(ctl_path).read().strip().lower()
    if raw in ("0", "false", "off"):
        infer_on = False
    elif raw in ("1", "true", "on"):
        infer_on = True
pct = d.get("idle_power_pct", 0.0)
cap_w = d.get("idle_watts_cap", 0.0)
cap = "100% (MAX)" if pct >= 99.5 else ("0% (OFF)" if pct <= 0 else f"{pct:.0f}% ({cap_w:.0f}W)")
infer_note = "testnet2 V4" if d.get("cert_version") == 3 else d.get("network", "?")
print(f'  Network/Pool:  {d.get("network","?")} / {d.get("pool","?")} (infer={infer_note}, wallet={d.get("wallet","")})')
print(f'  Inference Mine: {"ON" if infer_on else "OFF"} (layers={d.get("infer_layers_registered", "?")})')
print(f'  Gateway:       {"connected" if d["gateway_connected"] else "DISCONNECTED"} (cert_version={d["cert_version"]}, protocol={d.get("protocol","?")})')
print(f'  Hashrate:      {d.get("tmac_s",0):.1f} T-MAC/s ({d.get("tflops_s",0):.1f} TFLOP/s) rank 0  |  ~{d.get("cluster_est_tmac_s",0):.1f} T-MAC/s (est. 4x from rank 0)')
print(f'  Work done:     {d["total_tflops"]:.1f} TFLOP total (idle={d["idle_tflops"]:.1f}, infer={d["infer_tflops"]:.1f}, infer_calls={d["infer_calls"]})')
print(f'  Power cap:     {d["gpu_power_w"]:.1f}W live / {cap} (duty={d["idle_duty"]*100:.0f}%, temp={d["gpu_temp_c"]:.0f}C)')
print(f'  Shares/Proofs: hits={d["hits_found"]}  submitted={d["proofs_submitted"]}  accepted={d["proofs_accepted"]}  rejected={d["proofs_rejected"]}')
PY
else
  echo "  (waiting for first pearl_stats.json snapshot...)"
fi

echo ""
echo "=== 4x DGX Spark Live GPU Power / Temp / Util ==="
for h in spark-1 spark-2 spark-3 spark-4; do
  if [[ "$h" == "$(hostname)" ]]; then
    out=$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,clocks.gr --format=csv,noheader 2>/dev/null || echo "n/a")
  else
    out=$(ssh -o ConnectTimeout=2 "$h" "nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,clocks.gr --format=csv,noheader" 2>/dev/null || echo "unreachable")
  fi
  printf "  %-8s %s\n" "$h:" "$out"
done
