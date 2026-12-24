#!/usr/bin/env bash
# Plug-and-play launcher for Mia's DeepSeek-V4.1-Flash-1214 + Pearl V3/V4 Mining on 4x DGX Sparks.
#
# Usage:
#   ./start.sh [start|restart]
#   PEARL_IDLE_POWER_PCT=20 ./start.sh restart
#   PEARL_NETWORK=testnet2 ./start.sh restart
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MIA_REPO="${MIA_REPO:-$HOME/code/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks}"
CONF="${PEARL_CONF:-${ROOT}/scripts/pearl.conf}"
[[ -f "${CONF}" ]] && source "${CONF}"

PEARL_ENABLE="${PEARL_ENABLE:-1}"
PEARL_NETWORK="${PEARL_NETWORK:-mainnet}"
PEARL_POOL_NAME="${PEARL_POOL_NAME:-Peryn}"
PEARL_MINING_ADDRESS="${PEARL_MINING_ADDRESS:-}"
PEARL_IDLE_POWER_PCT="${PEARL_IDLE_POWER_PCT:-45}"
PEARL_MAX_POWER_W="${PEARL_MAX_POWER_W:-100}"
PEARL_MAX_TEMP_C="${PEARL_MAX_TEMP_C:-78}"
PEARL_IDLE_RESUME_MS="${PEARL_IDLE_RESUME_MS:-250}"
PEARL_STALE_JOB_TIMEOUT_S="${PEARL_STALE_JOB_TIMEOUT_S:-480}"
PEARL_IDLE_M="${PEARL_IDLE_M:-4096}"
PEARL_IDLE_N="${PEARL_IDLE_N:-16384}"
PEARL_IDLE_K="${PEARL_IDLE_K:-4096}"
PEARL_INFER_MINE="${PEARL_INFER_MINE:-1}"
PEARL_INFER_MIN_M="${PEARL_INFER_MIN_M:-256}"
PEARL_INFER_LAYER_STRIDE="${PEARL_INFER_LAYER_STRIDE:-1}"
PEARL_INFER_WKV="${PEARL_INFER_WKV:-1}"
PEARL_INFER_WQB="${PEARL_INFER_WQB:-1}"
PEARL_INFER_TOA_WQB="${PEARL_INFER_TOA_WQB:-1}"
PEARL_INFER_WOB="${PEARL_INFER_WOB:-1}"
PEARL_NOWRITE_A="${PEARL_NOWRITE_A:-1}"
PEARL_PRESTAGE="${PEARL_PRESTAGE:-1}"
PEARL_INFER_SHARED_SHADOW_ONLY="${PEARL_INFER_SHARED_SHADOW_ONLY:-0}"
PEARL_DECODE_MINE="${PEARL_DECODE_MINE:-0}"
PEARL_DECODE_LAYER_STRIDE="${PEARL_DECODE_LAYER_STRIDE:-2}"
PEARL_DECODE_MAX_M="${PEARL_DECODE_MAX_M:-12}"
PEARL_REGISTER_LATE_LAYERS="${PEARL_REGISTER_LATE_LAYERS:-0}"
PEARL_INFER_NETWORK="${PEARL_INFER_NETWORK:-testnet2}"
PEARL_GATEWAY_BRIDGE_HOST="${PEARL_GATEWAY_BRIDGE_HOST:-127.0.0.1}"
PEARL_GATEWAY_BRIDGE_PORT="${PEARL_GATEWAY_BRIDGE_PORT:-8337}"
PEARL_INFER_BRIDGE_HOST="${PEARL_INFER_BRIDGE_HOST:-${PEARL_GATEWAY_BRIDGE_HOST}}"
PEARL_INFER_BRIDGE_PORT="${PEARL_INFER_BRIDGE_PORT:-8338}"
DSGB10_COPY_SAM="${DSGB10_COPY_SAM:-0}"
DSGB10_COPY_SHARED="${DSGB10_COPY_SHARED:-0}"
DSGB10_SPILL_E8="${DSGB10_SPILL_E8:-1}"
PEARL_TMA="${PEARL_TMA:-1}"

if [[ "${PEARL_NETWORK}" == "mainnet" ]]; then
  RANK0_GW="unix:///tmp/pearlgw-mainnet.sock"
else
  RANK0_GW="unix:///tmp/pearlgw-testnet.sock"
fi
WORKER_GW="tcp://${PEARL_GATEWAY_BRIDGE_HOST}:${PEARL_GATEWAY_BRIDGE_PORT}"
if [[ -n "${PEARL_INFER_GATEWAY_RANK0_ADDR:-}" ]]; then
  INFER_RANK0_GW="${PEARL_INFER_GATEWAY_RANK0_ADDR}"
elif [[ "${PEARL_INFER_BRIDGE_HOST}" != "${PEARL_GATEWAY_BRIDGE_HOST}" ]]; then
  INFER_RANK0_GW="tcp://${PEARL_INFER_BRIDGE_HOST}:${PEARL_INFER_BRIDGE_PORT}"
else
  INFER_RANK0_GW="unix:///tmp/pearlgw-testnet.sock"
fi
if [[ -n "${PEARL_INFER_GATEWAY_ADDR:-}" ]]; then
  INFER_WORKER_GW="${PEARL_INFER_GATEWAY_ADDR}"
elif [[ "${INFER_RANK0_GW}" == tcp://* ]]; then
  INFER_WORKER_GW="${INFER_RANK0_GW}"
else
  INFER_WORKER_GW="tcp://${PEARL_INFER_BRIDGE_HOST}:${PEARL_INFER_BRIDGE_PORT}"
fi

BIN="${DSGB10_BIN:-${ROOT}/ds41f-engine/engine/build/server/dsgb10_rank}"
if [[ ! -x "${BIN}" ]]; then
  echo "Building Pearl-enabled dsgb10_rank first..."
  "${ROOT}/scripts/build-ds41f-pearl.sh"
fi

if [[ "${PEARL_ENABLE}" == "1" && "${PEARL_SKIP_SETUP:-0}" != "1" ]]; then
  bash "${ROOT}/scripts/setup-pearl-node.sh" "${PEARL_NETWORK}"
fi

# Seed pearl_idle_pct if missing, but do NOT overwrite PEARL_IDLE_POWER_PCT from the
# transient watchdog file (which may hold a mem_guard/thermal-throttled 0/5/20% value).
mkdir -p "$HOME/dsgb10/service/run"
if [[ ! -f "$HOME/dsgb10/service/run/pearl_idle_pct" ]]; then
  echo "${PEARL_IDLE_POWER_PCT}" > "$HOME/dsgb10/service/run/pearl_idle_pct"
fi

# Preserve existing live pearl_infer_mine if already set by sparkDash/pearl-ctl.sh, else seed default
if [[ ! -f "$HOME/dsgb10/service/run/pearl_infer_mine" ]]; then
  echo "${PEARL_INFER_MINE}" > "$HOME/dsgb10/service/run/pearl_infer_mine"
else
  PEARL_INFER_MINE="$(cat "$HOME/dsgb10/service/run/pearl_infer_mine" | tr -d '[:space:]')"
fi

# Best-effort propagation of pearl_infer_mine to peer Sparks so all 4 ranks stay coherent
_local_host="$(hostname -s 2>/dev/null || hostname)"
for _h in ${PEARL_CLUSTER_HOSTS:-spark-1 spark-2 spark-3 spark-4}; do
  if [[ "${_h}" != "${_local_host}" ]]; then
    ssh -o ConnectTimeout=2 -o BatchMode=yes "${_h}" \
      "mkdir -p ~/dsgb10/service/run && printf '%s\n' '${PEARL_INFER_MINE}' > ~/dsgb10/service/run/pearl_infer_mine.tmp && mv -f ~/dsgb10/service/run/pearl_infer_mine.tmp ~/dsgb10/service/run/pearl_infer_mine" \
      >/dev/null 2>&1 &
  fi
done
wait || true

PEARL_SETENV_ARGS=(
  --setenv "PEARL_ENABLE=${PEARL_ENABLE}"
  --setenv "PEARL_NETWORK=${PEARL_NETWORK}"
  --setenv "PEARL_POOL_NAME=${PEARL_POOL_NAME}"
  --setenv "PEARL_MINING_ADDRESS=${PEARL_MINING_ADDRESS}"
  --setenv "PEARL_GATEWAY_RANK0_ADDR=${RANK0_GW}"
  --setenv "PEARL_GATEWAY_ADDR=${WORKER_GW}"
  --setenv "PEARL_IDLE_POWER_PCT=${PEARL_IDLE_POWER_PCT}"
  --setenv "PEARL_MAX_POWER_W=${PEARL_MAX_POWER_W}"
  --setenv "PEARL_MAX_TEMP_C=${PEARL_MAX_TEMP_C}"
  --setenv "PEARL_IDLE_RESUME_MS=${PEARL_IDLE_RESUME_MS}"
  --setenv "PEARL_STALE_JOB_TIMEOUT_S=${PEARL_STALE_JOB_TIMEOUT_S}"
  --setenv "PEARL_IDLE_M=${PEARL_IDLE_M}"
  --setenv "PEARL_IDLE_N=${PEARL_IDLE_N}"
  --setenv "PEARL_IDLE_K=${PEARL_IDLE_K}"
  --setenv "PEARL_INFER_MINE=${PEARL_INFER_MINE}"
  --setenv "PEARL_INFER_MIN_M=${PEARL_INFER_MIN_M}"
  --setenv "PEARL_INFER_LAYER_STRIDE=${PEARL_INFER_LAYER_STRIDE}"
  --setenv "PEARL_INFER_WKV=${PEARL_INFER_WKV}"
  --setenv "PEARL_INFER_WQB=${PEARL_INFER_WQB}"
  --setenv "PEARL_INFER_TOA_WQB=${PEARL_INFER_TOA_WQB}"
  --setenv "PEARL_INFER_WOB=${PEARL_INFER_WOB}"
  --setenv "PEARL_NOWRITE_A=${PEARL_NOWRITE_A}"
  --setenv "PEARL_PRESTAGE=${PEARL_PRESTAGE}"
  --setenv "PEARL_INFER_SHARED_SHADOW_ONLY=${PEARL_INFER_SHARED_SHADOW_ONLY}"
  --setenv "PEARL_DECODE_MINE=${PEARL_DECODE_MINE}"
  --setenv "PEARL_DECODE_LAYER_STRIDE=${PEARL_DECODE_LAYER_STRIDE}"
  --setenv "PEARL_DECODE_MAX_M=${PEARL_DECODE_MAX_M}"
  --setenv "PEARL_REGISTER_LATE_LAYERS=${PEARL_REGISTER_LATE_LAYERS}"
  --setenv "PEARL_INFER_NETWORK=${PEARL_INFER_NETWORK}"
  --setenv "PEARL_INFER_GATEWAY_RANK0_ADDR=${INFER_RANK0_GW}"
  --setenv "PEARL_INFER_GATEWAY_ADDR=${INFER_WORKER_GW}"
  --setenv "PEARL_TMA=${PEARL_TMA}"
  --setenv "DSGB10_COPY_SAM=${DSGB10_COPY_SAM}"
  --setenv "DSGB10_COPY_SHARED=${DSGB10_COPY_SHARED}"
  --setenv "DSGB10_SPILL_E8=${DSGB10_SPILL_E8}"
)

if [[ -f "${MIA_REPO}/scripts/local.sh" ]]; then
  # shellcheck disable=SC1090
  source "${MIA_REPO}/scripts/local.sh"
fi

export DSGB10_BIN="${BIN}"
export ENGINE_EXTRA_ARGS="${ENGINE_EXTRA_ARGS:-} ${PEARL_SETENV_ARGS[*]} ${EXTRA_ENGINE_ARGS:-}"

echo "Starting 4x DGX Spark cluster with Pearl V3/V4 mining:"
echo "  Binary:      ${DSGB10_BIN}"
echo "  Idle net:    ${PEARL_NETWORK} (${PEARL_POOL_NAME}, wallet=${PEARL_MINING_ADDRESS})"
echo "  Gateway:     rank0=${RANK0_GW}, workers=${WORKER_GW}"
echo "  Infer GW:    rank0=${INFER_RANK0_GW}, workers=${INFER_WORKER_GW}"
echo "  Idle cap:    ${PEARL_IDLE_POWER_PCT}% of ${PEARL_MAX_POWER_W}W/Spark (temp cap ${PEARL_MAX_TEMP_C}C)"
echo "  Infer mine:  ${PEARL_INFER_MINE} (net=${PEARL_INFER_NETWORK}, decode=${PEARL_DECODE_MINE}, min_m=${PEARL_INFER_MIN_M}, stride=${PEARL_INFER_LAYER_STRIDE})"

exec "${MIA_REPO}/start.sh" "${1:-restart}"
