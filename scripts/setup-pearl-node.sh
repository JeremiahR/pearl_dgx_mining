#!/usr/bin/env bash
# Configure and start pearl-gateway + multi-Spark TCP bridge (and pearld in solo mode)
# for either mainnet (e.g. Peryn pool) or testnet2.
# Usage:
#   ./scripts/setup-pearl-node.sh [mainnet|testnet2]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CONF="${ROOT}/scripts/pearl.conf"
[[ -f "${CONF}" ]] && source "${CONF}"

NET="${1:-${PEARL_NETWORK:-mainnet}}"
MINING_ADDR="${PEARL_MINING_ADDRESS:-}"
BRIDGE_PORT="${PEARL_GATEWAY_BRIDGE_PORT:-8337}"
PEARL_VENV="${PEARL_VENV:-$HOME/code/pearl/pearl-fp8/.venv}"
PEARLD_BIN="${PEARLD_BIN:-$HOME/.local/bin/pearld}"

if [[ "${NET}" != "testnet2" && "${NET}" != "mainnet" ]]; then
  echo "Usage: $0 [mainnet|testnet2]" >&2
  exit 1
fi

mkdir -p "$HOME/.pearld" "$HOME/.config/systemd/user"

if [[ "${NET}" == "testnet2" ]]; then
  RPC_PORT=44111
  SOCK_PATH="/tmp/pearlgw-testnet.sock"
  PEARLD_CONF="$HOME/.pearld/pearld-testnet.conf"
  GW_ENV="$HOME/.pearld/pearl-gateway-testnet.env"
  PEARLD_SVC="pearld-testnet.service"
  GW_SVC="pearl-gateway-testnet.service"
  BRIDGE_SVC="pearl-gateway-bridge-testnet.service"
  NET_FLAG="testnet2=1"
else
  RPC_PORT=44107
  SOCK_PATH="/tmp/pearlgw-mainnet.sock"
  PEARLD_CONF="$HOME/.pearld/pearld-mainnet.conf"
  GW_ENV="$HOME/.pearld/pearl-gateway-mainnet.env"
  PEARLD_SVC="pearld-mainnet.service"
  GW_SVC="pearl-gateway-mainnet.service"
  BRIDGE_SVC="pearl-gateway-bridge-mainnet.service"
  NET_FLAG=""
fi

POOL_MODE=0
[[ -n "${POOL_STRATUM_URL:-}" ]] && POOL_MODE=1

if [[ "${POOL_MODE}" == "0" ]]; then
  if [[ ! -f "${PEARLD_CONF}" ]]; then
    RPC_USER="$(openssl rand -base64 24)"
    RPC_PASS="$(openssl rand -base64 24)"
    {
      echo "[Application Options]"
      [[ -n "${NET_FLAG}" ]] && echo "${NET_FLAG}"
      echo "rpcuser=${RPC_USER}"
      echo "rpcpass=${RPC_PASS}"
      echo "rpclisten=127.0.0.1:${RPC_PORT}"
      echo "notls=1"
      echo "txindex=1"
      [[ -n "${MINING_ADDR}" ]] && echo "miningaddr=${MINING_ADDR}"
      if [[ "${NET}" == "testnet2" ]]; then
        echo "addpeer=8.235.47.65:44112"
        echo "addpeer=35.233.220.13:44112"
        echo "addpeer=104.206.236.126:44112"
      fi
    } > "${PEARLD_CONF}"
    chmod 600 "${PEARLD_CONF}"
  fi
  RPC_USER="$(awk -F= '/^rpcuser=/{print $2; exit}' "${PEARLD_CONF}")"
  RPC_PASS="$(awk -F= '/^rpcpass=/{print $2; exit}' "${PEARLD_CONF}")"
  CONF_ADDR="$(awk -F= '/^miningaddr=/{print $2; exit}' "${PEARLD_CONF}")"
  MINING_ADDR="${MINING_ADDR:-${CONF_ADDR}}"
fi

{
  echo "MINER_RPC_SOCKET_PATH=${SOCK_PATH}"
  if [[ "${POOL_MODE}" == "1" ]]; then
    echo "POOL_STRATUM_URL=${POOL_STRATUM_URL}"
    echo "POOL_ADDRESS=${MINING_ADDR}"
    echo "POOL_WORKER=${POOL_WORKER:-dgx4}"
    echo "POOL_PASSWORD=${POOL_PASSWORD:-x}"
    echo "PEARLD_MINING_ADDRESS=${MINING_ADDR}"
  else
    echo "PEARLD_RPC_URL=http://127.0.0.1:${RPC_PORT}"
    echo "PEARLD_RPC_USER=${RPC_USER}"
    echo "PEARLD_RPC_PASSWORD=${RPC_PASS}"
    [[ -n "${MINING_ADDR}" ]] && echo "PEARLD_MINING_ADDRESS=${MINING_ADDR}"
  fi
} > "${GW_ENV}"
chmod 600 "${GW_ENV}"

if [[ "${POOL_MODE}" == "0" ]]; then
  cat > "$HOME/.config/systemd/user/${PEARLD_SVC}" <<EOF
[Unit]
Description=Pearl Full Node (${NET})
After=network-online.target

[Service]
ExecStart=${PEARLD_BIN} -C ${PEARLD_CONF}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF
fi

if [[ "${POOL_MODE}" == "1" && "${POOL_STRATUM_URL}" == *"peryn.ai"* ]]; then
  # Peryn uses object-dialect Stratum with direct plain_proof submission (zero local ZK CPU overhead!)
  # peryn-gateway.py serves BOTH the Unix socket AND the TCP bridge port directly!
  systemctl --user stop "${BRIDGE_SVC}" 2>/dev/null || true
  systemctl --user disable "${BRIDGE_SVC}" 2>/dev/null || true
  cat > "$HOME/.config/systemd/user/${GW_SVC}" <<EOF
[Unit]
Description=Peryn Pearl V3/V4 Mining Gateway (${NET}, unix + :${BRIDGE_PORT})
After=network-online.target

[Service]
EnvironmentFile=${GW_ENV}
ExecStart=/usr/bin/python3 ${ROOT}/scripts/peryn-gateway.py --unix ${SOCK_PATH} --tcp-port ${BRIDGE_PORT}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable "${GW_SVC}"
  systemctl --user restart "${GW_SVC}"
  echo "Peryn ${NET} gateway (unix://${SOCK_PATH} + tcp://:${BRIDGE_PORT}) is active."
  exit 0
fi

cat > "$HOME/.config/systemd/user/${GW_SVC}" <<EOF
[Unit]
Description=Pearl V3/V4 Mining Gateway (${NET})
After=network-online.target

[Service]
EnvironmentFile=${GW_ENV}
ExecStart=${PEARL_VENV}/bin/pearl-gateway start
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
EOF

# Stop any other bridge unit bound to the same TCP port before starting this one
OTHER_BRIDGE="pearl-gateway-bridge-testnet.service"
[[ "${NET}" == "testnet2" ]] && OTHER_BRIDGE="pearl-gateway-bridge-mainnet.service"
systemctl --user stop "${OTHER_BRIDGE}" 2>/dev/null || true

cat > "$HOME/.config/systemd/user/${BRIDGE_SVC}" <<EOF
[Unit]
Description=Pearl Gateway Multi-Spark TCP Bridge (${NET}, port ${BRIDGE_PORT})
After=${GW_SVC}
Wants=${GW_SVC}

[Service]
ExecStart=/usr/bin/python3 ${ROOT}/scripts/pearl-gateway-bridge.py --unix ${SOCK_PATH} --listen 0.0.0.0:${BRIDGE_PORT}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
if [[ "${POOL_MODE}" == "0" ]]; then
  systemctl --user enable --now "${PEARLD_SVC}"
fi
systemctl --user enable "${GW_SVC}" "${BRIDGE_SVC}"
systemctl --user restart "${GW_SVC}" "${BRIDGE_SVC}"
echo "Pearl ${NET} gateway (pool_mode=${POOL_MODE}) + TCP bridge (:${BRIDGE_PORT} -> ${SOCK_PATH}) are active."
