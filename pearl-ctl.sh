#!/usr/bin/env bash
# Live control utility for Pearl mining on the running 4x DGX Spark cluster (no restart needed!).
#
# Usage:
#   ./pearl-ctl.sh pct <0-100>            # Live-adjust idle mining power % (e.g. 0, 20, 50, 100)
#   ./pearl-ctl.sh watts <W|max|0>        # Live-adjust idle energy threshold in Watts/Spark
#   ./pearl-ctl.sh network <mainnet|testnet2>  # Switch network and restart cluster
#   ./pearl-ctl.sh status                 # Show live mining & cluster status
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PCT_FILE="$HOME/dsgb10/service/run/pearl_idle_pct"

case "${1:-}" in
  pct)
    val="${2:-}"
    if [[ -z "${val}" ]]; then
      echo "Usage: $0 pct <0-100>" >&2
      exit 1
    fi
    mkdir -p "$(dirname "${PCT_FILE}")"
    echo "${val}" > "${PCT_FILE}"
    echo "Updated live idle mining power cap -> ${val}% (takes effect within 1s across all 4 Sparks)."
    ;;
  watts)
    val="${2:-}"
    if [[ -z "${val}" ]]; then
      echo "Usage: $0 watts <watts|max|0>" >&2
      exit 1
    fi
    mkdir -p "$(dirname "${PCT_FILE}")"
    if [[ "${val}" == "max" || "${val}" == "MAX" ]]; then
      echo "100" > "${PCT_FILE}"
    else
      echo "${val}" > "${PCT_FILE}"
    fi
    echo "Updated live idle energy cap -> ${val}%/W (takes effect within 1s across all 4 Sparks)."
    ;;
  network)
    net="${2:-}"
    if [[ "${net}" != "testnet2" && "${net}" != "mainnet" ]]; then
      echo "Usage: $0 network <mainnet|testnet2>" >&2
      exit 1
    fi
    if [[ -f "${ROOT}/scripts/pearl.conf" ]]; then
      sed -i "s/^PEARL_NETWORK=.*/PEARL_NETWORK=${net}/" "${ROOT}/scripts/pearl.conf"
    fi
    echo "Switching Pearl network to ${net}..."
    PEARL_NETWORK="${net}" "${ROOT}/start-switchless.sh" restart
    ;;
  status)
    exec "${ROOT}/status.sh"
    ;;
  *)
    echo "Usage: $0 {pct <0-100> | watts <W|max|0> | network <mainnet|testnet2> | status}" >&2
    exit 1
    ;;
esac
