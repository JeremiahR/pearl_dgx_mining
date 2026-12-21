#!/usr/bin/env bash
# Live control utility for Pearl mining on the running 4x DGX Spark cluster (no restart needed!).
#
# Usage:
#   ./pearl-ctl.sh profile <off|low|med|high>  # Turnkey thermal-aware idle preset (med = Recommended)
#   ./pearl-ctl.sh pct <0-100>                 # Live-adjust exact idle power % (e.g. 0, 20, 45, 100)
#   ./pearl-ctl.sh watts <W|max|0>             # Live-adjust idle energy threshold in Watts/Spark
#   ./pearl-ctl.sh watchdog                    # Show live 4-Spark thermal & self-healing watchdog status
#   ./pearl-ctl.sh network <mainnet|testnet2>  # Switch network and restart cluster
#   ./pearl-ctl.sh status                      # Show live mining & cluster status
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$HOME/dsgb10/service/run"
PCT_FILE="${RUN_DIR}/pearl_idle_pct"
PROFILE_FILE="${RUN_DIR}/pearl_profile"
WD_STATUS="${RUN_DIR}/pearl_watchdog_status.json"

case "${1:-}" in
  profile)
    prof="${2:-}"
    case "${prof}" in
      off)  pct=0;   desc="0% — Inference PoUW only (~45-50W, ~50C, zero idle noise)" ;;
      low)  pct=20;  desc="20% — Whisper-quiet (~97W, ~54C, zero thermal wear)" ;;
      med)  pct=45;  desc="45% — RECOMMENDED sweet spot (~230W, ~62-66C, ~71% max hashrate, offsets power bill)" ;;
      high) pct=100; desc="100% — Max hashrate (~340W, ~70-80C, active thermal watchdog enabled)" ;;
      *)
        echo "Usage: $0 profile <off|low|med|high>" >&2
        echo "  off  : 0%   — Inference PoUW only (~45-50W, ~50C)" >&2
        echo "  low  : 20%  — Whisper-quiet (~97W, ~54C)" >&2
        echo "  med  : 45%  — RECOMMENDED sweet spot (~230W, ~62-66C)" >&2
        echo "  high : 100% — Max throughput (~340W, thermal-guarded)" >&2
        exit 1
        ;;
    esac
    mkdir -p "${RUN_DIR}"
    echo "${prof}" > "${PROFILE_FILE}"
    echo "${pct}" > "${PCT_FILE}"
    echo "Applied Pearl idle profile '${prof}': ${desc}"
    ;;
  pct)
    val="${2:-}"
    if [[ -z "${val}" ]]; then
      echo "Usage: $0 pct <0-100>" >&2
      exit 1
    fi
    mkdir -p "${RUN_DIR}"
    echo "${val}" > "${PCT_FILE}"
    echo "Updated live idle mining power cap -> ${val}% (takes effect within 1s across all 4 Sparks)."
    ;;
  watts)
    val="${2:-}"
    if [[ -z "${val}" ]]; then
      echo "Usage: $0 watts <watts|max|0>" >&2
      exit 1
    fi
    mkdir -p "${RUN_DIR}"
    if [[ "${val}" == "max" || "${val}" == "MAX" ]]; then
      echo "100" > "${PCT_FILE}"
    else
      echo "${val}" > "${PCT_FILE}"
    fi
    echo "Updated live idle energy cap -> ${val}%/W (takes effect within 1s across all 4 Sparks)."
    ;;
  watchdog)
    if [[ -f "${WD_STATUS}" ]]; then
      cat "${WD_STATUS}"
    else
      echo "Watchdog status not found (${WD_STATUS}). Install via: python3 ${ROOT}/scripts/pearl-watchdog.py --install-systemd"
    fi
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
    echo "Usage: $0 {profile <off|low|med|high> | pct <0-100> | watts <W|max|0> | watchdog | network <mainnet|testnet2> | status}" >&2
    exit 1
    ;;
esac
