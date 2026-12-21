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
      off)  pct=0;  desc="Off — Inference PoUW only (idle mining disabled)" ;;
      low)  pct=20; desc="Low (<=62°C) — Cool & whisper-quiet (watchdog auto-tunes power %)" ;;
      med)  pct=45; desc="Med (<=70°C) — RECOMMENDED longevity sweet spot (watchdog auto-tunes power %)" ;;
      high) pct=75; desc="High (<=78°C) — Max safe hashrate (watchdog auto-tunes up to 100%)" ;;
      *)
        echo "Usage: $0 profile <off|low|med|high>" >&2
        echo "  off  : Idle off   — Inference PoUW only" >&2
        echo "  low  : <= 62°C    — Cool & whisper-quiet (auto-tunes power %)" >&2
        echo "  med  : <= 70°C    — RECOMMENDED sweet spot (auto-tunes power %)" >&2
        echo "  high : <= 78°C    — Max safe hashrate (auto-tunes up to 100%)" >&2
        exit 1
        ;;
    esac
    mkdir -p "${RUN_DIR}"
    echo "${pct}" > "${PCT_FILE}"
    echo "${prof}" > "${PROFILE_FILE}"
    echo "Applied Pearl thermal profile '${prof}': ${desc}"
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
