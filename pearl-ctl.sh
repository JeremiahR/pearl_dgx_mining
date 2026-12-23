#!/usr/bin/env bash
# Live control utility for Pearl mining on the running 4x DGX Spark cluster (no restart needed!).
#
# Usage:
#   ./pearl-ctl.sh profile <off|low|med|high>  # Turnkey thermal-aware idle preset (med = Recommended)
#   ./pearl-ctl.sh pct <0-100>                 # Live-adjust exact idle power % (e.g. 0, 20, 45, 100)
#   ./pearl-ctl.sh watts <W|max|0>             # Live-adjust idle energy threshold in Watts/Spark
#   ./pearl-ctl.sh infer <on|off>              # Live-toggle FP8 inference PoUW across all 4 Sparks (zero restart)
#   ./pearl-ctl.sh watchdog                    # Show live 4-Spark thermal & self-healing watchdog status
#   ./pearl-ctl.sh network <mainnet|testnet2>  # Switch network and restart cluster
#   ./pearl-ctl.sh status                      # Show live mining & cluster status
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$HOME/dsgb10/service/run"
PCT_FILE="${RUN_DIR}/pearl_idle_pct"
PROFILE_FILE="${RUN_DIR}/pearl_profile"
INFER_MINE_FILE="${RUN_DIR}/pearl_infer_mine"
WD_STATUS="${RUN_DIR}/pearl_watchdog_status.json"
CLUSTER_HOSTS="${PEARL_CLUSTER_HOSTS:-spark-1 spark-2 spark-3 spark-4}"

case "${1:-}" in
  profile)
    prof="${2:-}"
    case "${prof}" in
      off)  pct=0;  desc="Off — Idle disabled (testnet2 inference PoUW still runs if PEARL_INFER_MINE=1)" ;;
      low)  pct=20; desc="Low (<=62°C) — Quiet (watchdog auto-tunes power %)" ;;
      med)  pct=45; desc="Med (<=70°C) — RECOMMENDED balanced target (watchdog auto-tunes power %)" ;;
      high) pct=75; desc="High (<=78°C) — Max thermal-guarded hashrate (requires pearl-watchdog; unthrottled 75W hits ~82-83°C)" ;;
      *)
        echo "Usage: $0 profile <off|low|med|high>" >&2
        echo "  off  : Idle off   — Idle disabled (testnet2 inference PoUW still runs if PEARL_INFER_MINE=1)" >&2
        echo "  low  : <= 62°C    — Quiet (auto-tunes power % with watchdog)" >&2
        echo "  med  : <= 70°C    — RECOMMENDED balanced target (auto-tunes power % with watchdog)" >&2
        echo "  high : <= 78°C    — Max thermal-guarded hashrate (requires watchdog)" >&2
        exit 1
        ;;
    esac
    mkdir -p "${RUN_DIR}"
    echo "${pct}" > "${PCT_FILE}"
    echo "${prof}" > "${PROFILE_FILE}"
    echo "Applied Pearl thermal profile '${prof}': ${desc}"
    if [[ "${prof}" != "off" ]] && ! systemctl --user is-active --quiet pearl-watchdog.service 2>/dev/null; then
      echo "WARNING: pearl-watchdog.service is not active — GPU will sit at static ${pct}% without closed-loop °C throttling." >&2
    fi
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
    echo "Updated live idle energy cap -> ${val}% (equals W when PEARL_MAX_POWER_W=100; takes effect within 1s across all 4 Sparks)."
    ;;
  infer)
    mode="${2:-}"
    case "${mode,,}" in
      on|1|true)   val=1; label="ON" ;;
      off|0|false) val=0; label="OFF" ;;
      *)
        echo "Usage: $0 infer <on|off>" >&2
        exit 1
        ;;
    esac
    mkdir -p "${RUN_DIR}"
    printf '%s\n' "${val}" > "${INFER_MINE_FILE}.tmp"
    mv -f "${INFER_MINE_FILE}.tmp" "${INFER_MINE_FILE}"
    if [[ -f "${ROOT}/scripts/pearl.conf" ]]; then
      if grep -q '^PEARL_INFER_MINE=' "${ROOT}/scripts/pearl.conf"; then
        sed -i "s/^PEARL_INFER_MINE=.*/PEARL_INFER_MINE=${val}/" "${ROOT}/scripts/pearl.conf"
      else
        printf '\nPEARL_INFER_MINE=%s\n' "${val}" >> "${ROOT}/scripts/pearl.conf"
      fi
    fi
    local_host="$(hostname -s 2>/dev/null || hostname)"
    pids=()
    for h in ${CLUSTER_HOSTS}; do
      if [[ "${h}" != "${local_host}" ]]; then
        ssh -o ConnectTimeout=2 -o BatchMode=yes "${h}" \
          "mkdir -p ~/dsgb10/service/run && printf '%s\n' '${val}' > ~/dsgb10/service/run/pearl_infer_mine.tmp && mv -f ~/dsgb10/service/run/pearl_infer_mine.tmp ~/dsgb10/service/run/pearl_infer_mine" \
          >/dev/null 2>&1 &
        pids+=("$!")
      fi
    done
    failed=0
    for pid in "${pids[@]}"; do
      wait "${pid}" || ((failed+=1))
    done
    if [[ "${failed}" -gt 0 ]]; then
      echo "Updated Inference Mining -> ${label} locally (${failed} peer Spark(s) unreachable; will apply on reachable Sparks within 1s)."
    else
      echo "Updated Inference Mining -> ${label} across all Sparks (zero-restart prefill + CUDA-graph-safe decode PoUW toggle; takes effect within 1s)."
    fi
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
    echo "Usage: $0 {profile <off|low|med|high> | pct <0-100> | watts <W|max|0> | infer <on|off> | watchdog | network <mainnet|testnet2> | status}" >&2
    exit 1
    ;;
esac
