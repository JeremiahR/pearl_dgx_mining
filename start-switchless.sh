#!/usr/bin/env bash
# Switchless 4-box ConnectX-7 ring launcher with Pearl V3 (mainnet idle) / V4 FP8 (testnet2 inference) mining.
set -euo pipefail
export FABRIC_MODE=ring
exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/start.sh" "${@:-restart}"
