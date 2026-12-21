#!/usr/bin/env bash
# Switchless 4-box ConnectX-7 ring launcher with Pearl V4 FP8 mining.
set -euo pipefail
export FABRIC_MODE=ring
exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/start.sh" "${@:-restart}"
