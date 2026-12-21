#!/usr/bin/env bash
set -euo pipefail
MIA_REPO="${MIA_REPO:-$HOME/code/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks}"
exec "${MIA_REPO}/stop.sh" "$@"
