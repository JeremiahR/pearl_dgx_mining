#!/usr/bin/env bash
# Apply the Pearl V3/V4 Mining Dashboard patch onto an upstream MiaAI-Lab/sparkDash checkout.
#
# Usage:
#   ./patches/sparkdash-pearl/apply.sh /path/to/sparkDash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <path-to-sparkDash-repo>" >&2
  exit 1
fi

PATCH_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET="$(cd -- "$1" && pwd)"

if [[ ! -f "${TARGET}/package.json" || ! -d "${TARGET}/server" || ! -d "${TARGET}/src" ]]; then
  echo "ERROR: ${TARGET} does not look like a sparkDash repository." >&2
  exit 1
fi

echo "=== Applying Pearl Mining Dashboard patch to ${TARGET} ==="
cp -r "${PATCH_DIR}/files/server/." "${TARGET}/server/"
cp -r "${PATCH_DIR}/files/src/." "${TARGET}/src/"

if git -C "${TARGET}" apply --check "${PATCH_DIR}/sparkdash-pearl.patch" 2>/dev/null; then
  git -C "${TARGET}" apply "${PATCH_DIR}/sparkdash-pearl.patch"
  echo "  [ok] Applied sparkdash-pearl.patch cleanly!"
else
  echo "  [info] Patch already applied or target diverged — trying 3-way apply..."
  git -C "${TARGET}" apply --3way "${PATCH_DIR}/sparkdash-pearl.patch"
fi

echo ""
echo "Done! Next steps:"
echo "  cd ${TARGET}"
echo "  npm install && npm run build"
echo "  # Features included:"
echo "  #   - Live Pearl Mining tab + Overview card (inference FP8 + idle INT7/FP8 breakout)"
echo "  #   - Live NVML idle power-cap slider (0%..100%) writing ~/dsgb10/service/run/pearl_idle_pct"
echo "  #   - 5m / 60m / 1d / 30d earnings & projections with CoinMarketCap PRL price + kWh net profit"
echo "  #   - Privacy/anonymize mode (press 'p' or click Privacy toggle to mask exact balances/earnings)"
