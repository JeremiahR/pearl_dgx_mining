#!/usr/bin/env bash
# Build the zero-dependency Rust `pearl-watchdog` release binary cleanly offline.
#
# Usage:
#   ./scripts/build-pearl-watchdog.sh              # Build release binary + run unit tests
#   ./scripts/build-pearl-watchdog.sh --install    # Also install to ~/.local/bin/pearl-watchdog
#   ./scripts/build-pearl-watchdog.sh --systemd    # Build, install, and enable pearl-watchdog.service
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="${ROOT}/pearl-watchdog"
BIN_PATH="${CRATE_DIR}/target/release/pearl-watchdog"

if ! command -v cargo >/dev/null 2>&1; then
  echo "error: cargo not found in PATH (install rustup / rust toolchain first)" >&2
  exit 1
fi

echo "==> Running pearl-watchdog unit tests..."
cargo test --manifest-path "${CRATE_DIR}/Cargo.toml"

echo "==> Building release binary (zero external crates, offline)..."
cargo build --release --manifest-path "${CRATE_DIR}/Cargo.toml"

SIZE_BYTES="$(stat -c%s "${BIN_PATH}")"
SIZE_KB="$(( (SIZE_BYTES + 1023) / 1024 ))"
echo "==> Built ${BIN_PATH} (${SIZE_KB} KiB)"

INSTALL=0
SYSTEMD=0
for arg in "$@"; do
  case "${arg}" in
    --install) INSTALL=1 ;;
    --systemd) INSTALL=1; SYSTEMD=1 ;;
    *)
      echo "Unknown option: ${arg}" >&2
      echo "Usage: $0 [--install] [--systemd]" >&2
      exit 2
      ;;
  esac
done

if [[ "${INSTALL}" -eq 1 ]]; then
  mkdir -p "${HOME}/.local/bin"
  install -m 0755 "${BIN_PATH}" "${HOME}/.local/bin/pearl-watchdog"
  echo "==> Installed ${HOME}/.local/bin/pearl-watchdog"
fi

if [[ "${SYSTEMD}" -eq 1 ]]; then
  "${HOME}/.local/bin/pearl-watchdog" --install-systemd
fi
