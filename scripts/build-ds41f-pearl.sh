#!/usr/bin/env bash
# Build the complete Pearl V4 FP8 + Mia DeepSeek-V4.1-Flash-1214 engine for 4x DGX Sparks (GB10 sm_121a).
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MIA_SRC="${MIA_SRC:-$HOME/code/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/ds41f-4xgx10-switchless}"
PEARL_SRC="${PEARL_SRC:-$HOME/code/pearl/pearl-fp8}"
DERIVED="${ROOT}/ds41f-engine"

# Auto-detect CUDA 13 nvcc (supports sm_121a)
if [[ -z "${CUDA_HOME:-}" ]]; then
  for cand in \
    "$HOME/code/pearl/pearl/.venv/lib/python3.12/site-packages/nvidia/cu13" \
    "$HOME/code/pearl/pearl-fp8/.venv/lib/python3.12/site-packages/nvidia/cu13" \
    "/usr/local/cuda-13.0" \
    "/usr/local/cuda"; do
    if [[ -x "${cand}/bin/nvcc" ]]; then
      export CUDA_HOME="${cand}"
      break
    fi
  done
fi
if [[ -z "${CUDA_HOME:-}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  echo "ERROR: CUDA 13 nvcc not found. Set CUDA_HOME." >&2
  exit 1
fi
export PATH="$HOME/.cargo/bin:${CUDA_HOME}/bin:${PATH}"

echo "=== [1/4] Symlink third_party/pearl -> ${PEARL_SRC} ==="
mkdir -p "${ROOT}/third_party"
ln -sfn "${PEARL_SRC}" "${ROOT}/third_party/pearl"

echo "=== [2/4] Build Rust libpearl_proof.a (zk-pow V4 + pearl-blake3) ==="
(cd "${ROOT}/pearl-proof-bridge" && cargo build --release)

echo "=== [3/4] Prepare derived ds41f-engine from Mia's kernel ==="
mkdir -p "${DERIVED}"
rsync -a --delete --exclude='engine/build' --exclude='frontend/target' --exclude='.git' \
  "${MIA_SRC}/" "${DERIVED}/"
python3 "${ROOT}/scripts/patch_ds41f.py" "${DERIVED}" "${ROOT}/pearl"
python3 "${ROOT}/scripts/patch_ds41f_e8_spill.py" "${DERIVED}"
if [[ "${APPLY_DS41_FAST_TIER_A:-1}" == "1" && -f "${ROOT}/patches/ds41-fast-tier-a.patch" ]]; then
  echo "  Applying [AI] ds41-fast Tier A zero-repack patch (set APPLY_DS41_FAST_TIER_A=0 for Pure-Pearl on Stock Mia)"
  patch -p1 --forward -d "${DERIVED}" < "${ROOT}/patches/ds41-fast-tier-a.patch"
fi

# Pip nvidia-cu13 wheels omit cuda_profiler_api.h; install a minimal stub if missing
if [[ ! -f "${CUDA_HOME}/include/cuda_profiler_api.h" && ! -f "${DERIVED}/engine/cuda_profiler_api.h" ]]; then
  cat > "${DERIVED}/engine/cuda_profiler_api.h" << 'EOF'
#pragma once
#include <cuda_runtime_api.h>
extern "C" {
cudaError_t cudaProfilerStart(void);
cudaError_t cudaProfilerStop(void);
}
EOF
fi

echo "=== [4/4] Configure & compile dsgb10_rank + pearl-fp8-miner + test_pearl_v4_e2e (sm_121a) ==="
cmake -S "${DERIVED}/engine" -B "${DERIVED}/engine/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
  -DCUDAToolkit_ROOT="${CUDA_HOME}"
cmake --build "${DERIVED}/engine/build" --target dsgb10_rank pearl-fp8-miner test_pearl_v3_e2e test_pearl_v4_e2e -j"$(nproc)"

echo ""
echo "Build complete!"
ls -lh "${DERIVED}/engine/build/server/dsgb10_rank" "${DERIVED}/engine/build/pearl/pearl-fp8-miner"
