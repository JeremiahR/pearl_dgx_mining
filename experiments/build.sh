#!/usr/bin/env bash
# Build all 3 independent GB10 (sm_121a) experimental optimization tracks into experiments/build/.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT="${ROOT}/build"
mkdir -p "${OUT}"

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
NVCC="${CUDA_HOME}/bin/nvcc"
ARCH="-gencode arch=compute_121a,code=sm_121a -O3 -std=c++20 --expt-relaxed-constexpr"

echo "Using nvcc: ${NVCC}"
echo "[1/5] Building Track 1A: PearlQuant E8 + RHT + QJL KV & Indexer (bench_kv_e8)..."
"${NVCC}" ${ARCH} "${ROOT}/kv_e8/bench_kv_e8.cu" -o "${OUT}/bench_kv_e8" &
P1=$!

echo "[2/5] Building Track 1B: PearlQuant v0.4.1 E8 Cold Session Store & 256K-1M Indexer (bench_e8_session_and_indexer)..."
"${NVCC}" ${ARCH} "${ROOT}/kv_e8/bench_e8_session_and_indexer.cu" -o "${OUT}/bench_e8_session_and_indexer" &
P1B=$!

echo "[3/5] Building Track 2: Blackwell sm_121a TMA 2D vs cp.async GEMM (bench_tma_sm121)..."
"${NVCC}" ${ARCH} -I"${CUDA_HOME}/include" "${ROOT}/tma_sm121/bench_tma_sm121.cu" -lcuda -o "${OUT}/bench_tma_sm121" &
P2=$!

echo "[4/5] Building Track 3A: IBGDA / ConnectX-7 UAR Probe & Proxy Floor (bench_ibgda)..."
"${NVCC}" ${ARCH} "${ROOT}/c1_tree_ibgda/bench_ibgda.cu" -libverbs -lmlx5 -lpthread -o "${OUT}/bench_ibgda" &
P3=$!

echo "[5/5] Building Track 3B: Tree Speculative Verify & SAM Drafter (bench_spec_tree)..."
"${NVCC}" ${ARCH} "${ROOT}/c1_tree_ibgda/bench_spec_tree.cu" -o "${OUT}/bench_spec_tree" &
P4=$!

wait "$P1" "$P1B" "$P2" "$P3" "$P4"
echo ""
echo "All experimental tracks compiled cleanly:"
ls -lh "${OUT}/bench_kv_e8" "${OUT}/bench_e8_session_and_indexer" "${OUT}/bench_tma_sm121" "${OUT}/bench_ibgda" "${OUT}/bench_spec_tree"
