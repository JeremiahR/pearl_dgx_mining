#!/usr/bin/env bash
# Build all independent GB10 (sm_121a) experimental optimization tracks into experiments/build/.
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
echo "[1/7] Building Track 1A: PearlQuant E8 + RHT + QJL KV & Indexer (bench_kv_e8)..."
"${NVCC}" ${ARCH} "${ROOT}/kv_e8/bench_kv_e8.cu" -o "${OUT}/bench_kv_e8" &
P1=$!

echo "[2/7] Building Track 1B: PearlQuant v0.4.1 E8 Cold Session Store & 256K-1M Indexer (bench_e8_session_and_indexer)..."
"${NVCC}" ${ARCH} "${ROOT}/kv_e8/bench_e8_session_and_indexer.cu" -o "${OUT}/bench_e8_session_and_indexer" &
P1B=$!

echo "[3/7] Building Track 2A: Blackwell sm_121a TMA 2D vs cp.async GEMM (bench_tma_sm121)..."
"${NVCC}" ${ARCH} -I"${CUDA_HOME}/include" "${ROOT}/tma_sm121/bench_tma_sm121.cu" -lcuda -o "${OUT}/bench_tma_sm121" &
P2=$!

echo "[4/7] Building Track 2B: ds41f Prefill FP8 Hybrid 2D(A)+4D-L1(B) TMA (bench_prefill_fp8_tma)..."
"${NVCC}" ${ARCH} "${ROOT}/tma_sm121/bench_prefill_fp8_tma.cu" -ldl -o "${OUT}/bench_prefill_fp8_tma" &
P2B=$!

echo "[5/7] Building Track 3A: IBGDA / ConnectX-7 UAR Probe & Proxy Floor (bench_ibgda)..."
"${NVCC}" ${ARCH} "${ROOT}/c1_tree_ibgda/bench_ibgda.cu" -libverbs -lmlx5 -lpthread -o "${OUT}/bench_ibgda" &
P3=$!

echo "[6/7] Building Track 3B: Tree Speculative Verify & SAM Drafter (bench_spec_tree)..."
"${NVCC}" ${ARCH} "${ROOT}/c1_tree_ibgda/bench_spec_tree.cu" -o "${OUT}/bench_spec_tree" &
P4=$!

echo "[7/7] Building Track 4: Native Blackwell mxf4/mxf8f6f4 gemv_fp4 Benchmark (bench_gemv_fp4_mxf4)..."
"${NVCC}" ${ARCH} "${ROOT}/mxf4_gemv/bench_gemv_fp4_mxf4.cu" -o "${OUT}/bench_gemv_fp4_mxf4" &
P5=$!

wait "$P1" "$P1B" "$P2" "$P2B" "$P3" "$P4" "$P5"
echo ""
echo "All 7 experimental tracks compiled cleanly:"
ls -lh "${OUT}/bench_kv_e8" "${OUT}/bench_e8_session_and_indexer" "${OUT}/bench_tma_sm121" "${OUT}/bench_prefill_fp8_tma" "${OUT}/bench_ibgda" "${OUT}/bench_spec_tree" "${OUT}/bench_gemv_fp4_mxf4"
