# Pearl V4 FP8 SM121 (GB10) CUDA Mining Library
include(CheckCXXCompilerFlag)
find_package(CUDAToolkit REQUIRED)
set(PEARL_BRIDGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../pearl-proof-bridge/target/release")
find_library(PEARL_PROOF_LIB NAMES libpearl_proof.a pearl_proof PATHS "${PEARL_BRIDGE_DIR}" REQUIRED)

option(PEARL_PTXAS_VERBOSE "Emit ptxas register/spill/SMEM diagnostics during build" OFF)
option(PEARL_BLAKE3_PRMT_ROTR "Use sm_121a PRMT byte-permute for BLAKE3 16/8-bit rotates" OFF)

add_library(pearl_miner STATIC
  src/pearl_ops.cu
  src/pearl_gemm_sm121.cu
  src/pearl_v3_sm121.cu
  src/pearl_runtime.cpp
)
target_include_directories(pearl_miner PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(pearl_miner PUBLIC "${PEARL_PROOF_LIB}" CUDA::cudart_static dl pthread m)
set_target_properties(pearl_miner PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# Pearl-scoped Release optimizations (independent of parent add_subdirectory ordering):
# - Host C++ (Grace/GB10 ARMv9.2): -O3 + -mcpu=native (or -march=native on x86_64) enables
#   inline LSE atomics (eliminating 25 outline __aarch64_* libatomic calls in pearl_runtime.cpp)
#   and GB10 Cortex-X925/A725 instruction scheduling.
# - Device CUDA (sm_121a): -O3 --extra-device-vectorization.
#   NOTE: Never pass --use_fast_math (NoisyQuant requires bit-exact IEEE-754 __fmul_rn/__frcp_rn/rintf/sqrtf)
#   and never pass --default-stream per-thread on a static library linked into legacy-stream dsgb10_rank.
set(_pearl_host_arch_flag "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  check_cxx_compiler_flag("-mcpu=native" PEARL_HAS_MCPU_NATIVE)
  if(PEARL_HAS_MCPU_NATIVE)
    set(_pearl_host_arch_flag "-mcpu=native")
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  check_cxx_compiler_flag("-march=native" PEARL_HAS_MARCH_NATIVE)
  if(PEARL_HAS_MARCH_NATIVE)
    set(_pearl_host_arch_flag "-march=native")
  endif()
endif()

target_compile_options(pearl_miner PRIVATE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${_pearl_host_arch_flag}>>:${_pearl_host_arch_flag}>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${_pearl_host_arch_flag}>>:-Xcompiler=${_pearl_host_arch_flag}>
)

if(PEARL_PTXAS_VERBOSE)
  target_compile_options(pearl_miner PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v,-warn-spills>
  )
endif()

if(PEARL_BLAKE3_PRMT_ROTR)
  target_compile_definitions(pearl_miner PRIVATE PEARL_BLAKE3_PRMT_ROTR=1)
endif()

add_executable(pearl-fp8-miner src/pearl_miner_cli.cpp)
target_link_libraries(pearl-fp8-miner PRIVATE pearl_miner)

add_executable(test_pearl_v3_e2e tests/test_pearl_v3_e2e.cu)
target_link_libraries(test_pearl_v3_e2e PRIVATE pearl_miner)

add_executable(test_pearl_v4_e2e tests/test_pearl_v4_e2e.cu)
target_link_libraries(test_pearl_v4_e2e PRIVATE pearl_miner)

add_executable(bench_infer_breakdown tests/bench_infer_breakdown.cu)
target_link_libraries(bench_infer_breakdown PRIVATE pearl_miner)
