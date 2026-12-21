# Pearl V4 FP8 SM121 (GB10) CUDA Mining Library
find_package(CUDAToolkit REQUIRED)
set(PEARL_BRIDGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../pearl-proof-bridge/target/release")
find_library(PEARL_PROOF_LIB NAMES libpearl_proof.a pearl_proof PATHS "${PEARL_BRIDGE_DIR}" REQUIRED)

add_library(pearl_miner STATIC
  src/pearl_ops.cu
  src/pearl_gemm_sm121.cu
  src/pearl_v3_sm121.cu
  src/pearl_runtime.cpp
)
target_include_directories(pearl_miner PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(pearl_miner PUBLIC "${PEARL_PROOF_LIB}" CUDA::cudart_static dl pthread m)
set_target_properties(pearl_miner PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(pearl-fp8-miner src/pearl_miner_cli.cpp)
target_link_libraries(pearl-fp8-miner PRIVATE pearl_miner)

add_executable(test_pearl_v3_e2e tests/test_pearl_v3_e2e.cu)
target_link_libraries(test_pearl_v3_e2e PRIVATE pearl_miner)

add_executable(test_pearl_v4_e2e tests/test_pearl_v4_e2e.cu)
target_link_libraries(test_pearl_v4_e2e PRIVATE pearl_miner)
