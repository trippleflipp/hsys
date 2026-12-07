add_library(matmul_wmma_core STATIC
  src/matmul_shmem.cu
  src/matmul_wmma.cu
)
target_include_directories(matmul_wmma_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(matmul_wmma_core PUBLIC CUDA::cudart)
cuda_setup_targets(TARGETS matmul_wmma_core CUDA_MIN_ARCH 75)
