add_library(matmul_shmem_core STATIC
  src/matmul_naive.cu
  src/matmul_shmem.cu
)
target_include_directories(matmul_shmem_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(matmul_shmem_core PUBLIC CUDA::cudart)
cuda_setup_targets(TARGETS matmul_shmem_core CUDA_MIN_ARCH 75)
