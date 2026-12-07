add_library(vecred_core STATIC
  src/vecred.cu
)
target_include_directories(vecred_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vecred_core PUBLIC CUDA::cudart)
cuda_setup_targets(TARGETS vecred_core CUDA_MIN_ARCH 75)
