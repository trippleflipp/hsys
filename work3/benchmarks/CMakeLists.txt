add_executable(bench_matmul_shmem
  src/bench_matmul.cpp
)
target_include_directories(bench_matmul_shmem PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bench_matmul_shmem PRIVATE matmul_shmem_core benchmark::benchmark_main)
