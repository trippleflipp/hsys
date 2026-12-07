add_executable(bench_matmul_wmma
  src/bench_matmul.cpp
)
target_include_directories(bench_matmul_wmma PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bench_matmul_wmma PRIVATE matmul_wmma_core benchmark::benchmark_main)
