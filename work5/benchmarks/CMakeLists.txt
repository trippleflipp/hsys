add_executable(bench_vecred
  src/bench_vecred.cpp
)
target_include_directories(bench_vecred PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(bench_vecred PRIVATE vecred_core benchmark::benchmark_main)
