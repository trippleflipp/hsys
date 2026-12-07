add_executable(test_matmul_wmma
  src/test_matmul.cpp
  src/test_matrix.cpp
)
target_include_directories(test_matmul_wmma PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_matmul_wmma PRIVATE matmul_wmma_core Eigen3::Eigen GTest::gtest_main)
add_test(NAME test_matmul_wmma COMMAND test_matmul_wmma)
