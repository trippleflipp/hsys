add_executable(test_matmul_shmem
  src/test_matmul.cpp
  src/test_matrix.cpp
)
target_include_directories(test_matmul_shmem PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test_matmul_shmem PRIVATE matmul_shmem_core Eigen3::Eigen GTest::gtest_main)
add_test(NAME test_matmul_shmem COMMAND test_matmul_shmem)
