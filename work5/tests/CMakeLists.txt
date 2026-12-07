add_executable(test_vecred
  src/test_vecred.cpp
  src/test_vector.cpp
)
target_link_libraries(test_vecred PRIVATE vecred_core Eigen3::Eigen GTest::gtest_main)
add_test(NAME test_vecred COMMAND test_vecred)
