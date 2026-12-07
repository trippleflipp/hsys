#include "test_utils.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace {

constexpr float kPrecision = 1e-5f;

// Параметры: m, k, n — размеры матриц A (m x k) и B (k x n)
using MatMulParams = std::tuple<std::size_t, std::size_t, std::size_t>;

template <class StrategyT>
void expect_matches_eigen(const MatMulParams& params) {
  const auto [m, k, n] = params;
  std::srand(42);

  const Eigen::MatrixXf a = Eigen::MatrixXf::Random(
      static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));
  const Eigen::MatrixXf b = Eigen::MatrixXf::Random(
      static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
  const Eigen::MatrixXf expected = a * b;

  const auto a_gpu = to_device<StrategyT>(a);
  const auto b_gpu = to_device<StrategyT>(b);
  const auto c_gpu = a_gpu * b_gpu;

  ASSERT_EQ(c_gpu.nrows(), m);
  ASSERT_EQ(c_gpu.ncols(), n);

  const Eigen::MatrixXf actual = to_host(c_gpu);
  EXPECT_TRUE(actual.isApprox(expected, kPrecision))
      << "max |actual - expected| = " << (actual - expected).cwiseAbs().maxCoeff();
}

std::string param_name(const ::testing::TestParamInfo<MatMulParams>& info) {
  const auto [m, k, n] = info.param;
  return "m" + std::to_string(m) + "_k" + std::to_string(k) + "_n" + std::to_string(n);
}

const auto kSizes = ::testing::Values(1, 2, 3, 127, 128, 129, 512);

class ShmemMatMulTest : public ::testing::TestWithParam<MatMulParams> {};

TEST_P(ShmemMatMulTest, MatchesEigen) {
  expect_matches_eigen<ShmemMatMul>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    AllSizes, ShmemMatMulTest, ::testing::Combine(kSizes, kSizes, kSizes), param_name);

class NaiveMatMulTest : public ::testing::TestWithParam<MatMulParams> {};

TEST_P(NaiveMatMulTest, MatchesEigen) {
  expect_matches_eigen<NaiveMatMul>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(
    AllSizes, NaiveMatMulTest, ::testing::Combine(kSizes, kSizes, kSizes), param_name);

TEST(MatMulStrategyTest, DefaultStrategyIsShmem) {
  EXPECT_TRUE((std::is_same_v<Matrix<float>::strategy_type, ShmemMatMul>));
}

TEST(MatMulStrategyTest, StrategiesGiveSameResult) {
  std::srand(7);
  const Eigen::MatrixXf a = Eigen::MatrixXf::Random(70, 45);
  const Eigen::MatrixXf b = Eigen::MatrixXf::Random(45, 33);

  const Eigen::MatrixXf shmem
      = to_host(to_device<ShmemMatMul>(a) * to_device<ShmemMatMul>(b));
  const Eigen::MatrixXf naive
      = to_host(to_device<NaiveMatMul>(a) * to_device<NaiveMatMul>(b));
  EXPECT_TRUE(shmem.isApprox(naive, kPrecision));
}

TEST(MatMulErrors, ThrowsOnIncompatibleSizes) {
  const Matrix<float> a(2, 3);
  const Matrix<float> b(4, 5);
  EXPECT_THROW(a * b, std::invalid_argument);
}

TEST(MatMulErrors, MatmulThrowsOnWrongResultSize) {
  const Matrix<float> a(2, 3);
  const Matrix<float> b(3, 4);
  Matrix<float> c(2, 5);
  EXPECT_THROW(matmul(a, b, c), std::invalid_argument);
}

}  // namespace
