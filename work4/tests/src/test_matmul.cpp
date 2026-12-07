#include "test_utils.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace {

constexpr float kHalfPrecision = 1e-2f;
constexpr float kFloatPrecision = 1e-5f;

// Параметры: m, k, n — размеры матриц A (m x k) и B (k x n)
using MatMulParams = std::tuple<std::size_t, std::size_t, std::size_t>;

RowMajorMatrixXh random_half(std::size_t rows, std::size_t cols) {
  return Eigen::MatrixXf::Random(
      static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols))
      .cast<Eigen::half>();
}

class WmmaMatMulTest : public ::testing::TestWithParam<MatMulParams> {};

TEST_P(WmmaMatMulTest, MatchesEigenHalf) {
  const auto [m, k, n] = GetParam();
  std::srand(42);

  const RowMajorMatrixXh a = random_half(m, k);
  const RowMajorMatrixXh b = random_half(k, n);
  const RowMajorMatrixXh expected = a * b;

  const Matrix<half> a_gpu = to_device(a);
  const Matrix<half> b_gpu = to_device(b);
  const Matrix<half> c_gpu = a_gpu * b_gpu;

  ASSERT_EQ(c_gpu.nrows(), m);
  ASSERT_EQ(c_gpu.ncols(), n);

  const Eigen::MatrixXf actual = to_host(c_gpu).cast<float>();
  const Eigen::MatrixXf reference = expected.cast<float>();
  EXPECT_TRUE(actual.isApprox(reference, kHalfPrecision))
      << "max |actual - expected| = " << (actual - reference).cwiseAbs().maxCoeff();
}

std::string param_name(const ::testing::TestParamInfo<MatMulParams>& info) {
  const auto [m, k, n] = info.param;
  return "m" + std::to_string(m) + "_k" + std::to_string(k) + "_n" + std::to_string(n);
}

const auto kSizes = ::testing::Values(16, 32, 64, 128, 256, 512);

INSTANTIATE_TEST_SUITE_P(
    AllSizes, WmmaMatMulTest, ::testing::Combine(kSizes, kSizes, kSizes), param_name);

TEST(MatMulStrategyTest, DefaultStrategies) {
  EXPECT_TRUE((std::is_same_v<Matrix<half>::strategy_type, WmmaMatMul>));
  EXPECT_TRUE((std::is_same_v<Matrix<float>::strategy_type, ShmemMatMul>));
}

TEST(MatMulStrategyTest, ShmemFloatMatchesEigen) {
  std::srand(7);
  const Eigen::MatrixXf a = Eigen::MatrixXf::Random(129, 64);
  const Eigen::MatrixXf b = Eigen::MatrixXf::Random(64, 127);
  const Eigen::MatrixXf expected = a * b;

  const Eigen::MatrixXf actual = to_host(to_device(a) * to_device(b));
  EXPECT_TRUE(actual.isApprox(expected, kFloatPrecision));
}

TEST(MatMulErrors, ThrowsOnIncompatibleSizes) {
  const Matrix<half> a(16, 32);
  const Matrix<half> b(16, 16);
  EXPECT_THROW(a * b, std::invalid_argument);
}

TEST(MatMulErrors, WmmaThrowsOnSizesNotMultipleOf16) {
  const Matrix<half> a(16, 24);
  const Matrix<half> b(24, 16);
  EXPECT_THROW(a * b, std::invalid_argument);

  const Matrix<half> c(17, 16);
  const Matrix<half> d(16, 16);
  EXPECT_THROW(c * d, std::invalid_argument);

  const Matrix<half> e(16, 16);
  const Matrix<half> f(16, 20);
  EXPECT_THROW(e * f, std::invalid_argument);
}

}  // namespace
