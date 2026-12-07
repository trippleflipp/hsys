#include "vecred.h"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kTolerance = 1e-4;

template <class AtomT>
Vector<AtomT> to_device(const Eigen::Matrix<AtomT, Eigen::Dynamic, 1>& host) {
  Vector<AtomT> device(static_cast<std::size_t>(host.size()));
  device.data().copy_from_host(host.data());
  return device;
}

template <class StrategyT>
void expect_matches_eigen(std::size_t n) {
  std::srand(42);
  const Eigen::VectorXf host = Eigen::VectorXf::Random(static_cast<Eigen::Index>(n));
  const Vector<float> device = to_device(host);
  EXPECT_NEAR(sum<StrategyT>(device), host.sum(), kTolerance);
}

std::string size_name(const ::testing::TestParamInfo<std::size_t>& info) {
  return "n" + std::to_string(info.param);
}

const auto kSizes = ::testing::Values(1, 2, 3, 127, 129, 512, 541, 1037);

class VecRedNoBroadcastTest : public ::testing::TestWithParam<std::size_t> {};

TEST_P(VecRedNoBroadcastTest, MatchesEigen) {
  expect_matches_eigen<VecRedNoBroadcast>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(AllSizes, VecRedNoBroadcastTest, kSizes, size_name);

class VecRedBroadcastTest : public ::testing::TestWithParam<std::size_t> {};

TEST_P(VecRedBroadcastTest, MatchesEigen) {
  expect_matches_eigen<VecRedBroadcast>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(AllSizes, VecRedBroadcastTest, kSizes, size_name);

// Вектор больше, чем max_blocks * block_size: каждая нить суммирует несколько элементов
TEST(VecRedLarge, GridStrideLoop) {
  const std::size_t n = 300007;
  const Eigen::VectorXf host = Eigen::VectorXf::Ones(static_cast<Eigen::Index>(n));
  const Vector<float> device = to_device(host);
  EXPECT_EQ(sum<VecRedNoBroadcast>(device), static_cast<float>(n));
  EXPECT_EQ(sum<VecRedBroadcast>(device), static_cast<float>(n));
}

TEST(VecRedEdgeCases, EmptyVector) {
  const Vector<float> empty(0);
  EXPECT_EQ(sum<VecRedNoBroadcast>(empty), 0.0f);
  EXPECT_EQ(sum<VecRedBroadcast>(empty), 0.0f);
}

TEST(VecRedEdgeCases, Double) {
  std::srand(1);
  const Eigen::VectorXd host = Eigen::VectorXd::Random(1037);
  const Vector<double> device = to_device(host);
  EXPECT_NEAR(sum<VecRedNoBroadcast>(device), host.sum(), 1e-10);
  EXPECT_NEAR(sum<VecRedBroadcast>(device), host.sum(), 1e-10);
}

TEST(VecRedEdgeCases, ThrowsOnWrongPartialSize) {
  Vector<float> in(1000);
  Vector<float> partial(VecRedConfig::partial_size(in.size()) + 1);
  Vector<float> result(1);
  EXPECT_THROW(VecRedNoBroadcast::reduce(in.view(), partial.view(), result.view()),
      std::invalid_argument);
  EXPECT_THROW(VecRedBroadcast::reduce(in.view(), partial.view(), result.view()),
      std::invalid_argument);
}

TEST(VecRedConfigTest, PartialSize) {
  EXPECT_EQ(VecRedConfig::partial_size(0), 1u);
  EXPECT_EQ(VecRedConfig::partial_size(1), 1u);
  EXPECT_EQ(VecRedConfig::partial_size(256), 1u);
  EXPECT_EQ(VecRedConfig::partial_size(257), 2u);
  EXPECT_EQ(VecRedConfig::partial_size(std::size_t{1} << 31), VecRedConfig::max_blocks);
}

TEST(FillTest, FillsAllElements) {
  Vector<float> v(1000);
  fill(v.view(), 2.5f);
  std::vector<float> host(v.size());
  v.data().copy_to_host(host.data());
  for (float value : host) ASSERT_EQ(value, 2.5f);
}

}  // namespace
