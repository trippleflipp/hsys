#include "vector.h"

#include <gtest/gtest.h>

#include <type_traits>
#include <utility>
#include <vector>

namespace {

TEST(VectorViewTest, IsTriviallyCopyable) {
  EXPECT_TRUE(std::is_trivially_copyable_v<VectorView<float>>);
  EXPECT_TRUE(std::is_trivially_copyable_v<VectorView<double>>);
}

TEST(VectorViewTest, Indexing) {
  std::vector<float> values{1, 2, 3, 4};
  VectorView<float> view(values.data(), values.size());

  EXPECT_EQ(view.size(), 4u);
  EXPECT_EQ(view[0], 1.0f);
  EXPECT_EQ(view(3), 4.0f);

  view[1] = 20.0f;
  EXPECT_EQ(values[1], 20.0f);
}

TEST(DataTest, CopyFromHostAndBack) {
  const std::vector<float> src{1, 2, 3, 4};
  Data<float> data(src.size());
  data.copy_from_host(src.data());

  std::vector<float> dst(src.size());
  data.copy_to_host(dst.data());
  EXPECT_EQ(dst, src);
}

TEST(DataTest, CopyConstructorIsDeep) {
  const std::vector<float> src{1, 2, 3, 4};
  Data<float> original(src.size());
  original.copy_from_host(src.data());

  Data<float> copy(original);
  EXPECT_NE(copy.data(), original.data());

  std::vector<float> dst(src.size());
  copy.copy_to_host(dst.data());
  EXPECT_EQ(dst, src);
}

TEST(DataTest, MoveTransfersOwnership) {
  Data<float> original(8);
  float* const ptr = original.data();

  Data<float> moved(std::move(original));
  EXPECT_EQ(moved.data(), ptr);
  EXPECT_EQ(original.data(), nullptr);
  EXPECT_EQ(original.size(), 0u);
}

TEST(VectorTest, CopySharesDataButHasOwnView) {
  Vector<float> a(10);
  Vector<float> b = a;

  EXPECT_EQ(&b.data(), &a.data());
  EXPECT_NE(&b.view(), &a.view());
  EXPECT_EQ(b.size(), 10u);
}

}  // namespace
