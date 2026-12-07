#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

// Представление вектора на устройстве: указатель и размер, без владения памятью
template <typename AtomT>
class VectorView {
 public:
  VectorView(AtomT* data, std::size_t size)
      : data_(data)
      , size_(size) {}

  __host__ __device__ std::size_t size() const {
    return size_;
  }

  __host__ __device__ AtomT& operator[](std::size_t n) {
    return data_[n];
  }

  __host__ __device__ const AtomT& operator[](std::size_t n) const {
    return data_[n];
  }

  __host__ __device__ AtomT& operator()(std::size_t i) {
    return data_[i];
  }

  __host__ __device__ const AtomT& operator()(std::size_t i) const {
    return data_[i];
  }

 private:
  AtomT* data_;
  std::size_t size_;
};

static_assert(std::is_trivially_copyable_v<VectorView<float>>,
    "VectorView must be trivially copyable to be passed to a kernel by value");
