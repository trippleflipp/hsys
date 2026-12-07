#pragma once

#include "data.h"
#include "vector_view.h"

#include <cstddef>
#include <memory>

// Фасад: данные (общие, через shared_ptr) + собственное представление
template <typename AtomT>
class Vector {
 public:
  explicit Vector(std::size_t size)
      : data_(std::make_shared<Data<AtomT>>(size))
      , view_(data_->data(), size) {}

  std::size_t size() const {
    return view_.size();
  }

  Data<AtomT>& data() {
    return *data_;
  }

  const Data<AtomT>& data() const {
    return *data_;
  }

  VectorView<AtomT>& view() {
    return view_;
  }

  const VectorView<AtomT>& view() const {
    return view_;
  }

 private:
  std::shared_ptr<Data<AtomT>> data_;
  VectorView<AtomT> view_;
};
