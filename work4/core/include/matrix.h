#pragma once

#include "data.h"
#include "matmul_strategy.h"
#include "matrix_view.h"

#include <cstddef>
#include <memory>
#include <stdexcept>

// Фасад: данные (общие, через shared_ptr) + собственное представление.
// Алгоритм умножения задаётся стратегией StrategyT
template <class AtomT, class StrategyT = default_matmul_strategy_t<AtomT>>
  requires MatMulStrategy<StrategyT, AtomT>
class Matrix {
 public:
  using strategy_type = StrategyT;

  Matrix(std::size_t nrows, std::size_t ncols)
      : data_(std::make_shared<Data<AtomT>>(nrows * ncols))
      , view_(data_->data(), nrows, ncols) {}

  std::size_t size() const {
    return view_.size();
  }

  std::size_t nrows() const {
    return view_.nrows();
  }

  std::size_t ncols() const {
    return view_.ncols();
  }

  Data<AtomT>& data() {
    return *data_;
  }

  const Data<AtomT>& data() const {
    return *data_;
  }

  MatrixView<AtomT>& view() {
    return view_;
  }

  const MatrixView<AtomT>& view() const {
    return view_;
  }

 private:
  std::shared_ptr<Data<AtomT>> data_;
  MatrixView<AtomT> view_;
};

// Вычисление c = a * b в заранее выделенную матрицу c выбранной стратегией.
// Запуск кёрнела асинхронный: результата дожидается копирование на хост или CUDA Events
template <class AtomT, class StrategyT>
void matmul(const Matrix<AtomT, StrategyT>& a,
    const Matrix<AtomT, StrategyT>& b,
    Matrix<AtomT, StrategyT>& c) {
  if (a.ncols() != b.nrows() || c.nrows() != a.nrows() || c.ncols() != b.ncols()) {
    throw std::invalid_argument("matmul: incompatible matrix sizes");
  }
  if (c.size() == 0) return;
  StrategyT::multiply(a.view(), b.view(), c.view());
}

// Произведение матриц: выделяет матрицу результата и вызывает matmul
template <class AtomT, class StrategyT>
Matrix<AtomT, StrategyT> operator*(
    const Matrix<AtomT, StrategyT>& a, const Matrix<AtomT, StrategyT>& b) {
  if (a.ncols() != b.nrows()) {
    throw std::invalid_argument("operator*: incompatible matrix sizes");
  }
  Matrix<AtomT, StrategyT> c(a.nrows(), b.ncols());
  matmul(a, b, c);
  return c;
}
