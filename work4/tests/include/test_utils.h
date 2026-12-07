#pragma once

#include "matrix.h"

#include <Eigen/Dense>
#include <cuda_fp16.h>

#include <cstddef>

using RowMajorMatrixXf
    = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMajorMatrixXh
    = Eigen::Matrix<Eigen::half, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Eigen::half и half из CUDA — 16-битные числа IEEE 754 с одинаковым представлением
static_assert(sizeof(Eigen::half) == sizeof(half));

// Матрицы RowMajorMatrixXh хранятся построчно, как и Matrix, поэтому копируются напрямую
inline Matrix<half> to_device(const RowMajorMatrixXh& host) {
  Matrix<half> device(
      static_cast<std::size_t>(host.rows()), static_cast<std::size_t>(host.cols()));
  device.data().copy_from_host(reinterpret_cast<const half*>(host.data()));
  return device;
}

inline RowMajorMatrixXh to_host(const Matrix<half>& device) {
  RowMajorMatrixXh host(static_cast<Eigen::Index>(device.nrows()),
      static_cast<Eigen::Index>(device.ncols()));
  device.data().copy_to_host(reinterpret_cast<half*>(host.data()));
  return host;
}

// Для float: Eigen по умолчанию хранит матрицы по столбцам, Matrix — по строкам
inline Matrix<float> to_device(const Eigen::MatrixXf& host) {
  const RowMajorMatrixXf row_major = host;
  Matrix<float> device(
      static_cast<std::size_t>(host.rows()), static_cast<std::size_t>(host.cols()));
  device.data().copy_from_host(row_major.data());
  return device;
}

inline Eigen::MatrixXf to_host(const Matrix<float>& device) {
  RowMajorMatrixXf row_major(static_cast<Eigen::Index>(device.nrows()),
      static_cast<Eigen::Index>(device.ncols()));
  device.data().copy_to_host(row_major.data());
  return row_major;
}
