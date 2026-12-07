#pragma once

#include "matrix_view.h"

#include <cuda_fp16.h>

#include <concepts>

// Стратегия умножения: вычисляет c = a * b для представлений согласованных размеров
template <class StrategyT, class AtomT>
concept MatMulStrategy = requires(
    const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c) {
  { StrategyT::multiply(a, b, c) } -> std::same_as<void>;
};

// Блочный алгоритм на разделяемой памяти (работа 3)
struct ShmemMatMul {
  static constexpr unsigned tile_size = 16;

  template <class AtomT>
  static void multiply(
      const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c);
};

// Умножение на тензорных ядрах (CUDA WMMA): A и B в half, накопление во float.
// Блок из warps_x * warps_y варпов, каждый варп вычисляет плитку C размером 16 x 16.
// Размеры матриц должны быть кратны 16
struct WmmaMatMul {
  static constexpr int fragment_size = 16;
  static constexpr unsigned warps_x = 4;
  static constexpr unsigned warps_y = 2;

  static void multiply(
      const MatrixView<half>& a, const MatrixView<half>& b, MatrixView<half>& c);
};

// Стратегия по умолчанию: тензорные ядра для half, разделяемая память для остальных типов
template <class AtomT>
struct default_matmul_strategy {
  using type = ShmemMatMul;
};

template <>
struct default_matmul_strategy<half> {
  using type = WmmaMatMul;
};

template <class AtomT>
using default_matmul_strategy_t = typename default_matmul_strategy<AtomT>::type;
