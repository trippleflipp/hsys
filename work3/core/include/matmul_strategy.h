#pragma once

#include "matrix_view.h"

#include <concepts>

// Стратегия умножения: вычисляет c = a * b для представлений согласованных размеров
template <class StrategyT, class AtomT>
concept MatMulStrategy = requires(
    const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c) {
  { StrategyT::multiply(a, b, c) } -> std::same_as<void>;
};

// Наивный алгоритм (работа 2): нить читает строку A и столбец B из глобальной памяти
struct NaiveMatMul {
  static constexpr unsigned block_size = 16;

  template <class AtomT>
  static void multiply(
      const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c);
};

// Блочный алгоритм: плитки A и B размером tile_size x tile_size загружаются
// в разделяемую память и используются всеми нитями блока
struct ShmemMatMul {
  static constexpr unsigned tile_size = 16;

  template <class AtomT>
  static void multiply(
      const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c);
};
