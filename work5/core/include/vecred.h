#pragma once

#include "vector.h"
#include "vector_view.h"

#include <concepts>
#include <cstddef>

// Стратегия редукции: сумма элементов in записывается в result[0].
// partial — буфер частичных сумм блоков размером partial_size(in.size())
template <class StrategyT, class AtomT>
concept VecRedStrategy = requires(const VectorView<AtomT>& in,
    VectorView<AtomT>& partial,
    VectorView<AtomT>& result,
    std::size_t n) {
  { StrategyT::reduce(in, partial, result) } -> std::same_as<void>;
  { StrategyT::partial_size(n) } -> std::same_as<std::size_t>;
};

// Общие параметры запуска двухпроходной редукции: первый проход сворачивает вектор
// в частичные суммы блоков, второй (один блок) — частичные суммы в одно число
struct VecRedConfig {
  static constexpr unsigned block_size = 256;
  static constexpr unsigned max_blocks = 1024;

  static std::size_t partial_size(std::size_t n) {
    const std::size_t blocks = (n + block_size - 1) / block_size;
    if (blocks == 0) return 1;
    return blocks < max_blocks ? blocks : max_blocks;
  }
};

// (1) kernel_vecred_nobr: сумма блока — деревом в разделяемой памяти
struct VecRedNoBroadcast : VecRedConfig {
  template <class AtomT>
  static void reduce(
      const VectorView<AtomT>& in, VectorView<AtomT>& partial, VectorView<AtomT>& result);
};

// (2) kernel_vecred_br: сумма внутри варпа — обменом регистров (__shfl_down_sync),
// в разделяемой памяти хранятся только суммы варпов
struct VecRedBroadcast : VecRedConfig {
  template <class AtomT>
  static void reduce(
      const VectorView<AtomT>& in, VectorView<AtomT>& partial, VectorView<AtomT>& result);
};

// Заполнение вектора значением на устройстве (используется в бенчмарках)
template <class AtomT>
void fill(VectorView<AtomT>& v, AtomT value);

// Сумма элементов: выделяет буферы, выполняет редукцию и копирует результат на хост
template <class StrategyT, class AtomT>
  requires VecRedStrategy<StrategyT, AtomT>
AtomT sum(const Vector<AtomT>& v) {
  Vector<AtomT> partial(StrategyT::partial_size(v.size()));
  Vector<AtomT> result(1);
  StrategyT::reduce(v.view(), partial.view(), result.view());
  AtomT host_result{};
  result.data().copy_to_host(&host_result);
  return host_result;
}
