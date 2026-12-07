#include "cuda_timer.h"
#include "matrix.h"

#include <benchmark/benchmark.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <random>
#include <vector>

namespace {

template <class AtomT>
std::vector<AtomT> random_values(std::size_t count, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<AtomT> values(count);
  for (auto& value : values) value = static_cast<AtomT>(dist(gen));
  return values;
}

// Выделение памяти и копирование данных выполняются до цикла измерений.
// В цикле замеряется только вычисление matmul (запуск кёрнела) с помощью CUDA Events
template <class AtomT, class StrategyT>
void run_matmul_benchmark(benchmark::State& state) {
  const auto n = static_cast<std::size_t>(state.range(0));

  Matrix<AtomT, StrategyT> a(n, n);
  Matrix<AtomT, StrategyT> b(n, n);
  Matrix<AtomT, StrategyT> c(n, n);
  a.data().copy_from_host(random_values<AtomT>(n * n, 1).data());
  b.data().copy_from_host(random_values<AtomT>(n * n, 2).data());

  matmul(a, b, c);  // прогрев
  CUDA_CHECK(cudaDeviceSynchronize());

  CudaTimer timer;
  for (auto _ : state) {
    timer.start();
    matmul(a, b, c);
    state.SetIterationTime(timer.stop());
  }
}

// Предыдущая версия operator* (работа 3): разделяемая память, float
void BM_MatMulShmem(benchmark::State& state) {
  run_matmul_benchmark<float, ShmemMatMul>(state);
}

// Новая версия operator*: тензорные ядра (WMMA), half с накоплением во float
void BM_MatMulWmma(benchmark::State& state) {
  run_matmul_benchmark<half, WmmaMatMul>(state);
}

}  // namespace

BENCHMARK(BM_MatMulShmem)->RangeMultiplier(2)->Range(16, 1024)->UseManualTime();
BENCHMARK(BM_MatMulWmma)->RangeMultiplier(2)->Range(16, 1024)->UseManualTime();
