#include "cuda_timer.h"
#include "matrix.h"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <random>
#include <vector>

namespace {

std::vector<float> random_values(std::size_t count, unsigned seed) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> values(count);
  for (auto& value : values) value = dist(gen);
  return values;
}

// Выделение памяти и копирование данных выполняются до цикла измерений.
// В цикле замеряется только вычисление matmul (запуск кёрнела) с помощью CUDA Events
template <class StrategyT>
void run_matmul_benchmark(benchmark::State& state) {
  const auto n = static_cast<std::size_t>(state.range(0));

  Matrix<float, StrategyT> a(n, n);
  Matrix<float, StrategyT> b(n, n);
  Matrix<float, StrategyT> c(n, n);
  a.data().copy_from_host(random_values(n * n, 1).data());
  b.data().copy_from_host(random_values(n * n, 2).data());

  matmul(a, b, c);  // прогрев
  CUDA_CHECK(cudaDeviceSynchronize());

  CudaTimer timer;
  for (auto _ : state) {
    timer.start();
    matmul(a, b, c);
    state.SetIterationTime(timer.stop());
  }
}

void BM_MatMulNaive(benchmark::State& state) {
  run_matmul_benchmark<NaiveMatMul>(state);
}

void BM_MatMulShmem(benchmark::State& state) {
  run_matmul_benchmark<ShmemMatMul>(state);
}

}  // namespace

BENCHMARK(BM_MatMulNaive)->RangeMultiplier(2)->Range(16, 1024)->UseManualTime();
BENCHMARK(BM_MatMulShmem)->RangeMultiplier(2)->Range(16, 1024)->UseManualTime();
