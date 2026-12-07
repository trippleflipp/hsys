#include "cuda_timer.h"
#include "vecred.h"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>

namespace {

// Выделение памяти и заполнение вектора выполняются до цикла измерений.
// В цикле замеряется только вычисление (два прохода редукции) с помощью CUDA Events
template <class StrategyT>
void run_vecred_benchmark(benchmark::State& state) {
  const auto n = static_cast<std::size_t>(state.range(0));

  try {
    Vector<float> in(n);
    Vector<float> partial(StrategyT::partial_size(n));
    Vector<float> result(1);
    fill(in.view(), 1.0f);

    StrategyT::reduce(in.view(), partial.view(), result.view());  // прогрев
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    for (auto _ : state) {
      timer.start();
      StrategyT::reduce(in.view(), partial.view(), result.view());
      state.SetIterationTime(timer.stop());
    }
    state.SetBytesProcessed(
        static_cast<std::int64_t>(state.iterations() * n * sizeof(float)));
  } catch (const std::exception& e) {
    cudaGetLastError();  // сбрасываем ошибку CUDA, чтобы она не повлияла на другие замеры
    state.SkipWithError(std::string("skipped: ") + e.what());
  }
}

void BM_VecRedNoBroadcast(benchmark::State& state) {
  run_vecred_benchmark<VecRedNoBroadcast>(state);
}

void BM_VecRedBroadcast(benchmark::State& state) {
  run_vecred_benchmark<VecRedBroadcast>(state);
}

}  // namespace

// n = 8 * 2^0, 8 * 2^1, ..., 8 * 2^28
BENCHMARK(BM_VecRedNoBroadcast)->RangeMultiplier(2)->Range(8, 8LL << 28)->UseManualTime();
BENCHMARK(BM_VecRedBroadcast)->RangeMultiplier(2)->Range(8, 8LL << 28)->UseManualTime();
