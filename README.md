# hsys-dev-container

# 1 работа

## сборка
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

## тесты
ctest --test-dir build --output-on-failure

## бенчмарки и графики
./build/work1/bench_add --benchmark_out=work1/results.json --benchmark_out_format=json

## создать venv если надо
```bash
py -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cd tools/benchmark-plot
python complexity_chart.py -j ../../work1/results.json
python speedup_chart.py -j ../../work1/results.json -r BM_AddCPU -t BM_AddGPU --baseline
```

# Работа 2. Умножение матриц на CUDA

## Сборка и запуск

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

ctest --test-dir build --output-on-failure

./build/work2/benchmarks/bench_matmul --benchmark_out=work2/results.json --benchmark_out_format=json

cd tools/benchmark-plot
python complexity_chart.py -j ../../work2/results.json
python speedup_chart.py -j ../../work2/results.json -r BM_MatMulEigen -t BM_MatMulGPU --baseline
```

# Работа 3. Умножение матриц с разделяемой памятью

Кёрнел `kernel_matmul_shmem` (блочный алгоритм, плитки 16 x 16 в разделяемой памяти),
`operator*` со стратегией умножения (`ShmemMatMul` по умолчанию, `NaiveMatMul` из работы 2).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

ctest --test-dir build --output-on-failure

./build/work3/benchmarks/bench_matmul_shmem --benchmark_out=work3/results.json --benchmark_out_format=json

cd tools/benchmark-plot
python complexity_chart.py -j ../../work3/results.json
python speedup_chart.py -j ../../work3/results.json -r BM_MatMulNaive -t BM_MatMulShmem --baseline
```

# Работа 4. Умножение матриц на тензорных ядрах (WMMA)

Кёрнел `kernel_matmul_wmma` (CUDA WMMA, half с накоплением во float), стратегия `WmmaMatMul`
используется по умолчанию для `Matrix<half>`. Размеры матриц должны быть кратны 16.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

ctest --test-dir build --output-on-failure

./build/work4/benchmarks/bench_matmul_wmma --benchmark_out=work4/results.json --benchmark_out_format=json

cd tools/benchmark-plot
python complexity_chart.py -j ../../work4/results.json
python speedup_chart.py -j ../../work4/results.json -r BM_MatMulShmem -t BM_MatMulWmma --baseline
```
