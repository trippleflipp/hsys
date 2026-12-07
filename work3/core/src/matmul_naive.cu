#include "cuda_check.h"
#include "matmul_strategy.h"

#include <cstddef>

// Наивное умножение (работа 2): каждая нить вычисляет один элемент c(row, col)
template <class AtomT>
__global__ void kernel_matmul_naive(
    MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c) {
  const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (row >= c.nrows() || col >= c.ncols()) return;

  AtomT sum{0};
  for (std::size_t p = 0; p < a.ncols(); ++p) {
    sum += a(row, p) * b(p, col);
  }
  c(row, col) = sum;
}

template <class AtomT>
void NaiveMatMul::multiply(
    const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c) {
  const dim3 block(block_size, block_size);
  const dim3 grid(static_cast<unsigned>((c.ncols() + block_size - 1) / block_size),
      static_cast<unsigned>((c.nrows() + block_size - 1) / block_size));

  kernel_matmul_naive<<<grid, block>>>(a, b, c);
  CUDA_CHECK(cudaGetLastError());
}

template void NaiveMatMul::multiply<float>(
    const MatrixView<float>&, const MatrixView<float>&, MatrixView<float>&);
template void NaiveMatMul::multiply<double>(
    const MatrixView<double>&, const MatrixView<double>&, MatrixView<double>&);
