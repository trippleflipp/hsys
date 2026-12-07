#include "cuda_check.h"
#include "matmul_strategy.h"

#include <cstddef>

// Блочное умножение: блок нитей TileSize x TileSize вычисляет плитку C того же размера.
// На каждом шаге блок загружает в разделяемую память плитку A (строки блока) и плитку B
// (столбцы блока), затем каждая нить накапливает свою сумму по загруженным плиткам.
// Элементы за границами матриц заменяются нулями, поэтому размеры могут быть любыми.
template <class AtomT, unsigned TileSize>
__global__ void kernel_matmul_shmem(
    MatrixView<AtomT> a, MatrixView<AtomT> b, MatrixView<AtomT> c) {
  __shared__ AtomT a_tile[TileSize][TileSize];
  __shared__ AtomT b_tile[TileSize][TileSize];

  const unsigned tx = threadIdx.x;
  const unsigned ty = threadIdx.y;
  const std::size_t row = static_cast<std::size_t>(blockIdx.y) * TileSize + ty;
  const std::size_t col = static_cast<std::size_t>(blockIdx.x) * TileSize + tx;
  const std::size_t inner = a.ncols();

  AtomT sum{0};
  for (std::size_t tile = 0; tile < inner; tile += TileSize) {
    const std::size_t a_col = tile + tx;
    const std::size_t b_row = tile + ty;
    a_tile[ty][tx] = (row < a.nrows() && a_col < inner) ? a(row, a_col) : AtomT{0};
    b_tile[ty][tx] = (b_row < inner && col < b.ncols()) ? b(b_row, col) : AtomT{0};
    __syncthreads();  // плитки загружены всеми нитями блока

#pragma unroll
    for (unsigned p = 0; p < TileSize; ++p) {
      sum += a_tile[ty][p] * b_tile[p][tx];
    }
    __syncthreads();  // плитки больше не читаются, их можно перезаписывать
  }

  if (row < c.nrows() && col < c.ncols()) c(row, col) = sum;
}

template <class AtomT>
void ShmemMatMul::multiply(
    const MatrixView<AtomT>& a, const MatrixView<AtomT>& b, MatrixView<AtomT>& c) {
  const dim3 block(tile_size, tile_size);
  const dim3 grid(static_cast<unsigned>((c.ncols() + tile_size - 1) / tile_size),
      static_cast<unsigned>((c.nrows() + tile_size - 1) / tile_size));

  kernel_matmul_shmem<AtomT, tile_size><<<grid, block>>>(a, b, c);
  CUDA_CHECK(cudaGetLastError());
}

template void ShmemMatMul::multiply<float>(
    const MatrixView<float>&, const MatrixView<float>&, MatrixView<float>&);
template void ShmemMatMul::multiply<double>(
    const MatrixView<double>&, const MatrixView<double>&, MatrixView<double>&);
