#include "cuda_check.h"
#include "matmul_strategy.h"

#include <mma.h>

#include <cstddef>
#include <stdexcept>

namespace wmma = nvcuda::wmma;

// Каждый варп блока вычисляет плитку C размером 16 x 16: проходит по общей размерности
// шагом 16, загружает фрагменты A и B и накапливает их произведение на тензорных ядрах
// (mma_sync). Результат во float сохраняется в разделяемую память и записывается в C в
// half.
template <unsigned WarpsX, unsigned WarpsY>
__global__ void kernel_matmul_wmma(
    MatrixView<half> a, MatrixView<half> b, MatrixView<half> c) {
  constexpr int kSize = WmmaMatMul::fragment_size;
  constexpr unsigned kWarpSize = 32;
  __shared__ __align__(32) float staging[WarpsY * WarpsX][kSize * kSize];

  const unsigned warp_x = threadIdx.x / kWarpSize;
  const unsigned warp_y = threadIdx.y;
  const unsigned lane = threadIdx.x % kWarpSize;
  const std::size_t tile_row
      = (static_cast<std::size_t>(blockIdx.y) * WarpsY + warp_y) * kSize;
  const std::size_t tile_col
      = (static_cast<std::size_t>(blockIdx.x) * WarpsX + warp_x) * kSize;

  // условие одинаково для всех нитей варпа, поэтому варп выходит целиком
  if (tile_row >= c.nrows() || tile_col >= c.ncols()) return;

  wmma::fragment<wmma::matrix_a, kSize, kSize, kSize, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, kSize, kSize, kSize, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, kSize, kSize, kSize, float> acc_frag;
  wmma::fill_fragment(acc_frag, 0.0f);

  const auto lda = static_cast<unsigned>(a.ncols());
  const auto ldb = static_cast<unsigned>(b.ncols());
  for (std::size_t p = 0; p < a.ncols(); p += kSize) {
    wmma::load_matrix_sync(a_frag, &a(tile_row, p), lda);
    wmma::load_matrix_sync(b_frag, &b(p, tile_col), ldb);
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
  }

  float* stage = staging[warp_y * WarpsX + warp_x];
  wmma::store_matrix_sync(stage, acc_frag, kSize, wmma::mem_row_major);
  __syncwarp();

  for (unsigned i = lane; i < kSize * kSize; i += kWarpSize) {
    c(tile_row + i / kSize, tile_col + i % kSize) = __float2half(stage[i]);
  }
}

void WmmaMatMul::multiply(
    const MatrixView<half>& a, const MatrixView<half>& b, MatrixView<half>& c) {
  if (a.nrows() % fragment_size != 0 || a.ncols() % fragment_size != 0
      || b.ncols() % fragment_size != 0) {
    throw std::invalid_argument("WmmaMatMul: matrix sizes must be multiples of 16");
  }

  constexpr unsigned kBlockCols = warps_x * fragment_size;
  constexpr unsigned kBlockRows = warps_y * fragment_size;
  const dim3 block(warps_x * 32, warps_y);
  const dim3 grid(static_cast<unsigned>((c.ncols() + kBlockCols - 1) / kBlockCols),
      static_cast<unsigned>((c.nrows() + kBlockRows - 1) / kBlockRows));

  kernel_matmul_wmma<warps_x, warps_y><<<grid, block>>>(a, b, c);
  CUDA_CHECK(cudaGetLastError());
}
