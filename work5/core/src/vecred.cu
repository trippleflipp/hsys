#include "cuda_check.h"
#include "vecred.h"

#include <cstddef>
#include <stdexcept>

namespace {

constexpr unsigned kWarpSize = 32;
constexpr unsigned kFullMask = 0xffffffffu;

// Каждая нить суммирует элементы с шагом, равным общему числу нитей сетки,
// поэтому любой размер вектора обрабатывается фиксированным числом блоков
template <class AtomT, unsigned BlockSize>
__device__ AtomT thread_sum(const VectorView<AtomT>& in) {
  AtomT sum{0};
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * BlockSize;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * BlockSize + threadIdx.x;
       i < in.size();
       i += stride) {
    sum += in[i];
  }
  return sum;
}

// Сумма внутри варпа: на каждом шаге нить получает значение нити с номером lane + offset
template <class AtomT>
__device__ AtomT warp_sum(AtomT value) {
#pragma unroll
  for (unsigned offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kFullMask, value, offset);
  }
  return value;
}

}  // namespace

// (1) Частичные суммы нитей блока складываются деревом в разделяемой памяти:
// на каждом шаге первая половина активных нитей прибавляет значения второй половины
template <class AtomT, unsigned BlockSize>
__global__ void kernel_vecred_nobr(VectorView<AtomT> in, VectorView<AtomT> out) {
  static_assert((BlockSize & (BlockSize - 1)) == 0, "BlockSize must be a power of two");
  __shared__ AtomT partial[BlockSize];

  const unsigned tid = threadIdx.x;
  partial[tid] = thread_sum<AtomT, BlockSize>(in);
  __syncthreads();

  for (unsigned stride = BlockSize / 2; stride > 0; stride /= 2) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }

  if (tid == 0) out[blockIdx.x] = partial[0];
}

// (2) Частичные суммы складываются внутри варпов обменом регистров (__shfl_down_sync).
// В разделяемую память попадают только суммы варпов, их складывает первый варп
template <class AtomT, unsigned BlockSize>
__global__ void kernel_vecred_br(VectorView<AtomT> in, VectorView<AtomT> out) {
  static_assert(BlockSize % kWarpSize == 0 && BlockSize <= kWarpSize * kWarpSize);
  constexpr unsigned kWarps = BlockSize / kWarpSize;
  __shared__ AtomT warp_sums[kWarps];

  const unsigned lane = threadIdx.x % kWarpSize;
  const unsigned warp = threadIdx.x / kWarpSize;

  const AtomT sum = warp_sum(thread_sum<AtomT, BlockSize>(in));
  if (lane == 0) warp_sums[warp] = sum;
  __syncthreads();

  if (warp == 0) {
    const AtomT block_sum = warp_sum(lane < kWarps ? warp_sums[lane] : AtomT{0});
    if (lane == 0) out[blockIdx.x] = block_sum;
  }
}

template <class AtomT>
__global__ void kernel_fill(VectorView<AtomT> v, AtomT value) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < v.size();
       i += stride) {
    v[i] = value;
  }
}

namespace {

template <class AtomT>
void check_buffers(const VectorView<AtomT>& in,
    const VectorView<AtomT>& partial,
    const VectorView<AtomT>& result) {
  if (partial.size() != VecRedConfig::partial_size(in.size()) || result.size() < 1) {
    throw std::invalid_argument("vecred: wrong size of partial or result buffer");
  }
}

}  // namespace

template <class AtomT>
void VecRedNoBroadcast::reduce(
    const VectorView<AtomT>& in, VectorView<AtomT>& partial, VectorView<AtomT>& result) {
  check_buffers(in, partial, result);
  const auto blocks = static_cast<unsigned>(partial.size());
  kernel_vecred_nobr<AtomT, block_size><<<blocks, block_size>>>(in, partial);
  CUDA_CHECK(cudaGetLastError());
  kernel_vecred_nobr<AtomT, block_size><<<1, block_size>>>(partial, result);
  CUDA_CHECK(cudaGetLastError());
}

template <class AtomT>
void VecRedBroadcast::reduce(
    const VectorView<AtomT>& in, VectorView<AtomT>& partial, VectorView<AtomT>& result) {
  check_buffers(in, partial, result);
  const auto blocks = static_cast<unsigned>(partial.size());
  kernel_vecred_br<AtomT, block_size><<<blocks, block_size>>>(in, partial);
  CUDA_CHECK(cudaGetLastError());
  kernel_vecred_br<AtomT, block_size><<<1, block_size>>>(partial, result);
  CUDA_CHECK(cudaGetLastError());
}

template <class AtomT>
void fill(VectorView<AtomT>& v, AtomT value) {
  if (v.size() == 0) return;
  constexpr unsigned kBlock = 256;
  constexpr std::size_t kMaxBlocks = 4096;
  const std::size_t needed = (v.size() + kBlock - 1) / kBlock;
  const auto blocks = static_cast<unsigned>(needed < kMaxBlocks ? needed : kMaxBlocks);
  kernel_fill<<<blocks, kBlock>>>(v, value);
  CUDA_CHECK(cudaGetLastError());
}

template void VecRedNoBroadcast::reduce<float>(
    const VectorView<float>&, VectorView<float>&, VectorView<float>&);
template void VecRedNoBroadcast::reduce<double>(
    const VectorView<double>&, VectorView<double>&, VectorView<double>&);
template void VecRedBroadcast::reduce<float>(
    const VectorView<float>&, VectorView<float>&, VectorView<float>&);
template void VecRedBroadcast::reduce<double>(
    const VectorView<double>&, VectorView<double>&, VectorView<double>&);
template void fill<float>(VectorView<float>&, float);
template void fill<double>(VectorView<double>&, double);
