#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>

#include "common/cuda_check.hpp"
#include "cuda_kernel_lab/kernels.hpp"

namespace cuda_kernel_lab {
namespace {

__global__ void VectorAddKernel(const float* __restrict__ a, const float* __restrict__ b,
                                float* __restrict__ c, std::size_t count) {
  // TODO:
  // 1. Compute 1D global thread index (use std::size_t to avoid 32-bit overflow).
  // 2. Guard out-of-bounds threads (idx >= count).
  // 3. Write c[idx] = a[idx] + b[idx].
  std::size_t tidx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tidx >= count) {
    return;
  }

  c[tidx] = a[tidx] + b[tidx];
}

}  // namespace

bool LaunchVectorAdd(const float* a, const float* b, float* c, std::size_t count,
                     cudaStream_t stream) {
  if (count == 0) {
    return true;
  }
  if (a == nullptr || b == nullptr || c == nullptr) {
    std::fprintf(stderr, "LaunchVectorAdd: null device pointer\n");
    return false;
  }
  constexpr std::size_t kThreadsPerBlock = 256;
  const auto blocks_per_grid =
      static_cast<unsigned int>((count + kThreadsPerBlock - 1) / kThreadsPerBlock);
  VectorAddKernel<<<blocks_per_grid, kThreadsPerBlock, 0, stream>>>(a, b, c, count);
  return CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_kernel_lab
