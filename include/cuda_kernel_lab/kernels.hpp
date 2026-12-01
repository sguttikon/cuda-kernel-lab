#ifndef CUDA_KERNEL_LAB_KERNELS_HPP_
#define CUDA_KERNEL_LAB_KERNELS_HPP_

#include <cstddef>

// Forward-declare CUDA stream handle so callers stay free of CUDA headers.
using cudaStream_t = struct CUstream_st*;

namespace cuda_kernel_lab {

// Launches element-wise c[i] = a[i] + b[i] asynchronously on `stream`.
// All pointers must be device-resident buffers of at least `count` elements.
// `c` must not overlap `a` or `b` (`__restrict__`); `a` and `b` may alias each other.
[[nodiscard]] bool LaunchVectorAdd(const float* a, const float* b, float* c, std::size_t count,
                                   cudaStream_t stream = nullptr);

}  // namespace cuda_kernel_lab

#endif  // CUDA_KERNEL_LAB_KERNELS_HPP_
