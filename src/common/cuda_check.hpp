#ifndef CUDA_KERNEL_LAB_COMMON_CUDA_CHECK_HPP_
#define CUDA_KERNEL_LAB_COMMON_CUDA_CHECK_HPP_

#include <cuda_runtime.h>

#include <cstdio>

namespace cuda_kernel_lab {

// Returns true on success. Otherwise prints the call site and CUDA error to stderr and returns
// false; it never throws, so it is safe in frame loops.
[[nodiscard]] inline bool CheckCuda(cudaError_t status, const char* call, const char* file,
                                    int line) noexcept {
  if (status == cudaSuccess) {
    return true;
  }
  std::fprintf(stderr, "%s:%d: %s failed: %s\n", file, line, call, cudaGetErrorString(status));
  return false;
}

}  // namespace cuda_kernel_lab

#define CUDA_CHECK(call) ::cuda_kernel_lab::CheckCuda((call), #call, __FILE__, __LINE__)

#endif  // CUDA_KERNEL_LAB_COMMON_CUDA_CHECK_HPP_
