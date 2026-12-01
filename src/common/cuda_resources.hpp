#ifndef CUDA_KERNEL_LAB_COMMON_CUDA_RESOURCES_HPP_
#define CUDA_KERNEL_LAB_COMMON_CUDA_RESOURCES_HPP_

#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>

#include "common/cuda_check.hpp"

namespace cuda_kernel_lab {

struct FreeDevice {
  void operator()(void* data) const noexcept { static_cast<void>(CUDA_CHECK(cudaFree(data))); }
};

struct DestroyStream {
  void operator()(cudaStream_t stream) const noexcept {
    static_cast<void>(CUDA_CHECK(cudaStreamDestroy(stream)));
  }
};

struct DestroyEvent {
  void operator()(cudaEvent_t event) const noexcept {
    static_cast<void>(CUDA_CHECK(cudaEventDestroy(event)));
  }
};

// Move-only owners. Factories log CUDA errors and leave the owner empty on failure.
using Stream = std::unique_ptr<std::remove_pointer_t<cudaStream_t>, DestroyStream>;
using Event = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, DestroyEvent>;

// `size` is the element count of the device allocation.
template <typename T>
struct DeviceBuffer {
  std::unique_ptr<T, FreeDevice> data;
  std::size_t size = 0;
};

// `count` must be > 0; an empty `data` always means failure (overflow or cudaMalloc error).
template <typename T>
[[nodiscard]] DeviceBuffer<T> MakeDeviceBuffer(std::size_t count) {
  assert(count > 0);
  T* data = nullptr;
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T) ||
      !CUDA_CHECK(cudaMalloc(&data, count * sizeof(T)))) {
    return {};
  }
  return {std::unique_ptr<T, FreeDevice>(data), count};
}

[[nodiscard]] inline Stream MakeStream() {
  cudaStream_t stream = nullptr;
  return CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) ? Stream(stream)
                                                                               : nullptr;
}

[[nodiscard]] inline Event MakeEvent() {
  cudaEvent_t event = nullptr;
  return CUDA_CHECK(cudaEventCreate(&event)) ? Event(event) : nullptr;
}

// Stream-ordered copies; `host` must stay valid until `stream` is synchronized. The size check
// runs in every build type because the driver copy is invisible to ASan.
template <typename T>
[[nodiscard]] bool Upload(const DeviceBuffer<T>& dst, std::type_identity_t<std::span<const T>> host,
                          cudaStream_t stream) {
  if (host.size() != dst.size) {
    std::fprintf(stderr, "Upload size mismatch: host %zu vs device %zu elements\n", host.size(),
                 dst.size);
    return false;
  }
  return CUDA_CHECK(cudaMemcpyAsync(dst.data.get(), host.data(), host.size_bytes(),
                                    cudaMemcpyHostToDevice, stream));
}

template <typename T>
[[nodiscard]] bool Download(std::type_identity_t<std::span<T>> host, const DeviceBuffer<T>& src,
                            cudaStream_t stream) {
  if (host.size() != src.size) {
    std::fprintf(stderr, "Download size mismatch: host %zu vs device %zu elements\n", host.size(),
                 src.size);
    return false;
  }
  return CUDA_CHECK(cudaMemcpyAsync(host.data(), src.data.get(), host.size_bytes(),
                                    cudaMemcpyDeviceToHost, stream));
}

}  // namespace cuda_kernel_lab

#endif  // CUDA_KERNEL_LAB_COMMON_CUDA_RESOURCES_HPP_
