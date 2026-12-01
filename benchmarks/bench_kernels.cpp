// Isolated kernel latency (CUDA events, device-resident data, no H2D/D2H) and DRAM bandwidth.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

#include "common/cuda_resources.hpp"
#include "cuda_kernel_lab/kernels.hpp"

using cuda_kernel_lab::DeviceBuffer;
using cuda_kernel_lab::Download;
using cuda_kernel_lab::LaunchVectorAdd;
using cuda_kernel_lab::MakeDeviceBuffer;
using cuda_kernel_lab::MakeEvent;
using cuda_kernel_lab::MakeStream;
using cuda_kernel_lab::Upload;

namespace {

// 3 x 256 MiB float32: far above L2, so the run measures DRAM, not cache.
constexpr std::size_t kCount = std::size_t{1} << 26;
constexpr int kWarmup = 20;
constexpr std::size_t kIters = 200;
// c = a + b: two reads and one write per element.
constexpr double kBytesMoved = 3.0 * static_cast<double>(kCount * sizeof(float));

std::string Shell(const char* cmd) {
  std::string out;
  std::array<char, 256> buf{};
  FILE* pipe = popen(cmd, "r");
  if (pipe == nullptr) {
    return "unknown";
  }
  while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) {
    out += buf.data();
  }
  pclose(pipe);
  while (!out.empty() && out.back() == '\n') {
    out.pop_back();
  }
  return out;
}

// Prints the device context and returns theoretical DRAM peak (GB/s) in `peak_gbps`.
bool PrintDevice(double& peak_gbps) {
  int dev = 0;
  cudaDeviceProp prop{};
  int mem_clock_khz = 0;
  int bus_bits = 0;
  int l2_bytes = 0;
  if (!(CUDA_CHECK(cudaGetDevice(&dev)) && CUDA_CHECK(cudaGetDeviceProperties(&prop, dev)) &&
        CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev)) &&
        CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev)) &&
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev)))) {
    return false;
  }
  // Double data rate: two transfers per memory clock.
  peak_gbps = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
  std::printf("commit=%s\n", Shell("git describe --always --dirty").c_str());
  std::printf("gpu=%s sm=%d.%d mem_clock_mhz=%d bus_bits=%d l2_mib=%d peak_gbps=%.1f\n", prop.name,
              prop.major, prop.minor, mem_clock_khz / 1000, bus_bits, l2_bytes >> 20, peak_gbps);
  return true;
}

// Per-launch milliseconds (CUDA events on `stream`) after warmup; empty on any failure.
std::vector<float> TimeVectorAdd(const DeviceBuffer<float>& a, const DeviceBuffer<float>& b,
                                 const DeviceBuffer<float>& c, cudaStream_t stream) {
  const auto start = MakeEvent();
  const auto stop = MakeEvent();
  const auto launch = [&] {
    return LaunchVectorAdd(a.data.get(), b.data.get(), c.data.get(), kCount, stream);
  };
  if (!(start && stop)) {
    return {};
  }
  for (int i = 0; i < kWarmup; ++i) {
    if (!launch()) {
      return {};
    }
  }
  std::vector<float> ms(kIters);
  for (float& t : ms) {
    if (!(CUDA_CHECK(cudaEventRecord(start.get(), stream)) && launch() &&
          CUDA_CHECK(cudaEventRecord(stop.get(), stream)) &&
          CUDA_CHECK(cudaEventSynchronize(stop.get())) &&
          CUDA_CHECK(cudaEventElapsedTime(&t, start.get(), stop.get())))) {
      return {};
    }
  }
  return ms;
}

// Exact comparison is valid: IEEE fp32 add is identical on host and device.
bool VerifySum(const std::vector<float>& a, const std::vector<float>& b,
               const std::vector<float>& c) {
  for (std::size_t i = 0; i < kCount; ++i) {
    if (c[i] != a[i] + b[i]) {
      std::fprintf(stderr, "c[%zu]=%g != %g: kernel output wrong, timings invalid\n", i, c[i],
                   a[i] + b[i]);
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  double peak_gbps = 0.0;
  if (!PrintDevice(peak_gbps)) {
    return 1;
  }

  std::vector<float> h_a(kCount);
  std::vector<float> h_b(kCount);
  std::vector<float> h_c(kCount, 0.0f);
  for (std::size_t i = 0; i < kCount; ++i) {
    h_a[i] = static_cast<float>(i % 97) * 0.25f;
    h_b[i] = static_cast<float>(i % 53) * -0.5f;
  }
  auto d_a = MakeDeviceBuffer<float>(kCount);
  auto d_b = MakeDeviceBuffer<float>(kCount);
  auto d_c = MakeDeviceBuffer<float>(kCount);
  const auto stream = MakeStream();
  if (!(d_a.data && d_b.data && d_c.data && stream)) {
    return 1;
  }
  if (!(Upload(d_a, h_a, stream.get()) && Upload(d_b, h_b, stream.get()) &&
        CUDA_CHECK(cudaStreamSynchronize(stream.get())))) {
    return 1;
  }

  auto ms = TimeVectorAdd(d_a, d_b, d_c, stream.get());
  const std::string clocks =
      Shell("nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate --format=csv,noheader");
  if (ms.empty() ||
      !(Download(h_c, d_c, stream.get()) && CUDA_CHECK(cudaStreamSynchronize(stream.get())) &&
        VerifySum(h_a, h_b, h_c))) {
    return 1;
  }

  std::sort(ms.begin(), ms.end());
  const double p50_ms = ms[kIters / 2];
  const double p99_ms = ms[(kIters * 99 + 99) / 100 - 1];
  const double gbps = kBytesMoved / (p50_ms * 1e6);
  std::printf("clocks_after_run(sm_mhz,mem_mhz,pstate)=%s\n", clocks.c_str());
  std::printf("precision=FP32 shape=[%zu] batch=1 warmup=%d iters=%zu\n", kCount, kWarmup, kIters);
  std::printf("vector_add p50_ms=%.4f p99_ms=%.4f gbps=%.1f peak_pct=%.1f\n", p50_ms, p99_ms, gbps,
              100.0 * gbps / peak_gbps);
  return 0;
}
