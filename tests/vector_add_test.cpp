// kernels.hpp first: it must compile before any CUDA header is included.
#include "cuda_kernel_lab/kernels.hpp"
// clang-format off
#include <cuda_runtime.h>
#include <gtest/gtest.h>
// clang-format on

#include <cstddef>
#include <vector>

#include "common/cuda_resources.hpp"

using cuda_kernel_lab::Download;
using cuda_kernel_lab::LaunchVectorAdd;
using cuda_kernel_lab::MakeDeviceBuffer;
using cuda_kernel_lab::MakeStream;
using cuda_kernel_lab::Upload;

TEST(VectorAddTest, HandlesNonMultipleOfBlockSize) {
  constexpr std::size_t kCount = (1 << 18) + 13;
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
  ASSERT_TRUE(d_a.data && d_b.data && d_c.data && stream);

  ASSERT_TRUE(Upload(d_a, h_a, stream.get()));
  ASSERT_TRUE(Upload(d_b, h_b, stream.get()));
  ASSERT_TRUE(
      LaunchVectorAdd(d_a.data.get(), d_b.data.get(), d_c.data.get(), kCount, stream.get()));
  ASSERT_TRUE(Download(h_c, d_c, stream.get()));
  ASSERT_EQ(cudaStreamSynchronize(stream.get()), cudaSuccess);

  for (std::size_t i = 0; i < kCount; ++i) {
    EXPECT_NEAR(h_c[i], h_a[i] + h_b[i], 1e-5f);
  }
}

TEST(VectorAddTest, RejectsHostSizeMismatch) {
  auto d_a = MakeDeviceBuffer<float>(16);
  const auto stream = MakeStream();
  ASSERT_TRUE(d_a.data && stream);

  std::vector<float> too_short(8);
  EXPECT_FALSE(Upload(d_a, too_short, stream.get()));
  EXPECT_FALSE(Download(too_short, d_a, stream.get()));
}

TEST(VectorAddTest, RejectsOversizedHost) {
  auto d_a = MakeDeviceBuffer<float>(16);
  const auto stream = MakeStream();
  ASSERT_TRUE(d_a.data && stream);

  std::vector<float> too_long(32);
  EXPECT_FALSE(Upload(d_a, too_long, stream.get()));
  EXPECT_FALSE(Download(too_long, d_a, stream.get()));
}

TEST(VectorAddTest, ZeroCountSucceedsWithoutPointers) {
  EXPECT_TRUE(LaunchVectorAdd(nullptr, nullptr, nullptr, 0));
}

TEST(VectorAddTest, RejectsNullPointers) {
  auto d = MakeDeviceBuffer<float>(16);
  ASSERT_TRUE(d.data);
  float* p = d.data.get();
  EXPECT_FALSE(LaunchVectorAdd(nullptr, p, p, 16));
  EXPECT_FALSE(LaunchVectorAdd(p, nullptr, p, 16));
  EXPECT_FALSE(LaunchVectorAdd(p, p, nullptr, 16));
}
