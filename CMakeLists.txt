cmake_minimum_required(VERSION 3.22)
project(cuda_kernel_lab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
  $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
  $<$<COMPILE_LANGUAGE:CXX>:-Wshadow>
  $<$<COMPILE_LANGUAGE:CXX>:-Wconversion>
  $<$<COMPILE_LANGUAGE:CXX>:-Werror>
)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)
find_package(GTest REQUIRED)

add_compile_options(
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Werror>
  $<$<COMPILE_LANGUAGE:CUDA>:-Werror=all-warnings>
)

add_library(cuda_kernels STATIC
  src/kernels/vector_add.cu
)
target_include_directories(cuda_kernels PUBLIC include PRIVATE src)
target_link_libraries(cuda_kernels PUBLIC CUDA::cudart)

enable_testing()
add_executable(kernel_tests
  tests/vector_add_test.cpp
)
target_include_directories(kernel_tests PRIVATE src)
target_link_libraries(kernel_tests PRIVATE cuda_kernels GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(kernel_tests)

add_executable(bench_kernels benchmarks/bench_kernels.cpp)
target_include_directories(bench_kernels PRIVATE src)
target_link_libraries(bench_kernels PRIVATE cuda_kernels)

# racecheck/synccheck are no-ops until a kernel uses __shared__ / __syncthreads().
add_custom_target(sanitize
  COMMAND compute-sanitizer --tool memcheck --error-exitcode=1 $<TARGET_FILE:kernel_tests>
  COMMAND compute-sanitizer --tool racecheck --error-exitcode=1 $<TARGET_FILE:kernel_tests>
  COMMAND compute-sanitizer --tool synccheck --error-exitcode=1 $<TARGET_FILE:kernel_tests>
  DEPENDS kernel_tests
  VERBATIM
)
