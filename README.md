# CUDA Kernel Lab

Modern C++20 / CUDA kernel library for zero-copy perception primitives (`vector_add` today; `preprocess` & `backproject` planned), verified with GoogleTest, `compute-sanitizer`, and Nsight Compute (`ncu`).

## Layout
- `include/cuda_kernel_lab/` — public C++20 kernel declarations (no CUDA headers)
- `src/common/` — RAII device memory, stream, and event wrappers (`[[nodiscard]] bool` status API)
- `src/kernels/` — CUDA C++20 kernels and stream-ordered host launchers
- `tests/` — GoogleTest numerical verification against CPU references
- `benchmarks/` — isolated CUDA event latency and DRAM bandwidth runner

## Build & Test
Use one environment per `build/` directory; delete `build/` before switching between host and container. Set `export DOCKER="sudo docker"` if your user is not in the `docker` group.

### Host Build (CUDA 12.0 + `g++-12`)
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_HOST_COMPILER=g++-12
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Container Build (CUDA 13.0.2 Reference)
```bash
./scripts/trt_shell.sh --build-image
./scripts/trt_shell.sh bash -c "cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ln -sf build/compile_commands.json ."
./scripts/trt_shell.sh ctest --test-dir build --output-on-failure
```

## Sanitize & Profile
```bash
# Host AddressSanitizer + UndefinedBehaviorSanitizer
export ASAN_OPTIONS=protect_shadow_gap=0:replace_intrin=0:detect_leaks=0
cmake -B build-dbg -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -Werror"
cmake --build build-dbg -j
ctest --test-dir build-dbg --output-on-failure

# Device memory, shared-memory race, and warp sync checks
./scripts/trt_shell.sh cmake --build build --target sanitize

# Isolated DRAM bandwidth & latency benchmark (container build)
./scripts/trt_shell.sh ./build/bench_kernels

# Nsight Compute roofline profile: writes an untracked .ncu-rep; not yet run for the baseline
./scripts/trt_shell.sh ncu --set full -o benchmarks/vector_add_ncu ./build/bench_kernels
```

## Kernels & Benchmarks

| Kernel | Pattern | Status | Isolated P50 (ms) | Effective BW (GB/s) | Peak DRAM (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `vector_add` | 1D coalesced indexing, bounds guard | `[VERIFIED]` | 0.8643 | 931.8 | 92.4 |
| `preprocess` | Strided `HWC` `uint8` BGR → planar `NCHW` `float32` RGB | planned | — | — | — |
| `backproject` | Metric depth `Z = f*B/(d + doffs)` + 3D optical projection | planned | — | — | — |

`vector_add` context (log: `benchmarks/vector_add_baseline.log`, commit `8f9743d`): RTX 4090 sm_89, FP32, N = 2^26 (3 x 256 MiB), 256 threads/block, warmup 20, 200 iters, kernel-only CUDA events. Peak is nominal (10501 MHz x 384-bit = 1008.1 GB/s); the observed memory clock was 10251 MHz in P2 (sampled after the run). Not an `ncu` measurement.
