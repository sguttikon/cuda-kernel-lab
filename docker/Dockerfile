# Local dev image: NGC TensorRT plus Eigen and GoogleTest for in-container tests.
# Build once: ./scripts/trt_shell.sh --build-image
FROM nvcr.io/nvidia/tensorrt:25.11-py3

RUN apt-get update \
    && apt-get install -y --no-install-recommends libeigen3-dev libgtest-dev \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir cmake==4.5.1
