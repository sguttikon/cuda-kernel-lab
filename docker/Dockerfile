# Local dev image: NGC TensorRT plus Eigen and GoogleTest for in-container tests.
# Build once: docker build -t spatial-perception-trt:25.11 docker/
FROM nvcr.io/nvidia/tensorrt:25.11-py3

RUN apt-get update \
    && apt-get install -y --no-install-recommends libeigen3-dev libgtest-dev \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir cmake==4.5.1
