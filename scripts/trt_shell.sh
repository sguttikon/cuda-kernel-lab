#!/usr/bin/env bash
# Runs a command in the dev container (docker/Dockerfile): repo at /workspace.
# Build the image once: ./scripts/trt_shell.sh --build-image
# Set DOCKER="sudo docker" if you are not in the docker group.
set -euo pipefail

IMAGE="${TRT_IMAGE:-spatial-perception-trt:25.11}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "${1:-}" = "--build-image" ]; then
  shift
  exec ${DOCKER:-docker} build -t "${IMAGE}" "$@" "${REPO_ROOT}/docker"
fi

args=(--rm --pull never --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864
  -u "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1
  -v "${REPO_ROOT}:/workspace" -w /workspace)
[ -t 0 ] && [ -t 1 ] && args+=(-it)  # A TTY on piped output adds carriage returns.
exec ${DOCKER:-docker} run "${args[@]}" "${IMAGE}" "$@"
