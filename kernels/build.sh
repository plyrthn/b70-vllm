#!/usr/bin/env bash
# Build both B70 kernel libraries (libattn_kernels_xe_2.b70.so, b70_moe_gemv.so) into ./out/ with the kernels stage of
# docker/Dockerfile. Needs docker and ~25 GB of RAM for the build, no host oneAPI.
set -euo pipefail
cd "$(dirname "$0")/.."
docker build --target kernels --output type=local,dest=out -f docker/Dockerfile .
