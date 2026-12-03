#!/usr/bin/env bash
# Build both B70 kernel libraries (libattn_kernels_xe_2.b70.so, b70_moe_gemv.so) into kernels/ by running build-in-image.sh
# inside the pinned base image, memory-capped so a runaway icpx can't starve the host. No host oneAPI needed.
# env: BASE (default: the pin in docker/Dockerfile), MEM (default 32g), JOBS (default 1)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${BASE:-$(sed -n 's/^ARG BASE=//p' docker/Dockerfile)}
MEM=${MEM:-32g}
docker rm -f b70-kernels >/dev/null 2>&1 || true
docker create --name b70-kernels --memory="$MEM" --memory-swap="$MEM" --oom-score-adj=1000 --cpu-shares=128 -e K=/kernels -e OUT=/out -e JOBS="${JOBS:-1}" --entrypoint bash "$BASE" /kernels/build-in-image.sh
docker cp kernels b70-kernels:/kernels
docker start -a b70-kernels
docker cp b70-kernels:/out/. kernels/
docker rm b70-kernels
