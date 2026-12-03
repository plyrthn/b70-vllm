#!/usr/bin/env bash
# Runs inside the pinned vLLM XPU base image (CI: the kernels step of .github/workflows/image.yml; locally: kernels/build.sh, memory-capped). Installs icpx 2026.0 from Intel's apt
# repo, then builds the two B70 kernel libraries into /out:
#   libattn_kernels_xe_2.b70.so   vllm-xpu-kernels release/v0.1.17 + sycl-tla 7b56b936 + xk-fold, zero-sum-guard, tla-fast3
#   b70_moe_gemv.so               int4 MoE decode GEMV
# They only fit the base image's torch and vllm-xpu-kernels build; rebuild on every base bump.
# env: K (this directory, default /src/kernels), OUT (default /out), JOBS (default 1: each icpx job peaks ~8 GB of RAM, the serial GPU codegen at link time dominates anyway)
set -euo pipefail
K=${K:-/src/kernels}; OUT=${OUT:-/out}; W=/w; JOBS=${JOBS:-1}; mkdir -p "$W" "$OUT"

apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg git ninja-build cmake
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor -o /usr/share/keyrings/oneapi.gpg
echo "deb [signed-by=/usr/share/keyrings/oneapi.gpg] https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneapi.list
apt-get update -qq
apt-get install -y -qq --no-install-recommends intel-oneapi-compiler-dpcpp-cpp-2026.0
# compiler only: sourcing setvars.sh would shadow the SYCL runtime libs torch is linked against
export CMPLR_ROOT=/opt/intel/oneapi/compiler/2026.0 PATH=/opt/intel/oneapi/compiler/2026.0/bin:$PATH
export VLLM_XPU_AOT_DEVICES=bmg-g31-a0 VLLM_XPU_XE2_AOT_DEVICES=bmg-g31-a0
git config --global --add safe.directory '*'

git clone -q -b release/v0.1.17 https://github.com/vllm-project/vllm-xpu-kernels.git "$W/xk"
git -C "$W/xk" apply "$K/xk-fold-b70.patch" "$K/zero-sum-guard.patch"
cp "$K"/b70_prod_*.conf "$W/xk/csrc/xpu/attn/kernel_configs/"
git init -q "$W/tla"   # the pinned commit is not on a branch, so fetch it by hash
git -C "$W/tla" fetch -q --depth 1 https://github.com/intel/sycl-tla.git 7b56b936b87f799f80dde60c2fd8d11c1128cebb
git -C "$W/tla" checkout -q FETCH_HEAD
git -C "$W/tla" apply "$K/tla-fast3-b70.patch"

cd "$W/xk"
cmake -S . -B "$W/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DVLLM_TARGET_DEVICE=xpu \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain.cmake -DVLLM_PYTHON_EXECUTABLE=/opt/venv/bin/python \
  -DVLLM_XPU_ENABLE_XE3P=OFF -DVLLM_XPU_ENABLE_XE_DEFAULT=OFF -DBASIC_KERNELS_ENABLED=OFF -DMOE_KERNELS_ENABLED=OFF \
  -DGDN_KERNELS_ENABLED=OFF -DMQA_LOGITS_KERNELS_ENABLED=OFF -DMHC_KERNELS_ENABLED=OFF -DXPU_SPECIFIC_KERNELS_ENABLED=OFF \
  -DXPUMEM_ALLOCATOR_ENABLED=OFF -DVLLM_XPU_ENABLE_ONEDNN=OFF -DFA2_KERNELS_ENABLED=ON \
  -DVLLM_CHUNK_PREFILL_CONFIG=b70_prod_prefill.conf -DVLLM_PAGED_DECODE_CONFIG=b70_prod_decode.conf -DVLLM_CUTLASS_SRC_DIR="$W/tla"
ninja -C "$W/build" -j "$JOBS" attn_kernels_xe_2
cp "$W/build/libattn_kernels_xe_2.so" "$OUT/libattn_kernels_xe_2.b70.so"

mkdir -p "$W/g"; cp "$K/moe-gemv/moe_int4_gemv.sycl" "$W/g/"
TORCH_XPU_ARCH_LIST=bmg-g31 MAX_JOBS=2 /opt/venv/bin/python -c "import torch.utils.cpp_extension as ce; ce.load(name='b70_moe_gemv', sources=['$W/g/moe_int4_gemv.sycl'], build_directory='$W/g', is_python_module=False, extra_cflags=['-O3'], extra_sycl_cflags=['-O3'])"
cp "$W/g/b70_moe_gemv.so" "$OUT/b70_moe_gemv.so"
ls -l "$OUT"
