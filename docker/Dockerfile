# Prebuilt B70 image: pinned vLLM XPU v0.34.0 + the B70 fork changes (docker/fork.env) + the B70 attention kernels baked in.
# Build from the repo root with docker/build.sh (it exports build/overlay from the forks first), or:
#   docker/overlay.sh &&
#   docker build -f docker/Dockerfile -t ghcr.io/plyrthn/b70-vllm:v0.34.0-b70.1 .
# The kernels stage compiles both B70 kernel libraries against this base image (no host toolchain needed, ~25+ min, cached by
# layer); `docker build --target kernels --output type=local,dest=out -f docker/Dockerfile .` extracts them.
ARG BASE=vllm/vllm-openai-xpu:v0.34.0@sha256:cb55d8cffeb1851c552c4b002a5e8be21daa99a51a678d53c57f271e7c16b3f0

FROM ${BASE} AS kernels
ARG JOBS=2
COPY kernels /src/kernels
RUN JOBS=${JOBS} bash /src/kernels/build-in-image.sh

FROM ${BASE}
LABEL org.opencontainers.image.source="https://github.com/plyrthn/b70-vllm" \
      org.opencontainers.image.description="vLLM XPU v0.34.0 for Intel Arc Pro B70: B70 fork changes + B70 attention kernels baked in" \
      org.opencontainers.image.licenses="MIT"
COPY runtime /opt/b70
COPY --from=kernels /out/b70_moe_gemv.so /opt/b70moe/b70_moe_gemv.so
COPY --from=kernels /out/libattn_kernels_xe_2.b70.so /opt/venv/lib/python3.12/site-packages/vllm_xpu_kernels/libattn_kernels_xe_2.so
# The fork files replace whole files (tests/test_overlay.py checks the image's originals equal the fork base). Every change
# is switched by an env var at runtime, so it changes nothing until a B70_* var turns it on.
COPY build/overlay/site-packages/ /opt/venv/lib/python3.12/site-packages/
COPY build/overlay/removed.txt build/overlay/REFS /b70/overlay/
RUN cd /opt/venv/lib/python3.12/site-packages && xargs -r rm -- < /b70/overlay/removed.txt
COPY docker/b70-serve.sh /usr/local/bin/b70-serve
ENV PYTORCH_ALLOC_CONF=expandable_segments:True VLLM_TARGET_DEVICE=xpu ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE ZE_AFFINITY_MASK=0 \
    CCL_ATL_TRANSPORT=mpi CCL_PROCESS_LAUNCHER=none B70_MTP_BF16_DRAFT=1 B70_DRAFT_LMHEAD_INT4=1 B70_DRAFT_MTP_INT4=1 \
    VLLM_XPU_ENABLE_XPU_GRAPH=1 B70_DRAFT_VOCAB=/opt/b70/draft_vocab_64k.json B70_SPEC_PACKED=1 B70_MOE_GEMV=1 HF_HOME=/models
ENTRYPOINT ["b70-serve"]
