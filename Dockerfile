# Exacta: Qwen4-35B-A3B BF16 inference engine for NVIDIA DGX Spark (GB10, sm_121a), one or two nodes.
# Every dependency is pinned; the image holds no model weights (mount the checkpoint at run time).
#
# Two images can be built from this file, on a Spark (aarch64):
#
#   docker build -t exacta:latest .                              (default target: "image-built")
#     The binary is compiled in the build stage, from src/, with the pinned CUDA and NCCL. Self-contained:
#     this is what deploy/compose.yml runs. Build it on both nodes from the same sources (the ranks
#     compare a hash of the sources at start-up).
#
#   docker build --target host-built -t exacta:dev .
#     The same run-time image without a binary and without NCCL: both are mounted at run time from the
#     host, where the binary was built with `make NCCL_DIR=...` (or the nvcc line in the Makefile):
#       docker run ... -v /path/to/build:/se:ro -e QE_ENGINE=/se/exacta -e LD_LIBRARY_PATH=/se/nccl \
#                  exacta:dev server
#     For development: a new binary needs no image build. The host-built binary needs glibc and
#     libstdc++ no newer than this image's (Ubuntu 24.04, as DGX OS 7).
#
# How the measurements of 2026-12-13 were run: image qengine:dev, built on 2026-12-10 from this file as it
# was then (single target, equivalent to "image-built"), with the binary under test, the host's NCCL
# directory and the server file mounted over the image's own as in the second command. The binary those
# runs measured was therefore host-built, not the one inside the image.

ARG CUDA_VERSION=13.0.1
ARG UBUNTU=ubuntu24.04

# ---- build stage: compiles the engine ---------------------------------------------------------
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
# libibverbs-dev: src/rdma.cuh (direct RDMA exchange between the two ranks) is always compiled in
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip libibverbs-dev && rm -rf /var/lib/apt/lists/*
# NCCL from NVIDIA's wheel (same library the reference vLLM image ships)
RUN pip install --no-cache-dir --break-system-packages --target /opt/nccl nvidia-nccl-cu13==2.31.2
ENV NCCL=/opt/nccl/nvidia/nccl
COPY src /src
WORKDIR /src
# Same compile line as the Makefile and as the measured binaries. QE_BUILD_ID: hash of the sources,
# compared between the ranks at start-up (both nodes must build the same sources).
RUN ln -sf libnccl.so.2 $NCCL/lib/libnccl.so && \
    ID=src-$(cat $(find . -name "*.cu" -o -name "*.cuh" -o -name "*.hpp" | LC_ALL=C sort) | sha256sum | cut -c1-16) && \
    nvcc -O3 -std=c++17 -arch=sm_121a --extended-lambda -I$NCCL/include -L$NCCL/lib -lnccl -libverbs \
         -DQE_BUILD_ID="\"$ID\"" -Xlinker -rpath=/opt/exacta/lib -o /exacta engine.cu

# ---- run-time base: everything but the binary and NCCL -----------------------------------------
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU} AS runtime
# libibverbs1 + ibverbs-providers: run-time side of the RDMA exchange (and of NCCL's own RoCE transport)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv libibverbs1 ibverbs-providers librdmacm1 curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY server/requirements.txt /opt/exacta/requirements.txt
RUN python3 -m venv /opt/exacta/venv && \
    /opt/exacta/venv/bin/pip install --no-cache-dir -r /opt/exacta/requirements.txt
COPY server/exacta_server.py server/qengine_server.py server/exacta_switch.py deploy/env.sh /opt/exacta/
# read by the engine beside its binary: the hot vocabulary of the draft head. In the image, hence the same for both ranks
COPY data/mtp_hot64.txt /opt/exacta/data/mtp_hot64.txt
RUN ln -s exacta /opt/qengine
# --chmod: the file may have lost its execute bit in a checkout or an archive made on another system
COPY --chmod=755 deploy/entrypoint.sh /opt/exacta/entrypoint.sh
ENV PATH=/opt/exacta:/opt/exacta/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/exacta/lib \
    PYTHONUNBUFFERED=1
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s CMD /opt/exacta/entrypoint.sh health
ENTRYPOINT ["/opt/exacta/entrypoint.sh"]
CMD ["server"]

# ---- host-built: binary and NCCL mounted from the host (see the top of this file) -------------
FROM runtime AS host-built

# ---- image-built (default): binary and NCCL from the build stage ------------------------------
FROM runtime AS image-built
COPY --from=build /opt/nccl/nvidia/nccl/lib/libnccl.so.2 /opt/exacta/lib/libnccl.so.2
COPY --from=build /exacta /opt/exacta/exacta
RUN ln -s exacta /opt/exacta/qengine
