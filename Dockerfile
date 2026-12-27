# Image for one kind of hardware:
#   docker build -t llm-rs:cuda .                      NVIDIA GPUs
#   docker build --build-arg GPU=cpu -t llm-rs:cpu .   no GPU
# Neither needs a GPU to build. Run:
#   docker run --gpus all -p 8080:8080 -v /path/to/model-folder:/model:ro llm-rs:cuda

ARG GPU=cuda

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build-cuda
# As in the releases: machine code for the RTX 30 and 40 generations, and PTX,
# which the driver compiles for any newer GPU. Without these the build asks
# the GPU of the computer it runs on.
ENV FEATURES="--features cuda" CUDA_COMPUTE_CAP=80 NVCC_APPEND_FLAGS="-gencode=arch=compute_80,code=compute_80"
FROM ubuntu:22.04 AS build-cpu
ENV FEATURES=""

FROM build-${GPU} AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential cmake pkg-config libssl-dev ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"
WORKDIR /app
COPY . .
RUN cargo build --release --locked -p llm-cli ${FEATURES} --bin llm

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS run-cuda
FROM ubuntu:22.04 AS run-cpu

FROM run-${GPU}
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 llm
COPY --from=builder /app/target/release/llm /usr/local/bin/llm
USER llm
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1
ENTRYPOINT ["/usr/local/bin/llm"]
CMD ["serve", "/model", "--host", "0.0.0.0", "--port", "8080"]
