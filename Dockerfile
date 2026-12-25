# Multi-stage production Dockerfile for llm-rs
# Build CPU image:  docker build --build-arg FEATURES="" -t llm-rs:cpu .
# Build CUDA image: docker build --build-arg FEATURES="--features cuda" -t llm-rs:cuda .

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS builder

ARG FEATURES="--features cuda"

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl build-essential pkg-config libssl-dev ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY . .

RUN cargo build --release -p llm-cli ${FEATURES} --bin llm-cli --bin run_model --bin run_ir

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libssl3 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/llm-cli /usr/local/bin/llm-cli
COPY --from=builder /app/target/release/run_model /usr/local/bin/run_model
COPY --from=builder /app/target/release/run_ir /usr/local/bin/run_ir

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

ENTRYPOINT ["/usr/local/bin/llm-cli"]
CMD ["--host", "0.0.0.0", "--port", "8080"]
