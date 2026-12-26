# Build from source

You need [Rust](https://rustup.rs), and the CUDA toolkit for NVIDIA GPUs or Xcode's
command line tools for Metal.

```bash
git clone https://github.com/mashriram/llm-rs && cd llm-rs

cargo build --release --features cuda  -p llm-cli --bin llm   # NVIDIA
cargo build --release --features metal -p llm-cli --bin llm   # Apple Silicon
cargo build --release                  -p llm-cli --bin llm   # processor only (add --features vulkan for AMD and Intel GPUs)
```

The program is `target/release/llm`. The first CUDA build takes a while because it
compiles the GPU kernels.

## Tests

```bash
cargo test --workspace --exclude llm-py
```

## Python and C

`llm-py` has Python bindings and `llm-ffi` a C interface. See
[llm-py/README.md](../llm-py/README.md).
