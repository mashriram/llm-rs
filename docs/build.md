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

`llm-py` has Python bindings, see [llm-py/README.md](../llm-py/README.md).

`llm-ffi` lets a program in C, or in any language that can call C, run models
inside itself without a server. The engine is the same Rust code.
[llm_rs.h](../llm-ffi/include/llm_rs.h) describes every function, and
[answer.c](../llm-ffi/examples/answer.c) is a complete program:

```bash
cargo build --release -p llm-ffi   # add --features cuda, metal or vulkan for a GPU
cc llm-ffi/examples/answer.c -Illm-ffi/include -Ltarget/release -lllm_ffi -o answer
LD_LIBRARY_PATH=target/release ./answer MODEL
```

- `default_request()` gives a request with the settings the model's makers
  recommend. Change top-k, the repetition penalty and the rest, then pass it to
  `send_request_with()`.
- `rule_kind` and `rule` hold the answer to a JSON Schema, regular expression,
  list of choices or grammar.
- `load_adapter()` loads a fine-tuning adapter; a request names one or a blend.
- When a function fails, `last_error()` says why.

Programs written for `send_request()` work unchanged.
