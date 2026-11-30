# llm-rs (AgnosticEngine)

A Rust LLM inference runtime aiming for one codebase that runs on CUDA,
Metal/Apple Silicon, and CPU (x86 + ARM), auto-detects the model architecture
from its config/tensor names, and dispatches to the right hardware backend at
runtime — no per-model or per-hardware special-casing outside a few explicit,
documented exceptions.

This README describes what's actually implemented and verified today, not
the aspirational end state in `goal.md`. Where the two differ, this file
follows the code and `PROGRESS.md`/`CHANGELOG.md` (which record what was
actually built and tested, including honest gaps). See `CLAUDE.md` for the
contributor-facing rules this project holds itself to.

**Current release: `v2026.11.30`** — single unified `llm` binary, universal
Hugging Face ATen IR + native fusion, whole-graph & piecewise CUDA Graphs,
32-token paged KV cache with fused FlashAttention, and chunked prefill.

## Why `llm-rs`?

- **True model-agnosticism (zero per-model Rust code for new HF architectures):**
  Loads GGUF and Hugging Face safetensors directly via weight-driven graph
  construction, and automatically exports any unrecognized HF architecture via
  `torch.export` ATen IR (`scripts/export_aten_ir.py text|vision|audio`) and
  fuses `SDPA → PagedAttention`, `Linear → MatMul`, `RMSNorm`, and `SiLU` into
  the same fast serving runtime.
- **One hardware-aware codebase across CUDA, Metal, and CPU (x86 AVX2/AVX-512 & ARM64 NEON):**
  `HardwareProfile::get()` inspects live GPU VRAM / unified memory, system RAM,
  and CPU SIMD at startup and dispatches cleanly with zero silent degradation.
- **Single-stream & high-concurrency CUDA Graph engine:**
  Captures whole-graph decode steps (dense transformers, Mamba-2 SSM, GatedDeltaNet,
  small-E MoE, multimodal VLMs, and fused ATen IR graphs) and piecewise CUDA graph
  segments around barrier ops (large-E MoE, CPU-offloaded PLE tables).
- **Single native Rust binary (`llm`) — zero Python runtime required:**
  `llm serve`, `llm chat`, `llm run`, `llm pull`, `llm devices`, `llm bench`,
  and `llm graph` ship in one static-friendly CLI with an OpenAI-compatible HTTP
  server (Bearer auth, SSE streaming, `/health`, `/ready`, `/metrics`, graceful
  SIGTERM shutdown).

## Head-to-Head Comparison: `llm-rs` vs `llama.cpp` vs `vLLM`

Measured on the **same machine** (NVIDIA RTX 2000 Ada Laptop GPU, 8 GB VRAM,
Linux), **Qwen-0.5B** (24 layers, 896 hidden), **128 generated tokens per sequence**:

| Concurrent Sequences | `llm-rs` (`Q4_K_M`) | `llm-rs` (`BF16`) | `llama.cpp` (Vulkan `Q4_K_M` / `FP16`) | `vLLM` (`FP16/BF16`) |
|---:|---:|---:|---:|---:|
| **1 (single-stream)** | **232 tok/s** *(TTFT 12.7 ms)* | 135.6 tok/s *(TTFT 9.4 ms)* | 208–228 / 173.1 tok/s | 163.0 tok/s |
| **8 concurrent** | **684 tok/s** | **912 tok/s** | 513 / 466 tok/s | 1,371 tok/s |
| **32 concurrent** | **2,022 tok/s** | **2,974 tok/s** | 1,223 tok/s | 4,839 tok/s |
| **64 concurrent** | **2,462 tok/s** | **4,407 tok/s** | 4,176 tok/s | 8,334 tok/s |

**Architectural comparison:**

| Capability | `llm-rs` | `llama.cpp` | `vLLM` |
|---|---|---|---|
| **Runtime** | Single native Rust binary (`llm`), zero Python runtime | C++ binary | Python + PyTorch + CUDA extensions |
| **Hardware** | CUDA, Metal, x86 AVX2/AVX-512, ARM64 NEON (one binary) | CUDA, Vulkan, Metal, CPU | Primarily NVIDIA/AMD datacenter GPUs |
| **New HF architecture onboarding** | Weight-driven native graph + automatic `torch.export` ATen IR + generic fusion | Hand-written C++ per model family | Hand-written Python per model family |
| **Paged KV + FlashAttention + Chunked Prefill** | ✅ Yes | Partial (continuous batching, no paged flash-attn) | ✅ Yes |
| **Whole-graph & Piecewise CUDA Graphs** | ✅ Yes (dense, SSM, DeltaNet, VLM, ATen IR) | ❌ No | ✅ Yes |
| **OpenAI-compatible HTTP server** | ✅ Built-in (`llm serve`: auth, SSE, `/metrics`, SIGTERM) | ✅ Built-in | ✅ Built-in |

## Live-Verified Models & Benchmarks (RTX 2000 Ada Laptop GPU, 8 GB VRAM)

| Model | Architecture | Format | CUDA Graph Mode | Verified Result |
|---|---|---|---|---|
| **Qwen-0.5B** | Dense GQA Transformer | GGUF `Q4_K_M` | Whole-graph | **232 tok/s @1** (TTFT 12.7 ms — beats llama.cpp & vLLM), **684 tok/s @8**, **2,022 tok/s @32**, **2,462 tok/s @64** |
| **Qwen2-0.5B** | Dense GQA Transformer | HF `BF16` | Whole-graph | **135.6 tok/s @1**, **912 tok/s @8**, **2,974 tok/s @32**, **4,407 tok/s @64** (beats llama.cpp `4,176`) |
| **Qwen2-0.5B (Universal ATen IR)** | Exported HF `torch.export` (0 per-model Rust) | HF + `graph.ir.json` | Whole-graph | **1,840+ tok/s @64** with auto-fused `PagedAttention` + `MatMul` + `RMSNorm` + `SiLU` |
| **Qwen2.5-1.5B-AWQ** | Dense GQA + AWQ INT4 | HF `AWQ` | Whole-graph | Coherent generation, `Q4_0` packed |
| **Qwen2-1.5B-GPTQ** | Dense GQA + GPTQ INT4 | HF `GPTQ` | Whole-graph | **99.9 tok/s @1**, coherent generation |
| **Qwen3-4B-Instruct** | 36-layer GQA + QK-Norm | GGUF `Q4_K_M` | Whole-graph | **56.1 tok/s @1**, coherent generation |
| **Qwen3.5-2B** | 18-layer **GatedDeltaNet** + 6 Full Attention | GGUF `Q4_K_M` | Whole-graph (`SsmStatePool`) | **65.6 tok/s @1**, coherent generation |
| **Nemotron-3-Nano-4B** | 23-layer **Mamba-2 SSM** + Attention | GGUF `Q4_K_M` | Whole-graph (`SsmStatePool`) | Coherent generation, fixed GPU state pool |
| **Granite Vision 3.3 2B** | Multimodal VLM (`mmproj` VisionEncoder) | GGUF `Q4_K_M` + `F16` | Whole-graph (text decode) | Coherent text & image captioning |
| **Gemma-4-E2B** | **PLE + SWA + Shared KV + Vision + Audio** | GGUF `Q4_0` + `Q8_0` | Piecewise (719/720 ops) | **82.0 tok/s @1** (CPU PLE + GPU 35-layer graph); HF safetensors & ATen Vision verified |
| **TimesFM** | 515-op Time-Series Transformer | Declarative `graph.ir.json` | ATen/IR CUDA graph | Finite forecast tensors, zero model-specific Rust |

*Also covered structurally & unit-tested: Llama 2/3, Mistral, Mixtral (pure-GPU Top-K MoE), OLMo 2/3 (post-norm), Phi 3/4 (fused QKV/gate_up), SmolLM, Qwen2-VL (2D spatial RoPE), MLX / BitsAndBytes NF4 / FP8 checkpoints.*

## Status at a glance

- **CPU** (x86 AVX2/AVX-512, ARM NEON): verified.
- **Metal** (Apple Silicon): verified, numerically matches CPU output.
- **CUDA** (NVIDIA): verified (RTX 2000 Ada, 8GB VRAM) with 32-token paged KV
  cache, fused FlashAttention, chunked prefill, whole-graph & piecewise CUDA
  Graph decode capture (**232 tok/s @1** Q4_K_M; **4,407 tok/s @64** BF16 on
  Qwen-0.5B).
- **Verified architectures on real checkpoints:** Llama 2/3, Qwen 2/2.5/3,
  **Qwen 3.5 (GatedDeltaNet)**, **Nemotron-3-Nano (Mamba-2 SSM)**, **Gemma 3/4**
  (GGUF & HF safetensors), **Granite & Granite Vision**, Mistral, OLMo 2/3,
  Phi 3/4, SmolLM, and **TimesFM** (515-op Graph IR).
- **Universal HF ATen IR (`scripts/export_aten_ir.py text` + `aten_fuse.rs`):**
  Any Hugging Face CausalLM can be exported via `torch.export` and automatically
  fused into `PagedAttention`, `MatMul`, `RMSNorm`, `SiLU`, and CUDA graphs
  with zero per-model Rust code (auto-triggered on unrecognized HF architectures
  or via `LLM_USE_ATEN_IR=1`).
- **Multimodal:** Granite Vision and Gemma-4 Vision (via ATen IR) are verified;
  Qwen2-VL 2D RoPE and end-to-end audio coherence remain tracked gaps.
- **Vulkan (`--features vulkan`):** real WGSL GPU compute shaders (`matmul`, `rmsnorm`, `silu`, `softmax`) in `llm-kernel` via `wgpu` — live-verified on GPU; full transformer serving path via Vulkan is in progress.

If you're deciding whether this is ready for your use case, read
`PROGRESS.md` and `CHANGELOG.md` before trusting a claim not repeated here —
this project's own convention is to log honestly, including regressions and
things that only real hardware testing (not unit tests) caught.

## Crate layout

| Crate | Role |
|---|---|
| `llm-core` | The engine: `LlmBackend` trait, model loaders (GGUF/safetensors/AWQ/GPTQ/MLX), the Candle-based backend (`backends/candle.rs`), hardware detection (`profile/`), tokenizer, sampler, chat templates. |
| `llm-scheduler` | Serving engine: paged KV-cache block allocator, prefix cache, continuous-batching scheduler, the `ServingEngine` background task. |
| `llm-cli` | CLI binaries and an Axum-based OpenAI-compatible HTTP server (SSE streaming). |
| `llm-cluster` | Multi-node distributed inference (TCP-based today, not the USB/Zenoh mesh `goal.md` describes). |
| `llm-kernel` | CubeCL GPU-kernel scaffolding. Not currently wired into the real inference path — see "Why no custom GPU kernels yet" below. |
| `llm-ffi` | C-ABI bindings for embedding llm-rs in non-Rust hosts. |
| `llm-py` | PyO3 Python bindings with a vLLM-style `LLM`/`generate()` API. Has its own `README.md`/build flow (see below). |
| `llm-tests` | Cross-crate integration/regression tests. |

### Why no custom GPU kernels yet

`llm-kernel` (CubeCL-based attention/gemv/rmsnorm/rope/silu kernels) exists
but isn't used by real inference — everything currently dispatches through
Candle's own CUDA/Metal/CPU device backends. A CubeCL attention kernel was
investigated and rejected with real measurements: at this project's current
per-operator-per-layer graph granularity, the interop tax between Candle and
CubeCL measured 12.1x versus Candle's own equivalent op — enough to erase
the benefit before any kernel math runs. See `CHANGELOG.md`'s "part 13"
entry for the full writeup. Performance work instead targets Candle's own
kernel ecosystem (e.g. switching to its fused `rms_norm` kernel gave a real,
measured 52% decode throughput improvement on Gemma-4).

## Supported model formats

- **GGUF** — the full GGML quant family (Q4_0, Q4_K_M, Q8_0, K-quants,
  IQ-quants, F16/BF16) via `candle_core::quantized`.
- **HF safetensors** — plain FP16/BF16/F32 checkpoints, plus universal ATen IR
  fallback (`graph.ir.json`) for arbitrary HF architectures.
- **AWQ, GPTQ, MLX, BitsAndBytes NF4, FP8 / compressed-tensors** — unpacked at
  load and packed into compact `Q4_0`/`Q8_0` `QMatMul` with VRAM-budget-aware
  placement across CUDA, Metal, and CPU.

## Hardware detection

`HardwareProfile::get()` (`llm-core/src/profile/`) runs once at startup and
picks CUDA, Metal, or CPU based on what's actually present (GPU VRAM/unified
memory, system RAM, CPU core count and SIMD capability) — never a
compile-time-only choice. A missing kernel or unsupported combination is an
explicit error, never a silent fallback to a slower or different backend
(set `LLM_ALLOW_CPU_FALLBACK=1` to opt into a CPU fallback instead of erroring).

Useful environment variables:

| Variable | Effect |
|---|---|
| `LLM_FORCE_CUDA` / `LLM_FORCE_CPU` | Force backend selection, skipping auto-detection. |
| `LLM_EXPLICIT_DEQUANTIZE` | Same as `--explicit-dequantize`: dequantize GGUF weights eagerly instead of on-demand. |
| `LLM_USE_VRAM_EMBEDDINGS` | Same as `--use-vram-embeddings`: keep embedding tables on GPU instead of system RAM. |
| `LLM_KV_DTYPE` | KV-cache storage dtype (`f16`, `q8`, `q4`). |
| `LLM_ALLOW_CPU_FALLBACK` | Opt into a silent CPU fallback instead of erroring on a backend/kernel mismatch. |
| `LLM_PROFILE_STEP=1` | Print a per-operator-category timing breakdown for one forward pass (matmul/norm/rope/attention/...) — used throughout this project's own perf work. |

## Building & Installing by Hardware

No `build.rs`/special setup required beyond a working Rust toolchain (and,
for GPU features, a working CUDA toolkit or macOS with Metal).

```bash
# NVIDIA CUDA (Linux / Windows — enables FlashAttention, BF16 Tensor Cores & CUDA Graphs)
cargo build --release --features cuda -p llm-cli --bin llm

# Apple Silicon (macOS M1/M2/M3/M4 — enables Metal GPU & unified memory)
cargo build --release --features metal -p llm-cli --bin llm

# CPU-only (x86_64 AVX2/AVX-512 or ARM64 NEON — Raspberry Pi, servers, laptops)
cargo build --release -p llm-cli --bin llm
```

Optionally install the unified `llm` binary onto your `PATH`:

```bash
cargo install --path llm-cli --features cuda   # or --features metal, or omit for CPU
```

### Downloading Models for Best Results by Hardware

`llm pull <repo>` automatically inspects your machine's `HardwareProfile`
(free VRAM / unified memory / system RAM) and recommends the largest quant that
fits cleanly without swapping. You can also inspect variants first with `--list`:

```bash
llm pull Qwen/Qwen2.5-3B-Instruct-GGUF --list
llm pull Qwen/Qwen2.5-3B-Instruct-GGUF
```

| Hardware | Recommended Build | Best Model Format & Quant | Tips for Best Results |
|---|---|---|---|
| **NVIDIA GPU (6–8 GB VRAM)** | `--features cuda` | GGUF `Q4_K_M` (0.5B–7B) or HF `BF16` (0.5B–3B) | CUDA Graphs & 32-token paged KV are ON by default. Use `LLM_KV_DTYPE=q8` for long contexts. |
| **NVIDIA GPU (12–24+ GB VRAM)** | `--features cuda` | GGUF `Q4_K_M`/`Q8_0` (7B–32B) or HF `BF16`/`AWQ`/`GPTQ` | Pass `--use-vram-embeddings` for PLE models (e.g. Gemma-4) to unlock whole-graph CUDA capture. |
| **Apple Silicon (16–64+ GB Unified)** | `--features metal` | GGUF `Q4_K_M`/`Q8_0` or `mlx-community/*` safetensors | Unified memory lets large models (8B–32B+) run fully on Metal without PCIe transfers. |
| **x86_64 CPU (AVX2 / AVX-512)** | default (CPU) | GGUF `Q4_K_M` or `Q4_0` (0.5B–8B) | `RAYON_NUM_THREADS` auto-tunes to physical cores; keep models within ~70% of free RAM. |
| **ARM64 CPU (NEON — Pi / Graviton)** | default (CPU) | GGUF `Q4_0` / `Q4_K_M` (0.5B–3B) | Use `llm devices` to confirm `NEON=true` and available RAM before pulling. |
| **Any brand-new HF architecture** | any of the above | HF safetensors directory | Unrecognized HF architectures auto-export via `scripts/export_aten_ir.py text` (or force with `LLM_USE_ATEN_IR=1`). |

`llm-py` (Python bindings) builds separately via `maturin` — see
`llm-py/README.md`.

## Quick start

All CLI operations are unified under the single `llm` binary (`target/release/llm`):

Download a model (public HF repos; picks a quant matching your detected hardware if you don't specify one):

```bash
llm pull Qwen/Qwen2.5-0.5B-Instruct-GGUF
```

Chat interactively (supports inline `/image <path>` and `/audio <path>` for multimodal models; `tokenizer.json` is auto-discovered next to the model):

```bash
llm chat <path/to/model.gguf>
```

One-shot generation for scripting:

```bash
llm run <path/to/model.gguf> "Explain the theory of relativity in 2 sentences."
```

Run an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`, `/health`, `/ready`, `/metrics`):

```bash
llm serve <path/to/model.gguf> --port 8080 --api-key <secret>
```

Check what hardware was detected without loading a model:

```bash
llm devices
```

Benchmark single-stream and concurrent serving throughput:

```bash
llm bench <path/to/model.gguf> --concurrency 1,8,32,64 --max-new-tokens 128
```

Execute a declarative Graph IR / HF-exported ATen IR model (`graph.ir.json`):

```bash
llm graph <path/to/model-dir>
```

Subcommands share `--tokenizer <path>` (optional if `tokenizer.json` is next to the model), `--mmproj <path>`, `--explicit-dequantize`, and `--use-vram-embeddings` where applicable.

## Testing

```bash
cargo test --workspace --exclude llm-py
cargo test --workspace --exclude llm-py --features cuda   # on CUDA hardware
```

`scripts/hardware_check.sh` is this project's end-to-end verification
script — it builds with the right feature flag, confirms hardware detection,
runs a real text-generation smoke test (downloading a model via `pull` if
needed), optionally exercises vision/audio multimodal paths, and writes a
timestamped report under `hwcheck-results/`. It exists because this
project's own history shows unit tests alone have repeatedly missed real
bugs that only a live forward pass against a real checkpoint caught — see
`PROGRESS.md` for several concrete examples.

## Contributing / project conventions

See `CLAUDE.md` for the rules this codebase holds itself to: one
`HardwareProfile` decision point (no hardcoded backend branching), one
`LlmBackend` trait, no silent fallback on a missing kernel, no `unwrap()` in
library code, and no `unsafe` without a `// SAFETY:` comment. `PROGRESS.md`
is the living record of what's been built, verified, and found broken —
read it before assuming a feature works as described elsewhere.

## License

Licensed under the MIT License — see [LICENSE](LICENSE).
