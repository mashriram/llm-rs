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

**Current release: `v2026.12.26`** ([download](https://mashriram.github.io/llm-rs/),
[what changed](https://github.com/mashriram/llm-rs/releases/latest)): models split
over several GGUF files, GGUF files without a separate tokenizer, blended
fine-tuning adapters, and the fixes of a full audit.

## Why `llm-rs`?

- **Models run with their own math, or not at all:**
  Loads GGUF and Hugging Face safetensors directly. For the families in
  [Which models run](#which-models-run) the graph is built from the weights and
  the settings in the file. For other Hugging Face models the engine traces the
  model's own code with `torch.export` to ATen IR (this step needs Python with
  PyTorch and Transformers, see [below](#models-the-engine-does-not-recognize)),
  fuses attention, products and norms into the same fast kernels, and compares
  the result with the model's own output before serving it. A model it cannot run
  correctly is refused, with the reason.
- **One hardware-aware codebase across CUDA, Metal, and CPU (x86 AVX2/AVX-512 & ARM64 NEON):**
  There is one build for each kind of hardware (CUDA, Metal, CPU).
  `HardwareProfile::get()` inspects live GPU VRAM / unified memory, system RAM,
  and CPU SIMD at startup and dispatches cleanly with zero silent degradation.
- **Single-stream & high-concurrency CUDA Graph engine:**
  Captures whole-graph decode steps (dense transformers, small-E MoE, multimodal
  VLMs, and fused ATen IR graphs) and piecewise CUDA graph segments around barrier
  ops (large-E MoE, CPU-offloaded PLE tables). Models with Mamba-2 or GatedDeltaNet
  layers decode without captured graphs.
- **Single native Rust binary (`llm`) — no Python needed to run it:**
  `llm serve`, `llm chat`, `llm run`, `llm pull`, `llm devices`, `llm bench`,
  and `llm graph` ship in one static-friendly CLI with an OpenAI-compatible HTTP
  server (Bearer auth, SSE streaming, `/health`, `/ready`, `/metrics`, graceful
  SIGTERM shutdown).

## Head-to-Head Comparison: `llm-rs` vs `llama.cpp` vs `vLLM`

Same machine (NVIDIA RTX 2000 Ada Laptop GPU, 8 GB, Linux), same day, same
checkpoint file, same HTTP client ([scripts/bench_engines.py](scripts/bench_engines.py)):
greedy, no penalties, exactly 128 output tokens per request, ~55-token prompts
with a unique prefix (no prefix-cache hits). Median of 3 runs after a warm-up,
2026-12-25. llama.cpp is the official CUDA build b13709 with flash attention
and its slot count set to each level; vLLM is 0.34.0. Aggregate output tok/s;
**bold** = faster by more than 3%.

**Quantized GGUF, `llm-rs` / `llama.cpp`:**

| Model | 1 request | 8 requests | 32 requests | Ratio at 32 |
|---|---:|---:|---:|---:|
| Qwen2-0.5B `Q4_K_M` | 275 / **305** | **1,429** / 1,045 | **3,690** / 1,909 | 1.93x |
| Granite-3.3-2B `Q4_K_M` | 75 / **88** | **425** / 400 | **1,013** / 552 | 1.84x |
| Qwen3.5-2B `Q4_K_M` (GatedDeltaNet) | 85 / **107** | 494 / 490 | **1,102** / 718 | 1.53x |
| Nemotron-3-Nano-4B `Q4_K_M` (Mamba-2) | 48 / **54** | **180** / 142 | **280** / 201 | 1.39x |
| Gemma-4-E2B `Q4_0` | 88 / **91** | **488** / 335 | **1,152** / 863 | 1.33x |
| Qwen3-4B `Q4_K_M` | 55 / 56 | 323 / **364** | **739** / 654 | 1.13x |

At 64 requests Qwen2-0.5B reaches **5,360** / 1,946 tok/s (2.75x).

**Larger than the GPU's memory** (Qwen1.5-MoE-A2.7B `Q4_K_S`, 8.2 GB, part of
the weights in system RAM, 32 output tokens), `llm-rs` / `llama.cpp`:
25 / **58** tok/s at 1 request, 59 / **176** at 8.

**Safetensors, `llm-rs` / `vLLM`:**

| Model | 1 request | 8 requests | 32 requests | 64 requests |
|---|---:|---:|---:|---:|
| Qwen2-0.5B `BF16` | 155 / **161** | 1,217 / **1,317** | 3,610 / **4,192** | 6,064 / **7,066** |
| Qwen2-1.5B `BF16` | 61 / 60 | 436 / **463** | 1,371 / **1,519** | 2,309 / **2,627** |
| Qwen2.5-1.5B `AWQ` | 137 / **143** | 1,013 / 994 | 2,551 / **2,932** | 3,296 / **3,880** |
| Qwen2-1.5B `GPTQ` | 137 / **144** | 1,017 / 1,014 | 2,528 / **2,945** | 3,306 / **3,914** |

**One image request** (672x672 PNG, time to the first token):

| Model | `llm-rs` | `llama.cpp` |
|---|---:|---:|
| Gemma-4-E2B | 110 ms | 112 ms |
| Qwen3.5-2B | 233 ms | 231 ms |

Granite Vision runs here in 310 ms, but is not compared: we encode one 384 px
view where the model's own processor also adds detail tiles, and this
llama.cpp build answers it with repeated digits.

**What this shows:**

- `llm-rs` is ahead of llama.cpp with many concurrent requests, on all six
  models at 32. At 8 it wins four, ties one and loses one (Qwen3-4B).
- llama.cpp is ahead for a single request on five of six models (by 3-26%)
  and level on the sixth.
- llama.cpp is 2.3-3x faster on a mixture-of-experts model that does not fit
  in GPU memory. This is our largest known gap.
- vLLM is ahead of `llm-rs` in throughput at 32 and 64 requests, by 11-18%,
  whatever the weight format. At 8 requests the 4-bit formats are level.
- Time to first token of one request is shorter here than on vLLM (9 vs 19 ms
  on Qwen2-0.5B, 23 vs 28 ms on Qwen2-1.5B, 13 vs 23 ms on AWQ).
- Images: level with llama.cpp to the first token; both encode the image at
  the same size. llama.cpp then generates faster for a single request.
- Single-request results move by about 6% between runs with the laptop's
  clocks.

Reproduce: start any engine's server, then
`python scripts/bench_engines.py --url http://127.0.0.1:PORT --name NAME --concurrency 1,8,32`.

**Architectural comparison:**

| Capability | `llm-rs` | `llama.cpp` | `vLLM` |
|---|---|---|---|
| **Runtime** | Single native Rust binary (`llm`); Python only to export architectures it does not recognize | C++ binary | Python + PyTorch + CUDA extensions |
| **Hardware** | CUDA, Metal, x86 AVX2/AVX-512, ARM64 NEON (one build per kind of GPU, or CPU only) | CUDA, Vulkan, Metal, CPU | Primarily NVIDIA/AMD datacenter GPUs |
| **New HF architecture onboarding** | Weight-driven native graph + `torch.export` ATen IR (runs by itself where Python and PyTorch are installed) + generic fusion | Hand-written C++ per model family | Hand-written Python per model family |
| **Paged KV + FlashAttention + Chunked Prefill** | ✅ Yes | Partial (continuous batching, no paged flash-attn) | ✅ Yes |
| **CUDA Graphs** | ✅ Whole-graph for dense models, image models' text and ATen IR; SSM and DeltaNet layers decode without | ✅ Yes | ✅ Yes |
| **OpenAI-compatible HTTP server** | ✅ Built-in (`llm serve`: auth, SSE, `/metrics`, SIGTERM) | ✅ Built-in | ✅ Built-in |

## Live-Verified Models & Benchmarks (RTX 2000 Ada Laptop GPU, 8 GB VRAM)

| Model | Architecture | Format | CUDA Graph Mode | Verified Result |
|---|---|---|---|---|
| **Qwen-0.5B** | Dense GQA Transformer | GGUF `Q4_K_M` | Whole-graph | **275 tok/s @1**, **1,429 @8**, **3,690 @32**, **5,360 @64** |
| **Qwen2-0.5B** | Dense GQA Transformer | HF `BF16` | Whole-graph | **155 tok/s @1**, **1,217 @8**, **3,610 @32**, **6,064 @64** |
| **Qwen2-0.5B (Universal ATen IR)** | Exported HF `torch.export` (0 per-model Rust) | HF + `graph.ir.json` | Whole-graph | **1,840+ tok/s @64** with auto-fused `PagedAttention` + `MatMul` + `RMSNorm` + `SiLU` |
| **Qwen2.5-1.5B-AWQ** | Dense GQA + AWQ INT4 | HF `AWQ` | Whole-graph | **137 tok/s @1**, **3,296 @64**, codes used as stored |
| **Qwen2-1.5B-GPTQ** | Dense GQA + GPTQ INT4 | HF `GPTQ` | Whole-graph | **137 tok/s @1**, **3,306 @64**, codes used as stored |
| **Qwen3-4B-Instruct** | 36-layer GQA + QK-Norm | GGUF `Q4_K_M` | Whole-graph | **55 tok/s @1**, **739 @32** |
| **Qwen3.5-2B** | 18-layer **GatedDeltaNet** + 6 Full Attention | GGUF `Q4_K_M` | Eager decode (`SsmStatePool`) | **85 tok/s @1**, **1,102 @32**; greedy text identical to llama.cpp on the checked prompt; images verified |
| **Nemotron-3-Nano-4B** | 23-layer **Mamba-2 SSM** + Attention | GGUF `Q4_K_M` | Eager decode, fixed GPU state pool | **48 tok/s @1**, **280 @32** |
| **Granite Vision 3.3 2B** | Multimodal VLM (`mmproj` VisionEncoder) | GGUF `Q4_K_M` + `F16` | Whole-graph (text decode) | Coherent text & image captioning |
| **Gemma-4-E2B** | **PLE + SWA + Shared KV + Vision + Audio** | GGUF `Q4_0` + `Q8_0` | Piecewise (719/720 ops) | **88 tok/s @1**, **1,152 @32**; images and audio verified |
| **TimesFM** | 515-op Time-Series Transformer | Declarative `graph.ir.json` | ATen/IR CUDA graph | Finite forecast tensors, zero model-specific Rust |

*Every other family listed under [Which models run](#which-models-run) is checked on small models with random weights, not on a released checkpoint, unless it says otherwise there.*

## Status at a glance

- **CPU** (x86 AVX2/AVX-512, ARM NEON): verified.
- **Metal** (Apple Silicon): verified, numerically matches CPU output.
- **CUDA** (NVIDIA): verified (RTX 2000 Ada, 8GB VRAM) with 32-token paged KV
  cache, fused FlashAttention, chunked prefill, whole-graph & piecewise CUDA
  Graph decode capture (see the comparison above).
- **Model families:** see [Which models run](#which-models-run) for what is
  supported, how it was checked, and what is refused.
- **Multimodal:** images on Granite Vision, Gemma-4 and Qwen3.5 (shapes,
  colours, positions, two images per prompt) and speech on Gemma-4 are
  verified on real checkpoints. Gemma-4 and Qwen3.5 see images at their own
  size and shape. Known limits: Granite Vision sees one 384 px square (no
  detail tiles), audio past 30 s is dropped with a warning, and models whose
  image tokens attend to each other in both directions (Gemma 3, the larger
  Gemma 4) are not supported with images.
- **Vulkan (`--features vulkan`):** real WGSL GPU compute shaders (`matmul`, `rmsnorm`, `silu`, `softmax`) in `llm-kernel` via `wgpu` — live-verified on GPU; full transformer serving path via Vulkan is in progress.

If you're deciding whether this is ready for your use case, read
`PROGRESS.md` and `CHANGELOG.md` before trusting a claim not repeated here —
this project's own convention is to log honestly, including regressions and
things that only real hardware testing (not unit tests) caught.

## Crate layout

| Crate | Role |
|---|---|
| `llm-core` | The engine: `LlmBackend` trait, model loaders (GGUF/safetensors/AWQ/GPTQ/MLX), the Candle-based backend (`backends/candle/`), hardware detection (`profile/`), tokenizer, sampler, chat templates. |
| `llm-scheduler` | Serving engine: paged KV-cache block allocator, prefix cache, continuous-batching scheduler, the `ServingEngine` background task. |
| `llm-cli` | CLI binaries and an Axum-based OpenAI-compatible HTTP server (SSE streaming). |
| `llm-cluster` | Tensor parallelism over TCP for `llm serve --tp-size` (see [Several GPUs or machines](#several-gpus-or-machines)). Its own `llm-cluster` program only keeps a list of the nodes that are up; it runs no inference. |
| `llm-kernel` | The compute kernels the engine runs: paged and compressed KV attention, quantized matrix products, mixture-of-experts, Mamba-2, GatedDeltaNet, sampling, for CUDA, Metal and CPU. |
| `llm-ffi` | C-ABI bindings for embedding llm-rs in non-Rust hosts. |
| `llm-py` | PyO3 Python bindings with a vLLM-style `LLM`/`generate()` API. Has its own `README.md`/build flow (see below). |
| `llm-tests` | Cross-crate integration/regression tests. |

### Where the kernels come from

Plain tensor operations run on Candle's CUDA, Metal and CPU backends. What
decides the speed of a model runs on `llm-kernel`'s own kernels, written for
each kind of hardware. CubeCL is not used: moving tensors between it and Candle
for each operation cost more than its kernels saved (`CHANGELOG.md`, "part 13").

## Supported model formats

- **GGUF** — F32, F16, BF16, Q4_0 to Q8_0 and the K-quants run as stored. The
  IQ formats (IQ1 to IQ4), ternary (TQ), one- and two-bit, MXFP4, NVFP4 and FP8
  blocks are read too, but converted at load to `Q5_K`, `Q6_K`, `Q8_0` or F16:
  they take more memory than the file's size suggests. A model split over several
  files (`...-00001-of-00003.gguf`) works like one file: name any of its parts.
  Without a `tokenizer.json` next to the file, the tokenizer inside it is used.
- **HF safetensors** — plain FP16/BF16/F32 checkpoints, plus ATen IR
  (`graph.ir.json`) for architectures the engine does not recognize.
- **AWQ, GPTQ, MLX, BitsAndBytes NF4, FP8 / compressed-tensors** — on CUDA, layers
  in 4-bit groups (AWQ, GPTQ) run on their codes as stored. Everything else is
  converted at load to a compact GGML format such as `Q4_0` or `Q8_0`, or kept
  dense where memory allows.

### Which models run

These families run from GGUF and from Hugging Face files (safetensors), except
where one is named:

| Family | Notes |
|---|---|
| Llama 2, 3 and models built like it (InternLM 3, Mellum, IQuest Coder, CWM) | |
| Mistral, Ministral, Mixtral | |
| Qwen 2, 2.5, 3, and their mixture-of-experts models | |
| Qwen 2-VL, 2.5-VL, 3-VL | text; images only where the vision part is recognized, otherwise images are refused |
| Qwen 3.5 | with images |
| Gemma 1, 2, 3, 4, VaultGemma | images and sound on Gemma 4; VaultGemma from Hugging Face files only |
| Phi 3, 4 | |
| OLMo 2, 3, OLMoE | |
| Granite 3, Granite Vision | |
| SmolLM 2, 3 | |
| ERNIE 4.5, EXAONE 4, Seed-OSS, StableLM, Arcee, Nemotron | |
| GLM 4, Helium | Hugging Face files only |
| StarCoder 2, Nemotron-3 Nano (Mamba-2) | GGUF |

How this is checked: tiny models of the families are compared, number by number,
with the logits of transformers or llama.cpp in every test run. Released models
of Qwen 2.5, 3 and 3.5, Gemma 3 and 4, SmolLM 3, OLMo 2, ERNIE 4.5, EXAONE 4,
Granite and Nemotron-3 Nano were also run.

**Refused, with the reason:** GPT-2, Falcon, Command R, Phi 2 and GPT-NeoX in
GGUF; DeepSeek V2 and V3, GPT-OSS, Llama 4, Gemma 3n, GLM 4 MoE, MiniMax,
Jamba, Falcon-H1, LFM 2, RWKV and plain Mamba; text diffusion and embedding
models. Several of these work from Hugging Face files through tracing, for example
Phi 2, OLMo 1, StarCoder 2, BitNet and Persimmon. GGUF files hold only weights and
no description of the math, so a GGUF file of an unknown family cannot be traced.

### Models the engine does not recognize

A Hugging Face model (safetensors) whose weight names are not recognized is
exported once: `llm` runs its exporter with the `python3` on your `PATH`
(`python` on Windows), which needs the packages `torch`, `transformers` and
`safetensors`. The result, `graph.ir.json`, is kept next to the model, and from
then on Python is not used. Without Python the model fails to load, with an
error that says what is missing. `LLM_USE_ATEN_IR=1` forces the export;
`python scripts/export_aten_ir.py text|vision|audio --model DIR` does it by hand.
Models in GGUF cannot be exported.

## Hardware detection

`HardwareProfile::get()` (`llm-core/src/profile/`) runs once at startup and
picks CUDA, Metal, or CPU based on what's actually present (GPU VRAM/unified
memory, system RAM, CPU core count and SIMD capability) — never a
compile-time-only choice. A missing kernel or unsupported combination is an
explicit error, never a silent fallback to a slower or different backend
(set `LLM_ALLOW_CPU_FALLBACK=1` to opt into a CPU fallback instead of erroring).

Useful environment variables (`0`, `false` or nothing leave a switch off):

| Variable | Effect |
|---|---|
| `LLM_FORCE_CUDA` / `LLM_FORCE_CPU` | Force backend selection, skipping auto-detection. |
| `LLM_EXPLICIT_DEQUANTIZE` | Same as `--explicit-dequantize`: dequantize GGUF weights eagerly instead of on-demand. |
| `LLM_USE_VRAM_EMBEDDINGS` | Same as `--use-vram-embeddings`: keep embedding tables on GPU instead of system RAM. |
| `LLM_KV_DTYPE` | KV-cache storage: `f16`, `q8`, `q4` or `auto` (default: the widest that fits the context, checked against exact predictions at load). |
| `LLM_IMAGE_MAX_TOKENS` | Most embeddings one image may take on models that see images at their own size. Lower is faster and uses less context. |
| `LLM_ALLOW_CPU_FALLBACK` | Run on the CPU, with a warning, when the GPU fails to start, instead of stopping with an error. |
| `LLM_PROFILE_STEP=1` | Print a per-operator-category timing breakdown for one forward pass (matmul/norm/rope/attention/...) — used throughout this project's own perf work. |

## Installing

The [download page](https://mashriram.github.io/llm-rs/) suggests the file for your system.

Linux and macOS (picks the CUDA build when it finds an NVIDIA GPU on x86_64 Linux):

```bash
curl -fsSL https://github.com/mashriram/llm-rs/releases/latest/download/install.sh | sh
```

[The latest release](https://github.com/mashriram/llm-rs/releases/latest) also has
`.deb`, `.rpm` and Arch packages, a macOS `.pkg`, and a Windows installer, with
the command for each. `.github/workflows/release.yml` builds them, installs each
one on its systems and runs a model with it; pushing a tag `vVERSION` publishes them.

Then open the web page:

```bash
llm ui --open
```

It downloads models from Hugging Face, loads one on the GPU or CPU, serves it at
`/v1`, and has a chat and the live metrics. Chats are kept in an SQLite file on
this machine. The page answers this machine only, and only a browser that opened
the address `llm ui` prints, which contains a key.

## Building from source by hardware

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
| **NVIDIA GPU (6–8 GB VRAM)** | `--features cuda` | GGUF `Q4_K_M` (0.5B–7B) or HF `BF16` (0.5B–3B) | CUDA Graphs & 32-token paged KV are ON by default. For long contexts use `llm serve --context TOKENS`: the cache is reserved at start and compressed as far as needed (128k tokens of Qwen3-4B fit in 8 GB). |
| **NVIDIA GPU (12–24+ GB VRAM)** | `--features cuda` | GGUF `Q4_K_M`/`Q8_0` (7B–32B) or HF `BF16`/`AWQ`/`GPTQ` | Pass `--use-vram-embeddings` for PLE models (e.g. Gemma-4) to unlock whole-graph CUDA capture. |
| **Apple Silicon (16–64+ GB Unified)** | `--features metal` | GGUF `Q4_K_M`/`Q8_0` or `mlx-community/*` safetensors | Unified memory lets large models (8B–32B+) run fully on Metal without PCIe transfers. |
| **x86_64 CPU (AVX2 / AVX-512)** | default (CPU) | GGUF `Q4_K_M` or `Q4_0` (0.5B–8B) | `RAYON_NUM_THREADS` auto-tunes to physical cores; keep models within ~70% of free RAM. |
| **ARM64 CPU (NEON — Pi / Graviton)** | default (CPU) | GGUF `Q4_0` / `Q4_K_M` (0.5B–3B) | Use `llm devices` to confirm `NEON=true` and available RAM before pulling. |
| **Any brand-new HF architecture** | any of the above | HF safetensors directory | Needs Python with PyTorch once, see [Models the engine does not recognize](#models-the-engine-does-not-recognize). |

`llm-py` (Python bindings) builds separately via `maturin` — see
`llm-py/README.md`.

## Quick start

All CLI operations are unified under the single `llm` binary (`target/release/llm`):

Download a model (public HF repos; picks a quant matching your detected hardware if you don't specify one):

```bash
llm pull Qwen/Qwen2.5-0.5B-Instruct-GGUF
```

Find, list and delete models. Every command below takes a name from `llm list` or a path:

```bash
llm search "qwen3 4b gguf"
llm list
llm rm Qwen3-4B-Q4_K_M.gguf
```

Do all of it in the browser instead. `llm ui` prints an address that contains the key to your page:

```bash
llm ui
```

Chat interactively (supports inline `/image <path>` and `/audio <path>` for multimodal models; the tokenizer is the `tokenizer.json` next to the model, else the one inside the GGUF file):

```bash
llm chat <path/to/model.gguf>
```

One-shot generation for scripting:

```bash
llm run <path/to/model.gguf> "Explain the theory of relativity in 2 sentences."
```

Run an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`, `/health`, `/ready`, `/metrics`):

```bash
LLM_API_KEY=<secret> llm serve <path/to/model.gguf> --port 8080
```

`--api-key` does the same, but other users of the machine can see a command
line. At most 1024 requests wait at once (`--max-waiting`); further ones get
status 429 and can be sent again later. Fields of a request the server does not
support are refused with status 400, not ignored. `/health` and `/ready` answer
503 with the reason when the engine cannot go on.

### Several GPUs or machines

`llm serve` can split a model over several GPUs or machines (tensor
parallelism). Start one process per rank; rank 0 answers the requests:

```bash
# rank 0, and the same with --tp-rank 1 for the second
llm serve MODEL --tp-size 2 --tp-rank 0 --tp-peers 127.0.0.1:29500,127.0.0.1:29501
```

- `--tp-peers` lists the address of every rank in order and is the same for all.
  Each rank uses the GPU with its own number unless `--gpu-id` says otherwise.
- Give every rank the same model file and the same options. Ranks that loaded
  another model, context or KV cache format are refused; two quantizations of
  one model are not told apart.
- Between machines, set the same secret `LLM_TP_KEY` on every rank and use a
  network you trust. The key keeps others from joining; the traffic itself is
  not encrypted.
- Adapters are loaded by every rank from the same path.
- If a rank fails a request, that request fails and the group goes on. If a rank
  is gone, all of them have to be started again.
- Models with Mamba-2 or GatedDeltaNet layers, and those that run from a
  `graph.ir.json`, cannot be split.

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

Subcommands share `--tokenizer <path>` (a `tokenizer.json`, or a GGUF file to take it from; only needed to override the model's own), `--mmproj <path>`, `--explicit-dequantize`, and `--use-vram-embeddings` where applicable.

### The page and the command line do the same

| On the page | In a terminal |
|---|---|
| Search and download a model | `llm search`, `llm pull` |
| Load with device, context, context precision, port, API key, network sharing | `llm serve --cpu --context --kv-cache --port --api-key --host` |
| Delete a model, measure its speed | `llm rm`, `llm bench` |
| Instructions, temperature, top-p, top-k, repetition penalty, answer length | `llm chat` options, or the same fields of an API request |
| Attach images and sound, or record your voice | `llm run --image FILE --audio FILE`, `/image` and `/audio` in `llm chat` |
| Choose fine-tuning adapters and blend them | `llm chat --adapter legal=0.7 --adapter french=0.3`, also for `llm run`; `llm serve --lora NAME=PATH --blend mix=legal:0.7,french:0.3` |
| Saved chats | `llm chats list`, `show`, `rm` |
| Tools for models (MCP) | `llm tools list`, `add`, `on`, `off`, `rm` |
| Metrics, this computer | `llm dashboard`, `llm devices` |

Under each answer: try again, copy, edit, and the earlier versions. Sampling
starts from the model's own `generation_config.json` where it has one.

Models marked `images` can see; some, such as Gemma-4, also hear. Attach, paste or
drop files on the chat. Large pictures are scaled to 2048 pixels and sound is
cut at 30 seconds, the longest a model takes; the page says so. Files are kept
with the chat in the same SQLite file.

Tools are not installed until you add one. A tool is an MCP server, either a
local program or a Streamable HTTP address, and the page asks before a model
uses it. Servers that need an OAuth sign-in are not supported yet. Local ones
run as programs with your rights, so add only those you trust.

### Watching a server

Open `http://HOST:PORT/dashboard` of a model server (`llm serve`) in a browser, or run
`llm dashboard --url http://HOST:PORT` in a terminal: throughput, requests, KV
cache, time to first token and memory, live. Prometheus can scrape `/metrics`.
With `--api-key`, both need the key: Prometheus sends it as a bearer token, a
browser asks for it as a password, and `llm dashboard` takes `--api-key`.
`scripts/soak.py` puts a running server under a mixed load and checks it.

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
