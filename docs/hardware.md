# Hardware and memory

When it starts, llm-rs looks at the GPU, processor and memory and chooses where to
run. `llm devices` shows what it found.

| Hardware | State |
|---|---|
| NVIDIA RTX 30 series and newer, Linux | Tested on an RTX 2000 Ada with 8 GB. Not yet tested on RTX 50 cards |
| Apple Silicon | GPU through Metal |
| Intel and AMD processors | AVX2 or better |
| ARM processors | NEON |
| AMD GPUs | Through Vulkan, on Linux and Windows. Tested on a Radeon 780M, the GPU inside a laptop processor; not yet on a separate Radeon card |
| Intel GPUs | Through Vulkan, on Linux and Windows. Not yet tested on one |
| Qualcomm Adreno GPUs | Through Vulkan, in Linux on the phone. Tested on an Adreno 735 |
| NVIDIA on Windows, and older than RTX 30 | Through Vulkan. For CUDA on Windows, [build from source](build.md) |
| Neural processors (NPU) | Not used yet |

If something cannot run on the chosen hardware it stops with an error. It does not
quietly use something slower. `--cpu` runs a model on the processor on purpose.

## GPUs through Vulkan

AMD, Intel and Adreno GPUs need only their normal driver. On Linux that is Mesa
(`mesa-vulkan-drivers`, on Arch `vulkan-radeon` or `vulkan-intel`). `llm devices` names the GPU it found.

The common text models (such as Llama, Qwen 2 and 3, Mistral) run whole on the GPU.
Others do not yet, among them models that see or hear. On a chip that shares
the computer's memory, llm-rs then uses the processor, which is faster there, and says
so when it loads the model. A separate card does the parts it can.

| Radeon 780M, Qwen3-4B Q4_K_M, a prompt of 700 tokens | Reads | Writes |
|---|---|---|
| GPU | 118 tokens/s | 14.9 tokens/s |
| Processor (Ryzen 9 PRO 7940HS) | 64 tokens/s | 9.7 tokens/s |

llama.cpp is still faster on the same GPU: 371 and 18.9. A weak GPU can be slower
than its processor: compare with `llm bench`, and choose with `--cpu`.

## Long conversations

The context, what the model remembers of the conversation, is kept in memory beside
the model. Reserve it at the start:

```bash
llm serve MODEL --context 131072
```

`--kv-cache auto` keeps it as exactly as fits and compresses it only as far as
needed; `full`, `int8` and `int4` choose by hand. 128k tokens of Qwen3-4B fit on an
8 GB GPU this way.

## Models larger than the GPU

What does not fit on the GPU stays in the computer's memory and runs on the
processor. A message at the start says how much.

## Settings

Useful environment variables (`0`, `false` or nothing leave a switch off):

| Variable | Effect |
|---|---|
| `LLM_FORCE_CUDA` / `LLM_FORCE_VULKAN` / `LLM_FORCE_CPU` | Force backend selection, skipping auto-detection. |
| `LLM_EXPLICIT_DEQUANTIZE` | Same as `--explicit-dequantize`: dequantize GGUF weights eagerly instead of on-demand. |
| `LLM_USE_VRAM_EMBEDDINGS` | Same as `--use-vram-embeddings`: keep embedding tables on GPU instead of system RAM. |
| `LLM_KV_DTYPE` | KV-cache storage: `f16`, `q8`, `q4` or `auto` (default: the widest that fits the context, checked against exact predictions at load). |
| `LLM_GUESS_TOKENS` | Most tokens to guess ahead from repeated text (default 16, `0`: none). See [Server and API](server.md#faster-answers-that-repeat-text). |
| `LLM_IMAGE_MAX_TOKENS` | Most embeddings one image may take on models that see images at their own size. Lower is faster and uses less context. |
| `LLM_ALLOW_CPU_FALLBACK` | Run on the CPU, with a warning, when the GPU fails to start, instead of stopping with an error. |
| `LLM_PROFILE_STEP=1` | Print a per-operator-category timing breakdown for one forward pass (matmul/norm/rope/attention/...) — used throughout this project's own perf work. |
