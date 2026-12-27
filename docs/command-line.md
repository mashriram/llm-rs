# Command line

`llm COMMAND --help` prints the same. `MODEL` is a name from `llm list`, or the path
of a GGUF file or a Hugging Face folder.

<!-- Made by scripts/gen_cli_docs.py: change the program's help, not this file. -->

## llm serve

Start the OpenAI-compatible HTTP inference server (/v1/chat/completions, /health, /ready, /metrics).

```
llm serve [OPTIONS] <MODEL>
```

| Argument | |
|---|---|
| `<MODEL>` | Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder |

| Option | |
|---|---|
| `--host <HOST>` | Address or host name of the interface to listen on [default: 127.0.0.1] |
| `-p, --port <PORT>` | TCP port to listen on [default: 8080] |
| `--tokenizer <TOKENIZER_PATH>` | A tokenizer.json, or a GGUF file to take the tokenizer from. Default: the one next to MODEL, else the one inside it |
| `--block-pool-size <BLOCK_POOL_SIZE>` | Number of KV-cache blocks to preallocate in the scheduler pool [default: 1024] |
| `--context <CONTEXT>` | Tokens of context to make room for, over all running requests (e.g. 131072). Sets the block pool and, unless LLM_KV_DTYPE says otherwise, picks the widest KV format that fits this device's free memory |
| `--draft <auto\|off\|MODEL>` | Small model that writes ahead, for faster answers: a name or path, or `auto` to look for one on this computer. Takes extra memory, and is used only while it is measured to be the fastest way [default: off] |
| `--guess-tokens <GUESS_TOKENS>` | Most tokens to guess ahead from repeated text and check in one step; 0 turns guessing off. Used only while it is faster |
| `--max-tokens-limit <MAX_TOKENS_LIMIT>` | Reject (400 Bad Request) any request whose `max_tokens` exceeds this limit [default: 4096] |
| `--max-body-bytes <MAX_BODY_BYTES>` | Reject request bodies larger than this many bytes [default: 8388608] |
| `--explicit-dequantize` | Explicit dequantize mode (slower, uses F16 weights) |
| `--use-vram-embeddings` | Force embedding tables to VRAM (GPU) instead of CPU system RAM |
| `--mmproj <MMPROJ_PATH>` | Explicit path to multimodal projector (mmproj) GGUF file |
| `--api-key <API_KEY>` | API key required on /v1/*, /metrics and the dashboard. A browser asks for it as a password. Better set as LLM_API_KEY: other users of this computer can see a program's arguments |
| `--max-waiting <MAX_WAITING>` | Requests that may wait for their turn; more get 429 Too Many Requests [default: 1024] |
| `--request-timeout-secs <REQUEST_TIMEOUT_SECS>` | Per-request generation timeout in seconds (default: 300) [default: 300] |
| `--tp-size <TP_SIZE>` | Tensor-parallel world size (number of GPUs/ranks; default: 1) [default: 1] |
| `--tp-rank <TP_RANK>` | Tensor-parallel rank of this server process in `0..tp_size` (default: 0) [default: 0] |
| `--tp-peers <TP_PEERS>` | Comma-separated `host:port` ring addresses for all `tp_size` ranks (required when `--tp-size > 1`, e.g. `127.0.0.1:29500,127.0.0.1:29501`). Give every rank the same model and options. Between machines, set the same secret LLM_TP_KEY on each and use a network you trust: the traffic is not encrypted |
| `--gpu-id <GPU_ID>` | Explicit CUDA GPU ordinal to bind this rank to (defaults to `--tp-rank`) |
| `--lora <NAME=PATH>` | Fine-tuning adapter to serve, as NAME=PATH (PEFT directory or llama.cpp LoRA .gguf); repeatable. Requests select it with `"model": "NAME"` |
| `--blend <NAME=ADAPTER:WEIGHT,...>` | Blend of `--lora` adapters with their weights, chosen like an adapter: `--blend legal-fr=legal:0.7,french:0.3`. Repeatable |
| `--lora-dir <LORA_DIR>` | Directory clients may load adapters from at run time through `POST /v1/load_lora_adapter` (disabled when unset) |
| `--kv-cache <KV_CACHE>` | How exactly the context is kept in GPU memory; smaller types hold a longer one. `auto` picks what the model tolerates [possible values: auto, full, int8, int4] |
| `--cpu` | Run on the CPU even if there is a GPU |

## llm chat

Start an interactive multi-turn chat session (supports /image and /audio).

```
llm chat [OPTIONS] <MODEL>
```

| Argument | |
|---|---|
| `<MODEL>` | Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder |

| Option | |
|---|---|
| `--tokenizer <TOKENIZER_PATH>` | A tokenizer.json, or a GGUF file to take the tokenizer from. Default: the one next to MODEL, else the one inside it |
| `--temperature <TEMPERATURE>` | Sampling temperature (0.0 = greedy). Default: what the model's makers recommend |
| `--top-p <TOP_P>` | Top-p nucleus sampling. Default: what the model's makers recommend |
| `--top-k <TOP_K>` | Draw from the K likeliest tokens only (0 = off). Default: what the model's makers recommend |
| `-n, --max-new-tokens <MAX_NEW_TOKENS>` | Maximum new tokens per response [default: 512] |
| `--repetition-penalty <REPETITION_PENALTY>` | Repetition penalty. Default: what the model's makers recommend |
| `--explicit-dequantize` | Explicit dequantize mode (slower, uses F16 weights) |
| `--use-vram-embeddings` | Force embedding tables to VRAM (GPU) instead of CPU system RAM |
| `--mmproj <MMPROJ_PATH>` | Explicit path to multimodal projector (mmproj) GGUF file |
| `--adapter <ADAPTER[=WEIGHT]>` | Fine-tuning adapter to use, by name (see `llm list`) or path, with a weight if it is not 1: `--adapter legal=0.7 --adapter french=0.3` |
| `--system-prompt <SYSTEM_PROMPT>` | System prompt (optional) |

## llm run

Run a single prompt and print the response with throughput statistics.

```
llm run [OPTIONS] <MODEL> [PROMPT]
```

| Argument | |
|---|---|
| `<MODEL>` | Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder |
| `[PROMPT]` | Prompt text (can also be passed via --prompt / -p) |

| Option | |
|---|---|
| `-p, --prompt <PROMPT>` | Prompt text (overrides positional PROMPT if given) |
| `--tokenizer <TOKENIZER_PATH>` | A tokenizer.json, or a GGUF file to take the tokenizer from. Default: the one next to MODEL, else the one inside it |
| `--temperature <TEMPERATURE>` | Sampling temperature (0.0 = greedy) [default: 0] |
| `--top-p <TOP_P>` | Top-p nucleus sampling [default: 1] |
| `--repetition-penalty <REPETITION_PENALTY>` | Repetition penalty (1.0 = disabled) [default: 1] |
| `--explicit-dequantize` | Explicit dequantize mode (slower, uses F16 weights) |
| `--use-vram-embeddings` | Force embedding tables to VRAM (GPU) instead of CPU system RAM |
| `--mmproj <MMPROJ_PATH>` | Explicit path to multimodal projector (mmproj) GGUF file |
| `--image <FILE>` | Image to show the model (JPEG or PNG). Repeatable |
| `--audio <FILE>` | Clip for the model to hear (WAV, MP3 or M4A, up to 30 s). Repeatable |
| `--adapter <ADAPTER[=WEIGHT]>` | Fine-tuning adapter to use, by name (see `llm list`) or path, with a weight if it is not 1: `--adapter legal=0.7 --adapter french=0.3` |
| `--draft <auto\|off\|MODEL>` | Small model that writes ahead, for faster answers: a name or path, or `auto` to look for one on this computer. Takes extra memory, and is used only while it is measured to be the fastest way [default: off] |
| `--json-schema <JSON\|FILE>` | Answer with JSON that fits this schema (the schema itself or its file) |
| `--grammar-file <FILE>` | Answer with text that this grammar allows (GBNF, as in llama.cpp) |
| `-n, --max-new-tokens <MAX_NEW_TOKENS>` | Maximum number of tokens to generate [default: 128] |

## llm pull

Download a model from the Hugging Face Hub with hardware-aware quant selection.

```
llm pull [OPTIONS] <MODEL>
```

| Argument | |
|---|---|
| `<MODEL>` | Model to download: either "owner/repo" (e.g. Qwen/Qwen2.5-0.5B-Instruct-GGUF) or a bare search term (e.g. "qwen2.5 0.5b instruct gguf") |

| Option | |
|---|---|
| `--quant <QUANT>` | Quant/file to download by exact filename (skip the auto-recommended choice). Use --list first to see exact names |
| `--list` | Only list available variants and the hardware-based recommendation; don't download anything |
| `-o, --output-dir <OUTPUT_DIR>` | Directory to download into. Default: a folder named after the repo, in `models` here if that exists, else in the user's data folder |
| `--models-dir <MODELS_DIR>` | Folder with models to make the model's own folder in, instead of the default one |
| `--force` | Re-download even if the target file already exists with the right size |
| `--pick <PICK>` | When `model` resolves to multiple search results, pick the Nth (0-indexed) instead of the top match [default: 0] |

## llm list

List the models and adapters on this computer.

```
llm list [OPTIONS]
```

| Option | |
|---|---|
| `--models-dir <MODELS_DIRS>` | Folder with models. Repeatable. Default: `models` here if it exists, else the user's data folder |

## llm rm

Delete a model from this computer.

```
llm rm [OPTIONS] <MODEL>
```

| Argument | |
|---|---|
| `<MODEL>` | Name of the model, as `llm list` shows it |

| Option | |
|---|---|
| `-y, --yes` | Do not ask first |
| `--models-dir <MODELS_DIRS>` | Folder with models. Repeatable. Default: `models` here if it exists, else the user's data folder |

## llm search

Search Hugging Face for models.

```
llm search <TEXT>
```

## llm chats

List, print or delete the chats saved by `llm ui`.

```
llm chats [OPTIONS] <COMMAND>
```

| Command | |
|---|---|
| `list` | List saved chats, newest first |
| `show` | Print one chat |
| `rm` | Delete one chat |

| Option | |
|---|---|
| `--file <FILE>` | SQLite file with the chats (default: the user's data folder) |

## llm chats list

List saved chats, newest first.

```
llm chats list [OPTIONS]
```

| Option | |
|---|---|
| `--file <FILE>` | SQLite file with the chats (default: the user's data folder) |

## llm chats show

Print one chat.

```
llm chats show [OPTIONS] <ID>
```

| Option | |
|---|---|
| `--file <FILE>` | SQLite file with the chats (default: the user's data folder) |

## llm chats rm

Delete one chat.

```
llm chats rm [OPTIONS] <ID>
```

| Option | |
|---|---|
| `--file <FILE>` | SQLite file with the chats (default: the user's data folder) |

## llm tools

List, add or remove the tools models can use in `llm ui`.

```
llm tools <COMMAND>
```

| Command | |
|---|---|
| `list` | List the tools added, and those that can be |
| `add` | Add a tool from the list |
| `on` | Turn a tool on |
| `off` | Turn a tool off |
| `rm` | Remove a tool |

## llm tools list

List the tools added, and those that can be.

```
llm tools list
```

## llm tools add

Add a tool from the list.

```
llm tools add [OPTIONS] <ID>
```

| Option | |
|---|---|
| `--folder <FOLDER>` | Folder the tool may use, for those that need one |

## llm tools on

Turn a tool on.

```
llm tools on <ID>
```

## llm tools off

Turn a tool off.

```
llm tools off <ID>
```

## llm tools rm

Remove a tool.

```
llm tools rm <ID>
```

## llm devices

Detect and display this machine's hardware profile (CUDA, Metal, CPU SIMD, RAM, VRAM).

```
llm devices
```

## llm update

Get the newest release of llm-rs.

```
llm update [OPTIONS]
```

| Option | |
|---|---|
| `--check` | Only say whether there is a newer release |
| `--to <VERSION>` | Install this release, also an older one, such as v2026.12.26 |

## llm bench

Benchmark single-stream and concurrent throughput on a real model.

```
llm bench [OPTIONS] <MODEL>
```

| Argument | |
|---|---|
| `<MODEL>` | Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder |

| Option | |
|---|---|
| `--tokenizer <TOKENIZER_PATH>` | A tokenizer.json, or a GGUF file to take the tokenizer from. Default: the one next to MODEL, else the one inside it |
| `--temperature <TEMPERATURE>` | Sampling temperature (0.0 = greedy) [default: 0] |
| `--top-p <TOP_P>` | Top-p nucleus sampling [default: 1] |
| `--top-k <TOP_K>` | Top-k sampling (0 = disabled) [default: 0] |
| `--repetition-penalty <REPETITION_PENALTY>` | Repetition penalty (1.0 = disabled) [default: 1] |
| `-p, --prompt <PROMPT>` | Prompt text used for every request in the benchmark [default: "Explain the theory of relativity in 2 sentences."] |
| `-n, --max-new-tokens <MAX_NEW_TOKENS>` | Maximum new tokens per sequence [default: 128] |
| `-c, --concurrency <CONCURRENCY>` | Comma-separated concurrency levels to benchmark, e.g. "1,8,32,64" [default: 1,8,32,64] |
| `--ignore-eos` | Generate exactly `--max-new-tokens` per sequence, ignoring EOS, so every level measures the same amount of work |
| `--blocks-per-seq <BLOCKS_PER_SEQ>` | KV-cache blocks allocated per concurrent sequence [default: 64] |
| `--explicit-dequantize` | Explicit dequantize mode (slower, uses F16 weights) |
| `--use-vram-embeddings` | Force embedding tables to VRAM (GPU) instead of CPU system RAM |
| `--mmproj <MMPROJ_PATH>` | Explicit path to multimodal projector (mmproj) GGUF file |

## llm dashboard

Watch a running server: throughput, requests, KV cache, memory (also in a browser at /dashboard).

```
llm dashboard [OPTIONS]
```

| Option | |
|---|---|
| `--url <URL>` | Address of the server [default: http://127.0.0.1:8080] |
| `--api-key <API_KEY>` | The server's API key, if it has one (also reads LLM_API_KEY) |

## llm ui

Open a local web page to download, load, serve, chat with and watch models.

```
llm ui [OPTIONS]
```

| Option | |
|---|---|
| `--models-dir <MODELS_DIRS>` | Folder with models; downloads go to the first one. Repeatable. Default: `models` here if it exists, else the user's data folder |
| `-p, --port <PORT>` | TCP port on this machine [default: 8090] |
| `--chats <CHATS>` | SQLite file chats are kept in, next to `mcp.json` with the tools (default: the user's data folder) |
| `--open` | Open the page in the default browser |

## llm graph

Execute any declarative Graph IR or HF-exported ATen IR model (graph.ir.json).

```
llm graph [OPTIONS] <MODEL_DIR>
```

| Argument | |
|---|---|
| `<MODEL_DIR>` | Model directory containing `graph.ir.json` and `.safetensors` weights |

| Option | |
|---|---|
| `--ir-path <IR_PATH>` | Optional explicit path to `graph.ir.json` (defaults to `<MODEL_DIR>/graph.ir.json`) |
| `--check <CHECK>` | Optional reference safetensors file (e.g. `vision.ir.check.safetensors`) containing input tensors and reference outputs to verify numerical accuracy against HF/PyTorch |
| `--check-atol <CHECK_ATOL>` | Maximum allowed absolute error when `--check` is provided (default: 1e-2) [default: 0.01] |
| `--num-patches <NUM_PATCHES>` | Number of input patches for TimesFM demo forecast (default: 4) [default: 4] |
| `--patch-length <PATCH_LENGTH>` | Patch length for TimesFM input (default: 32) [default: 32] |
