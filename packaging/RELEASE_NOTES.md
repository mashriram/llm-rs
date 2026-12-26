Runs language models on this computer: command line, OpenAI-compatible server, and a local web page (`llm ui`) to download a model, load it, chat and watch it. Chats stay in an SQLite file on your machine.

## New in v2026.12.26

**Models**
- Models split over several GGUF files work like one file: `llm pull`, `list`, `rm`, loading and the page take all parts together. If one is missing, it is named.
- A GGUF file works without a `tokenizer.json` next to it: the tokenizer inside the file is used.
- Several fine-tuning adapters can be blended with weights, per request or as a named blend: `llm chat --adapter legal=0.7 --adapter french=0.3`, `llm serve --blend`, or on the page.
- GGUF files with IQ, ternary, 1-bit, 2-bit, MXFP4, NVFP4 or FP8 blocks load, for example the Unsloth "UD" files. They are converted while loading, so the small ones take more memory than their file size.
- A model whose family is not supported is refused with the reason. Before, some loaded and wrote nonsense, for example Falcon-H1. The engine is generic, and the README [explains how it works and what is tested](https://github.com/mashriram/llm-rs#any-model-one-engine).
- Wrong or weaker answers fixed for several families, among them ERNIE 4.5, EXAONE 4, OLMo 2 and 3, SmolLM 3, Gemma 2 and 3, and long contexts of Phi 3, Llama 3 and Qwen 3 with context scaling. If one of these gave you odd answers, try it again.
- Missing or cut-off weight files are an error that names them.
- DoRA, VeRA, LoHa, LoKr and IA3 adapters work beside LoRA, on Hugging Face and GGUF models.

**Fixed after a full audit**
- Sampling on the GPU could pick a very unlikely word, and settings of one request could affect another in the same batch.
- Two images of the same size could get each other's result on the GPU.
- A request with a broken result ends alone, with an error. Its memory is never reused for another request.
- Tensor parallelism: when a GPU or machine fails, every other one stops with the reason instead of hanging, and `/health` reports it.
- A queue limit (`llm serve --max-waiting`, 1024): beyond it requests get status 429 instead of waiting without end. Clients that leave free their place at once.
- Cut-off tool calls are not run. Long chats, large downloads and unsaved changes on the page are handled.
- C and Python bindings report a stopped engine instead of ending quietly, and start from the model's own sampling settings.

**Changed: check these if you use the API**
- Request fields the server does not support get status 400. They used to be ignored.
- Prompts longer than the reserved context are refused with the length and the limit. `top_p` must be above 0.
- An answer cut by the length limit has `finish_reason` `length`, also when it holds tool calls.
- `/dashboard` is on the model server's address only. The page's own API needs the `x-llm-ui` header, and tools set to "Always allow" ask once again.
- Several GPUs: all ranks must run this version. `LLM_TP_KEY` sets a secret they share.

## Install

| System | File |
|---|---|
| Linux or macOS, any | `curl -fsSL https://github.com/mashriram/llm-rs/releases/latest/download/install.sh \| sh` |
| Debian, Ubuntu | `sudo apt install ./llm-rs-linux-x86_64.deb` |
| Fedora, RHEL 9, AlmaLinux | `sudo dnf install ./llm-rs-linux-x86_64.rpm` |
| openSUSE | `sudo zypper install --allow-unsigned-rpm ./llm-rs-linux-x86_64.rpm` |
| Arch | `sudo pacman -U llm-rs-linux-x86_64.pkg.tar.zst` |
| macOS | `llm-rs-macos-aarch64.pkg` (Apple Silicon, Metal) or `llm-rs-macos-x86_64.pkg` (Intel) |
| Windows 10 and 11 | `llm-rs-windows-x86_64-setup.exe`, or the `.zip` |

Linux files also exist for ARM (`aarch64`). Then run `llm ui` and open the address it prints; it contains the key to your page.

## The page

- Chat with thinking shown apart from the answer. Try again, copy, edit, and go back to earlier versions of an answer.
- Show pictures to models that can see and play sound to models that can hear: attach, paste, drop, or record your voice. In a terminal: `llm run --image FILE --audio FILE`.
- Settings for the model's instructions, temperature, top-p, top-k, repetition penalty, answer length and fine-tuning adapter.
- Search, download, load, delete and speed-test models, with load settings for device, context, port, key and network sharing.
- Tools for models that can use them (MCP, local programs or Streamable HTTP). None is installed until you add it, and the page asks before a model uses one. Servers that need an OAuth sign-in are not supported yet.
- The same from a terminal: `llm search`, `pull`, `list`, `rm`, `serve`, `chat`, `bench`, `chats`, `tools`.

## GPUs

- **NVIDIA on Linux:** the install script picks `llm-rs-linux-x86_64-cuda.tar.gz` when it finds an NVIDIA GPU and driver that are new enough. It contains the CUDA 12.4 libraries and needs an RTX 30 series (Ampere) or newer GPU and driver 550 or newer. The .deb, .rpm and Arch packages run on the CPU.
- **Apple Silicon:** Metal is built in.
- **Windows:** this release runs on the CPU. For an NVIDIA GPU, build from source with `--features cuda`.

## Good to know

- The packages are not signed. Windows SmartScreen and macOS Gatekeeper ask before opening them; `SHA256SUMS` lists the checksums.
- Each package was installed and ran a small model on its system before this release was published. That test uses the CPU, as the build machines have no NVIDIA GPU.
- `llm pull` saves to your user data folder unless there is a `models` folder where you run it.
- With `--api-key`, `/metrics` and the dashboard need the key too. Prometheus sends it as a bearer token. Prefer the variable `LLM_API_KEY`: a key on the command line is visible to other users of the machine.
