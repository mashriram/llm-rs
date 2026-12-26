Runs language models on this computer: command line, OpenAI-compatible server, and a local web page (`llm ui`) to download a model, load it, chat and watch it. Chats stay in an SQLite file on your machine.

## New in v2026.12.27

**GPUs**
- AMD, Intel and other GPUs work in the Linux and Windows downloads, through Vulkan and their normal driver. Common text models run whole on the GPU. On chips that share the computer's memory, other models use the processor, and a message says so.
- Tested on a Radeon 780M (Qwen3-4B Q4_K_M reads 118 tokens/s and writes 14.9, against 64 and 9.7 on its processor), on a phone's Adreno 735 and on NVIDIA. Not yet tested on an Intel GPU or a separate Radeon card: please [report](https://github.com/mashriram/llm-rs/issues) how it goes. If the GPU is slower than the processor, use `--cpu`.
- Known issue: once in testing, the Radeon answered two long prompts with nonsense. We could not make it happen again in 97 further runs and have not found the cause. If you see it, use `--cpu` and please report it.
- Weights larger than a GPU can bind at once are split, so phones and small GPUs run the whole model.

**Models**
- Many more model families run: a model without a hand-written definition is traced from its own code. Of the 158 text model families in the transformers library, 142 give matching results on the processor and with CUDA. This needs a Hugging Face model folder; GGUF files of such families are still refused.
- Wrong answers fixed for some of these traced models: tokens could take each other's positions.

**Program and page**
- `llm update` gets the newest release, also from the page under Models. Versions up to 2026.12.26 do not have it: run the install script once more.
- Several chats can answer at the same time, and you can switch between them while they write.
- "Not saved" no longer appears after deleting the newest chat.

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

- **NVIDIA on Linux:** the install script picks `llm-rs-linux-x86_64-cuda.tar.gz` when it finds an NVIDIA GPU and driver that are new enough. It contains the CUDA 12.4 libraries and needs an RTX 30 series (Ampere) or newer GPU and driver 550 or newer. The .deb, .rpm and Arch packages use Vulkan instead, which is slower.
- **Apple Silicon:** Metal is built in.
- **AMD, Intel and others, on Linux and Windows:** Vulkan is built in. On Linux it needs Mesa's Vulkan driver, which most desktops have.
- **NVIDIA on Windows:** Vulkan too. For CUDA, build from source with `--features cuda`.

## Good to know

- The packages are not signed. Windows SmartScreen and macOS Gatekeeper ask before opening them; `SHA256SUMS` lists the checksums.
- Each package was installed and ran a small model on its system before this release was published. That test uses the CPU and, on Linux, a software Vulkan driver, as the build machines have no GPU.
- `llm pull` saves to your user data folder unless there is a `models` folder where you run it.
- With `--api-key`, `/metrics` and the dashboard need the key too. Prometheus sends it as a bearer token. Prefer the variable `LLM_API_KEY`: a key on the command line is visible to other users of the machine.
