Runs language models on this computer: command line, OpenAI-compatible server, and a local web page (`llm ui`) to download a model, load it, chat and watch it. Chats stay in an SQLite file on your machine.

## New in v2026.12.29

**Fixed on Apple Silicon**
- Chats in the terminal, in the page and through the server came back empty with most models. If you use a Mac, please update.
- Memory grew with every long prompt until the Mac ran out. It now stays close to the size of the model and its context.
- MLX models that use their word table as the output layer, such as Gemma 4, failed at the first answer. They now answer text; pictures and sound need the GGUF version.
- A second mixture-of-experts model loaded in the same program failed with "device mismatch". This could also happen on NVIDIA GPUs.
- Models that run from a traced graph could pick wrong entries when they sort long rows.

**The page, on every system**
- The second question in a chat was refused with "Not saved: this chat was changed or deleted in another tab".

**Pictures and sound, on every system**
- Speech was partly misheard by Gemma 4: words were wrong and whole sentences missing. It now hears what the original model hears.
- Gemma 4 in its original Hugging Face format takes pictures and sound. Before, only its GGUF files did.
- When a model's picture or sound part cannot be used, the answer says why.
- M4A clips, as phones and Macs record them, were refused with "Unsupported audio codec" on the command line and through the server.

**Answers in a fixed form**
- JSON answers could fill up with blank lines until the answer was cut off.

**Installer**
- A full disk is now reported as such, and no longer as a failed download.

## New in v2026.12.28

**Faster answers**
- Where an answer repeats its prompt or itself (edited code, quotes, tables), the engine guesses the repeat and checks several tokens in one step. Printing a changed file again was 1.7 to 2.3 times as fast. On by default; `--guess-tokens 0` turns it off. Under steady load with many requests, other text can be up to 2% slower.
- `--draft auto` also lets a much smaller model on your computer write ahead, and uses whichever way it measures to be fastest. Off by default, also in the page under More load settings. It helps when the large model is slow compared with the small one: an unquantized 1.5B model wrote ordinary text 1.2 to 1.4 times as fast, a 4-bit 4B model gained nothing on it.
- Neither changes what a model may say, but tokens checked together are rounded a little differently, so between two about equally likely words the other one can win.

**Answers in a fixed form**
- Ask for JSON that fits a schema, a regular expression, one of several choices, or a GBNF grammar, with the same fields as OpenAI, vLLM or llama.cpp, or with `llm run --json-schema`. Not together with `tools` yet. Many such requests at once run at about a third of the usual speed.

**Reliability**
- When the context memory is full, the newest request waits and then goes on. Before, answers were cut short.
- Damaged model files, oversized pictures and runaway tool programs are stopped with an error. If the page asks for its key, open the address `llm ui` prints again.
- After a crash of the engine, new requests are refused at once.

**For programs**
- The C interface takes every request option, answer rules and adapters, and says why a call failed. Programs built against the earlier one keep working.
- Files now have a signed record that GitHub built them from this repository: `gh attestation verify FILE --repo mashriram/llm-rs`.

**Still open from earlier**
- On a Radeon 780M, the GPU inside a laptop processor, about one in 100 freshly started servers gave a wrong answer to a long prompt. We have not found the cause. Long prompts can also freeze the desktop when the same GPU draws the screen. If you see either, use `--cpu` and please [report it](https://github.com/mashriram/llm-rs/issues). An Intel GPU and a separate Radeon card are still untested.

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

- The packages carry no paid Apple or Microsoft certificate. Windows SmartScreen and macOS Gatekeeper ask before opening them; `SHA256SUMS` lists the checksums.
- Each package was installed and ran a small model on its system before this release was published. That test uses the CPU and, on Linux, a software Vulkan driver, as the build machines have no GPU.
- `llm pull` saves to your user data folder unless there is a `models` folder where you run it.
- With `--api-key`, `/metrics` and the dashboard need the key too. Prometheus sends it as a bearer token. Prefer the variable `LLM_API_KEY`: a key on the command line is visible to other users of the machine.
