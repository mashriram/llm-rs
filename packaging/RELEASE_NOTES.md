Runs language models on this computer: command line, OpenAI-compatible server, and a local web page (`llm ui`) to download a model, load it, chat and watch it. Chats stay in an SQLite file on your machine.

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
- The repetition penalty is now the model's own, or 1.0 if it has none. It was always 1.1.
- `llm pull` saves to your user data folder unless there is a `models` folder where you run it.
- With `--api-key`, `/metrics` and the dashboard now need the key too. Prometheus sends it as a bearer token.
