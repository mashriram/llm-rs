# Install

## Linux and macOS

```bash
curl -fsSL https://github.com/mashriram/llm-rs/releases/latest/download/install.sh | sh
```

This installs into your home folder (`~/.local`) and needs no administrator
rights. On x86_64 Linux it takes the NVIDIA version when it finds an RTX 30 series
or newer GPU with driver 550 or newer, otherwise the one for the processor. On Apple
Silicon it uses the GPU. The download is checked against its checksum.

Settings, written before `sh`:

| Setting | Effect |
|---|---|
| `LLM_VERSION=v2026.12.26` | Installs this version instead of the latest |
| `LLM_VARIANT=cpu` or `cuda` | Chooses the version for the processor or NVIDIA GPU |
| `LLM_PREFIX=$HOME/llm-rs` | Installs into another folder |

## Packages

The [download page](https://mashriram.github.io/llm-rs/#downloads) has them all.

| System | Command |
|---|---|
| Debian, Ubuntu | `sudo apt install ./llm-rs-linux-x86_64.deb` |
| Fedora, RHEL, AlmaLinux | `sudo dnf install ./llm-rs-linux-x86_64.rpm` |
| openSUSE | `sudo zypper install --allow-unsigned-rpm ./llm-rs-linux-x86_64.rpm` |
| Arch | `sudo pacman -U llm-rs-linux-x86_64.pkg.tar.zst` |
| macOS | Open the `.pkg` file |
| Windows 10 and 11 | Run `llm-rs-windows-x86_64-setup.exe`, or unpack the `.zip` |

These Linux packages run on the processor. For an NVIDIA GPU use the install
script above. The Windows version runs on the processor too.

## Security warnings

The files are not signed yet. On Windows choose **More info**, then **Run anyway**.
On macOS open **System Settings**, **Privacy & Security**, then **Open Anyway**.
`SHA256SUMS` in each release lists the checksums.

## Check it

```bash
llm --version
llm devices
```

`llm devices` shows the GPU, processor and memory that were found.
