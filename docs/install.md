# Install

## Linux and macOS

```bash
curl -fsSL https://github.com/mashriram/llm-rs/releases/latest/download/install.sh | sh
```

This installs into your home folder (`~/.local`) and needs no administrator
rights. On x86_64 Linux it takes the NVIDIA version when it finds an RTX 30 series
or newer GPU with driver 550 or newer, otherwise the one for AMD, Intel and other GPUs
(through Vulkan) and the processor. On Apple
Silicon it uses the GPU. The download is checked against its checksum.

Settings, written before `sh`:

| Setting | Effect |
|---|---|
| `LLM_VERSION=v2026.12.26` | Installs this version instead of the latest |
| `LLM_VARIANT=cpu` or `cuda` | Chooses the version without or with NVIDIA's CUDA |
| `LLM_PREFIX=$HOME/llm-rs` | Installs into another folder |

## Update

```bash
llm update           # get the newest release
llm update --check   # only look
llm update --to v2026.12.26
```

`llm ui` has the same under **Models**, **This computer**, **Check for updates**. It
asks GitHub only when you click. An installation by the script above updates itself.
For packages, Windows and copies unpacked by hand the command prints what to run
instead. Versions up to 2026.12.26 have no `llm update` yet: run the install script again.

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

These use an AMD, Intel or NVIDIA GPU through Vulkan if its driver is installed, and
the processor otherwise. On an NVIDIA RTX 30 series or newer under Linux the install script above is much faster.
More under [Hardware and memory](hardware.md).

## Security warnings

The files carry no paid Apple or Microsoft certificate yet, so both systems ask. On Windows choose **More info**, then **Run anyway**.
On macOS open **System Settings**, **Privacy & Security**, then **Open Anyway**.
`SHA256SUMS` in each release lists the checksums.

Releases from v2026.12.28 on also have a signed record that GitHub built them from this
repository. Check a file with GitHub's `gh` program:

```bash
gh attestation verify FILE --repo mashriram/llm-rs
```

## Check it

```bash
llm --version
llm devices
```

`llm devices` shows the GPU, processor and memory that were found.
