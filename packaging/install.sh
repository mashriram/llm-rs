#!/bin/sh
# Installs llm-rs on Linux or macOS:
#   curl -fsSL https://github.com/mashriram/llm-rs/releases/latest/download/install.sh | sh
# Settings: LLM_VERSION (a tag), LLM_VARIANT=cpu|cuda, LLM_PREFIX (default ~/.local)
set -eu
repo=https://github.com/mashriram/llm-rs/releases
prefix=${LLM_PREFIX:-$HOME/.local}
fail() { echo "install: $*" >&2; exit 1; }

case "$(uname -s)" in Linux) os=linux ;; Darwin) os=macos ;; *) fail "no build for $(uname -s)" ;; esac
case "$(uname -m)" in x86_64|amd64) arch=x86_64 ;; aarch64|arm64) arch=aarch64 ;; *) fail "no build for $(uname -m)" ;; esac
variant=${LLM_VARIANT:-}
if [ -z "$variant" ] && [ "$os-$arch" = linux-x86_64 ] && nvidia-smi >/dev/null 2>&1; then variant=cuda; fi
name=llm-rs-$os-$arch
[ "$variant" = cuda ] && name=$name-cuda

if [ -n "${LLM_BASE_URL:-}" ]; then base=$LLM_BASE_URL
elif [ -n "${LLM_VERSION:-}" ]; then base=$repo/download/$LLM_VERSION
else base=$repo/latest/download; fi

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
echo "Downloading $name"
curl -fL --progress-bar -o "$tmp/$name.tar.gz" "$base/$name.tar.gz" || fail "cannot download $base/$name.tar.gz"
curl -fsSL -o "$tmp/sums" "$base/SHA256SUMS" || fail "cannot download the checksums"
want=$(awk -v f="$name.tar.gz" '$2 == f { print $1 }' "$tmp/sums")
[ -n "$want" ] || fail "no checksum for $name.tar.gz"
if command -v sha256sum >/dev/null; then got=$(sha256sum "$tmp/$name.tar.gz"); else got=$(shasum -a 256 "$tmp/$name.tar.gz"); fi
[ "${got%% *}" = "$want" ] || fail "the download is damaged (wrong checksum)"

tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
mkdir -p "$prefix/lib" "$prefix/bin"
rm -rf "$prefix/lib/llm-rs"
mv "$tmp/$name" "$prefix/lib/llm-rs"
ln -sf "$prefix/lib/llm-rs/llm" "$prefix/bin/llm"
"$prefix/bin/llm" --version
case ":$PATH:" in *":$prefix/bin:"*) ;; *) echo "Add $prefix/bin to your PATH to run llm." ;; esac
echo "Start with: llm ui"
