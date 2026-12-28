#!/bin/sh
# Installs llm-rs on Linux or macOS:
#   curl -fsSL https://github.com/mashriram/llm-rs/releases/latest/download/install.sh | sh
# Settings: LLM_VERSION (a tag), LLM_VARIANT=cpu|cuda, LLM_PREFIX (default ~/.local)
set -eu

# The CUDA build needs driver 550 and an RTX 30 series (compute 8.0) or newer.
cuda_fits() {
  nvidia-smi --query-gpu=compute_cap,driver_version --format=csv,noheader 2>/dev/null |
    awk -F', *' '$1 + 0 >= 8 && $2 + 0 >= 550 { ok = 1 } END { exit !ok }'
}
fail() { echo "install: $*" >&2; exit 1; }

# All in a function, so that a download cut short runs nothing.
main() {
repo=https://github.com/mashriram/llm-rs/releases
prefix=${LLM_PREFIX:-$HOME/.local}
# The link below would point nowhere from another folder.
case "$prefix" in /*) ;; *) prefix=$PWD/$prefix ;; esac
# Other programs are called llm too, such as the Python one.
link=$prefix/bin/llm
if [ -e "$link" ] || [ -L "$link" ]; then
  case "$(readlink "$link" || :)" in
    */lib/llm-rs/llm) ;;
    *) fail "$link belongs to another program. Remove that first, or choose another folder: curl ... | LLM_PREFIX=\$HOME/llm-rs sh" ;;
  esac
fi

case "$(uname -s)" in Linux) os=linux ;; Darwin) os=macos ;; *) fail "no build for $(uname -s)" ;; esac
case "$(uname -m)" in x86_64|amd64) arch=x86_64 ;; aarch64|arm64) arch=aarch64 ;; *) fail "no build for $(uname -m)" ;; esac
variant=${LLM_VARIANT:-}
if [ -z "$variant" ] && [ "$os-$arch" = linux-x86_64 ] && nvidia-smi >/dev/null 2>&1; then
  if cuda_fits; then variant=cuda
  else echo "This NVIDIA GPU or driver is too old for the GPU version (RTX 30 series and driver 550, or newer). Installing the CPU version."; fi
fi
name=llm-rs-$os-$arch
[ "$variant" = cuda ] && name=$name-cuda

if [ -n "${LLM_BASE_URL:-}" ]; then base=$LLM_BASE_URL
elif [ -n "${LLM_VERSION:-}" ]; then base=$repo/download/$LLM_VERSION
else base=$repo/latest/download; fi

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
echo "Downloading $name"
[ "$variant" != cuda ] || echo "It contains NVIDIA libraries under NVIDIA's terms: https://docs.nvidia.com/cuda/eula/"
curl -fL --progress-bar -o "$tmp/$name.tar.gz" "$base/$name.tar.gz" || {
  # 23: curl could not write the file.
  [ $? -ne 23 ] || fail "no room for the download in $tmp: free some, or name a folder on another disk with TMPDIR=FOLDER (CUDA needs about 2 GB, others 0.1 GB)"
  fail "cannot download $base/$name.tar.gz"
}
curl -fsSL -o "$tmp/sums" "$base/SHA256SUMS" || fail "cannot download the checksums"
want=$(awk -v f="$name.tar.gz" '$2 == f { print $1 }' "$tmp/sums")
[ -n "$want" ] || fail "no checksum for $name.tar.gz"
if command -v sha256sum >/dev/null; then got=$(sha256sum "$tmp/$name.tar.gz"); else got=$(shasum -a 256 "$tmp/$name.tar.gz"); fi
[ "${got%% *}" = "$want" ] || fail "the download is damaged (wrong checksum)"

tar -xzf "$tmp/$name.tar.gz" -C "$tmp"
mkdir -p "$prefix/lib" "$prefix/bin"
# Copied next to the old version first, so a full disk leaves that one working.
new=$prefix/lib/llm-rs.new old=$prefix/lib/llm-rs.old
rm -rf "$new" "$old"
mv "$tmp/$name" "$new"
"$new/llm" --version || fail "the program does not start on this system"
if [ -e "$prefix/lib/llm-rs" ]; then mv "$prefix/lib/llm-rs" "$old"; fi
mv "$new" "$prefix/lib/llm-rs"
rm -rf "$old"
ln -sf "$prefix/lib/llm-rs/llm" "$link"
case ":$PATH:" in *":$prefix/bin:"*) ;; *) echo "Add $prefix/bin to your PATH to run llm." ;; esac
echo "Start with: llm ui"
}

main "$@"
