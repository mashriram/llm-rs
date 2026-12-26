#!/bin/sh
# Runs llm-rs on the Adreno GPU of an Android phone, from Debian or Ubuntu
# inside Termux (proot-distro), and compares it with the CPU.
#
#   sh adreno.sh [MODEL.gguf]
#
# Android's own Vulkan driver cannot be loaded by programs of such a system,
# and the Mesa packages of Debian and Ubuntu do not open Android's GPU device.
# This takes Mesa's Adreno driver as built for that by
# github.com/lfdevs/mesa-for-android-container (checked by its SHA-256), and
# keeps that one file in a folder of its own: nothing of the system is replaced.
set -eu
TAG=mesa-27.0.0-devel-20261129-r2
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${XDG_DATA_HOME:-$HOME/.local/share}/llm-rs
OUT=$DIR/adreno
# Android runs no programs from its shared storage (Download): work on a copy.
if [ -z "${LLM:-}" ] && [ -f "$HERE/llm" ]; then
  mkdir -p "$DIR/bin"
  cmp -s "$HERE/llm" "$DIR/bin/llm" || { cp "$HERE/llm" "$DIR/bin/llm.new" && mv "$DIR/bin/llm.new" "$DIR/bin/llm"; }
  chmod +x "$DIR/bin/llm"; LLM=$DIR/bin/llm
fi
LLM=${LLM:-$(command -v llm || true)}; [ -x "$LLM" ] || { echo "llm is not here: put it next to this script"; exit 1; }
say() { printf '\n== %s\n' "$*"; }

say "System"
. /etc/os-release
prop() { /system/bin/getprop "$1" 2>/dev/null || true; }
echo "$PRETTY_NAME, $(uname -m), Linux $(uname -r)"
echo "Phone: $(prop ro.product.model), chip $(prop ro.soc.model), Android $(prop ro.build.version.release)"
echo "GPU: $(cat /sys/class/kgsl/kgsl-3d0/gpu_model 2>/dev/null || echo 'name not readable')"
[ "$(uname -m)" = aarch64 ] || { echo "This is for 64-bit ARM."; exit 1; }
if [ ! -e /dev/kgsl-3d0 ]; then echo "/dev/kgsl-3d0 is missing: no Adreno GPU, or Android hides it."; exit 1; fi
if ! (: <>/dev/kgsl-3d0) 2>/dev/null; then echo "/dev/kgsl-3d0 cannot be opened: Android does not let Termux use the GPU."; exit 1; fi
echo "GPU device: can be opened"

case ${VERSION_CODENAME:-} in
  trixie)   D=debian_trixie   MORE=""  SUM=1ac857cee1c491689f24b6cba77ac13cd255e26dc082e666e66b806c13192e44 ;;
  noble)    D=ubuntu_noble    MORE=""  SUM=e724cd722d4ffaf93f37809a1fecf50099ad952beda076ac435f2ea05b03bdce ;;
  resolute) D=ubuntu_resolute MORE=libdisplay-info3 SUM=96a1191afa179017579b6e0a6a1be391baf40349f4c455a71cdfd79177d3d367 ;;
  *) echo "No driver is known for this system. Debian 13, Ubuntu 24.04 and 26.04 have one."; exit 1 ;;
esac

if [ ! -f "$OUT/$TAG" ]; then
  say "Driver"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends ca-certificates curl libvulkan1 libdrm2 libwayland-client0 libx11-xcb1 \
    libxcb-dri3-0 libxcb-present0 libxcb-xfixes0 libxcb-sync1 libxcb-randr0 libxcb-shm0 libxshmfence1 libexpat1 libzstd1 zlib1g $MORE >/dev/null
  rm -rf "$OUT"; mkdir -p "$OUT"
  F=mesa-for-android-container_${TAG#mesa-}_${D}_arm64.tar.gz
  curl -fL --retry 3 -o "$OUT/mesa.tar.gz" "https://github.com/lfdevs/mesa-for-android-container/releases/download/$TAG/$F"
  echo "$SUM  $OUT/mesa.tar.gz" | sha256sum -c - || { rm -rf "$OUT"; echo "The download is not the file expected."; exit 1; }
  tar -xzf "$OUT/mesa.tar.gz" -C "$OUT" --strip-components=4 ./usr/lib/aarch64-linux-gnu/libvulkan_freedreno.so
  rm "$OUT/mesa.tar.gz"
  printf '{"file_format_version":"1.0.1","ICD":{"api_version":"1.4.0","library_path":"%s"}}\n' "$OUT/libvulkan_freedreno.so" > "$OUT/icd.json"
  # The newest Adreno GPUs have a driver that is not certified yet.
  printf 'export VK_DRIVER_FILES="%s"\nexport WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1\n' "$OUT/icd.json" > "$OUT/env"
  touch "$OUT/$TAG"
fi
. "$OUT/env"
export RUST_LOG=error

say "llm-rs sees"
echo "Program: $LLM"
grep -qa WGPU_ "$LLM" || { echo "This llm was built without Vulkan: use the one that came with this script."; exit 1; }
"$LLM" --version
"$LLM" devices
if ! "$LLM" devices | grep -q '^Selected backend : Vulkan'; then
  say "The GPU was not chosen. What the driver says"
  ldd "$OUT/libvulkan_freedreno.so" | grep 'not found' || echo "Libraries: all there"
  command -v vulkaninfo >/dev/null || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends vulkan-tools; } >/dev/null 2>&1 || true
  TU_DEBUG=startup vulkaninfo --summary 2>&1 | grep -vE 'DISPLAY|XDG_RUNTIME|^$|^VK_|dma_heap' | head -n 40 || true
  say "What llm-rs says"
  TU_DEBUG=startup RUST_LOG=wgpu_hal=debug,wgpu_core=debug NO_COLOR=1 "$LLM" devices 2>&1 | grep -E 'TU:|wgpu' | grep -vE 'Unable to find extension|dma_heap' | head -n 30 || true
  exit 1
fi

MODEL=${1:-$(find "$DIR/models" -name '*.gguf' ! -name '*mmproj*' 2>/dev/null | sort | head -n 1)}
[ -f "$MODEL" ] || { echo "No model: give a .gguf file."; exit 1; }
say "Model: $MODEL"
P="Summarise this text in one sentence."
i=0; while [ $i -lt 12 ]; do i=$((i+1)); P="$P The old harbour town had a long history of trade, storms and quiet winters, part $i."; done
for WHERE in CPU VULKAN; do
  say "$WHERE"
  env "LLM_FORCE_$WHERE=1" "$LLM" run --temperature 0 -n 32 -p "$P" -- "$MODEL" > "$OUT/$WHERE.txt" 2>&1 || echo "FAILED"
  grep -E '^(Prefill Speed|Decode Speed|Time to First|Assistant)|\[vulkan\]|[Ee]rror|panicked' "$OUT/$WHERE.txt" || tail -n 5 "$OUT/$WHERE.txt"
done
say "Done"
echo "To use the GPU from now on, also for llm ui:"
echo "  . $OUT/env && $LLM ui"
