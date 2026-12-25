#!/usr/bin/env bash
# Greedy-token regression check across models and backends.
#
#   scripts/token_regress.sh record <file>   # write a baseline
#   scripts/token_regress.sh check  <file>   # compare against it (exit 1 on drift)
#
# Each case runs `llm run` greedily and records the generated token ids.
# Cases whose model files are missing are skipped (reported, not failed).
# Use it around refactors: behaviour-preserving changes must reproduce the
# baseline exactly. Set LLM_BIN to test another binary.
set -u
mode=${1:?record|check}
file=${2:?baseline file}
bin=${LLM_BIN:-./target/release/llm}
long=$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog near the river bank.']*40) + ' Summarize this.')")
short="The capital of France is"

# name | env | model path | extra args | prompt | tokens
cases=(
  "qwen05-gguf-cuda||models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf||short|16"
  "qwen05-gguf-cpu|LLM_FORCE_CPU=1|models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf||short|16"
  "qwen05-gguf-vk|LLM_FORCE_VULKAN=1|models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf||short|16"
  "qwen2-dense-cuda||models/qwen2-0_5b-plain||short|16"
  "qwen2-dense-vk|LLM_FORCE_VULKAN=1|models/qwen2-0_5b-plain||short|16"
  "qwen3-4b-long-cuda||models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf||long|24"
  "qwen3-4b-long-vk|LLM_FORCE_VULKAN=1|models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf||long|24"
  "gemma4-q40-cuda||models/gemma4-2b-official/gemma-4-E2B-it-Q4_0.gguf|--tokenizer-path models/gemma4-2b-hf/tokenizer.json|long|16"
  "gemma4-q40-cpu|LLM_FORCE_CPU=1|models/gemma4-2b-official/gemma-4-E2B-it-Q4_0.gguf|--tokenizer-path models/gemma4-2b-hf/tokenizer.json|short|12"
  "gemma4-hf-cuda||models/gemma4-2b-hf||short|16"
  "qwen35-deltanet-cuda||models/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf||short|16"
  "qwen15-moe-cuda||models/qwen15-moe/Qwen1.5-MoE-A2.7B-Chat.Q4_K_S.gguf||short|16"
)

out=$(mktemp)
for c in "${cases[@]}"; do
  IFS='|' read -r name envs model extra prompt n <<<"$c"
  if [ ! -e "$model" ]; then echo "SKIP $name (no $model)"; continue; fi
  p=$short; [ "$prompt" = long ] && p=$long
  # shellcheck disable=SC2086
  ids=$(env $envs timeout 900 "$bin" run "$model" $extra -p "$p" -n "$n" 2>&1 | grep -m1 "Generated token IDs" || echo "FAILED")
  echo "$name $ids" >>"$out"
  echo "ran $name"
done

if [ "$mode" = record ]; then
  mv "$out" "$file"
  echo "baseline written to $file"
  exit 0
fi
if diff <(sort "$file") <(sort "$out"); then
  echo "OK: all cases match $file"
  rm -f "$out"
else
  echo "DRIFT vs $file (new results: $out)"
  exit 1
fi
