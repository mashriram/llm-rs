#!/usr/bin/env bash
# Reproducible benchmark runner for llm-rs (`llm bench`).
# Usage:
#   ./scripts/bench_compare.sh <model_path> [concurrency_list] [max_new_tokens]
# Example:
#   ./scripts/bench_compare.sh models/qwen05_q4/qwen2.5-0.5b-instruct-q4_k_m.gguf "1,8,32,64" 128

set -euo pipefail

MODEL="${1:-models/qwen05_q4/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
CONC="${2:-1,8,32,64}"
TOKENS="${3:-128}"
LLM_BIN="${LLM_BIN:-./target/release/llm}"

if [[ ! -x "$LLM_BIN" ]]; then
  echo "error: $LLM_BIN not found. Build with: cargo build --release --features cuda -p llm-cli --bin llm" >&2
  exit 1
fi

echo "=== llm-rs Hardware Profile ==="
"$LLM_BIN" devices
echo ""
echo "=== llm-rs Concurrency Benchmark ==="
echo "Model: $MODEL | Concurrency: $CONC | Max new tokens: $TOKENS"
"$LLM_BIN" bench "$MODEL" --concurrency "$CONC" --max-new-tokens "$TOKENS"
