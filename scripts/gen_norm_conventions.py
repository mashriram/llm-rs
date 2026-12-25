#!/usr/bin/env python3
"""Regenerate llm-core's list of HF model types whose RMSNorm computes
`x * (1 + weight)` (weights stored zero-centered), straight from the installed
transformers source - the ground truth, instead of guessing from weight stats.

    .venv/bin/python scripts/gen_norm_conventions.py
"""
import os, re, transformers

root = os.path.join(os.path.dirname(transformers.__file__), "models")
pat = re.compile(r"\(1(\.0)? \+ self\.weight|1(\.0)? \+ self\.weight\.float\(\)|self\.weight \+ 1")
hits = sorted(
    d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    for f in os.listdir(os.path.join(root, d)) if f.startswith("modeling_") and f.endswith(".py")
    if pat.search(open(os.path.join(root, d, f)).read())
)
print(f"// transformers {transformers.__version__}")
print("pub const ONE_PLUS_WEIGHT_NORM_MODEL_TYPES: &[&str] = &[" + ", ".join(f'"{h}"' for h in sorted(set(hits))) + "];")
