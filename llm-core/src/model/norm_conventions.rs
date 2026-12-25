//! HF model types whose RMSNorm computes `x * (1 + weight)` (zero-centered
//! stored weights). GENERATED from transformers' modeling code by
//! `scripts/gen_norm_conventions.py` - regenerate instead of editing by hand.

// transformers 5.24.1
pub const ONE_PLUS_WEIGHT_NORM_MODEL_TYPES: &[&str] = &["gemma", "gemma2", "gemma3", "minimax_m3_vl", "muse_glimmer", "muse_spark", "nemotron", "qwen3_5", "qwen3_5_moe", "qwen3_next", "qwen4_exp", "recurrent_gemma", "step3p7", "t5gemma", "t5gemma2", "vaultgemma", "videoprism"];
