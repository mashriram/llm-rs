//! Runs a model directory holding `expected.json` (tokens and the reference
//! implementation's logits for them) through the engine.

use anyhow::{anyhow, bail, Context, Result};
use llm_core::adapter::AdapterMix;
use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::types::BatchInput;
use std::path::Path;

/// Largest difference allowed, relative to the largest logit. Accelerators
/// compute in BF16, in which transformers itself is up to 3.4e-2 away from its
/// own F32 logits on these models (OLMo 3); with `LLM_ACT_DTYPE=f32` they are
/// held to the same limit as the CPU. Vulkan has its weights and KV cache in
/// F16, everything else in F32.
pub fn tolerance() -> f32 {
    let halves = cfg!(any(feature = "cuda", feature = "metal")) && std::env::var("LLM_ACT_DTYPE").as_deref() != Ok("f32");
    if halves {
        4e-2
    } else if cfg!(feature = "vulkan") {
        4e-3
    } else {
        1e-4
    }
}

#[derive(serde::Deserialize)]
pub struct Expected {
    pub tokens: Vec<u32>,
    /// Logits after token `first`, `first + 1`, ...
    pub first: usize,
    pub logits: Vec<Vec<f32>>,
}

pub fn expected(dir: &Path) -> Result<Expected> {
    let text = std::fs::read_to_string(dir.join("expected.json")).with_context(|| dir.display().to_string())?;
    Ok(serde_json::from_str(&text)?)
}

/// Loads the `.gguf` file in `dir`, or `dir` itself.
pub fn load(dir: &Path) -> Result<CandleBackend> {
    let gguf = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.extension().is_some_and(|e| e == "gguf"));
    let mut b = CandleBackend::new();
    b.load_weights(gguf.as_deref().unwrap_or(dir))?;
    Ok(b)
}

/// Largest logit difference relative to the largest expected logit, over one
/// prefill step and one decode step per remaining token.
pub fn difference(b: &CandleBackend, e: &Expected, mix: &AdapterMix) -> Result<f32> {
    let block = b.kv_cache_config().block_size.max(1);
    let (mut worst, mut scale) = (0f32, 1e-3f32);
    let mut done = 0;
    for (i, want) in e.logits.iter().enumerate() {
        let end = e.first + i + 1;
        let batch = BatchInput {
            seq_ids: vec![1],
            token_ids: e.tokens[done..end].to_vec(),
            cu_seqlens: vec![0, (end - done) as u32],
            block_tables: vec![(0..e.tokens.len().div_ceil(block) as u32).collect()],
            is_prefill: vec![i == 0],
            media: vec![],
            need_logits: vec![true],
            sampling: vec![],
            penalty_tokens: vec![],
            adapters: vec![mix.clone()],
        };
        let out = b.forward_pass(&batch)?.logits.ok_or_else(|| anyhow!("no logits"))?;
        if out[0].len() != want.len() {
            bail!("{} logits, expected {}", out[0].len(), want.len());
        }
        for (x, y) in out[0].iter().zip(want) {
            if !x.is_finite() {
                bail!("logit {x}");
            }
            worst = worst.max((x - y).abs());
            scale = scale.max(y.abs());
        }
        done = end;
    }
    b.clear_sequence(1);
    Ok(worst / scale)
}

pub fn worst_difference(dir: &Path) -> Result<f32> {
    difference(&load(dir)?, &expected(dir)?, &AdapterMix::default())
}
