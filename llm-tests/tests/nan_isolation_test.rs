//! A sequence whose logits are all NaN fails with an error of its own; the
//! others in the batch keep running. Real backend, real scheduler.

#[path = "../../llm-core/tests/common/mod.rs"]
mod common;

use anyhow::Result;
use candle_core::{Device, Tensor};
use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::types::{InferRequest, SampleParams};
use llm_scheduler::scheduler::{Scheduler, StepOutcome};

/// Its embedding row is NaN: a prompt holding it computes nothing but NaN.
const POISON: u32 = 9;

#[test]
fn a_nan_sequence_fails_alone() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("llm_nan_test_{}", std::process::id()));
    common::write_model(
        &dir,
        &common::Shape { hidden: 64, heads: 4, kv_heads: 2, head_dim: 16, inter: 96, layers: 2, vocab: 128, fused: false, qkv_bias: false, qk_norm: false },
    )?;
    let file = dir.join("model.safetensors");
    let mut t = candle_core::safetensors::load(&file, &Device::Cpu)?;
    let mut words = t["model.embed_tokens.weight"].to_vec2::<f32>()?;
    words[POISON as usize].fill(f32::NAN);
    t.insert("model.embed_tokens.weight".into(), Tensor::new(words, &Device::Cpu)?);
    // No healthy sequence may generate that token: its logit is 0, below the
    // larger one of a pair of opposite logits.
    let mut head = t["lm_head.weight"].to_vec2::<f32>()?;
    head[POISON as usize].fill(0.0);
    head[11] = head[10].iter().map(|v| -v).collect();
    t.insert("lm_head.weight".into(), Tensor::new(head, &Device::Cpu)?);
    candle_core::safetensors::save(&t, &file)?;

    let mut backend = CandleBackend::new();
    let loaded = backend.load_weights(&dir);
    std::fs::remove_dir_all(&dir)?;
    loaded?;
    let mut s = Scheduler::new(Box::new(backend), 64)?;
    // Greedy and sampled, bad and good, in one batch.
    for (seq_id, last, temperature) in [(1, 7, 0.0), (2, POISON, 0.0), (3, POISON, 1.0), (4, 8, 1.0)] {
        s.add_request(InferRequest {
            seq_id,
            prompt_tokens: vec![1, 2, 3, last],
            sample_params: SampleParams { temperature, top_p: 0.9, top_k: 1, repetition_penalty: 1.0, max_new_tokens: 5, ignore_eos: true },
            max_new_tokens: 5,
            media: Default::default(),
            adapters: Default::default(),
            constraint: None,
        });
    }
    let (mut tokens, mut errors) = ([0usize; 5], Vec::new());
    for _ in 0..20 {
        for o in s.step_events()? {
            match o {
                StepOutcome::Token { seq_id, .. } => tokens[seq_id as usize] += 1,
                StepOutcome::Error { seq_id, message } => {
                    assert!(message.contains("NaN"), "{message}");
                    errors.push(seq_id);
                }
            }
        }
    }
    errors.sort_unstable();
    assert_eq!(errors, [2, 3]);
    assert_eq!(tokens, [0, 5, 0, 0, 5]);
    assert_eq!(s.running_tasks() + s.waiting_tasks(), 0);

    // A longer prompt fills whole KV blocks. Those of a broken sequence are
    // not offered to later requests, those of a sound one are.
    for (first, shared) in [(POISON, false), (5, true)] {
        let mut prompt = vec![first];
        prompt.extend((0..300).map(|i| 10 + i % 90));
        for seq_id in [1, 2] {
            let before = s.prefix_cache_stats().1;
            s.add_request(InferRequest {
                seq_id,
                prompt_tokens: prompt.clone(),
                sample_params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 1, repetition_penalty: 1.0, max_new_tokens: 2, ignore_eos: true },
                max_new_tokens: 2,
                media: Default::default(),
                adapters: Default::default(),
                constraint: None,
            });
            while s.running_tasks() + s.waiting_tasks() > 0 {
                s.step_events()?;
            }
            assert_eq!(s.prefix_cache_stats().1 > before, shared && seq_id == 2, "prompt with {first}, request {seq_id}");
        }
    }
    Ok(())
}
