//! Tensor parallelism: a model split over N ranks (threads sharing an
//! in-process group) must produce the same logits as the unsplit model.

use anyhow::{anyhow, Result};
use candle_core::DType;
use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::tp::LocalGroup;
use llm_core::types::BatchInput;
mod common;
use common::{write_model, Shape};
use std::path::PathBuf;

/// Prefill a 7-token prompt, then two decode steps; returns all logits rows.
fn run(backend: &CandleBackend) -> Result<Vec<Vec<f32>>> {
    let bs = backend.kv_cache_config().block_size.max(1);
    let blocks: Vec<u32> = (0..(16 / bs + 1) as u32).collect();
    let mut tokens: Vec<u32> = vec![3, 17, 5, 42, 8, 1, 29];
    let mut rows = Vec::new();
    for step in 0..3 {
        let ids: Vec<u32> = if step == 0 { tokens.clone() } else { vec![*tokens.last().ok_or_else(|| anyhow!("empty"))?] };
        let batch = BatchInput {
            seq_ids: vec![1],
            cu_seqlens: vec![0, ids.len() as u32],
            token_ids: ids,
            block_tables: vec![blocks.clone()],
            is_prefill: vec![step == 0],
            media: vec![],
            need_logits: vec![true],
            sampling: vec![],
            penalty_tokens: vec![],
            guesses: Vec::new(),
            adapters: vec![],
        };
        let out = backend.forward_pass(&batch)?;
        let logits = out.logits.ok_or_else(|| anyhow!("no logits"))?.remove(0);
        // Fixed decode inputs, not the sampled token: on bf16 GPUs the split
        // and unsplit runs round differently and may break a near-tie apart.
        tokens.push((step as u32 * 13 + 1) % 64);
        rows.push(logits);
    }
    Ok(rows)
}

fn check(name: &str, s: Shape, world: usize) -> Result<()> {
    let dir: PathBuf = std::env::temp_dir().join(format!("llm_tp_test_{name}_{}", std::process::id()));
    write_model(&dir, &s)?;
    let mut single = CandleBackend::new();
    single.load_weights(&dir)?;
    let want = run(&single)?;

    let group = LocalGroup::new(world);
    let handles: Vec<_> = (0..world)
        .map(|r| {
            let member = group.member(r);
            let dir = dir.clone();
            std::thread::spawn(move || -> Result<Vec<Vec<f32>>> {
                let mut b = CandleBackend::new();
                b.set_tensor_parallel(member);
                b.load_weights(&dir)?;
                run(&b)
            })
        })
        .collect();
    for (r, h) in handles.into_iter().enumerate() {
        let got = h.join().map_err(|_| anyhow!("rank {r} panicked"))??;
        for (step, (g, w)) in got.iter().zip(&want).enumerate() {
            let max = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let scale = w.iter().map(|x| x.abs()).fold(0f32, f32::max);
            if std::env::var_os("LLM_TP_TEST_REPORT").is_some() {
                eprintln!("{name}: rank {r} step {step}: max |diff| {max:.3e} (logit scale {scale:.2})");
                continue;
            }
            assert!(
                max <= if cfg!(any(feature = "cuda", feature = "metal")) { 2e-2 } else if cfg!(feature = "vulkan") { 4e-3 } else { 1e-4 } * scale.max(1.0),
                "{name}: rank {r} step {step}: logits differ by {max} (scale {scale})"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn base() -> Shape {
    Shape {
        hidden: 64, heads: 4, kv_heads: 2, head_dim: 16, inter: 96, layers: 2, vocab: 128,
        fused: false, qkv_bias: false, qk_norm: false,
    }
}

#[test]
fn tp2_matches_single_rank_llama_gqa() -> Result<()> {
    check("llama", base(), 2)
}

#[test]
fn tp2_matches_with_qkv_bias_and_qk_norm() -> Result<()> {
    check("bias", Shape { qkv_bias: true, ..base() }, 2)?;
    check("qknorm", Shape { qk_norm: true, ..base() }, 2)
}

#[test]
fn tp2_matches_fused_qkv_and_gate_up() -> Result<()> {
    check("fused", Shape { fused: true, ..base() }, 2)
}

#[test]
fn tp4_replicates_kv_heads_when_fewer_than_ranks() -> Result<()> {
    check("kvrep", Shape { heads: 8, kv_heads: 2, head_dim: 8, ..base() }, 4)
}

#[test]
fn tp_rejects_uneven_head_split() -> Result<()> {
    let s = Shape { heads: 3, kv_heads: 3, head_dim: 16, hidden: 48, ..base() };
    let dir = std::env::temp_dir().join(format!("llm_tp_test_uneven_{}", std::process::id()));
    write_model(&dir, &s)?;
    let group = LocalGroup::new(2);
    // Every rank loads, as in a real group: loading exchanges device sharing.
    let ranks: Vec<_> = (0..2)
        .map(|r| {
            let (member, dir) = (group.member(r), dir.clone());
            std::thread::spawn(move || {
                let mut b = CandleBackend::new();
                b.set_tensor_parallel(member);
                b.load_weights(&dir).err().map(|e| format!("{e:#}"))
            })
        })
        .collect();
    for h in ranks {
        let err = h.join().map_err(|_| anyhow!("rank panicked"))?.ok_or_else(|| anyhow!("uneven split loaded"))?;
        assert!(err.contains("do not split evenly"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = DType::F32;
    Ok(())
}
