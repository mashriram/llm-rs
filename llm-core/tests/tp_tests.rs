//! Tensor parallelism: a model split over N ranks (threads sharing an
//! in-process group) must produce the same logits as the unsplit model.

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::tp::LocalGroup;
use llm_core::types::BatchInput;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

struct Shape {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    inter: usize,
    layers: usize,
    vocab: usize,
    fused: bool,
    qkv_bias: bool,
    qk_norm: bool,
}

fn write_model(dir: &Path, s: &Shape) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let dev = Device::Cpu;
    let mut t: HashMap<String, Tensor> = HashMap::new();
    let rnd = |shape: &[usize], scale: f64| -> Result<Tensor> {
        Ok((Tensor::randn(0f32, 1.0, shape, &dev)? * scale)?)
    };
    let (q, kv) = (s.heads * s.head_dim, s.kv_heads * s.head_dim);
    t.insert("model.embed_tokens.weight".into(), rnd(&[s.vocab, s.hidden], 1.0)?);
    t.insert("model.norm.weight".into(), (rnd(&[s.hidden], 0.1)? + 1.0)?);
    t.insert("lm_head.weight".into(), rnd(&[s.vocab, s.hidden], 0.2)?);
    let ws = 1.0 / (s.hidden as f64).sqrt();
    for l in 0..s.layers {
        let p = format!("model.layers.{l}");
        t.insert(format!("{p}.input_layernorm.weight"), (rnd(&[s.hidden], 0.1)? + 1.0)?);
        t.insert(format!("{p}.post_attention_layernorm.weight"), (rnd(&[s.hidden], 0.1)? + 1.0)?);
        if s.fused {
            t.insert(format!("{p}.self_attn.qkv_proj.weight"), rnd(&[q + 2 * kv, s.hidden], ws)?);
            t.insert(format!("{p}.mlp.gate_up_proj.weight"), rnd(&[2 * s.inter, s.hidden], ws)?);
        } else {
            t.insert(format!("{p}.self_attn.q_proj.weight"), rnd(&[q, s.hidden], ws)?);
            t.insert(format!("{p}.self_attn.k_proj.weight"), rnd(&[kv, s.hidden], ws)?);
            t.insert(format!("{p}.self_attn.v_proj.weight"), rnd(&[kv, s.hidden], ws)?);
            t.insert(format!("{p}.mlp.gate_proj.weight"), rnd(&[s.inter, s.hidden], ws)?);
            t.insert(format!("{p}.mlp.up_proj.weight"), rnd(&[s.inter, s.hidden], ws)?);
            if s.qkv_bias {
                t.insert(format!("{p}.self_attn.q_proj.bias"), rnd(&[q], 0.1)?);
                t.insert(format!("{p}.self_attn.k_proj.bias"), rnd(&[kv], 0.1)?);
                t.insert(format!("{p}.self_attn.v_proj.bias"), rnd(&[kv], 0.1)?);
            }
        }
        if s.qk_norm {
            t.insert(format!("{p}.self_attn.q_norm.weight"), (rnd(&[s.head_dim], 0.1)? + 1.0)?);
            t.insert(format!("{p}.self_attn.k_norm.weight"), (rnd(&[s.head_dim], 0.1)? + 1.0)?);
        }
        t.insert(format!("{p}.self_attn.o_proj.weight"), rnd(&[s.hidden, q], 1.0 / (q as f64).sqrt())?);
        t.insert(format!("{p}.mlp.down_proj.weight"), rnd(&[s.hidden, s.inter], 1.0 / (s.inter as f64).sqrt())?);
    }
    candle_core::safetensors::save(&t, dir.join("model.safetensors"))?;
    let model_type = if s.qk_norm { "qwen3" } else if s.qkv_bias { "qwen2" } else { "llama" };
    let cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": model_type,
        "vocab_size": s.vocab,
        "hidden_size": s.hidden,
        "num_hidden_layers": s.layers,
        "num_attention_heads": s.heads,
        "num_key_value_heads": s.kv_heads,
        "head_dim": s.head_dim,
        "intermediate_size": s.inter,
        "max_position_embeddings": 512,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "torch_dtype": std::env::var("LLM_TP_TEST_DTYPE").unwrap_or_else(|_| "float32".into()),
    });
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg)?)?;
    Ok(())
}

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
        };
        let out = backend.forward_pass(&batch)?;
        let logits = out.logits.ok_or_else(|| anyhow!("no logits"))?.remove(0);
        tokens.push(out.next_tokens[0]);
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
                max <= 1e-4 * scale.max(1.0),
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
    let mut b = CandleBackend::new();
    b.set_tensor_parallel(group.member(0));
    let err = b.load_weights(&dir).err().ok_or_else(|| anyhow!("uneven split loaded"))?;
    assert!(format!("{err:#}").contains("do not split evenly"), "{err:#}");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = DType::F32;
    Ok(())
}
