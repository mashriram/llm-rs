//! Synthetic HF checkpoints for integration tests.
#![allow(dead_code)]

pub mod reference;

use anyhow::Result;
use candle_core::{Device, Tensor};
use std::collections::HashMap;
use std::path::Path;

pub struct Shape {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub layers: usize,
    pub vocab: usize,
    pub fused: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
}

pub fn write_model(dir: &Path, s: &Shape) -> Result<()> {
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

