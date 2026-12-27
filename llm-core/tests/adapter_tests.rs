//! Fine-tuning adapters: for every method, the base model with the adapter
//! applied at run time must give the same logits as a checkpoint whose
//! weights were merged by the method's own formula (computed here,
//! independently of the engine). Mixed batches must route each sequence to
//! its own adapter.

mod common;

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor, D};
use common::{write_model, Shape};
use llm_core::adapter::AdapterMix;
use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::types::BatchInput;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn shape() -> Shape {
    Shape {
        hidden: 64, heads: 4, kv_heads: 2, head_dim: 16, inter: 96, layers: 2, vocab: 128,
        fused: false, qkv_bias: true, qk_norm: false,
    }
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("llm_adapter_test_{name}_{}", std::process::id()))
}

/// Normal values from a fixed sequence per thread, so every run tests the same
/// weights. GPU builds round to BF16, and on untrained weights the logits can
/// amplify that by an amount that depends on the draw; the CPU build computes
/// in F32 and is the exact check.
fn rnd(shape: &[usize], scale: f64) -> Result<Tensor> {
    thread_local!(static STATE: std::cell::Cell<u64> = const { std::cell::Cell::new(0x9E37_79B9_7F4A_7C15) });
    let uniform = || {
        STATE.with(|s| {
            // xorshift64*
            let mut x = s.get();
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            s.set(x);
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 1.0) / (1u64 << 53) as f64
        })
    };
    let v: Vec<f32> = (0..shape.iter().product())
        .map(|_| ((-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos() * scale) as f32)
        .collect();
    Ok(Tensor::from_vec(v, shape, &Device::Cpu)?)
}

const PFX: &str = "base_model.model.";

/// The tests here run several backends at once; on CUDA, one backend's
/// decode-graph capture makes another's concurrent CUDA calls in the same
/// process fail (a CUDA restriction on a shared context, not adapter
/// logic), so they take turns.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_turn() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs one batch holding several sequences (each with its own adapter)
/// through prefill + 2 decode steps; returns per-sequence logits rows.
fn run(b: &CandleBackend, adapters: &[Option<u32>]) -> Result<Vec<Vec<Vec<f32>>>> {
    run_mixes(b, &adapters.iter().map(|a| a.map(AdapterMix::one).unwrap_or_default()).collect::<Vec<_>>())
}

fn run_mixes(b: &CandleBackend, adapters: &[AdapterMix]) -> Result<Vec<Vec<Vec<f32>>>> {
    let n = adapters.len();
    let bs = b.kv_cache_config().block_size.max(1) as u32;
    let per = 16 / bs + 1;
    let prompts: Vec<Vec<u32>> = (0..n).map(|i| (0..6 + i as u32).map(|t| (t * 7 + 3 + i as u32 * 11) % 128).collect()).collect();
    let mut hist = prompts.clone();
    let mut out = vec![Vec::new(); n];
    for step in 0..3 {
        let mut token_ids = Vec::new();
        let mut cu = vec![0u32];
        for h in &hist {
            if step == 0 {
                token_ids.extend_from_slice(h);
            } else {
                token_ids.push(*h.last().ok_or_else(|| anyhow!("empty"))?);
            }
            cu.push(token_ids.len() as u32);
        }
        let batch = BatchInput {
            seq_ids: (1..=n as u64).collect(),
            token_ids,
            cu_seqlens: cu,
            block_tables: (0..n as u32).map(|i| (i * per..(i + 1) * per).collect()).collect(),
            is_prefill: vec![step == 0; n],
            media: vec![],
            need_logits: vec![true; n],
            sampling: vec![],
            penalty_tokens: vec![],
            guesses: Vec::new(),
            adapters: adapters.to_vec(),
        };
        let o = b.forward_pass(&batch)?;
        let logits = o.logits.ok_or_else(|| anyhow!("no logits"))?;
        for i in 0..n {
            // Fixed decode inputs, not the sampled token: on bf16 GPUs a
            // near-tie may sample differently between two correct runs.
            hist[i].push((step as u32 * 13 + i as u32 * 5 + 1) % 128);
            out[i].push(logits[i].clone());
        }
    }
    for s in 1..=n as u64 {
        b.clear_sequence(s);
    }
    Ok(out)
}

fn close(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) -> Result<()> {
    for (step, (x, y)) in a.iter().zip(b).enumerate() {
        let max = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
        let scale = y.iter().map(|v| v.abs()).fold(1f32, f32::max);
        // GPU builds compute in BF16/F16 (a few ulps at the logit scale);
        // the CPU build is the exact check.
        let tol = if cfg!(any(feature = "cuda", feature = "metal")) { 1e-1 } else if cfg!(feature = "vulkan") { 4e-3 } else { 2e-4 };
        if std::env::var_os("LLM_ADAPTER_TEST_REPORT").is_some() {
            eprintln!("{what}: step {step}: max |diff| {max:.4} (scale {scale:.2})");
            continue;
        }
        if max > tol * scale {
            return Err(anyhow!("{what}: step {step}: logits differ by {max} (scale {scale})"));
        }
    }
    Ok(())
}

fn differs(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.iter().zip(b).any(|(x, y)| x.iter().zip(y).any(|(p, q)| (p - q).abs() > 1e-3))
}

/// Writes `merged` (base weights with some replaced) as a model directory.
fn write_merged(base: &Path, dir: &Path, merged: &HashMap<String, Tensor>) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut all = candle_core::safetensors::load(base.join("model.safetensors"), &Device::Cpu)?;
    for (k, v) in merged {
        all.insert(k.clone(), v.clone());
    }
    candle_core::safetensors::save(&all, dir.join("model.safetensors"))?;
    std::fs::copy(base.join("config.json"), dir.join("config.json"))?;
    Ok(())
}

fn write_adapter(dir: &Path, cfg: serde_json::Value, tensors: &HashMap<String, Tensor>) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("adapter_config.json"), serde_json::to_string(&cfg)?)?;
    candle_core::safetensors::save(tensors, dir.join("adapter_model.safetensors"))?;
    Ok(())
}

/// Builds an adapter of one method plus the merged weights it implies.
type Builder = fn(&HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)>;

fn lin(l: usize, m: &str) -> String {
    let attn = matches!(m, "q_proj" | "k_proj" | "v_proj" | "o_proj");
    format!("model.layers.{l}.{}.{m}", if attn { "self_attn" } else { "mlp" })
}

fn lora_like(base: &HashMap<String, Tensor>, rs: bool, dora: bool, bias: bool) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let (r, alpha) = (4usize, 8.0f64);
    let s = if rs { alpha / (r as f64).sqrt() } else { alpha / r as f64 };
    let mut ad = HashMap::new();
    let mut merged = HashMap::new();
    for l in 0..2 {
        for m in ["q_proj", "v_proj", "o_proj", "down_proj"] {
            let w = &base[&format!("{}.weight", lin(l, m))];
            let (o, i) = w.dims2()?;
            let a = rnd(&[r, i], 0.2)?;
            let b = rnd(&[o, r], 0.2)?;
            let full = (w + (b.matmul(&a)? * s)?)?;
            let key = format!("{PFX}{}", lin(l, m));
            ad.insert(format!("{key}.lora_A.weight"), a);
            ad.insert(format!("{key}.lora_B.weight"), b);
            if dora {
                let mag = (rnd(&[o], 0.1)? + 1.0)?;
                let norm = full.sqr()?.sum(D::Minus1)?.sqrt()?;
                let k = (&mag / norm)?;
                merged.insert(format!("{}.weight", lin(l, m)), full.broadcast_mul(&k.reshape((o, 1))?)?);
                ad.insert(format!("{key}.lora_magnitude_vector"), mag);
            } else {
                merged.insert(format!("{}.weight", lin(l, m)), full);
            }
            if bias && m == "q_proj" {
                let bb = rnd(&[o], 0.3)?;
                let qb = &base[&format!("{}.bias", lin(l, m))];
                merged.insert(format!("{}.bias", lin(l, m)), (qb + (&bb * s)?)?);
                ad.insert(format!("{key}.lora_B.bias"), bb);
            }
        }
    }
    let cfg = serde_json::json!({"peft_type": "LORA", "r": r, "lora_alpha": alpha, "use_rslora": rs, "use_dora": dora, "lora_bias": bias});
    Ok((cfg, ad, merged))
}

fn m_lora(b: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    lora_like(b, false, false, false)
}
fn m_rslora_bias(b: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    lora_like(b, true, false, true)
}
fn m_dora(b: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    lora_like(b, false, true, false)
}

fn m_adalora(base: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let (r, alpha) = (6usize, 12.0f64);
    let (mut ad, mut merged) = (HashMap::new(), HashMap::new());
    for l in 0..2 {
        for m in ["k_proj", "up_proj"] {
            let w = &base[&format!("{}.weight", lin(l, m))];
            let (o, i) = w.dims2()?;
            let (a, b) = (rnd(&[r, i], 0.2)?, rnd(&[o, r], 0.2)?);
            let mut ev = rnd(&[r, 1], 0.5)?.to_vec2::<f32>()?;
            ev[1][0] = 0.0; // a pruned singular value
            let e = Tensor::new(ev, &Device::Cpu)?;
            let ae = a.broadcast_mul(&e)?;
            merged.insert(format!("{}.weight", lin(l, m)), (w + (b.matmul(&ae)? * (alpha / (r as f64 + 1e-5)))?)?);
            let key = format!("{PFX}{}", lin(l, m));
            ad.insert(format!("{key}.lora_A.weight"), a);
            ad.insert(format!("{key}.lora_B.weight"), b);
            ad.insert(format!("{key}.lora_E.weight"), e);
        }
    }
    Ok((serde_json::json!({"peft_type": "ADALORA", "r": r, "lora_alpha": alpha}), ad, merged))
}

fn m_vera(base: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let r = 8usize;
    let (va, vb) = (rnd(&[r, 96], 0.3)?, rnd(&[96, r], 0.3)?);
    let (mut ad, mut merged) = (HashMap::new(), HashMap::new());
    for l in 0..2 {
        for m in ["q_proj", "gate_proj", "down_proj"] {
            let w = &base[&format!("{}.weight", lin(l, m))];
            let (o, i) = w.dims2()?;
            let (lb, ld) = (rnd(&[o], 0.5)?, rnd(&[r], 0.5)?);
            let a = va.narrow(1, 0, i)?.broadcast_mul(&ld.reshape((r, 1))?)?;
            let b = vb.narrow(0, 0, o)?.broadcast_mul(&lb.reshape((o, 1))?)?;
            merged.insert(format!("{}.weight", lin(l, m)), (w + b.matmul(&a)?)?);
            let key = format!("{PFX}{}", lin(l, m));
            ad.insert(format!("{key}.vera_lambda_b"), lb);
            ad.insert(format!("{key}.vera_lambda_d"), ld);
        }
    }
    ad.insert("base_model.vera_A".into(), va);
    ad.insert("base_model.vera_B".into(), vb);
    Ok((serde_json::json!({"peft_type": "VERA", "r": r, "save_projection": true}), ad, merged))
}

fn m_loha(base: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let (r, alpha) = (4usize, 2.0f64);
    let (mut ad, mut merged) = (HashMap::new(), HashMap::new());
    for l in 0..2 {
        for m in ["q_proj", "up_proj"] {
            let w = &base[&format!("{}.weight", lin(l, m))];
            let (o, i) = w.dims2()?;
            let (w1a, w1b, w2a, w2b) = (rnd(&[o, r], 0.4)?, rnd(&[r, i], 0.4)?, rnd(&[o, r], 0.4)?, rnd(&[r, i], 0.4)?);
            let d = ((w1a.matmul(&w1b)? * w2a.matmul(&w2b)?)? * (alpha / r as f64))?;
            merged.insert(format!("{}.weight", lin(l, m)), (w + d)?);
            let key = format!("{PFX}{}", lin(l, m));
            for (n, t) in [("hada_w1_a", w1a), ("hada_w1_b", w1b), ("hada_w2_a", w2a), ("hada_w2_b", w2b)] {
                ad.insert(format!("{key}.{n}"), t);
            }
        }
    }
    Ok((serde_json::json!({"peft_type": "LOHA", "r": r, "alpha": alpha}), ad, merged))
}

fn m_lokr(base: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let (r, alpha) = (4usize, 4.0f64);
    let (mut ad, mut merged) = (HashMap::new(), HashMap::new());
    for l in 0..2 {
        let m = "o_proj"; // 64 x 64 = kron(8x4, 8x16)
        let w = &base[&format!("{}.weight", lin(l, m))];
        let w1 = rnd(&[8, 4], 0.3)?;
        let (w2a, w2b) = (rnd(&[8, r], 0.3)?, rnd(&[r, 16], 0.3)?);
        let d = (llm_core::adapter::kron(&w1, &w2a.matmul(&w2b)?)? * (alpha / r as f64))?;
        merged.insert(format!("{}.weight", lin(l, m)), (w + d)?);
        let key = format!("{PFX}{}", lin(l, m));
        ad.insert(format!("{key}.lokr_w1"), w1);
        ad.insert(format!("{key}.lokr_w2_a"), w2a);
        ad.insert(format!("{key}.lokr_w2_b"), w2b);
    }
    Ok((serde_json::json!({"peft_type": "LOKR", "r": r, "alpha": alpha}), ad, merged))
}

fn m_ia3(base: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let (mut ad, mut merged) = (HashMap::new(), HashMap::new());
    for l in 0..2 {
        for m in ["k_proj", "v_proj", "o_proj", "down_proj"] {
            let w = &base[&format!("{}.weight", lin(l, m))];
            let (o, i) = w.dims2()?;
            let key = format!("{PFX}{}", lin(l, m));
            if m == "down_proj" {
                let s = (rnd(&[i], 0.3)? + 1.0)?;
                merged.insert(format!("{}.weight", lin(l, m)), w.broadcast_mul(&s.reshape((1, i))?)?);
                ad.insert(format!("{key}.ia3_l"), s.reshape((1, i))?);
            } else {
                let s = (rnd(&[o], 0.3)? + 1.0)?;
                merged.insert(format!("{}.weight", lin(l, m)), w.broadcast_mul(&s.reshape((o, 1))?)?);
                if let Some(b) = base.get(&format!("{}.bias", lin(l, m))) {
                    merged.insert(format!("{}.bias", lin(l, m)), (b * &s)?);
                }
                ad.insert(format!("{key}.ia3_l"), s.reshape((o, 1))?);
            }
        }
    }
    let cfg = serde_json::json!({"peft_type": "IA3", "target_modules": ["k_proj", "v_proj", "o_proj", "down_proj"], "feedforward_modules": ["down_proj"]});
    Ok((cfg, ad, merged))
}

fn m_embed_and_head(base: &HashMap<String, Tensor>) -> Result<(serde_json::Value, HashMap<String, Tensor>, HashMap<String, Tensor>)> {
    let (r, alpha) = (4usize, 4.0f64);
    let e = &base["model.embed_tokens.weight"];
    let (v, h) = e.dims2()?;
    let (a, b) = (rnd(&[r, v], 0.3)?, rnd(&[h, r], 0.3)?);
    let head = rnd(&[v, h], 0.2)?;
    let mut merged = HashMap::new();
    merged.insert("model.embed_tokens.weight".to_string(), (e + (b.matmul(&a)?.t()? * (alpha / r as f64))?)?);
    merged.insert("lm_head.weight".to_string(), head.clone());
    let mut ad = HashMap::new();
    ad.insert(format!("{PFX}model.embed_tokens.lora_embedding_A"), a);
    ad.insert(format!("{PFX}model.embed_tokens.lora_embedding_B"), b);
    ad.insert(format!("{PFX}lm_head.modules_to_save.weight"), head);
    Ok((serde_json::json!({"peft_type": "LORA", "r": r, "lora_alpha": alpha, "modules_to_save": ["lm_head"]}), ad, merged))
}

const METHODS: &[(&str, Builder)] = &[
    ("lora", m_lora),
    ("rslora_lora_bias", m_rslora_bias),
    ("dora", m_dora),
    ("adalora", m_adalora),
    ("vera", m_vera),
    ("loha", m_loha),
    ("lokr", m_lokr),
    ("ia3", m_ia3),
    ("embedding_lora_and_modules_to_save", m_embed_and_head),
];

/// `base + Σ w · (merged − base)`: what a blend means, whatever the methods.
fn blend_weights(base: &HashMap<String, Tensor>, parts: &[(&HashMap<String, Tensor>, f32)]) -> Result<HashMap<String, Tensor>> {
    let mut out: HashMap<String, Tensor> = HashMap::new();
    for (merged, w) in parts {
        for (k, m) in merged.iter() {
            let b = base.get(k).ok_or_else(|| anyhow!("{k} is not in the base model"))?;
            let sum = out.get(k).unwrap_or(b);
            out.insert(k.clone(), (sum + ((m - b)? * *w as f64)?)?);
        }
    }
    Ok(out)
}

/// Every pair of methods, at weights other than 1, equals the checkpoint
/// merged with the same weights.
#[test]
fn blends_match_weights_merged_in_the_same_proportions() -> Result<()> {
    let _turn = gpu_turn();
    let base_dir = tmp("blend_base");
    write_model(&base_dir, &shape())?;
    let base_w = candle_core::safetensors::load(base_dir.join("model.safetensors"), &Device::Cpu)?;
    let mut b = CandleBackend::new();
    b.load_weights(&base_dir)?;
    let mut merged = Vec::new();
    // A second LoRA, so that two of one method are blended too.
    let all: Vec<_> = METHODS.iter().chain([&("lora2", m_lora as Builder)]).collect();
    for (i, (name, build)) in all.iter().enumerate() {
        let (cfg, ad, m) = build(&base_w)?;
        let dir = tmp(&format!("blend_{name}"));
        write_adapter(&dir, cfg, &ad)?;
        b.load_adapter(i as u32 + 1, &dir)?;
        merged.push(m);
        let _ = std::fs::remove_dir_all(&dir);
    }
    let dir = tmp("blend_merged");
    let merged_run = |parts: &[(usize, f32)]| -> Result<Vec<Vec<f32>>> {
        let parts: Vec<_> = parts.iter().map(|&(i, w)| (&merged[i], w)).collect();
        write_merged(&base_dir, &dir, &blend_weights(&base_w, &parts)?)?;
        let mut m = CandleBackend::new();
        m.load_weights(&dir)?;
        Ok(run(&m, &[None])?.swap_remove(0))
    };
    let mix = |parts: &[(usize, f32)]| AdapterMix::new(parts.iter().map(|&(i, w)| (i as u32 + 1, w)));
    let plain = run(&b, &[None, None])?;
    for i in 0..all.len() {
        for j in i + 1..all.len() {
            let (name, parts) = (format!("{} + {}", all[i].0, all[j].0), [(i, 0.6), (j, 0.3)]);
            let got = run_mixes(&b, &[mix(&parts)?])?;
            close(&got[0], &merged_run(&parts)?, &name)?;
            // Next to a base sequence, only its own rows change.
            let mixed = run_mixes(&b, &[mix(&parts)?, AdapterMix::default()])?;
            close(&mixed[0], &got[0], &format!("{name}, mixed batch"))?;
            close(&mixed[1], &plain[1], &format!("{name}, base row"))?;
        }
    }
    // Three at once, one subtracted; and one batch with different weights.
    let last = all.len() - 1;
    let three = [(0, 0.5), (last, -0.4), (5, 0.8)];
    let one = run_mixes(&b, &[mix(&three)?])?;
    close(&one[0], &merged_run(&three)?, "three adapters")?;
    let rows = run_mixes(&b, &[mix(&three)?, mix(&[(0, 0.5)])?, mix(&[(0, 1.0), (last, 0.25)])?, mix(&[(0, 1.0)])?])?;
    close(&rows[0], &one[0], "three adapters, mixed weights")?;
    close(&rows[3], &run_mixes(&b, &vec![mix(&[(0, 1.0)])?; 4])?[3], "one adapter next to blends")?;
    // The order of the parts and zero weights do not matter; full weight on
    // one adapter is that adapter.
    assert_eq!(mix(&[(3, 0.5), (0, 1.0), (3, -0.5)])?, AdapterMix::one(1));
    assert!(mix(&[(0, f32::NAN)]).is_err());
    assert!(b.check_adapters(&AdapterMix::one(99)).is_err());
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&base_dir);
    Ok(())
}

#[test]
fn every_adapter_method_matches_its_merged_weights() -> Result<()> {
    let _turn = gpu_turn();
    let base_dir = tmp("base");
    write_model(&base_dir, &shape())?;
    let base_w = candle_core::safetensors::load(base_dir.join("model.safetensors"), &Device::Cpu)?;
    let mut base = CandleBackend::new();
    base.load_weights(&base_dir)?;
    let plain = run(&base, &[None])?;

    for (id, (name, build)) in METHODS.iter().enumerate() {
        let id = id as u32 + 1;
        let (cfg, ad, merged) = build(&base_w)?;
        let ad_dir = tmp(&format!("ad_{name}"));
        write_adapter(&ad_dir, cfg, &ad)?;
        let mdir = tmp(&format!("merged_{name}"));
        write_merged(&base_dir, &mdir, &merged)?;
        let mut m = CandleBackend::new();
        m.load_weights(&mdir)?;
        let want = run(&m, &[None])?;

        base.load_adapter(id, &ad_dir)?;
        let got = run(&base, &[Some(id)])?;
        close(&got[0], &want[0], name)?;
        assert!(differs(&got[0], &plain[0]), "{name}: adapter had no effect");

        // Mixed batch: adapter, base, adapter (different prompt lengths).
        let mixed = run(&base, &[Some(id), None, Some(id)])?;
        let want3 = run(&m, &[None, None, None])?;
        let plain3 = run(&base, &[None, None, None])?;
        close(&mixed[0], &want3[0], &format!("{name} mixed seq 0"))?;
        close(&mixed[1], &plain3[1], &format!("{name} mixed seq 1 (base)"))?;
        close(&mixed[2], &want3[2], &format!("{name} mixed seq 2"))?;
        let _ = std::fs::remove_dir_all(&ad_dir);
        let _ = std::fs::remove_dir_all(&mdir);
    }
    // Unloaded adapters are refused, not ignored.
    base.unload_adapter(1);
    assert!(run(&base, &[Some(1)]).is_err());
    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = DType::F32;
    Ok(())
}

/// A base sequence prefills alone, then decodes next to an adapted one: its
/// history must be there whichever way each step is executed.
#[test]
fn a_base_sequence_keeps_its_history_when_an_adapted_one_joins() -> Result<()> {
    let _turn = gpu_turn();
    let base_dir = tmp("join");
    write_model(&base_dir, &shape())?;
    let base_w = candle_core::safetensors::load(base_dir.join("model.safetensors"), &Device::Cpu)?;
    let (cfg, ad, _) = m_lora(&base_w)?;
    let ad_dir = tmp("ad_join");
    write_adapter(&ad_dir, cfg, &ad)?;
    let mut b = CandleBackend::new();
    b.load_weights(&base_dir)?;
    b.load_adapter(1, &ad_dir)?;
    let per = 16 / b.kv_cache_config().block_size.max(1) as u32 + 1;
    // (sequence, tokens, adapter) per row; returns the first row's logits.
    let step = |rows: &[(u64, &[u32], Option<u32>)], prefill: &[bool]| -> Result<Vec<f32>> {
        let mut cu = vec![0u32];
        for r in rows {
            cu.push(cu[cu.len() - 1] + r.1.len() as u32);
        }
        let o = b.forward_pass(&BatchInput {
            seq_ids: rows.iter().map(|r| r.0).collect(),
            token_ids: rows.iter().flat_map(|r| r.1.to_vec()).collect(),
            cu_seqlens: cu,
            block_tables: rows.iter().map(|r| ((r.0 as u32 - 1) * per..r.0 as u32 * per).collect()).collect(),
            is_prefill: prefill.to_vec(),
            media: vec![],
            need_logits: vec![true; rows.len()],
            sampling: vec![],
            penalty_tokens: vec![],
            guesses: Vec::new(),
            adapters: rows.iter().map(|r| r.2.map(AdapterMix::one).unwrap_or_default()).collect(),
        })?;
        Ok(o.logits.ok_or_else(|| anyhow!("no logits"))?.swap_remove(0))
    };
    let prompt = [3u32, 14, 15, 92, 65];
    step(&[(1, &prompt, None)], &[true])?;
    let alone = step(&[(1, &[35], None)], &[false])?;
    b.clear_sequence(1);
    step(&[(1, &prompt, None)], &[true])?;
    let joined = step(&[(1, &[35], None), (2, &[8, 9, 7], Some(1))], &[false, true])?;
    close(&[joined], &[alone], "base row of a mixed step")?;
    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = std::fs::remove_dir_all(&ad_dir);
    Ok(())
}

/// Half-precision adapter files, as PEFT writes for half-precision models.
#[test]
fn a_half_precision_dora_adapter_loads() -> Result<()> {
    let _turn = gpu_turn();
    let base_dir = tmp("dora16");
    write_model(&base_dir, &shape())?;
    let base_w = candle_core::safetensors::load(base_dir.join("model.safetensors"), &Device::Cpu)?;
    let (cfg, ad, _) = m_dora(&base_w)?;
    let mut b = CandleBackend::new();
    b.load_weights(&base_dir)?;
    let plain = run(&b, &[None])?;
    for (id, dt) in [(1, DType::F16), (2, DType::BF16)] {
        let half = ad.iter().map(|(k, t)| Ok((k.clone(), t.to_dtype(dt)?))).collect::<Result<HashMap<_, _>>>()?;
        let dir = tmp(&format!("ad_{dt:?}"));
        write_adapter(&dir, cfg.clone(), &half)?;
        b.load_adapter(id, &dir)?;
        assert!(differs(&run(&b, &[Some(id)])?[0], &plain[0]), "{dt:?}: adapter had no effect");
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_dir_all(&base_dir);
    Ok(())
}

#[test]
fn adapters_for_missing_layers_and_unsupported_methods_are_refused() -> Result<()> {
    let _turn = gpu_turn();
    let base_dir = tmp("refuse");
    write_model(&base_dir, &shape())?;
    let mut base = CandleBackend::new();
    base.load_weights(&base_dir)?;
    let mut ad = HashMap::new();
    ad.insert(format!("{PFX}model.layers.0.self_attn.qkv_proj.lora_A.weight"), rnd(&[2, 64], 0.1)?);
    ad.insert(format!("{PFX}model.layers.0.self_attn.qkv_proj.lora_B.weight"), rnd(&[128, 2], 0.1)?);
    let d1 = tmp("refuse_missing");
    write_adapter(&d1, serde_json::json!({"peft_type": "LORA", "r": 2, "lora_alpha": 2}), &ad)?;
    let e = base.load_adapter(1, &d1).err().ok_or_else(|| anyhow!("missing layer accepted"))?;
    assert!(format!("{e:#}").contains("not a linear layer"), "{e:#}");
    let d2 = tmp("refuse_prompt");
    write_adapter(&d2, serde_json::json!({"peft_type": "PROMPT_TUNING"}), &ad)?;
    let e = base.load_adapter(2, &d2).err().ok_or_else(|| anyhow!("prompt tuning accepted"))?;
    assert!(format!("{e:#}").contains("virtual tokens"), "{e:#}");
    // Wrong rank shapes.
    let mut bad = HashMap::new();
    bad.insert(format!("{PFX}model.layers.0.self_attn.q_proj.lora_A.weight"), rnd(&[2, 63], 0.1)?);
    bad.insert(format!("{PFX}model.layers.0.self_attn.q_proj.lora_B.weight"), rnd(&[64, 2], 0.1)?);
    let d3 = tmp("refuse_shape");
    write_adapter(&d3, serde_json::json!({"peft_type": "LORA", "r": 2, "lora_alpha": 2}), &bad)?;
    assert!(base.load_adapter(3, &d3).is_err());
    for d in [base_dir, d1, d2, d3] {
        let _ = std::fs::remove_dir_all(d);
    }
    Ok(())
}

/// Real adapters written by PEFT itself, compared with PEFT's own float32
/// outputs (`reference.json`: last-position logits + 16 greedy tokens).
/// `LLM_PEFT_BASE=<hf model dir> LLM_PEFT_REFS=<dir of adapters> cargo test
/// --release -p llm-core --test adapter_tests -- --ignored --nocapture`
#[test]
#[ignore]
fn real_peft_adapters_match_peft() -> Result<()> {
    let _turn = gpu_turn();
    let (Some(base), Some(refs)) = (std::env::var_os("LLM_PEFT_BASE"), std::env::var_os("LLM_PEFT_REFS")) else {
        return Err(anyhow!("set LLM_PEFT_BASE and LLM_PEFT_REFS"));
    };
    let mut b = CandleBackend::new();
    b.load_weights(Path::new(&base))?;
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&refs)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("reference.json").exists()).collect();
    dirs.sort();
    let mut failures = Vec::new();
    for (i, dir) in dirs.iter().enumerate() {
        let name = dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json"))?)?;
        let ids = |k: &str| -> Vec<u32> { r[k].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()).unwrap_or_default() };
        let prompt = ids("prompt");
        let want_tokens = ids("greedy");
        let want_logits: Vec<f32> = r["logits"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect()).unwrap_or_default();
        // A blend names its adapters (sibling directories) and their weights.
        let mix = match r["parts"].as_object() {
            Some(parts) => {
                let mut mix = Vec::new();
                for (j, (part, w)) in parts.iter().enumerate() {
                    let id = (i * 100 + j) as u32 + 1000;
                    b.load_adapter(id, &Path::new(&refs).join(part))?;
                    mix.push((id, w.as_f64().ok_or_else(|| anyhow!("{name}: weight of {part}"))? as f32));
                }
                AdapterMix::new(mix)?
            }
            None => {
                b.load_adapter(i as u32 + 1, dir)?;
                AdapterMix::one(i as u32 + 1)
            }
        };
        let bs = b.kv_cache_config().block_size.max(1) as u32;
        let blocks: Vec<u32> = (0..(64 / bs + 1)).collect();
        let mut hist = prompt.clone();
        let mut got = Vec::new();
        let mut first_logits = Vec::new();
        for step in 0..=want_tokens.len() {
            let toks = if step == 0 { prompt.clone() } else { vec![*hist.last().ok_or_else(|| anyhow!("empty"))?] };
            let batch = BatchInput {
                seq_ids: vec![1],
                cu_seqlens: vec![0, toks.len() as u32],
                token_ids: toks,
                block_tables: vec![blocks.clone()],
                is_prefill: vec![step == 0],
                media: vec![],
                need_logits: vec![step == 0],
                sampling: vec![],
                penalty_tokens: vec![],
                guesses: Vec::new(),
                adapters: vec![mix.clone()],
            };
            let o = b.forward_pass(&batch)?;
            if step == 0 {
                first_logits = o.logits.ok_or_else(|| anyhow!("no logits"))?.remove(0);
            }
            if step < want_tokens.len() {
                got.push(o.next_tokens[0]);
            }
            hist.push(o.next_tokens[0]);
        }
        b.clear_sequence(1);
        let max = first_logits.iter().zip(&want_logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = want_logits.iter().map(|v| v.abs()).fold(1f32, f32::max);
        let argmax = first_logits.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0;
        let want_argmax = want_logits.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0;
        println!("    argmax(engine logits) {argmax}, argmax(peft logits) {want_argmax}, engine next token {}", got.first().copied().unwrap_or(0));
        let same = got == want_tokens;
        println!("{name:>16}: logits max |diff| {max:.2e} (scale {scale:.1}); greedy 16 tokens {}", if same { "identical" } else { "DIFFER" });
        if !same {
            println!("    got  {got:?}\n    want {want_tokens:?}");
        }
        if !same || max > 1e-3 * scale {
            failures.push(format!("{name}: got {got:?} want {want_tokens:?}, logits diff {max}"));
        }
    }
    if !failures.is_empty() {
        return Err(anyhow!("{}", failures.join("\n")));
    }
    Ok(())
}

/// Every method split over two tensor-parallel ranks (threads sharing an
/// in-process group) gives the single-rank adapter logits, including
/// per-row scales (DoRA, IA3) on row-parallel layers and VeRA's shared
/// projections.
#[test]
fn every_adapter_method_matches_under_tensor_parallelism() -> Result<()> {
    let _turn = gpu_turn();
    let base_dir = tmp("tp_base");
    write_model(&base_dir, &shape())?;
    let base_w = candle_core::safetensors::load(base_dir.join("model.safetensors"), &Device::Cpu)?;
    let mut dirs = Vec::new();
    for (name, build) in METHODS {
        let (cfg, ad, _) = build(&base_w)?;
        let d = tmp(&format!("tp_ad_{name}"));
        write_adapter(&d, cfg, &ad)?;
        dirs.push(d);
    }
    let mut single = CandleBackend::new();
    single.load_weights(&base_dir)?;
    let mut want = Vec::new();
    for (i, d) in dirs.iter().enumerate() {
        single.load_adapter(i as u32 + 1, d)?;
        want.push(run(&single, &[Some(i as u32 + 1), None])?);
    }
    // Every method at once.
    let all = AdapterMix::new((1..=dirs.len() as u32).map(|id| (id, 0.2)))?;
    want.push(run_mixes(&single, &[all.clone(), AdapterMix::default()])?);

    let group = llm_core::tp::LocalGroup::new(2);
    let handles: Vec<_> = (0..2)
        .map(|r| {
            let (member, base_dir, dirs, all) = (group.member(r), base_dir.clone(), dirs.clone(), all.clone());
            std::thread::spawn(move || -> Result<Vec<Vec<Vec<Vec<f32>>>>> {
                let mut b = CandleBackend::new();
                b.set_tensor_parallel(member);
                b.load_weights(&base_dir)?;
                let mut out = Vec::new();
                for (i, d) in dirs.iter().enumerate() {
                    b.load_adapter(i as u32 + 1, d)?;
                    out.push(run(&b, &[Some(i as u32 + 1), None])?);
                }
                out.push(run_mixes(&b, &[all, AdapterMix::default()])?);
                Ok(out)
            })
        })
        .collect();
    for (r, h) in handles.into_iter().enumerate() {
        let got = h.join().map_err(|_| anyhow!("rank {r} panicked"))??;
        for ((name, g), w) in METHODS.iter().map(|m| m.0).chain(["all blended"]).zip(&got).zip(&want) {
            close(&g[0], &w[0], &format!("{name} tp rank {r}"))?;
            close(&g[1], &w[1], &format!("{name} tp rank {r} (base row)"))?;
        }
    }
    for d in dirs.iter().chain([&base_dir]) {
        let _ = std::fs::remove_dir_all(d);
    }
    Ok(())
}
