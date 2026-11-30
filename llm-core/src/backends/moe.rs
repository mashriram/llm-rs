//! Sparse Mixture-of-Experts (MoE) execution (Mixtral, Qwen2/3-MoE, DeepSeek-V2/V3,
//! Gemma-4 MoE, Llama-4 Maverick/Scout).
//!
//! Hardware- and quantization-agnostic: routes each token to its Top-K experts
//! via softmax(router(x)), dispatches only active experts through `run_proj`
//! (so every expert weight can live as a compact `QMatMul` or dense tensor),
//! and optionally adds a shared expert residual.

use anyhow::Result;
use candle_core::{DType, Tensor};
use serde::{Deserialize, Serialize};
use crate::types::HiddenAct;

/// Weights for one MoE expert (SwiGLU / GeGLU gated MLP).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeExpertWeights {
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

/// 3D stacked GGUF MoE expert tensors (`[num_experts, out_dim, in_dim]`)
/// with optional gated shared expert (`ffn_gate_inp_shexp.weight`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedMoeExperts {
    pub gate_exps: String,
    pub up_exps: String,
    pub down_exps: String,
    pub shared_expert_gate: Option<String>,
}

fn apply_act(t: &Tensor, act: HiddenAct) -> Result<Tensor> {
    match act {
        HiddenAct::SiLU => Ok(candle_nn::ops::silu(t)?),
        HiddenAct::GeLU => Ok(t.gelu()?),
        HiddenAct::ReLU2 => Ok(t.relu()?.sqr()?),
    }
}

/// Pure-device (zero host sync, CUDA-graph capture-safe) Top-K routing mask.
/// Given softmax probabilities `probs` of shape `[T, E]`, returns `[T, E]` where
/// only each token's Top-K entries are non-zero (optionally renormalized to sum to 1).
fn device_topk_weights(probs: &Tensor, k: usize, norm_topk_prob: bool) -> Result<Tensor> {
    let (t, e) = probs.dims2()?;
    let dev = probs.device();
    let e_range = Tensor::arange(0u32, e as u32, dev)?.unsqueeze(0)?; // [1, E]
    let mut remaining = probs.clone();
    let mut mask = Tensor::zeros((t, e), DType::F32, dev)?;
    let ones = Tensor::ones((t, e), DType::F32, dev)?;

    for _ in 0..k {
        let best_idx = remaining.argmax_keepdim(1)?; // [T, 1] u32
        let one_hot = e_range.broadcast_eq(&best_idx)?.to_dtype(DType::F32)?; // [T, E]
        mask = (mask + &one_hot)?;
        let inv = (&ones - &one_hot)?;
        remaining = (remaining * inv)?;
    }

    let selected = (probs * mask)?;
    if norm_topk_prob {
        let denom = (selected.sum_keepdim(1)? + 1e-9f64)?;
        Ok(selected.broadcast_div(&denom)?)
    } else {
        Ok(selected)
    }
}

/// Execute a sparse Top-K Mixture-of-Experts block on `x` of shape `[1, T, H]`.
///
/// For `experts.len() <= 8` (e.g. Mixtral-8x7B), runs a 100% on-device static-shape
/// Top-K path with zero CPU-GPU syncs so the entire MoE layer is CUDA-graph capture-safe.
/// For larger expert counts (`> 8`, e.g. 60-expert Qwen-MoE), dispatches only active
/// experts sparsely while piecewise CUDA graphs capture all surrounding attention/norm blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe<FProj>(
    x: &Tensor,
    router_weight: &str,
    experts: &[MoeExpertWeights],
    shared_expert: Option<&MoeExpertWeights>,
    top_k: usize,
    norm_topk_prob: bool,
    act: HiddenAct,
    mut run_proj: FProj,
) -> Result<Tensor>
where
    FProj: FnMut(&Tensor, &str) -> Result<Tensor>,
{
    let (b_sz, seq_len, hidden) = x.dims3()?;
    let orig_dtype = x.dtype();
    let dev = x.device().clone();
    let total_tokens = b_sz * seq_len;
    let x_flat = x.reshape((total_tokens, hidden))?;

    // 1. Router logits [1, T, E] -> softmax probabilities
    let router_logits = run_proj(x, router_weight)?
        .to_dtype(DType::F32)?
        .reshape((total_tokens, experts.len()))?;
    let probs = candle_nn::ops::softmax(&router_logits, candle_core::D::Minus1)?;
    let n_experts = experts.len();
    let k = top_k.clamp(1, n_experts.max(1));

    // 2. Accumulate weighted expert outputs in F32
    let mut acc = Tensor::zeros((total_tokens, hidden), DType::F32, &dev)?;
    if n_experts <= 8 {
        // Zero-sync pure-device Top-K MoE (100% CUDA-graph capture-safe)
        let route_w = device_topk_weights(&probs, k, norm_topk_prob)?; // [T, E]
        for (e_idx, expert) in experts.iter().enumerate() {
            let gate = run_proj(x, &expert.gate_proj)?;
            let up = run_proj(x, &expert.up_proj)?;
            let inter = (apply_act(&gate, act)? * up)?;
            let down = run_proj(&inter, &expert.down_proj)?
                .reshape((total_tokens, hidden))?
                .to_dtype(DType::F32)?;
            let w_col = route_w.narrow(1, e_idx, 1)?; // [T, 1]
            acc = (acc + down.broadcast_mul(&w_col)?)?;
        }
    } else {
        let probs_vec: Vec<f32> = probs.flatten_all()?.to_vec1()?;
        let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
        for t in 0..total_tokens {
            let row = &probs_vec[t * n_experts..(t + 1) * n_experts];
            let mut idx_val: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            idx_val.sort_by(|a, b| b.1.total_cmp(&a.1));
            idx_val.truncate(k);
            let sum: f32 = idx_val.iter().map(|(_, v)| *v).sum();
            for (e_idx, prob) in idx_val {
                let w = if norm_topk_prob && sum > 1e-9 { prob / sum } else { prob };
                expert_tokens[e_idx].push((t, w));
            }
        }
        for (e_idx, assignments) in expert_tokens.iter().enumerate() {
            if assignments.is_empty() {
                continue;
            }
            let tok_indices: Vec<u32> = assignments.iter().map(|(t, _)| *t as u32).collect();
            let tok_weights: Vec<f32> = assignments.iter().map(|(_, w)| *w).collect();
            let idx_t = Tensor::from_vec(tok_indices, (assignments.len(),), &dev)?;
            let w_t = Tensor::from_vec(tok_weights, (assignments.len(), 1), &dev)?;

            let x_sel = x_flat.index_select(&idx_t, 0)?.unsqueeze(0)?; // [1, M, H]
            let expert = &experts[e_idx];
            let gate = run_proj(&x_sel, &expert.gate_proj)?;
            let up = run_proj(&x_sel, &expert.up_proj)?;
            let inter = (apply_act(&gate, act)? * up)?;
            let down = run_proj(&inter, &expert.down_proj)?
                .squeeze(0)?
                .to_dtype(DType::F32)?; // [M, H]
            let weighted = down.broadcast_mul(&w_t)?;
            acc = acc.index_add(&idx_t, &weighted, 0)?;
        }
    }

    // 3. Optional shared expert residual (DeepSeek-V2/V3, Qwen2/3-MoE)
    if let Some(sh) = shared_expert {
        let gate = run_proj(x, &sh.gate_proj)?;
        let up = run_proj(x, &sh.up_proj)?;
        let inter = (apply_act(&gate, act)? * up)?;
        let down = run_proj(&inter, &sh.down_proj)?
            .reshape((total_tokens, hidden))?
            .to_dtype(DType::F32)?;
        acc = (acc + down)?;
    }

    let out = acc.reshape((b_sz, seq_len, hidden))?;
    if out.dtype() != orig_dtype {
        Ok(out.to_dtype(orig_dtype)?)
    } else {
        Ok(out)
    }
}

/// Execute a GGUF 3D-stacked sparse Top-K MoE block (`[E, out, in]`) with
/// optional sigmoid-gated shared expert (e.g. Qwen1.5-MoE / Qwen2-MoE / Mixtral GGUF).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_packed_moe<FProj, F3d, FWeight>(
    x: &Tensor,
    router_weight: &str,
    packed: &PackedMoeExperts,
    shared_expert: Option<&MoeExpertWeights>,
    top_k: usize,
    norm_topk_prob: bool,
    act: HiddenAct,
    local_cache: &mut std::collections::HashMap<String, Tensor>,
    mut run_proj: FProj,
    mut get_3d_weight: F3d,
    mut get_weight: FWeight,
) -> Result<Tensor>
where
    FProj: FnMut(&Tensor, &str, &mut std::collections::HashMap<String, Tensor>) -> Result<Tensor>,
    F3d: FnMut(&str, &mut std::collections::HashMap<String, Tensor>) -> Result<Tensor>,
    FWeight: FnMut(&str, &mut std::collections::HashMap<String, Tensor>) -> Result<Tensor>,
{
    let (b_sz, seq_len, hidden) = x.dims3()?;
    let orig_dtype = x.dtype();
    let dev = x.device().clone();
    let total_tokens = b_sz * seq_len;
    let x_flat = x.reshape((total_tokens, hidden))?.to_dtype(DType::F32)?;

    let router_logits = run_proj(x, router_weight, local_cache)?.to_dtype(DType::F32)?;
    let n_experts = router_logits.dim(candle_core::D::Minus1)?;
    let router_2d = router_logits.reshape((total_tokens, n_experts))?;
    let probs = candle_nn::ops::softmax(&router_2d, candle_core::D::Minus1)?;
    let probs_vec: Vec<f32> = probs.flatten_all()?.to_vec1()?;
    let k = top_k.clamp(1, n_experts.max(1));

    let mut expert_tokens: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
    for t in 0..total_tokens {
        let row = &probs_vec[t * n_experts..(t + 1) * n_experts];
        let mut idx_val: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        idx_val.sort_by(|a, b| b.1.total_cmp(&a.1));
        idx_val.truncate(k);
        let sum: f32 = idx_val.iter().map(|(_, v)| *v).sum();
        for (e_idx, prob) in idx_val {
            let w = if norm_topk_prob && sum > 1e-9 { prob / sum } else { prob };
            expert_tokens[e_idx].push((t, w));
        }
    }

    // Transiently dequantize the 3D expert tensors for this layer only (dropped on return).
    let gate_3d = get_3d_weight(&packed.gate_exps, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    let up_3d = get_3d_weight(&packed.up_exps, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    let down_3d = get_3d_weight(&packed.down_exps, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;

    let mut acc = Tensor::zeros((total_tokens, hidden), DType::F32, &dev)?;
    for (e_idx, assignments) in expert_tokens.iter().enumerate() {
        if assignments.is_empty() {
            continue;
        }
        let tok_indices: Vec<u32> = assignments.iter().map(|(t, _)| *t as u32).collect();
        let tok_weights: Vec<f32> = assignments.iter().map(|(_, w)| *w).collect();
        let idx_t = Tensor::from_vec(tok_indices, (assignments.len(),), &dev)?;
        let w_t = Tensor::from_vec(tok_weights, (assignments.len(), 1), &dev)?;

        let x_sel = x_flat.index_select(&idx_t, 0)?; // [M, H]
        let g_w = gate_3d.get(e_idx)?;               // [D, H]
        let u_w = up_3d.get(e_idx)?;                 // [D, H]
        let d_w = down_3d.get(e_idx)?;               // [H, D]
        let gate = x_sel.matmul(&g_w.t()?)?;
        let up = x_sel.matmul(&u_w.t()?)?;
        let inter = (apply_act(&gate, act)? * up)?;
        let down = inter.matmul(&d_w.t()?)?;
        let weighted = down.broadcast_mul(&w_t)?;
        acc = acc.index_add(&idx_t, &weighted, 0)?;
    }

    if let Some(sh) = shared_expert {
        let gate = run_proj(x, &sh.gate_proj, local_cache)?;
        let up = run_proj(x, &sh.up_proj, local_cache)?;
        let inter = (apply_act(&gate, act)? * up)?;
        let mut down = run_proj(&inter, &sh.down_proj, local_cache)?
            .reshape((total_tokens, hidden))?
            .to_dtype(DType::F32)?;
        if let Some(ref sh_gate_name) = packed.shared_expert_gate {
            let gw = get_weight(sh_gate_name, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?.reshape((hidden, 1))?;
            let sh_scale = candle_nn::ops::sigmoid(&x_flat.matmul(&gw)?)?;
            down = down.broadcast_mul(&sh_scale)?;
        }
        acc = (acc + down)?;
    }

    let out = acc.reshape((b_sz, seq_len, hidden))?;
    if out.dtype() != orig_dtype {
        Ok(out.to_dtype(orig_dtype)?)
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    #[test]
    fn moe_top1_routes_to_selected_expert() {
        let dev = Device::Cpu;
        // 2 tokens, hidden=2, 2 experts
        let x = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, 2, 2), &dev).unwrap();
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        // Router identity -> token 0 picks expert 0, token 1 picks expert 1
        weights.insert("router".into(), Tensor::from_vec(vec![10.0f32, 0.0, 0.0, 10.0], (2, 2), &dev).unwrap());
        // Expert 0 scales by 1.0, Expert 1 scales by 2.0
        for (name, scale) in [("e0", 1.0f32), ("e1", 2.0f32)] {
            let eye = Tensor::from_vec(vec![scale, 0.0, 0.0, scale], (2, 2), &dev).unwrap();
            weights.insert(format!("{name}.gate"), eye.clone());
            weights.insert(format!("{name}.up"), eye.clone());
            weights.insert(format!("{name}.down"), Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (2, 2), &dev).unwrap());
        }
        let experts = vec![
            MoeExpertWeights { gate_proj: "e0.gate".into(), up_proj: "e0.up".into(), down_proj: "e0.down".into() },
            MoeExpertWeights { gate_proj: "e1.gate".into(), up_proj: "e1.up".into(), down_proj: "e1.down".into() },
        ];
        let out = run_moe(&x, "router", &experts, None, 1, true, HiddenAct::SiLU, |inp, name| {
            let w = weights.get(name).unwrap();
            let (b, m, k) = inp.dims3()?;
            let y = inp.reshape((b * m, k))?.matmul(&w.t()?)?;
            Ok(y.reshape((b, m, w.dim(0)?))?)
        }).unwrap();
        let v: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        // Token 0: silu(1)*1 = 0.7310586
        assert!((v[0] - 0.7310586).abs() < 1e-4, "v={v:?}");
        assert!(v[1].abs() < 1e-4);
        // Token 1: silu(2)*2 = 3.523188
        assert!(v[2].abs() < 1e-4);
        assert!((v[3] - 3.523188).abs() < 1e-4, "v={v:?}");
    }
}
