//! Sparse Mixture-of-Experts (MoE) execution (Mixtral, Qwen1.5/2/3-MoE, DeepSeek-V2/V3,
//! Gemma-4 MoE, Llama-4 Maverick/Scout).
//!
//! Hardware- and quantization-agnostic, strictly sparse (never executes inactive experts):
//!
//! 1. **On-device Top-K routing (`device_topk_indices_and_weights`)**: computes exact
//!    `[T, K]` expert indices and normalized weights directly on the active device (no
//!    full `[T, E]` GPU→CPU transfer or host sort).
//! 2. **CUDA fused quantized packed MoE (`QTensor::indexed_moe_forward`)**: when 3D
//!    stacked GGUF expert tensors (`[E, out, in]`) live on CUDA in a supported GGML
//!    quant format (`Q2_K..Q6_K`, `Q8_0`), executes ALL active experts in a single
//!    fused quantized CUDA kernel — zero host sync, zero inactive expert compute, zero
//!    FP32 dequantization, and 100% CUDA-graph capture-safe.
//! 3. **Per-expert quantized slicing (`slice_qtensor_expert`)**: when packed 3D expert
//!    tensors live on CPU/Metal or in a non-fused quant format, slices ONLY the active
//!    expert's raw quantized byte range into a 2D `QTensor` → `QMatMul` — never
//!    dequantizing or uploading the `E - K` inactive experts and never inflating to FP32.
//! 4. **Unpacked sparse MoE (`run_moe`)**: groups tokens by active expert and executes
//!    only active experts in batched projections, regardless of `E` (never runs inactive
//!    experts even for `E <= 8`).

use std::borrow::Cow;
use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor};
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

/// Pure-device Top-K routing: given softmax probabilities `probs` of shape `[T, E]` (F32),
/// returns `(topk_ids: [T, K] u32, topk_weights: [T, K] f32)` entirely on-device with zero
/// CPU synchronization.
pub(crate) fn device_topk_indices_and_weights(
    probs: &Tensor,
    k: usize,
    norm_topk_prob: bool,
) -> Result<(Tensor, Tensor)> {
    let (t, e) = probs.dims2()?;
    let k = k.clamp(1, e.max(1));
    let dev = probs.device();
    let e_range = Tensor::arange(0u32, e as u32, dev)?.unsqueeze(0)?; // [1, E]
    let ones = Tensor::ones((t, e), DType::F32, dev)?;
    let mut remaining = probs.clone();
    let mut idx_cols = Vec::with_capacity(k);
    let mut val_cols = Vec::with_capacity(k);

    for _ in 0..k {
        let best_idx = remaining.argmax_keepdim(1)?; // [T, 1] u32
        let one_hot = e_range.broadcast_eq(&best_idx)?.to_dtype(DType::F32)?; // [T, E]
        let best_val = (&remaining * &one_hot)?.sum_keepdim(1)?; // [T, 1] f32
        idx_cols.push(best_idx);
        val_cols.push(best_val);
        let inv = (&ones - &one_hot)?;
        remaining = (remaining * inv)?;
    }

    let topk_ids = if idx_cols.len() == 1 {
        idx_cols.into_iter().next().ok_or_else(|| anyhow!("empty topk"))?
    } else {
        Tensor::cat(&idx_cols, 1)?
    };
    let mut topk_w = if val_cols.len() == 1 {
        val_cols.into_iter().next().ok_or_else(|| anyhow!("empty topk"))?
    } else {
        Tensor::cat(&val_cols, 1)?
    };
    if norm_topk_prob {
        let denom = (topk_w.sum_keepdim(1)? + 1e-9f64)?;
        topk_w = topk_w.broadcast_div(&denom)?;
    }
    Ok((topk_ids.contiguous()?, topk_w.contiguous()?))
}

/// Group `(token_idx, weight)` assignments per active expert from compact `[T, K]`
/// device Top-K outputs (transfers only `T * K` elements instead of `T * E`, and does
/// zero sorting on CPU).
fn group_active_experts(
    topk_ids: &Tensor,
    topk_w: &Tensor,
    n_experts: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    let (t, k) = topk_ids.dims2()?;
    let ids_vec: Vec<u32> = topk_ids.flatten_all()?.to_vec1()?;
    let w_vec: Vec<f32> = topk_w.flatten_all()?.to_vec1()?;
    let mut expert_tokens: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_experts];
    for tok in 0..t {
        for slot in 0..k {
            let e_idx = ids_vec[tok * k + slot] as usize;
            let w = w_vec[tok * k + slot];
            if e_idx < n_experts {
                expert_tokens[e_idx].push((tok as u32, w));
            }
        }
    }
    Ok(expert_tokens)
}

/// Returns `true` iff a 3D `QTensor` can execute directly via `QTensor::indexed_moe_forward`
/// (single fused quantized CUDA kernel, zero host sync, zero FP32 dequant).
pub(crate) fn qtensor_supports_fused_cuda_moe(qt: &QTensor) -> bool {
    matches!(qt.device(), Device::Cuda(_))
        && qt.rank() == 3
        && matches!(
            qt.dtype(),
            GgmlDType::Q8_0
                | GgmlDType::Q2K
                | GgmlDType::Q3K
                | GgmlDType::Q4K
                | GgmlDType::Q5K
                | GgmlDType::Q6K
        )
}

/// Slice a single active expert `e_idx` out of a 3D `[E, out, in]` `QTensor` WITHOUT
/// dequantizing the other `E - 1` inactive experts, preserving its native quantized
/// representation as a 2D `QMatMul` on `target_dev`.
fn slice_qtensor_expert_qmatmul(
    qt: &QTensor,
    e_idx: usize,
    target_dev: &Device,
) -> Result<QMatMul> {
    let dims = qt.shape().dims();
    if dims.len() != 3 || e_idx >= dims[0] {
        return Err(anyhow!(
            "slice_qtensor_expert_qmatmul: invalid expert {e_idx} for shape {dims:?}"
        ));
    }
    let raw = qt.data()?;
    let n_experts = dims[0];
    let bytes_per_expert = raw.len() / n_experts;
    let start = e_idx * bytes_per_expert;
    let end = start + bytes_per_expert;
    let slice_bytes = &raw[start..end];
    let storage = QStorage::from_data(Cow::Borrowed(slice_bytes), target_dev, qt.dtype())?;
    let expert_qt = QTensor::new(storage, (dims[1], dims[2]))?;
    Ok(QMatMul::from_qtensor(expert_qt)?)
}

/// Execute a strictly sparse Top-K Mixture-of-Experts block on `x` of shape `[1, T, H]`.
///
/// Computes Top-K on-device and executes **only active experts** in batched projections
/// (never runs inactive experts, regardless of `E`).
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

    // 1. Router logits [1, T, E] -> on-device softmax + on-device Top-K
    let router_logits = run_proj(x, router_weight)?
        .to_dtype(DType::F32)?
        .reshape((total_tokens, experts.len()))?;
    let probs = candle_nn::ops::softmax(&router_logits, candle_core::D::Minus1)?;
    let n_experts = experts.len();
    let k = top_k.clamp(1, n_experts.max(1));
    let (topk_ids, topk_w) = device_topk_indices_and_weights(&probs, k, norm_topk_prob)?;

    // 2. Group tokens by active expert and execute ONLY active experts (strictly sparse)
    let expert_tokens = group_active_experts(&topk_ids, &topk_w, n_experts)?;
    let mut acc = Tensor::zeros((total_tokens, hidden), DType::F32, &dev)?;
    for (e_idx, assignments) in expert_tokens.iter().enumerate() {
        if assignments.is_empty() {
            continue;
        }
        let tok_indices: Vec<u32> = assignments.iter().map(|(t, _)| *t).collect();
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
///
/// - **Fast path (CUDA GPU-resident `QTensor`s):** executes `QTensor::indexed_moe_forward`
///   entirely on GPU — zero host sync, zero inactive experts, zero FP32 dequant, and
///   100% CUDA-graph capture-safe.
/// - **Fallback (CPU/Metal/spilled `QTensor`s):** slices ONLY the active experts' raw
///   quantized bytes into 2D `QMatMul`s — never dequantizing or uploading inactive experts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_packed_moe<FProj, FWeight>(
    x: &Tensor,
    router_weight: &str,
    packed: &PackedMoeExperts,
    shared_expert: Option<&MoeExpertWeights>,
    top_k: usize,
    norm_topk_prob: bool,
    act: HiddenAct,
    local_cache: &mut HashMap<String, Tensor>,
    quantized_weights: &HashMap<String, QTensor>,
    mut run_proj: FProj,
    mut get_weight: FWeight,
) -> Result<Tensor>
where
    FProj: FnMut(&Tensor, &str, &mut HashMap<String, Tensor>) -> Result<Tensor>,
    FWeight: FnMut(&str, &mut HashMap<String, Tensor>) -> Result<Tensor>,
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
    let k = top_k.clamp(1, n_experts.max(1));
    let (topk_ids, topk_w) = device_topk_indices_and_weights(&probs, k, norm_topk_prob)?;

    let g_qt_opt = quantized_weights.get(&packed.gate_exps);
    let u_qt_opt = quantized_weights.get(&packed.up_exps);
    let d_qt_opt = quantized_weights.get(&packed.down_exps);

    let mut acc = if let (Some(g_qt), Some(u_qt), Some(d_qt)) = (g_qt_opt, u_qt_opt, d_qt_opt) {
        if qtensor_supports_fused_cuda_moe(g_qt)
            && qtensor_supports_fused_cuda_moe(u_qt)
            && qtensor_supports_fused_cuda_moe(d_qt)
        {
            // Fused quantized CUDA MoE: zero host sync, zero inactive experts, zero FP32 bloat!
            let x_3d = x_flat.unsqueeze(1)?; // [T, 1, H]
            let gate = g_qt.indexed_moe_forward(&x_3d, &topk_ids)?; // [T, K, D]
            let up = u_qt.indexed_moe_forward(&x_3d, &topk_ids)?;   // [T, K, D]
            let inter = (apply_act(&gate, act)? * up)?;
            let down = d_qt.indexed_moe_forward(&inter, &topk_ids)?; // [T, K, H]
            down.broadcast_mul(&topk_w.unsqueeze(2)?)?.sum(1)?       // [T, H]
        } else {
            // Per-expert quantized byte slicing: touches ONLY the K active experts,
            // preserving quantized storage with zero full-3D FP32 dequantization!
            let expert_tokens = group_active_experts(&topk_ids, &topk_w, n_experts)?;
            let mut acc = Tensor::zeros((total_tokens, hidden), DType::F32, &dev)?;
            for (e_idx, assignments) in expert_tokens.iter().enumerate() {
                if assignments.is_empty() {
                    continue;
                }
                let tok_indices: Vec<u32> = assignments.iter().map(|(t, _)| *t).collect();
                let tok_weights: Vec<f32> = assignments.iter().map(|(_, w)| *w).collect();
                let idx_t = Tensor::from_vec(tok_indices, (assignments.len(),), &dev)?;
                let w_t = Tensor::from_vec(tok_weights, (assignments.len(), 1), &dev)?;

                let x_sel = x_flat.index_select(&idx_t, 0)?; // [M, H]
                let g_qm = slice_qtensor_expert_qmatmul(g_qt, e_idx, &dev)?;
                let u_qm = slice_qtensor_expert_qmatmul(u_qt, e_idx, &dev)?;
                let d_qm = slice_qtensor_expert_qmatmul(d_qt, e_idx, &dev)?;

                let gate = g_qm.forward(&x_sel)?;
                let up = u_qm.forward(&x_sel)?;
                let inter = (apply_act(&gate, act)? * up)?;
                let down = d_qm.forward(&inter)?;
                let weighted = down.broadcast_mul(&w_t)?;
                acc = acc.index_add(&idx_t, &weighted, 0)?;
            }
            acc
        }
    } else {
        // Dense 3D expert tensors (e.g. unquantized safetensors): slice ONLY active experts
        // on their native device/dtype without inflating all E experts to FP32 on GPU.
        let gate_3d = get_weight(&packed.gate_exps, local_cache)?;
        let up_3d = get_weight(&packed.up_exps, local_cache)?;
        let down_3d = get_weight(&packed.down_exps, local_cache)?;
        let expert_tokens = group_active_experts(&topk_ids, &topk_w, n_experts)?;
        let mut acc = Tensor::zeros((total_tokens, hidden), DType::F32, &dev)?;
        for (e_idx, assignments) in expert_tokens.iter().enumerate() {
            if assignments.is_empty() {
                continue;
            }
            let tok_indices: Vec<u32> = assignments.iter().map(|(t, _)| *t).collect();
            let tok_weights: Vec<f32> = assignments.iter().map(|(_, w)| *w).collect();
            let idx_t = Tensor::from_vec(tok_indices, (assignments.len(),), &dev)?;
            let w_t = Tensor::from_vec(tok_weights, (assignments.len(), 1), &dev)?;

            let g_w = gate_3d.get(e_idx)?.to_device(&dev)?;
            let u_w = up_3d.get(e_idx)?.to_device(&dev)?;
            let d_w = down_3d.get(e_idx)?.to_device(&dev)?;
            let mm_dt = g_w.dtype();
            let x_sel = x_flat.index_select(&idx_t, 0)?.to_dtype(mm_dt)?;
            let gate = x_sel.matmul(&g_w.t()?)?;
            let up = x_sel.matmul(&u_w.t()?)?;
            let inter = (apply_act(&gate, act)? * up)?;
            let down = inter.matmul(&d_w.t()?)?.to_dtype(DType::F32)?;
            let weighted = down.broadcast_mul(&w_t)?;
            acc = acc.index_add(&idx_t, &weighted, 0)?;
        }
        acc
    };

    if let Some(sh) = shared_expert {
        let gate = run_proj(x, &sh.gate_proj, local_cache)?;
        let up = run_proj(x, &sh.up_proj, local_cache)?;
        let inter = (apply_act(&gate, act)? * up)?;
        let mut down = run_proj(&inter, &sh.down_proj, local_cache)?
            .reshape((total_tokens, hidden))?
            .to_dtype(DType::F32)?;
        if let Some(ref sh_gate_name) = packed.shared_expert_gate {
            let gw = get_weight(sh_gate_name, local_cache)?
                .to_device(&dev)?
                .to_dtype(DType::F32)?
                .reshape((hidden, 1))?;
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
    use std::cell::RefCell;
    use std::collections::HashMap;

    #[test]
    fn moe_top1_routes_to_selected_expert_and_skips_inactive_experts() {
        let dev = Device::Cpu;
        // 2 tokens, hidden=2, 4 experts (<= 8): only experts 0 and 1 should execute!
        let x = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, 2, 2), &dev).unwrap();
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        // Router: token 0 -> expert 0, token 1 -> expert 1; experts 2 & 3 never picked.
        weights.insert(
            "router".into(),
            Tensor::from_vec(
                vec![10.0f32, 0.0, -10.0, -10.0, 0.0, 10.0, -10.0, -10.0],
                (4, 2),
                &dev,
            )
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap(),
        );
        // Correct shape [E=4, H=2]: row e is expert e's weights
        weights.insert(
            "router".into(),
            Tensor::from_vec(
                vec![10.0f32, 0.0, 0.0, 10.0, -10.0, -10.0, -10.0, -10.0],
                (4, 2),
                &dev,
            )
            .unwrap(),
        );
        for (name, scale) in [("e0", 1.0f32), ("e1", 2.0f32), ("e2", 99.0f32), ("e3", 99.0f32)] {
            let eye = Tensor::from_vec(vec![scale, 0.0, 0.0, scale], (2, 2), &dev).unwrap();
            weights.insert(format!("{name}.gate"), eye.clone());
            weights.insert(format!("{name}.up"), eye.clone());
            weights.insert(
                format!("{name}.down"),
                Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (2, 2), &dev).unwrap(),
            );
        }
        let experts = vec![
            MoeExpertWeights { gate_proj: "e0.gate".into(), up_proj: "e0.up".into(), down_proj: "e0.down".into() },
            MoeExpertWeights { gate_proj: "e1.gate".into(), up_proj: "e1.up".into(), down_proj: "e1.down".into() },
            MoeExpertWeights { gate_proj: "e2.gate".into(), up_proj: "e2.up".into(), down_proj: "e2.down".into() },
            MoeExpertWeights { gate_proj: "e3.gate".into(), up_proj: "e3.up".into(), down_proj: "e3.down".into() },
        ];
        let called: RefCell<Vec<String>> = RefCell::new(Vec::new());
        let out = run_moe(&x, "router", &experts, None, 1, true, HiddenAct::SiLU, |inp, name| {
            called.borrow_mut().push(name.to_string());
            let w = weights.get(name).unwrap();
            let (b, m, k) = inp.dims3()?;
            let y = inp.reshape((b * m, k))?.matmul(&w.t()?)?;
            Ok(y.reshape((b, m, w.dim(0)?))?)
        })
        .unwrap();

        // Inactive experts e2 and e3 MUST NOT be executed!
        let calls = called.borrow();
        assert!(!calls.iter().any(|c| c.starts_with("e2.") || c.starts_with("e3.")), "inactive experts executed: {calls:?}");

        let v: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        assert!((v[0] - 0.7310586).abs() < 1e-4, "v={v:?}");
        assert!(v[1].abs() < 1e-4);
        assert!(v[2].abs() < 1e-4);
        assert!((v[3] - 3.523188).abs() < 1e-4, "v={v:?}");
    }
}
