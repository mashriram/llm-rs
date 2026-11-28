//! Gated DeltaNet recurrent linear-attention execution (e.g. Qwen 3.5).
//!
//! Extracted from `candle.rs` for separation of concerns. Uses per-sequence
//! rolling Conv1d state (`[kernel - 1, d_qkv]`) and recurrent matrix state
//! (`[n_heads_v, d_head, d_head]`) so prefill and decode work seamlessly with
//! continuous batching across CUDA, Metal, and CPU.

use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};
use parking_lot::Mutex;

/// Inputs and weights for a single `Operator::GatedDeltaNet` execution.
pub(crate) struct DeltaNetParams<'a> {
    pub in_t: &'a Tensor,
    pub qkv_weight: &'a str,
    pub gate_weight: &'a str,
    pub conv1d_weight: &'a str,
    pub ssm_a: &'a str,
    pub dt_bias: Option<&'a str>,
    pub alpha_weight: &'a str,
    pub beta_weight: &'a str,
    pub norm_weight: &'a str,
    pub out_weight: &'a str,
    pub layer_idx: usize,
    pub eps: f32,
    pub seq_ids: &'a [u64],
    pub cu_seqlens: &'a [u32],
}

/// Execute a Gated DeltaNet recurrent linear-attention block for a packed batch.
pub(crate) fn run_gated_deltanet<FProj, FWeight>(
    params: DeltaNetParams<'_>,
    ssm_conv_state: &Mutex<HashMap<(u64, usize), Tensor>>,
    ssm_recurrent_state: &Mutex<HashMap<(u64, usize), Tensor>>,
    local_cache: &mut HashMap<String, Tensor>,
    mut run_proj: FProj,
    mut get_weight: FWeight,
) -> Result<Tensor>
where
    FProj: FnMut(&Tensor, &str, &mut HashMap<String, Tensor>) -> Result<Tensor>,
    FWeight: FnMut(&str, &mut HashMap<String, Tensor>) -> Result<Tensor>,
{
    let (b_sz, total_tokens, _) = params.in_t.dims3()?;
    let dev = params.in_t.device().clone();
    let orig_dtype = params.in_t.dtype();

    let qkv_all = run_proj(params.in_t, params.qkv_weight, local_cache)?.to_dtype(DType::F32)?.squeeze(0)?; // [T, d_qkv]
    let z_all = run_proj(params.in_t, params.gate_weight, local_cache)?.to_dtype(DType::F32)?.squeeze(0)?;  // [T, d_inner]
    let alpha_all = run_proj(params.in_t, params.alpha_weight, local_cache)?.to_dtype(DType::F32)?.squeeze(0)?; // [T, n_heads_v]
    let beta_all = run_proj(params.in_t, params.beta_weight, local_cache)?.to_dtype(DType::F32)?.squeeze(0)?;   // [T, n_heads_v]

    let d_qkv = qkv_all.dim(1)?;
    let d_inner = z_all.dim(1)?;
    let n_heads_v = alpha_all.dim(1)?;
    let d_head = d_inner / n_heads_v.max(1);
    let n_heads_k = if d_qkv >= d_inner && d_head > 0 {
        ((d_qkv - d_inner) / (2 * d_head)).max(1)
    } else {
        n_heads_v
    };
    let qk_dim = n_heads_k * d_head;
    let k_rep = (n_heads_v / n_heads_k.max(1)).max(1);

    // Conv1d weight: GGUF stores [d_qkv, kernel] or HF SafeTensors stores [d_qkv, 1, kernel];
    // normalize to [kernel, d_qkv] F32 on `dev`.
    let conv_w_raw = get_weight(params.conv1d_weight, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    let conv_w = match conv_w_raw.rank() {
        3 => conv_w_raw.squeeze(1)?.t()?.contiguous()?,
        2 => {
            let (r0, _r1) = conv_w_raw.dims2()?;
            if r0 == d_qkv { conv_w_raw.t()?.contiguous()? } else { conv_w_raw.contiguous()? }
        }
        r => return Err(anyhow!("GatedDeltaNet: unsupported conv1d rank {r}")),
    };
    let kernel_size = conv_w.dim(0)?;

    let ssm_a_raw = get_weight(params.ssm_a, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    // GGUF `ssm_a` is already `-exp(A_log)` (negative); HF `A_log` needs `-exp(A_log)`.
    let a_neg = if params.ssm_a.ends_with("A_log") {
        ssm_a_raw.exp()?.neg()?
    } else {
        ssm_a_raw
    };
    let dt_b = match params.dt_bias {
        Some(dt_name) => Some(get_weight(dt_name, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?),
        None => None,
    };
    let ssm_norm_w = get_weight(params.norm_weight, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    let q_scale = 1.0f64 / (d_head as f64).sqrt();

    let mut seq_outputs = Vec::with_capacity(params.seq_ids.len());
    for (i, &seq_id) in params.seq_ids.iter().enumerate() {
        let tok_start = params.cu_seqlens[i] as usize;
        let this_len = (params.cu_seqlens[i + 1] - params.cu_seqlens[i]) as usize;
        let qkv_seq = qkv_all.narrow(0, tok_start, this_len)?;
        let z_seq = z_all.narrow(0, tok_start, this_len)?;
        let alpha_seq = alpha_all.narrow(0, tok_start, this_len)?;
        let beta_seq = beta_all.narrow(0, tok_start, this_len)?;

        // 1. Causal depthwise Conv1d + SiLU using rolling [kernel_size - 1, d_qkv] state
        let pad_len = kernel_size.saturating_sub(1);
        let prev_conv = ssm_conv_state.lock().get(&(seq_id, params.layer_idx)).cloned();
        let conv_input = if pad_len > 0 {
            let prev = match prev_conv {
                Some(t) => t,
                None => Tensor::zeros((pad_len, d_qkv), DType::F32, &dev)?,
            };
            let cat = Tensor::cat(&[&prev, &qkv_seq], 0)?;
            let new_state = cat.narrow(0, this_len, pad_len)?.contiguous()?;
            ssm_conv_state.lock().insert((seq_id, params.layer_idx), new_state);
            cat
        } else {
            qkv_seq.clone()
        };
        let mut conv_acc = Tensor::zeros((this_len, d_qkv), DType::F32, &dev)?;
        for k_idx in 0..kernel_size {
            let slice = conv_input.narrow(0, k_idx, this_len)?;
            let w_row = conv_w.narrow(0, k_idx, 1)?;
            conv_acc = (conv_acc + slice.broadcast_mul(&w_row)?)?;
        }
        let qkv_act = (&conv_acc * &candle_nn::ops::sigmoid(&conv_acc)?)?;

        // 2. Split Q, K, V and L2-normalize Q and K per head
        let q_raw = qkv_act.narrow(1, 0, qk_dim)?.reshape((this_len, n_heads_k, d_head))?;
        let k_raw = qkv_act.narrow(1, qk_dim, qk_dim)?.reshape((this_len, n_heads_k, d_head))?;
        let v_raw = qkv_act.narrow(1, 2 * qk_dim, d_inner)?.reshape((this_len, n_heads_v, d_head))?;

        let l2_norm = |t: &Tensor| -> Result<Tensor> {
            let denom = (t.sqr()?.sum_keepdim(2)? + 1e-6f64)?.sqrt()?;
            Ok(t.broadcast_div(&denom)?)
        };
        let mut q_normed = (l2_norm(&q_raw)? * q_scale)?;
        let mut k_normed = l2_norm(&k_raw)?;
        if k_rep > 1 {
            q_normed = q_normed
                .unsqueeze(2)?
                .expand((this_len, n_heads_k, k_rep, d_head))?
                .reshape((this_len, n_heads_v, d_head))?
                .contiguous()?;
            k_normed = k_normed
                .unsqueeze(2)?
                .expand((this_len, n_heads_k, k_rep, d_head))?
                .reshape((this_len, n_heads_v, d_head))?
                .contiguous()?;
        }

        // 3. Decay & beta gates: g = a_neg * softplus(alpha + dt_bias), decay = exp(g)
        let alpha_plus = if let Some(ref b) = dt_b {
            alpha_seq.broadcast_add(&b.unsqueeze(0)?)?
        } else {
            alpha_seq
        };
        let sp = (alpha_plus.relu()? + (alpha_plus.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let decay_all = sp.broadcast_mul(&a_neg.unsqueeze(0)?)?.exp()?; // [this_len, n_heads_v]
        let beta_all_g = candle_nn::ops::sigmoid(&beta_seq)?;            // [this_len, n_heads_v]

        // 4. Recurrent DeltaNet state update
        let mut state = match ssm_recurrent_state.lock().get(&(seq_id, params.layer_idx)).cloned() {
            Some(s) => s,
            None => Tensor::zeros((n_heads_v, d_head, d_head), DType::F32, &dev)?,
        };

        let mut y_steps = Vec::with_capacity(this_len);
        for t in 0..this_len {
            let q_t = q_normed.narrow(0, t, 1)?.squeeze(0)?; // [H, D]
            let k_t = k_normed.narrow(0, t, 1)?.squeeze(0)?; // [H, D]
            let v_t = v_raw.narrow(0, t, 1)?.squeeze(0)?;    // [H, D]
            let d_t = decay_all.narrow(0, t, 1)?.reshape((n_heads_v, 1, 1))?;
            let b_t = beta_all_g.narrow(0, t, 1)?.reshape((n_heads_v, 1))?;

            state = state.broadcast_mul(&d_t)?;
            let v_pred = state.broadcast_mul(&k_t.unsqueeze(2)?)?.sum(1)?;
            let delta = (v_t - v_pred)?.broadcast_mul(&b_t)?;
            let outer = k_t.unsqueeze(2)?.broadcast_mul(&delta.unsqueeze(1)?)?;
            state = (state + outer)?;
            let y_t = state.broadcast_mul(&q_t.unsqueeze(2)?)?.sum(1)?;
            y_steps.push(y_t.unsqueeze(0)?);
        }
        ssm_recurrent_state.lock().insert((seq_id, params.layer_idx), state);

        let y_seq = Tensor::cat(&y_steps, 0)?; // [this_len, n_heads_v, d_head]
        // 5. Per-head RMSNorm * SiLU(z)
        let y_normed = candle_nn::ops::rms_norm(&y_seq.contiguous()?, &ssm_norm_w, params.eps)?;
        let y_flat = y_normed.reshape((this_len, d_inner))?;
        let z_act = (&z_seq * &candle_nn::ops::sigmoid(&z_seq)?)?;
        let y_gated = (y_flat * z_act)?;
        seq_outputs.push(y_gated);
    }

    let y_cat = Tensor::cat(&seq_outputs, 0)?.reshape((b_sz, total_tokens, d_inner))?;
    let out = run_proj(&y_cat, params.out_weight, local_cache)?;
    if out.dtype() != orig_dtype {
        Ok(out.to_dtype(orig_dtype)?)
    } else {
        Ok(out)
    }
}
