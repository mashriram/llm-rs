//! Mamba-2 State Space Duality (SSD) recurrent mixer execution
//! (e.g. NVIDIA Nemotron-3-Nano / Nemotron-H, Falcon-Mamba, Zamba2).
//!
//! Uses per-sequence rolling Conv1d state (`[kernel - 1, d_conv]`) and
//! recurrent matrix state (`[n_heads, d_head, d_state]`) so prefill and decode
//! work seamlessly with continuous batching across CUDA, Metal, and CPU.

use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};
use parking_lot::Mutex;

pub(crate) struct Mamba2Params<'a> {
    pub in_t: &'a Tensor,
    pub ssm_in_weight: &'a str,
    pub conv1d_weight: &'a str,
    pub conv1d_bias: Option<&'a str>,
    pub ssm_a: &'a str,
    pub ssm_d: &'a str,
    pub dt_bias: Option<&'a str>,
    pub norm_weight: &'a str,
    pub out_weight: &'a str,
    pub layer_idx: usize,
    pub eps: f32,
    pub seq_ids: &'a [u64],
    pub cu_seqlens: &'a [u32],
}

pub(crate) fn run_mamba2<FProj, FWeight>(
    params: Mamba2Params<'_>,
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

    // 1. Input projection: [1, T, H] -> [T, d_in_proj]
    //    Layout: [z (d_inner), x (d_inner), B (n_groups*d_state), C (n_groups*d_state), dt (n_heads)]
    let proj_all = run_proj(params.in_t, params.ssm_in_weight, local_cache)?
        .to_dtype(DType::F32)?
        .squeeze(0)?;
    let d_proj = proj_all.dim(1)?;

    // Infer exact dimensions purely from weight shapes (100% weight-driven):
    let ssm_norm_raw = get_weight(params.norm_weight, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    let d_inner = ssm_norm_raw.elem_count();
    let n_groups = if ssm_norm_raw.rank() == 2 {
        ssm_norm_raw.dim(0)?.max(1)
    } else {
        1
    };
    let ssm_norm_w = ssm_norm_raw.flatten_all()?; // [d_inner]

    let ssm_a_raw = get_weight(params.ssm_a, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?.flatten_all()?;
    let n_heads = ssm_a_raw.elem_count();
    let a_neg = if params.ssm_a.ends_with("A_log") {
        ssm_a_raw.exp()?.neg()?
    } else {
        ssm_a_raw
    };
    let ssm_d_w = get_weight(params.ssm_d, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?.flatten_all()?;
    let dt_b = match params.dt_bias {
        Some(name) => Some(get_weight(name, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?.flatten_all()?),
        None => None,
    };

    let conv_w_raw = get_weight(params.conv1d_weight, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?;
    let d_conv = d_proj
        .checked_sub(d_inner + n_heads)
        .ok_or_else(|| anyhow!("Mamba2: ssm_in out_dim {d_proj} < d_inner({d_inner}) + n_heads({n_heads})"))?;
    let conv_w = match conv_w_raw.rank() {
        3 => conv_w_raw.squeeze(1)?.t()?.contiguous()?,
        2 => {
            let (r0, _) = conv_w_raw.dims2()?;
            if r0 == d_conv { conv_w_raw.t()?.contiguous()? } else { conv_w_raw.contiguous()? }
        }
        r => return Err(anyhow!("Mamba2: unsupported conv1d rank {r}")),
    };
    let kernel_size = conv_w.dim(0)?;
    let conv_b = match params.conv1d_bias {
        Some(name) => Some(get_weight(name, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?.flatten_all()?),
        None => None,
    };

    let bc_total = d_conv.checked_sub(d_inner).ok_or_else(|| anyhow!("Mamba2: d_conv({d_conv}) < d_inner({d_inner})"))?;
    let d_state = bc_total / (2 * n_groups).max(1);
    let d_head = d_inner / n_heads.max(1);
    let heads_per_group = (n_heads / n_groups.max(1)).max(1);
    let group_size = d_inner / n_groups.max(1);

    let mut seq_outputs = Vec::with_capacity(params.seq_ids.len());
    for (i, &seq_id) in params.seq_ids.iter().enumerate() {
        let tok_start = params.cu_seqlens[i] as usize;
        let this_len = (params.cu_seqlens[i + 1] - params.cu_seqlens[i]) as usize;
        let p_seq = proj_all.narrow(0, tok_start, this_len)?;

        let z_seq = p_seq.narrow(1, 0, d_inner)?;
        let xbc_seq = p_seq.narrow(1, d_inner, d_conv)?;
        let dt_seq = p_seq.narrow(1, d_inner + d_conv, n_heads)?;

        // 2. Causal depthwise Conv1d + bias + SiLU
        let pad_len = kernel_size.saturating_sub(1);
        let prev_conv = ssm_conv_state.lock().get(&(seq_id, params.layer_idx)).cloned();
        let conv_input = if pad_len > 0 {
            let prev = match prev_conv {
                Some(t) => t,
                None => Tensor::zeros((pad_len, d_conv), DType::F32, &dev)?,
            };
            let cat = Tensor::cat(&[&prev, &xbc_seq], 0)?;
            let new_state = cat.narrow(0, this_len, pad_len)?.contiguous()?;
            ssm_conv_state.lock().insert((seq_id, params.layer_idx), new_state);
            cat
        } else {
            xbc_seq.clone()
        };
        let mut conv_acc = Tensor::zeros((this_len, d_conv), DType::F32, &dev)?;
        for k_idx in 0..kernel_size {
            let slice = conv_input.narrow(0, k_idx, this_len)?;
            let w_row = conv_w.narrow(0, k_idx, 1)?;
            conv_acc = (conv_acc + slice.broadcast_mul(&w_row)?)?;
        }
        if let Some(ref cb) = conv_b {
            conv_acc = conv_acc.broadcast_add(&cb.unsqueeze(0)?)?;
        }
        let xbc_act = (&conv_acc * &candle_nn::ops::sigmoid(&conv_acc)?)?;

        let x_raw = xbc_act.narrow(1, 0, d_inner)?.reshape((this_len, n_heads, d_head))?;
        let ng_ds = n_groups * d_state;
        let b_raw = xbc_act.narrow(1, d_inner, ng_ds)?.reshape((this_len, n_groups, d_state))?;
        let c_raw = xbc_act.narrow(1, d_inner + ng_ds, ng_ds)?.reshape((this_len, n_groups, d_state))?;

        let (b_exp, c_exp) = if heads_per_group > 1 {
            (
                b_raw.unsqueeze(2)?.expand((this_len, n_groups, heads_per_group, d_state))?
                    .reshape((this_len, n_heads, d_state))?.contiguous()?,
                c_raw.unsqueeze(2)?.expand((this_len, n_groups, heads_per_group, d_state))?
                    .reshape((this_len, n_heads, d_state))?.contiguous()?,
            )
        } else {
            (b_raw, c_raw)
        };

        // 3. dt = softplus(dt + dt_bias), dA = exp(dt * a_neg)
        let dt_plus = match dt_b {
            Some(ref b) => dt_seq.broadcast_add(&b.unsqueeze(0)?)?,
            None => dt_seq,
        };
        let dt_val = (dt_plus.relu()? + (dt_plus.abs()?.neg()?.exp()? + 1.0)?.log()?)?; // [T, H]
        let da_all = dt_val.broadcast_mul(&a_neg.unsqueeze(0)?)?.exp()?;                // [T, H]

        // 4. Recurrent Mamba-2 state update: S [n_heads, d_head, d_state]
        let mut state = match ssm_recurrent_state.lock().get(&(seq_id, params.layer_idx)).cloned() {
            Some(s) => s,
            None => Tensor::zeros((n_heads, d_head, d_state), DType::F32, &dev)?,
        };
        let d_skip = ssm_d_w.reshape((n_heads, 1))?;

        let mut y_steps = Vec::with_capacity(this_len);
        for t in 0..this_len {
            let x_t = x_raw.narrow(0, t, 1)?.squeeze(0)?;                        // [H, P]
            let b_t = b_exp.narrow(0, t, 1)?.squeeze(0)?.unsqueeze(1)?;          // [H, 1, N]
            let c_t = c_exp.narrow(0, t, 1)?.squeeze(0)?.unsqueeze(1)?;          // [H, 1, N]
            let dt_t = dt_val.narrow(0, t, 1)?.reshape((n_heads, 1, 1))?;        // [H, 1, 1]
            let da_t = da_all.narrow(0, t, 1)?.reshape((n_heads, 1, 1))?;        // [H, 1, 1]

            let dx_t = x_t.unsqueeze(2)?.broadcast_mul(&dt_t)?;                  // [H, P, 1]
            state = (state.broadcast_mul(&da_t)? + dx_t.broadcast_mul(&b_t)?)?;  // [H, P, N]
            let y_t = (state.broadcast_mul(&c_t)?.sum(2)? + x_t.broadcast_mul(&d_skip)?)?; // [H, P]
            y_steps.push(y_t.unsqueeze(0)?);
        }
        ssm_recurrent_state.lock().insert((seq_id, params.layer_idx), state);

        // 5. Gated Group RMSNorm: rms_norm_per_group(y * silu(z)) * ssm_norm_w
        let y_flat = Tensor::cat(&y_steps, 0)?.reshape((this_len, d_inner))?;
        let z_act = (&z_seq * &candle_nn::ops::sigmoid(&z_seq)?)?;
        let yz = (y_flat * z_act)?;
        let yz_grp = yz.reshape((this_len, n_groups, group_size))?;
        let denom = ((yz_grp.sqr()?.sum_keepdim(2)? / (group_size as f64))? + (params.eps as f64))?.sqrt()?;
        let y_normed = yz_grp.broadcast_div(&denom)?.reshape((this_len, d_inner))?
            .broadcast_mul(&ssm_norm_w.unsqueeze(0)?)?;
        seq_outputs.push(y_normed);
    }

    let y_cat = Tensor::cat(&seq_outputs, 0)?.reshape((b_sz, total_tokens, d_inner))?;
    let out = run_proj(&y_cat, params.out_weight, local_cache)?;
    if out.dtype() != orig_dtype {
        Ok(out.to_dtype(orig_dtype)?)
    } else {
        Ok(out)
    }
}
