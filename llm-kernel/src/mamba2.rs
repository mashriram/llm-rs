//! Mamba-2 State Space Duality (SSD) recurrent mixer execution
//! (e.g. NVIDIA Nemotron-3-Nano / Nemotron-H, Falcon-Mamba, Zamba2).
//!
//! Uses fixed-address device state pools (`SsmStatePool`) for rolling Conv1d state
//! (`[capacity, (kernel - 1) * d_conv]`) and recurrent matrix state
//! (`[capacity, n_heads * d_head * d_state]`).
//!
//! - Pure decode steps (`decode_seq_slots.is_some()`) run all sequences in ONE batched
//!   GPU pass with `index_select` + `scatter_set` — zero host loops, zero allocations,
//!   and 100% CUDA-graph capture-safe.
//! - Prefill steps run variable-length sequences sequentially and write their final
//!   states directly into the same GPU pools via `slice_set`.

use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};
use parking_lot::Mutex;

use crate::ssm_pool::SsmStatePool;

pub struct Mamba2Params<'a> {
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
    /// When `Some`, every sequence in the batch has 1 decode token (`total_tokens == B`)
    /// and this `[B]` u32 device tensor maps each batch item to its `SsmStatePool` slot.
    pub decode_seq_slots: Option<&'a Tensor>,
}

pub fn run_mamba2<FProj, FWeight>(
    params: Mamba2Params<'_>,
    ssm_pool: &Mutex<SsmStatePool>,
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
    let pad_len = kernel_size.saturating_sub(1);
    let conv_b = match params.conv1d_bias {
        Some(name) => Some(get_weight(name, local_cache)?.to_device(&dev)?.to_dtype(DType::F32)?.flatten_all()?),
        None => None,
    };

    let bc_total = d_conv.checked_sub(d_inner).ok_or_else(|| anyhow!("Mamba2: d_conv({d_conv}) < d_inner({d_inner})"))?;
    let d_state = bc_total / (2 * n_groups).max(1);
    let d_head = d_inner / n_heads.max(1);
    let heads_per_group = (n_heads / n_groups.max(1)).max(1);
    let group_size = d_inner / n_groups.max(1);
    let ng_ds = n_groups * d_state;

    // Ensure fixed-address GPU state pools exist for this layer.
    // Slots first: assigning can GROW the pools, which replaces the pool
    // tensors - handles taken before that would be stale (the old capacity).
    let prefill_slots = if params.decode_seq_slots.is_none() {
        Some(ssm_pool.lock().assign_slots(params.seq_ids)?)
    } else {
        None
    };
    let (conv_pool_opt, rec_pool) = {
        let mut pool = ssm_pool.lock();
        let cp = if pad_len > 0 {
            Some(pool.get_or_init_conv_pool(params.layer_idx, pad_len, d_conv, &dev)?)
        } else {
            None
        };
        let rp = pool.get_or_init_rec_pool(params.layer_idx, n_heads, d_head, d_state, &dev)?;
        (cp, rp)
    };

    // Fast batched pure-GPU decode path (100% CUDA-graph capture-safe, zero host loops):
    if let Some(seq_slots) = params.decode_seq_slots {
        let b = seq_slots.dim(0)?;
        let z_all = proj_all.narrow(1, 0, d_inner)?;
        let xbc_all = proj_all.narrow(1, d_inner, d_conv)?;
        let dt_all = proj_all.narrow(1, d_inner + d_conv, n_heads)?;

        // 2. Batched causal Conv1d + in-place rolling state scatter
        let mut conv_acc = if let Some(ref conv_pool) = conv_pool_opt {
            let prev = conv_pool.index_select(seq_slots, 0)?.to_dtype(DType::F32)?.reshape((b, pad_len, d_conv))?;
            let conv_in = Tensor::cat(&[&prev, &xbc_all.unsqueeze(1)?], 1)?; // [B, K, d_conv]
            let new_conv = conv_in.narrow(1, 1, pad_len)?.contiguous()?.reshape((b, pad_len * d_conv))?;
            let idx_conv = seq_slots.unsqueeze(1)?.broadcast_as((b, pad_len * d_conv))?.contiguous()?;
            conv_pool.scatter_set(&idx_conv, &new_conv.to_dtype(conv_pool.dtype())?, 0)?;
            conv_in.broadcast_mul(&conv_w.unsqueeze(0)?)?.sum(1)?
        } else {
            xbc_all.broadcast_mul(&conv_w.narrow(0, 0, 1)?)?
        };
        if let Some(ref cb) = conv_b {
            conv_acc = conv_acc.broadcast_add(&cb.unsqueeze(0)?)?;
        }
        let xbc_act = candle_nn::ops::silu(&conv_acc)?;

        let x_raw = xbc_act.narrow(1, 0, d_inner)?.reshape((b, n_heads, d_head))?;
        let b_raw = xbc_act.narrow(1, d_inner, ng_ds)?.reshape((b, n_groups, d_state))?;
        let c_raw = xbc_act.narrow(1, d_inner + ng_ds, ng_ds)?.reshape((b, n_groups, d_state))?;
        let (b_exp, c_exp) = if heads_per_group > 1 {
            (
                b_raw.unsqueeze(2)?.expand((b, n_groups, heads_per_group, d_state))?
                    .reshape((b, n_heads, d_state))?.contiguous()?,
                c_raw.unsqueeze(2)?.expand((b, n_groups, heads_per_group, d_state))?
                    .reshape((b, n_heads, d_state))?.contiguous()?,
            )
        } else {
            (b_raw, c_raw)
        };

        // 3. dt = softplus(dt + dt_bias), dA = exp(dt * a_neg)
        let dt_plus = match dt_b {
            Some(ref bias) => dt_all.broadcast_add(&bias.unsqueeze(0)?)?,
            None => dt_all,
        };
        let dt_val = (dt_plus.relu()? + (dt_plus.abs()?.neg()?.exp()? + 1.0)?.log()?)?; // [B, H]
        let da_all = dt_val.broadcast_mul(&a_neg.unsqueeze(0)?)?.exp()?;                // [B, H]

        // 4. State update + readout. CUDA: one fused kernel (state read and
        //    written once, see fused_mamba2.rs); elsewhere: tensor ops.
        let y_flat = if fused_ok(&dev, d_state) {
            fused_decode(&rec_pool, seq_slots, &x_raw, &b_exp, &c_exp, &dt_val, &da_all, &ssm_d_w)?
                .reshape((b, d_inner))?
        } else {
            let state_flat = n_heads * d_head * d_state;
            let state = rec_pool.index_select(seq_slots, 0)?.to_dtype(DType::F32)?.reshape((b, n_heads, d_head, d_state))?;
            let dt_4d = dt_val.reshape((b, n_heads, 1, 1))?;
            let da_4d = da_all.reshape((b, n_heads, 1, 1))?;
            let b_4d = b_exp.unsqueeze(2)?; // [B, H, 1, N]
            let c_4d = c_exp.unsqueeze(2)?; // [B, H, 1, N]
            let dx = x_raw.unsqueeze(3)?.broadcast_mul(&dt_4d)?; // [B, H, P, 1]
            let new_state = (state.broadcast_mul(&da_4d)? + dx.broadcast_mul(&b_4d)?)?;
            let idx_rec = seq_slots.unsqueeze(1)?.broadcast_as((b, state_flat))?.contiguous()?;
            rec_pool.scatter_set(&idx_rec, &new_state.reshape((b, state_flat))?.to_dtype(rec_pool.dtype())?.contiguous()?, 0)?;

            let d_skip = ssm_d_w.reshape((1, n_heads, 1))?;
            let y_flat = (new_state.broadcast_mul(&c_4d)?.sum(3)? + x_raw.broadcast_mul(&d_skip)?)?
                .reshape((b, d_inner))?;
            y_flat
        };
        // 5. Gated Group RMSNorm
        let z_act = candle_nn::ops::silu(&z_all)?;
        let yz_grp = (y_flat * z_act)?.reshape((b, n_groups, group_size))?;
        let denom = ((yz_grp.sqr()?.sum_keepdim(2)? / (group_size as f64))? + (params.eps as f64))?.sqrt()?;
        let y_normed = yz_grp.broadcast_div(&denom)?.reshape((b, d_inner))?
            .broadcast_mul(&ssm_norm_w.unsqueeze(0)?)?;

        let y_cat = y_normed.reshape((b_sz, total_tokens, d_inner))?;
        let out = run_proj(&y_cat, params.out_weight, local_cache)?;
        return if out.dtype() != orig_dtype {
            Ok(out.to_dtype(orig_dtype)?)
        } else {
            Ok(out)
        };
    }

    // Variable-length prefill / mixed batch path: shares the exact same GPU state pools.
    let host_slots = prefill_slots.ok_or_else(|| anyhow::anyhow!("prefill path without slots"))?;
    let mut seq_outputs = Vec::with_capacity(params.seq_ids.len());
    for (i, &slot_u32) in host_slots.iter().enumerate() {
        let slot = slot_u32 as usize;
        let tok_start = params.cu_seqlens[i] as usize;
        let this_len = (params.cu_seqlens[i + 1] - params.cu_seqlens[i]) as usize;
        let p_seq = proj_all.narrow(0, tok_start, this_len)?;

        let z_seq = p_seq.narrow(1, 0, d_inner)?;
        let xbc_seq = p_seq.narrow(1, d_inner, d_conv)?;
        let dt_seq = p_seq.narrow(1, d_inner + d_conv, n_heads)?;

        // 2. Causal depthwise Conv1d + bias + SiLU
        let conv_input = if let Some(ref conv_pool) = conv_pool_opt {
            let prev = conv_pool.narrow(0, slot, 1)?.to_dtype(DType::F32)?.reshape((pad_len, d_conv))?;
            let cat = Tensor::cat(&[&prev, &xbc_seq], 0)?;
            let new_state = cat.narrow(0, this_len, pad_len)?.contiguous()?.reshape((1, pad_len * d_conv))?;
            conv_pool.slice_set(&new_state.to_dtype(conv_pool.dtype())?, 0, slot)?;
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
        let xbc_act = candle_nn::ops::silu(&conv_acc)?;

        let x_raw = xbc_act.narrow(1, 0, d_inner)?.reshape((this_len, n_heads, d_head))?;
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

        // 4. Recurrent state update. CUDA: one fused launch walks all tokens
        //    with the state in registers; elsewhere: per-token tensor ops.
        let y_flat = if fused_ok(&dev, d_state) {
            fused_prefill(&rec_pool, slot_u32, &x_raw, &b_exp, &c_exp, &dt_val, &da_all, &ssm_d_w)?
                .reshape((this_len, d_inner))?
        } else {
            let mut state = rec_pool.narrow(0, slot, 1)?.to_dtype(DType::F32)?.reshape((n_heads, d_head, d_state))?;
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
            rec_pool.slice_set(&state.reshape((1, n_heads * d_head * d_state))?.to_dtype(rec_pool.dtype())?.contiguous()?, 0, slot)?;
            Tensor::cat(&y_steps, 0)?.reshape((this_len, d_inner))?
        };
        // 5. Gated Group RMSNorm: rms_norm_per_group(y * silu(z)) * ssm_norm_w
        let z_act = candle_nn::ops::silu(&z_seq)?;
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

/// Fused kernels apply on CUDA when NVRTC works and d_state fits registers;
/// `LLM_FUSED_SSM=0` selects the tensor formulation (reference).
fn fused_ok(dev: &candle_core::Device, d_state: usize) -> bool {
    d_state <= crate::fused_mamba2::MAX_D_STATE
        && std::env::var("LLM_FUSED_SSM").as_deref() != Ok("0")
        && match dev {
            candle_core::Device::Cuda(_) => cfg!(feature = "cuda") && crate::fused_delta::nvrtc_available(),
            candle_core::Device::Metal(_) => cfg!(feature = "metal"),
            _ => false,
        }
}





#[allow(clippy::too_many_arguments)]
fn fused_decode(pool: &Tensor, slots: &Tensor, x: &Tensor, b: &Tensor, c: &Tensor, dt: &Tensor, da: &Tensor, d: &Tensor) -> Result<Tensor> {
    match pool.device() {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => crate::fused_mamba2::decode(pool, slots, x, b, c, dt, da, d),
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(_) => crate::fused_metal::mamba2_decode(pool, slots, x, b, c, dt, da, d),
        _ => anyhow::bail!("no fused Mamba-2 kernel for {:?}", pool.device()),
    }
}

#[allow(clippy::too_many_arguments)]
fn fused_prefill(pool: &Tensor, slot: u32, x: &Tensor, b: &Tensor, c: &Tensor, dt: &Tensor, da: &Tensor, d: &Tensor) -> Result<Tensor> {
    match pool.device() {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => crate::fused_mamba2::prefill(pool, slot, x, b, c, dt, da, d),
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(_) => crate::fused_metal::mamba2_prefill(pool, slot, x, b, c, dt, da, d),
        _ => anyhow::bail!("no fused Mamba-2 kernel for {:?}", pool.device()),
    }
}
