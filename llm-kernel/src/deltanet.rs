//! Gated DeltaNet recurrent linear-attention execution (e.g. Qwen 3.5).
//!
//! Uses fixed-address device state pools (`SsmStatePool`) for rolling Conv1d state
//! (`[capacity, (kernel - 1) * d_qkv]`) and recurrent matrix state
//! (`[capacity, n_heads_v * d_head * d_head]`).
//!
//! - Pure decode steps (`decode_seq_slots.is_some()`) run all sequences in ONE batched
//!   GPU pass with `index_select` + `scatter_set` — zero host loops, zero allocations,
//!   and 100% CUDA-graph capture-safe.
//! - Prefill steps share the exact same GPU pools via `slice_set`.

use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};
use parking_lot::Mutex;

use crate::ssm_pool::SsmStatePool;

/// Inputs and weights for a single `Operator::GatedDeltaNet` execution.
pub struct DeltaNetParams<'a> {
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
    /// When `Some`, every sequence in the batch has 1 decode token (`total_tokens == B`)
    /// and this `[B]` u32 device tensor maps each batch item to its `SsmStatePool` slot.
    pub decode_seq_slots: Option<&'a Tensor>,
    /// Value-head -> key-head mapping when key heads are fewer: `true` =
    /// tiled (llama.cpp GGUF layout), `false` = grouped (HF layout).
    pub k_heads_tiled: bool,
}

/// Execute a Gated DeltaNet recurrent linear-attention block for a packed batch.
pub fn run_gated_deltanet<FProj, FWeight>(
    params: DeltaNetParams<'_>,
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
    let pad_len = kernel_size.saturating_sub(1);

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
            Some(pool.get_or_init_conv_pool(params.layer_idx, pad_len, d_qkv, &dev)?)
        } else {
            None
        };
        let rp = pool.get_or_init_rec_pool(params.layer_idx, n_heads_v, d_head, d_head, &dev)?;
        (cp, rp)
    };

    // Fast batched pure-GPU decode path (100% CUDA-graph capture-safe, zero host loops):
    if let Some(seq_slots) = params.decode_seq_slots {
        let b = seq_slots.dim(0)?;

        // 1. Batched causal depthwise Conv1d + SiLU + in-place state scatter
        let conv_acc = if let Some(ref conv_pool) = conv_pool_opt {
            let prev = conv_pool.index_select(seq_slots, 0)?.to_dtype(DType::F32)?.reshape((b, pad_len, d_qkv))?;
            let conv_in = Tensor::cat(&[&prev, &qkv_all.unsqueeze(1)?], 1)?; // [B, K, d_qkv]
            let new_conv = conv_in.narrow(1, 1, pad_len)?.contiguous()?.reshape((b, pad_len * d_qkv))?;
            let idx_conv = seq_slots.unsqueeze(1)?.broadcast_as((b, pad_len * d_qkv))?.contiguous()?;
            conv_pool.scatter_set(&idx_conv, &new_conv.to_dtype(conv_pool.dtype())?, 0)?;
            conv_in.broadcast_mul(&conv_w.unsqueeze(0)?)?.sum(1)?
        } else {
            qkv_all.broadcast_mul(&conv_w.narrow(0, 0, 1)?)?
        };
        let qkv_act = candle_nn::ops::silu(&conv_acc)?;

        // 2. Split Q, K, V and L2-normalize Q and K per head
        let q_raw = qkv_act.narrow(1, 0, qk_dim)?.reshape((b, n_heads_k, d_head))?;
        let k_raw = qkv_act.narrow(1, qk_dim, qk_dim)?.reshape((b, n_heads_k, d_head))?;
        let v_raw = qkv_act.narrow(1, 2 * qk_dim, d_inner)?.reshape((b, n_heads_v, d_head))?;

        let l2_norm = |t: &Tensor| -> Result<Tensor> {
            let denom = (t.sqr()?.sum_keepdim(2)? + 1e-6f64)?.sqrt()?;
            Ok(t.broadcast_div(&denom)?)
        };
        let mut q_normed = (l2_norm(&q_raw)? * q_scale)?;
        let mut k_normed = l2_norm(&k_raw)?;
        if k_rep > 1 {
            q_normed = expand_k_heads(&q_normed, k_rep, params.k_heads_tiled)?;
            k_normed = expand_k_heads(&k_normed, k_rep, params.k_heads_tiled)?;
        }

        // 3. Decay & beta gates
        let alpha_plus = if let Some(ref bias) = dt_b {
            alpha_all.broadcast_add(&bias.unsqueeze(0)?)?
        } else {
            alpha_all
        };
        let sp = (alpha_plus.relu()? + (alpha_plus.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
        let decay_all = sp.broadcast_mul(&a_neg.unsqueeze(0)?)?.exp()?; // [B, H]
        let beta_all_g = candle_nn::ops::sigmoid(&beta_all)?;            // [B, H]

        // 4. Recurrent state update + readout. On CUDA: one fused kernel that
        //    reads each state once and writes it once (see fused_delta.rs).
        //    Elsewhere: the equivalent tensor formulation.
        let y = if d_head <= crate::fused_delta::MAX_HEAD_DIM && fused_device_ok(&dev) {
            fused_decode(&rec_pool, seq_slots, &q_normed, &k_normed, &v_raw, &decay_all, &beta_all_g)?
        } else {
            let state_flat = n_heads_v * d_head * d_head;
            let state = rec_pool
                .index_select(seq_slots, 0)?.to_dtype(DType::F32)?
                .reshape((b, n_heads_v, d_head, d_head))?
                .broadcast_mul(&decay_all.reshape((b, n_heads_v, 1, 1))?)?;
            let v_pred = state.broadcast_mul(&k_normed.unsqueeze(3)?)?.sum(2)?; // [B, H, D]
            let delta = (v_raw - v_pred)?.broadcast_mul(&beta_all_g.reshape((b, n_heads_v, 1))?)?;
            let outer = k_normed.unsqueeze(3)?.broadcast_mul(&delta.unsqueeze(2)?)?; // [B, H, D, D]
            let new_state = (state + outer)?;
            let idx_rec = seq_slots.unsqueeze(1)?.broadcast_as((b, state_flat))?.contiguous()?;
            rec_pool.scatter_set(&idx_rec, &new_state.reshape((b, state_flat))?.to_dtype(rec_pool.dtype())?.contiguous()?, 0)?;

            let y = new_state.broadcast_mul(&q_normed.unsqueeze(3)?)?.sum(2)?; // [B, H, D]
            y
        };
        // 5. Per-head RMSNorm * SiLU(z)
        let y_normed = candle_nn::ops::rms_norm(&y.contiguous()?, &ssm_norm_w, params.eps)?;
        let y_flat = y_normed.reshape((b, d_inner))?;
        let y_gated = (y_flat * candle_nn::ops::silu(&z_all)?)?;

        let y_cat = y_gated.reshape((b_sz, total_tokens, d_inner))?;
        let out = run_proj(&y_cat, params.out_weight, local_cache)?;
        return if out.dtype() != orig_dtype {
            Ok(out.to_dtype(orig_dtype)?)
        } else {
            Ok(out)
        };
    }

    // Variable-length prefill / mixed batch path: shares the exact same GPU state pools.
    let host_slots = prefill_slots.ok_or_else(|| anyhow::anyhow!("prefill path without slots"))?;
    let use_fused = d_head <= crate::fused_delta::MAX_HEAD_DIM && fused_device_ok(&dev);
    let mut seq_outputs = Vec::with_capacity(params.seq_ids.len());
    for (i, &slot_u32) in host_slots.iter().enumerate() {
        let slot = slot_u32 as usize;
        let tok_start = params.cu_seqlens[i] as usize;
        let this_len = (params.cu_seqlens[i + 1] - params.cu_seqlens[i]) as usize;
        if this_len == 0 {
            continue; // nothing to process (zero-sized ops are invalid launches)
        }
        let qkv_seq = qkv_all.narrow(0, tok_start, this_len)?;
        let z_seq = z_all.narrow(0, tok_start, this_len)?;
        let alpha_seq = alpha_all.narrow(0, tok_start, this_len)?;
        let beta_seq = beta_all.narrow(0, tok_start, this_len)?;

        // 1. Causal depthwise Conv1d + SiLU using rolling [kernel_size - 1, d_qkv] state
        let conv_input = if let Some(ref conv_pool) = conv_pool_opt {
            let prev = conv_pool.narrow(0, slot, 1)?.to_dtype(DType::F32)?.reshape((pad_len, d_qkv))?;
            let cat = Tensor::cat(&[&prev, &qkv_seq], 0)?;
            let new_state = cat.narrow(0, this_len, pad_len)?.contiguous()?.reshape((1, pad_len * d_qkv))?;
            conv_pool.slice_set(&new_state.to_dtype(conv_pool.dtype())?, 0, slot)?;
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
        let qkv_act = candle_nn::ops::silu(&conv_acc)?;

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
            q_normed = expand_k_heads(&q_normed, k_rep, params.k_heads_tiled)?;
            k_normed = expand_k_heads(&k_normed, k_rep, params.k_heads_tiled)?;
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

        // 4. Recurrent DeltaNet state update. CUDA: one fused launch walks
        //    all tokens with the state in registers (fused_delta.rs).
        let y_seq = if use_fused {
            fused_prefill(&rec_pool, slot_u32, &q_normed, &k_normed, &v_raw, &decay_all, &beta_all_g)?
        } else {
            let mut state = rec_pool.narrow(0, slot, 1)?.to_dtype(DType::F32)?.reshape((n_heads_v, d_head, d_head))?;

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
            rec_pool.slice_set(&state.reshape((1, n_heads_v * d_head * d_head))?.to_dtype(rec_pool.dtype())?.contiguous()?, 0, slot)?;
            Tensor::cat(&y_steps, 0)? // [this_len, n_heads_v, d_head]
        };
        // 5. Per-head RMSNorm * SiLU(z)
        let y_normed = candle_nn::ops::rms_norm(&y_seq.contiguous()?, &ssm_norm_w, params.eps)?;
        let y_flat = y_normed.reshape((this_len, d_inner))?;
        let y_gated = (y_flat * candle_nn::ops::silu(&z_seq)?)?;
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






/// Map each value head to its key head: `[N, Hk, D] -> [N, Hk * rep, D]`.
/// HF checkpoints group value heads per key head (`repeat_interleave`:
/// k0 k0 k1 k1 ...); llama.cpp's GGUF converter reorders value heads so a
/// plain tile applies (k0 k1 ... k0 k1 ...). The checkpoint format decides.
fn expand_k_heads(t: &Tensor, rep: usize, tiled: bool) -> Result<Tensor> {
    let (n, hk, d) = t.dims3()?;
    let out = if tiled {
        t.unsqueeze(1)?.expand((n, rep, hk, d))?
    } else {
        t.unsqueeze(2)?.expand((n, hk, rep, d))?
    };
    Ok(out.reshape((n, hk * rep, d))?.contiguous()?)
}

/// Fused kernels exist for this device (CUDA with a working NVRTC, or
/// Metal) and the caller has not asked for the tensor reference.
fn fused_device_ok(dev: &candle_core::Device) -> bool {
    let wanted = std::env::var("LLM_FUSED_DELTA").as_deref() != Ok("0") && std::env::var("LLM_FUSED_SSM").as_deref() != Ok("0");
    wanted
        && match dev {
            candle_core::Device::Cuda(_) => cfg!(feature = "cuda") && crate::fused_delta::nvrtc_available(),
            candle_core::Device::Metal(_) => cfg!(feature = "metal"),
            _ => false,
        }
}

fn fused_decode(pool: &Tensor, slots: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<Tensor> {
    match pool.device() {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => crate::fused_delta::gated_delta_decode(pool, slots, q, k, v, decay, beta),
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(_) => crate::fused_metal::gated_delta_decode(pool, slots, q, k, v, decay, beta),
        _ => anyhow::bail!("no fused gated-delta kernel for {:?}", pool.device()),
    }
}

fn fused_prefill(pool: &Tensor, slot: u32, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<Tensor> {
    match pool.device() {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => crate::fused_delta::gated_delta_prefill(pool, slot, q, k, v, decay, beta),
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(_) => crate::fused_metal::gated_delta_prefill(pool, slot, q, k, v, decay, beta),
        _ => anyhow::bail!("no fused gated-delta kernel for {:?}", pool.device()),
    }
}
