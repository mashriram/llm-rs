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

use crate::cpu_recurrence::{self, Read, Recurrence};
use crate::ssm_conv::Seqs;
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

    let host_slots;
    let seqs = match params.decode_seq_slots {
        Some(slots) => Seqs::Decode { slots },
        None => {
            host_slots = prefill_slots.ok_or_else(|| anyhow!("prefill path without slots"))?;
            Seqs::Packed { slots: &host_slots, cu_seqlens: params.cu_seqlens }
        }
    };
    let n = qkv_all.dim(0)?;

    // 1. Causal depthwise Conv1d + SiLU with rolling state (shared primitive).
    let qkv_act = crate::ssm_conv::causal_conv1d(&qkv_all, &conv_w, None, conv_pool_opt.as_ref(), seqs, true)?;

    // 2. Split Q, K, V.
    let q_raw = qkv_act.narrow(1, 0, qk_dim)?.reshape((n, n_heads_k, d_head))?;
    let k_raw = qkv_act.narrow(1, qk_dim, qk_dim)?.reshape((n, n_heads_k, d_head))?;
    let v_raw = qkv_act.narrow(1, 2 * qk_dim, d_inner)?.reshape((n, n_heads_v, d_head))?;

    // 3. Gates: decay = exp(a_neg * softplus(alpha + dt_bias)), beta = sigmoid(b).
    let alpha_plus = match dt_b {
        Some(ref bias) => alpha_all.broadcast_add(&bias.unsqueeze(0)?)?,
        None => alpha_all,
    };
    let sp = (alpha_plus.relu()? + (alpha_plus.abs()?.neg()?.exp()? + 1.0)?.log()?)?;
    let decay_all = sp.broadcast_mul(&a_neg.unsqueeze(0)?)?.exp()?; // [N, Hv]
    let beta_all_g = candle_nn::ops::sigmoid(&beta_all)?; // [N, Hv]

    // 4. Gated delta rule over the recurrent state (shared primitive).
    let _ = q_scale;
    let y = delta_rule(&rec_pool, seqs, &q_raw, &k_raw, &v_raw, &decay_all, &beta_all_g, true, params.k_heads_tiled)?;

    // 5. Per-head RMSNorm * SiLU(z), output projection.
    let y_normed = candle_nn::ops::rms_norm(&y.contiguous()?, &ssm_norm_w, params.eps)?;
    let y_gated = (y_normed.reshape((n, d_inner))? * candle_nn::ops::silu(&z_all)?)?;
    let y_cat = y_gated.reshape((b_sz, total_tokens, d_inner))?;
    let out = run_proj(&y_cat, params.out_weight, local_cache)?;
    if out.dtype() != orig_dtype {
        Ok(out.to_dtype(orig_dtype)?)
    } else {
        Ok(out)
    }
}

/// Gated delta rule over per-sequence recurrent state - the primitive behind
/// transformers' `chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`
/// hooks (fla API): `S = exp(g) * S; S += k (beta * (v - S^T k))^T; o = S^T q`.
///
/// `q`/`k` `[N, Hk, D]`, `v` `[N, Hv, Dv]`, `decay` = exp(g) and `beta` `[N, Hv]`,
/// or `decay` `[N, Hv, D]`: one per key channel (Kimi delta attention)
/// (N tokens, packed per `seqs`). With `l2norm`, q and k are L2-normalized
/// (eps 1e-6); q is scaled by `D^-0.5`. Value heads share key heads grouped
/// (HF) or tiled (llama.cpp GGUF). State pool row: `[Hv * D * Dv]`.
/// Returns `[N, Hv, Dv]` F32.
#[allow(clippy::too_many_arguments)]
pub fn delta_rule(
    rec_pool: &Tensor,
    seqs: Seqs<'_>,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
    l2norm: bool,
    k_heads_tiled: bool,
) -> Result<Tensor> {
    let dev = q.device().clone();
    let (_, hk, d_head) = q.dims3()?;
    let (_, n_heads_v, dv) = v.dims3()?;
    if hk == 0 || n_heads_v % hk != 0 {
        return Err(anyhow!("gated delta rule: {n_heads_v} value heads not a multiple of {hk} key heads"));
    }
    let by_channel = decay.rank() == 3;
    let n = q.dim(0)?;
    if (by_channel && decay.dims() != [n, n_heads_v, d_head]) || (!by_channel && decay.dims() != [n, n_heads_v]) {
        return Err(anyhow!("gated delta rule: a decay of {:?} for {n} tokens, {n_heads_v} heads and {d_head} key channels", decay.dims()));
    }
    let (q, k, v) = (q.to_dtype(DType::F32)?, k.to_dtype(DType::F32)?, v.to_dtype(DType::F32)?.contiguous()?);
    let (decay, beta) = (decay.to_dtype(DType::F32)?.contiguous()?, beta.to_dtype(DType::F32)?.contiguous()?);
    let l2 = |t: &Tensor| -> Result<Tensor> {
        if !l2norm {
            return Ok(t.clone());
        }
        let denom = (t.sqr()?.sum_keepdim(2)? + 1e-6f64)?.sqrt()?;
        Ok(t.broadcast_div(&denom)?)
    };
    let mut q_n = (l2(&q)? * (1.0f64 / (d_head as f64).sqrt()))?;
    let mut k_n = l2(&k)?;
    let rep = n_heads_v / hk;
    if rep > 1 {
        q_n = expand_k_heads(&q_n, rep, k_heads_tiled)?;
        k_n = expand_k_heads(&k_n, rep, k_heads_tiled)?;
    }
    if cpu_recurrence::ok(rec_pool) {
        let rule = Recurrence { a: &k_n, b: &v, decay: &decay, decay_by_row: by_channel, correct: Some(&beta), read: Read::Rows(&q_n) };
        return cpu_recurrence::recurrence(rec_pool, seqs, &rule);
    }
    // The kernels are for square states with one decay per head.
    if !by_channel && dv == d_head && d_head <= crate::fused_delta::MAX_HEAD_DIM && fused_device_ok(&dev) {
        return match seqs {
            Seqs::Decode { slots } => fused_decode(rec_pool, slots, &q_n, &k_n, &v, &decay, &beta),
            Seqs::Packed { slots, cu_seqlens } => {
                let mut outs = Vec::with_capacity(slots.len());
                for (i, &slot) in slots.iter().enumerate() {
                    let (s, len) = (cu_seqlens[i] as usize, (cu_seqlens[i + 1] - cu_seqlens[i]) as usize);
                    if len == 0 {
                        continue; // zero-sized ops are invalid launches
                    }
                    let part = |t: &Tensor| t.narrow(0, s, len)?.contiguous();
                    outs.push(fused_prefill(rec_pool, slot, &part(&q_n)?, &part(&k_n)?, &part(&v)?, &part(&decay)?, &part(&beta)?)?);
                }
                if outs.is_empty() {
                    return Ok(Tensor::zeros((0, n_heads_v, d_head), DType::F32, &dev)?);
                }
                Ok(Tensor::cat(&outs, 0)?)
            }
        };
    }
    delta_rule_tensors(rec_pool, seqs, &q_n, &k_n, &v, &decay, &beta)
}

/// [`delta_rule`] on normalized inputs with one key head per value head, in
/// plain tensor operations, for devices without a kernel.
fn delta_rule_tensors(
    rec_pool: &Tensor,
    seqs: Seqs<'_>,
    q_n: &Tensor,
    k_n: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    let ((_, n_heads_v, dv), d_head) = (v.dims3()?, k_n.dim(2)?);
    let channels = if decay.rank() == 3 { d_head } else { 1 };
    let dev = v.device().clone();
    match seqs {
        Seqs::Decode { slots } => {
            let b = slots.dim(0)?;
            let state_flat = n_heads_v * d_head * dv;
            let state = rec_pool
                .index_select(slots, 0)?
                .to_dtype(DType::F32)?
                .reshape((b, n_heads_v, d_head, dv))?
                .broadcast_mul(&decay.reshape((b, n_heads_v, channels, 1))?)?;
            let v_pred = state.broadcast_mul(&k_n.unsqueeze(3)?)?.sum(2)?;
            let delta = (v - v_pred)?.broadcast_mul(&beta.reshape((b, n_heads_v, 1))?)?;
            let new_state = (state + k_n.unsqueeze(3)?.broadcast_mul(&delta.unsqueeze(2)?)?)?;
            let idx = slots.unsqueeze(1)?.broadcast_as((b, state_flat))?.contiguous()?;
            rec_pool.scatter_set(&idx, &new_state.reshape((b, state_flat))?.to_dtype(rec_pool.dtype())?.contiguous()?, 0)?;
            Ok(new_state.broadcast_mul(&q_n.unsqueeze(3)?)?.sum(2)?)
        }
        Seqs::Packed { slots, cu_seqlens } => {
            let mut outs = Vec::with_capacity(slots.len());
            for (i, &slot_u32) in slots.iter().enumerate() {
                let (s, e) = (cu_seqlens[i] as usize, cu_seqlens[i + 1] as usize);
                if e == s {
                    continue; // zero-sized ops are invalid launches
                }
                let len = e - s;
                let (qs, ks, vs) = (q_n.narrow(0, s, len)?, k_n.narrow(0, s, len)?, v.narrow(0, s, len)?);
                let (ds, bs) = (decay.narrow(0, s, len)?, beta.narrow(0, s, len)?);
                let slot = slot_u32 as usize;
                let mut state = rec_pool.narrow(0, slot, 1)?.to_dtype(DType::F32)?.reshape((n_heads_v, d_head, dv))?;
                let mut ys = Vec::with_capacity(len);
                for t in 0..len {
                    let q_t = qs.narrow(0, t, 1)?.squeeze(0)?;
                    let k_t = ks.narrow(0, t, 1)?.squeeze(0)?;
                    let v_t = vs.narrow(0, t, 1)?.squeeze(0)?;
                    state = state.broadcast_mul(&ds.narrow(0, t, 1)?.reshape((n_heads_v, channels, 1))?)?;
                    let v_pred = state.broadcast_mul(&k_t.unsqueeze(2)?)?.sum(1)?;
                    let delta = (v_t - v_pred)?.broadcast_mul(&bs.narrow(0, t, 1)?.reshape((n_heads_v, 1))?)?;
                    state = (state + k_t.unsqueeze(2)?.broadcast_mul(&delta.unsqueeze(1)?)?)?;
                    ys.push(state.broadcast_mul(&q_t.unsqueeze(2)?)?.sum(1)?.unsqueeze(0)?);
                }
                rec_pool.slice_set(&state.reshape((1, n_heads_v * d_head * dv))?.to_dtype(rec_pool.dtype())?.contiguous()?, 0, slot)?;
                outs.push(Tensor::cat(&ys, 0)?);
            }
            if outs.is_empty() {
                return Ok(Tensor::zeros((0, n_heads_v, dv), DType::F32, &dev)?);
            }
            Ok(Tensor::cat(&outs, 0)?)
        }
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

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(unused_variables))]
fn fused_decode(pool: &Tensor, slots: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<Tensor> {
    match pool.device() {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => crate::fused_delta::gated_delta_decode(pool, slots, q, k, v, decay, beta),
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(_) => crate::fused_metal::gated_delta_decode(pool, slots, q, k, v, decay, beta),
        _ => anyhow::bail!("no fused gated-delta kernel for {:?}", pool.device()),
    }
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(unused_variables))]
fn fused_prefill(pool: &Tensor, slot: u32, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<Tensor> {
    match pool.device() {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(_) => crate::fused_delta::gated_delta_prefill(pool, slot, q, k, v, decay, beta),
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(_) => crate::fused_metal::gated_delta_prefill(pool, slot, q, k, v, decay, beta),
        _ => anyhow::bail!("no fused gated-delta kernel for {:?}", pool.device()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// Keys of 3 and values of 5: an F64 pool takes the tensor formulation,
    /// an F32 one the CPU kernel.
    #[test]
    fn key_and_value_sizes_may_differ() -> Result<()> {
        let dev = Device::Cpu;
        let make = |seed: usize, shape: &[usize]| {
            let v: Vec<f32> = (0..shape.iter().product::<usize>()).map(|i| (((i * 37 + seed * 11) % 23) as f32 - 11.0) / 12.0).collect();
            Tensor::from_vec(v, shape, &dev)
        };
        let (n, hk, hv, d, dv) = (7usize, 2usize, 4usize, 3usize, 5usize);
        let (q, k, v) = (make(1, &[n, hk, d])?, make(2, &[n, hk, d])?, make(3, &[n, hv, dv])?);
        let beta = make(5, &[n, hv])?.abs()?;
        let slots = Tensor::new(&[2u32, 1], &dev)?;
        for decay in [make(4, &[n, hv])?.abs()?, make(4, &[n, hv, d])?.abs()?] {
            let mut all = Vec::new();
            for dtype in [DType::F32, DType::F64] {
                let pool = Tensor::zeros((3, hv * d * dv), dtype, &dev)?;
                let mut got = Vec::new();
                for (at, len) in [(0, 5), (5, 2)] {
                    let seqs = if at == 0 { Seqs::Packed { slots: &[2, 1], cu_seqlens: &[0, 3, 5] } } else { Seqs::Decode { slots: &slots } };
                    let of = |t: &Tensor| t.narrow(0, at, len)?.contiguous();
                    let y = delta_rule(&pool, seqs, &of(&q)?, &of(&k)?, &of(&v)?, &of(&decay)?, &of(&beta)?, true, false)?;
                    assert_eq!(y.dims(), [len, hv, dv]);
                    got.extend(y.flatten_all()?.to_vec1::<f32>()?);
                }
                all.push(got);
            }
            assert!(all[0].iter().any(|x| x.abs() > 1e-3));
            assert!(all[0].iter().zip(&all[1]).all(|(a, b)| (a - b).abs() < 1e-5), "{all:?}");
        }
        Ok(())
    }
}
