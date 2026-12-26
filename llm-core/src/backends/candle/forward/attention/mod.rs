//! Paged attention over the KV cache.
//!
//! One `PagedAttention` op runs in three stages:
//! 1. describe the layer ([`LayerAttn`]): head geometry, KV sharing, window, scale;
//! 2. store this step's K/V ([`kv_store`]): the captured-decode paged pool, or
//!    the block store plus each sequence's contiguous history;
//! 3. attend: the paged pool kernel, fused flash over the histories, the CPU
//!    GQA kernel, or the per-sequence [`reference`] path.

mod kv_store;
mod reference;
mod token_mask;

use super::super::*;
use super::step::{RangeState, Step};

/// Per-layer attention parameters, identical for every sequence in a step.
pub(super) struct LayerAttn<'a> {
    pub layer_idx: usize,
    /// Layer whose KV this layer reads (itself unless KV-shared).
    pub src_layer: usize,
    /// Reads another layer's KV and contributes none of its own.
    pub is_shared: bool,
    /// KV stored as Q8/Q4 with a Hadamard rotation of q/k.
    pub quantized: bool,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub window_len: Option<usize>,
    pub softmax_scale: f32,
    pub softcap: Option<f32>,
    /// A score per head beside those of the tokens; its value is zero.
    pub sinks: &'a [f32],
    /// Per head, what a score gains per token of distance (ALiBi).
    pub slopes: &'a [f32],
    /// Tokens see only those since the last multiple of it.
    pub chunk: Option<usize>,
}

impl CandleBackend {
    pub(super) fn exec_attention(
        &self,
        st: &Step<'_>,
        _rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { meta, .. } = *st;
        match op {
            Operator::PagedAttention { q, k, v, output, layer_idx, n_heads: _, n_kv_heads: _, head_dim: _, mask_inputs } => {
                let att_out = self.paged_attention(st, ctx, [q, k, v], *layer_idx, mask_inputs)?;
                ctx.insert(output.clone(), att_out);
            }
            Operator::ExtractQGate { input, output_q, output_gate, layer_idx } => {
                let in_t = ctx.get(input)?;
                let (b_sz, seq_len, dim) = in_t.dims3()?;
                let head_dim = meta.get_head_dim(*layer_idx);
                let expected_q = meta.n_heads * head_dim;
                if dim == expected_q * 2 {
                    // Fused [Q, output_gate] per head (e.g. Qwen 3.5 full-attention layers):
                    // layout is (b_sz, seq_len, n_heads, 2, head_dim).
                    let reshaped = in_t.reshape((b_sz, seq_len, meta.n_heads, 2, head_dim))?;
                    let q = reshaped.narrow(3, 0, 1)?.contiguous()?.reshape((b_sz, seq_len, expected_q))?;
                    let gate = reshaped.narrow(3, 1, 1)?.contiguous()?.reshape((b_sz, seq_len, expected_q))?;
                    ctx.insert(output_q.clone(), q);
                    ctx.insert(output_gate.clone(), gate);
                } else {
                    ctx.insert(output_q.clone(), in_t);
                }
            }
            other => return Err(anyhow!("exec_attention: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }

    /// Runs one attention layer and returns `(1, tokens, n_heads * head_dim)`.
    fn paged_attention(
        &self,
        st: &Step<'_>,
        ctx: &ExecContext,
        [q, k, v]: [&str; 3],
        layer_idx: usize,
        mask_inputs: &[String],
    ) -> Result<Tensor> {
        let Step { batch, meta, paged_step, kv_cache, .. } = *st;
        let q_t = ctx.get(q)?;
        let (b_sz, seq_len, q_dim) = q_t.dims3()?;
        let head_dim = meta.get_head_dim(layer_idx);
        let n_heads = q_dim / head_dim;
        let q_4d = q_t.reshape((b_sz, seq_len, n_heads, head_dim))?;
        let dev = q_4d.device().clone();
        let is_shared = meta.is_kv_shared(layer_idx);

        let quantized = matches!(self.kv_config.dtype, KvDtype::Q8 | KvDtype::Q4);
        // Quantized KV is stored Hadamard-rotated; rotating q too leaves q·k unchanged.
        // Compressed pages rotate K and V themselves.
        let pages = paged_step.is_some() && self.compressed_pages();
        let rotation = if quantized && !pages { Some(self.get_hadamard(head_dim, q_4d.dtype(), &dev)?) } else { None };
        let rotate = |t: Tensor| -> Result<Tensor> {
            match &rotation {
                Some(r) => Ok(t.reshape(((), head_dim))?.matmul(r)?.reshape(t.dims())?),
                None => Ok(t),
            }
        };
        let q_4d = rotate(q_4d)?;

        // This step's new K/V, `(1, tokens, n_kv, head_dim)`; none for KV-shared layers.
        let (new_kv, n_kv_heads) = if is_shared {
            (None, meta.n_kv_heads)
        } else {
            let k_t = ctx.get(k)?;
            let v_t = ctx.get(v)?;
            let n_kv_heads = k_t.dims3()?.2 / head_dim;
            let k_4d = k_t.reshape((b_sz, seq_len, n_kv_heads, head_dim))?;
            let mut v_4d = v_t.reshape((b_sz, seq_len, n_kv_heads, head_dim))?;
            if meta.ple_dim.is_some() {
                v_4d = rms_norm_no_scale(&v_4d, meta.rms_norm_eps as f64)?;
            }
            (Some((rotate(k_4d)?, v_4d)), n_kv_heads)
        };

        let traced = meta.traced_attention.get(layer_idx);
        // The KV pools were sized by it. (A tensor-parallel rank has a share of the heads.)
        if let Some(t) = traced.filter(|t| self.tp_plan.is_none() && t.n_kv_heads != n_kv_heads) {
            return Err(anyhow!("layer {layer_idx} has {n_kv_heads} key heads, its traced graph says {}", t.n_kv_heads));
        }
        let la = LayerAttn {
            layer_idx,
            src_layer: if is_shared { meta.get_kv_source_layer(layer_idx) } else { layer_idx },
            is_shared,
            quantized,
            n_heads,
            n_kv_heads,
            head_dim,
            window_len: meta.get_sliding_window_len(layer_idx),
            softmax_scale: match meta.get_attention_scale(layer_idx) {
                Some(s) => s,
                None if meta.ple_dim.is_some() => 1.0,
                None => (1.0 / (head_dim as f64).sqrt()) as f32,
            },
            softcap: traced.map_or(self.attn_softcap, |a| a.softcap),
            sinks: traced.map_or(&[], |a| &a.sinks),
            slopes: traced.map_or(&[], |a| &a.slopes),
            chunk: traced.and_then(|a| a.chunk),
        };
        let new_kv = new_kv.as_ref().map(|(k, v)| (k, v));

        let att_out_flat = if let Some(ps) = paged_step {
            // Captured decode: one device-resident pool per layer, slot-addressed.
            let pool = self.paged_pool(&la, ps, &dev)?;
            let center = {
                let mut centers = self.key_centers.lock();
                if let Some((k4, _)) = new_kv {
                    centers.observe_unrotated(layer_idx, k4)?;
                }
                if pages { centers.of(la.src_layer, self.use_neox_rope) } else { None }
            };
            if let Some((k4, v4)) = new_kv {
                let d = n_kv_heads * head_dim;
                pool.write(&ps.slots, &k4.reshape((seq_len, d))?, &v4.reshape((seq_len, d))?, center.as_ref())?;
            }
            let out = pool.attention(&q_4d.squeeze(0)?, ps, la.softmax_scale, la.window_len, center.as_ref())?;
            out.reshape((seq_len, n_heads * head_dim))?
        } else {
            let mut gpu_cache = self.gpu_kv_cache.lock();
            if let Some((k4, v4)) = new_kv {
                self.write_kv_blocks(&mut gpu_cache, &la, batch, kv_cache, k4, v4, &dev)?;
            }
            let per_seq_hist = self.fetch_histories(&gpu_cache, &la, batch, kv_cache, new_kv)?;
            let token_masks = match self.token_masks.get(&layer_idx) {
                Some(mask) => Some(self.token_masks_of_step(st, ctx, &mut gpu_cache, &la, mask, mask_inputs, &dev)?),
                None => None,
            };
            drop(gpu_cache);

            // Fused, batched attention over the cached histories (see
            // `flash_paged`'s module doc). Eligibility is a deterministic function
            // of KV dtype/device: `None` means "not applicable here", never a
            // retry-on-failure fallback; an `Err` once eligible propagates.
            let flash_args = flash_paged::FlashPagedArgs {
                q: &q_4d,
                head_dim,
                cu_seqlens: &batch.cu_seqlens,
                per_seq_hist: &per_seq_hist,
                softmax_scale: la.softmax_scale,
                window_len: la.window_len,
            };
            if token_masks.is_some() || la.softcap.is_some() || !la.sinks.is_empty() || !la.slopes.is_empty() || la.chunk.is_some() {
                self.reference_attention(&la, meta, batch, &q_4d, &per_seq_hist, token_masks.as_deref(), &dev)?
            } else if let Some(flash_out) = flash_paged::try_run(self.kv_config.dtype, &dev, &flash_args)? {
                flash_out.reshape((seq_len, n_heads * head_dim))?
            } else if dev.is_cpu() {
                crate::backends::attention::host_attention(
                    &q_4d, &batch.cu_seqlens, &per_seq_hist, la.softmax_scale, la.window_len,
                )?
            } else {
                self.reference_attention(&la, meta, batch, &q_4d, &per_seq_hist, token_masks.as_deref(), &dev)?
            }
        };

        let tokens = att_out_flat.dim(0)?;
        let mut att_out = att_out_flat.reshape((1, tokens, n_heads * head_dim))?;
        if let Ok(q_gate) = ctx.get(&format!("layer_{}_q_gate", layer_idx)) {
            let gate_sig = candle_nn::ops::sigmoid(&q_gate)?.to_dtype(att_out.dtype())?;
            att_out = att_out.broadcast_mul(&gate_sig)?;
        }
        Ok(att_out)
    }
}
