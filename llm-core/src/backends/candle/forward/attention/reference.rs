//! Per-sequence attention with explicit masks: the path for devices with no
//! fused kernel for this KV dtype (e.g. Metal with quantized KV).

use super::super::super::*;
use super::kv_store::SeqHistory;
use super::LayerAttn;

impl CandleBackend {
    /// Attends each sequence's queries over its history; returns `(tokens, n_heads * d)`.
    pub(super) fn reference_attention(
        &self,
        la: &LayerAttn<'_>,
        meta: &ModelMeta,
        batch: &BatchInput,
        q_4d: &Tensor,
        per_seq_hist: &[SeqHistory],
        token_masks: Option<&[Tensor]>,
        dev: &Device,
    ) -> Result<Tensor> {
        let n_rep = la.n_heads / la.n_kv_heads;
        let mut att_outputs = Vec::with_capacity(per_seq_hist.len());
        for (i, (k_hist, v_hist, total_seq_len)) in per_seq_hist.iter().cloned().enumerate() {
            let tok_start = batch.cu_seqlens[i] as usize;
            let this_seq_len = (batch.cu_seqlens[i + 1] - batch.cu_seqlens[i]) as usize;
            // History is token-major `[total, n_kv, d]`; this path works head-major.
            let k_hist = k_hist.transpose(0, 1)?.contiguous()?;
            let v_hist = v_hist.transpose(0, 1)?.contiguous()?;

            // The window is applied to a local view only; the cache keeps the
            // full history. Narrowing to one shared window is exact only for a
            // single query token (decode). A multi-token chunk keeps the full
            // history and the mask applies each query's own causal + window bound
            // (narrowing would drop valid history for the chunk's earlier tokens).
            let (k_hist, v_hist, total_seq_len, mask_window) = match la.window_len {
                Some(w) if total_seq_len > w && this_seq_len == 1 => {
                    let start = total_seq_len - w;
                    (k_hist.narrow(1, start, w)?, v_hist.narrow(1, start, w)?, w, None)
                }
                Some(w) if total_seq_len > w => (k_hist, v_hist, total_seq_len, Some(w)),
                _ => (k_hist, v_hist, total_seq_len, None),
            };

            // Expand KV heads to query heads after windowing (smaller tensor).
            let k_hist = repeat_kv(k_hist, n_rep)?.contiguous()?;
            let v_hist = repeat_kv(v_hist, n_rep)?.contiguous()?;

            let q_i = q_4d.narrow(1, tok_start, this_seq_len)?.squeeze(0)?;
            let q_i = q_i.transpose(0, 1)?.contiguous()?; // (n_heads, this_seq_len, head_dim)
            let k_hist = k_hist.to_dtype(q_i.dtype())?;

            let scores = q_i.matmul(&k_hist.transpose(1, 2)?.contiguous()?)?;
            // f64 scale (the f32 `softmax_scale` exists for the flash kernel only).
            let scores = if let Some(s) = meta.get_attention_scale(la.layer_idx) {
                (scores * (s as f64))?
            } else if meta.ple_dim.is_some() {
                scores
            } else {
                (scores / (la.head_dim as f64).sqrt())?
            };

            let scores = match la.softcap {
                Some(cap) => ((scores / f64::from(cap))?.tanh()? * f64::from(cap))?,
                None => scores,
            };

            let scores = match la.slopes {
                [] => scores,
                slopes => {
                    // Places counted from the last token, which is the last query.
                    let of = |n: usize| (0..n).map(move |i| i as f32 + 1.0 - n as f32).collect::<Vec<_>>();
                    let keys = Tensor::from_vec(of(total_seq_len), (1, 1, total_seq_len), dev)?;
                    let queries = Tensor::from_vec(of(this_seq_len), (1, this_seq_len, 1), dev)?;
                    let slopes = Tensor::new(slopes, dev)?.reshape((la.n_heads, 1, 1))?;
                    let bias = keys.broadcast_sub(&queries)?.broadcast_mul(&slopes)?;
                    scores.broadcast_add(&bias.to_dtype(scores.dtype())?)?
                }
            };

            // Never underflows: narrowed branch guards `w >= this_seq_len`;
            // otherwise `total_seq_len - this_seq_len = offset`.
            let seq_len_before = total_seq_len - this_seq_len;
            let scores = if this_seq_len > 1 || mask_window.is_some() {
                let mask = self.get_causal_mask(this_seq_len, total_seq_len, seq_len_before, mask_window, scores.dtype(), dev)?;
                scores.broadcast_add(&mask)?
            } else {
                scores
            };

            let scores = match token_masks.and_then(|m| m.get(i)) {
                None => scores,
                Some(bias) => {
                    anyhow::ensure!(la.window_len.is_none(), "attention with both a window and a mask computed from the tokens is not supported");
                    scores.broadcast_add(&bias.to_dtype(scores.dtype())?)?
                }
            };

            let scores = match la.chunk {
                None => scores,
                Some(c) => {
                    // A window has cut the history: places are not what they were.
                    anyhow::ensure!(la.window_len.is_none(), "attention with both a window and chunks is not supported");
                    let mask: Vec<f32> = (seq_len_before..total_seq_len)
                        .flat_map(|q| (0..total_seq_len).map(move |k| if k / c == q / c { 0.0 } else { f32::NEG_INFINITY }))
                        .collect();
                    let mask = Tensor::from_vec(mask, (1, this_seq_len, total_seq_len), dev)?;
                    scores.broadcast_add(&mask.to_dtype(scores.dtype())?)?
                }
            };

            let scores = match la.sinks {
                [] => scores,
                sinks => {
                    let sinks = Tensor::new(sinks, dev)?.to_dtype(scores.dtype())?.reshape((la.n_heads, 1, 1))?;
                    Tensor::cat(&[scores, sinks.broadcast_as((la.n_heads, this_seq_len, 1))?.contiguous()?], 2)?
                }
            };

            let probs = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
            let probs = probs.narrow(2, 0, total_seq_len)?.contiguous()?;
            // Softmax may upcast (Metal F16 -> F32); align V to it.
            let v_hist = v_hist.to_dtype(probs.dtype())?;
            let out_i = probs.matmul(&v_hist)?.transpose(0, 1)?.contiguous()?;
            att_outputs.push(out_i.reshape((this_seq_len, la.n_heads * la.head_dim))?);
        }
        // Concatenate along the token axis: lengths differ per sequence, and
        // `cu_seqlens` order restores the packed layout.
        Ok(Tensor::cat(&att_outputs, 0)?)
    }
}
