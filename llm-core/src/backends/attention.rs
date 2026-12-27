//! Attention-related math primitives: RMSNorm, RoPE, and KV repeat.
//!
//! These are pure functions/types with no state. They take tensors and
//! return tensors. The `CandleBackend` forward pass imports them directly.

use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};

use crate::types::BatchInput;

// ---------------------------------------------------------------------------
// RawKvCache — host-side sequence-length tracker
// ---------------------------------------------------------------------------

/// Tracks how many tokens have already been processed per sequence.
/// The actual KV tensors live in `CandleBackend::gpu_kv_cache`.
pub(crate) struct RawKvCache {
    seq_lengths: std::collections::HashMap<crate::types::SeqId, usize>,
}

impl RawKvCache {
    pub fn new() -> Self {
        Self { seq_lengths: std::collections::HashMap::new() }
    }

    pub fn get_seq_len(&self, seq_id: crate::types::SeqId) -> usize {
        *self.seq_lengths.get(&seq_id).unwrap_or(&0)
    }

    pub fn set_seq_len(&mut self, seq_id: crate::types::SeqId, len: usize) {
        self.seq_lengths.insert(seq_id, len);
    }

    /// Remove a finished/aborted sequence's tracked length. Without this,
    /// `clear_sequence` left a stale entry behind: a reused `seq_id` would
    /// start `get_seq_len` from wherever the PREVIOUS owner of that id left
    /// off instead of 0, corrupting RoPE position offsets and KV-cache
    /// bookkeeping for whichever new sequence reuses the id.
    pub fn remove_seq(&mut self, seq_id: crate::types::SeqId) {
        self.seq_lengths.remove(&seq_id);
    }
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

/// Root Mean Square Layer Normalization.
///
/// When `is_gemma` is `true`, applies Gemma-style `(1 + weight)` scaling
/// (for HuggingFace SafeTensors format only — GGUF Gemma weights are already
/// stored without the +1 offset). Applied once here at construction (baked
/// into `weight`) rather than on every `forward()` call.
pub(crate) struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn new(weight: Tensor, eps: f64, is_gemma: bool) -> Self {
        let w_scaled = if is_gemma {
            weight.affine(1.0, 1.0).unwrap_or_else(|_| weight.clone())
        } else {
            weight
        };
        Self { weight: w_scaled, eps }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Use candle-nn's native fused RMSNorm kernel (one GPU dispatch, with an
        // f32 accumulator for the sum-of-squares reduction internally regardless
        // of input dtype - same numerically-safe design used by every other
        // model on this backend) instead of chaining 6+ separate elementwise ops
        // (sqr/mean/sqrt/div/mul + dtype casts). Confirmed via LLM_PROFILE_STEP=1
        // on real CUDA hardware: `norm` was the single largest per-step category,
        // ahead of matmul - the signature of per-call GPU dispatch overhead
        // dominating over the (tiny) actual compute, exactly what fusion fixes.
        let dtype = x.dtype();
        let w_len = self.weight.dim(0)?;
        let last_dim = x.dim(x.rank() - 1)?;
        let x = if x.is_contiguous() { x.clone() } else { x.contiguous()? };
        let w = if self.weight.dtype() == dtype { self.weight.clone() } else { self.weight.to_dtype(dtype)? };

        // QK-Norm case: weight covers a head_dim slice but x has full concat dim.
        if last_dim != w_len && last_dim % w_len == 0 {
            let rank = x.rank();
            let h = last_dim / w_len;
            match rank {
                3 => {
                    let (b, s, _) = x.dims3()?;
                    let out = candle_nn::ops::rms_norm(&x.reshape((b, s, h, w_len))?, &w, self.eps as f32)?;
                    Ok(out.reshape((b, s, last_dim))?)
                }
                2 => {
                    let (s, _) = x.dims2()?;
                    let out = candle_nn::ops::rms_norm(&x.reshape((s, h, w_len))?, &w, self.eps as f32)?;
                    Ok(out.reshape((s, last_dim))?)
                }
                _ => Err(anyhow!("Unsupported rank {} in RmsNorm with QK reshaping", rank)),
            }
        } else {
            Ok(candle_nn::ops::rms_norm(&x, &w, self.eps as f32)?)
        }
    }
}

/// RMSNorm without a learned scale weight (used in vision encoder blocks).
pub(crate) fn rms_norm_no_scale(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = if orig_dtype == DType::F32 { x.clone() } else { x.to_dtype(DType::F32)? };
    let variance = x_f32.sqr()?.mean_keepdim(x_f32.rank() - 1)?;
    let denom = (variance + eps)?.sqrt()?;
    let x_norm_f32 = x_f32.broadcast_div(&denom)?;
    if orig_dtype == DType::F32 { Ok(x_norm_f32) } else { Ok(x_norm_f32.to_dtype(orig_dtype)?) }
}

// ---------------------------------------------------------------------------
// Rotary Position Embedding (interleaved, GGUF-compatible)
// ---------------------------------------------------------------------------

/// Apply interleaved (GGUF) or half-split/NeoX (HF SafeTensors) RoPE to both Q and K.
pub(crate) fn apply_rope_with_cos_sin_mode(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rope_theta: f32,
    use_neox: bool,
) -> Result<(Tensor, Tensor)> {
    if rope_theta == 0.0 {
        return Ok((q.clone(), k.clone()));
    }
    let (b_sz, seq_len, n_heads, head_dim) = q.dims4()?;
    let (_, _, n_kv_heads, _) = k.dims4()?;

    let q_out = if use_neox {
        rotate_neox(q, cos, sin, b_sz, seq_len, n_heads, head_dim)?
    } else {
        rotate_interleaved(q, cos, sin, b_sz, seq_len, n_heads, head_dim)?
    };
    let k_out = if use_neox {
        rotate_neox(k, cos, sin, b_sz, seq_len, n_kv_heads, head_dim)?
    } else {
        rotate_interleaved(k, cos, sin, b_sz, seq_len, n_kv_heads, head_dim)?
    };
    Ok((q_out, k_out))
}

/// Apply interleaved or half-split/NeoX RoPE to Q only using precomputed cos/sin.
pub(crate) fn apply_rope_q_with_cos_sin_mode(
    q: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rope_theta: f32,
    use_neox: bool,
) -> Result<Tensor> {
    if rope_theta == 0.0 {
        return Ok(q.clone());
    }
    let (b_sz, seq_len, n_heads, head_dim) = q.dims4()?;
    if use_neox {
        rotate_neox(q, cos, sin, b_sz, seq_len, n_heads, head_dim)
    } else {
        rotate_interleaved(q, cos, sin, b_sz, seq_len, n_heads, head_dim)
    }
}

/// Build the inverse frequency vector: `1 / theta^(2i / head_dim)`. Pure
/// function of `(half_dim, head_dim, rope_theta)` - callers should cache
/// the result across calls when these don't change (see
/// `CandleBackend::get_inv_freq`), since this used to be rebuilt (host
/// `Vec<f32>` alloc + fresh device upload) on every single RoPE
/// application before that caching existed.
pub(crate) fn build_inv_freq(
    half_dim: usize,
    head_dim: usize,
    rope_theta: f32,
    dev: &candle_core::Device,
) -> Result<Tensor> {
    let inv_freq_vec: Vec<f32> = (0..half_dim)
        .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    Ok(Tensor::from_vec(inv_freq_vec, (1, half_dim), dev)?)
}

/// Build per-position cos/sin matrices incorporating KV-cache offset.
///
/// `q`/`k` are packed as `(1, total_tokens, n_heads, head_dim)` — a single
/// "batch of 1" row holding every sequence's tokens back-to-back (see
/// `CandleBackend::forward_pass`'s `input_ids` construction). Each token's
/// RoPE position must therefore be derived from ITS OWN sequence's KV-cache
/// offset plus its offset WITHIN that sequence — not from a single shared
/// `kv_cache.get_seq_len` call for a `b`-th "batch row", which silently
/// assumed every sequence in the batch had the same length and were arranged
/// one-per-batch-row. `batch.cu_seqlens` gives the exact token-axis boundary
/// of each sequence in the packed buffer, so we walk those boundaries instead.
/// Rotary positions with a time, row and column axis (Qwen-VL's M-RoPE): each
/// frequency turns with one of them. Text has the same position on all three.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mrope {
    /// Frequencies per axis.
    pub sections: [usize; 3],
    /// Axes alternate along the frequencies instead of taking a block each.
    pub interleaved: bool,
}

/// An image in a sequence: `rows * cols` tokens from token `start` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImageGrid {
    pub start: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Mrope {
    fn axis(&self, k: usize) -> usize {
        let [t, h, _] = self.sections;
        if self.interleaved {
            if k < self.sections[k % 3] * 3 { k % 3 } else { 0 }
        } else if k < t {
            0
        } else if k < t + h {
            1
        } else {
            2
        }
    }

    /// `(time, row, column)` position of token `t` of a sequence with `grids`
    /// (in order). An image advances the text after it by its longer side.
    pub(crate) fn position(grids: &[ImageGrid], t: usize) -> [usize; 3] {
        let mut saved = 0;
        for g in grids.iter().take_while(|g| g.start <= t) {
            let (base, at) = (g.start - saved, t - g.start);
            if at < g.rows * g.cols {
                return [base, base + at / g.cols, base + at % g.cols];
            }
            saved += g.rows * g.cols - g.rows.max(g.cols);
        }
        [t - saved; 3]
    }
}

pub(crate) fn build_cos_sin(
    b_sz: usize,
    seq_len: usize,
    batch: &BatchInput,
    kv_cache: &RawKvCache,
    inv_freq: &Tensor,
    dtype: DType,
    dev: &candle_core::Device,
    mrope: Option<(&Mrope, &std::collections::HashMap<crate::types::SeqId, Vec<ImageGrid>>)>,
) -> Result<(Tensor, Tensor)> {
    let total_tokens = b_sz * seq_len;
    if batch.cu_seqlens.last().copied() != Some(total_tokens as u32) {
        return Err(anyhow!(
            "build_cos_sin: cu_seqlens last entry ({:?}) does not match q/k total token count ({})",
            batch.cu_seqlens.last(), total_tokens
        ));
    }
    // Sequences without images have one position per token.
    let mrope = mrope.filter(|(_, grids)| batch.seq_ids.iter().any(|s| grids.contains_key(s)));
    let mut pos_vec = Vec::with_capacity(total_tokens);
    let mut pos_3d: Vec<f32> = Vec::new();
    for (i, &seq_id) in batch.seq_ids.iter().enumerate() {
        let offset = kv_cache.get_seq_len(seq_id);
        let grids = mrope.and_then(|(_, g)| g.get(&seq_id)).map_or(&[][..], Vec::as_slice);
        let start = batch.cu_seqlens[i] as usize;
        let end = batch.cu_seqlens[i + 1] as usize;
        for t in 0..(end - start) {
            pos_vec.push((offset + t) as f32);
            if mrope.is_some() {
                pos_3d.extend(Mrope::position(grids, offset + t).map(|p| p as f32));
            }
        }
    }
    if pos_vec.len() != total_tokens {
        return Err(anyhow!(
            "build_cos_sin: cu_seqlens-derived token count ({}) does not match q/k total token count ({})",
            pos_vec.len(), total_tokens
        ));
    }
    let freqs = match mrope {
        None => Tensor::from_vec(pos_vec, (total_tokens, 1), dev)?.matmul(inv_freq)?,
        Some((m, _)) => {
            // [tokens, 3] x [3, half]: every frequency reads its own axis.
            let half = inv_freq.dim(1)?;
            if m.sections.iter().sum::<usize>() != half {
                return Err(anyhow!("M-RoPE sections {:?} do not cover {half} frequencies", m.sections));
            }
            let select: Vec<f32> = (0..3 * half).map(|i| if m.axis(i % half) == i / half { 1.0 } else { 0.0 }).collect();
            let select = Tensor::from_vec(select, (3, half), dev)?.to_dtype(inv_freq.dtype())?;
            Tensor::from_vec(pos_3d, (total_tokens, 3), dev)?.matmul(&select.broadcast_mul(inv_freq)?)?
        }
    };
    let cos = freqs.cos()?.to_dtype(dtype)?.reshape((b_sz, seq_len, freqs.dim(1)?))?;
    let sin = freqs.sin()?.to_dtype(dtype)?.reshape((b_sz, seq_len, freqs.dim(1)?))?;
    Ok((cos, sin))
}

/// Pure on-GPU RoPE cos/sin from a pre-uploaded `[total_tokens]` u32 position tensor.
/// Zero host allocations or H2D copies — safe inside CUDA Graph capture.
pub(crate) fn build_cos_sin_from_positions(
    b_sz: usize,
    seq_len: usize,
    positions_u32: &Tensor,
    inv_freq: &Tensor,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    let total_tokens = b_sz * seq_len;
    let pos = positions_u32.to_dtype(DType::F32)?.reshape((total_tokens, 1))?;
    let freqs = pos.matmul(inv_freq)?;
    let cos = freqs.cos()?.to_dtype(dtype)?.reshape((b_sz, seq_len, freqs.dim(1)?))?;
    let sin = freqs.sin()?.to_dtype(dtype)?.reshape((b_sz, seq_len, freqs.dim(1)?))?;
    Ok((cos, sin))
}

/// Apply interleaved rotation to a Q or K tensor.
///
/// Weights stored in GGUF use an interleaved rotation layout where positions
/// `(2i, 2i+1)` are rotated as a pair (as opposed to the "rotate-half"/NeoX
/// convention, which splits the head dim into two contiguous blocks). This
/// codebase's loaders never permute weights to the rotate-half layout, so
/// this function must stay adjacent-pair — switching it to rotate-half
/// without a matching weight permutation silently produces wrong attention
/// math for every RoPE-using model on every backend.
///
/// `cos`/`sin` are `(b_sz, seq_len, 1, half_dim)`.
fn rotate_interleaved_reference(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    b_sz: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let half_dim = cos.dim(candle_core::D::Minus1)?;
    let rope_dim = half_dim * 2;
    let (x_rot, x_pass) = if rope_dim < head_dim {
        (
            x.narrow(candle_core::D::Minus1, 0, rope_dim)?.contiguous()?,
            Some(x.narrow(candle_core::D::Minus1, rope_dim, head_dim - rope_dim)?),
        )
    } else {
        (x.clone(), None)
    };
    let x_reshaped = x_rot.reshape((b_sz, seq_len, n_heads, half_dim, 2))?;
    let x1 = x_reshaped.narrow(candle_core::D::Minus1, 0, 1)?;
    let x2 = x_reshaped.narrow(candle_core::D::Minus1, 1, 1)?;

    let cos = cos.reshape((b_sz, seq_len, 1, half_dim, 1))?;
    let sin = sin.reshape((b_sz, seq_len, 1, half_dim, 1))?;

    let out1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let out2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    let rotated = Tensor::cat(&[out1, out2], candle_core::D::Minus1)?.reshape((b_sz, seq_len, n_heads, rope_dim))?;
    if let Some(pass) = x_pass {
        Ok(Tensor::cat(&[&rotated, &pass], candle_core::D::Minus1)?)
    } else {
        Ok(rotated)
    }
}

/// Half-split (NeoX / HuggingFace SafeTensors) rotary embedding:
/// pairs `(x[i], x[i + half_dim])` rather than `(x[2i], x[2i + 1])`.
fn rotate_neox_reference(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    b_sz: usize,
    seq_len: usize,
    _n_heads: usize,
    head_dim: usize,
) -> Result<Tensor> {
    let half_dim = cos.dim(candle_core::D::Minus1)?;
    let rope_dim = half_dim * 2;
    let (x_rot, x_pass) = if rope_dim < head_dim {
        (
            x.narrow(candle_core::D::Minus1, 0, rope_dim)?.contiguous()?,
            Some(x.narrow(candle_core::D::Minus1, rope_dim, head_dim - rope_dim)?),
        )
    } else {
        (x.clone(), None)
    };
    let x1 = x_rot.narrow(candle_core::D::Minus1, 0, half_dim)?;
    let x2 = x_rot.narrow(candle_core::D::Minus1, half_dim, half_dim)?;
    let cos = cos.reshape((b_sz, seq_len, 1, half_dim))?;
    let sin = sin.reshape((b_sz, seq_len, 1, half_dim))?;
    let out1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let out2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    let rotated = Tensor::cat(&[&out1, &out2], candle_core::D::Minus1)?;
    if let Some(pass) = x_pass {
        Ok(Tensor::cat(&[&rotated, &pass], candle_core::D::Minus1)?)
    } else {
        Ok(rotated)
    }
}

// ---------------------------------------------------------------------------
// GQA helper
// ---------------------------------------------------------------------------

/// Repeat KV heads to match the number of Q heads (Grouped Query Attention).
pub(crate) fn repeat_kv(xs: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(xs);
    }
    let (n_kv_heads, seq_len, head_dim) = xs.dims3()?;
    let xs = xs.unsqueeze(1)?;
    let xs = xs.expand((n_kv_heads, n_rep, seq_len, head_dim))?;
    Ok(xs.reshape((n_kv_heads * n_rep, seq_len, head_dim))?)
}

// ---------------------------------------------------------------------------
// Host attention
// ---------------------------------------------------------------------------

/// Borrowed contiguous f32 contents of a CPU tensor (no copy); a non-f32
/// tensor is converted first.
fn with_cpu_f32<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> Result<R>) -> Result<R> {
    let t = if t.dtype() == DType::F32 { t.clone() } else { t.to_dtype(DType::F32)? };
    let t = t.contiguous()?;
    let (storage, layout) = t.storage_and_layout();
    let candle_core::Storage::Cpu(cpu) = &*storage else {
        return Err(anyhow!("host attention: tensor is not on the CPU"));
    };
    let (start, end) = layout
        .contiguous_offsets()
        .ok_or_else(|| anyhow!("host attention: tensor is not contiguous"))?;
    f(&cpu.as_slice::<f32>()?[start..end])
}

/// Causal attention for a packed batch on the CPU. `q`: `(1, total_q,
/// n_heads, d)` (rotated); `hist[i]`: sequence i's token-major history
/// `([total, n_kv, d], [total, n_kv, d], total)` including its new tokens.
/// Returns `(total_q, n_heads * d)` in `cu_seqlens` order.
pub(crate) fn host_attention(
    q: &Tensor,
    cu_seqlens: &[u32],
    hist: &[(Tensor, Tensor, usize)],
    scale: f32,
    window: Option<usize>,
) -> Result<Tensor> {
    let (_, _, n_heads, head_dim) = q.dims4()?;
    let mut outs = Vec::with_capacity(hist.len());
    for (i, (k, v, total)) in hist.iter().enumerate() {
        let start = cu_seqlens[i] as usize;
        let q_len = (cu_seqlens[i + 1] - cu_seqlens[i]) as usize;
        let (_, n_kv, _) = k.dims3()?;
        let shape = llm_kernel::cpu_attention::AttnShape {
            q_len,
            total: *total,
            n_heads,
            n_kv,
            head_dim,
            scale,
            window,
        };
        let q_i = q.narrow(1, start, q_len)?;
        let out = with_cpu_f32(&q_i, |qs| {
            with_cpu_f32(k, |ks| with_cpu_f32(v, |vs| llm_kernel::cpu_attention::attend(qs, ks, vs, shape)))
        })?;
        outs.push(Tensor::from_vec(out, (q_len, n_heads * head_dim), q.device())?);
    }
    Ok(Tensor::cat(&outs, 0)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BatchInput;
    use candle_core::Device;

    /// Regression test for the mixed-length-batch bug: a batch containing two
    /// PREFILL sequences of DIFFERENT prompt lengths, packed back-to-back per
    /// `cu_seqlens` (exactly what `Scheduler::step` produces — see
    /// `llm-scheduler/src/scheduler.rs`'s `BatchInput` construction). Before the
    /// fix, `CandleBackend::forward_pass` reshaped `token_ids` to a uniform
    /// `(num_seqs, token_ids.len() / num_seqs)` grid, which panics outright when
    /// lengths differ, and `build_cos_sin` assigned RoPE positions assuming one
    /// batch "row" per sequence of equal length. This test drives `build_cos_sin`
    /// directly (the position-id half of the fix) with a 3-token and a 5-token
    /// sequence packed into one `total_tokens = 8` batch and asserts:
    /// 1. it does not error / panic on the length mismatch, and
    /// 2. each token gets the RoPE position belonging to ITS OWN sequence
    ///    (continuing from that sequence's individual KV-cache offset), with no
    ///    cross-contamination between the two sequences' position ranges.
    #[test]
    fn build_cos_sin_handles_mixed_length_batch_without_cross_contamination() {
        let dev = Device::Cpu;

        // Sequence A: seq_id=1, already has 10 cached tokens, contributes 3 new
        // tokens this step (e.g. a partial-prefill continuation).
        // Sequence B: seq_id=2, fresh (0 cached tokens), contributes 5 new
        // tokens this step (an initial prompt prefill).
        // Packed token_ids buffer would be [A0,A1,A2, B0,B1,B2,B3,B4] (8 total);
        // cu_seqlens = [0, 3, 8] marks that boundary.
        let batch = BatchInput {
            seq_ids: vec![1, 2],
            token_ids: vec![0u32; 8], // token values are irrelevant to build_cos_sin
            cu_seqlens: vec![0, 3, 8],
            block_tables: vec![vec![0], vec![1]],
            is_prefill: vec![true, true],
            media: Vec::new(),
            need_logits: Vec::new(),
            sampling: Vec::new(),
            penalty_tokens: Vec::new(),
            guesses: Vec::new(),
            adapters: Vec::new(),
        };

        let mut kv_cache = RawKvCache::new();
        kv_cache.set_seq_len(1, 10);
        kv_cache.set_seq_len(2, 0);

        let head_dim = 4;
        let half_dim = head_dim / 2;
        let inv_freq = build_inv_freq(half_dim, head_dim, 10000.0, &dev).unwrap();

        let total_tokens = batch.token_ids.len();
        let (cos, _sin) = build_cos_sin(1, total_tokens, &batch, &kv_cache, &inv_freq, DType::F32, &dev, None)
            .expect("build_cos_sin must not error on a mixed-length packed batch");

        assert_eq!(cos.dims(), &[1, total_tokens, half_dim]);

        // Recover the per-token cos(pos * inv_freq[0]) implied value and back out
        // the effective position for the first frequency component, then check
        // sequence A's 3 tokens continue from offset 10 (positions 10,11,12) and
        // sequence B's 5 tokens start fresh from offset 0 (positions 0,1,2,3,4) —
        // i.e. no cross-contamination of KV-cache offsets between sequences, and
        // no assumption that both sequences share the same length.
        let cos_vals = cos.reshape((total_tokens, half_dim)).unwrap()
            .narrow(1, 0, 1).unwrap()
            .squeeze(1).unwrap()
            .to_vec1::<f32>().unwrap();

        let expected_positions: [f32; 8] = [10.0, 11.0, 12.0, 0.0, 1.0, 2.0, 3.0, 4.0];
        for (i, &expected_pos) in expected_positions.iter().enumerate() {
            let expected_cos = expected_pos.cos(); // inv_freq[0] == 1.0
            assert!(
                (cos_vals[i] - expected_cos).abs() < 1e-4,
                "token {i}: expected cos(pos={expected_pos}) = {expected_cos}, got {}",
                cos_vals[i]
            );
        }
    }

    #[test]
    fn mrope_positions_follow_the_image_grid() {
        // Two text tokens, a 2x3 image, one text token, a 2x2 image, text.
        let grids = [ImageGrid { start: 2, rows: 2, cols: 3 }, ImageGrid { start: 9, rows: 2, cols: 2 }];
        let at = |t| Mrope::position(&grids, t);
        assert_eq!(at(1), [1, 1, 1]);
        assert_eq!(at(2), [2, 2, 2]);
        assert_eq!(at(7), [2, 3, 4]);
        assert_eq!(at(8), [5, 5, 5]); // 2 + max(2, 3)
        assert_eq!(at(12), [6, 7, 7]);
        assert_eq!(at(13), [8, 8, 8]);
        assert_eq!(Mrope::position(&[], 40), [40; 3]);
        // transformers' Qwen3-VL interleaving: THWTHW...T, leftovers on time.
        let m = Mrope { sections: [3, 2, 1], interleaved: true };
        assert_eq!((0..6).map(|k| m.axis(k)).collect::<Vec<_>>(), [0, 1, 2, 0, 1, 0]);
        let m = Mrope { sections: [1, 2, 3], interleaved: false };
        assert_eq!((0..6).map(|k| m.axis(k)).collect::<Vec<_>>(), [0, 1, 1, 2, 2, 2]);
    }

    #[test]
    fn build_cos_sin_rejects_cu_seqlens_token_count_mismatch() {
        let dev = Device::Cpu;
        let batch = BatchInput {
            seq_ids: vec![1],
            token_ids: vec![0u32; 4],
            cu_seqlens: vec![0, 3], // wrong: should be 4 to match token_ids.len()
            block_tables: vec![vec![0]],
            is_prefill: vec![true],
            media: Vec::new(),
            need_logits: Vec::new(),
            sampling: Vec::new(),
            penalty_tokens: Vec::new(),
            guesses: Vec::new(),
            adapters: Vec::new(),
        };
        let kv_cache = RawKvCache::new();
        let head_dim = 4;
        let inv_freq = build_inv_freq(head_dim / 2, head_dim, 10000.0, &dev).unwrap();
        let result = build_cos_sin(1, 4, &batch, &kv_cache, &inv_freq, DType::F32, &dev, None);
        assert!(result.is_err(), "cu_seqlens/token-count mismatch must be a hard error, not silently truncated/padded");
    }
}


// ---------------------------------------------------------------------------
// Fused RoPE (candle_nn kernels: one launch on CUDA / Metal / CPU instead of
// ~10 elementwise ops). Same math as the `*_reference` versions above, which
// the tests below compare against.
// ---------------------------------------------------------------------------

/// `LLM_ROPE_REFERENCE=1`: use the unfused reference implementation.
fn rope_reference() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LLM_ROPE_REFERENCE").as_deref() == Ok("1"))
}

/// Split off the rotated prefix (partial rotary) and make cos/sin match.
fn rope_parts(x: &Tensor, cos: &Tensor, sin: &Tensor, b_sz: usize, seq_len: usize, head_dim: usize)
    -> Result<(Tensor, Option<Tensor>, Tensor, Tensor)> {
    let half_dim = cos.dim(candle_core::D::Minus1)?;
    let rope_dim = half_dim * 2;
    let (x_rot, x_pass) = if rope_dim < head_dim {
        (
            x.narrow(candle_core::D::Minus1, 0, rope_dim)?,
            Some(x.narrow(candle_core::D::Minus1, rope_dim, head_dim - rope_dim)?),
        )
    } else {
        (x.clone(), None)
    };
    let cs = |t: &Tensor| -> Result<Tensor> {
        let t = t.reshape((b_sz, seq_len, half_dim))?;
        let t = if b_sz == 1 { t.squeeze(0)? } else { t };
        Ok(t.to_dtype(x.dtype())?.contiguous()?)
    };
    Ok((x_rot, x_pass, cs(cos)?, cs(sin)?))
}

fn rejoin(rotated: Tensor, pass: Option<Tensor>) -> Result<Tensor> {
    Ok(match pass {
        Some(p) => Tensor::cat(&[&rotated, &p], candle_core::D::Minus1)?,
        None => rotated,
    })
}

/// NeoX / half-split rotation (`(b, t, h, d)` layout, fused).
fn rotate_neox(x: &Tensor, cos: &Tensor, sin: &Tensor, b_sz: usize, seq_len: usize, _n_heads: usize, head_dim: usize) -> Result<Tensor> {
    if rope_reference() {
        return rotate_neox_reference(x, cos, sin, b_sz, seq_len, _n_heads, head_dim);
    }
    let (x_rot, pass, c, s) = rope_parts(x, cos, sin, b_sz, seq_len, head_dim)?;
    let r = candle_nn::rotary_emb::rope_thd(&x_rot.contiguous()?, &c, &s)?;
    rejoin(r, pass)
}

/// Interleaved / GGUF rotation (the fused kernel wants `(b, h, t, d)`).
fn rotate_interleaved(x: &Tensor, cos: &Tensor, sin: &Tensor, b_sz: usize, seq_len: usize, _n_heads: usize, head_dim: usize) -> Result<Tensor> {
    if rope_reference() {
        return rotate_interleaved_reference(x, cos, sin, b_sz, seq_len, _n_heads, head_dim);
    }
    let (x_rot, pass, c, s) = rope_parts(x, cos, sin, b_sz, seq_len, head_dim)?;
    let bhtd = x_rot.transpose(1, 2)?.contiguous()?;
    let r = candle_nn::rotary_emb::rope_i(&bhtd, &c, &s)?.transpose(1, 2)?.contiguous()?;
    rejoin(r, pass)
}

#[cfg(test)]
mod fused_rope_tests {
    use super::*;
    use candle_core::Device;

    fn check(neox: bool, b: usize, t: usize, h: usize, d: usize, half: usize) -> Result<()> {
        let mut devs = vec![(Device::Cpu, DType::F32)];
        if let Ok(c) = Device::new_cuda(0) {
            for dt in [DType::F32, DType::BF16, DType::F16] {
                devs.push((c.clone(), dt));
            }
        }
        for (dev, dt) in devs {
            check_on(&dev, dt, neox, b, t, h, d, half)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn check_on(dev: &Device, dt: DType, neox: bool, b: usize, t: usize, h: usize, d: usize, half: usize) -> Result<()> {
        let x = Tensor::randn(0f32, 1.0, (b, t, h, d), dev)?.to_dtype(dt)?;
        let ang = Tensor::randn(0f32, 3.0, (b, t, half), dev)?;
        let (c, s) = (ang.cos()?.to_dtype(dt)?, ang.sin()?.to_dtype(dt)?);
        let (got, want) = if neox {
            (rotate_neox(&x, &c, &s, b, t, h, d)?, rotate_neox_reference(&x, &c, &s, b, t, h, d)?)
        } else {
            (rotate_interleaved(&x, &c, &s, b, t, h, d)?, rotate_interleaved_reference(&x, &c, &s, b, t, h, d)?)
        };
        let err = (got.to_dtype(DType::F32)? - want.to_dtype(DType::F32)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let tol = if dt == DType::F32 { 1e-5 } else { 3e-2 };
        assert!(err < tol, "{dev:?} {dt:?} neox={neox} b={b} t={t} h={h} d={d} half={half}: max err {err}");
        Ok(())
    }

    #[test]
    fn fused_rope_matches_reference() -> Result<()> {
        for neox in [true, false] {
            check(neox, 1, 7, 4, 64, 32)?; // full rotation
            check(neox, 1, 5, 2, 128, 32)?; // partial rotary
            check(neox, 2, 3, 3, 64, 32)?; // batch > 1
        }
        Ok(())
    }
}
