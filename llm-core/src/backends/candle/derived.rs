//! Tensors derived from model shape and cached across steps: causal masks,
//! RoPE inverse frequencies, Hadamard rotations for quantized KV.

use super::*;

impl CandleBackend {
    /// Model-agnostic and hardware-agnostic causal mask caching to eliminate
    /// per-layer host vector allocations and PCIe host-to-device transfers.
    /// The cache lasts one step: its layers share the masks, and kept longer
    /// every prompt length would leave a `tokens x history` matrix behind.
    /// `window`, when `Some(w)`, additionally excludes keys older than `w`
    /// tokens relative to each query (`seq_len_before + q_idx - k_idx >= w`)
    /// - needed whenever a sliding-window layer's un-narrowed, full K/V
    /// history is passed in directly (a single prefill chunk longer than
    /// the window itself: see the `PagedAttention` match arm's comment on
    /// why narrowing to one global window is wrong in that case).
    pub(super) fn get_causal_mask(
        &self,
        num_tokens: usize,
        total_seq_len: usize,
        seq_len_before: usize,
        window: Option<usize>,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let key = (num_tokens, total_seq_len, window, dtype);
        {
            let cache = self.causal_mask_cache.lock();
            if let Some(mask) = cache.get(&key) {
                if mask.device().same_device(device) {
                    return Ok(mask.clone());
                }
            }
        }

        let mut mask_vec = vec![0.0f32; num_tokens * total_seq_len];
        for q_idx in 0..num_tokens {
            for k_idx in 0..total_seq_len {
                let too_future = k_idx > seq_len_before + q_idx;
                let too_old = match window {
                    Some(w) => (seq_len_before + q_idx).saturating_sub(k_idx) >= w,
                    None => false,
                };
                if too_future || too_old {
                    mask_vec[q_idx * total_seq_len + k_idx] = f32::NEG_INFINITY;
                }
            }
        }
        let mask = Tensor::from_vec(mask_vec, (1, num_tokens, total_seq_len), device)?.to_dtype(dtype)?;
        self.causal_mask_cache.lock().insert(key, mask.clone());
        Ok(mask)
    }

    /// Builds the rotations of a model that stretches its context: `full` for
    /// layers that attend to everything, `sliding` for the others.
    pub(super) fn set_rope_scaling(&mut self, meta: &mut ModelMeta, full: Option<&RopeScaling>, sliding: Option<&RopeScaling>) -> Result<()> {
        self.rope_tables.clear();
        self.inv_freq_cache.lock().clear();
        let slides = (0..meta.n_layers).any(|l| meta.is_swa_layer(l));
        // The runtime tells rotations apart by their base.
        if slides && full != sliding && meta.rope_theta_swa.is_none_or(|t| t == meta.rope_theta) {
            meta.rope_theta_swa = Some(meta.rope_theta.next_up());
        }
        for l in 0..meta.n_layers {
            let Some(s) = (if meta.is_swa_layer(l) { sliding } else { full }) else { continue };
            let head_dim = meta.get_head_dim(l);
            let dims = self.rope_dim.filter(|&d| d > 0 && d < head_dim).unwrap_or(head_dim);
            let theta = meta.get_rope_theta(l);
            if let std::collections::hash_map::Entry::Vacant(e) = self.rope_tables.entry((dims, theta.to_bits())) {
                e.insert(s.table(dims, theta)?);
            }
        }
        Ok(())
    }

    /// Factor on the cos and sin of `key`'s rotation.
    pub(super) fn rope_amplitude(&self, key: &(usize, u32)) -> Option<f64> {
        self.rope_tables.get(key).map(|t| f64::from(t.scale)).filter(|s| *s != 1.0)
    }

    pub(super) fn get_inv_freq(&self, head_dim: usize, rope_theta: f32, device: &Device) -> Result<Tensor> {
        // `rope_theta == 0.0` is this codebase's "no RoPE on this layer"
        // convention (see `apply_rope`/`apply_rope_q`'s own early return) -
        // `1/0^x` would produce `inf`, so skip building/caching anything
        // real for it; the caller discards this value immediately anyway.
        if rope_theta == 0.0 {
            return Tensor::zeros((1, head_dim / 2), DType::F32, device).map_err(Into::into);
        }
        let key = (head_dim, rope_theta.to_bits());
        if let Some(cached) = self.inv_freq_cache.lock().get(&key) {
            return Ok(cached.clone());
        }
        let half_dim = head_dim / 2;
        if let Some(t) = self.rope_tables.get(&key) {
            let t = Tensor::new(&t.inv_freq[..], device)?.reshape((1, half_dim))?;
            self.inv_freq_cache.lock().insert(key, t.clone());
            return Ok(t);
        }
        let mut inv_freq = crate::backends::attention::build_inv_freq(half_dim, head_dim, rope_theta, device)?;
        // Apply standard GGUF per-dimension RoPE frequency divisors (`rope_freqs.weight`,
        // used by Gemma-4 proportional RoPE, Llama-3/YaRN, LongRoPE, etc.) whenever the
        // tensor length matches this layer's `half_dim`.
        let mut tmp_cache = HashMap::new();
        if let Ok(rf) = self.get_weight("rope_freqs.weight", &mut tmp_cache) {
            if rf.elem_count() == half_dim {
                let rf_f32 = rf.to_device(device)?.to_dtype(DType::F32)?.reshape((1, half_dim))?;
                inv_freq = inv_freq.broadcast_div(&rf_f32)?;
            }
        }
        self.inv_freq_cache.lock().insert(key, inv_freq.clone());
        Ok(inv_freq)
    }

    /// Cached lookup for the Hadamard rotation matrix applied before Q8/Q4
    /// KV quantization - see `hadamard_cache`'s doc comment for why this is
    /// safe to cache (pure function of `head_dim`, an architecture
    /// constant, cast to a fixed compute dtype).
    pub(super) fn get_hadamard(&self, head_dim: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        let key = (head_dim, dtype);
        if let Some(cached) = self.hadamard_cache.lock().get(&key) {
            return Ok(cached.clone());
        }
        let r_vec = generate_hadamard_orthogonal(head_dim);
        let r_tensor = Tensor::from_vec(r_vec, (head_dim, head_dim), device)?.to_dtype(dtype)?;
        self.hadamard_cache.lock().insert(key, r_tensor.clone());
        Ok(r_tensor)
    }
}
