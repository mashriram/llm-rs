//! Dense (non-GGUF) weight preparation: matmul dtype choice, pre-transposed
//! matmul weights, tied-embedding aliases, checkpoint RoPE frequencies.

use super::super::*;

impl CandleBackend {
    /// Prepares dense weights for the matmul path chosen for this device.
    pub(super) fn prepare_dense_weights(
        &mut self,
        weights: &mut HashMap<String, Tensor>,
        graph: &ComputeGraph,
        config_rope_freqs: Option<Tensor>,
    ) -> Result<()> {
        let mut config_rope_freqs = config_rope_freqs;
        // Pre-transpose dense MatMul weights ONCE here, at load time, instead of
        // redoing `transpose(0, 1)?.contiguous()?` on every forward call (every
        // layer, every decode step). Only applies to the dense-weight path
        // (`weights` non-empty - plain HF safetensors, and AWQ/GPTQ/MLX
        // dequantized weights, none of which go through GGUF's `qmatmul_cache`,
        // which is already pre-prepared once at load by construction). Found
        // while investigating decode throughput far below the GGUF/qmatmul
        // path's numbers on the same CUDA hardware for a real Qwen2-1.5B
        // checkpoint. Keeps the original dtype (no F32 upcast here) so this
        // doesn't change steady-state VRAM usage or the `gpu_cache_budget`
        // device-placement decision above, which already ran against the
        // original (smaller, non-transposed) tensor sizes - transpose+
        // contiguous is a reshuffle, not a resize.
        //
        // Tied embeddings need care: a tied model's `Operator::MatMul` weight
        // name is the literal string `"lm_head.weight"`, which usually has NO
        // tensor of that exact name in the checkpoint - `WeightStore::get`
        // resolves it at lookup time via an alias fallback to
        // `model.embed_tokens.weight` (see `weights.rs`). That same
        // `model.embed_tokens.weight` tensor is ALSO the source for
        // `Operator::Embed`'s row-lookup, which needs its original
        // `[vocab_size, hidden_size]` orientation intact - transposing it in
        // place would silently break embedding lookup. So: a name also used
        // by `Operator::Embed` is left untouched here (the forward-pass
        // MatMul branch below falls back to its own transpose for exactly
        // this case); any OTHER matmul weight not found directly under its
        // own name is assumed to be this tied-alias case, and gets a
        // SEPARATE transposed entry materialized under the alias name,
        // leaving the original (aliased-to) tensor untouched.
        if let Some(rf) = config_rope_freqs.take() {
            weights.entry("rope_freqs.weight".to_string()).or_insert(rf);
        }
        self.inv_freq_cache.lock().clear();
        // Hardware-aware dense matmul dtype (see `matmul_dtype`).
        self.matmul_dtype = if self.device.is_cpu() || std::env::var("LLM_MATMUL_DTYPE").as_deref() == Ok("f32") {
            DType::F32
        } else {
            probe_bf16_matmul(&self.device)
        };
        if self.matmul_dtype == DType::BF16 {
            println!("  [matmul] device supports BF16 GEMM: dense weights in BF16 (F32 accumulate/outputs)");
            // Unquantized GGUF tensors (F32/F16/BF16) arrive as QMatMul::Tensor
            // in F32; move them to the dense BF16 path instead.
            let mut cache = self.qmatmul_cache.lock();
            let dense: Vec<String> = cache
                .iter()
                .filter(|(_, q)| !matches!(q, candle_core::quantized::QMatMul::QTensor(_)))
                .map(|(k, _)| k.clone())
                .collect();
            for name in dense {
                if let Some(q) = cache.remove(&name) {
                    let t = match q {
                        candle_core::quantized::QMatMul::Tensor(t) | candle_core::quantized::QMatMul::TensorF16(t) => t,
                        candle_core::quantized::QMatMul::QTensor(_) => continue,
                    };
                    weights.insert(name, t);
                }
            }
        }
        if !weights.is_empty() {
            let matmul_weight_names: std::collections::HashSet<String> = graph
                .ops
                .iter()
                .filter_map(|op| match op {
                    Operator::MatMul { weight, .. } => Some(weight.clone()),
                    _ => None,
                })
                .collect();
            let embed_weight_names: std::collections::HashSet<String> = graph
                .ops
                .iter()
                .filter_map(|op| match op {
                    Operator::Embed { weight, .. } => Some(weight.clone()),
                    _ => None,
                })
                .collect();
            let qm_keys: std::collections::HashSet<String> = self.qmatmul_cache.lock().keys().cloned().collect();
            let mut pretransposed = std::collections::HashSet::new();
            // cuBLAS reads a `[out, in]` weight at least as fast as a transposed
            // one for every shape and batch size measured (up to 1.5x faster for
            // one row), so CUDA keeps the checkpoint's own layout.
            let keep_layout = matches!(self.device, Device::Cuda(_));
            for name in &matmul_weight_names {
                if embed_weight_names.contains(name) || qm_keys.contains(name) {
                    continue;
                }
                if let Some(w) = weights.get(name) {
                    if w.rank() == 2 {
                        let prepared = if keep_layout { w.contiguous()? } else { w.transpose(0, 1)?.contiguous()? };
                        // Native F16/BF16 stay as-is (converting F16 -> BF16 drops 3
                        // mantissa bits and measurably changes outputs); only F32
                        // checkpoints are narrowed, to the device's matmul dtype.
                        let prepared = if !self.device.is_cpu() && prepared.dtype() == DType::F32 {
                            prepared.to_dtype(self.matmul_dtype)?
                        } else {
                            prepared
                        };
                        weights.insert(name.clone(), prepared);
                        if !keep_layout {
                            pretransposed.insert(name.clone());
                        }
                    }
                } else if name == "lm_head.weight" || name == "output.weight" {
                    for candidate in &["token_embd.weight", "model.embed_tokens.weight", "lm_head.weight", "output.weight"] {
                        if let Some(w) = weights.get(*candidate) {
                            if w.rank() == 2 {
                                // When quantized weights are active, pack tied `lm_head` into compact
                                // Q8_0 QMatMul instead of duplicating a 1.3 GB transposed F16 copy.
                                if !qm_keys.is_empty() && !self.explicit_dequantize {
                                    if let Some((qm, _)) = crate::backends::linear::pack_dense_to_qmatmul(
                                        w,
                                        candle_core::quantized::GgmlDType::Q8_0,
                                        &self.device,
                                    )? {
                                        self.qmatmul_cache.lock().insert(name.clone(), qm);
                                        break;
                                    }
                                }
                                if keep_layout {
                                    let shared = w.contiguous()?;
                                    weights.insert(name.clone(), shared);
                                } else {
                                    let prepared = w.transpose(0, 1)?.contiguous()?;
                                    weights.insert(name.clone(), prepared);
                                    pretransposed.insert(name.clone());
                                }
                            }
                            break;
                        }
                    }
                }
            }
            self.pretransposed_matmul_weights = pretransposed;

            // Tied embedding tables double as dense matmul weights: store them
            // once in the matmul dtype (same size for F16 <-> BF16) so neither
            // the lookup nor the LM head converts them per step. Not when all
            // numbers are to be F32, for comparisons.
            let mm_dt = self.matmul_dtype;
            if !self.device.is_cpu() && std::env::var("LLM_MATMUL_DTYPE").as_deref() != Ok("f32") {
                for name in matmul_weight_names.intersection(&embed_weight_names) {
                    if let Some(w) = weights.get(name) {
                        if w.dtype() == DType::F32 {
                            let c = w.to_dtype(native_half_dtype(w, mm_dt)?)?;
                            weights.insert(name.clone(), c);
                        }
                    }
                    let mut dq = self.deq_cache.lock();
                    if let Some(w) = dq.get(name) {
                        if w.dtype() == DType::F32 {
                            let c = w.to_dtype(native_half_dtype(w, mm_dt)?)?;
                            dq.insert(name.clone(), c);
                        }
                    }
                }
            }
        }

        Ok(())
    }
}
