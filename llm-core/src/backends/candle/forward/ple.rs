//! Per-layer embeddings (Gemma-3n / Gemma-4 PLE).

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_ple(
        &self,
        st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { is_gemma_hf, .. } = *st;
        let RangeState { local_cache, media_spans, .. } = rs;
        match op {
            Operator::PleInput {
                input_ids,
                text_embeddings,
                per_layer_token_embd,
                per_layer_model_proj,
                per_layer_proj_norm,
                output,
            } => {
                let ids_raw = ctx.get(input_ids)?;
                let table = self.get_weight(per_layer_token_embd, local_cache)?;
                let (b_sz, seq_len) = ids_raw.dims2()?;
                let num_tokens = b_sz * seq_len;

                // HF Gemma4Model.forward replaces multimodal placeholder positions
                // with pad_token_id (0) and pad_embedding (0) BEFORE computing
                // per-layer inputs so image/audio soft tokens do not corrupt PLE.
                let ids = if !media_spans.is_empty() {
                    let mut id_vec: Vec<u32> = ids_raw.flatten_all()?.to_vec1()?;
                    for &(start, len) in media_spans.iter() {
                        let end = (start + len).min(id_vec.len());
                        for slot in &mut id_vec[start..end] {
                            *slot = 0;
                        }
                    }
                    Tensor::from_vec(id_vec, (b_sz, seq_len), ids_raw.device())?
                } else {
                    ids_raw.clone()
                };
                
                let n_layers = self.meta.as_ref().map(|m| m.n_layers).unwrap_or(35);
                let ple_dim = self.meta.as_ref().and_then(|m| m.ple_dim).unwrap_or(256);
                let hidden_dim = self.meta.as_ref().map(|m| m.hidden_dim).unwrap_or(1536);

                // Host-side slicing / index selection:
                let lookup_out = if table.device().is_cpu() {
                    let ids_cpu = ids.to_device(&Device::Cpu)?;
                    let ids_flat = ids_cpu.flatten_all()?;
                    let out_flat = table.index_select(&ids_flat, 0)?;
                    let out_cpu = out_flat.reshape((num_tokens, n_layers * ple_dim))?;
                    out_cpu.to_device(&self.device)?
                } else {
                    let ids_flat = ids.flatten_all()?;
                    let out_flat = table.index_select(&ids_flat, 0)?;
                    out_flat.reshape((num_tokens, n_layers * ple_dim))?
                };

                let lookup_out = if lookup_out.dtype() != self.compute_dtype {
                    lookup_out.to_dtype(self.compute_dtype)?
                } else {
                    lookup_out
                };

                let token_identity = lookup_out.reshape((num_tokens, n_layers, ple_dim))?.contiguous()?;
                let token_identity = (token_identity * ((ple_dim as f64).sqrt()))?;

                // Context-aware projection: HF `Gemma4TextModel.project_per_layer_inputs`
                // projects the post-splice `inputs_embeds` (including image/audio features).
                let text_emb = ctx.get(text_embeddings)?;
                let text_emb_flat = text_emb.reshape((num_tokens, hidden_dim))?.contiguous()?;
                let qmatmul_opt = if self.explicit_dequantize {
                    None
                } else {
                    let cache = self.qmatmul_cache.lock();
                    cache.get(per_layer_model_proj).cloned()
                };

                let context_proj = if let Some(qmatmul) = qmatmul_opt {
                    let text_emb_flat_f32 = text_emb_flat.to_dtype(DType::F32)?;
                    let out_f32 = crate::backends::moe::qmatmul_forward_any(&qmatmul, &text_emb_flat_f32)?;
                    out_f32.to_dtype(text_emb_flat.dtype())?
                } else {
                    let model_proj_w = self.get_weight(per_layer_model_proj, local_cache)?
                        .to_device(&self.device)?;
                    let model_proj_w = if model_proj_w.dtype() != text_emb_flat.dtype() {
                        model_proj_w.to_dtype(text_emb_flat.dtype())?
                    } else {
                        model_proj_w
                    };
                    text_emb_flat.matmul(&model_proj_w.t()?)?
                };
                let context_proj = (context_proj / ((hidden_dim as f64).sqrt()))?;
                let context_proj_reshaped = context_proj.reshape((num_tokens, n_layers, ple_dim))?.contiguous()?;

                // Apply RMSNorm specifically to the context projection
                let norm_w = self.get_weight(per_layer_proj_norm, local_cache)?.to_device(&self.device)?;
                let context_aware = RmsNorm::new(norm_w, 1e-6, is_gemma_hf).forward(&context_proj_reshaped)?;

                let context_aware_aligned = if context_aware.dtype() != token_identity.dtype() {
                    context_aware.to_dtype(token_identity.dtype())?
                } else {
                    context_aware
                };

                // Combined: (token_identity + context_aware) * (1 / sqrt(2))
                let combined = ((token_identity + context_aware_aligned)? * (1.0 / 2.0f64.sqrt()))?;

                ctx.insert(output.clone(), combined);
            }
            Operator::PleLayer {
                input,
                per_layer_input,
                layer_idx,
                per_layer_input_gate,
                per_layer_projection,
                post_per_layer_input_norm,
                output,
            } => {
                let in_t = ctx.get(input)?;
                let (b_sz, seq_len, hidden_dim) = in_t.dims3()?;
                let num_tokens = b_sz * seq_len;
                let in_flat = in_t.reshape((num_tokens, hidden_dim))?.contiguous()?;

                let ple_in = ctx.get(per_layer_input)?;
                let ple_slice = ple_in.narrow(1, *layer_idx, 1)?.reshape((num_tokens, ()))?.contiguous()?;

                let qmatmul_gate_opt = if self.explicit_dequantize {
                    None
                } else {
                    let cache = self.qmatmul_cache.lock();
                    cache.get(per_layer_input_gate).cloned()
                };

                let gate_input = if let Some(qmatmul) = qmatmul_gate_opt {
                    let in_flat_f32 = in_flat.to_dtype(DType::F32)?;
                    let out_f32 = crate::backends::moe::qmatmul_forward_any(&qmatmul, &in_flat_f32)?;
                    out_f32.to_dtype(in_flat.dtype())?
                } else {
                    let gate_w = self.get_weight(per_layer_input_gate, local_cache)?
                        .to_device(in_t.device())?
                        .to_dtype(in_flat.dtype())?;
                    in_flat.matmul(&gate_w.t()?)?
                };

                let act_fn = self.meta.as_ref().map(|m| m.hidden_act).unwrap_or(HiddenAct::SiLU);
                let gate_active = match act_fn {
                    HiddenAct::SiLU => (&gate_input * &candle_nn::ops::sigmoid(&gate_input)?)?,
                    HiddenAct::GeLU => gate_input.gelu()?,
                    HiddenAct::ReLU2 => gate_input.relu()?.sqr()?,
                };

                let ple_slice_aligned = if ple_slice.dtype() != gate_active.dtype() {
                    ple_slice.to_dtype(gate_active.dtype())?
                } else {
                    ple_slice
                };
                let gated = gate_active.broadcast_mul(&ple_slice_aligned)?;

                let qmatmul_proj_opt = if self.explicit_dequantize {
                    None
                } else {
                    let cache = self.qmatmul_cache.lock();
                    cache.get(per_layer_projection).cloned()
                };

                let proj_out = if let Some(qmatmul) = qmatmul_proj_opt {
                    let gated_f32 = gated.to_dtype(DType::F32)?;
                    let out_f32 = crate::backends::moe::qmatmul_forward_any(&qmatmul, &gated_f32)?;
                    out_f32.to_dtype(gated.dtype())?
                } else {
                    let proj_w = self.get_weight(per_layer_projection, local_cache)?
                        .to_device(in_t.device())?
                        .to_dtype(gated.dtype())?;
                    gated.matmul(&proj_w.t()?)?
                };

                let norm_w = self.get_weight(post_per_layer_input_norm, local_cache)?.to_device(in_t.device())?;
                let proj_normed = RmsNorm::new(norm_w, 1e-6, is_gemma_hf).forward(&proj_out)?;

                let proj_normed_3d = proj_normed.reshape((b_sz, seq_len, hidden_dim))?.contiguous()?;
                let proj_normed_3d_aligned = if proj_normed_3d.dtype() != in_t.dtype() {
                    proj_normed_3d.to_dtype(in_t.dtype())?
                } else {
                    proj_normed_3d
                };
                let out = (in_t + proj_normed_3d_aligned)?;
                ctx.insert(output.clone(), out);
            }
            other => return Err(anyhow!("exec_ple: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
