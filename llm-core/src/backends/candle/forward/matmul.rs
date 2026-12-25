//! Linear layers: Vulkan-resident, quantized (QMatMul) and dense weights.

use super::super::*;
use super::super::load::merge::MergedWeight;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_matmul(
        &self,
        st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { batch, graph, num_seqs, compiled_qmatmul, vk_followers, merged, adapters, .. } = *st;
        let RangeState { local_cache, vk_pending, merged_pending, .. } = rs;
        match op {
            Operator::MatMul { input, weight, bias, output } => {
                if let Some(t) = merged_pending.remove(&idx) {
                    ctx.insert(output.clone(), t);
                    return Ok(());
                }
                if let Some(m) = merged.get(&idx) {
                    let x = ctx.get(input)?;
                    let mut dims = x.dims().to_vec();
                    let k = dims.pop().ok_or_else(|| anyhow!("matmul {weight}: scalar input"))?;
                    let y = x.reshape(((), k))?;
                    let act = x.dtype();
                    let parts = match &m.weight {
                        MergedWeight::Dense(w) => {
                            let y = y.to_dtype(w.dtype())?.matmul(&w.t()?)?;
                            llm_kernel::fused_step::split_columns(&y, m.bias.as_ref(), &m.sizes)?
                        }
                        MergedWeight::GroupQ4(w) => w.forward_split(&y.to_dtype(DType::BF16)?, m.bias.as_ref(), &m.sizes)?,
                    };
                    for ((&j, &n), t) in m.ops.iter().zip(&m.sizes).zip(parts) {
                        let t = t.reshape([dims.as_slice(), &[n]].concat())?.to_dtype(act)?;
                        if j == idx {
                            ctx.insert(output.clone(), t);
                        } else {
                            merged_pending.insert(j, t);
                        }
                    }
                    return Ok(());
                }
                let mut in_t = ctx.get(input)?;
                // Prefill optimization: `lm_head` only needs the LAST token's hidden
                // state per sequence (not all `total_tokens` during prefill). Slicing
                // before the `[S, hidden] @ [hidden, vocab]` projection cuts prefill
                // lm_head compute and VRAM by up to 750x (e.g. 750-token audio prefill).
                if (output == "logits" || output == "raw_logits")
                    && in_t.rank() == 3
                    && in_t.dim(1)? > num_seqs
                {
                    let last_indices: Vec<u32> = (0..num_seqs)
                        .map(|i| batch.cu_seqlens[i + 1].saturating_sub(1))
                        .collect();
                    let idx_t = Tensor::from_vec(last_indices, num_seqs, in_t.device())?;
                    in_t = in_t.index_select(&idx_t, 1)?.contiguous()?;
                }
                if !adapters.is_empty() {
                    in_t = self.adapter_prescale(adapters, weight, in_t, batch.token_ids.len(), num_seqs)?;
                }
                let qmatmul_opt = compiled_qmatmul.get(idx).and_then(|o| o.as_ref());
                // Vulkan: weight resident in device memory (uploaded once
                // at load in its storage format); only activations move.
                let vk_resident = self.vulkan.as_ref().filter(|vk| vk.has_weight(weight));

                let out = if let Some(t) = vk_pending.remove(&idx) {
                    t
                } else if let Some(vk) = vk_resident {
                    let k = *in_t.dims().last().ok_or_else(|| anyhow!("matmul {weight}: scalar input"))?;
                    let m = in_t.elem_count() / k.max(1);
                    let group: Vec<usize> =
                        std::iter::once(idx).chain(vk_followers.get(&idx).into_iter().flatten().copied()).collect();
                    let mut names: Vec<&str> = Vec::with_capacity(group.len());
                    for &j in &group {
                        let Operator::MatMul { weight: wj, .. } = &graph.ops[j] else {
                            return Err(anyhow!("vulkan matmul group: op {j} is not a MatMul"));
                        };
                        let (_, wk) = vk.weight_shape(wj).ok_or_else(|| anyhow!("vulkan weight {wj} vanished"))?;
                        if wk != k {
                            return Err(anyhow!("matmul {wj}: input dim {k} != weight in-features {wk}"));
                        }
                        names.push(wj);
                    }
                    let xs: Vec<f32> = in_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                    let ys = vk.matmul_weights(&names, &xs, m)?;
                    let mut lead = None;
                    for ((&j, name), y) in group.iter().zip(&names).zip(ys) {
                        let (n, _) = vk.weight_shape(name).ok_or_else(|| anyhow!("vulkan weight {name} vanished"))?;
                        let mut dims = in_t.dims().to_vec();
                        if let Some(last) = dims.last_mut() {
                            *last = n;
                        }
                        let t = Tensor::from_vec(y, dims, in_t.device())?;
                        if j == idx {
                            lead = Some(t);
                        } else {
                            vk_pending.insert(j, t);
                        }
                    }
                    lead.ok_or_else(|| anyhow!("vulkan matmul group lost its leader {weight}"))?
                } else if let Some(w) = self.group_q4.get(weight) {
                    w.forward(&in_t)?
                } else if let Some(qmatmul) = qmatmul_opt {
                    // On CUDA, candle-core's MMQ/MMVQ kernels quantize activations into
                    // Q8_1 blocks whose block sum `s` is stored as `f16` (max 65504).
                    // `q/k/v/o/gate/up/lm_head` receive unit-RMS normalized or attention
                    // inputs that never approach 65504; only `down_proj` (receiving
                    // un-normalized SwiGLU/GeGLU products) can spike past f16 range.
                    // Guarding `down_proj` alone avoids ~860 extra GPU kernels + H2D
                    // uploads per batched decode step while keeping Granite & peers safe.
                    if !self.device.is_cpu() && weight.contains("down_proj") {
                        let (scaled_in, scale) = llm_kernel::fused_step::row_guard(&in_t, 128.0)?;
                        crate::backends::moe::qmatmul_forward_any(qmatmul, &scaled_in)?.broadcast_mul(&scale)?
                    } else {
                        let in_t_f32 = if in_t.dtype() != DType::F32 { in_t.to_dtype(DType::F32)? } else { in_t.clone() };
                        // Weight may be host-resident (partial offload).
                        crate::backends::moe::qmatmul_forward_any(qmatmul, &in_t_f32)?
                    }
                } else {
                    // Align input dtype to F32 for the matmul itself, same invariant as
                    // the qmatmul branch above and for the same reason: f16 overflows at
                    // ~65504, and this project's own models (Qwen 2.5's residual stream
                    // reaches ~43k by layer 0) cross that ceiling within a few layers,
                    // producing NaN that poisons every subsequent layer. This branch
                    // handles every DENSE weight (plain HF safetensors, and AWQ/GPTQ/MLX
                    // dequantized weights, which are stored as plain dense tensors, not
                    // QMatMul) - confirmed missing this fix by reproducing garbage CUDA
                    // output on a real Qwen2-1.5B-Instruct checkpoint (head_dim=128,
                    // 28 layers) that generated correctly once forced to F32 here, and
                    // correctly on the CPU backend (which already used F32 throughout)
                    // the whole time.
                    // Matmul in the weight's own (native) dtype on accelerators.
                    let w_native = self.get_weight(weight, local_cache)?;
                    let mm_dt = if self.device.is_cpu() || !is_float_dtype(w_native.dtype()) {
                        DType::F32
                    } else {
                        w_native.dtype()
                    };
                    // F16 GEMM: pre-scale the input so neither it nor the
                    // product can exceed F16's 65504 (residual streams of real
                    // models reach ~4e4); rescaled after the GEMM.
                    let f16_scale = if mm_dt == DType::F16 {
                        let x32 = in_t.to_dtype(DType::F32)?;
                        Some(((x32.abs()?.max_all()? / 256.0)?.maximum(1.0f64)?).to_dtype(DType::F32)?)
                    } else {
                        None
                    };
                    let in_t_src = match &f16_scale {
                        Some(sc) => in_t.to_dtype(DType::F32)?.broadcast_div(sc)?,
                        None => in_t.clone(),
                    };
                    let in_t_aligned = if in_t_src.dtype() != mm_dt {
                        in_t_src.to_dtype(mm_dt)?
                    } else {
                        in_t_src
                    };

                    // Dense weights on this path are pre-transposed to
                    // [in_features, out_features] and cast to F32 once at load time
                    // (see `load_weights`'s "pre-transpose dense MatMul weights" pass) -
                    // rebuilding this via a full device-side transpose+copy on every
                    // decode step was a real, measured bottleneck (a from-scratch
                    // transpose+contiguous of every dense weight, every layer, every
                    // token). A runtime cache keyed by weight name was tried first and
                    // reverted: it doubled steady-state VRAM (original + transposed copy
                    // both resident) and OOM'd this 8GB card on a 1.5B model - doing it
                    // once at load, replacing the original entry instead of duplicating
                    // it, avoids that entirely.
                    let w_t_final = w_native.to_device(in_t.device())?;
                    let w_t_final = if w_t_final.dtype() != mm_dt {
                        w_t_final.to_dtype(mm_dt)?
                    } else {
                        w_t_final
                    };
                    // Skip the transpose only for weights the load-time pass actually
                    // pre-transposed (tracked explicitly in
                    // `pretransposed_matmul_weights`, NOT inferred from shape - a
                    // shape-based "does this still need transposing?" check was tried
                    // here instead and is WRONG for square weights, e.g.
                    // `q_proj`/`o_proj` where hidden_size == hidden_size: a transposed
                    // square matrix has the same `dim(1)` value as an untransposed one,
                    // so the check can't tell them apart and silently re-transposes
                    // - undoing the load-time fix - confirmed by reproducing exactly
                    // this failure, garbage output only for the square-projection
                    // layers, on real CUDA hardware). Anything not in the set (the rare
                    // tied-embedding-without-separate-lm_head-tensor edge case, skipped
                    // at load time because the same tensor doubles as the embedding
                    // table) falls back to transposing here, same as before this
                    // optimization existed.
                    let w_t_final = if self.pretransposed_matmul_weights.contains(weight) {
                        w_t_final
                    } else {
                        let last_dim = in_t_aligned.dim(in_t_aligned.rank() - 1)?;
                        if w_t_final.rank() == 2 && last_dim == w_t_final.dim(1)? {
                            // Zero-copy strided transposed view: cuBLAS/Metal/CPU GEMM
                            // reads it with a transpose flag — avoids copying a 272 MB+
                            // tied embedding table on every decode step.
                            w_t_final.t()?
                        } else {
                            w_t_final
                        }
                    };

                    let rank_in = in_t_aligned.rank();
                    let res = if rank_in == 3 {
                        let (b, m, k) = in_t_aligned.dims3()?;
                        let in_t_2d = in_t_aligned.reshape((b * m, k))?;
                        let res_2d = in_t_2d.matmul(&w_t_final)?;
                        let n = res_2d.dim(1)?;
                        res_2d.reshape((b, m, n))?
                    } else {
                        in_t_aligned.matmul(&w_t_final)?
                    };
                    match f16_scale {
                        Some(sc) => res.to_dtype(DType::F32)?.broadcast_mul(&sc)?.to_dtype(self.compute_dtype)?,
                        None => res,
                    }
                };

                let mut out = out;
                let mut bias_t = None;
                if let Some(bias_name) = bias {
                    let b_t = self.get_weight(bias_name, local_cache)?.to_device(out.device())?;
                    let b_t_aligned = if b_t.dtype() != out.dtype() {
                        b_t.to_dtype(out.dtype())?
                    } else {
                        b_t
                    };
                    out = llm_kernel::fused_step::add_bias(&out, &b_t_aligned)?;
                    bias_t = Some(b_t_aligned);
                }
                if !adapters.is_empty() {
                    out = self.adapter_linear(adapters, weight, &in_t, out, bias_t.as_ref(), batch.token_ids.len(), num_seqs)?;
                }

                ctx.insert(output.clone(), out);
            }
            other => return Err(anyhow!("exec_matmul: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
