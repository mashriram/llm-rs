//! State-space / linear-attention layers (Gated DeltaNet, Mamba2).

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_ssm(
        &self,
        st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { batch, decode_seq_slots, .. } = *st;
        let RangeState { local_cache, .. } = rs;
        match op {
            Operator::GatedDeltaNet {
                input,
                qkv_weight,
                gate_weight,
                conv1d_weight,
                ssm_a,
                dt_bias,
                alpha_weight,
                beta_weight,
                norm_weight,
                out_weight,
                layer_idx,
                eps,
                output,
            } => {
                let in_t = ctx.get(input)?;
                let out = crate::backends::deltanet::run_gated_deltanet(
                    crate::backends::deltanet::DeltaNetParams {
                        in_t: &in_t,
                        qkv_weight,
                        gate_weight,
                        conv1d_weight,
                        ssm_a,
                        dt_bias: dt_bias.as_deref(),
                        alpha_weight,
                        beta_weight,
                        norm_weight,
                        out_weight,
                        layer_idx: *layer_idx,
                        eps: *eps,
                        // llama.cpp's GGUF converter reorders linear-attention
                        // value heads into tiled order; HF keeps them grouped.
                        k_heads_tiled: self.weights_from_gguf,
                        seq_ids: &batch.seq_ids,
                        cu_seqlens: &batch.cu_seqlens,
                        decode_seq_slots,
                    },
                    &self.ssm_pool,
                    local_cache,
                    |x, w_name, lc| {
                        let qm_opt = if self.explicit_dequantize {
                            None
                        } else {
                            self.qmatmul_cache.lock().get(w_name).cloned()
                        };
                        if let Some(qm) = qm_opt {
                            let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x.clone() };
                            let (b, m, k) = x_f32.dims3()?;
                            let y = crate::backends::moe::qmatmul_forward_any(&qm, &x_f32.reshape((b * m, k))?)?;
                            let n = y.dim(1)?;
                            Ok(y.reshape((b, m, n))?)
                        } else {
                            let w = self.get_weight(w_name, lc)?.to_device(x.device())?;
                            let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x.clone() };
                            let w_t = if self.pretransposed_matmul_weights.contains(w_name) { w } else { w.t()? };
                            let (b, m, k) = x_al.dims3()?;
                            let y = x_al.reshape((b * m, k))?.matmul(&w_t)?;
                            let n = y.dim(1)?;
                            Ok(y.reshape((b, m, n))?)
                        }
                    },
                    |w_name, lc| self.get_weight(w_name, lc),
                )?;
                ctx.insert(output.clone(), out);
            }
            Operator::CausalConv1d { input, weight, bias, silu, state_id, output } => {
                let x = ctx.get(input)?; // [1, T, C]
                let dev = x.device().clone();
                let (_, t, c) = x.dims3()?;
                let mut resolve = |a: &llm_kernel::aten::AtenArg| -> Result<Tensor> {
                    match a {
                        llm_kernel::aten::AtenArg::Act(n) => ctx.get(n),
                        llm_kernel::aten::AtenArg::Weight(n) => Ok(self.get_weight(n, local_cache)?.to_device(&dev)?),
                        other => Err(anyhow!("causal_conv1d: unsupported tensor argument {other:?}")),
                    }
                };
                let w = resolve(weight)?;
                let w = if w.rank() == 3 { w.squeeze(1)? } else { w }; // [C, K]
                let w_kc = w.to_dtype(DType::F32)?.t()?.contiguous()?; // [K, C]
                let b = bias.as_ref().map(&mut resolve).transpose()?;
                let k = w_kc.dim(0)?;
                let key = SSM_PRIMITIVE_STATE_BASE + *state_id;
                // Slots before pools: assigning can grow (replace) the pools.
                let host_slots;
                let seqs = match decode_seq_slots {
                    Some(slots) => llm_kernel::ssm_conv::Seqs::Decode { slots },
                    None => {
                        host_slots = self.ssm_pool.lock().assign_slots(&batch.seq_ids)?;
                        llm_kernel::ssm_conv::Seqs::Packed { slots: &host_slots, cu_seqlens: &batch.cu_seqlens }
                    }
                };
                let pool = if k > 1 { Some(self.ssm_pool.lock().get_or_init_conv_pool(key, k - 1, c, &dev)?) } else { None };
                let y = llm_kernel::ssm_conv::causal_conv1d(&x.reshape((t, c))?, &w_kc, b.as_ref(), pool.as_ref(), seqs, *silu)?;
                ctx.insert(output.clone(), y.reshape((1, t, c))?);
            }
            Operator::GatedDeltaRule { q, k, v, g, beta, l2norm, state_id, output } => {
                let q = ctx.get(q)?.squeeze(0)?; // [T, Hk, D]
                let k = ctx.get(k)?.squeeze(0)?;
                let v = ctx.get(v)?.squeeze(0)?; // [T, Hv, D]
                let decay = ctx.get(g)?.squeeze(0)?.to_dtype(DType::F32)?.exp()?; // [T, Hv]
                let beta = ctx.get(beta)?.squeeze(0)?;
                let dev = q.device().clone();
                let (_, hv, d) = v.dims3()?;
                let key = SSM_PRIMITIVE_STATE_BASE + *state_id;
                let host_slots;
                let seqs = match decode_seq_slots {
                    Some(slots) => llm_kernel::ssm_conv::Seqs::Decode { slots },
                    None => {
                        host_slots = self.ssm_pool.lock().assign_slots(&batch.seq_ids)?;
                        llm_kernel::ssm_conv::Seqs::Packed { slots: &host_slots, cu_seqlens: &batch.cu_seqlens }
                    }
                };
                let pool = self.ssm_pool.lock().get_or_init_rec_pool(key, hv, d, d, &dev)?;
                // HF checkpoints group value heads per key head (repeat_interleave).
                let y = crate::backends::deltanet::delta_rule(&pool, seqs, &q, &k, &v, &decay, &beta, *l2norm, false)?;
                ctx.insert(output.clone(), y.unsqueeze(0)?);
            }
            Operator::Mamba2 {
                input,
                ssm_in_weight,
                conv1d_weight,
                conv1d_bias,
                ssm_a,
                ssm_d,
                dt_bias,
                norm_weight,
                out_weight,
                layer_idx,
                eps,
                output,
            } => {
                let in_t = ctx.get(input)?;
                let out = crate::backends::mamba2::run_mamba2(
                    crate::backends::mamba2::Mamba2Params {
                        in_t: &in_t,
                        ssm_in_weight,
                        conv1d_weight,
                        conv1d_bias: conv1d_bias.as_deref(),
                        ssm_a,
                        ssm_d,
                        dt_bias: dt_bias.as_deref(),
                        norm_weight,
                        out_weight,
                        layer_idx: *layer_idx,
                        eps: *eps,
                        seq_ids: &batch.seq_ids,
                        cu_seqlens: &batch.cu_seqlens,
                        decode_seq_slots,
                    },
                    &self.ssm_pool,
                    local_cache,
                    |x, w_name, lc| {
                        let qm_opt = if self.explicit_dequantize {
                            None
                        } else {
                            self.qmatmul_cache.lock().get(w_name).cloned()
                        };
                        if let Some(qm) = qm_opt {
                            let x_f32 = if x.dtype() != DType::F32 { x.to_dtype(DType::F32)? } else { x.clone() };
                            let (b, m, k) = x_f32.dims3()?;
                            let y = crate::backends::moe::qmatmul_forward_any(&qm, &x_f32.reshape((b * m, k))?)?;
                            let n = y.dim(1)?;
                            Ok(y.reshape((b, m, n))?)
                        } else {
                            let w = self.get_weight(w_name, lc)?.to_device(x.device())?;
                            let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x.clone() };
                            let w_t = if self.pretransposed_matmul_weights.contains(w_name) { w } else { w.t()? };
                            let (b, m, k) = x_al.dims3()?;
                            let y = x_al.reshape((b * m, k))?.matmul(&w_t)?;
                            let n = y.dim(1)?;
                            Ok(y.reshape((b, m, n))?)
                        }
                    },
                    |w_name, lc| self.get_weight(w_name, lc),
                )?;
                ctx.insert(output.clone(), out);
            }
            other => return Err(anyhow!("exec_ssm: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
