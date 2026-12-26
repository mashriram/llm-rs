//! Activations, residual adds, scaling and softcapping.

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_elementwise(
        &self,
        _st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let RangeState { local_cache, .. } = rs;
        match op {
            Operator::Activation { input, output, act } => {
                let in_t = ctx.get(input)?;
                let out = match act {
                    HiddenAct::SiLU => candle_nn::ops::silu(&in_t)?,
                    HiddenAct::GeLU => in_t.gelu()?,
                    HiddenAct::GeLUExact => in_t.gelu_erf()?,
                    HiddenAct::ReLU2 => in_t.relu()?.sqr()?,
                };
                ctx.insert(output.clone(), out);
            }
            Operator::Mul { lhs, rhs, output } => {
                let lhs_t = ctx.get(lhs)?;
                let rhs_t = ctx.get(rhs)?;
                // Promote to F32 when either side is F32 so F16 never overflows.
                let (lhs_t, rhs_t) = if lhs_t.dtype() != rhs_t.dtype() {
                    if lhs_t.dtype() == DType::F32 || rhs_t.dtype() == DType::F32 {
                        (
                            if lhs_t.dtype() == DType::F32 { lhs_t } else { lhs_t.to_dtype(DType::F32)? },
                            if rhs_t.dtype() == DType::F32 { rhs_t } else { rhs_t.to_dtype(DType::F32)? },
                        )
                    } else {
                        let d = lhs_t.dtype();
                        (lhs_t, rhs_t.to_dtype(d)?)
                    }
                } else {
                    (lhs_t, rhs_t)
                };
                ctx.insert(output.clone(), lhs_t.broadcast_mul(&rhs_t)?);
            }
            Operator::Add { lhs, rhs, output } => {
                let lhs_t = ctx.get(lhs)?;
                let rhs_t = ctx.get(rhs)?;
                // Always promote residual stream additions to F32 when either side
                // is F32 — downcasting F32 MatMul outputs to F16 caused F16 overflow
                // (NaN logits) on deep/scaled models like Granite (embedding_scale=12).
                let (lhs_t, rhs_t) = if lhs_t.dtype() != rhs_t.dtype() {
                    if lhs_t.dtype() == DType::F32 || rhs_t.dtype() == DType::F32 {
                        (
                            if lhs_t.dtype() == DType::F32 { lhs_t } else { lhs_t.to_dtype(DType::F32)? },
                            if rhs_t.dtype() == DType::F32 { rhs_t } else { rhs_t.to_dtype(DType::F32)? },
                        )
                    } else {
                        let d = lhs_t.dtype();
                        (lhs_t, rhs_t.to_dtype(d)?)
                    }
                } else {
                    (lhs_t, rhs_t)
                };
                ctx.insert(output.clone(), lhs_t.broadcast_add(&rhs_t)?);
            }
            Operator::GatedActivation { gate, up, act, output } => {
                let g = ctx.get(gate)?;
                let u = ctx.get(up)?;
                let a = match act {
                    // Not fused (`graph/fuse.rs`): there is no kernel for it.
                    HiddenAct::GeLUExact => {
                        ctx.insert(output.clone(), (g.gelu_erf()? * u)?);
                        return Ok(());
                    }
                    HiddenAct::SiLU => llm_kernel::fused_elementwise::GateAct::Silu,
                    HiddenAct::GeLU => llm_kernel::fused_elementwise::GateAct::GeluTanh,
                    HiddenAct::ReLU2 => llm_kernel::fused_elementwise::GateAct::Relu2,
                };
                ctx.insert(output.clone(), llm_kernel::fused_elementwise::gated_act(&g, &u, a)?);
            }
            Operator::Softcap { input, output, cap } => {
                let in_t = ctx.get(input)?;
                let scaled = (in_t / *cap as f64)?;
                let tanhed = scaled.tanh()?;
                let out = (tanhed * *cap as f64)?;
                ctx.insert(output.clone(), out);
            }
            Operator::Scale { input, scale, output } => {
                let in_t = ctx.get(input)?;
                let out = (in_t * (*scale as f64))?;
                ctx.insert(output.clone(), out);
            }
            Operator::TensorScale { input, scale_tensor, output } => {
                let in_t = ctx.get(input)?;
                let scale_raw = self.get_weight(scale_tensor, local_cache)?.to_device(in_t.device())?;
                // Align dtype: weight dequant returns F32 but activations may be F16
                let scale = if scale_raw.dtype() != in_t.dtype() {
                    scale_raw.to_dtype(in_t.dtype())?
                } else {
                    scale_raw
                };
                let out = in_t.broadcast_mul(&scale)?;
                ctx.insert(output.clone(), out);
            }
            other => return Err(anyhow!("exec_elementwise: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
