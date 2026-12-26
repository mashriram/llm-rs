//! Mixture-of-experts feed-forward.

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_moe(
        &self,
        _st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let RangeState { local_cache, .. } = rs;
        match op {
            Operator::MoE {
                input,
                router_weight,
                experts,
                packed_experts,
                shared_expert,
                shared_expert_gate,
                top_k,
                norm_topk_prob,
                act,
                output,
            } => {
                let in_t = ctx.get(input)?;
                // Shared/router projection: QMatMul may live on another
                // device than the activations (partial offload).
                let proj = |x: &Tensor, w_name: &str, lc: &mut HashMap<String, Tensor>| -> Result<Tensor> {
                    let qm_opt = if self.explicit_dequantize {
                        None
                    } else {
                        self.qmatmul_cache.lock().get(w_name).cloned()
                    };
                    let (b, m, k) = x.dims3()?;
                    let y = if let Some(qm) = qm_opt {
                        let x_f32 = x.to_dtype(DType::F32)?.reshape((b * m, k))?;
                        crate::backends::moe::qmatmul_forward_any(&qm, &x_f32)?
                    } else {
                        let w = self.get_weight(w_name, lc)?.to_device(x.device())?;
                        let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x.clone() };
                        let w_t = if self.pretransposed_matmul_weights.contains(w_name) { w } else { w.t()? };
                        x_al.reshape((b * m, k))?.matmul(&w_t)?
                    };
                    let n = y.dim(1)?;
                    Ok(y.reshape((b, m, n))?)
                };
                let out = if let Some(packed) = packed_experts {
                    use crate::backends::moe::ExpertMats;
                    let mat = |n: &str| -> Option<ExpertMats<'_>> {
                        if let Some(v) = self.moe_split_experts.get(n) {
                            return Some(ExpertMats::Split(v.as_slice()));
                        }
                        self.quantized_weights
                            .get(n)
                            .filter(|qt| crate::backends::moe::qtensor_supports_fused_cuda_moe(qt))
                            .map(ExpertMats::Stacked)
                    };
                    let mats = match (mat(&packed.gate_exps), mat(&packed.up_exps), mat(&packed.down_exps)) {
                        (Some(g), Some(u), Some(d)) => Some((g, u, d)),
                        _ => None,
                    };
                    crate::backends::moe::run_packed_moe(
                        &in_t,
                        router_weight,
                        packed,
                        shared_expert.as_ref(),
                        *top_k,
                        *norm_topk_prob,
                        *act,
                        local_cache,
                        mats,
                        self.moe_opts,
                        proj,
                        |w_name, lc| self.get_weight(w_name, lc),
                    )?
                } else {
                    crate::backends::moe::run_moe(
                        &in_t,
                        router_weight,
                        experts,
                        shared_expert.as_ref(),
                        shared_expert_gate.as_deref(),
                        *top_k,
                        *norm_topk_prob,
                        *act,
                        |x, w_name| proj(x, w_name, local_cache),
                    )?
                };
                ctx.insert(output.clone(), out);
            }
            other => return Err(anyhow!("exec_moe: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
