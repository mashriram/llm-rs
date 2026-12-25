//! RMSNorm and fused residual-add + RMSNorm.

use super::super::*;
use super::step::{RangeState, Step};

impl CandleBackend {
    pub(super) fn exec_norm(
        &self,
        st: &Step<'_>,
        rs: &mut RangeState<'_>,
        ctx: &mut ExecContext,
        _idx: usize,
        op: &Operator,
    ) -> Result<()> {
        let Step { is_gemma_hf, .. } = *st;
        let RangeState { local_cache, .. } = rs;
        match op {
            Operator::RMSNorm { input, weight, output, eps } => {
                let in_t = ctx.get(input)?;
                // No dtype pre-alignment here: RmsNorm::forward always upcasts both
                // x and weight to F32 internally for the actual computation, so
                // pre-casting the weight to in_t's dtype here (e.g. F16 on CUDA) just
                // to have it immediately upcast back to F32 inside forward() was two
                // wasted full-vector GPU casts per call, every layer, every token -
                // confirmed via LLM_PROFILE_STEP=1 showing `norm` disproportionately
                // dominating CUDA decode time (~37%, more than matmul).
                // Norm weights prepared once per (weight, activation dtype):
                // dtype-matched for the fused kernel and with the Gemma-style
                // `1 + w` already applied, instead of a cast (+ affine) launch
                // on every call.
                let key = (weight.clone(), in_t.dtype(), is_gemma_hf);
                let cached = self.norm_w_cache.lock().get(&key).cloned();
                let w_t = match cached {
                    Some(w) => w,
                    None => {
                        let w = self.get_weight(weight, local_cache)?.to_device(in_t.device())?;
                        let w = if is_gemma_hf { w.affine(1.0, 1.0)? } else { w };
                        let w = w.to_dtype(in_t.dtype())?;
                        self.norm_w_cache.lock().insert(key, w.clone());
                        w
                    }
                };
                // Vulkan keeps norms on the host: a per-op device round
                // trip (~80 us) costs far more than a row norm on the CPU.
                let out = RmsNorm::new(w_t, *eps as f64, false).forward(&in_t)?;
                ctx.insert(output.clone(), out);
            }
            Operator::AddRmsNorm { lhs, rhs, weight, eps, sum_output, output } => {
                let x = ctx.get(lhs)?;
                let y = ctx.get(rhs)?;
                // Same promotion as the Add arm: F32 if either side is F32.
                let sum_dt = if x.dtype() == DType::F32 || y.dtype() == DType::F32 { DType::F32 } else { x.dtype() };
                // Same prepared weight as the RMSNorm arm (dtype-matched,
                // Gemma-style `1 + w` already applied).
                let key = (weight.clone(), sum_dt, is_gemma_hf);
                let cached = self.norm_w_cache.lock().get(&key).cloned();
                let w_t = match cached {
                    Some(w) => w,
                    None => {
                        let w = self.get_weight(weight, local_cache)?.to_device(x.device())?;
                        let w = if is_gemma_hf { w.affine(1.0, 1.0)? } else { w };
                        let w = w.to_dtype(sum_dt)?;
                        self.norm_w_cache.lock().insert(key, w.clone());
                        w
                    }
                };
                let last = *x.dims().last().ok_or_else(|| anyhow!("AddRmsNorm: scalar input"))?;
                let (sum, normed) = if w_t.elem_count() == last {
                    llm_kernel::fused_elementwise::add_rms_norm(&x, &y, &w_t, *eps)?
                } else {
                    // Per-head (QK-norm style) weights: the existing norm path.
                    let x = if x.dtype() == sum_dt { x } else { x.to_dtype(sum_dt)? };
                    let y = if y.dtype() == sum_dt { y } else { y.to_dtype(sum_dt)? };
                    let sum = x.broadcast_add(&y)?;
                    let normed = RmsNorm::new(w_t, *eps as f64, false).forward(&sum)?;
                    (sum, normed)
                };
                ctx.insert(sum_output.clone(), sum);
                ctx.insert(output.clone(), normed);
            }
            other => return Err(anyhow!("exec_norm: operator routed to the wrong family: {other:?}")),
        }
        Ok(())
    }
}
