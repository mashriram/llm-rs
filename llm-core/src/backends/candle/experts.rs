//! Mixture-of-experts weight layout and execution options.

use super::*;

/// MoE execution thresholds: grouped (permute + per-expert GEMM) from
/// `LLM_MOE_GROUPED_MIN_TOKENS` tokens (default 16, always above the largest
/// CUDA-graph-captured decode batch so captured steps keep the sync-free
/// fused path). Experts in host RAM run on the CPU or are uploaded, by the
/// times measured at load; `LLM_MOE_UPLOAD_MIN_ROWS=n` uploads from `n`
/// tokens per step instead.
fn moe_exec_opts() -> crate::backends::moe::MoeExecOpts {
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    crate::backends::moe::MoeExecOpts {
        grouped_min_tokens: env("LLM_MOE_GROUPED_MIN_TOKENS").unwrap_or(16).max(crate::backends::cuda_graph::max_capture_batch() + 1),
        host: crate::backends::moe::HostPolicy::Tokens(env("LLM_MOE_UPLOAD_MIN_ROWS").unwrap_or(1).max(1)),
    }
}

impl CandleBackend {
    /// Decide, per MoE layer, how its stacked experts execute: a layer whose
    /// three `[E, out, in]` tensors all sit on CUDA in a fused-kernel format
    /// keeps them stacked; any other layer (host-resident after placement,
    /// Metal, other formats) is split once into per-expert matrices so the
    /// forward pass never re-slices or re-copies expert bytes.
    pub(super) fn prepare_moe_experts(&mut self) -> Result<()> {
        self.moe_split_experts.clear();
        self.moe_opts = moe_exec_opts();
        let Some(g) = self.graph.as_ref() else { return Ok(()) };
        let triples: Vec<([String; 3], HiddenAct)> = g
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::MoE { packed_experts: Some(p), act, .. } => {
                    Some(([p.gate_exps.clone(), p.up_exps.clone(), p.down_exps.clone()], *act))
                }
                _ => None,
            })
            .collect();
        let (mut stacked, mut split_dev, mut split_host) = (0usize, 0usize, 0usize);
        let mut timed = false;
        for (names, act) in triples {
            let fused = names.iter().all(|n| {
                self.quantized_weights
                    .get(n)
                    .is_some_and(crate::backends::moe::qtensor_supports_fused_cuda_moe)
            });
            if fused {
                stacked += 1;
                continue;
            }
            let mut any = false;
            for n in &names {
                if let Some(qt) = self.quantized_weights.remove(n) {
                    let parts = crate::backends::moe::split_stacked_experts(&qt)
                        .with_context(|| format!("splitting MoE experts {n}"))?;
                    any = true;
                    if qt.device().is_cpu() { split_host += 1 } else { split_dev += 1 }
                    self.moe_split_experts.insert(n.clone(), parts);
                }
            }
            if !any {
                // Dense (unquantized) stacked experts: executed via get_weight.
                continue;
            }
            let parts = |n: &String| self.moe_split_experts.get(n).map(|v| v.as_slice());
            if let (false, true, Some(g), Some(u), Some(d)) =
                (timed, std::env::var_os("LLM_MOE_UPLOAD_MIN_ROWS").is_none(), parts(&names[0]), parts(&names[1]), parts(&names[2]))
            {
                if let Some(policy) = crate::backends::moe::measure_host_policy([g, u, d], &self.device, act)? {
                    timed = true;
                    tracing::info!("experts in host RAM: {policy:?}");
                    self.moe_opts.host = policy;
                }
            }
        }
        if stacked + split_dev + split_host > 0 {
            println!(
                "  [moe] {stacked} layer(s) stacked on device (fused decode + grouped prefill), \
                 {split_dev} expert tensor(s) split on device, {split_host} split in host RAM"
            );
        }
        Ok(())
    }
}
