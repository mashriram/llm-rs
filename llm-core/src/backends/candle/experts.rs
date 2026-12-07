//! Mixture-of-experts weight layout and execution options.

use super::*;

/// MoE execution thresholds: grouped (permute + per-expert GEMM) from
/// `LLM_MOE_GROUPED_MIN_TOKENS` tokens (default 16, always above the largest
/// CUDA-graph-captured decode batch so captured steps keep the sync-free
/// fused path); host experts upload for segments of `LLM_MOE_UPLOAD_MIN_ROWS`
/// rows or more (default 1: measured on Qwen1.5-MoE Q4_K_S, RTX 2000 Ada,
/// uploading every used host expert gave 29 vs 16 tok/s decode and 64 vs 9
/// tok/s prefill over CPU execution - candle's CPU Q5_0/Q5_1 kernels are scalar).
pub(super) fn moe_exec_opts() -> crate::backends::moe::MoeExecOpts {
    static V: std::sync::OnceLock<crate::backends::moe::MoeExecOpts> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let graph_max = crate::backends::cuda_graph::max_capture_batch();
        crate::backends::moe::MoeExecOpts {
            grouped_min_tokens: env("LLM_MOE_GROUPED_MIN_TOKENS", 16).max(graph_max + 1),
            upload_min_rows: env("LLM_MOE_UPLOAD_MIN_ROWS", 1).max(1),
        }
    })
}

impl CandleBackend {
    /// Decide, per MoE layer, how its stacked experts execute: a layer whose
    /// three `[E, out, in]` tensors all sit on CUDA in a fused-kernel format
    /// keeps them stacked; any other layer (host-resident after placement,
    /// Metal, other formats) is split once into per-expert matrices so the
    /// forward pass never re-slices or re-copies expert bytes.
    pub(super) fn prepare_moe_experts(&mut self) -> Result<()> {
        self.moe_split_experts.clear();
        let Some(g) = self.graph.as_ref() else { return Ok(()) };
        let triples: Vec<[String; 3]> = g
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::MoE { packed_experts: Some(p), .. } => {
                    Some([p.gate_exps.clone(), p.up_exps.clone(), p.down_exps.clone()])
                }
                _ => None,
            })
            .collect();
        let (mut stacked, mut split_dev, mut split_host) = (0usize, 0usize, 0usize);
        for names in triples {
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
            for n in names {
                if let Some(qt) = self.quantized_weights.remove(&n) {
                    let parts = crate::backends::moe::split_stacked_experts(&qt)
                        .with_context(|| format!("splitting MoE experts {n}"))?;
                    any = true;
                    if qt.device().is_cpu() { split_host += 1 } else { split_dev += 1 }
                    self.moe_split_experts.insert(n, parts);
                }
            }
            if !any {
                // Dense (unquantized) stacked experts: executed via get_weight.
                continue;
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
