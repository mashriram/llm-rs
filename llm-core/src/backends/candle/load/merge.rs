//! Merging of dense matmuls that read the same input (q/k/v of any
//! attention block, native or ATen-IR) into one GEMM.

use super::super::*;
use llm_kernel::fused_step;

/// One GEMM standing in for several `MatMul` ops.
pub(in crate::backends::candle) struct MergedMatmul {
    /// `[sum(out), in]`; every member weight is a view of its rows.
    pub weight: Tensor,
    /// `[sum(out)]`, zero where a member has no bias.
    pub bias: Option<Tensor>,
    /// Output features per member, leader first (same order as `ops`).
    pub sizes: Vec<usize>,
    /// Graph op index of each member, leader first.
    pub ops: Vec<usize>,
}

/// A GEMM whose weight is at least this large is limited by memory bandwidth
/// on its own; merging it would save nothing and add a split.
const BANDWIDTH_BOUND_BYTES: usize = 4 << 20;

impl CandleBackend {
    /// Stacks the weights of sibling matmuls along their output dimension.
    /// The members' own entries become views of the stacked weight, so lookup
    /// by name (adapters, diagnostics) keeps working and no memory is added.
    pub(super) fn merge_sibling_matmuls(&mut self) -> Result<()> {
        self.merged_matmuls.clear();
        if std::env::var("LLM_MERGE_MATMULS").as_deref() == Ok("0") || !fused_step::has_kernels(&self.device) {
            return Ok(());
        }
        let Some(graph) = self.graph.as_ref() else { return Ok(()) };
        // A weight used by several ops cannot become a view of one merge.
        let mut uses: HashMap<String, usize> = HashMap::new();
        for op in &graph.ops {
            match op {
                Operator::MatMul { weight, .. } | Operator::Embed { weight, .. } => *uses.entry(weight.clone()).or_insert(0) += 1,
                _ => {}
            }
        }
        let mut dq = self.deq_cache.lock();
        let dense = |dq: &HashMap<String, Tensor>, n: &str| self.weights.get(n).or_else(|| dq.get(n)).cloned();
        let eligible = |n: &str| {
            uses.get(n) == Some(&1)
                && dense(&dq, n).is_some_and(|w| {
                    w.rank() == 2
                        && w.dtype() == DType::BF16
                        && w.device().same_device(&self.device)
                        && w.elem_count() * w.dtype().size_in_bytes() < BANDWIDTH_BOUND_BYTES
                })
        };
        let mut merged = HashMap::new();
        let mut views: Vec<(String, Tensor)> = Vec::new();
        for (leader, followers) in matmul_groups(&graph.ops, eligible) {
            let ops: Vec<usize> = std::iter::once(leader).chain(followers).take(fused_step::MAX_SPLIT).collect();
            let (mut names, mut parts, mut biases) = (Vec::new(), Vec::new(), Vec::new());
            for &i in &ops {
                let Operator::MatMul { weight, bias, .. } = &graph.ops[i] else { continue };
                let Some(w) = dense(&dq, weight) else { continue };
                names.push(weight.clone());
                // `[out, in]`
                parts.push(if self.pretransposed_matmul_weights.contains(weight) { w.t()?.contiguous()? } else { w });
                biases.push(bias.as_deref().and_then(|b| dense(&dq, b)));
                if bias.is_some() && biases.last().is_some_and(Option::is_none) {
                    parts.clear(); // bias lives elsewhere: leave the group alone
                    break;
                }
            }
            if parts.len() != ops.len() || parts.iter().any(|p| p.dims()[1] != parts[0].dims()[1]) {
                continue;
            }
            let sizes: Vec<usize> = parts.iter().map(|p| p.dims()[0]).collect();
            if biases.iter().flatten().zip(&sizes).any(|(b, _)| b.rank() != 1) {
                continue;
            }
            let weight = Tensor::cat(&parts, 0)?;
            let bias = if biases.iter().any(Option::is_some) {
                let b = biases
                    .iter()
                    .zip(&sizes)
                    .map(|(b, &n)| match b {
                        Some(b) => Ok(b.to_device(&self.device)?.to_dtype(DType::BF16)?),
                        None => Ok(Tensor::zeros(n, DType::BF16, &self.device)?),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(Tensor::cat(&b, 0)?)
            } else {
                None
            };
            let mut at = 0;
            for (name, &n) in names.into_iter().zip(&sizes) {
                views.push((name, weight.narrow(0, at, n)?));
                at += n;
            }
            merged.insert(leader, MergedMatmul { weight, bias, sizes, ops });
        }
        for (name, view) in views {
            // Views are `[out, in]`, the layout of an untransposed weight.
            self.pretransposed_matmul_weights.remove(&name);
            if let Some(w) = self.weights.get_mut(&name) {
                *w = view;
            } else {
                dq.insert(name, view);
            }
        }
        drop(dq);
        if !merged.is_empty() {
            println!("  [matmul] {} groups of sibling projections merged into one GEMM each", merged.len());
        }
        self.merged_matmuls = merged;
        Ok(())
    }
}
