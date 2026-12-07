//! Vulkan integration of the candle backend: resident weight upload at load
//! and batching of matmuls that share an input into one device submit.

use std::collections::HashMap;

use anyhow::Result;
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Tensor};

use super::CandleBackend;
use crate::graph::Operator;

impl CandleBackend {
    /// Cached lookup for RoPE's `inv_freq` table - see `inv_freq_cache`'s
    /// doc comment for why this is safe to cache (pure function of
    /// `(head_dim, rope_theta)`, both model-architecture constants).
    /// Ensure every non-shared layer's paged KV pool has capacity for at least
    /// `need_blocks` pages. Called BEFORE CUDA graph capture/replay so no pool
    /// reallocation can happen inside a captured graph. Returns the current pool
    /// generation counter.
    /// Vulkan: upload every MatMul weight once into a persistent device
    /// buffer - GGUF blocks verbatim where a WGSL decoder exists, F16
    /// otherwise (dense checkpoints, other quant formats). Weights that
    /// cannot be uploaded (shape, device limits) are listed and stay on the
    /// CPU path.
    pub(super) fn upload_vulkan_weights(&mut self) -> Result<()> {
        let Some(vk) = self.vulkan.clone() else { return Ok(()) };
        let Some(g) = self.graph.as_ref() else { return Ok(()) };
        let names: std::collections::BTreeSet<String> = g
            .ops
            .iter()
            .filter_map(|op| match op {
                Operator::MatMul { weight, .. } => Some(weight.clone()),
                _ => None,
            })
            .collect();
        let upload_f16 = |name: &str, t: &Tensor| -> Result<()> {
            let (n, k) = t.dims2()?;
            let halves: Vec<half::f16> = t.to_device(&Device::Cpu)?.to_dtype(DType::F16)?.flatten_all()?.to_vec1()?;
            let bytes: Vec<u8> = halves.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect();
            vk.upload_weight(name, llm_kernel::VkWeightFormat::F16, &bytes, n, k)
        };
        let (mut native, mut as_f16) = (0usize, 0usize);
        let mut failed: Vec<String> = Vec::new();
        let t0 = std::time::Instant::now();
        for name in &names {
            let qm = self.qmatmul_cache.lock().get(name).cloned();
            let res: Result<bool> = match qm {
                Some(QMatMul::QTensor(qt)) => {
                    let (n, k) = qt.shape().dims2()?;
                    match llm_kernel::VkWeightFormat::from_ggml(qt.dtype()).filter(|f| k % f.block().0 == 0) {
                        Some(fmt) => vk.upload_weight(name, fmt, &qt.data()?, n, k).map(|_| true),
                        None => upload_f16(name, &qt.dequantize(&Device::Cpu)?).map(|_| false),
                    }
                }
                Some(QMatMul::Tensor(t)) | Some(QMatMul::TensorF16(t)) => upload_f16(name, &t).map(|_| false),
                None => {
                    let mut lc = HashMap::new();
                    match self.get_weight(name, &mut lc) {
                        Ok(w) => {
                            let w = if self.pretransposed_matmul_weights.contains(name) { w.t()? } else { w };
                            upload_f16(name, &w).map(|_| false)
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            match res {
                Ok(true) => native += 1,
                Ok(false) => as_f16 += 1,
                Err(e) => failed.push(format!("{name} ({e})")),
            }
        }
        for fmt in vk.resident_formats() {
            vk.warm_pipelines(fmt);
        }
        // First dispatch on a fresh buffer pays the driver's residency cost
        // (measured ~14x a warm GEMV); take it here, not in the first prefill.
        for name in &names {
            if let Some((_, k)) = vk.weight_shape(name) {
                vk.matmul_weight(name, &vec![0f32; k], 1)?;
            }
        }
        println!(
            "  [vulkan] {} matmul weights resident on '{}' ({:.2} GiB, {native} in GGUF block format, {as_f16} as F16) in {:.1}s",
            native + as_f16,
            vk.info.name,
            vk.weight_bytes() as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
        if !failed.is_empty() {
            println!("  [vulkan] {} matmul weight(s) stay on the CPU: {}", failed.len(), failed.join(", "));
        }
        Ok(())
    }
}

/// Groups of resident-weight `MatMul`s that read the same input, for one
/// batched Vulkan submit: leader op index -> follower op indices. A follower
/// must come before anything rewrites the shared input, and logits
/// projections (whose input is sliced per sequence first) never join a group.
pub(super) fn vulkan_matmul_groups(ops: &[Operator], resident: impl Fn(&str) -> bool) -> HashMap<usize, Vec<usize>> {
    const WINDOW: usize = 16;
    let is_logits = |o: &str| o == "logits" || o == "raw_logits";
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut taken = vec![false; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        let Operator::MatMul { input, weight, output, .. } = op else { continue };
        if taken[i] || is_logits(output) || !resident(weight) {
            continue;
        }
        let mut followers = Vec::new();
        for (j, later) in ops.iter().enumerate().skip(i + 1).take(WINDOW) {
            if followers.len() + 1 >= llm_kernel::VK_MATMUL_MAX_BATCH {
                break;
            }
            if let Operator::MatMul { input: ij, weight: wj, output: oj, .. } = later {
                if ij == input && !taken[j] && !is_logits(oj) && resident(wj) {
                    followers.push(j);
                    taken[j] = true;
                }
            }
            if later.output_names().iter().any(|o| o == input) {
                break;
            }
        }
        if !followers.is_empty() {
            groups.insert(i, followers);
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_matmul_groups_share_input_until_rewritten() {
        let mm = |i: &str, w: &str, o: &str| Operator::MatMul { input: i.into(), weight: w.into(), bias: None, output: o.into() };
        let norm = |i: &str, o: &str| Operator::RMSNorm { input: i.into(), weight: "nw".into(), output: o.into(), eps: 1e-6 };
        let ops = vec![
            norm("x", "h"),
            mm("h", "q", "q_out"),
            mm("h", "k", "k_out"),
            mm("h", "cpu_only", "c_out"),
            mm("h", "v", "v_out"),
            norm("q_out", "h"), // rewrites `h`: later readers see a new tensor
            mm("h", "gate", "g_out"),
            mm("h", "up", "u_out"),
            mm("h", "lm", "logits"),
        ];
        let g = vulkan_matmul_groups(&ops, |w| w != "cpu_only");
        assert_eq!(g.get(&1), Some(&vec![2, 4]));
        assert_eq!(g.get(&6), Some(&vec![7]));
        assert_eq!(g.len(), 2, "{g:?}");
    }
}
