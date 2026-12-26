//! Execution plan decided once after weights are placed: Vulkan weight
//! residency and CUDA-graph capture eligibility (whole graph or segments),
//! from op structure and weight placement only.

use super::super::*;

impl CandleBackend {
    /// Uploads Vulkan weights and decides CUDA-graph capture for the graph.
    pub(super) fn plan_execution(&mut self) -> Result<()> {
        // Debug aid: LLM_DUMP_GRAPH=1 prints the final (fused) op list.
        if std::env::var_os("LLM_DUMP_GRAPH").is_some() {
            if let Some(g) = &self.graph {
                for (i, op) in g.ops.iter().enumerate() {
                    eprintln!("[graph] {i:5} {op:?}");
                }
            }
        }
        // Asked before the upload, which takes the longest, and after it, when
        // the device may have had no room.
        let shares_memory = self.vk_choice == VkChoice::Auto && self.vulkan.as_ref().is_some_and(|vk| vk.info.integrated);
        let not_whole = |why: String| super::SlowOnVulkan(format!("the GPU cannot run all of it yet ({why})"));
        if shares_memory {
            self.vulkan_can_run_whole_steps().map_err(|e| not_whole(format!("{e:#}")))?;
        }
        self.upload_vulkan_weights()?;
        let refused = self.plan_vulkan_resident()?;
        if shares_memory {
            if let Some(why) = refused {
                return Err(not_whole(why).into());
            }
        }

        // Model-agnostic CUDA graph eligibility: decided AFTER weight loading/dequant
        // purely from op structure and weight device placement (zero model-name checks).
        let (main_embed_on_gpu, ple_on_gpu) = if let Some(ref g) = self.graph {
            // Every lookup table must be device-resident (a host-resident
            // one, e.g. a large per-layer table kept in RAM, does a host copy).
            let emb_names: Vec<&str> = g.ops.iter().filter_map(|op| match op {
                Operator::Embed { weight, .. } => Some(weight.as_str()),
                _ => None,
            }).collect();
            let ple_name = g.ops.iter().find_map(|op| match op {
                Operator::PleInput { per_layer_token_embd, .. } => Some(per_layer_token_embd.as_str()),
                _ => None,
            });
            let main_ok = !emb_names.is_empty()
                && !self.device.is_cpu()
                && emb_names.iter().all(|n| self.weight_on_device(n));
            let ple_ok = match ple_name {
                Some(n) => !self.device.is_cpu() && self.weight_on_device(n),
                None => true,
            };
            (main_ok, ple_ok)
        } else {
            (false, false)
        };
        let op_ok = self.graph.as_ref().map(|g| self.op_capture_residency(g)).unwrap_or_default();
        self.has_ssm_ops = self
            .graph
            .as_ref()
            .is_some_and(crate::backends::cuda_graph::graph_has_ssm_ops);
        // Prefix caching: every KV path (block store, paged pools, Vulkan
        // device pool) is addressed by block id, so a sequence can start on
        // another's full blocks - unless some per-sequence state lives
        // outside the blocks: recurrent layers, or an attention op that kept
        // no KV at all (unfused ATen SDPA).
        self.prefix_reuse = self.graph.as_ref().is_some_and(|g| {
            g.ops.iter().any(|op| matches!(op, Operator::PagedAttention { .. }))
                && !self.has_ssm_ops
                && !g.ops.iter().any(|op| matches!(op, Operator::Aten { target, .. } if target.contains("scaled_dot_product")))
        });
        // Graphs holding recurrent-state (SSM / DeltaNet) ops: measured on
        // Qwen3.5-4B (RTX 2000 Ada 8 GB) that capture gains ~5% at 1-2
        // sequences but the captured graphs' memory is not reclaimed under
        // sustained mixed load (OOM at 32+), while eager decode is clean at
        // 64. Decided by op type, not model; LLM_CUDA_GRAPH=1 forces capture.
        let ssm_graphs_ok = !self.has_ssm_ops || std::env::var("LLM_CUDA_GRAPH").as_deref() == Ok("1");
        if !ssm_graphs_ok && crate::backends::cuda_graph::is_enabled() {
            println!("  [cuda-graph] disabled for recurrent-state graphs (eager decode; LLM_CUDA_GRAPH=1 to force)");
        }
        self.cuda_graph_eligible = crate::backends::cuda_graph::is_enabled()
            && ssm_graphs_ok
            && self.use_paged_kv
            && self.graph.as_ref().is_some_and(|g| {
                crate::backends::cuda_graph::graph_ops_capture_safe(g, main_embed_on_gpu, ple_on_gpu, &op_ok)
            });
        self.cuda_graph_segments.clear();
        if self.cuda_graph_eligible {
            println!("  [cuda-graph] decode graph capture enabled (auto per batch/context bucket)");
        } else if crate::backends::cuda_graph::is_enabled() && ssm_graphs_ok && self.use_paged_kv {
            if let Some(ref g) = self.graph {
                let segs = crate::backends::cuda_graph::partition_graph_segments(
                    g,
                    main_embed_on_gpu,
                    ple_on_gpu,
                    &op_ok,
                );
                let captured_segs = segs
                    .iter()
                    .filter(|s| matches!(s, crate::backends::cuda_graph::ExecSegment::CaptureSafe { .. }))
                    .count();
                let captured_ops: usize = segs
                    .iter()
                    .map(|s| match s {
                        crate::backends::cuda_graph::ExecSegment::CaptureSafe { start_op, end_op, .. } => {
                            end_op - start_op
                        }
                        crate::backends::cuda_graph::ExecSegment::Eager { .. } => 0,
                    })
                    .sum();
                if captured_segs > 0 {
                    println!(
                        "  [cuda-graph] piecewise decode capture enabled ({captured_segs} graph segment(s), {captured_ops}/{} ops)",
                        g.ops.len()
                    );
                    self.cuda_graph_segments = segs;
                }
            }
        }

        Ok(())
    }
}
