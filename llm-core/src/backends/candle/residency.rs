//! Where weights live (device or host) and which ops can be captured in a
//! CUDA graph as a result.

use super::*;

impl CandleBackend {
    /// Whether `name`'s weights live on the accelerator (no host copy when
    /// used). Names this backend does not hold count as resident.
    pub(super) fn weight_on_device(&self, name: &str) -> bool {
        if self.host_tables.contains_key(name) {
            return false;
        }
        if let Some(qm) = self.qmatmul_cache.lock().get(name) {
            return !crate::backends::moe::qmatmul_device(qm).is_cpu();
        }
        if let Some(qt) = self.quantized_weights.get(name) {
            return !qt.device().is_cpu();
        }
        if let Some(v) = self.moe_split_experts.get(name) {
            return v.first().is_some_and(|qm| !crate::backends::moe::qmatmul_device(qm).is_cpu());
        }
        if let Some(t) = self.deq_cache.lock().get(name) {
            return !t.device().is_cpu();
        }
        self.weights.get(name).map_or(true, |t| !t.device().is_cpu())
    }

    /// Per-op verdict for CUDA-graph capture from weight residency: a MatMul
    /// with a host-resident weight copies through the host, and a MoE layer is
    /// capturable only on its fused device path (stacked device experts, device
    /// router and shared expert); host-grouped MoE layers sync on segment sizes.
    pub(super) fn op_capture_residency(&self, g: &ComputeGraph) -> Vec<bool> {
        g.ops
            .iter()
            .map(|op| match op {
                Operator::MatMul { weight, .. } => self.weight_on_device(weight),
                Operator::MoE { router_weight, packed_experts, shared_expert, .. } => {
                    let Some(p) = packed_experts else { return false };
                    let stacked = [&p.gate_exps, &p.up_exps, &p.down_exps].iter().all(|n| {
                        self.quantized_weights
                            .get(n.as_str())
                            .is_some_and(crate::backends::moe::qtensor_supports_fused_cuda_moe)
                    });
                    let shared_ok = shared_expert.as_ref().map_or(true, |sh| {
                        [&sh.gate_proj, &sh.up_proj, &sh.down_proj].iter().all(|n| self.weight_on_device(n))
                    });
                    let gate_ok = p.shared_expert_gate.as_ref().map_or(true, |n| self.weight_on_device(n));
                    stacked && shared_ok && gate_ok && self.weight_on_device(router_weight)
                }
                _ => true,
            })
            .collect()
    }
}
