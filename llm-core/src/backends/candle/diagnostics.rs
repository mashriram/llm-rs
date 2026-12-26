//! Logging and profiling helpers (`LLM_PROFILE_STEP`, placement summary).

use std::collections::HashMap;

use candle_core::{Device, Tensor};

use crate::graph::Operator;

pub(super) fn profile_operator_category(op: &Operator) -> &'static str {
    match op {
        Operator::MatMul { .. } | Operator::Conv2d { .. } | Operator::Conv1d { .. } => "matmul",
        Operator::MoE { .. } => "moe",
        Operator::PagedAttention { .. } | Operator::GatedDeltaNet { .. }
        | Operator::CausalConv1d { .. } | Operator::GatedDeltaRule { .. } | Operator::LinearRecurrence { .. }
        | Operator::Mamba2 { .. } | Operator::ScaledDotProductAttention { .. } => "attention",
        Operator::RMSNorm { .. } | Operator::LayerNorm { .. } | Operator::GroupNorm { .. } | Operator::AddRmsNorm { .. } => "norm",
        Operator::GatedActivation { .. } => "elementwise",
        Operator::Rope { .. } | Operator::RopeQ { .. } | Operator::RopeSkip { .. } => "rope",
        Operator::Aten { .. } => "aten",
        Operator::AllReduce { .. } => "collective",
        Operator::Activation { .. } | Operator::Mul { .. } | Operator::Add { .. }
        | Operator::Sub { .. } | Operator::Div { .. }
        | Operator::Softcap { .. } | Operator::Scale { .. } | Operator::TensorScale { .. }
        | Operator::ExtractQGate { .. }
        | Operator::Reshape { .. } | Operator::Permute { .. } | Operator::Concat { .. }
        | Operator::Slice { .. } | Operator::Softmax { .. }
        | Operator::Tanh { .. } | Operator::Sigmoid { .. } | Operator::Relu { .. } | Operator::Exp { .. } => "elementwise",
        Operator::Embed { .. } | Operator::PleInput { .. } | Operator::PleLayer { .. } => "embed_ple",
        Operator::VisualEmbed { .. } | Operator::SpliceTensors { .. }
        | Operator::AudioEmbed { .. } | Operator::SpliceAudioTensors { .. }
        | Operator::DeepStackFuse { .. } => "multimodal",
    }
}

/// quant-performance-plan.md Phase 1.1: coarse per-operator-type bucket used
/// by `forward_pass`'s `LLM_PROFILE_STEP` instrumentation. Buckets by what
/// kind of work an operator represents (matmul-heavy, attention, norm, ...)
/// rather than by exact `Operator` variant name, since several variants
/// (Rope/RopeQ/RopeSkip, Softcap/Scale/TensorScale) are cheap and only
/// meaningful in aggregate.
/// One line per load: where the dense weights ended up. Host-resident
/// weights read every token are the usual reason for slow decode, so the
/// largest ones are named.
pub(super) fn log_weight_placement(weights: &HashMap<String, Tensor>, device: &Device) {
    if device.is_cpu() || weights.is_empty() {
        return;
    }
    let (mut gpu, mut host) = (0u64, 0u64);
    let mut host_list: Vec<(u64, &str)> = Vec::new();
    for (name, t) in weights {
        let b = (t.elem_count() * t.dtype().size_in_bytes()) as u64;
        if t.device().is_cpu() {
            host += b;
            host_list.push((b, name.as_str()));
        } else {
            gpu += b;
        }
    }
    host_list.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let top: Vec<String> = host_list.iter().take(3).map(|(b, n)| format!("{n} {:.2} GiB", gib(*b))).collect();
    println!(
        "  [weights] {:.2} GiB on device, {:.2} GiB in host RAM{}",
        gib(gpu),
        gib(host),
        if top.is_empty() { String::new() } else { format!(" (largest host: {})", top.join(", ")) }
    );
}
