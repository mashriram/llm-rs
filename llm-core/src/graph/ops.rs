use serde::{Deserialize, Serialize};
use crate::types::HiddenAct;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op")]
pub enum Operator {
    Embed {
        input_ids: String,
        weight: String,
        output: String,
    },
    RMSNorm {
        input: String,
        weight: String,
        output: String,
        eps: f32,
    },
    MatMul {
        input: String,
        weight: String,
        bias: Option<String>,
        output: String,
    },
    Rope {
        q: String,
        k: String,
        output_q: String,
        output_k: String,
        layer_idx: usize,
        rope_theta: f32,
    },
    RopeQ {
        q: String,
        output_q: String,
        layer_idx: usize,
        rope_theta: f32,
    },
    RopeSkip {
        q: String,
        k: String,
        output_q: String,
        output_k: String,
    },
    PagedAttention {
        q: String,
        k: String,
        v: String,
        output: String,
        layer_idx: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        /// What its [`crate::graph::TokenMask`] starts from: the values of the
        /// queries, then those of the keys.
        #[serde(default)]
        mask_inputs: Vec<String>,
    },
    Activation {
        input: String,
        output: String,
        act: HiddenAct,
    },
    Mul {
        lhs: String,
        rhs: String,
        output: String,
    },
    Add {
        lhs: String,
        rhs: String,
        output: String,
    },
    VisualEmbed {
        pixel_values: String,
        output: String,
    },
    SpliceTensors {
        text_embeds: String,
        visual_embeds: String,
        output: String,
    },
    AudioEmbed {
        audio_values: String,
        output: String,
    },
    SpliceAudioTensors {
        text_embeds: String,
        audio_embeds: String,
        output: String,
    },
    DeepStackFuse {
        input: String,
        layer_idx: usize,
        output: String,
    },
    Softcap {
        input: String,
        output: String,
        cap: f32,
    },
    Scale {
        input: String,
        scale: f32,
        output: String,
    },
    TensorScale {
        input: String,
        scale_tensor: String,
        output: String,
    },
    PleInput {
        input_ids: String,
        text_embeddings: String,
        per_layer_token_embd: String,
        per_layer_model_proj: String,
        per_layer_proj_norm: String,
        output: String,
    },
    PleLayer {
        input: String,
        per_layer_input: String,
        layer_idx: usize,
        per_layer_input_gate: String,
        per_layer_projection: String,
        post_per_layer_input_norm: String,
        output: String,
    },
    /// Split fused `[Q, gate]` projection when `q_proj` is `2 * n_heads * head_dim`
    /// wide (no-op passthrough for standard `[Q]` projections).
    ExtractQGate {
        input: String,
        output_q: String,
        output_gate: String,
        layer_idx: usize,
    },
    /// Gated DeltaNet recurrent linear-attention block (e.g. Qwen 3.5).
    GatedDeltaNet {
        input: String,
        qkv_weight: String,
        gate_weight: String,
        conv1d_weight: String,
        ssm_a: String,
        dt_bias: Option<String>,
        alpha_weight: String,
        beta_weight: String,
        norm_weight: String,
        out_weight: String,
        layer_idx: usize,
        eps: f32,
        output: String,
    },
    /// Causal depthwise Conv1d (+ SiLU) with a per-sequence rolling state:
    /// the `llm::causal_conv1d` primitive (transformers' `causal_conv1d_fn`
    /// hook) mapped from ATen IR. `input`/`output` `[1, T, C]`, `weight`
    /// `[C, K]` (or `[C, 1, K]`), optional `bias` `[C]`. `state_id` keys the
    /// state pool (one per primitive occurrence).
    CausalConv1d {
        input: String,
        weight: AtenArg,
        bias: Option<AtenArg>,
        silu: bool,
        state_id: usize,
        output: String,
    },
    /// Gated delta rule with per-sequence recurrent state: the
    /// `llm::gated_delta_rule` primitive (transformers' `chunk_gated_delta_rule`
    /// hook, fla API) mapped from ATen IR. `q`/`k` `[1, T, Hk, D]`, `v`
    /// `[1, T, Hv, D]`, `g` (log decay) / `beta` `[1, T, Hv]` -> `[1, T, Hv, D]`.
    GatedDeltaRule {
        q: String,
        k: String,
        v: String,
        g: String,
        beta: String,
        l2norm: bool,
        state_id: usize,
        output: String,
    },
    /// `S = decay * S + a b^T`, `out = S c` per head with a state per
    /// sequence: the `llm::linear_recurrence` primitive, the scan of Mamba 1
    /// and 2 layers. `a` `[1, T, H, R]`, `b`/`c` `[1, T, H, C]`, `decay`
    /// `[1, T, H]` or `[1, T, H, C]` -> `[1, T, H, R]`.
    LinearRecurrence {
        a: String,
        b: String,
        decay: String,
        c: String,
        state_id: usize,
        output: String,
    },
    /// Mamba-2 State Space Duality (SSD) recurrent mixer (e.g. Nemotron-3-Nano / Nemotron-H).
    Mamba2 {
        input: String,
        ssm_in_weight: String,
        conv1d_weight: String,
        conv1d_bias: Option<String>,
        ssm_a: String,
        ssm_d: String,
        dt_bias: Option<String>,
        norm_weight: String,
        out_weight: String,
        layer_idx: usize,
        eps: f32,
        output: String,
    },
    /// Sparse Mixture-of-Experts block (Mixtral, Qwen2/3-MoE, DeepSeek, Llama-4, Gemma-4 MoE).
    MoE {
        input: String,
        router_weight: String,
        experts: Vec<crate::backends::moe::MoeExpertWeights>,
        #[serde(default)]
        packed_experts: Option<crate::backends::moe::PackedMoeExperts>,
        shared_expert: Option<crate::backends::moe::MoeExpertWeights>,
        /// Scales the shared expert's output by its sigmoid.
        #[serde(default)]
        shared_expert_gate: Option<String>,
        top_k: usize,
        norm_topk_prob: bool,
        act: HiddenAct,
        output: String,
    },
    // --- Universal IR primitives (for HF/PyTorch/ONNX traced graphs: Diffusion, TimesFM, Encoders, novel architectures) ---
    LayerNorm {
        input: String,
        weight: Option<String>,
        bias: Option<String>,
        output: String,
        eps: f32,
    },
    GroupNorm {
        input: String,
        weight: Option<String>,
        bias: Option<String>,
        num_groups: usize,
        output: String,
        eps: f32,
    },
    Conv2d {
        input: String,
        weight: String,
        bias: Option<String>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        output: String,
    },
    Conv1d {
        input: String,
        weight: String,
        bias: Option<String>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        output: String,
    },
    Reshape {
        input: String,
        /// Target shape; at most one `-1` is inferred automatically.
        shape: Vec<i64>,
        output: String,
    },
    Permute {
        input: String,
        dims: Vec<usize>,
        output: String,
    },
    Concat {
        inputs: Vec<String>,
        dim: usize,
        output: String,
    },
    /// Tensor parallelism: sum `input` across all ranks of the group.
    AllReduce {
        input: String,
        output: String,
    },
    Slice {
        input: String,
        dim: usize,
        start: usize,
        len: usize,
        output: String,
    },
    Softmax {
        input: String,
        /// Axis (negative values index from the end, e.g. `-1`).
        dim: i64,
        output: String,
    },
    Sub {
        lhs: String,
        rhs: String,
        output: String,
    },
    Div {
        lhs: String,
        rhs: String,
        output: String,
    },
    ScaledDotProductAttention {
        q: String,
        k: String,
        v: String,
        scale: Option<f32>,
        is_causal: bool,
        output: String,
    },
    Tanh {
        input: String,
        output: String,
    },
    Sigmoid {
        input: String,
        output: String,
    },
    Relu {
        input: String,
        output: String,
    },
    Exp {
        input: String,
        output: String,
    },
    /// `act(gate) * up` in one kernel (fused gated MLP activation).
    GatedActivation {
        gate: String,
        up: String,
        act: HiddenAct,
        output: String,
    },
    /// `sum = lhs + rhs; output = rms_norm(sum) * weight`, producing both.
    AddRmsNorm {
        lhs: String,
        rhs: String,
        weight: String,
        eps: f32,
        sum_output: String,
        output: String,
    },
    /// One PyTorch core-ATen operation (`aten.<op>.<overload>`), as emitted by
    /// `scripts/export_aten_ir.py` from the original HF implementation.
    /// Executed by `backends::aten` - the architecture-independent path.
    Aten {
        target: String,
        #[serde(default)]
        args: Vec<AtenArg>,
        #[serde(default)]
        kwargs: std::collections::BTreeMap<String, AtenArg>,
        outputs: Vec<String>,
    },
}

pub use llm_kernel::aten::AtenArg;

impl Operator {
    /// Return all activation tensor names read by this operator.
    pub fn input_names(&self) -> Vec<String> {
        match self {
            Operator::Embed { input_ids, .. } => vec![input_ids.clone()],
            Operator::RMSNorm { input, .. }
            | Operator::MatMul { input, .. }
            | Operator::Activation { input, .. }
            | Operator::Softcap { input, .. }
            | Operator::Scale { input, .. }
            | Operator::TensorScale { input, .. }
            | Operator::ExtractQGate { input, .. }
            | Operator::GatedDeltaNet { input, .. }
            | Operator::Mamba2 { input, .. }
            | Operator::MoE { input, .. }
            | Operator::LayerNorm { input, .. }
            | Operator::GroupNorm { input, .. }
            | Operator::Conv2d { input, .. }
            | Operator::Conv1d { input, .. }
            | Operator::Reshape { input, .. }
            | Operator::Permute { input, .. }
            | Operator::Slice { input, .. }
            | Operator::AllReduce { input, .. }
            | Operator::Softmax { input, .. }
            | Operator::Tanh { input, .. }
            | Operator::Sigmoid { input, .. }
            | Operator::Relu { input, .. }
            | Operator::Exp { input, .. } => vec![input.clone()],
            Operator::Rope { q, k, .. } | Operator::RopeSkip { q, k, .. } => vec![q.clone(), k.clone()],
            Operator::RopeQ { q, .. } => vec![q.clone()],
            Operator::PagedAttention { q, k, v, layer_idx, mask_inputs, .. } => [q, k, v]
                .into_iter()
                .chain(mask_inputs)
                .cloned()
                .chain([format!("layer_{layer_idx}_q_gate")])
                .collect(),
            Operator::ScaledDotProductAttention { q, k, v, .. } => vec![q.clone(), k.clone(), v.clone()],
            Operator::Mul { lhs, rhs, .. }
            | Operator::Add { lhs, rhs, .. }
            | Operator::Sub { lhs, rhs, .. }
            | Operator::Div { lhs, rhs, .. } => vec![lhs.clone(), rhs.clone()],
            Operator::Concat { inputs, .. } => inputs.clone(),
            Operator::VisualEmbed { pixel_values, .. } => vec![pixel_values.clone()],
            Operator::SpliceTensors { text_embeds, visual_embeds, .. } => vec![text_embeds.clone(), visual_embeds.clone()],
            Operator::AudioEmbed { audio_values, .. } => vec![audio_values.clone()],
            Operator::SpliceAudioTensors { text_embeds, audio_embeds, .. } => vec![text_embeds.clone(), audio_embeds.clone()],
            Operator::DeepStackFuse { input, .. } => vec![input.clone(), "visual_embeddings".to_string()],
            Operator::PleInput { input_ids, text_embeddings, .. } => vec![input_ids.clone(), text_embeddings.clone()],
            Operator::PleLayer { input, per_layer_input, .. } => vec![input.clone(), per_layer_input.clone()],
            Operator::GatedActivation { gate, up, .. } => vec![gate.clone(), up.clone()],
            Operator::AddRmsNorm { lhs, rhs, .. } => vec![lhs.clone(), rhs.clone()],
            Operator::CausalConv1d { input, weight, bias, .. } => {
                let mut v = vec![input.clone()];
                weight.collect_acts(&mut v);
                if let Some(b) = bias {
                    b.collect_acts(&mut v);
                }
                v
            }
            Operator::GatedDeltaRule { q, k, v, g, beta, .. } => vec![q.clone(), k.clone(), v.clone(), g.clone(), beta.clone()],
            Operator::LinearRecurrence { a, b, decay, c, .. } => vec![a.clone(), b.clone(), decay.clone(), c.clone()],
            Operator::Aten { args, kwargs, .. } => {
                let mut v = Vec::new();
                args.iter().chain(kwargs.values()).for_each(|a| a.collect_acts(&mut v));
                v
            }
        }
    }

    /// Return all activation tensor names produced by this operator.
    pub fn output_names(&self) -> Vec<String> {
        match self {
            Operator::Rope { output_q, output_k, .. }
            | Operator::RopeSkip { output_q, output_k, .. } => vec![output_q.clone(), output_k.clone()],
            Operator::RopeQ { output_q, .. } => vec![output_q.clone()],
            Operator::ExtractQGate { output_q, output_gate, .. } => vec![output_q.clone(), output_gate.clone()],
            Operator::Embed { output, .. }
            | Operator::RMSNorm { output, .. }
            | Operator::MatMul { output, .. }
            | Operator::PagedAttention { output, .. }
            | Operator::Activation { output, .. }
            | Operator::Mul { output, .. }
            | Operator::Add { output, .. }
            | Operator::VisualEmbed { output, .. }
            | Operator::SpliceTensors { output, .. }
            | Operator::AudioEmbed { output, .. }
            | Operator::SpliceAudioTensors { output, .. }
            | Operator::DeepStackFuse { output, .. }
            | Operator::Softcap { output, .. }
            | Operator::Scale { output, .. }
            | Operator::TensorScale { output, .. }
            | Operator::PleInput { output, .. }
            | Operator::PleLayer { output, .. }
            | Operator::GatedDeltaNet { output, .. }
            | Operator::Mamba2 { output, .. }
            | Operator::MoE { output, .. }
            | Operator::LayerNorm { output, .. }
            | Operator::GroupNorm { output, .. }
            | Operator::Conv2d { output, .. }
            | Operator::Conv1d { output, .. }
            | Operator::Reshape { output, .. }
            | Operator::Permute { output, .. }
            | Operator::Concat { output, .. }
            | Operator::Slice { output, .. }
            | Operator::AllReduce { output, .. }
            | Operator::Softmax { output, .. }
            | Operator::Sub { output, .. }
            | Operator::Div { output, .. }
            | Operator::ScaledDotProductAttention { output, .. }
            | Operator::Tanh { output, .. }
            | Operator::Sigmoid { output, .. }
            | Operator::Relu { output, .. }
            | Operator::Exp { output, .. } => vec![output.clone()],
            Operator::Aten { outputs, .. } => outputs.clone(),
            Operator::GatedActivation { output, .. }
            | Operator::CausalConv1d { output, .. }
            | Operator::LinearRecurrence { output, .. }
            | Operator::GatedDeltaRule { output, .. } => vec![output.clone()],
            Operator::AddRmsNorm { sum_output, output, .. } => vec![sum_output.clone(), output.clone()],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeGraph {
    pub ops: Vec<Operator>,
}

impl ComputeGraph {
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    pub fn add_op(&mut self, op: Operator) {
        self.ops.push(op);
    }
}
