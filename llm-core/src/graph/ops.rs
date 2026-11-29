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

mod serde_f64_nonfinite {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        if v.is_nan() {
            s.serialize_str("nan")
        } else if *v == f64::INFINITY {
            s.serialize_str("inf")
        } else if *v == f64::NEG_INFINITY {
            s.serialize_str("-inf")
        } else {
            s.serialize_f64(*v)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum NumOrStr {
            Num(f64),
            Str(String),
        }
        match NumOrStr::deserialize(d)? {
            NumOrStr::Num(x) => Ok(x),
            NumOrStr::Str(s) => match s.as_str() {
                "inf" | "Infinity" | "+inf" | "+Infinity" => Ok(f64::INFINITY),
                "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
                "nan" | "NaN" => Ok(f64::NAN),
                other => Err(serde::de::Error::custom(format!("invalid float string `{other}`"))),
            },
        }
    }
}

/// A typed ATen call argument.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", content = "v")]
pub enum AtenArg {
    /// An activation produced earlier in the graph (or a graph input).
    Act(String),
    /// A parameter/buffer/constant stored with the graph's weights.
    Weight(String),
    Acts(Vec<AtenArg>),
    OptActs(Vec<Option<AtenArg>>),
    Int(i64),
    Ints(Vec<i64>),
    Float(#[serde(with = "serde_f64_nonfinite")] f64),
    Floats(Vec<f64>),
    Bool(bool),
    Bools(Vec<bool>),
    Dtype(String),
    Str(String),
    None,
}

impl AtenArg {
    fn collect_acts(&self, out: &mut Vec<String>) {
        match self {
            AtenArg::Act(n) => out.push(n.clone()),
            AtenArg::Acts(v) => v.iter().for_each(|a| a.collect_acts(out)),
            AtenArg::OptActs(v) => v.iter().flatten().for_each(|a| a.collect_acts(out)),
            _ => {}
        }
    }
}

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
            | Operator::Softmax { input, .. }
            | Operator::Tanh { input, .. }
            | Operator::Sigmoid { input, .. }
            | Operator::Relu { input, .. }
            | Operator::Exp { input, .. } => vec![input.clone()],
            Operator::Rope { q, k, .. } | Operator::RopeSkip { q, k, .. } => vec![q.clone(), k.clone()],
            Operator::RopeQ { q, .. } => vec![q.clone()],
            Operator::PagedAttention { q, k, v, layer_idx, .. } => vec![
                q.clone(), k.clone(), v.clone(), format!("layer_{}_q_gate", layer_idx),
            ],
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
            | Operator::Softmax { output, .. }
            | Operator::Sub { output, .. }
            | Operator::Div { output, .. }
            | Operator::ScaledDotProductAttention { output, .. }
            | Operator::Tanh { output, .. }
            | Operator::Sigmoid { output, .. }
            | Operator::Relu { output, .. }
            | Operator::Exp { output, .. } => vec![output.clone()],
            Operator::Aten { outputs, .. } => outputs.clone(),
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
