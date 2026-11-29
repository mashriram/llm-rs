//! Serializable Graph IR (`graph.ir.json`) for universal HF / PyTorch / ONNX
//! model execution.
//!
//! Any architecture exported by `scripts/export_hf_ir.py` (or authored directly)
//! drops a `graph.ir.json` sidecar into the model directory alongside its
//! SafeTensors/GGUF weights. `CandleBackend::load_weights` automatically detects
//! and loads it, executing the graph natively on CUDA, Metal, or CPU using
//! `llm-rs`'s quantized `QMatMul` and PagedAttention runtime — zero per-model
//! Rust code required.

use std::collections::HashSet;
use std::path::Path;
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use crate::graph::ops::ComputeGraph;

pub const GRAPH_IR_VERSION: u32 = 1;
pub const GRAPH_IR_FILENAME: &str = "graph.ir.json";

/// Versioned, self-describing computation graph sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphIr {
    pub version: u32,
    #[serde(default)]
    pub model_type: String,
    /// Execution paradigm hint: `"causal_lm"`, `"encoder"`, `"forecast"`, `"diffusion"`.
    #[serde(default = "default_task")]
    pub task: String,
    /// Ordered external input activation names (e.g. `["input_ids"]` or `["sample", "timestep"]`).
    pub inputs: Vec<String>,
    /// Ordered output activation names (e.g. `["logits"]` or `["noise_pred"]`).
    pub outputs: Vec<String>,
    /// Free-form facts recorded by the exporter (e.g. `image_size`,
    /// `num_tokens` for a vision encoder graph).
    #[serde(default)]
    pub meta: serde_json::Map<String, serde_json::Value>,
    pub graph: ComputeGraph,
}

fn default_task() -> String {
    "causal_lm".to_string()
}

impl GraphIr {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read Graph IR from {}", path.display()))?;
        let ir: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse Graph IR JSON at {}", path.display()))?;
        ir.validate()?;
        Ok(ir)
    }

    pub fn to_file(&self, path: &Path) -> Result<()> {
        self.validate()?;
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, json)
            .with_context(|| format!("Failed to write Graph IR to {}", path.display()))?;
        Ok(())
    }

    /// Validate schema version, non-empty ops, and SSA/topological input availability.
    pub fn validate(&self) -> Result<()> {
        if self.version != GRAPH_IR_VERSION {
            return Err(anyhow!(
                "Unsupported Graph IR version {} (expected {})",
                self.version, GRAPH_IR_VERSION
            ));
        }
        if self.graph.ops.is_empty() {
            return Err(anyhow!("Graph IR contains zero operators"));
        }
        if self.outputs.is_empty() {
            return Err(anyhow!("Graph IR declares zero outputs"));
        }
        let mut defined: HashSet<String> = self.inputs.iter().cloned().collect();
        // Implicit runtime inputs that may be referenced by multimodal/gated ops
        defined.insert("pixel_values".to_string());
        defined.insert("audio_values".to_string());
        for (idx, op) in self.graph.ops.iter().enumerate() {
            for inp in op.input_names() {
                // `layer_{i}_q_gate` is optional (only present on gated-attention models)
                if inp.ends_with("_q_gate") {
                    continue;
                }
                if !defined.contains(&inp) {
                    return Err(anyhow!(
                        "Graph IR validation failed at op #{idx}: input '{inp}' is used before it is defined"
                    ));
                }
            }
            for out in op.output_names() {
                defined.insert(out);
            }
        }
        for out in &self.outputs {
            if !defined.contains(out) {
                return Err(anyhow!(
                    "Graph IR validation failed: declared output '{out}' is never produced"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::ops::Operator;

    #[test]
    fn graph_ir_roundtrip_and_validate() {
        let mut g = ComputeGraph::new();
        g.add_op(Operator::LayerNorm {
            input: "x".into(),
            weight: Some("ln.weight".into()),
            bias: Some("ln.bias".into()),
            output: "x_ln".into(),
            eps: 1e-5,
        });
        g.add_op(Operator::MatMul {
            input: "x_ln".into(),
            weight: "proj.weight".into(),
            bias: Some("proj.bias".into()),
            output: "y".into(),
        });
        let ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "custom_dit".into(),
            task: "diffusion".into(),
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            meta: Default::default(),
            graph: g,
        };
        ir.validate().unwrap();
        let json = serde_json::to_string(&ir).unwrap();
        let parsed: GraphIr = serde_json::from_str(&json).unwrap();
        parsed.validate().unwrap();
        assert_eq!(parsed.graph.ops.len(), 2);
        assert_eq!(parsed.task, "diffusion");
    }

    #[test]
    fn graph_ir_rejects_undefined_input() {
        let mut g = ComputeGraph::new();
        g.add_op(Operator::Relu {
            input: "missing".into(),
            output: "y".into(),
        });
        let ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "bad".into(),
            task: "encoder".into(),
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            meta: Default::default(),
            graph: g,
        };
        assert!(ir.validate().is_err());
    }
}
