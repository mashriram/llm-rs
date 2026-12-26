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
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use crate::graph::ops::ComputeGraph;

pub const GRAPH_IR_VERSION: u32 = 1;
pub const GRAPH_IR_FILENAME: &str = "graph.ir.json";

/// What the traced model computes for a short text: the lowest and the highest
/// logits after its last token.
#[derive(Debug, Clone, Deserialize)]
pub struct IrCheck {
    pub tokens: Vec<u32>,
    pub ids: Vec<usize>,
    pub logits: Vec<f32>,
    /// How far the traced model's own logits move when it runs in BF16, as a
    /// part of their range. Files of older exporters do not say.
    #[serde(default)]
    pub half_drift: Option<f32>,
}

/// Stands for the number of keys in the ops of a [`TokenMask`], where
/// `SYM_SEQ_LEN` is the number of queries.
pub const SYM_KEY_LEN: i64 = -1000002;

/// An attention mask (or bias) that a model computes from its tokens, as
/// sparse attention does that picks keys by their content. It runs for the
/// queries of a step and all keys so far, whose inputs are kept like K and V.
#[derive(Debug, Clone, Deserialize)]
pub struct TokenMask {
    pub ops: Vec<crate::graph::ops::Operator>,
    /// The value that `ops` leave the mask in, `[..., queries, keys]`.
    pub output: String,
    /// `true` where a key is seen; otherwise a number to add to the scores.
    #[serde(rename = "bool")]
    pub is_bool: bool,
    /// The dimension of each query input, and of each key input, that counts tokens.
    pub query_axes: Vec<usize>,
    pub key_axes: Vec<usize>,
}

/// How exactly the engine computes a graph it checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Weights and activations in F32.
    Full,
    /// Either of them in BF16 or F16.
    Half,
    /// Weights or KV cache in 8 or 4 bits.
    Quantized,
}

impl IrCheck {
    /// Difference of the logits, as a part of their range, that is rounding
    /// and not a wrong mask, position or scale.
    pub fn allowed(&self, precision: Precision) -> f32 {
        const UNKNOWN: f32 = 0.03;
        let half = self.half_drift.filter(|d| d.is_finite()).map_or(UNKNOWN, |d| (2.0 * d).clamp(0.01, 0.08));
        match precision {
            Precision::Full if self.half_drift.is_some() => 0.002,
            Precision::Full => UNKNOWN,
            Precision::Half => half,
            Precision::Quantized => half.max(UNKNOWN),
        }
    }
}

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

    /// Fails when the graph was traced from another checkpoint than the one in
    /// `dir`. Files of older exporters do not say which one that was.
    pub fn check_checkpoint(&self, dir: &Path) -> Result<()> {
        let Some(traced) = self.meta.get("checkpoint").and_then(|v| v.as_str()) else {
            tracing::warn!("{GRAPH_IR_FILENAME} does not say which checkpoint it was traced from; trace it again after changing the model");
            return Ok(());
        };
        if traced != checkpoint_fingerprint(dir)? {
            bail!(
                "{GRAPH_IR_FILENAME} in {} was traced from another checkpoint than the one there now; \
                 delete it and graph.ir.constants.safetensors to have it traced again",
                dir.display()
            );
        }
        Ok(())
    }

    /// The model's sizes, see [`crate::model::config::parse_traced`].
    pub fn model_meta(&self, dir: &Path) -> Result<crate::types::ModelMeta> {
        let sizes = self.meta.get("config").ok_or_else(|| {
            anyhow!("{GRAPH_IR_FILENAME} was traced by an older version and has no sizes of the model; delete it to have it traced again")
        })?;
        crate::model::config::parse_traced(sizes, &dir.join("config.json"))
    }

    /// The masks that attentions name in their `token_mask`.
    pub fn token_mask(&self, name: &str) -> Result<TokenMask> {
        let v = self.meta.get("token_masks").and_then(|m| m.get(name)).ok_or_else(|| anyhow!("{GRAPH_IR_FILENAME} has no mask {name}"))?;
        serde_json::from_value(v.clone()).with_context(|| format!("bad mask {name} in {GRAPH_IR_FILENAME}"))
    }

    /// The exporter's reference logits; files of older exporters have none.
    pub fn check(&self) -> Result<Option<IrCheck>> {
        let Some(v) = self.meta.get("check") else { return Ok(None) };
        let c: IrCheck = serde_json::from_value(v.clone()).with_context(|| format!("bad check in {GRAPH_IR_FILENAME}"))?;
        if c.tokens.len() < 2 || c.ids.is_empty() || c.ids.len() != c.logits.len() {
            bail!("bad check in {GRAPH_IR_FILENAME}");
        }
        Ok(Some(c))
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

/// `checkpoint_fingerprint` of `scripts/export_aten_ir.py`.
fn checkpoint_fingerprint(dir: &Path) -> Result<String> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |data: &[u8]| {
        for &b in data {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    };
    add(&std::fs::read(dir.join("config.json")).with_context(|| format!("no config.json in {}", dir.display()))?);
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let other = name.contains(".ir.") || name.starts_with("adapter_") || name.starts_with("consolidated");
        if name.ends_with(".safetensors") && !other {
            files.push(path);
        }
    }
    files.sort();
    for path in files {
        let map = crate::loader::st_map::SafetensorsMap::open(&[path], |_| true)?;
        let mut names: Vec<&String> = map.names().collect();
        names.sort();
        for name in names {
            let (shape, data) = map.raw(name).ok_or_else(|| anyhow!("cannot read {name}"))?;
            let shape: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            add(format!("{name} {} {} ", shape.join(","), data.len()).as_bytes());
            add(&data[..data.len().min(64)]);
            add(&data[data.len().saturating_sub(64)..]);
        }
    }
    Ok(format!("{h:016x}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The number is the exporter's own for this directory.
    #[test]
    fn a_graph_belongs_to_one_checkpoint() -> Result<()> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/reference/mixtral");
        assert_eq!(checkpoint_fingerprint(&dir)?, "decf22bf46d4fe69");
        Ok(())
    }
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

#[cfg(test)]
mod check_tests {
    use super::*;

    #[test]
    fn rounding_is_allowed_by_what_the_model_itself_loses() {
        let with = |half_drift| IrCheck { tokens: vec![1, 2], ids: vec![0], logits: vec![0.0], half_drift };
        // Older files say nothing: one limit for all.
        assert!([Precision::Full, Precision::Half, Precision::Quantized].iter().all(|&p| with(None).allowed(p) == 0.03));
        assert_eq!(with(Some(0.0325)).allowed(Precision::Half), 0.065);
        assert_eq!(with(Some(0.001)).allowed(Precision::Half), 0.01);
        assert_eq!(with(Some(0.5)).allowed(Precision::Half), 0.08);
        assert_eq!(with(Some(f32::NAN)).allowed(Precision::Half), 0.03);
        assert_eq!(with(Some(0.001)).allowed(Precision::Quantized), 0.03);
        assert!(with(Some(0.0325)).allowed(Precision::Full) < 0.005);
    }
}
