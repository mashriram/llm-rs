//! Device-resident execution of a whole forward step on Vulkan.
//!
//! A [`ProgramSpec`] lists device ops over numbered activation values. It
//! is model-agnostic: the caller translates its graph into it. A
//! [`DeviceProgram`] keeps everything a step touches on the GPU:
//! - weights (already resident in the [`VulkanContext`]);
//! - activations, in buffers shared by values never live at the same time;
//! - the paged KV cache, packed f16, addressed by the scheduler's block tables.
//!
//! [`DeviceProgram::run`] records the whole step into one command buffer,
//! submits it once and reads back only the logits. The host's per-step work
//! is the embedding rows, positions, block tables and RoPE cos/sin.
//! (GPU sin/cos is inaccurate at large angles, so they stay host-computed,
//! exactly as the CPU path computes them.)

mod plan;
#[cfg(feature = "vulkan")]
mod exec;
#[cfg(feature = "vulkan")]
mod shaders;

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;

use super::VulkanContext;
pub use plan::{assign_slots, SlotPlan};

/// How many rows a value has in a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// One row per token in the step.
    Tokens,
    /// One row per sequence (after gathering each sequence's last token).
    Seqs,
}

/// An activation value: `rows x width` f32.
#[derive(Clone, Copy, Debug)]
pub struct Value {
    pub width: usize,
    pub rows: Rows,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateKind {
    Silu,
    GeluTanh,
    Relu2,
}

/// One device operation. Value ids index [`ProgramSpec::values`]; vector
/// names index [`ProgramSpec::vectors`]; weights are resident in the context.
#[derive(Clone, Debug)]
pub enum DeviceOp {
    /// RMS-normalize each group of `weight.len()` elements of every row.
    RmsNorm { x: usize, weight: String, eps: f32, out: usize },
    /// `sum = a + b`, `out = rmsnorm(sum) * weight`.
    AddRmsNorm { a: usize, b: usize, weight: String, eps: f32, sum: usize, out: usize },
    /// `out = x @ W^T (+ bias)` for a resident weight.
    MatMul { x: usize, weight: String, bias: Option<String>, out: usize },
    /// Rotary embedding of `x` (`heads` heads of `head_dim`); the first
    /// `rot_dim` elements of each head rotate, the rest pass through.
    Rope { x: usize, out: usize, head_dim: usize, rot_dim: usize, neox: bool, table: usize },
    /// Write `k`/`v` into layer `kv_layer`'s cache, then attend causally
    /// (optionally within a sliding window) over each sequence's history.
    Attention {
        q: usize,
        k: usize,
        v: usize,
        out: usize,
        kv_layer: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        window: Option<usize>,
        /// Scores `s` become `cap * tanh(s / cap)`.
        softcap: Option<f32>,
    },
    /// `out = act(gate) * up`.
    GatedAct { gate: usize, up: usize, act: GateKind, out: usize },
    /// Each sequence's last token row (`Tokens` -> `Seqs`).
    GatherLast { x: usize, out: usize },
}

impl DeviceOp {
    /// (values read, values written).
    pub fn io(&self) -> (Vec<usize>, Vec<usize>) {
        match self {
            DeviceOp::RmsNorm { x, out, .. } => (vec![*x], vec![*out]),
            DeviceOp::AddRmsNorm { a, b, sum, out, .. } => (vec![*a, *b], vec![*sum, *out]),
            DeviceOp::MatMul { x, out, .. } => (vec![*x], vec![*out]),
            DeviceOp::Rope { x, out, .. } => (vec![*x], vec![*out]),
            DeviceOp::Attention { q, k, v, out, .. } => (vec![*q, *k, *v], vec![*out]),
            DeviceOp::GatedAct { gate, up, out, .. } => (vec![*gate, *up], vec![*out]),
            DeviceOp::GatherLast { x, out } => (vec![*x], vec![*out]),
        }
    }
}

/// A device program: ops over values, fed one host-provided `input` value
/// per step and producing `output` (`Seqs` rows: the logits).
#[derive(Clone, Debug)]
pub struct ProgramSpec {
    pub values: Vec<Value>,
    pub input: usize,
    pub output: usize,
    pub ops: Vec<DeviceOp>,
    /// Small f32 vectors (norm weights, biases) by name.
    pub vectors: HashMap<String, Vec<f32>>,
    /// RoPE inverse frequencies, one table per distinct (rot_dim, theta).
    pub rope_tables: Vec<Vec<f32>>,
    /// Tokens per KV page (the scheduler's block size).
    pub block_size: usize,
}

/// Per-step host inputs. Tokens are packed sequence after sequence.
pub struct StepInput<'a> {
    /// `[tokens, input width]` rows of the input value.
    pub input: &'a [f32],
    /// Absolute position of each token in its sequence.
    pub positions: &'a [u32],
    /// Sequence index (into `block_tables`) of each token.
    pub token_seq: &'a [u32],
    /// Index of each sequence's last token in this step, ascending.
    pub last_token: &'a [u32],
    /// Physical KV page ids of each sequence, in order.
    pub block_tables: &'a [Vec<u32>],
}

/// A compiled device program with its buffers and KV cache.
pub struct DeviceProgram {
    #[cfg(feature = "vulkan")]
    inner: exec::Program,
}

impl DeviceProgram {
    #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
    pub fn new(vk: &Arc<VulkanContext>, spec: ProgramSpec) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        {
            Ok(Self { inner: exec::Program::new(vk.clone(), spec)? })
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in; rebuild with `--features vulkan`"))
        }
    }

    /// Runs one step; returns the output value (`[sequences, width]`).
    #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
    pub fn run(&mut self, step: &StepInput<'_>) -> Result<Vec<f32>> {
        #[cfg(feature = "vulkan")]
        {
            self.inner.run(step)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Err(anyhow::anyhow!("Vulkan backend was not compiled in"))
        }
    }

    /// Takes the device to do `speed` multiplications and additions a second
    /// until the next long prompt is timed: a slow one gets smaller jobs.
    #[cfg_attr(not(feature = "vulkan"), allow(unused_variables))]
    pub fn assume_speed(&mut self, speed: f64) {
        #[cfg(feature = "vulkan")]
        self.inner.assume_speed(speed);
    }

    /// Device bytes held by activations and the KV cache.
    pub fn device_bytes(&self) -> u64 {
        #[cfg(feature = "vulkan")]
        {
            self.inner.device_bytes()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            0
        }
    }
}
