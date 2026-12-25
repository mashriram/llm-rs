//! `AtenGraph` wrapper combining `llm_kernel::aten::execute` with `GraphIr`,
//! safetensors weight loading, and CUDA Graph capture (`IrGraphCache`).

use std::collections::HashMap;
use anyhow::{anyhow, bail, Result};
use candle_core::{Device, Tensor};

pub use llm_kernel::aten::{execute, SYM_SEQ_LEN};

/// A self-contained exported graph (all-`Aten` ops) with its own weights,
/// e.g. `vision.ir.json` + `vision.ir.safetensors` from `export_aten_ir.py`.
///
/// On CUDA, repeated invocations with matching input `(name, shape, dtype)` are
/// automatically captured and replayed via `IrGraphCache` in a single `cuGraphLaunch`.
pub struct AtenGraph {
    pub ir: crate::graph::GraphIr,
    weights: HashMap<String, Tensor>,
    device: Device,
    graph_cache: parking_lot::Mutex<crate::backends::cuda_graph::IrGraphCache>,
}

impl AtenGraph {
    /// Load `<stem>.ir.json` and its sibling `<stem>.ir.safetensors`.
    pub fn load(json_path: &std::path::Path, device: &Device) -> Result<Self> {
        let ir = crate::graph::GraphIr::from_file(json_path)?;
        if let Some(op) = ir
            .graph
            .ops
            .iter()
            .find(|o| !matches!(o, crate::graph::Operator::Aten { .. }))
        {
            bail!(
                "{}: expected an all-ATen graph, found {op:?}",
                json_path.display()
            );
        }
        let name = json_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        let stem = name.strip_suffix(".json").unwrap_or(name);
        let wpath = json_path.with_file_name(format!("{stem}.safetensors"));
        let weights = crate::loader::safetensors::load_filtered(&wpath, device, |_| true)
            .map_err(|e| anyhow!("loading graph weights {}: {e}", wpath.display()))?;
        Ok(Self {
            ir,
            weights,
            device: device.clone(),
            graph_cache: parking_lot::Mutex::new(
                crate::backends::cuda_graph::IrGraphCache::default(),
            ),
        })
    }

    pub fn meta_usize(&self, key: &str) -> Option<usize> {
        self.ir.meta.get(key).and_then(|v| v.as_u64()).map(|v| v as usize)
    }

    /// Run with named inputs; returns the declared outputs in order.
    pub fn run(&self, inputs: HashMap<String, Tensor>) -> Result<Vec<Tensor>> {
        self.graph_cache
            .lock()
            .run_or_capture(&self.device, inputs, |in_map| {
                run_graph(&self.ir, in_map, &self.weights, &self.device)
            })
    }
}

/// Execute an all-`Aten` graph, freeing each activation after its last use.
pub fn run_graph(
    ir: &crate::graph::GraphIr,
    inputs: HashMap<String, Tensor>,
    weights: &HashMap<String, Tensor>,
    device: &Device,
) -> Result<Vec<Tensor>> {
    let mut last_use: HashMap<String, usize> = HashMap::new();
    for (i, op) in ir.graph.ops.iter().enumerate() {
        for n in op.input_names() {
            last_use.insert(n, i);
        }
    }
    let keep: std::collections::HashSet<&String> = ir.outputs.iter().collect();
    let sym_seq_len = inputs
        .get("input_ids")
        .and_then(|t| t.dims().last().copied())
        .unwrap_or(1);
    let mut acts = inputs;
    for (i, op) in ir.graph.ops.iter().enumerate() {
        let crate::graph::Operator::Aten {
            target,
            args,
            kwargs,
            outputs,
        } = op
        else {
            bail!("run_graph: non-ATen op {op:?}");
        };
        execute(target, args, kwargs, outputs, &mut acts, device, sym_seq_len, |w| {
            weights
                .get(w)
                .cloned()
                .ok_or_else(|| anyhow!("graph weight `{w}` missing"))
        })
        .map_err(|e| anyhow!("op #{i} {target}: {e}"))?;
        for n in op.input_names() {
            if last_use.get(&n) == Some(&i) && !keep.contains(&n) {
                acts.remove(&n);
            }
        }
    }
    ir.outputs
        .iter()
        .map(|o| {
            acts.remove(o)
                .ok_or_else(|| anyhow!("graph output `{o}` was not produced"))
        })
        .collect()
}
