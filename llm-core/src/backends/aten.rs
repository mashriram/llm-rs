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

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::graph::{ComputeGraph, GraphIr, Operator, GRAPH_IR_VERSION};
    use candle_core::DType;
    use llm_kernel::aten::AtenArg;

    /// `y = x * w + x`, and `v`: a view of the input itself.
    fn graph(dev: &Device) -> Result<AtenGraph> {
        let act = |n: &str| AtenArg::Act(n.into());
        let op = |target: &str, args: Vec<AtenArg>, out: &str| Operator::Aten {
            target: target.into(),
            args,
            kwargs: Default::default(),
            outputs: vec![out.into()],
        };
        let mut g = ComputeGraph::new();
        g.add_op(op("aten.mul.Tensor", vec![act("x"), AtenArg::Weight("w".into())], "xw"));
        g.add_op(op("aten.add.Tensor", vec![act("xw"), act("x")], "y"));
        g.add_op(op("aten.view.default", vec![act("x"), AtenArg::Ints(vec![-1])], "v"));
        Ok(AtenGraph {
            ir: GraphIr {
                version: GRAPH_IR_VERSION,
                model_type: "tiny".into(),
                task: "encoder".into(),
                inputs: vec!["x".into()],
                outputs: vec!["y".into(), "v".into()],
                meta: Default::default(),
                graph: g,
            },
            weights: HashMap::from([("w".to_string(), Tensor::new(&[2f32, 3.0, 4.0], dev)?)]),
            device: dev.clone(),
            graph_cache: Default::default(),
        })
    }

    /// Several images of one prompt: all results are held at once, while the
    /// captured graph runs again and again in the same memory.
    #[test]
    fn results_of_a_replayed_graph_outlive_the_next_run() -> Result<()> {
        let Ok(dev) = crate::backends::cuda_graph::open_cuda(0) else { return Ok(()) };
        if let Device::Cuda(cd) = &dev {
            // SAFETY: as at model load: this test uses the device on one
            // stream from one thread, so no cross-stream events are needed.
            unsafe { cd.disable_event_tracking() };
        }
        let g = graph(&dev)?;
        let input = |i: usize, rows: usize| Tensor::full(i as f32 + 1.0, (rows, 3), &dev);
        let mut held = Vec::new();
        for i in 0..4 {
            held.push(g.run(HashMap::from([("x".to_string(), input(i, 2)?)]))?);
        }
        assert_eq!(g.graph_cache.lock().len(), 1, "the graph was not captured: nothing was tested");
        for (i, outs) in held.iter().enumerate() {
            let x = i as f32 + 1.0;
            let y = outs[0].to_dtype(DType::F32)?.to_vec2::<f32>()?;
            assert_eq!(y, vec![vec![3.0 * x, 4.0 * x, 5.0 * x]; 2], "result {i}");
            assert_eq!(outs[1].to_vec1::<f32>()?, vec![x; 6], "view {i}");
        }
        // Each input shape is a graph of its own: only the latest few stay,
        // and one that was dropped is captured again.
        for rows in (1..8).chain([1, 1]) {
            let out = g.run(HashMap::from([("x".to_string(), input(0, rows)?)]))?;
            assert_eq!(out[0].to_vec2::<f32>()?, vec![vec![3.0, 4.0, 5.0]; rows]);
            assert!(g.graph_cache.lock().len() <= 4);
        }
        Ok(())
    }
}
