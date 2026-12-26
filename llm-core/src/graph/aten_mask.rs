//! The attention masks in graphs of older exporters.
//!
//! `PagedAttention` has its own causal mask and window. What a traced mask
//! means is found by running the ops that make it. Newer exporters say so.

use super::ops::{AtenArg, Operator};
use super::GraphIr;
use crate::backends::aten::execute;
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use std::collections::{HashMap, HashSet};

/// The length the exporter traces with: shapes it could not keep symbolic fit it.
const LEN: usize = 4;
/// Stands in for the real window while the mask runs over `LEN` tokens.
const WINDOW: usize = 2;

/// Gives the attentions of a file by an older exporter the description that
/// [`super::aten_fuse`] reads: `is_causal`, and the `window` of a sliding mask
/// in place of the mask. Fails for any other mask.
pub fn describe_attention(ir: &mut GraphIr) -> Result<()> {
    let mut ops = std::mem::take(&mut ir.graph.ops);
    let producer: HashMap<String, usize> =
        ops.iter().enumerate().flat_map(|(i, op)| op.output_names().into_iter().map(move |n| (n, i))).collect();
    let mut windows: HashMap<String, Option<usize>> = HashMap::new();
    let mut found = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        let Operator::Aten { target, args, kwargs, .. } = op else { continue };
        let attention = target.starts_with("aten.scaled_dot_product_attention") || target.starts_with("aten._scaled_dot_product_");
        if !attention || kwargs.contains_key("head_dim") {
            continue;
        }
        let window = match args.get(3).or_else(|| kwargs.get("attn_mask")) {
            Some(AtenArg::Act(mask)) => match windows.get(mask) {
                Some(w) => *w,
                None => {
                    let w = mask_window(mask, &ops, &producer).context("the traced graph's attention mask")?;
                    windows.insert(mask.clone(), w);
                    w
                }
            },
            // Causal or not is said by its own argument.
            None | Some(AtenArg::None) => continue,
            Some(other) => bail!("the traced graph's attention mask is {other:?}"),
        };
        found.push((i, window));
    }
    for (i, window) in found {
        let Operator::Aten { args, kwargs, .. } = &mut ops[i] else { continue };
        if let Some(scale) = args.get(6).cloned() {
            kwargs.insert("scale".into(), scale);
        }
        args.truncate(3);
        kwargs.remove("attn_mask");
        kwargs.insert("is_causal".into(), AtenArg::Bool(true));
        if let Some(w) = window {
            kwargs.insert("window".into(), AtenArg::Int(w as i64));
        }
    }
    ir.graph.ops = ops;
    Ok(())
}

/// Runs the ops `mask` is made by. `Ok(None)` is a plain causal mask,
/// `Ok(Some(w))` one that lets a token see itself and the `w - 1` before it.
fn mask_window(mask: &str, ops: &[Operator], producer: &HashMap<String, usize>) -> Result<Option<usize>> {
    let mut needed = HashSet::new();
    let mut todo = vec![mask.to_string()];
    while let Some(name) = todo.pop() {
        match producer.get(&name) {
            Some(&i) => {
                if needed.insert(i) {
                    todo.extend(ops[i].input_names());
                }
            }
            None if name == "position_ids" => {}
            None => bail!("it depends on the text ({name})"),
        }
    }
    let mut order: Vec<usize> = needed.into_iter().collect();
    order.sort_unstable();

    let dev = Device::Cpu;
    let mut window = None;
    let mut acts = HashMap::from([("position_ids".to_string(), Tensor::arange(0i64, LEN as i64, &dev)?.unsqueeze(0)?)]);
    for i in order {
        let Operator::Aten { target, args, kwargs, outputs } = &ops[i] else {
            bail!("it is made by {:?}", ops[i]);
        };
        let mut args = args.clone();
        // A window is the only number above one a position is moved by.
        if target.starts_with("aten.sub.") || target.starts_with("aten.add.") {
            for a in args.iter_mut().skip(1) {
                let AtenArg::Int(n) = a else { continue };
                let w = n.unsigned_abs() as usize;
                if w > 1 {
                    if window.is_some_and(|old| old != w) {
                        bail!("it has more than one window");
                    }
                    window = Some(w);
                    *n = n.signum() * WINDOW as i64;
                }
            }
        }
        execute(target, &args, kwargs, outputs, &mut acts, &dev, LEN, |w| bail!("it depends on the weight {w}"))?;
    }

    let m = acts.get(mask).ok_or_else(|| anyhow!("it has no value"))?;
    let additive = m.dtype().is_float();
    let m = m.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if m.is_empty() || m.len() % (LEN * LEN) != 0 {
        bail!("it has {} values for {LEN} tokens", m.len());
    }
    let fits = |w: usize| {
        m.iter().enumerate().all(|(i, &x)| {
            let (row, col) = (i / LEN % LEN, i % LEN);
            let sees = if additive { x == 0.0 } else { x != 0.0 };
            sees == (col <= row && row - col < w)
        })
    };
    match window {
        _ if fits(LEN) => Ok(None),
        Some(w) if fits(WINDOW) => Ok(Some(w)),
        _ => bail!("it is neither causal nor a sliding window"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::ir::GRAPH_IR_VERSION;
    use crate::graph::ops::ComputeGraph;
    use std::collections::BTreeMap;

    fn op(target: &str, args: Vec<AtenArg>, output: &str) -> Operator {
        Operator::Aten { target: target.into(), args, kwargs: BTreeMap::new(), outputs: vec![output.into()] }
    }

    /// Attention as older exporters wrote it, with `col compare row - back`
    /// and `col <= row` as its mask.
    fn described(compare: &str, back: i64) -> Result<BTreeMap<String, AtenArg>> {
        let act = |n: &str| AtenArg::Act(n.into());
        let mut graph = ComputeGraph::new();
        for o in [
            op("aten.unsqueeze.default", vec![act("position_ids"), AtenArg::Int(1)], "col"),
            op("aten.unsqueeze.default", vec![act("position_ids"), AtenArg::Int(2)], "row"),
            op("aten.le.Tensor", vec![act("col"), act("row")], "causal"),
            op("aten.sub.Scalar", vec![act("row"), AtenArg::Int(back)], "first"),
            op(compare, vec![act("col"), act("first")], "recent"),
            op("aten.bitwise_and.Tensor", vec![act("causal"), act("recent")], "both"),
            op("aten.unsqueeze.default", vec![act("both"), AtenArg::Int(1)], "mask"),
            op("aten.scaled_dot_product_attention.default", vec![act("q"), act("k"), act("v"), act("mask")], "y"),
        ] {
            graph.add_op(o);
        }
        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "test_arch".into(),
            task: "causal_lm".into(),
            inputs: vec!["position_ids".into()],
            outputs: vec!["y".into()],
            meta: Default::default(),
            graph,
        };
        describe_attention(&mut ir)?;
        match ir.graph.ops.pop() {
            Some(Operator::Aten { args, kwargs, .. }) => {
                assert_eq!(args.len(), 3, "the mask is gone");
                Ok(kwargs)
            }
            other => bail!("{other:?}"),
        }
    }

    #[test]
    fn reads_the_window_of_an_old_mask() -> Result<()> {
        let sliding = described("aten.gt.Tensor", 4096)?;
        assert_eq!((sliding.get("is_causal"), sliding.get("window")), (Some(&AtenArg::Bool(true)), Some(&AtenArg::Int(4096))));
        // Sees all but the latest tokens: nothing the engine has.
        let e = described("aten.lt.Tensor", 4096).unwrap_err();
        assert!(format!("{e:#}").contains("neither causal nor a sliding window"), "{e:#}");
        Ok(())
    }
}
