//! Work that a traced graph repeats and the native graphs do not: the same
//! value computed in every layer, and heads swapped only to be swapped back.
//! Pure rewriting of any fused graph; values stay the same bit for bit, but
//! for `log(1 + exp(x))`, which gets more exact.

use super::aten_fuse::{aten_op, fold_aliases, permute_dims, rename_inputs};
use super::ops::{AtenArg, Operator};
use super::GraphIr;
use llm_kernel::aten::SYM_SEQ_LEN;
use std::collections::{HashMap, HashSet};

const ALIAS: &str = "aten.alias.default";
const ROPE: &str = "aten._fused_rope_neox_thd.default";

/// Returns the number of ops that went away.
pub(super) fn simplify(ir: &mut GraphIr) -> usize {
    let before = ir.graph.ops.len();
    keep_heads_flat(ir);
    join_softplus(ir);
    share_repeats(ir);
    share_rope_angles(ir);
    fold_aliases(ir);
    drop_unused(ir);
    before.saturating_sub(ir.graph.ops.len())
}

/// An op computed before with the same inputs stands for its repeats.
fn share_repeats(ir: &mut GraphIr) {
    let mut first: HashMap<String, Vec<String>> = HashMap::new();
    let mut same: HashMap<String, String> = HashMap::new();
    for op in &mut ir.graph.ops {
        rename_inputs(op, &same);
        let Operator::Aten { target, args, kwargs, outputs } = &*op else { continue };
        let draws = ["rand", "normal", "bernoulli", "multinomial", "dropout"].iter().any(|t| target.contains(t));
        // The names of the other namespace include recurrences, with a state each.
        if !target.starts_with("aten.") || target == ALIAS || draws || outputs.iter().any(|o| ir.outputs.contains(o)) {
            continue;
        }
        let key = format!("{target} {args:?} {kwargs:?}");
        match first.get(&key) {
            Some(names) if names.len() == outputs.len() => same.extend(outputs.iter().cloned().zip(names.iter().cloned())),
            _ => {
                first.insert(key, outputs.clone());
            }
        }
    }
    // Where an op of a kind that cannot be renamed reads the repeat, it stays.
    let mut read: HashSet<String> = ir.outputs.iter().cloned().collect();
    ir.graph.ops.iter().for_each(|op| read.extend(op.input_names()));
    ir.graph.ops.retain(|op| !op.output_names().iter().all(|o| same.contains_key(o) && !read.contains(o)));
}

/// `log(1 + exp(x))`, which tracing makes of a softplus, as one op. In BF16 the
/// sum drops most digits of a small `exp(x)`; recurrent layers compute from it
/// how fast they forget.
fn join_softplus(ir: &mut GraphIr) {
    let one = |a: &AtenArg| matches!(a, AtenArg::Int(1)) || matches!(a, AtenArg::Float(v) if *v == 1.0);
    // What is `exp(x)`, and what `1 + exp(x)`: the name of `x`.
    let (mut exp, mut plus_one) = (HashMap::new(), HashMap::new());
    for op in &mut ir.graph.ops {
        let Operator::Aten { target, args, kwargs, outputs } = &*op else { continue };
        let ([out], true) = (outputs.as_slice(), kwargs.is_empty()) else { continue };
        let x = match (target.as_str(), args.as_slice()) {
            ("aten.exp.default", [AtenArg::Act(x)]) => {
                exp.insert(out.clone(), x.clone());
                continue;
            }
            ("aten.add.Tensor" | "aten.add.Scalar", [AtenArg::Act(e), n] | [n, AtenArg::Act(e)]) if one(n) => {
                if let Some(x) = exp.get(e) {
                    plus_one.insert(out.clone(), x.clone());
                }
                continue;
            }
            ("aten.log.default", [AtenArg::Act(y)]) => plus_one.get(y),
            ("aten.log1p.default", [AtenArg::Act(y)]) => exp.get(y),
            _ => None,
        };
        if let Some(x) = x {
            *op = aten_op("aten.softplus.default", vec![AtenArg::Act(x.clone())], out.clone());
        }
    }
}

/// The rotation's cos and sin are cut and converted once, not in each layer.
fn share_rope_angles(ir: &mut GraphIr) {
    let mut made: HashMap<String, (String, String)> = HashMap::new();
    let mut ops = Vec::with_capacity(ir.graph.ops.len() + 1);
    for mut op in std::mem::take(&mut ir.graph.ops) {
        if let Operator::Aten { target, args, .. } = &mut op {
            if let (ROPE, [AtenArg::Act(x), AtenArg::Act(cos), AtenArg::Act(sin)]) = (target.as_str(), args.as_mut_slice()) {
                let n = made.len();
                let (c, s) = made.entry(format!("{cos} {sin}")).or_insert_with(|| {
                    let names = (format!("__rope_cos_{n}"), format!("__rope_sin_{n}"));
                    ops.push(Operator::Aten {
                        target: "aten._rope_angles.default".into(),
                        args: [&*x, &*cos, &*sin].map(|a| AtenArg::Act(a.clone())).to_vec(),
                        kwargs: Default::default(),
                        outputs: vec![names.0.clone(), names.1.clone()],
                    });
                    names
                });
                (*cos, *sin) = (c.clone(), s.clone());
            }
        }
        ops.push(op);
    }
    ir.graph.ops = ops;
}

/// An attention's output seen as heads, `[1, SEQ, H, D]`, or `[1, H, SEQ, D]`
/// when `swapped`.
#[derive(Clone)]
struct Heads {
    flat: String,
    dim: i64,
    swapped: bool,
}

/// The output of an attention is flat, `[1, SEQ, H * D]`. Models take it with
/// the heads first, swap them back and flatten it: that is the output itself.
fn keep_heads_flat(ir: &mut GraphIr) {
    let mut flat: HashSet<String> = HashSet::new();
    let mut heads: HashMap<String, Heads> = HashMap::new();
    for op in &mut ir.graph.ops {
        if let Operator::PagedAttention { output, .. } = op {
            flat.insert(output.clone());
            continue;
        }
        if let Some((x, dims, out)) = permute_dims(op) {
            if let (Some(h), true) = (heads.get(&x).cloned(), dims == [0, 2, 1, 3]) {
                heads.insert(out, Heads { swapped: !h.swapped, ..h });
            }
            continue;
        }
        let Operator::Aten { target, args, outputs, .. } = &*op else { continue };
        let [out] = outputs.as_slice() else { continue };
        let copy = ["aten.contiguous.", "aten.clone.", "aten.alias."].iter().any(|t| target.starts_with(t));
        let view = ["aten.view.default", "aten._unsafe_view.default", "aten.reshape.default"].contains(&target.as_str());
        let new = match args.as_slice() {
            [AtenArg::Act(x), ..] if copy => heads.get(x).cloned().map(|h| (out.clone(), h)),
            [AtenArg::Act(x), AtenArg::Ints(d)] if view => match (d.as_slice(), heads.get(x)) {
                (&[1, SYM_SEQ_LEN, _, dim], None) if flat.contains(x) && dim > 0 => {
                    Some((out.clone(), Heads { flat: x.clone(), dim, swapped: false }))
                }
                // The same shape: all sizes but one agree, so that one does too.
                (&[1, SYM_SEQ_LEN, _, dim], Some(h)) if !h.swapped && dim == h.dim => Some((out.clone(), h.clone())),
                (&[1, _, SYM_SEQ_LEN, dim], Some(h)) if h.swapped && dim == h.dim => Some((out.clone(), h.clone())),
                (&[1, SYM_SEQ_LEN, n], Some(h)) if !h.swapped => {
                    let args = vec![AtenArg::Act(h.flat.clone()), AtenArg::Ints(vec![1, SYM_SEQ_LEN, n])];
                    *op = aten_op("aten.view.default", args, out.clone());
                    None
                }
                _ => None,
            },
            _ => None,
        };
        heads.extend(new);
    }
}

/// Removes traced ops that nothing reads.
fn drop_unused(ir: &mut GraphIr) {
    let mut read: HashSet<String> = ir.outputs.iter().cloned().collect();
    let mut kept: Vec<Operator> = Vec::with_capacity(ir.graph.ops.len());
    while let Some(op) = ir.graph.ops.pop() {
        if matches!(op, Operator::Aten { .. }) && !op.output_names().iter().any(|o| read.contains(o)) {
            continue;
        }
        read.extend(op.input_names());
        kept.push(op);
    }
    kept.reverse();
    ir.graph.ops = kept;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::ir::GRAPH_IR_VERSION;
    use crate::graph::ops::ComputeGraph;

    fn act(n: &str) -> AtenArg {
        AtenArg::Act(n.into())
    }

    fn view(x: &str, d: &[i64], out: &str) -> Operator {
        aten_op("aten.view.default", vec![act(x), AtenArg::Ints(d.to_vec())], out.into())
    }

    fn swap(x: &str, out: &str) -> Operator {
        aten_op("aten.permute.default", vec![act(x), AtenArg::Ints(vec![0, 2, 1, 3])], out.into())
    }

    fn simplified(ops: Vec<Operator>, output: &str) -> Vec<Operator> {
        let mut graph = ComputeGraph::new();
        ops.into_iter().for_each(|op| graph.add_op(op));
        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "t".into(),
            task: "causal_lm".into(),
            inputs: vec!["x".into(), "cos".into(), "sin".into()],
            outputs: vec![output.into()],
            meta: Default::default(),
            graph,
        };
        simplify(&mut ir);
        ir.graph.ops
    }

    fn attention() -> Operator {
        let n = || "x".to_string();
        Operator::PagedAttention { q: n(), k: n(), v: n(), mask_inputs: vec![], output: "a".into(), layer_idx: 0, n_heads: 0, n_kv_heads: 0, head_dim: 0 }
    }

    #[test]
    fn a_traced_softplus_is_one_op() {
        let op = |t: &str, args: Vec<AtenArg>, out: &str| aten_op(t, args, out.into());
        let chain = |one: f64| {
            vec![
                op("aten.exp.default", vec![act("x")], "e"),
                op("aten.add.Tensor", vec![act("e"), AtenArg::Float(one)], "s"),
                op("aten.log.default", vec![act("s")], "out"),
            ]
        };
        let ops = simplified(chain(1.0), "out");
        assert!(matches!(ops.as_slice(), [Operator::Aten { target, args, .. }] if target == "aten.softplus.default" && args.len() == 1), "{ops:?}");
        assert_eq!(simplified(chain(2.0), "out").len(), 3);
    }

    #[test]
    fn heads_swapped_back_are_the_flat_output() {
        const S: i64 = SYM_SEQ_LEN;
        let chain = |back: Operator| {
            vec![attention(), view("a", &[1, S, -1, 64], "a4"), swap("a4", "b"), view("b", &[1, 14, S, 64], "c"), back, view("d", &[1, S, -1], "out")]
        };
        let ops = simplified(chain(swap("c", "d")), "out");
        assert_eq!(ops.len(), 2, "{ops:?}");
        assert!(matches!(&ops[1], Operator::Aten { args, .. } if args[0] == act("a")));
        // Flattened while the heads come first: another order of the numbers.
        assert_eq!(simplified(chain(view("c", &[1, 14, S, 64], "d")), "out").len(), 6);
    }

    #[test]
    fn what_layers_share_is_computed_once() {
        let unsqueeze = |x: &str, out: &str| aten_op("aten.unsqueeze.default", vec![act(x), AtenArg::Int(1)], out.into());
        let rope = |x: &str, c: &str, s: &str, out: &str| aten_op(ROPE, vec![act(x), act(c), act(s)], out.into());
        let ops = simplified(
            vec![
                unsqueeze("cos", "c1"),
                unsqueeze("sin", "s1"),
                rope("x", "c1", "s1", "y"),
                unsqueeze("cos", "c2"),
                unsqueeze("sin", "s2"),
                rope("y", "c2", "s2", "out"),
            ],
            "out",
        );
        let names: Vec<&str> = ops.iter().filter_map(|op| if let Operator::Aten { target, .. } = op { Some(target.as_str()) } else { None }).collect();
        assert_eq!(names, ["aten.unsqueeze.default", "aten.unsqueeze.default", "aten._rope_angles.default", ROPE, ROPE]);
        // Two draws are two values.
        let draw = |out: &str| aten_op("aten.rand_like.default", vec![act("x")], out.into());
        let sum = aten_op("aten.add.Tensor", vec![act("r1"), act("r2")], "out".into());
        assert_eq!(simplified(vec![draw("r1"), draw("r2"), sum], "out").len(), 3);
    }
}
