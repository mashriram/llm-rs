//! Generic elementwise fusion over a built `ComputeGraph` (any architecture,
//! native or ATen-IR-derived):
//! - `Activation(gate) -> Mul(_, up)` where the activation output has no other
//!   consumer  =>  `GatedActivation`
//! - `Add(x, y) -> RMSNorm(sum)`  =>  `AddRmsNorm` (keeps the residual sum)
//!
//! Pure graph rewriting: same math, fewer launches and intermediates.

use std::collections::HashMap;

use super::ops::{ComputeGraph, Operator};
use crate::types::HiddenAct;

/// Values the runtime reads by name rather than through an op input: the
/// final logits, and the per-layer output gate PagedAttention applies.
fn read_outside_graph(name: &str) -> bool {
    name == "logits" || name == "raw_logits" || (name.starts_with("layer_") && name.ends_with("_q_gate"))
}

/// Rewrite in place; returns the number of fusions applied.
pub fn fuse_elementwise(graph: &mut ComputeGraph) -> usize {
    if std::env::var("LLM_FUSE_ELEMENTWISE").as_deref() == Ok("0") {
        return 0;
    }
    let mut consumers: HashMap<String, usize> = HashMap::new();
    for op in &graph.ops {
        for n in op.input_names() {
            *consumers.entry(n).or_insert(0) += 1;
        }
        // Values read outside op inputs count as an extra consumer, so they
        // are never fused away.
        for n in op.output_names() {
            if read_outside_graph(&n) {
                *consumers.entry(n).or_insert(0) += 1;
            }
        }
    }
    let ops = std::mem::take(&mut graph.ops);
    let mut removed = vec![false; ops.len()];
    let mut replaced: HashMap<usize, Operator> = HashMap::new();
    let mut fused = 0usize;

    for i in 0..ops.len() {
        if removed[i] || replaced.contains_key(&i) {
            continue;
        }
        match &ops[i] {
            Operator::Activation { input, output, act } if *act != HiddenAct::GeLUExact && consumers.get(output) == Some(&1) => {
                let found = ops.iter().enumerate().skip(i + 1).find_map(|(j, op)| match op {
                    Operator::Mul { lhs, rhs, output: out } if lhs == output || rhs == output => {
                        let up = if lhs == output { rhs.clone() } else { lhs.clone() };
                        Some((j, up, out.clone()))
                    }
                    _ => None,
                });
                if let Some((j, up, out)) = found {
                    if !removed[j] && !replaced.contains_key(&j) && &up != output {
                        removed[i] = true;
                        replaced.insert(j, Operator::GatedActivation { gate: input.clone(), up, act: *act, output: out });
                        fused += 1;
                    }
                }
            }
            Operator::Add { lhs, rhs, output } => {
                let found = ops.iter().enumerate().skip(i + 1).find_map(|(j, op)| match op {
                    Operator::RMSNorm { input, weight, output: out, eps } if input == output => {
                        Some((j, weight.clone(), out.clone(), *eps))
                    }
                    _ => None,
                });
                if let Some((j, weight, out, eps)) = found {
                    if !removed[j] && !replaced.contains_key(&j) {
                        removed[j] = true;
                        replaced.insert(
                            i,
                            Operator::AddRmsNorm {
                                lhs: lhs.clone(),
                                rhs: rhs.clone(),
                                weight,
                                eps,
                                sum_output: output.clone(),
                                output: out,
                            },
                        );
                        fused += 1;
                    }
                }
            }
            _ => {}
        }
    }
    graph.ops = ops
        .into_iter()
        .enumerate()
        .filter_map(|(i, op)| {
            if removed[i] {
                None
            } else {
                Some(replaced.remove(&i).unwrap_or(op))
            }
        })
        .collect();
    fused
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::HiddenAct;

    #[test]
    fn fuses_gated_mlp_and_residual_norm() {
        let mut g = ComputeGraph::new();
        g.add_op(Operator::Add { lhs: "x".into(), rhs: "a".into(), output: "r".into() });
        g.add_op(Operator::RMSNorm { input: "r".into(), weight: "w".into(), output: "n".into(), eps: 1e-6 });
        g.add_op(Operator::MatMul { input: "n".into(), weight: "wg".into(), bias: None, output: "g".into() });
        g.add_op(Operator::MatMul { input: "n".into(), weight: "wu".into(), bias: None, output: "u".into() });
        g.add_op(Operator::Activation { input: "g".into(), output: "ga".into(), act: HiddenAct::SiLU });
        g.add_op(Operator::Mul { lhs: "ga".into(), rhs: "u".into(), output: "m".into() });
        g.add_op(Operator::Add { lhs: "r".into(), rhs: "m".into(), output: "out".into() });
        assert_eq!(fuse_elementwise(&mut g), 2);
        assert!(matches!(&g.ops[0], Operator::AddRmsNorm { sum_output, output, .. } if sum_output == "r" && output == "n"));
        assert!(g.ops.iter().any(|o| matches!(o, Operator::GatedActivation { gate, up, output, .. } if gate == "g" && up == "u" && output == "m")));
        assert!(!g.ops.iter().any(|o| matches!(o, Operator::Activation { .. } | Operator::RMSNorm { .. })));
        assert_eq!(g.ops.len(), 5);
    }

    #[test]
    fn keeps_activation_with_other_consumers() {
        let mut g = ComputeGraph::new();
        g.add_op(Operator::Activation { input: "g".into(), output: "ga".into(), act: HiddenAct::SiLU });
        g.add_op(Operator::Mul { lhs: "ga".into(), rhs: "u".into(), output: "m".into() });
        g.add_op(Operator::Add { lhs: "ga".into(), rhs: "m".into(), output: "o".into() });
        assert_eq!(fuse_elementwise(&mut g), 0);
    }

    #[test]
    fn keeps_activation_read_outside_the_graph() {
        // PagedAttention reads `layer_N_q_gate` by name, not as an op input.
        let mut g = ComputeGraph::new();
        g.add_op(Operator::Activation { input: "g".into(), output: "layer_3_q_gate".into(), act: HiddenAct::SiLU });
        g.add_op(Operator::Mul { lhs: "layer_3_q_gate".into(), rhs: "u".into(), output: "m".into() });
        assert_eq!(fuse_elementwise(&mut g), 0);
    }
}
