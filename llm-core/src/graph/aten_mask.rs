//! What a traced attention does besides `softmax(q k) v`: its mask and scale.
//!
//! The fusion pass (`aten_fuse`) replaces `scaled_dot_product_attention` by
//! `PagedAttention`, which has its own causal mask, window and scale. Here the
//! traced ones are compared with those first: the mask by running the ops that
//! make it, the scale by moving any difference into the queries.

use super::ops::{AtenArg, Operator};
use super::GraphIr;
use crate::backends::aten::execute;
use crate::types::ModelMeta;
use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use std::collections::{HashMap, HashSet};

/// The length the exporter traces with: shapes it could not keep symbolic fit it.
const LEN: usize = 4;
/// Stands in for the real window while the mask runs over `LEN` tokens.
const WINDOW: usize = 2;

/// Fails when the engine's attention would not see the tokens the traced one
/// does; otherwise makes the scales agree.
pub fn match_attention(ir: &mut GraphIr, meta: &ModelMeta) -> Result<()> {
    let ops = std::mem::take(&mut ir.graph.ops);
    let producer: HashMap<String, usize> =
        ops.iter().enumerate().flat_map(|(i, op)| op.output_names().into_iter().map(move |n| (n, i))).collect();
    let mut windows: HashMap<String, Option<usize>> = HashMap::new();
    let mut layer = 0;
    let mut out = Vec::with_capacity(ops.len());
    for op in &ops {
        let Operator::Aten { target, args, kwargs, outputs } = op else {
            out.push(op.clone());
            continue;
        };
        let attention = target.starts_with("aten.scaled_dot_product_attention") || target.starts_with("aten._scaled_dot_product_");
        if !attention || args.len() < 3 {
            out.push(op.clone());
            continue;
        }
        let causal = matches!(args.get(5).or_else(|| kwargs.get("is_causal")), Some(AtenArg::Bool(true)));
        let traced = match args.get(3).or_else(|| kwargs.get("attn_mask")) {
            Some(AtenArg::Act(mask)) => match windows.get(mask) {
                Some(w) => *w,
                None => {
                    let w = mask_window(mask, &ops, &producer).with_context(|| format!("attention mask of layer {layer}"))?;
                    windows.insert(mask.clone(), w);
                    w
                }
            },
            None | Some(AtenArg::None) if causal => None,
            None | Some(AtenArg::None) => bail!("layer {layer} attends to later tokens too: an encoder, which generates no text"),
            Some(other) => bail!("attention mask of layer {layer} is {other:?}"),
        };
        let ours = meta.get_sliding_window_len(layer);
        if traced != ours {
            bail!("layer {layer} attends to {}, config.json says {}", tokens(traced), tokens(ours));
        }

        let head_scale = (meta.get_head_dim(layer) as f64).powf(-0.5);
        let traced = match args.get(6).or_else(|| kwargs.get("scale")) {
            Some(AtenArg::Float(s)) => *s,
            Some(AtenArg::Int(s)) => *s as f64,
            _ => head_scale,
        };
        let ours = match meta.attention_scale {
            Some(s) => s.into(),
            None if meta.ple_dim.is_some() => 1.0,
            None => head_scale,
        };
        layer += 1;
        let mut args = args.clone();
        if (traced / ours - 1.0).abs() > 1e-6 {
            let scaled = format!("{}_scaled_q", outputs.first().map_or("", |o| o.as_str()));
            let q = std::mem::replace(&mut args[0], AtenArg::Act(scaled.clone()));
            out.push(Operator::Aten {
                target: "aten.mul.Tensor".into(),
                args: vec![q, AtenArg::Float(traced / ours)],
                kwargs: Default::default(),
                outputs: vec![scaled],
            });
        }
        out.push(Operator::Aten { target: target.clone(), args, kwargs: kwargs.clone(), outputs: outputs.clone() });
    }
    ir.graph.ops = out;
    Ok(())
}

fn tokens(window: Option<usize>) -> String {
    window.map_or("all earlier tokens".into(), |w| format!("the last {w} tokens"))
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
