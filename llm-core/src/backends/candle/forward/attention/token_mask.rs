//! Masks that a traced model computes from its tokens ([`TokenMask`]).

use super::super::super::*;
use super::super::step::Step;
use super::LayerAttn;
use crate::graph::ops::AtenArg;
use crate::graph::{TokenMask, SYM_KEY_LEN};

impl CandleBackend {
    /// For each sequence of the step, what to add to its scores: `[heads or 1,
    /// queries, keys]`. `inputs` name the values of `mask`'s queries, then of
    /// its keys; the latter are stored beside the layer's K and V.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn token_masks_of_step(
        &self,
        st: &Step<'_>,
        ctx: &ExecContext,
        store: &mut HashMap<(usize, BlockId), BlockData>,
        la: &LayerAttn<'_>,
        mask: &TokenMask,
        inputs: &[String],
        dev: &Device,
    ) -> Result<Vec<Tensor>> {
        let Step { batch, meta, kv_cache, .. } = *st;
        let (queries, keys) = inputs.split_at(mask.query_axes.len());
        let tokens = batch.cu_seqlens.last().copied().unwrap_or(0) as usize;

        // The key inputs of a token side by side as one row, kept as if they
        // were K and V of a layer of its own with one head.
        let (mut rows, mut shapes) = (Vec::new(), Vec::new());
        for (name, &axis) in keys.iter().zip(&mask.key_axes) {
            let by_token = to_front(&ctx.get(name)?, axis)?;
            let rest = by_token.dims()[1..].to_vec();
            rows.push(by_token.reshape((tokens, rest.iter().product::<usize>()))?.to_dtype(self.compute_dtype)?);
            shapes.push((rest, axis));
        }
        let width: usize = shapes.iter().map(|(rest, _)| rest.iter().product::<usize>()).sum();
        let mut histories = Vec::new();
        if width > 0 {
            let half = width.div_ceil(2);
            if width % 2 == 1 {
                rows.push(Tensor::zeros((tokens, 1), self.compute_dtype, dev)?);
            }
            let rows = Tensor::cat(&rows, 1)?;
            let of = |from: usize| -> Result<Tensor> { Ok(rows.narrow(1, from, half)?.contiguous()?.reshape((1, tokens, 1, half))?) };
            let (a, b) = (of(0)?, of(half)?);
            let own = meta.n_layers + la.layer_idx;
            let kept = LayerAttn {
                layer_idx: own,
                src_layer: own,
                is_shared: false,
                quantized: false,
                n_heads: 1,
                n_kv_heads: 1,
                head_dim: half,
                window_len: None,
                softmax_scale: 1.0,
                softcap: None,
                sinks: &[],
                slopes: &[],
                chunk: None,
            };
            self.write_kv_blocks(store, &kept, batch, kv_cache, &a, &b, dev)?;
            histories = self.fetch_histories(store, &kept, batch, kv_cache, Some((&a, &b)))?;
        }

        let mut out = Vec::with_capacity(batch.seq_ids.len());
        for (i, &seq) in batch.seq_ids.iter().enumerate() {
            let start = batch.cu_seqlens[i] as usize;
            let n_queries = batch.cu_seqlens[i + 1] as usize - start;
            let n_keys = kv_cache.get_seq_len(seq) + n_queries;
            let mut env = HashMap::new();
            for (name, &axis) in queries.iter().zip(&mask.query_axes) {
                env.insert(name.clone(), ctx.get(name)?.narrow(axis, start, n_queries)?.contiguous()?);
            }
            if let Some((a, b, _)) = histories.get(i) {
                let rows = Tensor::cat(&[a.flatten_from(1)?, b.flatten_from(1)?], 1)?;
                let mut from = 0;
                for (name, (rest, axis)) in keys.iter().zip(&shapes) {
                    let n: usize = rest.iter().product();
                    let t = rows.narrow(1, from, n)?.contiguous()?;
                    let dims: Vec<usize> = std::iter::once(n_keys).chain(rest.iter().copied()).collect();
                    env.insert(name.clone(), from_front(&t.reshape(dims)?, *axis)?);
                    from += n;
                }
            }
            let mut weights = HashMap::new();
            run(&mask.ops, &mut env, n_queries, n_keys, dev, |w| self.get_weight(w, &mut weights)?.to_device(dev).map_err(Into::into))?;
            let m = env.remove(&mask.output).ok_or_else(|| anyhow!("the mask of layer {} was not computed", la.layer_idx))?;
            let heads = m.elem_count() / (n_queries * n_keys).max(1);
            let m = m.reshape((heads, n_queries, n_keys))?;
            out.push(if mask.is_bool {
                let (zero, hidden) = (Tensor::zeros(m.dims(), DType::F32, dev)?, Tensor::full(f32::NEG_INFINITY, m.dims(), dev)?);
                m.to_dtype(DType::U8)?.where_cond(&zero, &hidden)?
            } else {
                m.to_dtype(DType::F32)?
            });
        }
        Ok(out)
    }
}

/// `t` with its dimension `axis` first.
fn to_front(t: &Tensor, axis: usize) -> Result<Tensor> {
    let mut order: Vec<usize> = (0..t.rank()).filter(|&d| d != axis).collect();
    order.insert(0, axis);
    Ok(t.permute(order)?.contiguous()?)
}

/// The inverse of [`to_front`].
fn from_front(t: &Tensor, axis: usize) -> Result<Tensor> {
    let mut order: Vec<usize> = (1..t.rank()).collect();
    order.insert(axis, 0);
    Ok(t.permute(order)?.contiguous()?)
}

/// Runs the ops of a [`TokenMask`] over the values in `env`.
fn run(
    ops: &[Operator],
    env: &mut HashMap<String, Tensor>,
    n_queries: usize,
    n_keys: usize,
    dev: &Device,
    mut weight: impl FnMut(&str) -> Result<Tensor>,
) -> Result<()> {
    let sized = |a: &AtenArg| match a {
        AtenArg::Int(SYM_KEY_LEN) => AtenArg::Int(n_keys as i64),
        AtenArg::Ints(v) => AtenArg::Ints(v.iter().map(|&x| if x == SYM_KEY_LEN { n_keys as i64 } else { x }).collect()),
        other => other.clone(),
    };
    for op in ops {
        let Operator::Aten { target, args, kwargs, outputs } = op else { bail!("a mask computed from the tokens holds {op:?}") };
        let mut args: Vec<AtenArg> = args.iter().map(sized).collect();
        if target == "llm.causal_mask.default" {
            let (Some(AtenArg::Ints(shape)), Some(out)) = (args.first(), outputs.first()) else { bail!("{target}: bad arguments {args:?}") };
            let shape: Vec<usize> = shape.iter().map(|&d| if d == crate::backends::aten::SYM_SEQ_LEN { n_queries } else { d as usize }).collect();
            env.insert(out.clone(), causal_mask(kwargs, n_queries, n_keys, dev)?.broadcast_as(shape)?.contiguous()?);
            continue;
        }
        // "The k best, or all when there are fewer."
        if target == "aten.topk.default" {
            if let (Some(AtenArg::Act(x)), Some(&AtenArg::Int(k))) = (args.first(), args.get(1)) {
                let x = env.get(x).ok_or_else(|| anyhow!("{target}: `{x}` was not computed"))?;
                let dim = match args.get(2) {
                    Some(&AtenArg::Int(d)) if d >= 0 => d as usize,
                    Some(&AtenArg::Int(d)) => (x.rank() as i64 + d) as usize,
                    _ => x.rank() - 1,
                };
                args[1] = AtenArg::Int(k.min(x.dim(dim)? as i64));
            }
        }
        crate::backends::aten::execute(target, &args, kwargs, outputs, env, dev, n_queries, &mut weight).with_context(|| format!("in a mask computed from the tokens: {target}"))?;
    }
    Ok(())
}

/// `[queries, keys]`: `on` where a query (the last ones) sees a key, else `off`.
fn causal_mask(kwargs: &std::collections::BTreeMap<String, AtenArg>, n_queries: usize, n_keys: usize, dev: &Device) -> Result<Tensor> {
    let size = |name: &str| match kwargs.get(name) {
        None => Ok(None),
        Some(&AtenArg::Int(n)) if n > 0 => Ok(Some(n as usize)),
        Some(other) => Err(anyhow!("causal mask with {name} = {other:?}")),
    };
    let (window, chunk) = (size("window")?, size("chunk")?);
    let sees = |q: usize, k: usize| k <= q && window.is_none_or(|w| q - k < w) && chunk.is_none_or(|c| q / c == k / c);
    let first = n_keys - n_queries;
    let cells = move || (first..n_keys).flat_map(move |q| (0..n_keys).map(move |k| (q, k)));
    match (kwargs.get("on"), kwargs.get("off")) {
        (Some(&AtenArg::Bool(on)), Some(&AtenArg::Bool(off))) => {
            let v: Vec<u8> = cells().map(|(q, k)| u8::from(if sees(q, k) { on } else { off })).collect();
            Ok(Tensor::from_vec(v, (n_queries, n_keys), dev)?)
        }
        (Some(&AtenArg::Float(on)), Some(&AtenArg::Float(off))) => {
            let v: Vec<f32> = cells().map(|(q, k)| if sees(q, k) { on as f32 } else { off as f32 }).collect();
            Ok(Tensor::from_vec(v, (n_queries, n_keys), dev)?)
        }
        other => bail!("causal mask with values {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(target: &str, args: Vec<AtenArg>, kwargs: &[(&str, AtenArg)], out: &str) -> Operator {
        Operator::Aten { target: target.into(), args, kwargs: kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(), outputs: vec![out.into()] }
    }

    /// The last queries alone get the rows that they have in the whole text.
    #[test]
    fn few_queries_see_what_they_see_in_the_whole_text() -> Result<()> {
        let act = |n: &str| AtenArg::Act(n.into());
        let shape = AtenArg::Ints(vec![crate::backends::aten::SYM_SEQ_LEN, SYM_KEY_LEN]);
        let mut top = op("aten.topk.default", vec![act("seen"), AtenArg::Int(3)], &[], "best");
        if let Operator::Aten { outputs, .. } = &mut top {
            outputs.push("at".into());
        }
        let ops = [
            op("aten.mm.default", vec![act("q"), act("k")], &[], "scores"),
            op("llm.causal_mask.default", vec![shape.clone()], &[("on", AtenArg::Float(0.0)), ("off", AtenArg::Float(f64::NEG_INFINITY)), ("window", AtenArg::Int(5))], "past"),
            op("aten.add.Tensor", vec![act("scores"), act("past")], &[], "seen"),
            top,
            op("aten.full.default", vec![shape, AtenArg::Float(0.0)], &[], "none"),
            op("aten.scatter.value", vec![act("none"), AtenArg::Int(-1), act("at"), AtenArg::Float(1.0)], &[], "mask"),
        ];
        let (n, dev) = (9usize, Device::Cpu);
        let q = Tensor::from_vec((0..n * 4).map(|i| ((i * 37 % 19) as f32).sin()).collect::<Vec<_>>(), (n, 4), &dev)?;
        let k = Tensor::from_vec((0..n * 4).map(|i| ((i * 53 % 23) as f32).cos()).collect::<Vec<_>>(), (4, n), &dev)?;
        let mask = |queries: usize, keys: usize| -> Result<Vec<Vec<f32>>> {
            let mut env = HashMap::from([("q".to_string(), q.narrow(0, keys - queries, queries)?), ("k".to_string(), k.narrow(1, 0, keys)?.contiguous()?)]);
            run(&ops, &mut env, queries, keys, &dev, |w| bail!("no weight {w}"))?;
            Ok(env["mask"].to_vec2()?)
        };
        let whole = mask(n, n)?;
        assert_eq!(whole[8].iter().sum::<f32>(), 3.0);
        assert!(whole[8][..4].iter().all(|&x| x == 0.0), "a key before the window");
        assert_eq!(mask(2, n)?, whole[7..]);
        // Fewer keys than it picks.
        assert_eq!(mask(1, 2)?, [[1.0, 1.0]]);
        Ok(())
    }
}
