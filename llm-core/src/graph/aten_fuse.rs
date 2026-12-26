//! Generic, model-agnostic pattern-matching fusion pass for Hugging Face ATen IR graphs.
//!
//! Turns any `torch.export`-ed CausalLM (`scripts/export_aten_ir.py text`) into our
//! fast fused serving runtime with ZERO per-model Rust code:
//!
//! 1. **SDPA → `Operator::PagedAttention` + GQA `repeat_kv` unwrap**:
//!    Rewrites every `aten.scaled_dot_product_attention.default` (and `_scaled_dot_product_*`)
//!    into `Operator::PagedAttention`, unwrapping any preceding `unsqueeze(2) -> expand -> [clone] -> view`
//!    GQA repeat so the KV cache stores `n_kv_heads` directly and uses `flash_attn_varlen_paged` +
//!    continuous batching + CUDA graphs automatically.
//! 2. **Linear (`aten.mm` / `aten.addmm` + `permute([1, 0])`) → `Operator::MatMul`**:
//!    Routes every linear projection through our pre-transposed BF16 Tensor-Core GEMM / `QMatMul`
//!    path and unlocks last-token prefill slicing on `lm_head`.
//! 3. **Embedding (`aten.embedding.default(W, input_ids)`) → `Operator::Embed`**:
//!    Preserves CPU-offload / VRAM-budget placement and `embed_on_gpu` CUDA-graph checks.
//! 4. **Dead-Code Elimination (DCE)**:
//!    Walks backwards from `ir.outputs` (`["logits"]`), stripping all causal-mask construction ops
//!    (`cumsum`, `arange`, `ne`, `eq`, `le`, `bitwise_and`, `index`), unused GQA repeats, and
//!    unused weight transposes.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{anyhow, bail, Result};

use crate::backends::aten::SYM_SEQ_LEN;
use crate::graph::ir::GraphIr;
use crate::graph::ops::{AtenArg, Operator};
use crate::types::{HiddenAct, ModelMeta, TracedAttention};

/// Summary of rewrites performed by `fuse_causal_lm`, including observability
/// over any remaining unfused `Operator::Aten` targets.
#[derive(Debug, Default, Clone)]
pub struct FuseStats {
    pub sdpa_fused: usize,
    pub matmul_fused: usize,
    pub embed_fused: usize,
    pub rmsnorm_fused: usize,
    pub layernorm_fused: usize,
    pub silu_fused: usize,
    pub gelu_fused: usize,
    pub rope_fused: usize,
    pub ops_before: usize,
    pub ops_after: usize,
    /// Counts of remaining unfused ATen op targets after fusion + DCE.
    pub unfused_aten_counts: BTreeMap<String, usize>,
    /// `aten.alias`-style identity ops copy-propagated away.
    /// Permute round-trips (and permute-wrapped RoPE) removed.
    pub permutes_folded: usize,
    pub aliases_folded: usize,
    /// Ops removed because their value exists already ([`super::aten_simplify`]).
    pub simplified: usize,
    /// Stateful SSM primitives (`llm::causal_conv1d`, `llm::gated_delta_rule`)
    /// mapped to state-pool-backed operators.
    pub ssm_primitives_fused: usize,
    /// What each `PagedAttention` has to compute, in the order of `layer_idx`.
    pub attention: Vec<TracedAttention>,
    /// By layer, the masks that are computed from the tokens.
    pub token_masks: HashMap<usize, crate::graph::TokenMask>,
}

pub(super) fn aten_op(target: &str, args: Vec<AtenArg>, output: String) -> Operator {
    Operator::Aten {
        target: target.to_string(),
        args,
        kwargs: BTreeMap::new(),
        outputs: vec![output],
    }
}

/// If `name` is the output of a standard HF GQA `repeat_kv` chain
/// (`unsqueeze(2) -> expand -> [clone] -> view`), return the original `[B, H_kv, S, D]`
/// activation name so `PagedAttention` stores `H_kv` heads instead of `H_q` heads.
fn unwrap_repeat_kv(
    name: &str,
    ops: &[Operator],
    producer: &HashMap<String, usize>,
) -> String {
    let Some(&v_idx) = producer.get(name) else {
        return name.to_string();
    };
    let Operator::Aten { target: vt, args: va, .. } = &ops[v_idx] else {
        return name.to_string();
    };
    if vt != "aten.view.default" && vt != "aten._unsafe_view.default" && vt != "aten.reshape.default" {
        return name.to_string();
    }
    let Some(AtenArg::Act(first_arg)) = va.first() else {
        return name.to_string();
    };
    let mut cur = first_arg.as_str();
    // Optional `aten.clone.default`
    if let Some(&c_idx) = producer.get(cur) {
        if let Operator::Aten { target, args, .. } = &ops[c_idx] {
            if target == "aten.clone.default" {
                if let Some(AtenArg::Act(prev)) = args.first() {
                    cur = prev.as_str();
                }
            }
        }
    }
    // `aten.expand.default(u, [1, H_kv, G, S, D])`
    let Some(&e_idx) = producer.get(cur) else {
        return name.to_string();
    };
    let Operator::Aten { target: et, args: ea, .. } = &ops[e_idx] else {
        return name.to_string();
    };
    if et != "aten.expand.default" {
        return name.to_string();
    }
    let Some(AtenArg::Act(u_name)) = ea.first() else {
        return name.to_string();
    };
    // `aten.unsqueeze.default(orig_kv, 2)`
    let Some(&u_idx) = producer.get(u_name) else {
        return name.to_string();
    };
    let Operator::Aten { target: ut, args: ua, .. } = &ops[u_idx] else {
        return name.to_string();
    };
    if ut != "aten.unsqueeze.default" {
        return name.to_string();
    }
    let (Some(AtenArg::Act(orig_kv)), Some(AtenArg::Int(2))) = (ua.first(), ua.get(1)) else {
        return name.to_string();
    };
    orig_kv.clone()
}

/// If `act_name` is produced by `aten.permute.default(Weight(w), [1, 0])`,
/// `aten.transpose.int(Weight(w), 0, 1 | 1, 0)`, or `aten.t.default(Weight(w))`,
/// return `Some(w)`.
fn match_transposed_weight(
    act_name: &str,
    ops: &[Operator],
    producer: &HashMap<String, usize>,
) -> Option<String> {
    let &idx = producer.get(act_name)?;
    let Operator::Aten { target, args, .. } = &ops[idx] else {
        return None;
    };
    match target.as_str() {
        "aten.t.default" => match args.first() {
            Some(AtenArg::Weight(w)) => Some(w.clone()),
            _ => None,
        },
        "aten.permute.default" => match (args.first(), args.get(1)) {
            (Some(AtenArg::Weight(w)), Some(AtenArg::Ints(dims))) if dims == &[1, 0] => {
                Some(w.clone())
            }
            _ => None,
        },
        "aten.transpose.int" => match (args.first(), args.get(1), args.get(2)) {
            (Some(AtenArg::Weight(w)), Some(AtenArg::Int(0)), Some(AtenArg::Int(1)))
            | (Some(AtenArg::Weight(w)), Some(AtenArg::Int(1)), Some(AtenArg::Int(0))) => {
                Some(w.clone())
            }
            _ => None,
        },
        _ => None,
    }
}

fn unwrap_to_copy<'a>(
    name: &'a str,
    ops: &'a [Operator],
    producer: &HashMap<String, usize>,
) -> &'a str {
    if let Some(&idx) = producer.get(name) {
        if let Operator::Aten { target, args, .. } = &ops[idx] {
            if target == "aten._to_copy.default" {
                if let Some(AtenArg::Act(prev)) = args.first() {
                    return prev.as_str();
                }
            }
        }
    }
    name
}

/// Match `mul(Weight(w), [_to_copy](mul(x, rsqrt(add(mean(pow(x, 2), [-1], true), eps)))))`
/// -> `(orig_input, weight, eps)`.
fn match_rmsnorm(
    args: &[AtenArg],
    ops: &[Operator],
    producer: &HashMap<String, usize>,
) -> Option<(String, String, f32)> {
    let (w, mul_act) = match (args.first(), args.get(1)) {
        (Some(AtenArg::Weight(w)), Some(AtenArg::Act(a))) => (w.clone(), a.as_str()),
        (Some(AtenArg::Act(a)), Some(AtenArg::Weight(w))) => (w.clone(), a.as_str()),
        _ => return None,
    };
    let mul_act = unwrap_to_copy(mul_act, ops, producer);
    let &m_idx = producer.get(mul_act)?;
    let Operator::Aten { target: mt, args: ma, .. } = &ops[m_idx] else {
        return None;
    };
    if mt != "aten.mul.Tensor" {
        return None;
    }
    let (Some(AtenArg::Act(a0)), Some(AtenArg::Act(a1))) = (ma.first(), ma.get(1)) else {
        return None;
    };
    // Try both operand orders `(x, rsqrt)` and `(rsqrt, x)`.
    let try_order = |x_name: &str, r_name: &str| -> Option<(String, f32)> {
        let &r_idx = producer.get(r_name)?;
        let Operator::Aten { target: rt, args: ra, .. } = &ops[r_idx] else {
            return None;
        };
        // `rsqrt(v)` or the equivalent `pow(v, -0.5)` some exporters emit.
        let is_rsqrt = rt == "aten.rsqrt.default"
            || (rt == "aten.pow.Tensor_Scalar"
                && matches!(ra.get(1), Some(AtenArg::Float(e)) if (*e + 0.5).abs() < 1e-9));
        if !is_rsqrt {
            return None;
        }
        let Some(AtenArg::Act(add_name)) = ra.first() else {
            return None;
        };
        let &add_idx = producer.get(add_name)?;
        let Operator::Aten { target: at, args: aa, .. } = &ops[add_idx] else {
            return None;
        };
        if at != "aten.add.Tensor" {
            return None;
        }
        let (mean_name, eps) = match (aa.first(), aa.get(1)) {
            (Some(AtenArg::Act(m)), Some(AtenArg::Float(e))) => (m.as_str(), *e as f32),
            (Some(AtenArg::Float(e)), Some(AtenArg::Act(m))) => (m.as_str(), *e as f32),
            _ => return None,
        };
        let &mn_idx = producer.get(mean_name)?;
        let Operator::Aten { target: mnt, args: mna, .. } = &ops[mn_idx] else {
            return None;
        };
        if mnt != "aten.mean.dim" {
            return None;
        }
        let (Some(AtenArg::Act(pow_name)), Some(AtenArg::Ints(dims)), Some(AtenArg::Bool(true))) =
            (mna.first(), mna.get(1), mna.get(2))
        else {
            return None;
        };
        if dims != &[-1] {
            return None;
        }
        let &p_idx = producer.get(pow_name)?;
        let Operator::Aten { target: pt, args: pa, .. } = &ops[p_idx] else {
            return None;
        };
        let sq_in = match pt.as_str() {
            "aten.pow.Tensor_Scalar" => match (pa.first(), pa.get(1)) {
                (Some(AtenArg::Act(s)), Some(AtenArg::Int(2))) => s.as_str(),
                (Some(AtenArg::Act(s)), Some(AtenArg::Float(f))) if (*f - 2.0).abs() < 1e-6 => s.as_str(),
                _ => return None,
            },
            "aten.mul.Tensor" => match (pa.first(), pa.get(1)) {
                (Some(AtenArg::Act(s0)), Some(AtenArg::Act(s1))) if s0 == s1 => s0.as_str(),
                _ => return None,
            },
            _ => return None,
        };
        if sq_in != x_name {
            return None;
        }
        Some((unwrap_to_copy(x_name, ops, producer).to_string(), eps))
    };

    let (x_orig, eps) = try_order(a0, a1).or_else(|| try_order(a1, a0))?;
    Some((x_orig, w, eps))
}

/// Match `mul(x, sigmoid(x))` or `mul(sigmoid(x), x)` -> `x`.
fn match_silu(
    args: &[AtenArg],
    ops: &[Operator],
    producer: &HashMap<String, usize>,
) -> Option<String> {
    let (Some(AtenArg::Act(a0)), Some(AtenArg::Act(a1))) = (args.first(), args.get(1)) else {
        return None;
    };
    let is_sig_of = |sig_name: &str, x_name: &str| -> bool {
        let Some(&idx) = producer.get(sig_name) else {
            return false;
        };
        matches!(
            &ops[idx],
            Operator::Aten { target, args, .. }
                if target == "aten.sigmoid.default"
                    && matches!(args.first(), Some(AtenArg::Act(s)) if s == x_name)
        )
    };
    if is_sig_of(a1, a0) {
        Some(a0.clone())
    } else if is_sig_of(a0, a1) {
        Some(a1.clone())
    } else {
        None
    }
}

/// Match HF NeoX `rotate_half` RoPE:
///   `add(mul(x, cos), mul(cat([neg(slice(x, dim, half, end)), slice(x, dim, 0, half)], -1|3), sin))`
/// (in any commutative order of `add` or `mul`).
/// Returns `Some((x, cos, sin))` so it can be fused into `aten._fused_rope_neox.default`.
fn match_neox_rope(
    args: &[AtenArg],
    ops: &[Operator],
    producer: &HashMap<String, usize>,
) -> Option<(String, String, String)> {
    let (Some(AtenArg::Act(lhs)), Some(AtenArg::Act(rhs))) = (args.first(), args.get(1)) else {
        return None;
    };

    let get_mul_pair = |name: &str| -> Option<(&str, &str)> {
        let &idx = producer.get(name)?;
        let Operator::Aten { target, args, .. } = &ops[idx] else {
            return None;
        };
        if target != "aten.mul.Tensor" {
            return None;
        }
        match (args.first(), args.get(1)) {
            (Some(AtenArg::Act(a)), Some(AtenArg::Act(b))) => Some((a.as_str(), b.as_str())),
            _ => None,
        }
    };

    // Check if `cat_name` is `cat([neg(slice(x, d, half, end)), slice(x, d, 0, half)], -1|3)`
    // and return `Some(x)`.
    let match_rotate_half = |cat_name: &str| -> Option<&str> {
        let &c_idx = producer.get(cat_name)?;
        let Operator::Aten { target, args, .. } = &ops[c_idx] else {
            return None;
        };
        if target != "aten.cat.default" {
            return None;
        }
        let dim = match args.get(1) {
            Some(AtenArg::Int(d)) => *d,
            _ => return None,
        };
        if dim != -1 && dim != 3 {
            return None;
        }
        let Some(AtenArg::Acts(items)) = args.first() else {
            return None;
        };
        if items.len() != 2 {
            return None;
        }
        let (AtenArg::Act(neg_name), AtenArg::Act(first_half_name)) = (&items[0], &items[1]) else {
            return None;
        };
        // neg(second_half)
        let &n_idx = producer.get(neg_name.as_str())?;
        let Operator::Aten { target: nt, args: na, .. } = &ops[n_idx] else {
            return None;
        };
        if nt != "aten.neg.default" {
            return None;
        }
        let Some(AtenArg::Act(second_half_name)) = na.first() else {
            return None;
        };
        // slice(x, d, 0, half)
        let parse_slice = |s_name: &str| -> Option<(&str, i64, i64, i64)> {
            let &s_idx = producer.get(s_name)?;
            let Operator::Aten { target: st, args: sa, .. } = &ops[s_idx] else {
                return None;
            };
            if st != "aten.slice.Tensor" {
                return None;
            }
            match (sa.first(), sa.get(1), sa.get(2), sa.get(3)) {
                (
                    Some(AtenArg::Act(src)),
                    Some(AtenArg::Int(sd)),
                    Some(AtenArg::Int(start)),
                    Some(AtenArg::Int(end)),
                ) => Some((src.as_str(), *sd, *start, *end)),
                _ => None,
            }
        };
        let (x1, d1, st1, en1) = parse_slice(first_half_name.as_str())?;
        let (x2, d2, st2, en2) = parse_slice(second_half_name.as_str())?;
        if x1 != x2 || d1 != d2 || (d1 != -1 && d1 != 3) {
            return None;
        }
        if st1 != 0 || en1 <= 0 || st2 != en1 {
            return None;
        }
        if en2 != i64::MAX && en2 != en1 * 2 {
            return None;
        }
        Some(x1)
    };

    let (l0, l1) = get_mul_pair(lhs)?;
    let (r0, r1) = get_mul_pair(rhs)?;

    // Try (lhs = x * cos, rhs = rot(x) * sin) and swapped.
    let try_match = |xc: (&str, &str), rs: (&str, &str)| -> Option<(String, String, String)> {
        let (rot_x, sin_name) = if let Some(rx) = match_rotate_half(rs.0) {
            (rx, rs.1)
        } else if let Some(rx) = match_rotate_half(rs.1) {
            (rx, rs.0)
        } else {
            return None;
        };
        let cos_name = if xc.0 == rot_x {
            xc.1
        } else if xc.1 == rot_x {
            xc.0
        } else {
            return None;
        };
        Some((rot_x.to_string(), cos_name.to_string(), sin_name.to_string()))
    };

    try_match((l0, l1), (r0, r1)).or_else(|| try_match((r0, r1), (l0, l1)))
}

/// If `name` is produced by `aten.view.default(x3d, [SYM_SEQ_LEN, k])` (2D flatten
/// of `[1, S, K]` -> `[S, K]`), return `Some(x3d)` so `Operator::MatMul` can consume
/// the 3D tensor directly without redundant view ops.
fn unwrap_2d_flatten(
    name: &str,
    ops: &[Operator],
    producer: &HashMap<String, usize>,
) -> Option<String> {
    let &idx = producer.get(name)?;
    let Operator::Aten { target, args, .. } = &ops[idx] else {
        return None;
    };
    if target != "aten.view.default" && target != "aten._unsafe_view.default" && target != "aten.reshape.default" {
        return None;
    }
    match (args.first(), args.get(1)) {
        (Some(AtenArg::Act(x3d)), Some(AtenArg::Ints(dims)))
            if dims.len() == 2 && dims[0] == SYM_SEQ_LEN && dims[1] > 0 =>
        {
            Some(x3d.clone())
        }
        _ => None,
    }
}

/// Fuse an ATen-based `causal_lm` `GraphIr` into `PagedAttention`, `MatMul`, `Embed`,
/// `RMSNorm`, `Activation(SiLU)`, and run dead-code elimination.
///
/// Fails for an attention that `PagedAttention` does not compute exactly.
pub fn fuse_causal_lm(ir: &mut GraphIr, meta: &ModelMeta) -> Result<FuseStats> {
    fuse_causal_lm_with_head_dim(ir, |layer_idx| meta.get_head_dim(layer_idx))
}

/// What the exporter found about the attention `target(args, kwargs)`. `mask`
/// is its fourth argument, which only files of older exporters have.
fn traced_attention(args: &[AtenArg], kwargs: &BTreeMap<String, AtenArg>, head_dim: usize) -> Result<TracedAttention> {
    let given = |a: Option<&AtenArg>| a.is_some_and(|a| *a != AtenArg::None);
    if given(args.get(3)) || given(kwargs.get("attn_mask")) {
        bail!(
            "the traced graph has an attention mask that this version cannot tell the meaning of; \
             delete graph.ir.json and graph.ir.constants.safetensors to have the model traced again"
        );
    }
    if !matches!(kwargs.get("is_causal").or(args.get(5)), Some(AtenArg::Bool(true))) {
        bail!("the traced model's tokens attend to later ones: only causal decoders are supported");
    }
    let size = |name: &str| match kwargs.get(name) {
        None => Ok(None),
        Some(AtenArg::Int(n)) if *n > 0 => Ok(Some(*n as usize)),
        Some(other) => Err(anyhow!("traced attention: {name} = {other:?}")),
    };
    let per_head = |name: &str| match kwargs.get(name) {
        None => Ok(Vec::new()),
        Some(AtenArg::Floats(s)) => Ok(s.iter().map(|&x| x as f32).collect()),
        Some(other) => Err(anyhow!("traced attention: {name} = {other:?}")),
    };
    const KNOWN: [&str; 15] =
        ["is_causal", "head_dim", "kv_heads", "window", "scale", "softcap", "sinks", "slopes", "chunk", "attn_mask", "dropout_p", "enable_gqa", "token_mask", "mask_queries", "mask_keys"];
    if let Some(name) = kwargs.keys().find(|k| !KNOWN.contains(&k.as_str())) {
        bail!("traced attention: this version does not know its option {name}");
    }
    Ok(TracedAttention {
        head_dim: size("head_dim")?.unwrap_or(head_dim),
        n_kv_heads: size("kv_heads")?.unwrap_or(0),
        window: size("window")?,
        chunk: size("chunk")?,
        scale: match kwargs.get("scale") {
            None | Some(AtenArg::None) => None,
            Some(AtenArg::Float(s)) => Some(*s as f32),
            Some(other) => bail!("traced attention: scale = {other:?}"),
        },
        softcap: match kwargs.get("softcap") {
            None => None,
            Some(AtenArg::Float(c)) if *c > 0.0 => Some(*c as f32),
            Some(other) => bail!("traced attention: softcap = {other:?}"),
        },
        sinks: per_head("sinks")?,
        slopes: per_head("slopes")?,
        token_mask: kwargs.contains_key("token_mask"),
    })
}

fn fuse_causal_lm_with_head_dim(
    ir: &mut GraphIr,
    get_head_dim: impl Fn(usize) -> usize,
) -> Result<FuseStats> {
    let has_aten = ir
        .graph
        .ops
        .iter()
        .any(|o| matches!(o, Operator::Aten { .. }));
    if !has_aten || ir.task != "causal_lm" {
        return Ok(FuseStats {
            ops_before: ir.graph.ops.len(),
            ops_after: ir.graph.ops.len(),
            ..Default::default()
        });
    }

    let orig_ops = std::mem::take(&mut ir.graph.ops);
    let ops_before = orig_ops.len();

    let mut producer: HashMap<String, usize> = HashMap::with_capacity(orig_ops.len());
    for (i, op) in orig_ops.iter().enumerate() {
        for out in op.output_names() {
            producer.insert(out, i);
        }
    }

    // Values that are read once, as `[1, SEQ, N]`: what computes one from the
    // flattened `[1, SEQ, K]` can take and give the three dimensions itself.
    let mut readers: HashMap<String, usize> = HashMap::new();
    orig_ops.iter().flat_map(|op| op.input_names()).for_each(|n| *readers.entry(n).or_insert(0) += 1);
    let to_3d: HashSet<String> = orig_ops
        .iter()
        .filter_map(|op| match op {
            Operator::Aten { target, args, .. } if matches!(target.as_str(), "aten.view.default" | "aten._unsafe_view.default" | "aten.reshape.default") => {
                match args.as_slice() {
                    [AtenArg::Act(x), AtenArg::Ints(d)] if d.len() == 3 && d[..2] == [1, SYM_SEQ_LEN] => Some(x.clone()),
                    _ => None,
                }
            }
            _ => None,
        })
        .filter(|x| readers.get(x) == Some(&1))
        .collect();

    let mut fused_ops: Vec<Operator> = Vec::with_capacity(orig_ops.len());
    let mut unwrapped_3d_matmuls: HashSet<String> = HashSet::new();
    let mut stats = FuseStats {
        ops_before,
        ..Default::default()
    };

    for (idx, op) in orig_ops.iter().enumerate() {
        if let Operator::Aten { target, args, kwargs, outputs } = op {
            // 0. Fold trailing `aten.view.default(mm_out, [1, SYM_SEQ_LEN, N])` after a
            //    3D-unwrapped MatMul into zero-cost `aten.alias.default` (and if output is
            //    `"logits"`, rename the MatMul output directly so prefill last-token slicing fires).
            if (target == "aten.view.default"
                || target == "aten._unsafe_view.default"
                || target == "aten.reshape.default")
                && outputs.len() == 1
            {
                if let (Some(AtenArg::Act(src)), Some(AtenArg::Ints(dims))) =
                    (args.first(), args.get(1))
                {
                    if unwrapped_3d_matmuls.contains(src)
                        && dims.len() == 3
                        && dims[0] == 1
                        && dims[1] == SYM_SEQ_LEN
                    {
                        if outputs[0] == "logits" {
                            if let Some(Operator::MatMul { output, .. }) = fused_ops.last_mut() {
                                if output == src {
                                    *output = "logits".to_string();
                                    continue;
                                }
                            }
                        }
                        fused_ops.push(aten_op(
                            "aten.alias.default",
                            vec![AtenArg::Act(src.clone())],
                            outputs[0].clone(),
                        ));
                        continue;
                    }
                }
            }

            // 1. Fuse `aten.embedding.default(Weight(w), Act(ids))` -> `Operator::Embed`
            if target == "aten.embedding.default" && outputs.len() == 1 {
                if let (Some(AtenArg::Weight(w)), Some(AtenArg::Act(ids))) =
                    (args.first(), args.get(1))
                {
                    fused_ops.push(Operator::Embed {
                        input_ids: ids.clone(),
                        weight: w.clone(),
                        output: outputs[0].clone(),
                    });
                    stats.embed_fused += 1;
                    continue;
                }
            }

            // 1b. Fuse `aten.linear.default(Act(x), Weight(w), [Weight(b)])` -> `Operator::MatMul`
            if target == "aten.linear.default" && outputs.len() == 1 && matches!(args.get(2), None | Some(AtenArg::None | AtenArg::Weight(_))) {
                if let (Some(AtenArg::Act(x)), Some(AtenArg::Weight(w))) =
                    (args.first(), args.get(1))
                {
                    let bias = match args.get(2) {
                        Some(AtenArg::Weight(b)) => Some(b.clone()),
                        _ => None,
                    };
                    fused_ops.push(Operator::MatMul {
                        input: x.clone(),
                        weight: w.clone(),
                        bias,
                        output: outputs[0].clone(),
                    });
                    stats.matmul_fused += 1;
                    continue;
                }
            }

            // 1c. Fuse `aten.native_layer_norm.default(Act(x), _shape, Weight(w), [Weight(b)], Float(eps))`
            //     -> `Operator::LayerNorm` (GPT-2, GPT-NeoX, Falcon, Phi-2, OPT, Bloom, etc.)
            if target == "aten.native_layer_norm.default"
                && !outputs.is_empty()
                && matches!(args.get(1), Some(AtenArg::Ints(shape)) if shape.len() == 1)
                && args.iter().skip(2).take(2).all(|a| matches!(a, AtenArg::Weight(_) | AtenArg::None))
            {
                if let (Some(AtenArg::Act(x)), Some(AtenArg::Float(eps))) =
                    (args.first(), args.get(4))
                {
                    let weight = match args.get(2) {
                        Some(AtenArg::Weight(w)) => Some(w.clone()),
                        _ => None,
                    };
                    let bias = match args.get(3) {
                        Some(AtenArg::Weight(b)) => Some(b.clone()),
                        _ => None,
                    };
                    fused_ops.push(Operator::LayerNorm {
                        input: x.clone(),
                        weight,
                        bias,
                        eps: *eps as f32,
                        output: outputs[0].clone(),
                    });
                    stats.layernorm_fused += 1;
                    continue;
                }
            }

            // 1c-bis. Fuse native `aten.rms_norm.default(Act(x), _shape, Weight(w), [Float(eps)])`
            //         -> `Operator::RMSNorm` (PyTorch 2.4+ F.rms_norm)
            if target == "aten.rms_norm.default" && outputs.len() == 1 {
                if let (Some(AtenArg::Act(x)), Some(AtenArg::Weight(w))) =
                    (args.first(), args.get(2))
                {
                    let eps = match args.get(3) {
                        Some(AtenArg::Float(e)) => *e as f32,
                        // torch's default: the type's epsilon.
                        _ => f32::EPSILON,
                    };
                    fused_ops.push(Operator::RMSNorm {
                        input: x.clone(),
                        weight: w.clone(),
                        eps,
                        output: outputs[0].clone(),
                    });
                    stats.rmsnorm_fused += 1;
                    continue;
                }
            }

            // 1d. Fuse native `aten.silu.default` / `aten.gelu.default` -> `Operator::Activation`
            if target == "aten.silu.default" && outputs.len() == 1 {
                if let Some(AtenArg::Act(x)) = args.first() {
                    fused_ops.push(Operator::Activation {
                        input: x.clone(),
                        act: HiddenAct::SiLU,
                        output: outputs[0].clone(),
                    });
                    stats.silu_fused += 1;
                    continue;
                }
            }
            if target == "aten.gelu.default" && outputs.len() == 1 {
                if let Some(AtenArg::Act(x)) = args.first() {
                    fused_ops.push(Operator::Activation {
                        input: x.clone(),
                        act: match kwargs.get("approximate") {
                            Some(AtenArg::Str(a)) if a == "tanh" => HiddenAct::GeLU,
                            _ => HiddenAct::GeLUExact,
                        },
                        output: outputs[0].clone(),
                    });
                    stats.gelu_fused += 1;
                    continue;
                }
            }

            // 2. Fuse `aten.mm.default(Act(x), Act(wt))` -> `Operator::MatMul`
            //    Unwrap leading 2D flatten `aten.view.default(x3d, [-1000001, K])` so MatMul
            //    consumes the 3D tensor directly without redundant view ops.
            if target == "aten.mm.default" && outputs.len() == 1 {
                if let (Some(AtenArg::Act(x)), Some(AtenArg::Act(wt))) =
                    (args.first(), args.get(1))
                {
                    if let Some(w) = match_transposed_weight(wt, &orig_ops, &producer) {
                        let mat_in = if let Some(x3d) = unwrap_2d_flatten(x, &orig_ops, &producer).filter(|_| to_3d.contains(&outputs[0])) {
                            unwrapped_3d_matmuls.insert(outputs[0].clone());
                            x3d
                        } else {
                            x.clone()
                        };
                        fused_ops.push(Operator::MatMul {
                            input: mat_in,
                            weight: w,
                            bias: None,
                            output: outputs[0].clone(),
                        });
                        stats.matmul_fused += 1;
                        continue;
                    }
                }
            }

            // 3. Fuse `aten.addmm.default(Weight(bias), Act(x), Act(wt))` -> `Operator::MatMul`
            if target == "aten.addmm.default" && outputs.len() == 1 && kwargs.is_empty() {
                if let (Some(AtenArg::Weight(b)), Some(AtenArg::Act(x)), Some(AtenArg::Act(wt))) =
                    (args.first(), args.get(1), args.get(2))
                {
                    if let Some(w) = match_transposed_weight(wt, &orig_ops, &producer) {
                        let mat_in = if let Some(x3d) = unwrap_2d_flatten(x, &orig_ops, &producer).filter(|_| to_3d.contains(&outputs[0])) {
                            unwrapped_3d_matmuls.insert(outputs[0].clone());
                            x3d
                        } else {
                            x.clone()
                        };
                        fused_ops.push(Operator::MatMul {
                            input: mat_in,
                            weight: w,
                            bias: Some(b.clone()),
                            output: outputs[0].clone(),
                        });
                        stats.matmul_fused += 1;
                        continue;
                    }
                }
            }

            // 3b. Fuse `mul(W, mul(x, rsqrt(add(mean(pow(x, 2)), eps))))` -> `Operator::RMSNorm`
            if target == "aten.mul.Tensor" && outputs.len() == 1 {
                if let Some((input, weight, eps)) = match_rmsnorm(args, &orig_ops, &producer) {
                    fused_ops.push(Operator::RMSNorm {
                        input,
                        weight,
                        eps,
                        output: outputs[0].clone(),
                    });
                    stats.rmsnorm_fused += 1;
                    continue;
                }
                // 3c. Fuse `mul(x, sigmoid(x))` -> `Operator::Activation(SiLU)`
                if let Some(input) = match_silu(args, &orig_ops, &producer) {
                    fused_ops.push(Operator::Activation {
                        input,
                        act: HiddenAct::SiLU,
                        output: outputs[0].clone(),
                    });
                    stats.silu_fused += 1;
                    continue;
                }
                // 3d. Lower pure tensor-tensor `aten.mul.Tensor(Act(a), Act(b))` -> `Operator::Mul`
                if let (Some(AtenArg::Act(lhs)), Some(AtenArg::Act(rhs))) =
                    (args.first(), args.get(1))
                {
                    fused_ops.push(Operator::Mul {
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                        output: outputs[0].clone(),
                    });
                    continue;
                }
            }

            // 3e. Fuse HF NeoX `rotate_half` RoPE (`add(mul(x, cos), mul(rotate_half(x), sin))`)
            //     -> single `aten._fused_rope_neox.default(x, cos, sin)` kernel, otherwise lower
            //     pure tensor-tensor `aten.add.Tensor(Act(a), Act(b))` -> `Operator::Add`.
            if target == "aten.add.Tensor" && outputs.len() == 1 && kwargs.is_empty() {
                if let Some((x, cos, sin)) = match_neox_rope(args, &orig_ops, &producer) {
                    fused_ops.push(aten_op(
                        "aten._fused_rope_neox.default",
                        vec![AtenArg::Act(x), AtenArg::Act(cos), AtenArg::Act(sin)],
                        outputs[0].clone(),
                    ));
                    stats.rope_fused += 1;
                    continue;
                }
                if let (Some(AtenArg::Act(lhs)), Some(AtenArg::Act(rhs))) =
                    (args.first(), args.get(1))
                {
                    fused_ops.push(Operator::Add {
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                        output: outputs[0].clone(),
                    });
                    continue;
                }
            }

            // 3b. Stateful SSM primitives kept opaque at export (transformers'
            //     standard kernel hooks) -> operators backed by the per-sequence
            //     state pool. Generic across every architecture using the hook.
            //     Unknown activations stay unfused and fail loudly at execution.
            if target == "llm.causal_conv1d.default" && outputs.len() == 1 {
                let act = match args.get(3) {
                    Some(AtenArg::Str(a)) => Some(a.as_str()),
                    Some(AtenArg::None) | None => Some(""),
                    _ => None,
                };
                let silu = match act {
                    Some("silu") | Some("swish") => Some(true),
                    Some("") => Some(false),
                    _ => None,
                };
                if let (Some(AtenArg::Act(x)), Some(w), Some(silu)) = (args.first(), args.get(1), silu) {
                    if matches!(w, AtenArg::Act(_) | AtenArg::Weight(_)) {
                        let bias = match args.get(2) {
                            Some(b @ (AtenArg::Act(_) | AtenArg::Weight(_))) => Some(b.clone()),
                            _ => None,
                        };
                        let state_id = stats.ssm_primitives_fused;
                        let pfx = format!("__fused_conv{state_id}_{idx}");
                        // [1, C, T] <-> [1, T, C]; the HF transposes around the
                        // hook cancel against these in `fold_permutes`.
                        fused_ops.push(aten_op(
                            "aten.permute.default",
                            vec![AtenArg::Act(x.clone()), AtenArg::Ints(vec![0, 2, 1])],
                            format!("{pfx}_btc"),
                        ));
                        fused_ops.push(Operator::CausalConv1d {
                            input: format!("{pfx}_btc"),
                            weight: w.clone(),
                            bias,
                            silu,
                            state_id,
                            output: format!("{pfx}_out"),
                        });
                        fused_ops.push(aten_op(
                            "aten.permute.default",
                            vec![AtenArg::Act(format!("{pfx}_out")), AtenArg::Ints(vec![0, 2, 1])],
                            outputs[0].clone(),
                        ));
                        stats.ssm_primitives_fused += 1;
                        continue;
                    }
                }
            }
            if target == "llm.gated_delta_rule.default" && outputs.len() == 1 {
                if let (
                    Some(AtenArg::Act(q)),
                    Some(AtenArg::Act(k)),
                    Some(AtenArg::Act(v)),
                    Some(AtenArg::Act(g)),
                    Some(AtenArg::Act(beta)),
                    Some(AtenArg::Bool(l2norm)),
                ) = (args.first(), args.get(1), args.get(2), args.get(3), args.get(4), args.get(5))
                {
                    fused_ops.push(Operator::GatedDeltaRule {
                        q: q.clone(),
                        k: k.clone(),
                        v: v.clone(),
                        g: g.clone(),
                        beta: beta.clone(),
                        l2norm: *l2norm,
                        state_id: stats.ssm_primitives_fused,
                        output: outputs[0].clone(),
                    });
                    stats.ssm_primitives_fused += 1;
                    continue;
                }
            }

            if target == "llm.linear_recurrence.default" && outputs.len() == 1 {
                if let [AtenArg::Act(a), AtenArg::Act(b), AtenArg::Act(decay), AtenArg::Act(c)] = args.as_slice() {
                    fused_ops.push(Operator::LinearRecurrence {
                        a: a.clone(),
                        b: b.clone(),
                        decay: decay.clone(),
                        c: c.clone(),
                        state_id: stats.ssm_primitives_fused,
                        output: outputs[0].clone(),
                    });
                    stats.ssm_primitives_fused += 1;
                    continue;
                }
            }

            // 4. Fuse `aten.scaled_dot_product_attention.default(q, k, v, ...)` -> `Operator::PagedAttention`
            if (target.starts_with("aten.scaled_dot_product_attention")
                || target.starts_with("aten._scaled_dot_product_"))
                && !outputs.is_empty()
            {
                if let (Some(AtenArg::Act(q)), Some(AtenArg::Act(k)), Some(AtenArg::Act(v))) =
                    (args.first(), args.get(1), args.get(2))
                {
                    let layer_idx = stats.sdpa_fused;
                    let traced = traced_attention(args, kwargs, get_head_dim(layer_idx))?;
                    let head_dim = traced.head_dim as i64;
                    let k_raw = unwrap_repeat_kv(k, &orig_ops, &producer);
                    let v_raw = unwrap_repeat_kv(v, &orig_ops, &producer);
                    // Only one of them repeated: keep both as they arrive, with
                    // the head count after the repeat, as the exporter counts.
                    let (k_raw, v_raw) = if (k_raw == *k) != (v_raw == *v) {
                        (k.clone(), v.clone())
                    } else {
                        (k_raw, v_raw)
                    };
                    stats.attention.push(traced);
                    let mut mask_inputs = Vec::new();
                    if let Some(AtenArg::Str(name)) = kwargs.get("token_mask") {
                        let mask = ir.token_mask(name)?;
                        for (side, axes) in [("mask_queries", &mask.query_axes), ("mask_keys", &mask.key_axes)] {
                            let given = match kwargs.get(side) {
                                Some(AtenArg::Acts(v)) => v.iter().filter_map(|a| if let AtenArg::Act(n) = a { Some(n.clone()) } else { None }).collect(),
                                _ => Vec::new(),
                            };
                            if given.len() != axes.len() {
                                bail!("traced attention {layer_idx}: {} values for {} {side}", given.len(), axes.len());
                            }
                            mask_inputs.extend(given);
                        }
                        stats.token_masks.insert(layer_idx, mask);
                    }

                    let pfx = format!("__fused_pa_l{layer_idx}_{idx}");
                    let q_bsd = format!("{pfx}_q_bsd");
                    let q_flat = format!("{pfx}_q_flat");
                    let k_bsd = format!("{pfx}_k_bsd");
                    let k_flat = format!("{pfx}_k_flat");
                    let v_bsd = format!("{pfx}_v_bsd");
                    let v_flat = format!("{pfx}_v_flat");
                    let pa_out = format!("{pfx}_out");
                    let pa_4d = format!("{pfx}_out_4d");

                    // [1, H, S, D] -> [1, S, H, D] -> [1, S, H*D]
                    fused_ops.push(aten_op(
                        "aten.permute.default",
                        vec![AtenArg::Act(q.clone()), AtenArg::Ints(vec![0, 2, 1, 3])],
                        q_bsd.clone(),
                    ));
                    fused_ops.push(aten_op(
                        "aten.view.default",
                        vec![AtenArg::Act(q_bsd), AtenArg::Ints(vec![1, SYM_SEQ_LEN, -1])],
                        q_flat.clone(),
                    ));

                    fused_ops.push(aten_op(
                        "aten.permute.default",
                        vec![AtenArg::Act(k_raw), AtenArg::Ints(vec![0, 2, 1, 3])],
                        k_bsd.clone(),
                    ));
                    fused_ops.push(aten_op(
                        "aten.view.default",
                        vec![AtenArg::Act(k_bsd), AtenArg::Ints(vec![1, SYM_SEQ_LEN, -1])],
                        k_flat.clone(),
                    ));

                    fused_ops.push(aten_op(
                        "aten.permute.default",
                        vec![AtenArg::Act(v_raw), AtenArg::Ints(vec![0, 2, 1, 3])],
                        v_bsd.clone(),
                    ));
                    fused_ops.push(aten_op(
                        "aten.view.default",
                        vec![AtenArg::Act(v_bsd), AtenArg::Ints(vec![1, SYM_SEQ_LEN, -1])],
                        v_flat.clone(),
                    ));

                    fused_ops.push(Operator::PagedAttention {
                        q: q_flat,
                        k: k_flat,
                        v: v_flat,
                        output: pa_out.clone(),
                        layer_idx,
                        n_heads: 0,
                        n_kv_heads: 0,
                        head_dim: 0,
                        mask_inputs,
                    });

                    // [1, S, H*D] -> [1, S, H, D] -> [1, H, S, D]
                    fused_ops.push(aten_op(
                        "aten.view.default",
                        vec![
                            AtenArg::Act(pa_out),
                            AtenArg::Ints(vec![1, SYM_SEQ_LEN, -1, head_dim]),
                        ],
                        pa_4d.clone(),
                    ));
                    fused_ops.push(aten_op(
                        "aten.permute.default",
                        vec![AtenArg::Act(pa_4d), AtenArg::Ints(vec![0, 2, 1, 3])],
                        outputs[0].clone(),
                    ));

                    stats.sdpa_fused += 1;
                    continue;
                }
            }
        }

        fused_ops.push(op.clone());
    }

    // 5. Dead-Code Elimination backwards from declared `ir.outputs` (strips causal mask & GQA repeats).
    let mut live: HashSet<String> = ir.outputs.iter().cloned().collect();
    let mut keep = vec![false; fused_ops.len()];
    for i in (0..fused_ops.len()).rev() {
        let is_used = fused_ops[i]
            .output_names()
            .iter()
            .any(|o| live.contains(o));
        if is_used {
            keep[i] = true;
            for inp in fused_ops[i].input_names() {
                live.insert(inp);
            }
        }
    }

    ir.graph.ops = fused_ops
        .into_iter()
        .zip(keep)
        .filter_map(|(op, k)| k.then_some(op))
        .collect();
    stats.permutes_folded = fold_permutes(ir);
    stats.aliases_folded = fold_aliases(ir);
    stats.simplified = super::aten_simplify::simplify(ir);
    stats.ops_after = ir.graph.ops.len();
    for op in &ir.graph.ops {
        if let Operator::Aten { target, .. } = op {
            *stats.unfused_aten_counts.entry(target.clone()).or_insert(0) += 1;
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    #[test]
    fn rmsnorm_matches_pow_minus_half_form() {
        let ops = vec![
            aten_op("aten.pow.Tensor_Scalar", vec![AtenArg::Act("x".into()), AtenArg::Int(2)], "p".into()),
            aten_op("aten.mean.dim", vec![AtenArg::Act("p".into()), AtenArg::Ints(vec![-1]), AtenArg::Bool(true)], "m".into()),
            aten_op("aten.add.Tensor", vec![AtenArg::Act("m".into()), AtenArg::Float(1e-6)], "a".into()),
            aten_op("aten.pow.Tensor_Scalar", vec![AtenArg::Act("a".into()), AtenArg::Float(-0.5)], "r".into()),
            aten_op("aten.mul.Tensor", vec![AtenArg::Act("x".into()), AtenArg::Act("r".into())], "xr".into()),
        ];
        let producer: HashMap<String, usize> = ops
            .iter()
            .enumerate()
            .flat_map(|(i, op)| op.output_names().into_iter().map(move |n| (n, i)))
            .collect();
        let args = vec![AtenArg::Weight("w".into()), AtenArg::Act("xr".into())];
        let (x, w, eps) = match_rmsnorm(&args, &ops, &producer).expect("pow(-0.5) RMSNorm should match");
        assert_eq!((x.as_str(), w.as_str()), ("x", "w"));
        assert!((eps - 1e-6).abs() < 1e-9);
    }

    use super::*;
    use crate::graph::ir::GRAPH_IR_VERSION;
    use crate::graph::ops::ComputeGraph;

    fn sdpa(args: Vec<AtenArg>, kwargs: &[(&str, AtenArg)]) -> Operator {
        Operator::Aten {
            target: "aten.scaled_dot_product_attention.default".into(),
            args,
            kwargs: kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
            outputs: vec!["attn".into()],
        }
    }

    fn graph_of(ops: Vec<Operator>, output: &str) -> GraphIr {
        let mut graph = ComputeGraph::new();
        ops.into_iter().for_each(|op| graph.add_op(op));
        GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "test_arch".into(),
            task: "causal_lm".into(),
            inputs: vec!["q".into(), "k".into(), "v".into()],
            outputs: vec![output.into()],
            meta: Default::default(),
            graph,
        }
    }

    /// The paged attention has its own mask: any other must not be dropped.
    #[test]
    fn refuses_attention_it_cannot_describe() {
        let qkv = || ["q", "k", "v"].map(|n| AtenArg::Act(n.into())).to_vec();
        let causal = ("is_causal", AtenArg::Bool(true));
        let mut masked = qkv();
        masked.push(AtenArg::Act("mask".into()));
        for (op, why) in [
            (sdpa(masked, &[causal.clone()]), "mask"),
            (sdpa(qkv(), &[("attn_mask", AtenArg::Act("mask".into())), causal.clone()]), "mask"),
            (sdpa(qkv(), &[]), "attend to later ones"),
            (sdpa(qkv(), &[causal.clone(), ("window", AtenArg::Int(0))]), "window"),
            (sdpa(qkv(), &[causal.clone(), ("twist", AtenArg::Int(1))]), "twist"),
            (sdpa(qkv(), &[causal.clone(), ("scale", AtenArg::Act("s".into()))]), "scale"),
        ] {
            let e = fuse_causal_lm_with_head_dim(&mut graph_of(vec![op], "attn"), |_| 64).unwrap_err();
            assert!(e.to_string().contains(why), "{e}");
        }
        assert!(fuse_causal_lm_with_head_dim(&mut graph_of(vec![sdpa(qkv(), &[causal])], "attn"), |_| 64).is_ok());
    }

    /// `LayerNorm(x, weight + 1)`: the fused op could only name a stored weight.
    #[test]
    fn layer_norm_with_a_computed_weight_stays() {
        let norm = |weight: AtenArg| {
            let args = vec![AtenArg::Act("q".into()), AtenArg::Ints(vec![64]), weight, AtenArg::None, AtenArg::Float(1e-5)];
            vec![
                aten_op("aten.add.Tensor", vec![AtenArg::Weight("w".into()), AtenArg::Int(1)], "w1".into()),
                aten_op("aten.native_layer_norm.default", args, "y".into()),
            ]
        };
        let mut computed = graph_of(norm(AtenArg::Act("w1".into())), "y");
        assert_eq!(fuse_causal_lm_with_head_dim(&mut computed, |_| 64).expect("fuse").layernorm_fused, 0);
        assert_eq!(computed.graph.ops.len(), 2);
        let mut stored = graph_of(norm(AtenArg::Weight("w".into())), "y");
        assert_eq!(fuse_causal_lm_with_head_dim(&mut stored, |_| 64).expect("fuse").layernorm_fused, 1);
    }

    #[test]
    fn fuses_sdpa_matmul_embed_and_eliminates_causal_mask() {
        let mut g = ComputeGraph::new();
        // Causal mask ops (should be DCE'd once SDPA is fused)
        g.add_op(aten_op(
            "aten.arange.start_step",
            vec![AtenArg::Int(0), AtenArg::Int(SYM_SEQ_LEN)],
            "mask_arange".into(),
        ));
        // Embed
        g.add_op(aten_op(
            "aten.embedding.default",
            vec![AtenArg::Weight("model.embed_tokens.weight".into()), AtenArg::Act("input_ids".into())],
            "emb".into(),
        ));
        // GQA repeat_kv on k
        g.add_op(aten_op("aten.unsqueeze.default", vec![AtenArg::Act("k_raw".into()), AtenArg::Int(2)], "k_u".into()));
        g.add_op(aten_op("aten.expand.default", vec![AtenArg::Act("k_u".into()), AtenArg::Ints(vec![1, 2, 7, SYM_SEQ_LEN, 64])], "k_e".into()));
        g.add_op(aten_op("aten.view.default", vec![AtenArg::Act("k_e".into()), AtenArg::Ints(vec![1, 14, SYM_SEQ_LEN, 64])], "k_rep".into()));
        g.add_op(aten_op("aten.view.default", vec![AtenArg::Act("k_e".into()), AtenArg::Ints(vec![1, 14, SYM_SEQ_LEN, 64])], "v_rep".into()));
        g.add_op(sdpa(
            vec![AtenArg::Act("emb".into()), AtenArg::Act("k_rep".into()), AtenArg::Act("v_rep".into())],
            &[
                ("is_causal", AtenArg::Bool(true)),
                ("head_dim", AtenArg::Int(16)),
                ("kv_heads", AtenArg::Int(2)),
                ("window", AtenArg::Int(8)),
                ("scale", AtenArg::Float(0.5)),
                ("softcap", AtenArg::Float(30.0)),
                ("sinks", AtenArg::Floats(vec![0.25; 4])),
                ("slopes", AtenArg::Floats(vec![0.5; 4])),
                ("chunk", AtenArg::Int(6)),
            ],
        ));
        // Linear lm_head via permute + mm
        g.add_op(aten_op(
            "aten.permute.default",
            vec![AtenArg::Weight("lm_head.weight".into()), AtenArg::Ints(vec![1, 0])],
            "lm_w_t".into(),
        ));
        g.add_op(aten_op(
            "aten.mm.default",
            vec![AtenArg::Act("attn".into()), AtenArg::Act("lm_w_t".into())],
            "logits".into(),
        ));

        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "test_arch".into(),
            task: "causal_lm".into(),
            inputs: vec!["input_ids".into(), "position_ids".into()],
            outputs: vec!["logits".into()],
            meta: Default::default(),
            graph: g,
        };
        let stats = fuse_causal_lm_with_head_dim(&mut ir, |_| 64).expect("fuse");
        assert_eq!(stats.embed_fused, 1);
        assert_eq!(stats.sdpa_fused, 1);
        // What the exporter says wins over the config's head size.
        assert_eq!(stats.attention, [TracedAttention { head_dim: 16, n_kv_heads: 2, window: Some(8), scale: Some(0.5), softcap: Some(30.0), sinks: vec![0.25; 4], slopes: vec![0.5; 4], chunk: Some(6), token_mask: false }]);
        assert_eq!(stats.matmul_fused, 1);
        // Causal mask op and repeat_kv ops and permute(lm_head) must be eliminated!
        assert!(!ir.graph.ops.iter().any(|o| matches!(o, Operator::Aten { target, .. } if target == "aten.arange.start_step")));
        assert!(!ir.graph.ops.iter().any(|o| matches!(o, Operator::Aten { target, .. } if target == "aten.expand.default")));
        assert!(ir.graph.ops.iter().any(|o| matches!(o, Operator::PagedAttention { layer_idx: 0, .. })));
        assert!(ir.graph.ops.iter().any(|o| matches!(o, Operator::MatMul { output, .. } if output == "logits")));
    }

    #[test]
    fn fused_rmsnorm_silu_matmul_numerically_matches_unfused_aten() {
        use candle_core::{DType, Device, Tensor};
        use candle_nn::Module;

        let dev = Device::Cpu;
        let x = Tensor::from_vec(vec![0.5f32, -1.2, 0.8, 0.3, -0.4, 1.1, 0.2, -0.9], (1, 2, 4), &dev).unwrap();
        let w_norm = Tensor::from_vec(vec![1.1f32, 0.9, 1.05, 0.95], (4,), &dev).unwrap();
        let w_proj = Tensor::from_vec(
            vec![
                0.2f32, -0.1, 0.4, 0.3,
                -0.3, 0.5, 0.1, -0.2,
                0.6, 0.2, -0.4, 0.1,
                0.1, -0.3, 0.2, 0.5,
            ],
            (4, 4),
            &dev,
        )
        .unwrap();

        let mut weights = HashMap::new();
        weights.insert("norm.weight".to_string(), w_norm.clone());
        weights.insert("proj.weight".to_string(), w_proj.clone());

        // Build unfused ATen graph: RMSNorm -> SiLU -> Linear(permute + mm) -> Residual Add
        let mut g = ComputeGraph::new();
        g.add_op(aten_op("aten.pow.Tensor_Scalar", vec![AtenArg::Act("x".into()), AtenArg::Int(2)], "p".into()));
        g.add_op(aten_op("aten.mean.dim", vec![AtenArg::Act("p".into()), AtenArg::Ints(vec![-1]), AtenArg::Bool(true)], "m".into()));
        g.add_op(aten_op("aten.add.Tensor", vec![AtenArg::Act("m".into()), AtenArg::Float(1e-6)], "a".into()));
        g.add_op(aten_op("aten.rsqrt.default", vec![AtenArg::Act("a".into())], "r".into()));
        g.add_op(aten_op("aten.mul.Tensor", vec![AtenArg::Act("x".into()), AtenArg::Act("r".into())], "xr".into()));
        g.add_op(aten_op("aten.mul.Tensor", vec![AtenArg::Weight("norm.weight".into()), AtenArg::Act("xr".into())], "normed".into()));
        g.add_op(aten_op("aten.sigmoid.default", vec![AtenArg::Act("normed".into())], "sig".into()));
        g.add_op(aten_op("aten.mul.Tensor", vec![AtenArg::Act("normed".into()), AtenArg::Act("sig".into())], "act".into()));
        g.add_op(aten_op("aten.view.default", vec![AtenArg::Act("act".into()), AtenArg::Ints(vec![SYM_SEQ_LEN, 4])], "act2d".into()));
        g.add_op(aten_op("aten.transpose.int", vec![AtenArg::Weight("proj.weight".into()), AtenArg::Int(0), AtenArg::Int(1)], "wt".into()));
        g.add_op(aten_op("aten.mm.default", vec![AtenArg::Act("act2d".into()), AtenArg::Act("wt".into())], "mm".into()));
        g.add_op(aten_op("aten.view.default", vec![AtenArg::Act("mm".into()), AtenArg::Ints(vec![1, SYM_SEQ_LEN, 4])], "mm3d".into()));
        g.add_op(aten_op("aten.add.Tensor", vec![AtenArg::Act("x".into()), AtenArg::Act("mm3d".into())], "logits".into()));

        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "equiv_test".into(),
            task: "causal_lm".into(),
            inputs: vec!["x".into()],
            outputs: vec!["logits".into()],
            meta: Default::default(),
            graph: g,
        };

        // 1. Run unfused ATen reference
        let mut ref_acts = HashMap::new();
        ref_acts.insert("x".to_string(), x.clone());
        for op in &ir.graph.ops {
            if let Operator::Aten { target, args, kwargs, outputs } = op {
                crate::backends::aten::execute(target, args, kwargs, outputs, &mut ref_acts, &dev, 2, |w| {
                    Ok(weights.get(w).unwrap().clone())
                })
                .unwrap();
            }
        }
        let ref_out: Vec<f32> = ref_acts.get("logits").unwrap().flatten_all().unwrap().to_vec1().unwrap();

        // 2. Fuse and verify every pattern fired
        let stats = fuse_causal_lm_with_head_dim(&mut ir, |_| 4).expect("fuse");
        assert_eq!(stats.rmsnorm_fused, 1);
        assert_eq!(stats.silu_fused, 1);
        assert_eq!(stats.matmul_fused, 1);

        // 3. Execute fused native ops
        let mut fused_acts = HashMap::new();
        fused_acts.insert("x".to_string(), x);
        for op in &ir.graph.ops {
            match op {
                Operator::RMSNorm { input, weight, eps, output } => {
                    let inp = fused_acts.get(input).unwrap();
                    let w = weights.get(weight).unwrap().clone();
                    let out = candle_nn::RmsNorm::new(w, *eps as f64).forward(inp).unwrap();
                    fused_acts.insert(output.clone(), out);
                }
                Operator::Activation { input, act: HiddenAct::SiLU, output } => {
                    let out = candle_nn::ops::silu(fused_acts.get(input).unwrap()).unwrap();
                    fused_acts.insert(output.clone(), out);
                }
                Operator::MatMul { input, weight, output, .. } => {
                    let inp = fused_acts.get(input).unwrap();
                    let w = weights.get(weight).unwrap();
                    let (b, s, k) = inp.dims3().unwrap();
                    let out = inp.reshape((b * s, k)).unwrap().matmul(&w.t().unwrap()).unwrap().reshape((b, s, w.dim(0).unwrap())).unwrap();
                    fused_acts.insert(output.clone(), out);
                }
                Operator::Add { lhs, rhs, output } => {
                    let out = fused_acts.get(lhs).unwrap().broadcast_add(fused_acts.get(rhs).unwrap()).unwrap();
                    fused_acts.insert(output.clone(), out);
                }
                Operator::Aten { target, args, kwargs, outputs } => {
                    crate::backends::aten::execute(target, args, kwargs, outputs, &mut fused_acts, &dev, 2, |w| {
                        Ok(weights.get(w).unwrap().clone())
                    })
                    .unwrap();
                }
                other => panic!("unexpected op in fused test: {other:?}"),
            }
        }
        let fused_out: Vec<f32> = fused_acts.get("logits").unwrap().to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let max_diff = ref_out
            .iter()
            .zip(fused_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "fused vs unfused ATen mismatch: max_diff={max_diff} ref={ref_out:?} fused={fused_out:?}");
    }

    #[test]
    fn fuses_neox_rotate_half_rope_numerically_equivalent() {
        use candle_core::{Device, Tensor, D};

        let dev = Device::Cpu;
        let x = Tensor::arange(1f32, 25., &dev).unwrap().reshape((1, 2, 3, 4)).unwrap();
        let freqs = Tensor::new(&[0.1f32, 0.2, 0.3, 0.4, 0.5, 0.6], &dev).unwrap().reshape((1, 1, 3, 2)).unwrap();
        let cos = Tensor::cat(&[&freqs.cos().unwrap(), &freqs.cos().unwrap()], D::Minus1).unwrap();
        let sin = Tensor::cat(&[&freqs.sin().unwrap(), &freqs.sin().unwrap()], D::Minus1).unwrap();

        let mut g = ComputeGraph::new();
        g.add_op(aten_op("aten.mul.Tensor", vec![AtenArg::Act("x".into()), AtenArg::Act("cos".into())], "m1".into()));
        g.add_op(aten_op("aten.slice.Tensor", vec![AtenArg::Act("x".into()), AtenArg::Int(3), AtenArg::Int(0), AtenArg::Int(2)], "s1".into()));
        g.add_op(aten_op("aten.slice.Tensor", vec![AtenArg::Act("x".into()), AtenArg::Int(3), AtenArg::Int(2), AtenArg::Int(i64::MAX)], "s2".into()));
        g.add_op(aten_op("aten.neg.default", vec![AtenArg::Act("s2".into())], "neg".into()));
        g.add_op(aten_op("aten.cat.default", vec![AtenArg::Acts(vec![AtenArg::Act("neg".into()), AtenArg::Act("s1".into())]), AtenArg::Int(-1)], "rot".into()));
        g.add_op(aten_op("aten.mul.Tensor", vec![AtenArg::Act("rot".into()), AtenArg::Act("sin".into())], "m2".into()));
        g.add_op(aten_op("aten.add.Tensor", vec![AtenArg::Act("m1".into()), AtenArg::Act("m2".into())], "logits".into()));

        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "rope_test".into(),
            task: "causal_lm".into(),
            inputs: vec!["x".into(), "cos".into(), "sin".into()],
            outputs: vec!["logits".into()],
            meta: Default::default(),
            graph: g,
        };

        // Run unfused reference
        let mut ref_acts = HashMap::new();
        ref_acts.insert("x".into(), x.clone());
        ref_acts.insert("cos".into(), cos.clone());
        ref_acts.insert("sin".into(), sin.clone());
        for op in &ir.graph.ops {
            if let Operator::Aten { target, args, kwargs, outputs } = op {
                crate::backends::aten::execute(target, args, kwargs, outputs, &mut ref_acts, &dev, 3, |_| {
                    anyhow::bail!("unexpected weight")
                }).unwrap();
            }
        }
        let ref_out: Vec<f32> = ref_acts.get("logits").unwrap().flatten_all().unwrap().to_vec1().unwrap();

        let stats = fuse_causal_lm_with_head_dim(&mut ir, |_| 4).expect("fuse");
        assert_eq!(stats.rope_fused, 1);
        assert_eq!(stats.ops_after, 1, "7-op rotate_half chain should fuse to 1 op");

        let mut fused_acts = HashMap::new();
        fused_acts.insert("x".into(), x);
        fused_acts.insert("cos".into(), cos);
        fused_acts.insert("sin".into(), sin);
        for op in &ir.graph.ops {
            if let Operator::Aten { target, args, kwargs, outputs } = op {
                crate::backends::aten::execute(target, args, kwargs, outputs, &mut fused_acts, &dev, 3, |_| {
                    anyhow::bail!("unexpected weight")
                }).unwrap();
            }
        }
        let fused_out: Vec<f32> = fused_acts.get("logits").unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let max_diff = ref_out.iter().zip(fused_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "fused RoPE mismatch: max_diff={max_diff}");
    }
}


/// Rename activation inputs of `op` per `map`. Returns false (and leaves the
/// op untouched) for operator kinds this pass does not know how to rewrite.
pub(super) fn rename_inputs(op: &mut Operator, map: &HashMap<String, String>) -> bool {
    fn r(n: &mut String, map: &HashMap<String, String>) {
        if let Some(t) = map.get(n.as_str()) {
            *n = t.clone();
        }
    }
    fn ra(a: &mut AtenArg, map: &HashMap<String, String>) {
        match a {
            AtenArg::Act(n) => r(n, map),
            AtenArg::Acts(v) => v.iter_mut().for_each(|x| ra(x, map)),
            AtenArg::OptActs(v) => v.iter_mut().flatten().for_each(|x| ra(x, map)),
            _ => {}
        }
    }
    match op {
        Operator::Aten { args, kwargs, .. } => {
            args.iter_mut().for_each(|a| ra(a, map));
            kwargs.values_mut().for_each(|a| ra(a, map));
        }
        Operator::MatMul { input, .. }
        | Operator::RMSNorm { input, .. }
        | Operator::Activation { input, .. }
        | Operator::LayerNorm { input, .. } => r(input, map),
        Operator::Embed { input_ids, .. } => r(input_ids, map),
        Operator::PagedAttention { q, k, v, mask_inputs, .. } => {
            r(q, map);
            r(k, map);
            r(v, map);
            mask_inputs.iter_mut().for_each(|n| r(n, map));
        }
        Operator::Rope { q, k, .. } | Operator::RopeSkip { q, k, .. } => {
            r(q, map);
            r(k, map);
        }
        Operator::RopeQ { q, .. } => r(q, map),
        Operator::Add { lhs, rhs, .. } | Operator::Mul { lhs, rhs, .. } => {
            r(lhs, map);
            r(rhs, map);
        }
        Operator::CausalConv1d { input, weight, bias, .. } => {
            r(input, map);
            ra(weight, map);
            if let Some(b) = bias {
                ra(b, map);
            }
        }
        Operator::GatedDeltaRule { q, k, v, g, beta, .. } => {
            for n in [q, k, v, g, beta] {
                r(n, map);
            }
        }
        Operator::LinearRecurrence { a, b, decay, c, .. } => {
            for n in [a, b, decay, c] {
                r(n, map);
            }
        }
        _ => return false,
    }
    true
}

/// Copy-propagate identity ops (`aten.alias`, `aten.detach`,
/// `aten.lift_fresh_copy`): consumers read the source directly and the op is
/// dropped. An alias is kept if any consumer is of a kind `rename_inputs`
/// cannot rewrite, or if it is a graph output.
pub(super) fn fold_aliases(ir: &mut GraphIr) -> usize {
    let is_identity = |t: &str| matches!(t, "aten.alias.default" | "aten.detach.default" | "aten.lift_fresh_copy.default");
    let outputs: std::collections::HashSet<&String> = ir.outputs.iter().collect();
    let mut map: HashMap<String, String> = HashMap::new();
    for op in &ir.graph.ops {
        if let Operator::Aten { target, args, outputs: outs, .. } = op {
            if is_identity(target) && outs.len() == 1 && !outputs.contains(&outs[0]) {
                if let Some(AtenArg::Act(src)) = args.first() {
                    // Chase chains (alias of alias).
                    let src = map.get(src).cloned().unwrap_or_else(|| src.clone());
                    map.insert(outs[0].clone(), src);
                }
            }
        }
    }
    if map.is_empty() {
        return 0;
    }
    // Keep aliases whose consumers can't be rewritten.
    let mut keep: std::collections::HashSet<String> = std::collections::HashSet::new();
    for op in &ir.graph.ops {
        let ins = op.input_names();
        if ins.iter().any(|n| map.contains_key(n)) {
            let mut probe = op.clone();
            if !rename_inputs(&mut probe, &HashMap::new()) {
                for n in ins.into_iter().filter(|n| map.contains_key(n)) {
                    keep.insert(n);
                }
            }
        }
    }
    map.retain(|k, _| !keep.contains(k));
    if map.is_empty() {
        return 0;
    }
    let before = ir.graph.ops.len();
    let ops = std::mem::take(&mut ir.graph.ops);
    ir.graph.ops = ops
        .into_iter()
        .filter(|op| !matches!(op, Operator::Aten { target, outputs, .. } if is_identity(target) && outputs.len() == 1 && map.contains_key(&outputs[0])))
        .map(|mut op| {
            rename_inputs(&mut op, &map);
            op
        })
        .collect();
    before - ir.graph.ops.len()
}

#[cfg(test)]
mod alias_tests {
    use super::*;
    use crate::graph::{ComputeGraph, GRAPH_IR_VERSION};

    #[test]
    fn folds_alias_chains_and_keeps_outputs() {
        let mut g = ComputeGraph::new();
        g.add_op(aten_op("aten.alias.default", vec![AtenArg::Act("x".into())], "a1".into()));
        g.add_op(aten_op("aten.alias.default", vec![AtenArg::Act("a1".into())], "a2".into()));
        g.add_op(aten_op("aten.neg.default", vec![AtenArg::Act("a2".into())], "n".into()));
        g.add_op(aten_op("aten.alias.default", vec![AtenArg::Act("n".into())], "out".into()));
        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION, model_type: "t".into(), task: "causal_lm".into(),
            inputs: vec!["x".into()], outputs: vec!["out".into()], meta: Default::default(), graph: g,
        };
        assert_eq!(fold_aliases(&mut ir), 2);
        assert_eq!(ir.graph.ops.len(), 2);
        assert!(matches!(&ir.graph.ops[0], Operator::Aten { target, args, .. }
            if target == "aten.neg.default" && args[0] == AtenArg::Act("x".into())));
    }
}


pub(super) fn permute_dims(op: &Operator) -> Option<(String, Vec<i64>, String)> {
    let Operator::Aten { target, args, outputs, .. } = op else { return None };
    if target != "aten.permute.default" || outputs.len() != 1 {
        return None;
    }
    match (args.first(), args.get(1)) {
        (Some(AtenArg::Act(x)), Some(AtenArg::Ints(d))) => {
            let n = d.len() as i64;
            let dims: Vec<i64> = d.iter().map(|&v| if v < 0 { v + n } else { v }).collect();
            // Malformed IR (dims outside the rank) is left for the executor to reject.
            if dims.iter().any(|&v| v < 0 || v >= n) {
                return None;
            }
            Some((x.clone(), dims, outputs[0].clone()))
        }
        _ => None,
    }
}

/// Remove layout round-trips the exporter leaves around attention:
/// - `permute(permute(x, p1), p2)` whose composition is the identity -> `x`
///   (as an alias, folded later);
/// - `permute(rope_neox(permute(x, [0,2,1,3])), [0,2,1,3])` ->
///   `rope_neox_thd(x)`, rotating in place in `[B, T, H, D]`.
/// Only when every intermediate has exactly one consumer.
fn fold_permutes(ir: &mut GraphIr) -> usize {
    let mut consumers: HashMap<String, usize> = HashMap::new();
    for op in &ir.graph.ops {
        for n in op.input_names() {
            *consumers.entry(n).or_insert(0) += 1;
        }
    }
    let outputs: std::collections::HashSet<String> = ir.outputs.iter().cloned().collect();
    let single = |n: &str| consumers.get(n) == Some(&1) && !outputs.contains(n);
    let producer: HashMap<String, usize> = ir
        .graph
        .ops
        .iter()
        .enumerate()
        .flat_map(|(i, op)| op.output_names().into_iter().map(move |n| (n, i)))
        .collect();
    let swap = [0i64, 2, 1, 3];
    let mut remove = vec![false; ir.graph.ops.len()];
    let mut replace: HashMap<usize, Operator> = HashMap::new();
    let mut folded = 0usize;
    for i in 0..ir.graph.ops.len() {
        let Some((src, d2, out)) = permute_dims(&ir.graph.ops[i]) else { continue };
        let Some(&j) = producer.get(&src) else { continue };
        if remove[j] || replace.contains_key(&j) || !single(&src) {
            continue;
        }
        // Case 1: permute(permute(x, d1), d2) == x
        if let Some((x, d1, _)) = permute_dims(&ir.graph.ops[j]) {
            if d1.len() == d2.len() && (0..d2.len()).all(|k| d1[d2[k] as usize] == k as i64) {
                remove[j] = true;
                replace.insert(i, aten_op("aten.alias.default", vec![AtenArg::Act(x)], out));
                folded += 1;
            }
            continue;
        }
        // Case 2: permute(rope(permute(x, swap)), swap) -> rope_thd(x)
        if d2 != swap {
            continue;
        }
        let Operator::Aten { target, args, .. } = &ir.graph.ops[j] else { continue };
        if target != "aten._fused_rope_neox.default" {
            continue;
        }
        let (Some(AtenArg::Act(rin)), Some(cos), Some(sin)) = (args.first(), args.get(1), args.get(2)) else { continue };
        let Some(&k) = producer.get(rin) else { continue };
        if remove[k] || replace.contains_key(&k) || !single(rin) {
            continue;
        }
        let Some((x, d1, _)) = permute_dims(&ir.graph.ops[k]) else { continue };
        if d1 != swap {
            continue;
        }
        remove[j] = true;
        remove[k] = true;
        replace.insert(i, aten_op("aten._fused_rope_neox_thd.default", vec![AtenArg::Act(x), cos.clone(), sin.clone()], out));
        folded += 1;
    }
    if folded == 0 {
        return 0;
    }
    let ops = std::mem::take(&mut ir.graph.ops);
    ir.graph.ops = ops
        .into_iter()
        .enumerate()
        .filter_map(|(i, op)| if remove[i] { None } else { Some(replace.remove(&i).unwrap_or(op)) })
        .collect();
    folded
}

#[cfg(test)]
mod permute_tests {
    use super::*;
    use crate::graph::{ComputeGraph, GRAPH_IR_VERSION};

    #[test]
    fn rope_round_trip_becomes_thd_and_identity_pairs_vanish() {
        let p = |x: &str, out: &str| aten_op("aten.permute.default", vec![AtenArg::Act(x.into()), AtenArg::Ints(vec![0, 2, 1, 3])], out.into());
        let mut g = ComputeGraph::new();
        g.add_op(p("q", "q1"));
        g.add_op(aten_op("aten._fused_rope_neox.default", vec![AtenArg::Act("q1".into()), AtenArg::Act("c".into()), AtenArg::Act("s".into())], "qr".into()));
        g.add_op(p("qr", "q2"));
        g.add_op(p("v", "v1"));
        g.add_op(p("v1", "v2"));
        g.add_op(aten_op("aten.add.Tensor", vec![AtenArg::Act("q2".into()), AtenArg::Act("v2".into())], "out".into()));
        let mut ir = GraphIr { version: GRAPH_IR_VERSION, model_type: "t".into(), task: "causal_lm".into(),
            inputs: vec!["q".into(), "v".into(), "c".into(), "s".into()], outputs: vec!["out".into()], meta: Default::default(), graph: g };
        assert_eq!(fold_permutes(&mut ir), 2);
        assert_eq!(fold_aliases(&mut ir), 1);
        assert_eq!(ir.graph.ops.len(), 2);
        assert!(matches!(&ir.graph.ops[0], Operator::Aten { target, .. } if target == "aten._fused_rope_neox_thd.default"));
        assert!(matches!(&ir.graph.ops[1], Operator::Aten { args, .. } if args[1] == AtenArg::Act("v".into())));
    }
}

#[cfg(test)]
mod ssm_primitive_tests {
    use super::*;
    use crate::graph::{ComputeGraph, GRAPH_IR_VERSION};

    fn meta() -> ModelMeta {
        let dir = std::env::temp_dir().join(format!("llm_ssm_fuse_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let cfg = r#"{"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,
            "num_key_value_heads":2,"intermediate_size":128,"hidden_act":"silu","vocab_size":100,"rms_norm_eps":1e-6}"#;
        std::fs::write(dir.join("config.json"), cfg).expect("write config");
        crate::model::config::parse_config(&dir.join("config.json")).expect("parse config")
    }

    /// `transpose -> llm.causal_conv1d -> transpose` (the HF hook call site)
    /// becomes one stateful conv op with no permutes left; the delta rule
    /// maps to `GatedDeltaRule`; state ids are distinct per occurrence.
    #[test]
    fn maps_hooks_to_stateful_ops_and_cancels_transposes() {
        let tr = |x: &str, out: &str| aten_op("aten.permute.default", vec![AtenArg::Act(x.into()), AtenArg::Ints(vec![0, 2, 1])], out.into());
        let mut g = ComputeGraph::new();
        g.add_op(tr("x", "xt"));
        g.add_op(aten_op(
            "llm.causal_conv1d.default",
            vec![AtenArg::Act("xt".into()), AtenArg::Weight("conv.w".into()), AtenArg::None, AtenArg::Str("silu".into())],
            "c".into(),
        ));
        g.add_op(tr("c", "ct"));
        let gdr_args = ["ct", "k", "v", "g", "b"].iter().map(|n| AtenArg::Act((*n).into())).chain([AtenArg::Bool(true)]).collect();
        g.add_op(aten_op("llm.gated_delta_rule.default", gdr_args, "out".into()));
        let mut ir = GraphIr {
            version: GRAPH_IR_VERSION,
            model_type: "t".into(),
            task: "causal_lm".into(),
            inputs: ["x", "k", "v", "g", "b"].iter().map(|s| s.to_string()).collect(),
            outputs: vec!["out".into()],
            meta: Default::default(),
            graph: g,
        };
        let stats = fuse_causal_lm(&mut ir, &meta()).expect("fuse");
        assert_eq!(stats.ssm_primitives_fused, 2);
        let ops = &ir.graph.ops;
        assert!(!ops.iter().any(|o| matches!(o, Operator::Aten { target, .. } if target.contains("permute"))), "{ops:?}");
        let conv = ops.iter().find_map(|o| match o {
            Operator::CausalConv1d { input, silu, state_id, output, .. } => Some((input.clone(), *silu, *state_id, output.clone())),
            _ => None,
        });
        let (cin, silu, cid, cout) = conv.expect("conv op");
        assert_eq!(cin, "x");
        assert!(silu);
        let gdr = ops.iter().find_map(|o| match o {
            Operator::GatedDeltaRule { q, l2norm, state_id, .. } => Some((q.clone(), *l2norm, *state_id)),
            _ => None,
        });
        let (q, l2, gid) = gdr.expect("delta rule op");
        assert_eq!(q, cout);
        assert!(l2);
        assert_ne!(cid, gid);
    }
}
