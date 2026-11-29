//! Native execution for universal Graph IR primitive operators
//! (`LayerNorm`, `GroupNorm`, `Conv2d`, `Conv1d`, `Reshape`, `Permute`,
//! `Concat`, `Slice`, `Softmax`, `Sub`, `Div`, `ScaledDotProductAttention`,
//! `Tanh`, `Sigmoid`, `Relu`, `Exp`).
//!
//! Separated from `candle.rs` for clean separation of concerns. Every op runs
//! hardware-agnostically on CUDA, Metal, and CPU, promoting numerically
//! sensitive reductions (LayerNorm, GroupNorm, Softmax, SDPA) to F32 to
//! prevent F16 overflow.

use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};
use crate::graph::ops::Operator;

/// Execute a universal IR primitive operator if `op` is one of them.
/// Returns `Ok(true)` if handled (output written to `tensors`), or `Ok(false)`
/// if `op` is a high-level decoder op handled directly by `CandleBackend`.
pub(crate) fn try_execute_ir_op<FWeight>(
    op: &Operator,
    tensors: &mut HashMap<String, Tensor>,
    mut get_weight: FWeight,
) -> Result<bool>
where
    FWeight: FnMut(&str) -> Result<Tensor>,
{
    let get_act = |map: &HashMap<String, Tensor>, name: &str| -> Result<Tensor> {
        map.get(name)
            .cloned()
            .ok_or_else(|| anyhow!("IR activation '{name}' not found in execution context"))
    };

    match op {
        Operator::LayerNorm { input, weight, bias, output, eps } => {
            let x = get_act(tensors, input)?;
            let orig_dtype = x.dtype();
            let dev = x.device().clone();
            let x_f32 = if orig_dtype == DType::F32 { x } else { x.to_dtype(DType::F32)? };
            let last_dim = x_f32.dim(candle_core::D::Minus1)?;
            let mean = (x_f32.sum_keepdim(candle_core::D::Minus1)? / (last_dim as f64))?;
            let diff = x_f32.broadcast_sub(&mean)?;
            let var = (diff.sqr()?.sum_keepdim(candle_core::D::Minus1)? / (last_dim as f64))?;
            let mut y = diff.broadcast_div(&(var + (*eps as f64))?.sqrt()?)?;
            if let Some(w_name) = weight {
                let w = get_weight(w_name)?.to_device(&dev)?.to_dtype(DType::F32)?;
                y = y.broadcast_mul(&w)?;
            }
            if let Some(b_name) = bias {
                let b = get_weight(b_name)?.to_device(&dev)?.to_dtype(DType::F32)?;
                y = y.broadcast_add(&b)?;
            }
            let out = if y.dtype() != orig_dtype { y.to_dtype(orig_dtype)? } else { y };
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::GroupNorm { input, weight, bias, num_groups, output, eps } => {
            let x = get_act(tensors, input)?;
            let orig_dtype = x.dtype();
            let dev = x.device().clone();
            let dims = x.dims().to_vec();
            if dims.len() < 2 {
                return Err(anyhow!("GroupNorm expects rank >= 2 ([N, C, ...]), got {:?}", dims));
            }
            let n = dims[0];
            let c = dims[1];
            let g = (*num_groups).max(1);
            if c % g != 0 {
                return Err(anyhow!("GroupNorm: channels {c} not divisible by num_groups {g}"));
            }
            let spatial: usize = dims[2..].iter().product::<usize>().max(1);
            let x_f32 = if orig_dtype == DType::F32 { x } else { x.to_dtype(DType::F32)? };
            let grouped = x_f32.reshape((n, g, (c / g) * spatial))?;
            let group_elems = ((c / g) * spatial) as f64;
            let mean = (grouped.sum_keepdim(2)? / group_elems)?;
            let diff = grouped.broadcast_sub(&mean)?;
            let var = (diff.sqr()?.sum_keepdim(2)? / group_elems)?;
            let mut y = diff.broadcast_div(&(var + (*eps as f64))?.sqrt()?)?.reshape(dims.as_slice())?;
            let mut affine_shape = vec![1usize; dims.len()];
            affine_shape[1] = c;
            if let Some(w_name) = weight {
                let w = get_weight(w_name)?.to_device(&dev)?.to_dtype(DType::F32)?.reshape(affine_shape.as_slice())?;
                y = y.broadcast_mul(&w)?;
            }
            if let Some(b_name) = bias {
                let b = get_weight(b_name)?.to_device(&dev)?.to_dtype(DType::F32)?.reshape(affine_shape.as_slice())?;
                y = y.broadcast_add(&b)?;
            }
            let out = if y.dtype() != orig_dtype { y.to_dtype(orig_dtype)? } else { y };
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Conv2d { input, weight, bias, stride, padding, dilation, groups, output } => {
            let x = get_act(tensors, input)?;
            let dev = x.device().clone();
            let w = get_weight(weight)?.to_device(&dev)?;
            let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x };
            let mut y = x_al.conv2d(&w, *padding, *stride, *dilation, *groups)?;
            if let Some(b_name) = bias {
                let b = get_weight(b_name)?.to_device(&dev)?.to_dtype(y.dtype())?;
                let c_out = y.dim(1)?;
                y = y.broadcast_add(&b.reshape((1, c_out, 1, 1))?)?;
            }
            tensors.insert(output.clone(), y);
            Ok(true)
        }
        Operator::Conv1d { input, weight, bias, stride, padding, dilation, groups, output } => {
            let x = get_act(tensors, input)?;
            let dev = x.device().clone();
            let w = get_weight(weight)?.to_device(&dev)?;
            let x_al = if x.dtype() != w.dtype() { x.to_dtype(w.dtype())? } else { x };
            let mut y = x_al.conv1d(&w, *padding, *stride, *dilation, *groups)?;
            if let Some(b_name) = bias {
                let b = get_weight(b_name)?.to_device(&dev)?.to_dtype(y.dtype())?;
                let c_out = y.dim(1)?;
                y = y.broadcast_add(&b.reshape((1, c_out, 1))?)?;
            }
            tensors.insert(output.clone(), y);
            Ok(true)
        }
        Operator::Reshape { input, shape, output } => {
            let x = get_act(tensors, input)?;
            let total = x.elem_count();
            let mut resolved: Vec<usize> = Vec::with_capacity(shape.len());
            let mut neg_idx: Option<usize> = None;
            let mut known_prod: usize = 1;
            for (i, &d) in shape.iter().enumerate() {
                if d == -1 {
                    if neg_idx.is_some() {
                        return Err(anyhow!("Reshape: multiple -1 dims in {:?}", shape));
                    }
                    neg_idx = Some(i);
                    resolved.push(0);
                } else if d < 0 {
                    return Err(anyhow!("Reshape: invalid negative dim {d} in {:?}", shape));
                } else {
                    let du = d as usize;
                    known_prod = known_prod.saturating_mul(du);
                    resolved.push(du);
                }
            }
            if let Some(idx) = neg_idx {
                if known_prod == 0 || total % known_prod != 0 {
                    return Err(anyhow!("Reshape: elem_count {total} not divisible by {known_prod} for {:?}", shape));
                }
                resolved[idx] = total / known_prod;
            }
            let out = x.contiguous()?.reshape(resolved.as_slice())?;
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Permute { input, dims, output } => {
            let x = get_act(tensors, input)?;
            let out = x.permute(dims.as_slice())?.contiguous()?;
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Concat { inputs, dim, output } => {
            if inputs.is_empty() {
                return Err(anyhow!("Concat: empty inputs"));
            }
            let mut parts: Vec<Tensor> = Vec::with_capacity(inputs.len());
            for name in inputs {
                parts.push(get_act(tensors, name)?);
            }
            let target_dtype = if parts.iter().any(|t| t.dtype() == DType::F32) {
                DType::F32
            } else {
                parts[0].dtype()
            };
            let aligned: Vec<Tensor> = parts
                .into_iter()
                .map(|t| if t.dtype() != target_dtype { t.to_dtype(target_dtype) } else { Ok(t) })
                .collect::<candle_core::Result<Vec<_>>>()?;
            let refs: Vec<&Tensor> = aligned.iter().collect();
            let out = Tensor::cat(&refs, *dim)?;
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Slice { input, dim, start, len, output } => {
            let x = get_act(tensors, input)?;
            let out = x.narrow(*dim, *start, *len)?.contiguous()?;
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Softmax { input, dim, output } => {
            let x = get_act(tensors, input)?;
            let rank = x.rank() as i64;
            let axis = if *dim < 0 { rank + *dim } else { *dim };
            if axis < 0 || axis >= rank {
                return Err(anyhow!("Softmax: dim {dim} out of range for rank {rank}"));
            }
            let orig_dtype = x.dtype();
            let x_f32 = if orig_dtype == DType::F32 { x } else { x.to_dtype(DType::F32)? };
            let y = candle_nn::ops::softmax(&x_f32, axis as usize)?;
            let out = if orig_dtype != DType::F32 { y.to_dtype(orig_dtype)? } else { y };
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Sub { lhs, rhs, output } => {
            let (l, r) = promote_pair(get_act(tensors, lhs)?, get_act(tensors, rhs)?)?;
            tensors.insert(output.clone(), l.broadcast_sub(&r)?);
            Ok(true)
        }
        Operator::Div { lhs, rhs, output } => {
            let (l, r) = promote_pair(get_act(tensors, lhs)?, get_act(tensors, rhs)?)?;
            tensors.insert(output.clone(), l.broadcast_div(&r)?);
            Ok(true)
        }
        Operator::ScaledDotProductAttention { q, k, v, scale, is_causal, output } => {
            // Expects [B, H, Q_len, D] and [B, H_kv, K_len, D]
            let q_t = get_act(tensors, q)?;
            let k_t = get_act(tensors, k)?;
            let v_t = get_act(tensors, v)?;
            let orig_dtype = q_t.dtype();
            let dev = q_t.device().clone();
            let q_f32 = q_t.to_dtype(DType::F32)?.contiguous()?;
            let mut k_f32 = k_t.to_dtype(DType::F32)?.contiguous()?;
            let mut v_f32 = v_t.to_dtype(DType::F32)?.contiguous()?;
            let (b, h_q, q_len, d) = q_f32.dims4()?;
            let (_, h_kv, k_len, _) = k_f32.dims4()?;
            if h_kv != h_q && h_kv > 0 && h_q % h_kv == 0 {
                let rep = h_q / h_kv;
                k_f32 = k_f32.unsqueeze(2)?.expand((b, h_kv, rep, k_len, d))?.reshape((b, h_q, k_len, d))?.contiguous()?;
                v_f32 = v_f32.unsqueeze(2)?.expand((b, h_kv, rep, k_len, d))?.reshape((b, h_q, k_len, d))?.contiguous()?;
            }
            let s = scale.unwrap_or_else(|| 1.0 / (d as f32).sqrt()) as f64;
            let mut scores = (q_f32.matmul(&k_f32.transpose(2, 3)?.contiguous()?)? * s)?;
            if *is_causal && q_len > 1 {
                let mut mask = vec![0.0f32; q_len * k_len];
                for qi in 0..q_len {
                    for ki in (qi + 1)..k_len {
                        mask[qi * k_len + ki] = f32::NEG_INFINITY;
                    }
                }
                let m_t = Tensor::from_vec(mask, (1, 1, q_len, k_len), &dev)?;
                scores = scores.broadcast_add(&m_t)?;
            }
            let probs = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?;
            let y = probs.matmul(&v_f32)?;
            let out = if orig_dtype != DType::F32 { y.to_dtype(orig_dtype)? } else { y };
            tensors.insert(output.clone(), out);
            Ok(true)
        }
        Operator::Tanh { input, output } => {
            let x = get_act(tensors, input)?;
            tensors.insert(output.clone(), x.tanh()?);
            Ok(true)
        }
        Operator::Sigmoid { input, output } => {
            let x = get_act(tensors, input)?;
            tensors.insert(output.clone(), candle_nn::ops::sigmoid(&x)?);
            Ok(true)
        }
        Operator::Relu { input, output } => {
            let x = get_act(tensors, input)?;
            tensors.insert(output.clone(), x.relu()?);
            Ok(true)
        }
        Operator::Exp { input, output } => {
            let x = get_act(tensors, input)?;
            tensors.insert(output.clone(), x.exp()?);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn promote_pair(lhs: Tensor, rhs: Tensor) -> Result<(Tensor, Tensor)> {
    if lhs.dtype() == rhs.dtype() {
        return Ok((lhs, rhs));
    }
    if lhs.dtype() == DType::F32 || rhs.dtype() == DType::F32 {
        Ok((
            if lhs.dtype() == DType::F32 { lhs } else { lhs.to_dtype(DType::F32)? },
            if rhs.dtype() == DType::F32 { rhs } else { rhs.to_dtype(DType::F32)? },
        ))
    } else {
        let d = lhs.dtype();
        Ok((lhs, rhs.to_dtype(d)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn ir_ops_layernorm_groupnorm_conv_sdpa_reshape() {
        let dev = Device::Cpu;
        let mut ctx: HashMap<String, Tensor> = HashMap::new();
        let mut weights: HashMap<String, Tensor> = HashMap::new();

        // LayerNorm test
        ctx.insert("x".into(), Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &dev).unwrap());
        weights.insert("ln.w".into(), Tensor::ones((4,), DType::F32, &dev).unwrap());
        weights.insert("ln.b".into(), Tensor::zeros((4,), DType::F32, &dev).unwrap());
        let handled = try_execute_ir_op(
            &Operator::LayerNorm {
                input: "x".into(),
                weight: Some("ln.w".into()),
                bias: Some("ln.b".into()),
                output: "x_ln".into(),
                eps: 1e-5,
            },
            &mut ctx,
            |n| Ok(weights.get(n).unwrap().clone()),
        ).unwrap();
        assert!(handled);
        let v: Vec<f32> = ctx["x_ln"].flatten_all().unwrap().to_vec1().unwrap();
        let mean: f32 = v.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "mean={mean}");

        // Reshape with -1 + Permute
        try_execute_ir_op(
            &Operator::Reshape { input: "x_ln".into(), shape: vec![1, 2, -1], output: "r".into() },
            &mut ctx,
            |_| unreachable!(),
        ).unwrap();
        assert_eq!(ctx["r"].dims(), &[1, 2, 2]);
        try_execute_ir_op(
            &Operator::Permute { input: "r".into(), dims: vec![0, 2, 1], output: "p".into() },
            &mut ctx,
            |_| unreachable!(),
        ).unwrap();
        assert_eq!(ctx["p"].dims(), &[1, 2, 2]);

        // GroupNorm [1, 4, 2, 2] with 2 groups
        ctx.insert("gn_in".into(), Tensor::arange(0.0f32, 16.0, &dev).unwrap().reshape((1, 4, 2, 2)).unwrap());
        try_execute_ir_op(
            &Operator::GroupNorm {
                input: "gn_in".into(),
                weight: None,
                bias: None,
                num_groups: 2,
                output: "gn_out".into(),
                eps: 1e-5,
            },
            &mut ctx,
            |_| unreachable!(),
        ).unwrap();
        assert_eq!(ctx["gn_out"].dims(), &[1, 4, 2, 2]);

        // Causal SDPA [1, 2, 3, 4]
        let qkv = Tensor::ones((1, 2, 3, 4), DType::F32, &dev).unwrap();
        ctx.insert("q".into(), qkv.clone());
        ctx.insert("k".into(), qkv.clone());
        ctx.insert("v".into(), qkv);
        try_execute_ir_op(
            &Operator::ScaledDotProductAttention {
                q: "q".into(),
                k: "k".into(),
                v: "v".into(),
                scale: None,
                is_causal: true,
                output: "attn".into(),
            },
            &mut ctx,
            |_| unreachable!(),
        ).unwrap();
        assert_eq!(ctx["attn"].dims(), &[1, 2, 3, 4]);
    }
}
