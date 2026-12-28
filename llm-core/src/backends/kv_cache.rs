//! Host-managed KV storage for the eager attention path.
//!
//! Two layers:
//! - the paged block store ([`BlockData`] per `(layer, block)`), optionally
//!   int8/int4 quantized after a Hadamard rotation, which is the source of
//!   truth the scheduler's block tables index into;
//! - a per-`(sequence, layer)` [`KvHistory`]: the same values dequantized and
//!   laid out token-major and contiguous (`[len, n_kv, head_dim]`), which is
//!   what attention reads. Decode appends in place (amortized O(1)); a cache
//!   miss (new or reused sequence, prefix reuse) rebuilds it from the blocks.

use std::collections::HashMap;

use anyhow::{anyhow, Result};
use candle_core::{DType, Tensor};

use crate::types::{BlockId, KvDtype};

/// One paged block of one layer: `[1, block_size, n_kv, head_dim]` values
/// (u8 when quantized) plus per-row scales `[1, block_size, n_kv, 1]`.
#[derive(Clone)]
pub(crate) struct BlockData {
    pub k: Tensor,
    pub k_scale: Option<Tensor>,
    pub v: Tensor,
    pub v_scale: Option<Tensor>,
}

/// `d x d` orthonormal matrix: a Sylvester Hadamard block over the largest
/// power of two <= d, identity on the remainder. Rotating K/Q by it spreads
/// outliers before int quantization without changing `q . k`.
pub(crate) fn generate_hadamard_orthogonal(d: usize) -> Vec<f32> {
    let mut p2 = 1;
    while p2 * 2 <= d {
        p2 *= 2;
    }
    let mut h_sub = vec![1.0f32; p2 * p2];
    let mut step = 1;
    while step < p2 {
        for i in 0..step {
            for j in 0..step {
                let val = h_sub[i * p2 + j];
                h_sub[i * p2 + (j + step)] = val;
                h_sub[(i + step) * p2 + j] = val;
                h_sub[(i + step) * p2 + (j + step)] = -val;
            }
        }
        step *= 2;
    }
    let scale = 1.0 / (p2 as f32).sqrt();
    let mut h = vec![0.0f32; d * d];
    for i in 0..p2 {
        for j in 0..p2 {
            h[i * d + j] = h_sub[i * p2 + j] * scale;
        }
    }
    for i in p2..d {
        h[i * d + i] = 1.0;
    }
    h
}

fn quant_range(dtype: KvDtype) -> (f32, f32) {
    match dtype {
        KvDtype::Q8 => (127.0, 128.0),
        KvDtype::Q4 => (7.0, 8.0),
        _ => (1.0, 0.0),
    }
}

/// Symmetric per-row (last dim) quantization to offset u8; returns
/// `(values, scales)`.
pub(crate) fn quantize(x: &Tensor, dtype: KvDtype, comp_dtype: DType) -> Result<(Tensor, Tensor)> {
    let (max_quant, offset) = quant_range(dtype);
    let max_val = x.abs()?.max_keepdim(3)?;
    let eps = Tensor::new(1e-5f32, x.device())?.to_dtype(comp_dtype)?;
    let scale = max_val.affine(1.0 / max_quant as f64, 0.0)?.broadcast_add(&eps)?;
    let rounded = x.broadcast_div(&scale)?.round()?;
    Ok((rounded.affine(1.0, offset as f64)?.to_dtype(DType::U8)?, scale))
}

/// Inverse of [`quantize`].
pub(crate) fn dequantize(u8_tensor: &Tensor, scale: &Tensor, dtype: KvDtype, comp_dtype: DType) -> Result<Tensor> {
    let (_, offset) = quant_range(dtype);
    let centered = u8_tensor.to_dtype(comp_dtype)?.affine(1.0, -offset as f64)?;
    Ok(centered.broadcast_mul(scale)?)
}

/// `block_tensor` with rows `start..start + chunk_len` of dim 1 replaced by
/// `slice_tensor`.
pub(crate) fn update_block_tensor(
    block_tensor: &Tensor,
    slice_tensor: &Tensor,
    start_offset: usize,
    chunk_len: usize,
) -> Result<Tensor> {
    // In place on Metal: a new tensor could take a buffer of any larger size,
    // see `kept_zeros`.
    if block_tensor.device().is_metal() {
        block_tensor.slice_set(&slice_tensor.contiguous()?, 1, start_offset)?;
        return Ok(block_tensor.clone());
    }
    let block_size = block_tensor.dim(1)?;
    let end_offset = start_offset + chunk_len;
    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
    if start_offset > 0 {
        parts.push(block_tensor.narrow(1, 0, start_offset)?);
    }
    parts.push(slice_tensor.clone());
    if end_offset < block_size {
        parts.push(block_tensor.narrow(1, end_offset, block_size - end_offset)?);
    }
    if parts.len() == 1 {
        return Ok(slice_tensor.clone());
    }
    Ok(Tensor::cat(&parts, 1)?)
}

/// Contiguous token-major K/V history of one sequence in one layer:
/// storage `[cap, n_kv, head_dim]`, rows `0..len` valid. Appends write in
/// place and the buffer doubles when full, so a decode step costs O(new
/// tokens) instead of re-copying the whole history (which made long-context
/// decode degrade with context length). [`KvHistory::view`] is a contiguous
/// narrow of the storage: attention kernels read it with no copy.
///
/// Views returned earlier stay valid after an append (rows they cover are
/// never rewritten); after a growth they keep pointing at the old buffer.
/// After [`KvHistory::truncate`] later appends write over the dropped rows.
pub(crate) struct KvHistory {
    k: Tensor,
    v: Tensor,
    len: usize,
}

impl KvHistory {
    const MIN_CAP: usize = 64;

    /// History initialised with `k`/`v` of shape `[len, n_kv, head_dim]`.
    pub fn new(k: &Tensor, v: &Tensor) -> Result<Self> {
        let len = k.dim(0)?;
        let mut h = Self::with_capacity(k, (len + 1).next_power_of_two().max(Self::MIN_CAP))?;
        h.append(k, v)?;
        Ok(h)
    }

    fn with_capacity(like: &Tensor, cap: usize) -> Result<Self> {
        let (_, n_kv, d) = like.dims3()?;
        let z = || llm_kernel::weight_view::kept_zeros((cap, n_kv, d), like.dtype(), like.device());
        Ok(Self { k: z()?, v: z()?, len: 0 })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Appends `[t, n_kv, head_dim]` rows (cast to the history's dtype).
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<()> {
        let t = k_new.dim(0)?;
        if v_new.dim(0)? != t {
            return Err(anyhow!("kv history append: k has {t} rows, v has {}", v_new.dim(0)?));
        }
        let cap = self.k.dim(0)?;
        if self.len + t > cap {
            let mut grown = Self::with_capacity(&self.k, (self.len + t).next_power_of_two())?;
            let (k_old, v_old) = self.view()?;
            grown.k.slice_set(&k_old, 0, 0)?;
            grown.v.slice_set(&v_old, 0, 0)?;
            grown.len = self.len;
            *self = grown;
        }
        let prep = |x: &Tensor| -> Result<Tensor> {
            let x = if x.dtype() != self.k.dtype() { x.to_dtype(self.k.dtype())? } else { x.clone() };
            Ok(x.contiguous()?)
        };
        self.k.slice_set(&prep(k_new)?, 0, self.len)?;
        self.v.slice_set(&prep(v_new)?, 0, self.len)?;
        self.len += t;
        Ok(())
    }

    /// Drops all but the first `len` rows.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// `[len, n_kv, head_dim]` contiguous views of the valid rows.
    pub fn view(&self) -> Result<(Tensor, Tensor)> {
        Ok((self.k.narrow(0, 0, self.len)?, self.v.narrow(0, 0, self.len)?))
    }
}

/// Rebuilds a sequence's history for `src_layer` from the block store: the
/// first `total_len` rows across `block_table`, dequantized to
/// `compute_dtype`. The slow path, taken only on a history-cache miss.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rebuild_history(
    store: &HashMap<(usize, BlockId), BlockData>,
    src_layer: usize,
    block_table: &[BlockId],
    total_len: usize,
    block_size: usize,
    dtype: KvDtype,
    compute_dtype: DType,
) -> Result<KvHistory> {
    let n_blocks = total_len.div_ceil(block_size).min(block_table.len());
    let quantized = matches!(dtype, KvDtype::Q8 | KvDtype::Q4);
    let mut k_blocks = Vec::with_capacity(n_blocks);
    let mut v_blocks = Vec::with_capacity(n_blocks);
    for &block_id in &block_table[..n_blocks] {
        let b = store
            .get(&(src_layer, block_id))
            .ok_or_else(|| anyhow!("KV block {block_id} not found for layer {src_layer}"))?;
        let (k, v) = if quantized {
            let ks = b.k_scale.as_ref().ok_or_else(|| anyhow!("quantized KV block {block_id} has no k scale"))?;
            let vs = b.v_scale.as_ref().ok_or_else(|| anyhow!("quantized KV block {block_id} has no v scale"))?;
            (dequantize(&b.k, ks, dtype, compute_dtype)?, dequantize(&b.v, vs, dtype, compute_dtype)?)
        } else {
            (b.k.clone(), b.v.clone())
        };
        k_blocks.push(k.squeeze(0)?);
        v_blocks.push(v.squeeze(0)?);
    }
    if n_blocks * block_size < total_len {
        return Err(anyhow!(
            "KV history for layer {src_layer}: {total_len} tokens but only {n_blocks} blocks of {block_size}"
        ));
    }
    let k = Tensor::cat(&k_blocks, 0)?.narrow(0, 0, total_len)?;
    let v = Tensor::cat(&v_blocks, 0)?.narrow(0, 0, total_len)?;
    KvHistory::new(&k, &v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn hadamard_is_orthogonal() {
        let d = 128;
        let dev = &Device::Cpu;
        let h = Tensor::from_vec(generate_hadamard_orthogonal(d), (d, d), dev).unwrap();
        let eye = h.matmul(&h.t().unwrap()).unwrap();
        let diff = (eye - Tensor::eye(d, DType::F32, dev).unwrap()).unwrap().abs().unwrap();
        assert!(diff.max_all().unwrap().to_scalar::<f32>().unwrap() < 1e-4);
    }

    #[test]
    fn kv_quantization_round_trips() {
        let x = Tensor::from_slice(&[1.0f32, -2.0, 3.5, -4.0, 0.5, 0.0], (1, 1, 1, 6), &Device::Cpu).unwrap();
        for (dt, tol) in [(KvDtype::Q8, 0.1f32), (KvDtype::Q4, 0.7)] {
            let (q, s) = quantize(&x, dt, DType::F32).unwrap();
            let deq = dequantize(&q, &s, dt, DType::F32).unwrap();
            let diff = (&x - &deq).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(diff < tol, "{dt:?}: max diff {diff}");
        }
    }

    #[test]
    fn history_appends_in_place_and_grows() {
        let dev = &Device::Cpu;
        let rows = |a: f32, t: usize| Tensor::arange(a, a + (t * 2 * 3) as f32, dev).unwrap().reshape((t, 2, 3)).unwrap();
        let mut h = KvHistory::new(&rows(0.0, 5), &rows(100.0, 5)).unwrap();
        let early = h.view().unwrap().0;
        let mut want_k = vec![rows(0.0, 5)];
        for step in 0..70 {
            let k = rows(1000.0 + step as f32 * 6.0, 1);
            h.append(&k, &k).unwrap();
            want_k.push(k);
        }
        assert_eq!(h.len(), 75);
        let (k, v) = h.view().unwrap();
        assert!(k.is_contiguous());
        let want = Tensor::cat(&want_k, 0).unwrap();
        let diff = (k - &want).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(diff, 0.0);
        assert_eq!(v.dim(0).unwrap(), 75);
        // A view taken before the appends still shows its 5 original rows.
        let d0 = (early - rows(0.0, 5)).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert_eq!(d0, 0.0);
    }
}
