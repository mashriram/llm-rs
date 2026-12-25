//! GPTQ dequantization (non-act-order / `desc_act: false` layout).
//!
//! Format confirmed by direct inspection of a real repo's safetensors header
//! (`TheBloke/Llama-2-7B-Chat-GPTQ`, `quant_method: "gptq"`, `desc_act:
//! false`, `sym: true`, `group_size: 128`, `bits: 4`), not assumed from
//! memory:
//!   - `qweight`: I32, shape `[in_features/8, out_features]` - 8 packed
//!     int4 values per int32, packed along the INPUT axis (opposite of
//!     AWQ, which packs along the output axis).
//!   - `qzeros`:  I32, shape `[in_features/group_size, out_features/8]`.
//!   - `scales`:  F16, shape `[in_features/group_size, out_features]`.
//!   - `g_idx`:   I32, shape `[in_features]` - per-input-row group index.
//!     With `desc_act: false` this is just `[0]*group_size + [1]*group_size
//!     + ...` (sequential), but is read and honored rather than assumed, so
//!     an act-order (`desc_act: true`) file with a permuted `g_idx` degrades
//!     to a correctness-preserving slow path (see below) instead of
//!     silently producing wrong output.
//!
//! Dequantized weight: `w[k, n] = (unpack(qweight)[k, n] - (unpack(qzeros)[g_idx[k], n] + 1)) * scales[g_idx[k], n]`.
//! The `+ 1` holds for the original asymmetric format only, see [`ZeroPoint`].
//! The `+ 1` on the zero-point is a well-documented AutoGPTQ export quirk,
//! not a typo - GPTQ's reference dequant kernel applies it.
//!
//! IMPORTANT — unverified numerically, same caveat as `awq.rs`: this has not
//! been checked against a real GPTQ model's dequantized output from Python
//! (`transformers`/`auto-gptq`) on real hardware. Do that before trusting it
//! beyond a first correctness pass.

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use llm_kernel::group_q4::GroupCodes;

/// Returns `Some((base_name, kind))` if `name` is one of GPTQ's per-linear
/// tensor suffixes, so the safetensors-loading pass can group them.
pub fn gptq_component(name: &str) -> Option<(&str, &'static str)> {
    for (suffix, kind) in [
        (".qweight", "qweight"),
        (".qzeros", "qzeros"),
        (".scales", "scales"),
        (".g_idx", "g_idx"),
    ] {
        if let Some(base) = name.strip_suffix(suffix) {
            return Some((base, kind));
        }
    }
    None
}

/// How a checkpoint's zero points are to be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroPoint {
    /// Symmetric weights: always the middle code. What is stored differs
    /// between exporters and is not used, as in other engines.
    Middle,
    /// As stored (`gptq_v2`).
    Stored,
    /// One more than stored (the original format).
    StoredPlusOne,
}

impl ZeroPoint {
    /// The rule `config.json`'s `quantization_config` asks for.
    pub fn from_config(q: &serde_json::Value) -> Self {
        if q.get("sym").and_then(|v| v.as_bool()) == Some(true) {
            Self::Middle
        } else if q.get("checkpoint_format").and_then(|v| v.as_str()) == Some("gptq_v2") {
            Self::Stored
        } else {
            Self::StoredPlusOne
        }
    }

    fn of(self, stored: u32) -> f32 {
        match self {
            Self::Middle => 8.0,
            Self::Stored => stored as f32,
            Self::StoredPlusOne => (stored + 1) as f32,
        }
    }
}

/// Dequantizes one GPTQ linear layer's packed weight into a dense tensor.
///
/// `qweight`: I32 `[in_features/8, out_features]`.
/// `qzeros`:  I32 `[in_features/group_size, out_features/8]`.
/// `scales`:  F16/F32 `[in_features/group_size, out_features]`.
/// `g_idx`:   optional I32 `[in_features]`; when absent, `k / group_size` is
///            used (equivalent to the `desc_act: false` sequential case).
///
/// Returns a dense `[out_features, in_features]` tensor in `scales`' dtype,
/// on `device`, matching the same `[out, in]` HF `nn.Linear` convention
/// `dequantize_awq_linear` returns.
pub fn dequantize_gptq_linear(
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    g_idx: Option<&Tensor>,
    group_size: usize,
    zero_point: ZeroPoint,
    device: &Device,
) -> Result<Tensor> {
    let (packed_in, out_features) = qweight.dims2()?;
    let in_features = packed_in * 8;
    let (n_groups, packed_out_zeros) = qzeros.dims2()?;
    if packed_out_zeros * 8 != out_features {
        return Err(anyhow!(
            "GPTQ qweight/qzeros out-axis mismatch: qweight has {} out_features, qzeros implies {}",
            out_features, packed_out_zeros * 8
        ));
    }
    if n_groups != in_features.div_ceil(group_size) {
        return Err(anyhow!(
            "GPTQ qzeros row count {} does not match in_features {} / group_size {}",
            n_groups, in_features, group_size
        ));
    }

    let qweight_u32 = qweight.to_dtype(DType::U32)?.to_vec2::<u32>()?;
    let qzeros_u32 = qzeros.to_dtype(DType::U32)?.to_vec2::<u32>()?;
    let scales_f32 = scales.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let g_idx_vec: Vec<usize> = match g_idx {
        Some(g) => g.to_dtype(DType::U32)?.to_vec1::<u32>()?.into_iter().map(|v| v as usize).collect(),
        None => (0..in_features).map(|k| k / group_size).collect(),
    };
    if g_idx_vec.len() != in_features {
        return Err(anyhow!("GPTQ g_idx length {} does not match in_features {}", g_idx_vec.len(), in_features));
    }

    // GPTQ packs 8 int4 rows per int32 sequentially (row 0 = bits 0..4, row 1
    // = bits 4..8, ...) - no AWQ-style interleave.
    let mut dequant = vec![0f32; in_features * out_features];
    for k in 0..in_features {
        let packed_row = k / 8;
        let shift_in_row = ((k % 8) * 4) as u32;
        let group = g_idx_vec[k];
        for n in 0..out_features {
            let w_word = qweight_u32[packed_row][n];
            let w_nibble = (w_word >> shift_in_row) & 0xF;

            let packed_col = n / 8;
            let shift_in_col = ((n % 8) * 4) as u32;
            let z_word = qzeros_u32[group][packed_col];
            let z_nibble = (z_word >> shift_in_col) & 0xF;

            let scale = scales_f32[group][n];
            dequant[k * out_features + n] = (w_nibble as f32 - zero_point.of(z_nibble)) * scale;
        }
    }

    let t = Tensor::from_vec(dequant, (in_features, out_features), device)?;
    let t = t.transpose(0, 1)?.contiguous()?; // -> [out_features, in_features]
    Ok(t.to_dtype(scales.dtype())?)
}

/// The layer's 4-bit codes with their scales, unrounded. `None` when `g_idx`
/// assigns inputs to groups out of order (`desc_act`): groups are then not
/// runs of consecutive inputs.
pub fn gptq_group_codes(
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    g_idx: Option<&Tensor>,
    group: usize,
    zero_point: ZeroPoint,
) -> Result<Option<GroupCodes>> {
    let (packed, n) = qweight.dims2()?;
    let k = packed * 8;
    let (groups, _) = scales.dims2()?;
    if group == 0 || groups != k.div_ceil(group) || n % 8 != 0 || qzeros.dims2()? != (groups, n / 8) || scales.dims2()? != (groups, n) {
        return Err(anyhow!(
            "GPTQ shapes disagree: qweight {:?}, qzeros {:?}, scales {:?}, group size {group}",
            qweight.dims(), qzeros.dims(), scales.dims()
        ));
    }
    if let Some(g) = g_idx {
        let g: Vec<u32> = g.to_dtype(DType::U32)?.to_vec1()?;
        if g.len() != k || g.iter().enumerate().any(|(i, &g)| g as usize != i / group) {
            return Ok(None);
        }
    }
    let words: Vec<u32> = qweight.to_dtype(DType::U32)?.flatten_all()?.to_vec1()?;
    let zeros: Vec<u32> = qzeros.to_dtype(DType::U32)?.flatten_all()?.to_vec1()?;
    let s: Vec<f32> = scales.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let mut w = GroupCodes::zeros(n, k, group);
    // Eight words, one cache line of codes, per output at a time.
    for c0 in (0..packed).step_by(8) {
        let len = (packed - c0).min(8);
        for o in 0..n {
            let at = o * k + c0 * 8;
            for (c, codes) in w.codes[at..at + len * 8].chunks_exact_mut(8).enumerate() {
                let word = words[(c0 + c) * n + o];
                for (b, code) in codes.iter_mut().enumerate() {
                    *code = (word >> (4 * b) & 15) as u8;
                }
            }
        }
    }
    for g in 0..groups {
        for o in 0..n {
            let zero = zero_point.of(zeros[g * (n / 8) + o / 8] >> (4 * (o % 8)) & 15);
            w.scales[o * groups + g] = s[g * n + o];
            w.offsets[o * groups + g] = -zero * s[g * n + o];
        }
    }
    Ok(Some(w))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round-trip check: pack 8 known nibble values in GPTQ's sequential
    /// (non-interleaved) row order, dequantize with zero=-1 (so the `+1`
    /// zero-point offset cancels to 0)/scale=1, and confirm the unpacked
    /// values land back in their original row positions. Verifies the
    /// unpacking logic is internally self-consistent - does NOT substitute
    /// for the real numerical check against a Python (auto-gptq/
    /// transformers) reference this module's doc comment calls for.
    #[test]
    fn gptq_sequential_order_round_trips() {
        let device = Device::Cpu;
        // logical_values[k]: output column 0's raw int4 weight for input row k
        // (GPTQ packs 8 input rows per int32, per output column).
        let logical_values: [u32; 8] = [10, 14, 11, 15, 12, 0, 13, 1];
        let mut packed_col0: u32 = 0;
        for (k, &v) in logical_values.iter().enumerate() {
            packed_col0 |= v << (k as u32 * 4);
        }
        // qweight: [in_features/8=1, out_features=8] - only column 0 is
        // meaningful; columns 1..8 are zero-filled and unchecked.
        let mut qweight_data = vec![0u32; 8];
        qweight_data[0] = packed_col0;
        let qweight = Tensor::from_vec(qweight_data, (1, 8), &device).unwrap();
        // qzeros: [n_groups=1, out_features/8=1], all-zero nibbles.
        let qzeros = Tensor::from_vec(vec![0u32], (1, 1), &device).unwrap();
        let scales = Tensor::from_vec(vec![1.0f32; 8], (1, 8), &device).unwrap();

        let dequant = dequantize_gptq_linear(&qweight, &qzeros, &scales, None, 8, ZeroPoint::StoredPlusOne, &device).unwrap();
        // dequantize_gptq_linear returns [out_features=8, in_features=8]; row 0
        // is output column 0 across all 8 input positions.
        let got: Vec<f32> = dequant.narrow(0, 0, 1).unwrap().squeeze(0).unwrap().to_vec1().unwrap();
        // formula: (w_nibble - (z_nibble + 1)) * scale = w_nibble - 1
        let expected: Vec<f32> = logical_values.iter().map(|&v| v as f32 - 1.0).collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn gptq_component_recognizes_all_four_suffixes() {
        assert_eq!(gptq_component("model.layers.0.mlp.down_proj.qweight"), Some(("model.layers.0.mlp.down_proj", "qweight")));
        assert_eq!(gptq_component("model.layers.0.mlp.down_proj.qzeros"), Some(("model.layers.0.mlp.down_proj", "qzeros")));
        assert_eq!(gptq_component("model.layers.0.mlp.down_proj.scales"), Some(("model.layers.0.mlp.down_proj", "scales")));
        assert_eq!(gptq_component("model.layers.0.mlp.down_proj.g_idx"), Some(("model.layers.0.mlp.down_proj", "g_idx")));
        assert_eq!(gptq_component("model.layers.0.input_layernorm.weight"), None);
    }

    #[test]
    fn symmetric_weights_ignore_the_stored_zero_point() {
        let rule = |j: &str| ZeroPoint::from_config(&serde_json::from_str(j).unwrap());
        // Exporters store 7 or 8 for the same symmetric weight.
        for stored in [7, 8] {
            assert_eq!(rule(r#"{"sym": true, "checkpoint_format": "gptq"}"#).of(stored), 8.0);
        }
        assert_eq!(rule(r#"{"sym": false, "checkpoint_format": "gptq_v2"}"#).of(5), 5.0);
        assert_eq!(rule(r#"{"sym": false}"#).of(5), 6.0);
        assert_eq!(rule("{}").of(7), 8.0);
    }

    /// A last group shorter than the rest, and one group per output.
    #[test]
    fn group_codes_match_the_dense_weight() -> Result<()> {
        let dev = Device::Cpu;
        let (n, k) = (16usize, 40usize);
        for (group, zero) in [(16usize, ZeroPoint::Middle), (32, ZeroPoint::Stored), (usize::MAX, ZeroPoint::StoredPlusOne)] {
            let groups = k.div_ceil(group);
            let word = |i: usize| (i as u32 + 1).wrapping_mul(0x9E37_79B9);
            let qweight = Tensor::from_vec((0..k * n / 8).map(word).collect::<Vec<_>>(), (k / 8, n), &dev)?;
            let qzeros = Tensor::from_vec((0..groups * n / 8).map(word).collect::<Vec<_>>(), (groups, n / 8), &dev)?;
            let scales = Tensor::from_vec((0..groups * n).map(|i| 0.01 + i as f32 * 1e-3).collect::<Vec<_>>(), (groups, n), &dev)?;
            let codes = gptq_group_codes(&qweight, &qzeros, &scales, None, group, zero)?.ok_or_else(|| anyhow!("in order"))?;
            let dense = dequantize_gptq_linear(&qweight, &qzeros, &scales, None, group, zero, &dev)?;
            let (a, b) = (codes.dequantize()?.to_vec2::<f32>()?, dense.to_dtype(DType::F32)?.to_vec2::<f32>()?);
            for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                assert!((x - y).abs() < 1e-4, "group {group}: {x} vs {y}");
            }
        }
        Ok(())
    }
}
