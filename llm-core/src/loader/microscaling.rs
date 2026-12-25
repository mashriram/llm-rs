//! Loaders & dequantizers for modern sub-byte / microscaling quantization formats:
//!
//! 1. **NVFP4** (NVIDIA Blackwell / ModelOpt): 4-bit E2M1 nibbles packed 2 per
//!    `U8` byte, per-16-element `F8_E4M3` block scale (`weight_scale`), and
//!    optional per-tensor `F32` global scale (`weight_scale_2`).
//! 2. **MXFP4** (OCP Microscaling FP4): 4-bit E2M1 nibbles packed 2 per `U8`,
//!    per-32-element `E8M0` shared power-of-two exponent (`weight_scale` as `U8`,
//!    value = `2^(e - 127)`).
//! 3. **MXFP8** (OCP Microscaling FP8): 8-bit `F8_E4M3` (or `F8_E5M2`) weights
//!    with per-32-element `E8M0` shared power-of-two exponent (`U8`).
//! 4. **Ternary / BitNet 1.58-bit (`{-1, 0, +1}`)**: 2-bit packed trits (4 per
//!    `U8` byte: `0 -> -1`, `1 -> 0`, `2 -> +1`, or signed 2-bit) multiplied by
//!    a per-tensor or per-channel `weight_scale`.
//!
//! All four dequantize one layer at a time on CPU into F32 and feed straight
//! into `backends::linear::pack_dense_to_qmatmul` (`QTensor::quantize_onto`),
//! so every format runs hardware-agnostically on CUDA, Metal, and CPU.

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};
use crate::loader::compressed_tensors::fp8_e4m3fn_to_f32;

/// IEEE-754 / OCP FP4 E2M1 lookup table (4-bit: 1 sign bit, 2 exp bits, 1 mant bit, bias=1).
pub const FP4_E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode an OCP E8M0 shared exponent byte to `f32`: `2^(e - 127)` (`0xFF` = NaN).
#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xFF {
        f32::NAN
    } else if b == 0 {
        // 2^-127
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((b as u32) << 23)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MicroscalingFormat {
    NvFp4 { block_size: usize },
    MxFp4 { block_size: usize },
    MxFp8 { block_size: usize },
    Ternary,
}

/// Detect NVFP4, MXFP4, MXFP8, or BitNet/Ternary from HF `config.json`.
pub fn detect_microscaling_quant(config: &serde_json::Value) -> Option<MicroscalingFormat> {
    let qc = config.get("quantization_config")?;
    let method = qc.get("quant_method").and_then(|v| v.as_str()).unwrap_or("").to_lowercase();
    let fmt = qc.get("format").and_then(|v| v.as_str()).unwrap_or("").to_lowercase();

    if method == "nvfp4" || fmt == "nvfp4-pack-quantized" || method == "modelopt" && fmt.contains("nvfp4") {
        let bs = qc.get("group_size").or_else(|| qc.get("block_size")).and_then(|v| v.as_u64()).unwrap_or(16) as usize;
        return Some(MicroscalingFormat::NvFp4 { block_size: bs.max(1) });
    }
    if method == "mxfp4" || fmt.contains("mxfp4") {
        let bs = qc.get("group_size").or_else(|| qc.get("block_size")).and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        return Some(MicroscalingFormat::MxFp4 { block_size: bs.max(1) });
    }
    if method == "mxfp8" || fmt.contains("mxfp8") {
        let bs = qc.get("group_size").or_else(|| qc.get("block_size")).and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        return Some(MicroscalingFormat::MxFp8 { block_size: bs.max(1) });
    }
    if method == "bitnet" || method == "ternary" || method == "bitlinear" || fmt.contains("ternary") {
        return Some(MicroscalingFormat::Ternary);
    }
    None
}

/// Dequantize an NVFP4 weight (`U8` packed 2 E2M1 nibbles/byte, `[out, in/2]`)
/// with per-block `F8_E4M3` (or F32) `weight_scale` and optional scalar `weight_scale_2`.
pub fn dequantize_nvfp4_linear(
    weight_u8: &Tensor,
    block_scale: &Tensor,
    global_scale: Option<&Tensor>,
    block_size: usize,
    device: &Device,
) -> Result<Tensor> {
    let (out_features, packed_cols) = weight_u8.dims2()?;
    let in_features = packed_cols * 2;
    let packed: Vec<u8> = weight_u8.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;

    let scales: Vec<f32> = if block_scale.dtype() == DType::U8 {
        let raw: Vec<u8> = block_scale.flatten_all()?.to_vec1()?;
        raw.into_iter().map(fp8_e4m3fn_to_f32).collect()
    } else {
        block_scale.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?
    };
    let g_scale = match global_scale {
        Some(t) => t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?.first().copied().unwrap_or(1.0),
        None => 1.0,
    };
    let n_blocks = in_features.div_ceil(block_size.max(1));
    if scales.len() < out_features * n_blocks {
        return Err(anyhow!("NVFP4: scale count {} < expected {}", scales.len(), out_features * n_blocks));
    }

    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let row_p = &packed[r * packed_cols..(r + 1) * packed_cols];
        let row_s = &scales[r * n_blocks..(r + 1) * n_blocks];
        let row_o = &mut out[r * in_features..(r + 1) * in_features];
        for (p_idx, &b) in row_p.iter().enumerate() {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let s0 = row_s[(c0 / block_size).min(n_blocks - 1)] * g_scale;
            let s1 = row_s[(c1 / block_size).min(n_blocks - 1)] * g_scale;
            row_o[c0] = FP4_E2M1_TABLE[(b & 0x0F) as usize] * s0;
            row_o[c1] = FP4_E2M1_TABLE[((b >> 4) & 0x0F) as usize] * s1;
        }
    }
    Ok(Tensor::from_vec(out, (out_features, in_features), device)?)
}

/// Dequantize an MXFP4 weight (`U8` packed 2 E2M1 nibbles/byte) with E8M0 `U8` scales.
pub fn dequantize_mxfp4_linear(
    weight_u8: &Tensor,
    e8m0_scales: &Tensor,
    block_size: usize,
    device: &Device,
) -> Result<Tensor> {
    let (out_features, packed_cols) = weight_u8.dims2()?;
    let in_features = packed_cols * 2;
    let packed: Vec<u8> = weight_u8.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;
    let raw_scales: Vec<u8> = e8m0_scales.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;
    let n_blocks = in_features.div_ceil(block_size.max(1));
    if raw_scales.len() < out_features * n_blocks {
        return Err(anyhow!("MXFP4: scale count {} < expected {}", raw_scales.len(), out_features * n_blocks));
    }

    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let row_p = &packed[r * packed_cols..(r + 1) * packed_cols];
        let row_s = &raw_scales[r * n_blocks..(r + 1) * n_blocks];
        let row_o = &mut out[r * in_features..(r + 1) * in_features];
        for (p_idx, &b) in row_p.iter().enumerate() {
            let c0 = p_idx * 2;
            let c1 = c0 + 1;
            let s0 = e8m0_to_f32(row_s[(c0 / block_size).min(n_blocks - 1)]);
            let s1 = e8m0_to_f32(row_s[(c1 / block_size).min(n_blocks - 1)]);
            row_o[c0] = FP4_E2M1_TABLE[(b & 0x0F) as usize] * s0;
            row_o[c1] = FP4_E2M1_TABLE[((b >> 4) & 0x0F) as usize] * s1;
        }
    }
    Ok(Tensor::from_vec(out, (out_features, in_features), device)?)
}

/// Dequantize an MXFP8 weight (`F32` already decoded from E4M3, or `U8` raw E4M3)
/// with per-block E8M0 `U8` shared exponents.
pub fn dequantize_mxfp8_linear(
    weight: &Tensor,
    e8m0_scales: &Tensor,
    block_size: usize,
    device: &Device,
) -> Result<Tensor> {
    let (out_features, in_features) = weight.dims2()?;
    let vals: Vec<f32> = if weight.dtype() == DType::U8 {
        let raw: Vec<u8> = weight.flatten_all()?.to_vec1()?;
        raw.into_iter().map(fp8_e4m3fn_to_f32).collect()
    } else {
        weight.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?
    };
    let raw_scales: Vec<u8> = e8m0_scales.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;
    let n_blocks = in_features.div_ceil(block_size.max(1));
    if raw_scales.len() < out_features * n_blocks {
        return Err(anyhow!("MXFP8: scale count {} < expected {}", raw_scales.len(), out_features * n_blocks));
    }

    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let row_v = &vals[r * in_features..(r + 1) * in_features];
        let row_s = &raw_scales[r * n_blocks..(r + 1) * n_blocks];
        let row_o = &mut out[r * in_features..(r + 1) * in_features];
        for c in 0..in_features {
            let s = e8m0_to_f32(row_s[(c / block_size).min(n_blocks - 1)]);
            row_o[c] = row_v[c] * s;
        }
    }
    Ok(Tensor::from_vec(out, (out_features, in_features), device)?)
}

/// Dequantize a BitNet / 1.58-bit ternary weight (`U8` packing 4 2-bit trits
/// per byte: `0 -> -1, 1 -> 0, 2 -> +1`) with an optional scalar or per-row `weight_scale`.
pub fn dequantize_ternary_linear(
    weight_u8: &Tensor,
    weight_scale: Option<&Tensor>,
    device: &Device,
) -> Result<Tensor> {
    let (packed_rows, cols) = weight_u8.dims2()?;
    // BitNet b1.58 packs 4 rows per byte along dim 0 (standard HF BitNet layout:
    // `[out_features / 4, in_features]`), unpacking to `[out_features, in_features]`.
    let out_features = packed_rows * 4;
    let in_features = cols;
    let packed: Vec<u8> = weight_u8.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;

    let scales: Vec<f32> = match weight_scale {
        Some(t) => t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?,
        None => vec![1.0f32],
    };

    let mut out = vec![0.0f32; out_features * in_features];
    for pr in 0..packed_rows {
        for c in 0..in_features {
            let b = packed[pr * in_features + c];
            for sub in 0..4 {
                let code = (b >> (sub * 2)) & 0x03;
                let trit = match code {
                    0 => -1.0f32,
                    1 => 0.0f32,
                    2 => 1.0f32,
                    _ => 0.0f32,
                };
                let r = pr + sub * packed_rows;
                let s = if scales.len() == out_features {
                    scales[r]
                } else {
                    scales[0]
                };
                out[r * in_features + c] = trit * s;
            }
        }
    }
    Ok(Tensor::from_vec(out, (out_features, in_features), device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e8m0_powers_of_two() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert!(e8m0_to_f32(255).is_nan());
    }

    #[test]
    fn test_nvfp4_and_mxfp4_unpack() {
        // Low nibble = 2 (1.0), high nibble = 12 (-2.0) -> byte = (12 << 4) | 2 = 0xC2
        let w = Tensor::from_vec(vec![0xC2u8], (1, 1), &Device::Cpu).unwrap();
        let s_nv = Tensor::from_vec(vec![0x40u8], (1, 1), &Device::Cpu).unwrap(); // E4M3 2.0
        let out_nv = dequantize_nvfp4_linear(&w, &s_nv, None, 16, &Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(out_nv[0], vec![2.0, -4.0]);

        let s_mx = Tensor::from_vec(vec![128u8], (1, 1), &Device::Cpu).unwrap(); // E8M0 2^1 = 2.0
        let out_mx = dequantize_mxfp4_linear(&w, &s_mx, 32, &Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(out_mx[0], vec![2.0, -4.0]);
    }

    #[test]
    fn test_ternary_bitnet_unpack() {
        // 4 trits in 1 byte: sub0=0 (-1), sub1=1 (0), sub2=2 (+1), sub3=0 (-1)
        let byte: u8 = 0 | (1 << 2) | (2 << 4) | (0 << 6);
        let w = Tensor::from_vec(vec![byte], (1, 1), &Device::Cpu).unwrap();
        let s = Tensor::from_vec(vec![0.5f32], 1, &Device::Cpu).unwrap();
        let out = dequantize_ternary_linear(&w, Some(&s), &Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(out, vec![vec![-0.5], vec![0.0], vec![0.5], vec![-0.5]]);
    }
}
