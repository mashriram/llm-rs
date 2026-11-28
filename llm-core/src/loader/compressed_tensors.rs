//! Loader and dequantizer for vLLM `compressed-tensors` checkpoints:
//!
//! 1. **FP8 (`format: "float-quantized"`)**: weights stored as `F8_E4M3`
//!    (`{base}.weight`) alongside per-channel/per-tensor `{base}.weight_scale`.
//!    Decoded with exact IEEE-754 E4M3FN arithmetic (`exp_bias = 7`, no Inf,
//!    `0x7F`/`0xFF` = NaN) and multiplied by `weight_scale`.
//! 2. **W4A16 / Pack-Quantized (`format: "pack-quantized"`)**: weights packed
//!    as `I32` (`{base}.weight_packed`, `32 / bits` unsigned nibbles LSB-first
//!    per 32-bit word) alongside `{base}.weight_scale` (`[out, in / group_size]`),
//!    optional `{base}.weight_zero_point`, and `{base}.weight_shape` (`[out, in]`).
//!    For symmetric INT4 (`symmetric: true`, no zero-point tensor), the implicit
//!    zero point is `1 << (bits - 1)` (= 8 for 4-bit).

use std::collections::HashMap;
use std::path::Path;
use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressedTensorsFormat {
    Fp8,
    PackQuantized {
        bits: usize,
        group_size: usize,
        symmetric: bool,
    },
}

/// Detect vLLM `compressed-tensors` quantization from `config.json`.
pub fn detect_compressed_tensors(config: &serde_json::Value) -> Result<Option<CompressedTensorsFormat>> {
    let Some(qc) = config.get("quantization_config") else {
        return Ok(None);
    };
    let method = qc.get("quant_method").and_then(|v| v.as_str()).unwrap_or("");
    if !method.eq_ignore_ascii_case("compressed-tensors") {
        return Ok(None);
    }

    let format = qc.get("format").and_then(|v| v.as_str()).unwrap_or("");
    // Also inspect `config_groups.group_0` if top-level `format` is absent/mixed.
    let group_0 = qc
        .get("config_groups")
        .and_then(|g| g.as_object())
        .and_then(|m| m.values().next());
    let group_format = group_0
        .and_then(|g| g.get("format"))
        .and_then(|v| v.as_str())
        .unwrap_or(format);
    let weights_cfg = group_0.and_then(|g| g.get("weights"));

    if format == "float-quantized" || group_format == "float-quantized" {
        return Ok(Some(CompressedTensorsFormat::Fp8));
    }

    if format == "pack-quantized" || group_format == "pack-quantized" {
        let bits = weights_cfg
            .and_then(|w| w.get("num_bits"))
            .and_then(|v| v.as_u64())
            .unwrap_or(4) as usize;
        let group_size = weights_cfg
            .and_then(|w| w.get("group_size"))
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;
        let symmetric = weights_cfg
            .and_then(|w| w.get("symmetric"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if !matches!(bits, 4 | 8) {
            return Err(anyhow!(
                "compressed-tensors pack-quantized: unsupported num_bits={bits} (only 4 and 8 supported)"
            ));
        }
        if group_size == 0 {
            return Err(anyhow!("compressed-tensors pack-quantized: group_size must be > 0"));
        }
        return Ok(Some(CompressedTensorsFormat::PackQuantized {
            bits,
            group_size,
            symmetric,
        }));
    }

    Err(anyhow!(
        "compressed-tensors: unsupported format '{format}' / group format '{group_format}'"
    ))
}

/// Convert a single IEEE-754 E4M3FN byte to `f32`.
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0 {
        // Subnormal / zero: (-1)^s * (mant / 8) * 2^-6 = mant * 2^-9
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        let val = (1.0f32 + (mant as f32) / 8.0f32) * 2.0f32.powi((exp as i32) - 7);
        sign * val
    }
}

/// Load a SafeTensors file onto CPU, decoding any `F8_E4M3` tensors directly
/// into `F32` (since `candle_core::safetensors::load` may reject `F8_E4M3`),
/// while delegating standard dtypes cleanly.
pub fn load_safetensors_supporting_fp8(path: &Path) -> Result<HashMap<String, Tensor>> {
    let file = std::fs::File::open(path)?;
    // SAFETY: read-only memory map of an immutable checkpoint file for the
    // duration of this load call; all tensors are copied into owned CPU buffers
    // before the map is dropped.
    let mmap = unsafe { memmap2::Mmap::map(&file)? };
    let st = safetensors::SafeTensors::deserialize(&mmap)?;

    let mut out = HashMap::with_capacity(st.len());
    for (name, view) in st.tensors() {
        let shape: Vec<usize> = view.shape().to_vec();
        let data = view.data();
        let tensor = match view.dtype() {
            safetensors::Dtype::F8_E4M3 => {
                let mut f32s = Vec::with_capacity(data.len());
                for &b in data {
                    f32s.push(fp8_e4m3fn_to_f32(b));
                }
                Tensor::from_vec(f32s, shape.as_slice(), &Device::Cpu)?
            }
            safetensors::Dtype::F32 => Tensor::from_raw_buffer(data, DType::F32, &shape, &Device::Cpu)?,
            safetensors::Dtype::F16 => Tensor::from_raw_buffer(data, DType::F16, &shape, &Device::Cpu)?,
            safetensors::Dtype::BF16 => Tensor::from_raw_buffer(data, DType::BF16, &shape, &Device::Cpu)?,
            safetensors::Dtype::I64 => Tensor::from_raw_buffer(data, DType::I64, &shape, &Device::Cpu)?,
            safetensors::Dtype::U32 => Tensor::from_raw_buffer(data, DType::U32, &shape, &Device::Cpu)?,
            safetensors::Dtype::U8 => Tensor::from_raw_buffer(data, DType::U8, &shape, &Device::Cpu)?,
            safetensors::Dtype::I32 => {
                // Candle's CPU DType has U32 / I64 (not I32); preserve exact bit
                // pattern as U32 for packed int4/int8 weights.
                Tensor::from_raw_buffer(data, DType::U32, &shape, &Device::Cpu)?
            }
            other => {
                return Err(anyhow!(
                    "compressed-tensors loader: unsupported safetensors dtype {:?} for tensor '{}'",
                    other, name
                ));
            }
        };
        out.insert(name, tensor);
    }
    Ok(out)
}

/// Dequantize a `compressed-tensors` FP8 linear weight (`weight` already decoded
/// to F32 from E4M3FN) using its `weight_scale` (`[out, 1]` or scalar).
pub fn dequantize_fp8_linear(
    weight_f32: &Tensor,
    weight_scale: &Tensor,
    device: &Device,
) -> Result<Tensor> {
    let w = if weight_f32.dtype() == DType::F32 {
        weight_f32.to_device(device)?
    } else {
        weight_f32.to_dtype(DType::F32)?.to_device(device)?
    };
    let s = weight_scale.to_dtype(DType::F32)?.to_device(device)?;
    Ok(w.broadcast_mul(&s)?)
}

/// Dequantize a `compressed-tensors` pack-quantized (W4A16) linear layer into
/// a dense `[out_features, in_features]` F32 tensor on `device`.
pub fn dequantize_pack_quantized_linear(
    weight_packed: &Tensor,
    weight_scale: &Tensor,
    weight_zero_point: Option<&Tensor>,
    weight_shape: Option<&Tensor>,
    bits: usize,
    group_size: usize,
    symmetric: bool,
    device: &Device,
) -> Result<Tensor> {
    if !matches!(bits, 4 | 8) {
        return Err(anyhow!("compressed-tensors: unsupported bits={bits}"));
    }
    if group_size == 0 {
        return Err(anyhow!("compressed-tensors: group_size must be > 0"));
    }
    let per_word = 32 / bits;
    let mask = (1u32 << bits) - 1;
    let default_zp = if symmetric { (1u32 << (bits - 1)) as f32 } else { 0.0f32 };

    let (out_features, packed_cols) = weight_packed.dims2()?;
    let in_features = if let Some(sh) = weight_shape {
        let dims = sh.to_dtype(DType::I64)?.to_vec1::<i64>()?;
        if dims.len() == 2 && dims[1] > 0 {
            dims[1] as usize
        } else {
            packed_cols * per_word
        }
    } else {
        packed_cols * per_word
    };

    let packed_u32: Vec<u32> = weight_packed.to_dtype(DType::U32)?.flatten_all()?.to_vec1()?;
    let (scale_rows, n_groups) = weight_scale.dims2()?;
    if scale_rows != out_features {
        return Err(anyhow!(
            "compressed-tensors: weight_scale rows ({scale_rows}) != out_features ({out_features})"
        ));
    }
    let scales_f32: Vec<f32> = weight_scale.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let zps_f32: Option<Vec<f32>> = if let Some(zp_t) = weight_zero_point {
        Some(zp_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
    } else {
        None
    };

    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let row_packed = &packed_u32[r * packed_cols..(r + 1) * packed_cols];
        let row_scales = &scales_f32[r * n_groups..(r + 1) * n_groups];
        let row_out = &mut out[r * in_features..(r + 1) * in_features];
        for (p_idx, &word) in row_packed.iter().enumerate() {
            let base_c = p_idx * per_word;
            for sub in 0..per_word {
                let c = base_c + sub;
                if c >= in_features {
                    break;
                }
                let q = ((word >> (sub * bits)) & mask) as f32;
                let g = (c / group_size).min(n_groups - 1);
                let zp = zps_f32
                    .as_ref()
                    .map(|z| z[r * n_groups + g])
                    .unwrap_or(default_zp);
                row_out[c] = (q - zp) * row_scales[g];
            }
        }
    }

    Ok(Tensor::from_vec(out, (out_features, in_features), device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3fn_reference_values() {
        assert_eq!(fp8_e4m3fn_to_f32(0x00), 0.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x40), 2.0); // exp=8, mant=0 -> 2.0
        assert!((fp8_e4m3fn_to_f32(0x7E) - 448.0).abs() < 1e-4); // max finite E4M3FN
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan());
    }

    #[test]
    fn test_pack_quantized_w4a16_symmetric_unpack() {
        // Pack 8 nibbles: [8, 9, 7, 10, 6, 8, 12, 4] -> signed [-0, +1, -1, +2, -2, 0, +4, -4]
        let nibbles: [u32; 8] = [8, 9, 7, 10, 6, 8, 12, 4];
        let mut word = 0u32;
        for (i, &n) in nibbles.iter().enumerate() {
            word |= n << (i * 4);
        }
        let packed = Tensor::from_vec(vec![word], (1, 1), &Device::Cpu).unwrap();
        let scales = Tensor::from_vec(vec![0.5f32], (1, 1), &Device::Cpu).unwrap();
        let out = dequantize_pack_quantized_linear(&packed, &scales, None, None, 4, 8, true, &Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(out[0], vec![0.0, 0.5, -0.5, 1.0, -1.0, 0.0, 2.0, -2.0]);
    }
}
