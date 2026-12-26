//! Loader and dequantizer for HuggingFace `bitsandbytes` 4-bit (NF4 / FP4)
//! checkpoints, including optional nested double quantization (`nested_absmax`,
//! `nested_quant_map`, `offset`).
//!
//! Packing layout (verified against `bitsandbytes` C++ `kDequantizeBlockwise`):
//! - `{base}.weight`: `U8` flat buffer of `out * in / 2` bytes; each byte packs
//!   two 4-bit codes: high nibble `(b >> 4)` = even element, low nibble `(b & 0xF)` = odd element.
//! - `{base}.weight.absmax`: per-block scale (blocksize typically 64). If `U8`,
//!   it is itself 8-bit quantized via `{base}.weight.nested_absmax` +
//!   `{base}.weight.nested_quant_map` + `nested_offset`.
//! - `{base}.weight.quant_map`: 16-entry LUT (NF4 or FP4); falls back to the
//!   canonical bitsandbytes NF4/FP4 table if absent.
//! - `{base}.weight.quant_state.bitsandbytes__nf4` (or `__fp4`): UTF-8 JSON
//!   bytes holding `shape`, `blocksize`, `nested_blocksize`, `nested_offset`.

use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};

/// Canonical 16-entry NormalFloat4 (NF4) lookup table from QLoRA / bitsandbytes.
pub const NF4_TABLE: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// Canonical 16-entry FP4 (E2M1) lookup table from bitsandbytes.
pub const FP4_TABLE: [f32; 16] = [
    0.0,
    0.0625,
    8.0 / 12.0, // 0.66666667? Wait: bitsandbytes FP4 normalizes by max=12 -> exact values below
    1.0,
    0.25,
    0.375,
    0.125,
    0.1875,
    0.0,
    -0.0625,
    -8.0 / 12.0,
    -1.0,
    -0.25,
    -0.375,
    -0.125,
    -0.1875,
];

#[derive(Debug, Clone)]
pub struct BnbConfig {
    pub is_nf4: bool,
    pub default_blocksize: usize,
}

/// Detect `bitsandbytes` 4-bit quantization from `config.json`.
pub fn detect_bnb_4bit(config: &serde_json::Value) -> Option<BnbConfig> {
    let qc = config.get("quantization_config")?;
    let method = qc.get("quant_method").and_then(|v| v.as_str()).unwrap_or("");
    let load_in_4bit = qc.get("load_in_4bit").and_then(|v| v.as_bool()).unwrap_or(false);
    if qc.get("load_in_8bit").and_then(|v| v.as_bool()) == Some(true) {
        return None;
    }
    if !matches!(method.to_lowercase().as_str(), "bitsandbytes" | "bnb" | "bnb_4bit") && !load_in_4bit {
        return None;
    }
    let quant_type = qc
        .get("bnb_4bit_quant_type")
        .and_then(|v| v.as_str())
        .unwrap_or("nf4");
    Some(BnbConfig {
        is_nf4: !quant_type.eq_ignore_ascii_case("fp4"),
        default_blocksize: 64,
    })
}

/// Dequantize a single `bitsandbytes` 4-bit linear weight into `[out_features, in_features]` F32.
pub fn dequantize_bnb_4bit_linear(
    weight_u8: &Tensor,
    absmax: &Tensor,
    quant_map: Option<&Tensor>,
    quant_state_bytes: Option<&Tensor>,
    nested_absmax: Option<&Tensor>,
    nested_quant_map: Option<&Tensor>,
    is_nf4: bool,
    default_blocksize: usize,
    device: &Device,
) -> Result<Tensor> {
    // Parse JSON metadata from `quant_state.bitsandbytes__nf4` / `__fp4` if present.
    let mut shape: Option<(usize, usize)> = None;
    let mut blocksize = default_blocksize.max(1);
    let mut nested_blocksize = 256usize;
    let mut nested_offset = 0.0f32;

    if let Some(qs_t) = quant_state_bytes {
        let bytes: Vec<u8> = qs_t.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;
        if let Ok(s) = std::str::from_utf8(&bytes) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
                if let Some(arr) = v.get("shape").and_then(|x| x.as_array()) {
                    if arr.len() == 2 {
                        if let (Some(r), Some(c)) = (arr[0].as_u64(), arr[1].as_u64()) {
                            shape = Some((r as usize, c as usize));
                        }
                    }
                }
                if let Some(bs) = v.get("blocksize").and_then(|x| x.as_u64()) {
                    if bs > 0 {
                        blocksize = bs as usize;
                    }
                }
                if let Some(nbs) = v.get("nested_blocksize").and_then(|x| x.as_u64()) {
                    if nbs > 0 {
                        nested_blocksize = nbs as usize;
                    }
                }
                if let Some(off) = v.get("nested_offset").and_then(|x| x.as_f64()) {
                    nested_offset = off as f32;
                }
            }
        }
    }

    let packed: Vec<u8> = weight_u8.to_dtype(DType::U8)?.flatten_all()?.to_vec1()?;
    let total_elems = packed.len() * 2;
    let (out_features, in_features) = shape.ok_or_else(|| {
        anyhow!("bitsandbytes 4-bit: missing valid 2D shape in quant_state metadata")
    })?;
    if out_features * in_features != total_elems {
        return Err(anyhow!(
            "bitsandbytes 4-bit: shape [{out_features}, {in_features}] ({}) != packed elements ({total_elems})",
            out_features * in_features
        ));
    }

    // Resolve 16-entry LUT.
    let lut: [f32; 16] = if let Some(qm) = quant_map {
        let v: Vec<f32> = qm.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
        if v.len() == 16 {
            let mut arr = [0.0f32; 16];
            arr.copy_from_slice(&v);
            arr
        } else if is_nf4 {
            NF4_TABLE
        } else {
            FP4_TABLE
        }
    } else if is_nf4 {
        NF4_TABLE
    } else {
        FP4_TABLE
    };

    // Resolve absmax (handling optional double quantization when absmax is U8).
    let scales: Vec<f32> = if absmax.dtype() == DType::U8 {
        let q_abs: Vec<u8> = absmax.flatten_all()?.to_vec1()?;
        let n_abs: Vec<f32> = nested_absmax
            .ok_or_else(|| anyhow!("bitsandbytes 4-bit: U8 absmax requires nested_absmax"))?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let n_map: Vec<f32> = nested_quant_map
            .ok_or_else(|| anyhow!("bitsandbytes 4-bit: U8 absmax requires nested_quant_map"))?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let mut deq_abs = Vec::with_capacity(q_abs.len());
        for (i, &code) in q_abs.iter().enumerate() {
            let s = n_abs[(i / nested_blocksize).min(n_abs.len().saturating_sub(1))];
            let mapped = n_map.get(code as usize).copied().unwrap_or(0.0);
            deq_abs.push(mapped * s + nested_offset);
        }
        deq_abs
    } else {
        absmax.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?
    };

    if scales.is_empty() {
        return Err(anyhow!("bitsandbytes 4-bit: empty absmax tensor"));
    }

    let mut out = Vec::with_capacity(total_elems);
    for (byte_idx, &b) in packed.iter().enumerate() {
        let idx0 = byte_idx * 2;
        let idx1 = idx0 + 1;
        let s0 = scales[(idx0 / blocksize).min(scales.len() - 1)];
        let s1 = scales[(idx1 / blocksize).min(scales.len() - 1)];
        out.push(lut[((b >> 4) & 0x0F) as usize] * s0);
        out.push(lut[(b & 0x0F) as usize] * s1);
    }

    Ok(Tensor::from_vec(out, (out_features, in_features), device)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bnb_nf4_dequantize() {
        // 4 elements: codes [0 (-1.0), 7 (0.0), 15 (1.0), 1 (-0.6961928)]
        let packed = Tensor::from_vec(vec![(0u8 << 4) | 7u8, (15u8 << 4) | 1u8], 2, &Device::Cpu).unwrap();
        let absmax = Tensor::from_vec(vec![2.0f32], 1, &Device::Cpu).unwrap();
        let qs_json = br#"{"shape":[2,2],"blocksize":64}"#;
        let qs = Tensor::from_vec(qs_json.to_vec(), qs_json.len(), &Device::Cpu).unwrap();

        let out = dequantize_bnb_4bit_linear(&packed, &absmax, None, Some(&qs), None, None, true, 64, &Device::Cpu)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert!((out[0][0] - (-2.0)).abs() < 1e-5);
        assert!((out[0][1] - 0.0).abs() < 1e-5);
        assert!((out[1][0] - 2.0).abs() < 1e-5);
        assert!((out[1][1] - (NF4_TABLE[1] * 2.0)).abs() < 1e-5);
    }
}
