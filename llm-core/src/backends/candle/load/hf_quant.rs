//! Pre-quantized safetensors checkpoints: which tensors make up a layer, and
//! that layer as 4-bit codes or as a dense weight.

use std::collections::HashSet;

use anyhow::Result;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use llm_kernel::group_q4::GroupCodes;
use llm_kernel::linear::quantize_rows;
use safetensors::Dtype;

use super::placement::layer_index;
use crate::loader::bnb::BnbConfig;
use crate::loader::compressed_tensors as ct;
use crate::loader::microscaling::{self as ms, MicroscalingFormat};
use crate::loader::mlx::{self, MlxQuantConfig};
use crate::loader::st_map::SafetensorsMap;
use crate::loader::{awq, bnb, gptq};

pub(super) enum Format {
    Awq { group: usize },
    Gptq { group: usize, zero: gptq::ZeroPoint },
    Mlx(MlxQuantConfig),
    Fp8,
    Packed { bits: usize, group: usize, symmetric: bool },
    Bnb(BnbConfig),
    Micro(MicroscalingFormat),
}

const PACKED: &[&str] = &[".weight_packed", ".weight_scale", ".weight_zero_point", ".weight_shape", ".weight_g_idx"];

/// Microscaling codes are `weight` in ModelOpt's files and `weight_packed` in
/// those of compressed-tensors.
fn micro_weight(m: &SafetensorsMap, base: &str) -> String {
    let packed = format!("{base}.weight_packed");
    if m.contains(&packed) { packed } else { format!("{base}.weight") }
}

impl Format {
    pub fn label(&self) -> String {
        match self {
            Self::Awq { .. } => "awq".into(),
            Self::Gptq { .. } => "gptq".into(),
            Self::Mlx(c) => format!("MLX {}-bit (group {})", c.bits, c.group_size),
            Self::Fp8 => "compressed-tensors FP8".into(),
            Self::Packed { bits, group, .. } => format!("compressed-tensors W{bits}A16 (group {group})"),
            Self::Bnb(_) => "bitsandbytes 4-bit".into(),
            Self::Micro(f) => format!("{f:?}"),
        }
    }

    /// Block format a layer is stored in where its own codes have no kernel.
    pub fn blocks(&self) -> GgmlDType {
        match self {
            Self::Fp8 | Self::Micro(MicroscalingFormat::MxFp8 { .. }) => GgmlDType::Q8_0,
            Self::Mlx(MlxQuantConfig { bits, .. }) | Self::Packed { bits, .. } if *bits >= 8 => GgmlDType::Q8_0,
            _ => GgmlDType::Q4_0,
        }
    }

    /// The layer that tensor `name` is a part of.
    fn base<'a>(&self, m: &SafetensorsMap, name: &'a str) -> Option<&'a str> {
        let has = |b: &str, s: &str| m.contains(&format!("{b}{s}"));
        match self {
            Self::Awq { .. } => awq::awq_component(name).map(|(b, _)| b),
            Self::Gptq { .. } => gptq::gptq_component(name).map(|(b, _)| b),
            Self::Mlx(_) => mlx::mlx_component(name).map(|(b, _)| b).filter(|b| {
                m.dtype(&format!("{b}.weight")) == Some(Dtype::U32) && has(b, ".scales") && has(b, ".biases")
            }),
            Self::Fp8 => {
                let b = name.strip_suffix(".weight_scale").or_else(|| name.strip_suffix(".weight"))?;
                (has(b, ".weight") && has(b, ".weight_scale")).then_some(b)
            }
            Self::Packed { .. } => {
                let b = PACKED.iter().find_map(|s| name.strip_suffix(s))?;
                (has(b, ".weight_packed") && has(b, ".weight_scale")).then_some(b)
            }
            Self::Bnb(_) => {
                let b = &name[..name.rfind(".weight.").or_else(|| name.strip_suffix(".weight").map(str::len))?];
                (has(b, ".weight") && has(b, ".weight.absmax")).then_some(b)
            }
            Self::Micro(f) => {
                let parts = [".weight_scale_2", ".weight_global_scale", ".weight_scale", ".weight_packed", ".weight"];
                let b = parts.iter().find_map(|s| name.strip_suffix(s))?;
                let w = micro_weight(m, b);
                let ternary = matches!(f, MicroscalingFormat::Ternary { .. })
                    && m.dtype(&w) == Some(Dtype::U8)
                    && m.shape(&w).is_some_and(|s| s.len() == 2);
                (m.contains(&w) && (ternary || has(b, ".weight_scale"))).then_some(b)
            }
        }
    }

    /// The quantized layers in layer order, and the tensors that belong to none.
    pub fn split(&self, m: &SafetensorsMap) -> (Vec<String>, Vec<String>) {
        let (mut bases, mut rest) = (HashSet::new(), Vec::new());
        for name in m.names() {
            match self.base(m, name) {
                Some(b) => {
                    bases.insert(b.to_string());
                }
                None => rest.push(name.clone()),
            }
        }
        let mut bases: Vec<String> = bases.into_iter().collect();
        bases.sort_by(|a, b| (layer_index(a), a).cmp(&(layer_index(b), b)));
        (bases, rest)
    }

    /// The layer's own 4-bit codes, unrounded. `None` when it has none that
    /// are runs of consecutive inputs.
    pub fn codes(&self, m: &SafetensorsMap, base: &str) -> Result<Option<GroupCodes>> {
        let t = |s: &str| m.tensor(&format!("{base}{s}"));
        let opt = |s: &str| m.get(&format!("{base}{s}"));
        if matches!(self, Self::Packed { .. }) && m.contains(&format!("{base}.weight_g_idx")) {
            anyhow::bail!("{base}: groups of reordered inputs (actorder \"group\") are not supported");
        }
        match self {
            Self::Awq { group } => awq::awq_group_codes(&t(".qweight")?, &t(".qzeros")?, &t(".scales")?, *group).map(Some),
            Self::Gptq { group, zero } => {
                gptq::gptq_group_codes(&t(".qweight")?, &t(".qzeros")?, &t(".scales")?, opt(".g_idx")?.as_ref(), *group, *zero)
            }
            Self::Mlx(c) if c.bits == 4 => {
                mlx::mlx_group_codes(&t(".weight")?, &t(".scales")?, &t(".biases")?, c.group_size).map(Some)
            }
            Self::Packed { bits: 4, group, symmetric } => ct::pack_quantized_group_codes(
                &t(".weight_packed")?,
                &t(".weight_scale")?,
                opt(".weight_zero_point")?.as_ref(),
                opt(".weight_shape")?.as_ref(),
                *group,
                *symmetric,
            ),
            _ => Ok(None),
        }
    }

    /// The layer's weight quantized to `dt`, expanding a few rows at a time.
    /// `None` when the format, or `dt`, does not allow that.
    pub fn quantize(&self, m: &SafetensorsMap, base: &str, codes: Option<&GroupCodes>, dt: GgmlDType) -> Result<Option<QTensor>> {
        let whole_blocks = |cols: usize| cols > 0 && cols % dt.block_size() == 0;
        if let Some(c) = codes {
            return if whole_blocks(c.in_features) {
                quantize_rows(c.out_features, c.in_features, dt, |start, n| c.dequantize_rows(start, n)).map(Some)
            } else {
                Ok(None)
            };
        }
        let Self::Fp8 = self else { return Ok(None) };
        let Some((&[rows, cols], bytes)) = m.raw_fp8(&format!("{base}.weight"))? else { return Ok(None) };
        let scales = m.tensor(&format!("{base}.weight_scale"))?;
        // One scale per output, or one for all; other shapes take `dense`.
        let per_output = scales.dims().first() == Some(&rows) && scales.elem_count() == rows;
        if !whole_blocks(cols) || !(per_output || scales.elem_count() == 1) {
            return Ok(None);
        }
        let scales = scales.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let values = ct::fp8_e4m3_values();
        quantize_rows(rows, cols, dt, |start, n| {
            let mut w = Vec::with_capacity(n * cols);
            for (r, row) in bytes.chunks_exact(cols).enumerate().skip(start).take(n) {
                let scale = scales[if per_output { r } else { 0 }];
                w.extend(row.iter().map(|&b| values[b as usize] * scale));
            }
            Ok(Tensor::from_vec(w, (n, cols), &Device::Cpu)?)
        })
        .map(Some)
    }

    /// The layer's weight, `[out, in]`, on the host.
    pub fn dense(&self, m: &SafetensorsMap, base: &str) -> Result<Tensor> {
        let cpu = &Device::Cpu;
        let t = |s: &str| m.tensor(&format!("{base}{s}"));
        let opt = |s: &str| m.get(&format!("{base}{s}"));
        match self {
            Self::Awq { group } => awq::dequantize_awq_linear(&t(".qweight")?, &t(".qzeros")?, &t(".scales")?, *group, cpu),
            Self::Gptq { group, zero } => {
                gptq::dequantize_gptq_linear(&t(".qweight")?, &t(".qzeros")?, &t(".scales")?, opt(".g_idx")?.as_ref(), *group, *zero, cpu)
            }
            Self::Mlx(c) => mlx::dequantize_mlx_linear(&t(".weight")?, &t(".scales")?, &t(".biases")?, c.group_size, c.bits, cpu),
            Self::Fp8 => ct::dequantize_fp8_linear(&t(".weight")?, &t(".weight_scale")?, cpu),
            Self::Packed { bits, group, symmetric } => ct::dequantize_pack_quantized_linear(
                &t(".weight_packed")?,
                &t(".weight_scale")?,
                opt(".weight_zero_point")?.as_ref(),
                opt(".weight_shape")?.as_ref(),
                *bits,
                *group,
                *symmetric,
                cpu,
            ),
            Self::Bnb(c) => {
                let state = match opt(".weight.quant_state.bitsandbytes__nf4")? {
                    Some(s) => Some(s),
                    None => opt(".weight.quant_state.bitsandbytes__fp4")?,
                };
                bnb::dequantize_bnb_4bit_linear(
                    &t(".weight")?,
                    &t(".weight.absmax")?,
                    opt(".weight.quant_map")?.as_ref(),
                    state.as_ref(),
                    opt(".weight.nested_absmax")?.as_ref(),
                    opt(".weight.nested_quant_map")?.as_ref(),
                    c.is_nf4,
                    c.default_blocksize,
                    cpu,
                )
            }
            Self::Micro(f) => {
                let w = m.tensor(&micro_weight(m, base))?;
                match f {
                    MicroscalingFormat::NvFp4 { block_size } => {
                        // One scale for the whole layer: ModelOpt stores its
                        // inverse, which compressed-tensors divides by.
                        let whole = match opt(".weight_global_scale")? {
                            Some(s) => Some(s.to_dtype(DType::F32)?.recip()?),
                            None => opt(".weight_scale_2")?,
                        };
                        ms::dequantize_nvfp4_linear(&w, &t(".weight_scale")?, whole.as_ref(), *block_size, cpu)
                    }
                    MicroscalingFormat::MxFp4 { block_size } => ms::dequantize_mxfp4_linear(&w, &t(".weight_scale")?, *block_size, cpu),
                    MicroscalingFormat::MxFp8 { block_size } => ms::dequantize_mxfp8_linear(&w, &t(".weight_scale")?, *block_size, cpu),
                    MicroscalingFormat::Ternary { divided } => {
                        ms::dequantize_ternary_linear(&w, opt(".weight_scale")?.as_ref(), *divided, cpu)
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A layer packed by the compressed-tensors library, whose scale for the
    /// whole layer divides.
    #[test]
    fn nvfp4_of_compressed_tensors() -> Result<()> {
        let path = std::env::temp_dir().join(format!("llm_nvfp4_{}.safetensors", std::process::id()));
        let (whole, scale) = (8f32.to_le_bytes(), [0x40u8]);
        let tensors = HashMap::from([
            ("a.weight_packed", safetensors::tensor::TensorView::new(Dtype::U8, vec![1, 8], &[16, 50, 84, 118, 169, 203, 237, 15])?),
            ("a.weight_scale", safetensors::tensor::TensorView::new(Dtype::F8_E4M3, vec![1, 1], &scale)?),
            ("a.weight_global_scale", safetensors::tensor::TensorView::new(Dtype::F32, vec![1], &whole)?),
        ]);
        std::fs::write(&path, safetensors::serialize(tensors, None)?)?;
        let map = SafetensorsMap::open(&[path.clone()], |_| true)?;
        let format = Format::Micro(MicroscalingFormat::NvFp4 { block_size: 16 });
        assert_eq!(format.split(&map), (vec!["a".to_string()], vec![]));
        let got = format.dense(&map, "a")?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got, [0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, -0.125, -0.25, -0.375, -0.5, -0.75, -1.0, -1.5, 0.0]);
        std::fs::remove_file(&path)?;
        Ok(())
    }

    /// Quantizing a few rows at a time gives what quantizing the whole
    /// expanded weight gives.
    #[test]
    fn fp8_rows_quantize_like_the_dense_weight() -> Result<()> {
        let path = std::env::temp_dir().join(format!("llm_fp8_rows_{}.safetensors", std::process::id()));
        let (rows, cols) = (96usize, 1024usize);
        let bytes: Vec<u8> = (0..rows * cols).map(|i| ((i * 37 + i / 251) % 0x78) as u8 | ((i % 3 == 0) as u8) << 7).collect();
        let scales: Vec<u8> = (0..rows).flat_map(|r| (0.01f32 + r as f32 * 1e-3).to_le_bytes()).collect();
        for shape in [vec![rows, 1], vec![1usize]] {
            let len = shape.iter().product::<usize>() * 4;
            let tensors = HashMap::from([
                ("a.weight", safetensors::tensor::TensorView::new(Dtype::F8_E4M3, vec![rows, cols], &bytes)?),
                ("a.weight_scale", safetensors::tensor::TensorView::new(Dtype::F32, shape, &scales[..len])?),
            ]);
            std::fs::write(&path, safetensors::serialize(tensors, None)?)?;
            let map = SafetensorsMap::open(&[path.clone()], |_| true)?;
            for dt in [GgmlDType::Q8_0, GgmlDType::Q4_0] {
                let got = Format::Fp8.quantize(&map, "a", None, dt)?.ok_or_else(|| anyhow::anyhow!("not quantized"))?;
                let want = QTensor::quantize(&Format::Fp8.dense(&map, "a")?, dt)?;
                assert!(got.data()? == want.data()?, "{dt:?}");
            }
        }
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
