//! Pre-quantized safetensors checkpoints: which tensors make up a layer, and
//! that layer as 4-bit codes or as a dense weight.

use std::collections::HashSet;

use anyhow::Result;
use candle_core::quantized::GgmlDType;
use candle_core::{Device, Tensor};
use llm_kernel::group_q4::GroupCodes;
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

const PACKED: &[&str] = &[".weight_packed", ".weight_scale", ".weight_zero_point", ".weight_shape"];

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
                let b = [".weight_scale_2", ".weight_scale", ".weight"].iter().find_map(|s| name.strip_suffix(s))?;
                let w = format!("{b}.weight");
                let ternary = matches!(f, MicroscalingFormat::Ternary)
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
                let w = t(".weight")?;
                match f {
                    MicroscalingFormat::NvFp4 { block_size } => {
                        ms::dequantize_nvfp4_linear(&w, &t(".weight_scale")?, opt(".weight_scale_2")?.as_ref(), *block_size, cpu)
                    }
                    MicroscalingFormat::MxFp4 { block_size } => ms::dequantize_mxfp4_linear(&w, &t(".weight_scale")?, *block_size, cpu),
                    MicroscalingFormat::MxFp8 { block_size } => ms::dequantize_mxfp8_linear(&w, &t(".weight_scale")?, *block_size, cpu),
                    MicroscalingFormat::Ternary => ms::dequantize_ternary_linear(&w, opt(".weight_scale")?.as_ref(), cpu),
                }
            }
        }
    }
}
