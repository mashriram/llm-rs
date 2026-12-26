//! Rotary frequencies of models that stretch them to a longer context.

use crate::backends::weights::{meta_f32_arch, meta_str_arch, meta_u32_arch};
use crate::types::GgufMeta;
use anyhow::{anyhow, bail, Result};
use serde_json::Value;
use std::f64::consts::TAU;

/// The rotation of one kind of layer (full or sliding attention).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeTable {
    /// Radians per position of each rotated pair.
    pub inv_freq: Vec<f32>,
    /// Factor on cos and sin.
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RopeScaling {
    Linear { factor: f64 },
    Llama3 { factor: f64, low: f64, high: f64, original: f64 },
    /// One divisor per pair.
    LongRope { factors: Vec<f64>, scale: f64 },
    Yarn { factor: f64, original: f64, beta_fast: f64, beta_slow: f64, truncate: bool, scale: f64 },
}

fn yarn_scale(factor: f64, m: f64) -> f64 {
    if factor <= 1.0 { 1.0 } else { 0.1 * m * factor.ln() + 1.0 }
}

fn longrope_scale(factor: f64, original: f64) -> f64 {
    if factor <= 1.0 { 1.0 } else { (1.0 + factor.ln() / original.ln()).sqrt() }
}

impl RopeScaling {
    /// From one set of `rope_parameters` / `rope_scaling` of a `config.json`.
    /// `text` is the text model's config, `max_len` the context it declares.
    pub fn from_config(rope: &Value, text: &Value, max_len: usize) -> Result<Option<Self>> {
        let num = |k: &str| rope.get(k).and_then(Value::as_f64);
        let kind = rope.get("rope_type").or_else(|| rope.get("type")).and_then(Value::as_str).unwrap_or("default");
        let need = |k: &str| num(k).filter(|v| *v > 0.0).ok_or_else(|| anyhow!("config.json: {kind} RoPE scaling without a valid {k}"));
        let original = || {
            text.get("original_max_position_embeddings")
                .and_then(Value::as_f64)
                .or_else(|| num("original_max_position_embeddings"))
                .filter(|v| *v > 0.0)
                .unwrap_or(max_len as f64)
        };
        // `llama_4_scaling_beta`: queries are scaled by their position.
        if num("llama_4_scaling_beta").is_some_and(|b| b != 0.0) {
            bail!("position-dependent query scaling (llama_4_scaling_beta) is not implemented");
        }
        Ok(Some(match kind {
            // `mrope` only adds image axes; `dynamic` starts to differ past
            // max_position_embeddings, which is the longest sequence served.
            "default" | "mrope" | "dynamic" | "proportional" => return Ok(None),
            "linear" => Self::Linear { factor: need("factor")? },
            "llama3" => {
                Self::Llama3 { factor: need("factor")?, low: need("low_freq_factor")?, high: need("high_freq_factor")?, original: original() }
            }
            "longrope" | "su" => {
                let original = original();
                // One table serves every sequence, so it has to be the one for
                // the longest: also what vLLM and llama.cpp do.
                let name = if max_len as f64 > original { "long_factor" } else { "short_factor" };
                let factors = rope.get(name).and_then(Value::as_array).ok_or_else(|| anyhow!("config.json: longrope without {name}"))?;
                let factors = factors.iter().map(|v| v.as_f64().filter(|f| *f > 0.0)).collect::<Option<Vec<_>>>();
                let factor = num("factor").unwrap_or(max_len as f64 / original);
                Self::LongRope {
                    factors: factors.ok_or_else(|| anyhow!("config.json: invalid {name}"))?,
                    scale: num("attention_factor").unwrap_or_else(|| longrope_scale(factor, original)),
                }
            }
            "yarn" => {
                let original = original();
                let factor = num("factor").unwrap_or(max_len as f64 / original);
                let set = |k: &str| num(k).filter(|v| *v != 0.0);
                let scale = num("attention_factor").unwrap_or_else(|| match (set("mscale"), set("mscale_all_dim")) {
                    (Some(m), Some(all)) => yarn_scale(factor, m) / yarn_scale(factor, all),
                    _ => yarn_scale(factor, 1.0),
                });
                Self::Yarn {
                    factor,
                    original,
                    beta_fast: set("beta_fast").unwrap_or(32.0),
                    beta_slow: set("beta_slow").unwrap_or(1.0),
                    truncate: rope.get("truncate").and_then(Value::as_bool).unwrap_or(true),
                    scale,
                }
            }
            other => bail!("RoPE scaling type {other:?} is not implemented"),
        }))
    }

    /// From `{arch}.rope.scaling.*`. `factors(long)` reads the LongRoPE
    /// divisors, which are tensors.
    pub fn from_gguf(m: &GgufMeta, max_len: usize, factors: impl Fn(bool) -> Result<Option<Vec<f32>>>) -> Result<Option<Self>> {
        let num = |k: &str| meta_f32_arch(m, k).map(f64::from);
        let factor = num("rope.scaling.factor").or_else(|| num("rope.scale_linear")).filter(|f| *f > 0.0);
        let original = meta_u32_arch(m, "rope.scaling.original_context_length").filter(|v| *v > 0).map_or(max_len as f64, f64::from);
        let scale = num("rope.scaling.attn_factor");
        if num("attention.temperature_scale").is_some_and(|s| s != 0.0) {
            bail!("position-dependent query scaling (attention.temperature_scale) is not implemented");
        }
        let kind = match meta_str_arch(m, "rope.scaling.type") {
            Some(kind) => kind,
            // Phi-3 files do not name it.
            None if factors(true)?.is_some() => "longrope",
            None if factor.is_some() => "linear",
            None => "none",
        };
        Ok(Some(match kind {
            "longrope" => {
                let long = max_len as f64 > original;
                let Some(f) = factors(long)? else { bail!("GGUF file declares longrope scaling but holds no rope_factors tensors") };
                Self::LongRope {
                    factors: f.into_iter().map(f64::from).collect(),
                    scale: scale.unwrap_or_else(|| longrope_scale(max_len as f64 / original, original)),
                }
            }
            "yarn" => {
                let factor = factor.ok_or_else(|| anyhow!("GGUF file declares yarn scaling without a factor"))?;
                let base = match num("rope.scaling.yarn_log_multiplier").filter(|v| *v != 0.0) {
                    Some(all) => yarn_scale(factor, 1.0) / yarn_scale(factor, all),
                    None => yarn_scale(factor, 1.0),
                };
                Self::Yarn {
                    factor,
                    original,
                    beta_fast: num("rope.scaling.yarn_beta_fast").unwrap_or(32.0),
                    beta_slow: num("rope.scaling.yarn_beta_slow").unwrap_or(1.0),
                    truncate: true,
                    scale: base * scale.unwrap_or(1.0),
                }
            }
            "none" => return Ok(None),
            "linear" => match factor {
                Some(f) if f != 1.0 => Self::Linear { factor: f },
                _ => return Ok(None),
            },
            other => bail!("RoPE scaling type {other:?} is not implemented"),
        }))
    }

    /// The table for `dims` rotated dimensions at base `theta`.
    pub fn table(&self, dims: usize, theta: f32) -> Result<RopeTable> {
        let base = f64::from(theta);
        let plain = (0..dims / 2).map(|i| base.powf(-(2.0 * i as f64) / dims as f64));
        let (inv_freq, scale): (Vec<f64>, f64) = match self {
            Self::Linear { factor } => (plain.map(|f| f / factor).collect(), 1.0),
            Self::Llama3 { factor, low, high, original } => {
                let stretched = |f: f64| {
                    let wavelength = TAU / f;
                    if wavelength < original / high {
                        f
                    } else if wavelength > original / low {
                        f / factor
                    } else {
                        let s = (original / wavelength - low) / (high - low);
                        (1.0 - s) * f / factor + s * f
                    }
                };
                (plain.map(stretched).collect(), 1.0)
            }
            Self::LongRope { factors, scale } => {
                if factors.len() != dims / 2 {
                    bail!("longrope scaling has {} factors for {} rotary pairs", factors.len(), dims / 2);
                }
                (plain.zip(factors).map(|(f, d)| f / d).collect(), *scale)
            }
            Self::Yarn { factor, original, beta_fast, beta_slow, truncate, scale } => {
                let dim_of = |rotations: f64| dims as f64 * (original / (rotations * TAU)).ln() / (2.0 * base.ln());
                let (mut low, mut high) = (dim_of(*beta_fast), dim_of(*beta_slow));
                if *truncate {
                    (low, high) = (low.floor(), high.ceil());
                }
                (low, high) = (low.max(0.0), high.min(dims as f64 - 1.0));
                if low == high {
                    high += 0.001;
                }
                let blend = |(i, f): (usize, f64)| {
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    f / factor * ramp + f * (1.0 - ramp)
                };
                (plain.enumerate().map(blend).collect(), *scale)
            }
        };
        Ok(RopeTable { inv_freq: inv_freq.into_iter().map(|f| f as f32).collect(), scale: scale as f32 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_scaling_nobody_computes_is_an_error() {
        let read = |rope: Value| RopeScaling::from_config(&rope, &json!({}), 4096);
        assert!(read(json!({"rope_type": "spiral", "factor": 2.0})).is_err());
        assert!(read(json!({"type": "linear"})).is_err());
        assert!(read(json!({"type": "yarn", "factor": 2.0, "llama_4_scaling_beta": 0.1})).is_err());
        assert!(matches!(read(json!({"rope_type": "default"})), Ok(None)));
        assert!(matches!(read(json!({"type": "linear", "factor": 2.0})), Ok(Some(RopeScaling::Linear { factor })) if factor == 2.0));
    }

    #[test]
    fn longrope_needs_a_factor_per_pair() {
        let s = RopeScaling::LongRope { factors: vec![1.0; 3], scale: 1.0 };
        assert!(s.table(8, 1e4).is_err());
        assert!(s.table(6, 1e4).is_ok());
    }
}
