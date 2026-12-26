//! Fine-tuning adapters, applied at run time on top of an unchanged base
//! model (dense or quantized) and selected per request.
//!
//! Every supported method is reduced at load to one canonical form per
//! target layer ([`LinearAdapter`] / [`EmbedAdapter`]):
//!
//! | method | form |
//! |---|---|
//! | LoRA, rsLoRA, LoRA+ / QLoRA / PiSSA / OLoRA / LoftQ (inference-identical) | low rank `B·A`, scale `α/r` (`α/√r`) |
//! | DoRA | low rank + per-output magnitude `m / ‖W + sBA‖` (needs the base weight) |
//! | AdaLoRA | low rank `B·(A ⊙ E)`, scale `α/ranknum` |
//! | VeRA | low rank `diag(λb)·B · diag(λd)·A` (shared projections must be saved) |
//! | LoHa | dense `(B₁A₁) ⊙ (B₂A₂)·α/r` |
//! | LoKr | dense `kron(W₁, W₂)·α/r` |
//! | IA³ | per-input (feed-forward) or per-output scaling |
//! | `modules_to_save` | full replacement of that layer |
//! | llama.cpp GGUF LoRA | low rank, scale `α/r` |
//!
//! Methods that are not a function of a layer's weights (prompt / prefix /
//! p-tuning, which add virtual tokens) and orthogonal methods (OFT, BOFT)
//! are rejected with an error naming the method.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use std::collections::HashMap;
use std::path::Path;

/// A loaded adapter.
pub type AdapterId = u32;

/// The adapters a sequence generates with and their weights; empty = the base
/// model. The blended model is the base plus `weight · (adapted − base)` summed
/// over the adapters, for every method.
///
/// Sorted by id, each id once, no zero weight: equal blends compare equal
/// however they were written down.
#[derive(Debug, Clone, Default)]
pub struct AdapterMix(std::sync::Arc<[(AdapterId, f32)]>);

impl AdapterMix {
    pub fn new(parts: impl IntoIterator<Item = (AdapterId, f32)>) -> Result<Self> {
        let mut sum = std::collections::BTreeMap::new();
        for (id, w) in parts {
            *sum.entry(id).or_insert(0f32) += w;
        }
        if let Some((_, w)) = sum.iter().find(|(_, w)| !w.is_finite()) {
            bail!("adapter weight {w} is not a finite number");
        }
        Ok(Self(sum.into_iter().filter(|(_, w)| *w != 0.0).collect()))
    }

    /// One adapter, as trained.
    pub fn one(id: AdapterId) -> Self {
        Self([(id, 1.0)].into())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn parts(&self) -> &[(AdapterId, f32)] {
        &self.0
    }

    pub fn uses(&self, id: AdapterId) -> bool {
        self.0.iter().any(|p| p.0 == id)
    }

    /// At most one adapter, at full weight.
    pub fn is_plain(&self) -> bool {
        matches!(*self.0, [] | [(_, 1.0)])
    }

    fn bits(&self) -> impl Iterator<Item = (AdapterId, u32)> + '_ {
        self.0.iter().map(|&(id, w)| (id, w.to_bits()))
    }
}

impl PartialEq for AdapterMix {
    fn eq(&self, other: &Self) -> bool {
        self.bits().eq(other.bits())
    }
}

impl Eq for AdapterMix {}

impl std::hash::Hash for AdapterMix {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        self.bits().for_each(|p| p.hash(state));
    }
}

/// `W x` replaced for one linear layer by
/// `post ⊙ (out ⊙ (W (x ⊙ in) + s·B A (x ⊙ in) + ΔW (x ⊙ in)) + bias)`
/// or, with `replace`, by `W' x + b'`.
#[derive(Debug, Clone, Default)]
pub struct LinearAdapter {
    /// `[in]`: IA³ feed-forward input scaling.
    pub in_scale: Option<Tensor>,
    /// Low-rank update.
    pub low_rank: Option<LowRank>,
    /// `[out, in]` dense update.
    pub delta: Option<Tensor>,
    /// `[out]`, applied before the bias (DoRA).
    pub out_scale: Option<Tensor>,
    /// `[out]`, applied after the bias (IA³ on non-feed-forward layers).
    pub post_scale: Option<Tensor>,
    /// DoRA magnitude `[out]`; turned into `out_scale` once the base weight
    /// is known ([`LinearAdapter::resolve_dora`]).
    pub dora_magnitude: Option<Tensor>,
    /// `[out, in]` replacement weight (`modules_to_save`).
    pub replace: Option<Tensor>,
    pub replace_bias: Option<Tensor>,
}

#[derive(Debug, Clone)]
pub struct LowRank {
    /// `[r, in]`
    pub a: Tensor,
    /// `[out, r]`
    pub b: Tensor,
    pub scale: f64,
    /// `[out]`, part of the scaled update (PEFT `lora_bias`).
    pub b_bias: Option<Tensor>,
}

/// Embedding-layer adapter: `E[t] + s·B·A[:, t]`, or a replaced table.
#[derive(Debug, Clone, Default)]
pub struct EmbedAdapter {
    /// `[vocab, r]` (A transposed, so rows are looked up by token).
    pub a_t: Option<Tensor>,
    /// `[hidden, r]`
    pub b: Option<Tensor>,
    pub scale: f64,
    /// `[vocab, hidden]` (`modules_to_save`).
    pub replace: Option<Tensor>,
}

#[derive(Debug, Clone, Default)]
pub struct Adapter {
    pub method: String,
    /// Keyed by the base weight name (`model.layers.0.self_attn.q_proj.weight`).
    pub linear: HashMap<String, LinearAdapter>,
    /// Keyed by the base embedding weight name.
    pub embed: HashMap<String, EmbedAdapter>,
    /// Copies of base weights PEFT saves next to the adapter
    /// (`<module>.base_layer.weight`, e.g. with `save_embedding_layers` or a
    /// tied `lm_head`), by base weight name -> shape. They must match the
    /// model's own weights in shape; the model's weights are used.
    pub base_copies: HashMap<String, Vec<usize>>,
    /// `general.architecture` of a GGUF adapter, whose layers have the row
    /// order of that architecture's GGUF files; PEFT ones have Hugging Face's.
    pub gguf_arch: Option<String>,
}

/// Row order of the Q and K projections, whose rotated pairs GGUF files of
/// some architectures store side by side ([`crate::model::arch`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowOrder {
    HuggingFace,
    Gguf,
}

impl LinearAdapter {
    /// Brings everything that goes by output row of a Q or K projection with
    /// `heads` heads into the order of the base weight, `to`.
    pub fn reorder_rows(&mut self, heads: usize, to: RowOrder) -> Result<()> {
        let reorder = |t: &mut Tensor| -> Result<()> {
            let rows = t.dim(0)?;
            if heads == 0 || rows % (2 * heads) != 0 {
                bail!("adapter: {rows} rows do not divide into {heads} attention heads");
            }
            let (dim, half) = (rows / heads, rows / heads / 2);
            let from = |i: usize| match to {
                RowOrder::Gguf => i % 2 * half + i / 2,
                RowOrder::HuggingFace => i % half * 2 + i / half,
            };
            let index: Vec<u32> = (0..rows).map(|r| (r / dim * dim + from(r % dim)) as u32).collect();
            *t = t.index_select(&Tensor::new(index, t.device())?, 0)?;
            Ok(())
        };
        if let Some(lr) = &mut self.low_rank {
            reorder(&mut lr.b)?;
            lr.b_bias.as_mut().map_or(Ok(()), reorder)?;
        }
        for v in [&mut self.post_scale, &mut self.dora_magnitude] {
            if let Some(t) = v {
                *t = t.flatten_all()?;
            }
        }
        [&mut self.delta, &mut self.out_scale, &mut self.post_scale, &mut self.dora_magnitude, &mut self.replace, &mut self.replace_bias]
            .into_iter()
            .flatten()
            .try_for_each(reorder)
    }

    /// DoRA: `out_scale = m / ‖W + s·B A‖₂` per output row. `w` is the base
    /// weight `[out, in]` (dequantized), as PEFT computes it.
    pub fn resolve_dora(&mut self, w: &Tensor) -> Result<()> {
        match self.dora_row_sumsq(w)? {
            Some(ss) => self.finish_dora(&ss),
            None => Ok(()),
        }
    }

    /// `Σ_in (W + s·B A)²` per output row, over the input columns `w` and
    /// `A` hold. Tensor-parallel ranks holding a slice of the input sum these
    /// across ranks before [`Self::finish_dora`]. `None` without DoRA.
    pub fn dora_row_sumsq(&self, w: &Tensor) -> Result<Option<Tensor>> {
        if self.dora_magnitude.is_none() {
            return Ok(None);
        }
        let mut full = w.to_dtype(DType::F32)?;
        if let Some(lr) = &self.low_rank {
            let (a, b) = (lr.a.to_dtype(DType::F32)?, lr.b.to_dtype(DType::F32)?);
            full = (full + (b.matmul(&a)? * lr.scale)?)?;
        }
        Ok(Some(full.sqr()?.sum(D::Minus1)?))
    }

    /// Turns the DoRA magnitude into `out_scale` given the full per-row
    /// squared norms.
    pub fn finish_dora(&mut self, row_sumsq: &Tensor) -> Result<()> {
        let Some(m) = self.dora_magnitude.take() else { return Ok(()) };
        self.out_scale = Some(m.to_dtype(DType::F32)?.broadcast_div(&row_sumsq.sqrt()?)?);
        Ok(())
    }

    /// Moves every tensor to `dev` as F32.
    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        let mv = |t: &Option<Tensor>| -> Result<Option<Tensor>> {
            t.as_ref().map(|t| Ok(t.to_dtype(DType::F32)?.contiguous()?.to_device(dev)?)).transpose()
        };
        Ok(Self {
            in_scale: mv(&self.in_scale)?,
            low_rank: self
                .low_rank
                .as_ref()
                .map(|l| -> Result<LowRank> {
                    Ok(LowRank {
                        a: l.a.to_dtype(DType::F32)?.contiguous()?.to_device(dev)?,
                        b: l.b.to_dtype(DType::F32)?.contiguous()?.to_device(dev)?,
                        scale: l.scale,
                        b_bias: mv(&l.b_bias)?,
                    })
                })
                .transpose()?,
            delta: mv(&self.delta)?,
            out_scale: mv(&self.out_scale)?,
            post_scale: mv(&self.post_scale)?,
            dora_magnitude: mv(&self.dora_magnitude)?,
            replace: mv(&self.replace)?,
            replace_bias: mv(&self.replace_bias)?,
        })
    }

    /// Adapter output for rows `x` (`[n, in]`, F32, already scaled by
    /// `in_scale` if any) given the base layer's output for the same rows
    /// without bias (`base_nobias`, `[n, out]`, F32) and the base bias.
    /// Returns the final `[n, out]` rows, bias included.
    pub fn apply(&self, x: &Tensor, base_nobias: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        if let Some(w) = &self.replace {
            let y = x.matmul(&w.t()?)?;
            return Ok(match &self.replace_bias {
                Some(b) => y.broadcast_add(b)?,
                None => y,
            });
        }
        let mut y = base_nobias.clone();
        if let Some(lr) = &self.low_rank {
            let mut u = x.matmul(&lr.a.t()?)?.matmul(&lr.b.t()?)?;
            if let Some(bb) = &lr.b_bias {
                u = u.broadcast_add(bb)?;
            }
            y = (y + (u * lr.scale)?)?;
        }
        if let Some(d) = &self.delta {
            y = (y + x.matmul(&d.t()?)?)?;
        }
        if let Some(s) = &self.out_scale {
            y = y.broadcast_mul(s)?;
        }
        if let Some(b) = bias {
            y = y.broadcast_add(b)?;
        }
        if let Some(s) = &self.post_scale {
            y = y.broadcast_mul(s)?;
        }
        Ok(y)
    }
}

impl EmbedAdapter {
    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        let mv = |t: &Option<Tensor>| -> Result<Option<Tensor>> {
            t.as_ref().map(|t| Ok(t.to_dtype(DType::F32)?.contiguous()?.to_device(dev)?)).transpose()
        };
        Ok(Self { a_t: mv(&self.a_t)?, b: mv(&self.b)?, scale: self.scale, replace: mv(&self.replace)? })
    }

    /// Embedding rows for `ids` (`[n]`, u32) given the base rows `[n, hidden]` (F32).
    pub fn apply(&self, ids: &Tensor, base: &Tensor) -> Result<Tensor> {
        if let Some(t) = &self.replace {
            return Ok(t.index_select(ids, 0)?);
        }
        match (&self.a_t, &self.b) {
            (Some(a), Some(b)) => {
                let u = a.index_select(ids, 0)?.matmul(&b.t()?)?;
                Ok((base + (u * self.scale)?)?)
            }
            _ => Ok(base.clone()),
        }
    }
}

// ---------------------------------------------------------------- loading

/// The parameter names PEFT stores under a target module.
const PARAMS: &[&str] = &[
    "lora_A", "lora_B", "lora_E", "lora_magnitude_vector", "lora_embedding_A", "lora_embedding_B", "ranknum",
    "hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b", "hada_t1", "hada_t2", "lokr_w1", "lokr_w1_a", "lokr_w1_b",
    "lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2", "ia3_l", "vera_lambda_b", "vera_lambda_d", "modules_to_save",
    "oft_r", "oft_s", "boft_R", "boft_s",
];

/// Module path as the base checkpoint names it.
fn normalize_module(m: &str) -> String {
    let m = m.strip_prefix("base_model.model.").unwrap_or(m);
    let m = if let Some(rest) = m.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = m.strip_prefix("language_model.") {
        rest.to_string()
    } else {
        m.to_string()
    };
    m
}

/// `(module, param, leaf)` of a PEFT key, e.g.
/// `base_model.model.model.layers.0.mlp.up_proj.lora_A.default.weight`
/// -> (`model.layers.0.mlp.up_proj`, `lora_A`, `weight`).
fn split_key(key: &str) -> Option<(String, String, String)> {
    let parts: Vec<&str> = key.split('.').collect();
    let i = parts.iter().position(|p| PARAMS.contains(p))?;
    let leaf = if i + 1 < parts.len() { parts[parts.len() - 1].to_string() } else { String::new() };
    Some((normalize_module(&parts[..i].join(".")), parts[i].to_string(), leaf))
}

/// PEFT `rank_pattern` / `alpha_pattern` / target lists: a key matches a
/// module when it is the module path or a `.`-separated suffix of it.
fn pattern_matches(pattern: &str, module: &str) -> Result<bool> {
    if pattern.chars().any(|c| "*+?[](){}|^$\\".contains(c)) {
        bail!("adapter: regular-expression module pattern {pattern:?} is not supported; list module names");
    }
    Ok(module == pattern || module.ends_with(&format!(".{pattern}")))
}

fn pattern_value(map: Option<&serde_json::Map<String, serde_json::Value>>, module: &str) -> Result<Option<f64>> {
    let Some(map) = map else { return Ok(None) };
    for (k, v) in map {
        if pattern_matches(k, module)? {
            return Ok(v.as_f64());
        }
    }
    Ok(None)
}

fn listed(v: Option<&serde_json::Value>, module: &str) -> Result<bool> {
    match v {
        Some(serde_json::Value::Array(a)) => {
            for p in a.iter().filter_map(|x| x.as_str()) {
                if pattern_matches(p, module)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Some(serde_json::Value::String(s)) => pattern_matches(s, module),
        _ => Ok(false),
    }
}

/// Loads a PEFT adapter directory (`adapter_config.json` +
/// `adapter_model.safetensors`) or a llama.cpp LoRA `.gguf` file.
pub fn load(path: &Path) -> Result<Adapter> {
    if path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
        return load_gguf(path);
    }
    let cfg_path = path.join("adapter_config.json");
    let cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&cfg_path).with_context(|| format!("adapter: cannot read {}", cfg_path.display()))?,
    )
    .with_context(|| format!("adapter: {} is not valid JSON", cfg_path.display()))?;
    let weights = path.join("adapter_model.safetensors");
    if !weights.exists() {
        bail!(
            "adapter: {} not found (only safetensors adapters are loaded; convert adapter_model.bin first)",
            weights.display()
        );
    }
    let tensors = candle_core::safetensors::load(&weights, &Device::Cpu)
        .with_context(|| format!("adapter: cannot read {}", weights.display()))?;
    from_peft(&cfg, tensors)
}

/// Builds an adapter from a PEFT config and its tensors.
pub fn from_peft(cfg: &serde_json::Value, tensors: HashMap<String, Tensor>) -> Result<Adapter> {
    let method = cfg.get("peft_type").and_then(|v| v.as_str()).unwrap_or("LORA").to_ascii_uppercase();
    match method.as_str() {
        "LORA" | "ADALORA" | "LOHA" | "LOKR" | "IA3" | "VERA" => {}
        "PROMPT_TUNING" | "PREFIX_TUNING" | "P_TUNING" | "MULTITASK_PROMPT_TUNING" | "ADAPTION_PROMPT" | "CPT" => {
            bail!("adapter: {method} adds virtual tokens rather than changing layers; it is not supported")
        }
        other => bail!(
            "adapter: method {other} is not supported (supported: LoRA, rsLoRA, DoRA, AdaLoRA, VeRA, LoHa, LoKr, IA3, modules_to_save)"
        ),
    }
    let num = |k: &str| cfg.get(k).and_then(|v| v.as_f64());
    let rank_pattern = cfg.get("rank_pattern").and_then(|v| v.as_object());
    let alpha_pattern = cfg.get("alpha_pattern").and_then(|v| v.as_object());
    let use_rslora = cfg.get("use_rslora").and_then(|v| v.as_bool()).unwrap_or(false);

    // Group tensors by module.
    let mut modules: HashMap<String, HashMap<String, Tensor>> = HashMap::new();
    let mut out_base = HashMap::new();
    let mut vera_a = None;
    let mut vera_b = None;
    for (k, t) in tensors {
        if k.ends_with("vera_A") || k.ends_with("vera_A.weight") {
            vera_a = Some(t);
            continue;
        }
        if k.ends_with("vera_B") || k.ends_with("vera_B.weight") {
            vera_b = Some(t);
            continue;
        }
        if let Some(pos) = k.find(".base_layer.") {
            let module = normalize_module(&k[..pos]);
            out_base.insert(format!("{module}.{}", &k[pos + ".base_layer.".len()..]), t.dims().to_vec());
            continue;
        }
        let Some((module, param, leaf)) = split_key(&k) else {
            // PEFT >= 0.15 saves a `modules_to_save` layer under its plain name.
            let plain = k
                .strip_suffix(".weight")
                .map(|m| (m, "modules_to_save"))
                .or_else(|| k.strip_suffix(".bias").map(|m| (m, "modules_to_save.bias")));
            if let Some((m, p)) = plain {
                let module = normalize_module(m);
                if listed(cfg.get("modules_to_save"), &module)? {
                    modules.entry(module).or_default().insert(p.to_string(), t);
                    continue;
                }
            }
            bail!("adapter: unrecognised tensor {k} for method {method}");
        };
        let name = if leaf == "bias" { format!("{param}.bias") } else { param };
        modules.entry(module).or_default().insert(name, t);
    }

    let mut out = Adapter { method: method.clone(), base_copies: out_base, ..Default::default() };
    for (module, p) in modules {
        let get = |n: &str| p.get(n).cloned();
        if let Some(bad) = ["oft_r", "oft_s", "boft_R", "boft_s", "hada_t1", "hada_t2", "lokr_t2"].iter().find(|n| p.contains_key(**n)) {
            bail!("adapter: {module} uses {bad} (orthogonal or convolutional adapter), which is not supported");
        }
        let alpha_of = |default_key: &str| -> Result<Option<f64>> {
            Ok(pattern_value(alpha_pattern, &module)?.or_else(|| num(default_key)))
        };

        // Fully replaced layer.
        if let Some(w) = get("modules_to_save") {
            let is_embed = module.ends_with("embed_tokens") || module.ends_with("wte") || module.ends_with("tok_embeddings");
            if is_embed {
                out.embed.entry(format!("{module}.weight")).or_default().replace = Some(w);
            } else {
                let e = out.linear.entry(format!("{module}.weight")).or_default();
                e.replace = Some(w);
                e.replace_bias = get("modules_to_save.bias");
            }
            continue;
        }

        // Embedding LoRA.
        if let (Some(a), Some(b)) = (get("lora_embedding_A"), get("lora_embedding_B")) {
            let r = a.dim(0)? as f64;
            let alpha = alpha_of("lora_alpha")?.unwrap_or(r);
            let scale = if use_rslora { alpha / r.sqrt() } else { alpha / r };
            let e = out.embed.entry(format!("{module}.weight")).or_default();
            e.a_t = Some(a.t()?.contiguous()?);
            e.b = Some(b);
            e.scale = scale;
            continue;
        }

        let mut la = LinearAdapter::default();
        match method.as_str() {
            "LORA" | "ADALORA" => {
                let a = get("lora_A").ok_or_else(|| anyhow!("adapter: {module} has no lora_A"))?;
                let b = get("lora_B").ok_or_else(|| anyhow!("adapter: {module} has no lora_B"))?;
                let r = a.dim(0)? as f64;
                let (a, scale) = if method == "ADALORA" {
                    let e = get("lora_E").ok_or_else(|| anyhow!("adapter: AdaLoRA {module} has no lora_E"))?;
                    let ranknum = match get("ranknum") {
                        Some(t) => t.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?.first().copied().unwrap_or(r),
                        None => r,
                    };
                    let alpha = alpha_of("lora_alpha")?.filter(|a| *a > 0.0).unwrap_or(r);
                    (a.broadcast_mul(&e.reshape((a.dim(0)?, 1))?)?, alpha / (ranknum + 1e-5))
                } else {
                    let alpha = alpha_of("lora_alpha")?.unwrap_or(r);
                    (a, if use_rslora { alpha / r.sqrt() } else { alpha / r })
                };
                la.low_rank = Some(LowRank { a, b, scale, b_bias: get("lora_B.bias") });
                la.dora_magnitude = get("lora_magnitude_vector");
            }
            "VERA" => {
                let (va, vb) = (
                    vera_a.as_ref().ok_or_else(|| anyhow!("adapter: VeRA without saved projections (save_projection=False) cannot be reproduced"))?,
                    vera_b.as_ref().ok_or_else(|| anyhow!("adapter: VeRA without saved projections cannot be reproduced"))?,
                );
                let lb = get("vera_lambda_b").ok_or_else(|| anyhow!("adapter: {module} has no vera_lambda_b"))?;
                let ld = get("vera_lambda_d").ok_or_else(|| anyhow!("adapter: {module} has no vera_lambda_d"))?;
                let (out_f, r) = (lb.dim(0)?, ld.dim(0)?);
                // The layer's in-features come from the base weight; slice later.
                la.low_rank = Some(LowRank {
                    a: va.narrow(0, 0, r)?.broadcast_mul(&ld.reshape((r, 1))?)?,
                    b: vb.narrow(0, 0, out_f)?.narrow(1, 0, r)?.broadcast_mul(&lb.reshape((out_f, 1))?)?,
                    scale: 1.0,
                    b_bias: None,
                });
            }
            "LOHA" => {
                let w = |n: &str| get(n).ok_or_else(|| anyhow!("adapter: LoHa {module} has no {n}"));
                let (w1a, w1b, w2a, w2b) = (w("hada_w1_a")?, w("hada_w1_b")?, w("hada_w2_a")?, w("hada_w2_b")?);
                let r = pattern_value(rank_pattern, &module)?.or_else(|| num("r")).unwrap_or(w1b.dim(0)? as f64);
                let alpha = alpha_of("alpha")?.unwrap_or(r);
                let d = (w1a.matmul(&w1b)? * w2a.matmul(&w2b)?)?;
                la.delta = Some((d * (alpha / r))?);
            }
            "LOKR" => {
                let part = |full: &str, a: &str, b: &str| -> Result<Tensor> {
                    match (get(full), get(a), get(b)) {
                        (Some(w), _, _) => Ok(w),
                        (None, Some(a), Some(b)) => Ok(a.matmul(&b)?),
                        _ => Err(anyhow!("adapter: LoKr {module} has neither {full} nor {a}/{b}")),
                    }
                };
                let w1 = part("lokr_w1", "lokr_w1_a", "lokr_w1_b")?;
                let w2 = part("lokr_w2", "lokr_w2_a", "lokr_w2_b")?;
                let r = pattern_value(rank_pattern, &module)?.or_else(|| num("r")).unwrap_or(1.0);
                let alpha = alpha_of("alpha")?.unwrap_or(r);
                la.delta = Some((kron(&w1, &w2)? * (alpha / r))?);
            }
            "IA3" => {
                let l = get("ia3_l").ok_or_else(|| anyhow!("adapter: IA3 {module} has no ia3_l"))?.flatten_all()?;
                if listed(cfg.get("feedforward_modules"), &module)? {
                    la.in_scale = Some(l);
                } else {
                    la.post_scale = Some(l);
                }
            }
            _ => {}
        }
        out.linear.insert(format!("{module}.weight"), la);
    }
    if out.linear.is_empty() && out.embed.is_empty() {
        bail!("adapter: no adapted layers found");
    }
    Ok(out)
}

/// `kron(a, b)` for 2-D tensors.
pub fn kron(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (m, n) = a.dims2()?;
    let (p, q) = b.dims2()?;
    let a4 = a.reshape((m, 1, n, 1))?;
    let b4 = b.reshape((1, p, 1, q))?;
    Ok(a4.broadcast_mul(&b4)?.reshape((m * p, n * q))?)
}

/// llama.cpp LoRA adapter (`convert_lora_to_gguf.py`): `<tensor>.lora_a`
/// `[r, in]` and `<tensor>.lora_b` `[out, r]`, scale `adapter.lora.alpha / r`.
fn load_gguf(path: &Path) -> Result<Adapter> {
    use candle_core::quantized::gguf_file::Value;
    let map = crate::loader::gguf_map::GgufMap::open(path).with_context(|| format!("adapter: {} is not a readable GGUF file", path.display()))?;
    let c = &map.content;
    let s = |k: &str| match c.metadata.get(k) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    };
    if s("general.type").as_deref() != Some("adapter") {
        bail!("adapter: {} is a GGUF model, not an adapter (general.type != adapter)", path.display());
    }
    if let Some(t) = s("adapter.type").filter(|t| t != "lora") {
        bail!("adapter: GGUF adapter type {t} is not supported");
    }
    let alpha = c.metadata.get("adapter.lora.alpha").and_then(|v| v.to_f32().ok()).unwrap_or(0.0) as f64;
    let names: Vec<String> = c.tensor_infos.keys().cloned().collect();
    let mut out = Adapter { method: "LORA (gguf)".into(), gguf_arch: s("general.architecture"), ..Default::default() };
    for n in &names {
        let Some(base) = n.strip_suffix(".lora_a") else { continue };
        if base == "token_embd.weight" {
            bail!("adapter: {}: GGUF LoRA on token_embd is not supported; use the PEFT adapter directory", path.display());
        }
        let bn = format!("{base}.lora_b");
        if !c.tensor_infos.contains_key(&bn) {
            bail!("adapter: {n} has no matching {bn}");
        }
        let a = map.tensor(n, &Device::Cpu)?.dequantize(&Device::Cpu)?;
        let b = map.tensor(&bn, &Device::Cpu)?.dequantize(&Device::Cpu)?;
        let r = a.dim(0)? as f64;
        let scale = if alpha > 0.0 { alpha / r } else { 1.0 };
        let hf = crate::graph::scan::map_gguf_name(base);
        out.linear.insert(hf, LinearAdapter { low_rank: Some(LowRank { a, b, scale, b_bias: None }), ..Default::default() });
    }
    if out.linear.is_empty() {
        bail!("adapter: {} holds no LoRA tensors", path.display());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peft_keys_split_into_module_and_param() {
        let (m, p, l) = split_key("base_model.model.model.layers.3.mlp.up_proj.lora_A.default.weight").unwrap_or_default();
        assert_eq!((m.as_str(), p.as_str(), l.as_str()), ("model.layers.3.mlp.up_proj", "lora_A", "weight"));
        let (m, p, _) = split_key("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_magnitude_vector").unwrap_or_default();
        assert_eq!((m.as_str(), p.as_str()), ("model.layers.0.self_attn.q_proj", "lora_magnitude_vector"));
        assert!(split_key("base_model.model.model.layers.0.self_attn.q_proj.weight").is_none());
    }

    #[test]
    fn patterns_match_on_module_boundaries() -> Result<()> {
        assert!(pattern_matches("q_proj", "model.layers.0.self_attn.q_proj")?);
        assert!(pattern_matches("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_proj")?);
        assert!(!pattern_matches("proj", "model.layers.0.self_attn.q_proj")?);
        assert!(pattern_matches(".*q_proj", "x").is_err());
        Ok(())
    }

    /// What the converters do to the weight: `reshape(heads, 2, d/2, in)`,
    /// swap the middle axes, flatten.
    #[test]
    fn rows_are_reordered_as_the_gguf_converter_does() -> Result<()> {
        let (heads, d) = (3, 8);
        let w = Tensor::arange(0f32, (heads * d) as f32, &Device::Cpu)?.reshape((heads * d, 1))?;
        let want = w.reshape((heads, 2, d / 2, 1))?.transpose(1, 2)?.contiguous()?.reshape((heads * d, 1))?;
        let mut la = LinearAdapter { delta: Some(w.clone()), dora_magnitude: Some(w.t()?), ..Default::default() };
        la.reorder_rows(heads, RowOrder::Gguf)?;
        let rows = |t: &Option<Tensor>| -> Result<Vec<f32>> { Ok(t.as_ref().context("lost")?.flatten_all()?.to_vec1()?) };
        assert_eq!(rows(&la.delta)?, want.flatten_all()?.to_vec1::<f32>()?);
        assert_eq!(rows(&la.dora_magnitude)?, rows(&la.delta)?);
        la.reorder_rows(heads, RowOrder::HuggingFace)?;
        assert_eq!(rows(&la.delta)?, w.flatten_all()?.to_vec1::<f32>()?);
        assert!(la.reorder_rows(5, RowOrder::Gguf).is_err());
        Ok(())
    }

    #[test]
    fn kron_matches_definition() -> Result<()> {
        let a = Tensor::new(&[[1f32, 2.], [3., 4.]], &Device::Cpu)?;
        let b = Tensor::new(&[[0f32, 5.], [6., 7.]], &Device::Cpu)?;
        let k = kron(&a, &b)?.to_vec2::<f32>()?;
        assert_eq!(k[0], vec![0., 5., 0., 10.]);
        assert_eq!(k[3], vec![18., 21., 24., 28.]);
        Ok(())
    }
}
