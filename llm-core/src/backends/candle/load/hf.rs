//! Reading a Hugging Face model directory: `config.json` -> `ModelMeta`,
//! safetensors (dense, AWQ/GPTQ/bnb/MLX/FP8/microscaling) -> weight maps.

use crate::loader::gptq::ZeroPoint;
use super::super::*;
use super::hf_quant::Format;
use super::{placement, LoadedTensors};
use crate::loader::compressed_tensors::CompressedTensorsFormat;
use crate::loader::gguf_map::{load_threads, map_in_order, HostTable};
use crate::loader::st_map::SafetensorsMap;
use candle_core::quantized::QTensor;
use std::collections::HashSet;
use std::path::PathBuf;
use llm_kernel::group_q4::{GroupQ4, PackedCodes};

const WORD_TABLE: &str = "model.embed_tokens.weight";
/// The output layer's name in the graph of a model with tied embeddings.
const TIED_HEAD: &str = "lm_head.weight";

/// The checkpoint's weight files: those its index lists, else every one in the
/// directory. Fails when one is missing or a tensor would come from two.
fn weight_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let index = path.join("model.safetensors.index.json");
    if index.is_file() {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&index)?)
            .with_context(|| format!("{} is not valid JSON", index.display()))?;
        let names = v.get("weight_map").and_then(|m| m.as_object()).ok_or_else(|| anyhow!("{} has no weight_map", index.display()))?;
        let files: std::collections::BTreeSet<&str> = names.values().filter_map(|f| f.as_str()).collect();
        let missing: Vec<&str> = files.iter().copied().filter(|f| !path.join(f).is_file()).collect();
        if !missing.is_empty() {
            bail!("{} of {} weight files are missing in {}: {}", missing.len(), files.len(), path.display(), missing.join(", "));
        }
        if !files.is_empty() {
            return Ok(files.into_iter().map(|f| path.join(f)).collect());
        }
    }
    let mut files = Vec::new();
    for entry in std::fs::read_dir(path).with_context(|| format!("cannot read {}", path.display()))? {
        let p = entry?.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // Not weights of the decoder: draft heads, the constants of traced
        // graphs, Mistral's own copy of the model, LoRA adapters.
        let other = name.contains("_mtp.")
            || name.starts_with("mtp.")
            || name.contains(".ir.")
            || name.starts_with("consolidated")
            || name.starts_with("adapter_");
        if name.ends_with(".safetensors") && !other {
            files.push(p);
        }
    }
    if files.is_empty() {
        bail!("No safetensors files found in {path:?}");
    }
    files.sort();
    // Named `model-00001-of-00004.safetensors`, but without an index.
    for f in &files {
        let of = f.file_stem().and_then(|n| n.to_str()).and_then(|n| n.rsplit_once("-of-")).and_then(|(_, n)| n.parse::<usize>().ok());
        if let Some(n) = of.filter(|&n| n != files.len()) {
            bail!("{} holds {} of the checkpoint's {n} weight files", path.display(), files.len());
        }
    }
    Ok(files)
}

impl CandleBackend {
    /// The metadata of a model whose `config.json` the native graph cannot
    /// make sense of (`why`): from its traced graph, which is made if needed.
    fn meta_of_trace(&self, path: &Path, why: anyhow::Error) -> Result<ModelMeta> {
        let never = super::graph::traced_graph_choice()? == Some(false);
        if never {
            return Err(why.context("LLM_USE_ATEN_IR=0 allows only a native graph, and this model has none"));
        }
        if path.is_file() || self.tp.is_some() || !path.join("config.json").is_file() {
            return Err(why);
        }
        let ir = path.join(crate::graph::GRAPH_IR_FILENAME);
        if !ir.exists() {
            println!("  [aten-ir] {why:#}; tracing the model's own code instead");
            super::graph::export_aten_ir(path)
                .with_context(|| format!("{why:#}. It would need a graph traced from its own code, which failed too"))?;
        }
        crate::graph::GraphIr::from_file(&ir)?.model_meta(path).with_context(|| format!("{why:#}"))
    }

    /// Model metadata and tensors from the HF model directory (or file) at `path`.
    pub(super) fn read_hf(&mut self, path: &Path, t: &mut LoadedTensors) -> Result<ModelMeta> {
        let LoadedTensors { weights, packed_qmatmuls, group_q4, config_rope_freqs, .. } = t;
        let meta = {
                let model_dir = if path.is_file() {
                    path.parent().unwrap_or(Path::new("."))
                } else {
                    path
                };
                let config_path = model_dir.join("config.json");
                let mut meta = match parse_config(&config_path).context("Failed to parse config.json in CandleBackend") {
                    Ok(meta) => meta,
                    Err(e) => self.meta_of_trace(path, e)?,
                };

                // `eos_token_id` in a real HF checkpoint is commonly a LIST, not a
                // single value (Gemma/Llama-3/Qwen often declare both a
                // pretraining EOS and a chat-template turn-end id this way) -
                // reading only a scalar silently drops the others. It also more
                // often lives in `generation_config.json` (the file HF's own
                // `generate()` actually reads this from) than in `config.json`,
                // which may omit it or carry a stale/different value - prefer
                // `generation_config.json` when present, falling back to
                // `config.json`, in that order, merging whichever of them
                // actually declares a value (not both unconditionally).
                // Checks `text_config.eos_token_id` too: real multimodal HF
                // configs (Gemma-4, Qwen-VL, ...) commonly nest the text
                // decoder's own fields there (same convention `parse_config`'s
                // own `lookup` already handles for every OTHER field) - a
                // top-level-only check silently missed it for any such config.
                fn extract_eos_ids(v: &serde_json::Value) -> Vec<u32> {
                    fn from_field(v: &serde_json::Value) -> Vec<u32> {
                        match v.get("eos_token_id") {
                            Some(serde_json::Value::Array(arr)) => {
                                arr.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()
                            }
                            Some(id) => id.as_u64().map(|x| x as u32).into_iter().collect(),
                            None => Vec::new(),
                        }
                    }
                    let top = from_field(v);
                    if !top.is_empty() {
                        return top;
                    }
                    v.get("text_config").map(from_field).unwrap_or_default()
                }
                let eos_token_ids: Vec<u32> = {
                    let mut ids = Vec::new();
                    let gen_config_path = model_dir.join("generation_config.json");
                    if let Ok(contents) = std::fs::read_to_string(&gen_config_path) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&contents) {
                            ids = extract_eos_ids(&v);
                        }
                    }
                    if ids.is_empty() {
                        let mut file = std::fs::File::open(&config_path)?;
                        let mut contents = String::new();
                        use std::io::Read;
                        file.read_to_string(&mut contents)?;
                        let v: serde_json::Value = serde_json::from_str(&contents)?;
                        ids = extract_eos_ids(&v);
                    }
                    // Additive, not just a fallback for when the above is empty:
                    // a real checkpoint's chat-template turn-end token can be a
                    // SEPARATE valid stop id from its primary config-declared
                    // EOS (same reasoning as the GGUF path's identical fix just
                    // above - see that comment).
                    ids.extend(find_eos_in_hf_tokenizer_files(
                        model_dir,
                        crate::types::END_TOKENS,
                    ));
                    // Order-preserving dedup (NOT sort+dedup): `eos_token_id()`'s
                    // single-value getter takes `.first()`, which must stay the
                    // real primary EOS id from config, not whichever value
                    // happens to sort smallest.
                    let mut seen = std::collections::HashSet::new();
                    ids.retain(|id| seen.insert(*id));
                    ids
                };
                if eos_token_ids.is_empty() {
                    tracing::warn!(
                        "Could not determine an EOS token id for {:?} from generation_config.json, \
                         config.json, or tokenizer files; generation will not stop on EOS (only \
                         max_new_tokens bounds it) unless the caller resolves additional \
                         EOS candidates itself.",
                        path
                    );
                }
                self.eos_token_ids = eos_token_ids;

                let sf_files = weight_files(path)?;

                // Detect AWQ/GPTQ pre-quantization from config.json (bitsandbytes
                // is rejected earlier in `parse_config`; awq/gptq are allowed
                // through to be dequantized here). Read directly rather than
                // threading a new field through `ModelMeta` (which has ~9
                // construction sites across the codebase) to keep this change's
                // blast radius small.
                let config_value: Option<serde_json::Value> = Some(serde_json::from_str(&std::fs::read_to_string(&config_path)?)?);
                let packed_quant: Option<(String, usize)> = config_value.as_ref().and_then(|v| {
                    let qc = v.get("quantization_config")?;
                    let method = qc.get("quant_method")?.as_str()?.to_lowercase();
                    if method == "awq" || method == "gptq" {
                        // A group size of -1 means one group per output.
                        let group_size = qc.get("group_size").and_then(|g| g.as_i64()).unwrap_or(128);
                        Some((method, usize::try_from(group_size).ok().filter(|&g| g > 0).unwrap_or(usize::MAX)))
                    } else {
                        None
                    }
                });
                if let Some((method, _)) = &packed_quant {
                    let qc = config_value.as_ref().and_then(|v| v.get("quantization_config"));
                    let bits = qc.and_then(|q| q.get("bits").or_else(|| q.get("w_bit"))).and_then(|b| b.as_u64());
                    if let Some(bits) = bits.filter(|&b| b != 4) {
                        return Err(anyhow!("{method} checkpoints with {bits}-bit weights are not supported (only 4-bit)"));
                    }
                }
                // Detect MLX affine-quantized pre-quantization (see
                // `loader/mlx.rs`'s module doc for the format, verified against
                // a real `mlx-community/*` checkpoint's own bytes) - independent
                // of and mutually exclusive with the AWQ/GPTQ check above (a
                // real checkpoint carries one or the other, never both).
                let mlx_quant: Option<crate::loader::mlx::MlxQuantConfig> = if packed_quant.is_none() {
                    match &config_value {
                        // Propagate a real detection error (unsupported mode/bits)
                        // instead of silently treating it as "not MLX-quantized" -
                        // that would fall through to the plain-safetensors path
                        // and load the packed integer bytes as if they were dense
                        // F16/BF16 weights, producing meaningless output with no
                        // warning.
                        Some(v) => crate::loader::mlx::detect_mlx_quantization(v)?,
                        None => None,
                    }
                } else {
                    None
                };

                // Before compressed-tensors, which writes NVFP4 as one of its formats.
                let ms_quant: Option<crate::loader::microscaling::MicroscalingFormat> =
                    if packed_quant.is_none() && mlx_quant.is_none() {
                        match &config_value {
                            Some(v) => crate::loader::microscaling::detect_microscaling_quant(v)?,
                            None => None,
                        }
                    } else {
                        None
                    };

                let ct_quant: Option<crate::loader::compressed_tensors::CompressedTensorsFormat> =
                    if packed_quant.is_none() && mlx_quant.is_none() && ms_quant.is_none() {
                        match &config_value {
                            Some(v) => crate::loader::compressed_tensors::detect_compressed_tensors(v)?,
                            None => None,
                        }
                    } else {
                        None
                    };

                let bnb_quant: Option<crate::loader::bnb::BnbConfig> =
                    if packed_quant.is_none() && mlx_quant.is_none() && ct_quant.is_none() && ms_quant.is_none() {
                        config_value.as_ref().and_then(crate::loader::bnb::detect_bnb_4bit)
                    } else {
                        None
                    };

                // Weights in a scheme nobody decodes would be read as plain ones.
                if let Some(q) = config_value.as_ref().and_then(|v| v.get("quantization_config").or_else(|| v.get("compression_config"))) {
                    let known = packed_quant.is_some() || mlx_quant.is_some() || ct_quant.is_some() || bnb_quant.is_some() || ms_quant.is_some();
                    if !known && q.as_object().is_some_and(|q| !q.is_empty()) {
                        let method = q.get("quant_method").and_then(|m| m.as_str()).unwrap_or("unnamed");
                        bail!("quantization method {method:?} in config.json is not supported");
                    }
                }

                // Read partial RoPE dimension from HF config.json if declared.
                if let Some(ref cv) = config_value {
                    let tc = cv.get("text_config").unwrap_or(cv);
                    let rope = tc.get("rope_parameters").or_else(|| tc.get("rope_scaling"));
                    self.mrope = rope.and_then(|r| {
                        let s = r.get("mrope_section")?.as_array()?;
                        let s: Vec<usize> = s.iter().filter_map(|v| v.as_u64()).map(|v| v as usize).collect();
                        Some(crate::backends::attention::Mrope {
                            sections: s.try_into().ok()?,
                            interleaved: r.get("mrope_interleaved").and_then(|v| v.as_bool()).unwrap_or(false),
                        })
                    });
                    let full = tc.get("rope_parameters").and_then(|rp| rp.get("full_attention"));
                    let proportional = full.and_then(|f| f.get("rope_type")).and_then(|v| v.as_str()) == Some("proportional");
                    if proportional {
                        // HF `_compute_proportional_rope_parameters`: over the full
                        // (global) head_dim, the first `factor * hd / 2` frequency
                        // pairs rotate at 1/theta^(2i/hd); the rest get inv_freq 0
                        // (pass through). Expressed as GGUF-style divisors so the
                        // one existing `rope_freqs` path applies it - only to layers
                        // whose half_dim matches (sliding layers keep default RoPE).
                        let hd = meta.key_length.unwrap_or(meta.head_dim);
                        let factor = full.and_then(|f| f.get("partial_rotary_factor")).and_then(|v| v.as_f64()).unwrap_or(1.0);
                        let angles = ((factor * hd as f64) as usize) / 2;
                        let stretch = full.and_then(|f| f.get("factor")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                        let divisors: Vec<f32> = (0..hd / 2).map(|i| if i < angles { stretch } else { 1e30 }).collect();
                        *config_rope_freqs = Some(Tensor::from_vec(divisors, hd / 2, &Device::Cpu)?);
                    } else {
                        let prf = tc.get("partial_rotary_factor")
                            .or_else(|| tc.get("rope_parameters").and_then(|rp| rp.get("partial_rotary_factor")))
                            .and_then(|v| v.as_f64());
                        if let Some(factor) = prf {
                            if factor > 0.0 && factor < 1.0 {
                                self.rope_dim = Some(((meta.head_dim as f64) * factor).round() as usize);
                            }
                        }
                    }
                }

                // Text model only: multimodal towers are loaded by their own
                // encoders, and multi-token-prediction heads are not run.
                let open = |traced: bool| -> Result<SafetensorsMap> {
                    let mut map = SafetensorsMap::open(&sf_files, |n| {
                        !crate::loader::safetensors::is_media_tower_tensor(n) && (traced || !n.starts_with("mtp."))
                    })?;
                    if !traced {
                        // Multimodal checkpoints nest the text decoder one level
                        // down, in one of two places.
                        map.replace_prefix("model.language_model.", "model.");
                        map.replace_prefix("language_model.", "");
                    }
                    Ok(map)
                };
                let mut will_use_aten_ir = super::graph::traced_graph_choice()?
                    .unwrap_or_else(|| model_dir.join(crate::graph::GRAPH_IR_FILENAME).exists());
                let format = if let Some((method, group)) = packed_quant {
                    Some(if method == "awq" {
                        Format::Awq { group }
                    } else {
                        let config = config_value.as_ref().and_then(|v| v.get("quantization_config"));
                        let zero = config.map_or(ZeroPoint::StoredPlusOne, ZeroPoint::from_config);
                        Format::Gptq { group, zero }
                    })
                } else if let Some(c) = mlx_quant {
                    Some(Format::Mlx(c))
                } else if let Some(f) = ct_quant {
                    Some(match f {
                        CompressedTensorsFormat::Fp8 => Format::Fp8,
                        CompressedTensorsFormat::PackQuantized { bits, group_size, symmetric } => {
                            Format::Packed { bits, group: group_size, symmetric }
                        }
                    })
                } else if let Some(c) = bnb_quant {
                    Some(Format::Bnb(c))
                } else {
                    ms_quant.map(Format::Micro)
                };
                let mut map = open(will_use_aten_ir)?;
                if !will_use_aten_ir {
                    if let Err(e) = self.check_native(config_value.as_ref(), &mut meta, &map, format.as_ref()) {
                        // Its own code knows how it computes: trace that.
                        let never = super::graph::traced_graph_choice()? == Some(false);
                        if never {
                            return Err(e.context("LLM_USE_ATEN_IR=0 allows only a native graph, and this model has none"));
                        }
                        if path.is_file() || self.tp.is_some() {
                            return Err(e);
                        }
                        println!("  [aten-ir] {e:#}; tracing the model's own code instead");
                        super::graph::export_aten_ir(model_dir)
                            .with_context(|| format!("{e:#}. It would need a graph traced from its own code, which failed too"))?;
                        will_use_aten_ir = true;
                        map = open(true)?;
                    }
                }
                if will_use_aten_ir {
                    self.arch = None;
                    self.attn_softcap = None;
                    self.rope_tables.clear();
                }

                // Tensor parallel: decide this rank's weight split from the
                // checkpoint's tensor roles before anything is placed.
                self.tp_plan = self.make_tp_plan(map.names().cloned().collect(), meta.n_heads, meta.n_kv_heads)?;

                let (layers, mut plain) = match &format {
                    Some(f) => f.split(&map),
                    None => (Vec::new(), map.names().cloned().collect()),
                };
                // Some exporters write a tied head out as a second copy of the
                // word table. Reading it would double their memory.
                if meta.tie_word_embeddings && !will_use_aten_ir && plain.iter().any(|n| n == TIED_HEAD) {
                    if map.same_tensor(TIED_HEAD, WORD_TABLE)? {
                        println!("  [weights] {TIED_HEAD} is a copy of {WORD_TABLE}: loaded once");
                        plain.retain(|n| n != TIED_HEAD);
                    } else {
                        tracing::warn!("the config ties {TIED_HEAD} to {WORD_TABLE}, but the checkpoint's two tensors differ; using both");
                    }
                }
                let map = std::sync::Arc::new(map);
                if meta.has_vision_encoder {
                    self.start_vision_probe(path, &map);
                }
                let mut cpu_tensors: HashMap<String, Tensor> = HashMap::new();
                let mut packed_bytes = 0;
                if let Some(f) = &format {
                    // Weights another operator than a plain matmul reads
                    // (experts, state-space mixers) have to be blocks.
                    let names: Vec<String> = layers.iter().map(|b| format!("{b}.weight")).chain(plain.iter().cloned()).collect();
                    let blocks_only: HashSet<String> = match scan_tensors(&names) {
                        Ok(group) if !will_use_aten_ir => {
                            let graph = build_graph(&meta, &group);
                            let plain: HashSet<&str> = super::matmul_weights(&graph).collect();
                            names[..layers.len()].iter().filter(|n| !plain.contains(n.as_str())).cloned().collect()
                        }
                        // The graph comes from elsewhere: `repack_shared_group_q4`.
                        _ => HashSet::new(),
                    };
                    packed_bytes = self.load_quantized_layers(f, &map, &layers, &blocks_only, packed_qmatmuls, group_q4, &mut cpu_tensors)?;
                    // A format that packs the word table too (MLX) leaves a tied
                    // output layer without a weight of its own: it is the table.
                    let has_head = plain.iter().any(|n| n == TIED_HEAD) || packed_qmatmuls.contains_key(TIED_HEAD) || group_q4.contains_key(TIED_HEAD);
                    if meta.tie_word_embeddings && !will_use_aten_ir && !has_head {
                        if let Some(table) = packed_qmatmuls.get(WORD_TABLE).cloned() {
                            packed_qmatmuls.insert(TIED_HEAD.to_string(), table);
                        }
                    }
                }
                if !will_use_aten_ir && !self.explicit_dequantize {
                    packed_bytes += self.keep_tables_in_file(&map, &meta, &mut plain, packed_qmatmuls)?;
                }

                // Weight-driven zero-centered RMSNorm detection (model-agnostic: works
                // for Gemma 2/3, Qwen 3.5, and any future HF architecture that stores
                // `weight - 1` without checking model family names).
                // Standard 1-centered RMSNorm weights (even small ones like Qwen2-1.5B
                // with mean ~0.35) are strictly non-negative, whereas zero-centered
                // `(w - 1)` weights have mean < 0.5 AND negative entries (< -0.05) in
                // layer 0 or final norm. Excludes `linear_attn.norm` (always 1-centered).
                self.use_neox_rope = self.arch.is_none_or(|a| a.hf_rope != RopeOrder::Interleaved);
                // Norm convention from the checkpoint's DECLARED model type, using
                // a list generated from HF transformers' own modeling code
                // (scripts/gen_norm_conventions.py): those RMSNorms compute
                // `x * (1 + w)`, i.e. store zero-centered weights. Weight
                // statistics cannot decide this (Qwen2-0.5B's plain `x * w` norms
                // have layer-0 mean 0.03 and negative entries, which a stats
                // heuristic misread as zero-centered).
                let declared_types: Vec<String> = config_value.as_ref().map(|cv| {
                    [cv.get("model_type"), cv.get("text_config").and_then(|t| t.get("model_type"))]
                        .into_iter()
                        .flatten()
                        .filter_map(|v| v.as_str())
                        .flat_map(|t| [t.to_string(), t.trim_end_matches("_text").to_string()])
                        .collect()
                }).unwrap_or_default();
                let zero_centered_norms = !will_use_aten_ir
                    && declared_types
                        .iter()
                        .any(|t| crate::model::norm_conventions::ONE_PLUS_WEIGHT_NORM_MODEL_TYPES.contains(&t.as_str()));
                if zero_centered_norms {
                    tracing::info!("This model type stores RMSNorm weights minus one; adding it back at load.");
                }
                self.load_plain_tensors(&map, plain, cpu_tensors, zero_centered_norms, packed_bytes, weights)?;

                meta.weight_dtype = WeightDtype::F16;
                // Defaults for safetensors path - try to read tokenizer_config.json for chat_template
                if meta.arch.is_empty() {
                    meta.arch = "unknown".to_string();
                }
                if meta.chat_template.is_none() {
                    // Try to load chat_template from tokenizer_config.json alongside model
                    let tc_path = model_dir.join("tokenizer_config.json");
                    if let Ok(tc_content) = std::fs::read_to_string(&tc_path) {
                        if let Ok(tc_json) = serde_json::from_str::<serde_json::Value>(&tc_content) {
                            if let Some(tmpl) = tc_json.get("chat_template").and_then(|v| v.as_str()) {
                                meta.chat_template = Some(tmpl.to_string());
                            }
                        }
                    }
                }
                if meta.chat_template.is_none() {
                    // Newer HF repos increasingly ship the template as its own
                    // standalone `chat_template.jinja` file instead of nesting it
                    // inside `tokenizer_config.json` (confirmed real: e.g. a real
                    // `Qwen3.5-4B` checkpoint ships exactly this file). Reading
                    // only the nested form silently lost the real template for
                    // any such repo, falling all the way back to this codebase's
                    // generic/manual chat format instead of the model's own.
                    let jinja_path = model_dir.join("chat_template.jinja");
                    if let Ok(tmpl) = std::fs::read_to_string(&jinja_path) {
                        if !tmpl.trim().is_empty() {
                            tracing::info!("Loaded standalone chat_template.jinja ({} bytes)", tmpl.len());
                            meta.chat_template = Some(tmpl);
                        }
                    }
                }
                meta
        };
        Ok(meta)
    }

    /// Whether the native graph computes what this checkpoint's own code does:
    /// a known architecture whose tensors are all there and all used. Sets the
    /// parts of that math the metadata has no field for.
    fn check_native(
        &mut self,
        config: Option<&serde_json::Value>,
        meta: &mut ModelMeta,
        map: &SafetensorsMap,
        format: Option<&Format>,
    ) -> Result<()> {
        let config = config.ok_or_else(|| anyhow!("no config.json"))?;
        let arch = Arch::of_config(config)?;
        crate::model::arch::check_settings(config)?;
        let (layers, plain) = match format {
            Some(f) => f.split(map),
            None => (Vec::new(), map.names().cloned().collect()),
        };
        let names: Vec<String> = layers.iter().map(|b| format!("{b}.weight")).chain(plain).collect();
        scan_tensors(&names)?.check_complete(meta)?;

        let text = config.get("text_config").unwrap_or(config);
        let get = |key: &str| text.get(key).or_else(|| config.get(key)).filter(|v| !v.is_null());
        self.arch = Some(arch);
        self.attn_softcap = get("attn_logit_softcapping").and_then(|v| v.as_f64()).map(|v| v as f32);
        let rope = |params: Option<&serde_json::Value>| match params {
            Some(p) => RopeScaling::from_config(p, text, meta.max_seq_len),
            None => Ok(None),
        };
        let params = get("rope_scaling").or_else(|| get("rope_parameters"));
        let (full, sliding) = match params.map(|p| (p.get("full_attention"), p.get("sliding_attention"))) {
            Some((None, None)) | None => {
                let all = rope(params)?;
                let sliding = if arch.sliding_unscaled { None } else { all.clone() };
                (all, sliding)
            }
            Some((full, sliding)) => (rope(full)?, rope(sliding)?),
        };
        self.set_rope_scaling(meta, full.as_ref(), sliding.as_ref())
    }

    /// Loads the layers of a pre-quantized checkpoint a few at a time: decoded
    /// on several threads, uploaded in layer order, then dropped, so host
    /// memory holds one batch and never the whole model. Layers that end up
    /// dense go to `dense`. Returns the bytes placed on the device.
    fn load_quantized_layers(
        &self,
        format: &Format,
        map: &SafetensorsMap,
        layers: &[String],
        blocks_only: &HashSet<String>,
        packed: &mut HashMap<String, QMatMul>,
        group_q4: &mut HashMap<String, GroupQ4>,
        dense: &mut HashMap<String, Tensor>,
    ) -> Result<u64> {
        enum Host {
            Codes(PackedCodes),
            Blocks(QTensor),
            Dense(Tensor),
        }
        // Dense weights, media encoders, the KV cache and activations need the
        // other 35%.
        let budget = self.gpu_cache_budget / 100 * 65;
        let on_device = !self.device.is_cpu();
        let blocks = format.blocks();
        let own_codes = !self.explicit_dequantize && self.tp_plan.is_none() && llm_kernel::group_q4::has_kernel(&self.device);
        let decode = |base: &str, own_codes: bool| -> Result<Host> {
            // Codes are in the weight's own order, so they expand faster than
            // most formats' tensors do.
            let codes = format.codes(map, base)?;
            let codes = match codes {
                Some(c) if own_codes && c.fits(&self.device) => return Ok(Host::Codes(PackedCodes::new(&c)?)),
                c => c,
            };
            if !self.explicit_dequantize && self.tp_plan.is_none() {
                if let Some(q) = format.quantize(map, base, codes.as_ref(), blocks)? {
                    return Ok(Host::Blocks(q));
                }
            }
            let w = match codes {
                Some(c) => c.dequantize()?,
                None => format.dense(map, base)?,
            };
            if !self.explicit_dequantize {
                let shard = match &self.tp_plan {
                    Some(p) => p.shard_dense(&format!("{base}.weight"), &w)?,
                    None => None,
                };
                if let Some(q) = llm_kernel::linear::quantize_dense(shard.as_ref().unwrap_or(&w), blocks)? {
                    return Ok(Host::Blocks(q));
                }
            }
            Ok(Host::Dense(w.to_dtype(self.compute_dtype)?))
        };

        let (mut used, mut kept, mut in_blocks) = (0u64, 0, 0);
        // Layers whose own codes do not fit any more, for a second pass.
        let mut later: Vec<&String> = Vec::new();
        for (own_codes, layers) in [(own_codes, layers.iter().collect::<Vec<_>>()), (false, Vec::new())] {
            let layers = if layers.is_empty() { std::mem::take(&mut later) } else { layers };
            map_in_order(
                layers.len(),
                2 * load_threads(),
                |i| {
                    let own_codes = own_codes && !blocks_only.contains(&format!("{}.weight", layers[i]));
                    decode(layers[i], own_codes).with_context(|| format!("layer {}", layers[i]))
                },
                |i, host| {
                    let base = layers[i];
                    let name = format!("{base}.weight");
                    match host {
                        Host::Codes(c) if used + c.size_in_bytes() as u64 > budget => later.push(base),
                        Host::Codes(c) => {
                            used += c.size_in_bytes() as u64;
                            kept += 1;
                            group_q4.insert(name, c.upload(&self.device)?);
                        }
                        Host::Blocks(q) if on_device && used + q.storage_size_in_bytes() as u64 > budget => {
                            // The dense path shards it with the other host tensors.
                            dense.insert(name, format.dense(map, base)?.to_dtype(self.compute_dtype)?);
                        }
                        Host::Blocks(q) => {
                            if on_device {
                                used += q.storage_size_in_bytes() as u64;
                            }
                            let q = llm_kernel::linear::to_device(q, &self.device)?;
                            in_blocks += 1;
                            packed.insert(name, QMatMul::from_qtensor(q)?);
                        }
                        Host::Dense(t) => {
                            dense.insert(name, t);
                        }
                    }
                    Ok(())
                },
            )?;
        }
        println!(
            "  [weights] {}: {kept} layers run as stored, {in_blocks} as {blocks:?}, {} dense",
            format.label(),
            layers.len() - kept - in_blocks
        );
        Ok(used)
    }

    /// Leaves word tables in the mapped file, where a lookup reads single
    /// rows, and takes them out of `plain`. A table that also is the output
    /// layer is multiplied as a whole: beside quantized layers it gets 8-bit
    /// blocks for that, in a dense model it stays with the other weights.
    /// Returns the bytes placed on the device.
    fn keep_tables_in_file(
        &mut self,
        map: &std::sync::Arc<SafetensorsMap>,
        meta: &ModelMeta,
        plain: &mut Vec<String>,
        packed: &mut HashMap<String, QMatMul>,
    ) -> Result<u64> {
        let tied = !plain.iter().any(|n| n == TIED_HEAD) && !packed.contains_key(TIED_HEAD) && !self.group_q4.contains_key(TIED_HEAD);
        let (mut used, mut rest) = (0, Vec::with_capacity(plain.len()));
        for name in std::mem::take(plain) {
            let sharded = self.tp_plan.as_ref().is_some_and(|p| p.spec(&name).is_some());
            if sharded || self.use_vram_embeddings || !placement::is_lookup_table(&name) {
                rest.push(name);
                continue;
            }
            let Some(table) = HostTable::from_safetensors(map, &name)? else {
                rest.push(name);
                continue;
            };
            if tied && name == WORD_TABLE {
                let blocks = if packed.is_empty() || !meta.tie_word_embeddings {
                    None
                } else {
                    table.quantize(candle_core::quantized::GgmlDType::Q8_0)?
                };
                let Some(q) = blocks else {
                    rest.push(name);
                    continue;
                };
                let q = llm_kernel::linear::to_device(q, &self.device)?;
                used += q.storage_size_in_bytes() as u64;
                packed.insert(TIED_HEAD.to_string(), QMatMul::from_qtensor(q)?);
            }
            self.host_tables.insert(name, table);
        }
        *plain = rest;
        Ok(used)
    }

    /// Places the dense tensors under the budget that is left (see
    /// `placement.rs`), decided from their shapes before any is read.
    fn load_plain_tensors(
        &self,
        map: &SafetensorsMap,
        names: Vec<String>,
        decoded: HashMap<String, Tensor>,
        zero_centered_norms: bool,
        used: u64,
        weights: &mut HashMap<String, Tensor>,
    ) -> Result<()> {
        let all: Vec<String> = names.into_iter().filter(|n| !decoded.contains_key(n)).chain(decoded.keys().cloned()).collect();
        let mut candidates = Vec::with_capacity(all.len());
        for name in &all {
            let shape = decoded.get(name).map(|t| t.dims()).or_else(|| map.shape(name)).unwrap_or(&[]);
            let elems = match &self.tp_plan {
                Some(p) => p.shard_elems(name, shape)?,
                None => shape.iter().product(),
            };
            candidates.push(placement::Candidate {
                rank: placement::hf_rank(name, shape.len()),
                name: name.clone(),
                bytes: (elems * self.compute_dtype.size_in_bytes()) as u64,
            });
        }
        let plan = placement::plan(candidates, self.gpu_cache_budget.saturating_sub(used));
        let finish = |name: &str, t: Tensor| -> Result<Tensor> {
            let mut t = t.to_dtype(self.compute_dtype)?;
            if zero_centered_norms
                && name.contains("norm")
                && !name.contains("linear_attn.norm")
                && name.ends_with(".weight")
                && t.rank() == 1
            {
                t = t.affine(1.0, 1.0)?;
            }
            match &self.tp_plan {
                Some(p) => Ok(p.shard_dense(name, &t)?.unwrap_or(t)),
                None => Ok(t),
            }
        };
        let decoded = Mutex::new(decoded);
        map_in_order(
            all.len(),
            2 * load_threads(),
            |i| {
                let given = decoded.lock().remove(&all[i]);
                finish(&all[i], given.map_or_else(|| map.tensor(&all[i]), Ok)?)
            },
            |i, t| {
                let name = &all[i];
                if !plan.on_device.contains(name) {
                    weights.insert(name.clone(), t);
                    return Ok(());
                }
                match t.to_device(&self.device) {
                    Ok(d) => {
                        let bytes = (t.elem_count() * t.dtype().size_in_bytes()) as u64;
                        weights.insert(name.clone(), d);
                        self.gpu_cache_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                    }
                    Err(e) => {
                        // Not silent: a failed upload (usually VRAM exhaustion)
                        // leaves this tensor host-resident, correct but slow.
                        tracing::warn!("weight {name}: GPU upload failed ({e}); keeping it in host RAM (slow path)");
                        weights.insert(name.clone(), t);
                    }
                }
                Ok(())
            },
        )
    }
}
