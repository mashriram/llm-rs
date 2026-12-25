//! Reading a Hugging Face model directory: `config.json` -> `ModelMeta`,
//! safetensors (dense, AWQ/GPTQ/bnb/MLX/FP8/microscaling) -> weight maps.

use super::super::*;
use super::{placement, LoadedTensors};

impl CandleBackend {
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
                let mut meta = parse_config(&config_path)
                    .context("Failed to parse config.json in CandleBackend")?;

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
                        &["<|im_end|>", "<end_of_turn>", "<turn|>", "<|endoftext|>", "</s>"],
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

                let mut sf_files = Vec::new();
                if path.is_file() {
                    sf_files.push(path.to_path_buf());
                } else if let Ok(entries) = std::fs::read_dir(path) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
                            // Skip auxiliary Multi-Token Prediction (MTP) draft-head shards
                            // (e.g. Qwen 3.5's `model_mtp.safetensors`) which are not part of
                            // the main decoder graph.
                            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                            if fname.contains("_mtp.") || fname.starts_with("mtp.") {
                                continue;
                            }
                            // Graph-IR sidecars (`graph.ir.constants.safetensors`,
                            // `vision.ir.safetensors`, ...) are loaded by the IR
                            // loader / media encoders, not as checkpoint weights.
                            if fname.contains(".ir.") {
                                continue;
                            }
                            sf_files.push(p);
                        }
                    }
                }
                if sf_files.is_empty() {
                    return Err(anyhow!("No safetensors files found in {:?}", path));
                }

                // Detect AWQ/GPTQ pre-quantization from config.json (bitsandbytes
                // is rejected earlier in `parse_config`; awq/gptq are allowed
                // through to be dequantized here). Read directly rather than
                // threading a new field through `ModelMeta` (which has ~9
                // construction sites across the codebase) to keep this change's
                // blast radius small.
                let config_value: Option<serde_json::Value> = std::fs::read_to_string(&config_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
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

                // Load all SafeTensors tensors to CPU memory first, at their
                // native dtype (NOT cast to compute_dtype yet: AWQ/GPTQ pack
                // weights as I32, and a raw numeric cast of packed integer bit
                // patterns to F16/F32 would silently produce meaningless values
                // instead of a dequantization - exactly the kind of silent
                // wrong-output failure this project's rules forbid).
                let ct_quant: Option<crate::loader::compressed_tensors::CompressedTensorsFormat> =
                    if packed_quant.is_none() && mlx_quant.is_none() {
                        match &config_value {
                            Some(v) => crate::loader::compressed_tensors::detect_compressed_tensors(v)?,
                            None => None,
                        }
                    } else {
                        None
                    };

                let bnb_quant: Option<crate::loader::bnb::BnbConfig> =
                    if packed_quant.is_none() && mlx_quant.is_none() && ct_quant.is_none() {
                        config_value.as_ref().and_then(crate::loader::bnb::detect_bnb_4bit)
                    } else {
                        None
                    };

                let ms_quant: Option<crate::loader::microscaling::MicroscalingFormat> =
                    if packed_quant.is_none() && mlx_quant.is_none() && ct_quant.is_none() && bnb_quant.is_none() {
                        config_value.as_ref().and_then(crate::loader::microscaling::detect_microscaling_quant)
                    } else {
                        None
                    };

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
                        let hd = tc.get("global_head_dim").or_else(|| tc.get("head_dim"))
                            .and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(meta.head_dim);
                        let factor = full.and_then(|f| f.get("partial_rotary_factor")).and_then(|v| v.as_f64()).unwrap_or(1.0);
                        let angles = ((factor * hd as f64) as usize) / 2;
                        let divisors: Vec<f32> = (0..hd / 2).map(|i| if i < angles { 1.0 } else { 1e30 }).collect();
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

                let mut raw_tensors: HashMap<String, Tensor> = HashMap::new();
                for sf_file in sf_files {
                    let loaded = if ct_quant.is_some() || ms_quant.is_some() {
                        crate::loader::compressed_tensors::load_safetensors_supporting_fp8(&sf_file)?
                    } else {
                        // Text model only: multimodal towers are loaded by their
                        // own encoders, so never materialize them here.
                        crate::loader::safetensors::load_filtered(&sf_file, &Device::Cpu, |n| {
                            !crate::loader::safetensors::is_media_tower_tensor(n)
                        })?
                    };
                    for (name, tensor) in loaded {
                        raw_tensors.insert(name, tensor);
                    }
                }

                let will_use_aten_ir = model_dir.join("graph.ir.json").exists()
                    || matches!(
                        std::env::var("LLM_USE_ATEN_IR").as_deref(),
                        Ok("1") | Ok("true") | Ok("yes")
                    );

                if !will_use_aten_ir && raw_tensors.keys().any(|k| k.starts_with("model.language_model.")) {
                    let renamed: Vec<(String, String)> = raw_tensors.keys()
                        .filter(|k| k.starts_with("model.language_model."))
                        .map(|k| (k.clone(), format!("model.{}", k.strip_prefix("model.language_model.").unwrap())))
                        .collect();
                    for (old_name, new_name) in renamed {
                        if let Some(t) = raw_tensors.remove(&old_name) {
                            raw_tensors.insert(new_name, t);
                        }
                    }
                }

                // Some real multimodal-wrapped checkpoints (confirmed against
                // `mlx-community/gemma-4-e2b-it-4bit`'s own safetensors header)
                // nest the ENTIRE text decoder under a `language_model.` prefix
                // (`language_model.model.embed_tokens.weight`,
                // `language_model.model.layers.0...`, `language_model.lm_head.
                // weight`) alongside sibling `vision_tower.*`/`audio_tower.*`
                // trees for the multimodal encoders - a different convention
                // from the flat `model.layers.N...` layout the rest of this
                // loading path (and `scan_tensors`/`build_graph`) expect. Without
                // stripping it, every LLM tensor lookup fails with "Weight
                // 'model.embed_tokens.weight' not found" even though the data is
              // right there under a different name. `vision_tower.`/
                // `audio_tower.` tensors are untouched here - `VisionEncoder`/
                // `AudioEncoder` already load and filter them independently by
                // their own prefix conventions (confirmed working against this
                // same checkpoint).
                if !will_use_aten_ir && raw_tensors.keys().any(|k| k.starts_with("language_model.")) {
                    let renamed: Vec<(String, String)> = raw_tensors.keys()
                        .filter(|k| k.starts_with("language_model."))
                        .map(|k| (k.clone(), k.strip_prefix("language_model.").unwrap().to_string()))
                        .collect();
                    for (old_name, new_name) in renamed {
                        if let Some(t) = raw_tensors.remove(&old_name) {
                            raw_tensors.insert(new_name, t);
                        }
                    }
                }

                // Tensor parallel: decide this rank's weight split from the
                // checkpoint's tensor roles before anything is placed.
                self.tp_plan = self.make_tp_plan(raw_tensors.keys().cloned().collect(), meta.n_heads, meta.n_kv_heads)?;

                let mut cpu_tensors = HashMap::new();
                let mut packed_qmatmul_bytes = 0u64;
                // Reserve 35% of gpu_cache_budget for non-quantized weights (e.g.
                // linear_attn, tied lm_head), multimodal encoders, KV cache, and
                // forward-pass activations so hybrid GPU+CPU offload never OOMs.
                let gpu_budget = (self.gpu_cache_budget * 65) / 100;
                // Helper: pack a single dequantized linear layer straight into compact
                // `QMatMul` (`Q4_0` for 4-bit formats, `Q8_0` for FP8/8-bit), placing it
                // on `self.device` while within `gpu_budget` and spilling cleanly to CPU
                // `QMatMul` once VRAM budget is reached so loading NEVER OOMs.
                let pack_or_dense = |key: String,
                                     deq: Tensor,
                                     ggml_dtype: candle_core::quantized::GgmlDType,
                                     packed_qmatmuls: &mut HashMap<String, candle_core::quantized::QMatMul>,
                                     packed_bytes: &mut u64,
                                     cpu_tensors: &mut HashMap<String, Tensor>,
                                     dev: &Device,
                                     compute_dtype: DType|
                 -> Result<()> {
                    if !self.explicit_dequantize {
                        // Packed here, so shard here; the dense fallback below
                        // is sharded with the other host tensors.
                        let deq_full = deq.clone();
                        let deq = match self.tp_plan.as_ref() {
                            Some(p) => p.shard_dense(&key, &deq)?.unwrap_or(deq),
                            None => deq,
                        };
                        let est = match ggml_dtype {
                            candle_core::quantized::GgmlDType::Q4_0 => (deq.elem_count() as u64 * 18) / 32,
                            candle_core::quantized::GgmlDType::Q8_0 => (deq.elem_count() as u64 * 34) / 32,
                            _ => deq.elem_count() as u64,
                        };
                        if dev.is_cpu() || (*packed_bytes + est <= gpu_budget) {
                            if let Some((qm, actual_bytes)) = crate::backends::linear::pack_dense_to_qmatmul(&deq, ggml_dtype, dev)? {
                                if !dev.is_cpu() {
                                    *packed_bytes += actual_bytes;
                                }
                                packed_qmatmuls.insert(key, qm);
                                return Ok(());
                            }
                        }
                        cpu_tensors.insert(key, deq_full.to_dtype(compute_dtype)?);
                        return Ok(());
                    }
                    cpu_tensors.insert(key, deq.to_dtype(compute_dtype)?);
                    Ok(())
                };

                // Keeps a 4-bit layer's own codes and scales where a kernel
                // takes them. Everything else is repacked by `pack_or_dense`.
                let group_kernel = !self.explicit_dequantize
                    && self.tp_plan.is_none()
                    && llm_kernel::group_q4::has_kernel(&self.device);
                let mut keep_codes = |base: &str, w: llm_kernel::group_q4::GroupCodes, bytes: &mut u64| -> Result<bool> {
                    if !w.fits(&self.device) || *bytes + w.packed_bytes() as u64 > gpu_budget {
                        return Ok(false);
                    }
                    *bytes += w.packed_bytes() as u64;
                    group_q4.insert(format!("{base}.weight"), llm_kernel::group_q4::GroupQ4::pack(&w, &self.device)?);
                    Ok(true)
                };

                if let Some((method, group_size)) = packed_quant {
                    let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                    for name in raw_tensors.keys() {
                        let comp = if method == "awq" {
                            crate::loader::awq::awq_component(name)
                        } else {
                            crate::loader::gptq::gptq_component(name)
                        };
                        if let Some((base, _)) = comp {
                            bases.insert(base.to_string());
                        }
                    }
                    for base in &bases {
                        let qweight = raw_tensors.get(&format!("{base}.qweight"))
                            .ok_or_else(|| anyhow!("{method}: missing {base}.qweight"))?;
                        let qzeros = raw_tensors.get(&format!("{base}.qzeros"))
                            .ok_or_else(|| anyhow!("{method}: missing {base}.qzeros"))?;
                        let scales = raw_tensors.get(&format!("{base}.scales"))
                            .ok_or_else(|| anyhow!("{method}: missing {base}.scales"))?;
                        let g_idx = raw_tensors.get(&format!("{base}.g_idx"));
                        if group_kernel {
                            let codes = if method == "awq" {
                                Some(crate::loader::awq::awq_group_codes(qweight, qzeros, scales, group_size)?)
                            } else {
                                crate::loader::gptq::gptq_group_codes(qweight, qzeros, scales, g_idx, group_size)?
                            };
                            if let Some(c) = codes {
                                if keep_codes(base, c, &mut packed_qmatmul_bytes)? {
                                    continue;
                                }
                            }
                        }
                        let dequantized = if method == "awq" {
                            crate::loader::awq::dequantize_awq_linear(qweight, qzeros, scales, group_size, &Device::Cpu)?
                        } else {
                            crate::loader::gptq::dequantize_gptq_linear(qweight, qzeros, scales, g_idx, group_size, &Device::Cpu)?
                        };
                        pack_or_dense(
                            format!("{base}.weight"),
                            dequantized,
                            candle_core::quantized::GgmlDType::Q4_0,
                            packed_qmatmuls,
                            &mut packed_qmatmul_bytes,
                            &mut cpu_tensors,
                            &self.device,
                            self.compute_dtype,
                        )?;
                    }
                    for (name, tensor) in raw_tensors {
                        let comp = if method == "awq" {
                            crate::loader::awq::awq_component(&name)
                        } else {
                            crate::loader::gptq::gptq_component(&name)
                        };
                        if comp.is_none() {
                            cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                        }
                    }
                    tracing::info!(
                        "Loaded {} {method} linear layer(s) into compact Q4_0 QMatMul on {:?}.",
                        bases.len(), self.device
                    );
                } else if let Some(mlx_cfg) = mlx_quant {
                    let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                    for name in raw_tensors.keys() {
                        if let Some((base, "weight")) = crate::loader::mlx::mlx_component(name) {
                            let is_packed = raw_tensors.get(name).map(|t| t.dtype() == DType::U32).unwrap_or(false);
                            let has_scales = raw_tensors.contains_key(&format!("{base}.scales"));
                            let has_biases = raw_tensors.contains_key(&format!("{base}.biases"));
                            if is_packed && has_scales && has_biases {
                                bases.insert(base.to_string());
                            }
                        }
                    }
                    let target_ggml = if mlx_cfg.bits >= 8 {
                        candle_core::quantized::GgmlDType::Q8_0
                    } else {
                        candle_core::quantized::GgmlDType::Q4_0
                    };
                    for base in &bases {
                        let weight = raw_tensors.get(&format!("{base}.weight"))
                            .ok_or_else(|| anyhow!("mlx: missing {base}.weight"))?;
                        let scales = raw_tensors.get(&format!("{base}.scales"))
                            .ok_or_else(|| anyhow!("mlx: missing {base}.scales"))?;
                        let biases = raw_tensors.get(&format!("{base}.biases"))
                            .ok_or_else(|| anyhow!("mlx: missing {base}.biases"))?;
                        if group_kernel && mlx_cfg.bits == 4 {
                            let codes = crate::loader::mlx::mlx_group_codes(weight, scales, biases, mlx_cfg.group_size)?;
                            if keep_codes(base, codes, &mut packed_qmatmul_bytes)? {
                                continue;
                            }
                        }
                        let dequantized = crate::loader::mlx::dequantize_mlx_linear(
                            weight, scales, biases, mlx_cfg.group_size, mlx_cfg.bits, &Device::Cpu,
                        )?;
                        pack_or_dense(
                            format!("{base}.weight"),
                            dequantized,
                            target_ggml,
                            packed_qmatmuls,
                            &mut packed_qmatmul_bytes,
                            &mut cpu_tensors,
                            &self.device,
                            self.compute_dtype,
                        )?;
                    }
                    for (name, tensor) in raw_tensors {
                        let belongs_to_dequantized_base = crate::loader::mlx::mlx_component(&name)
                            .map(|(base, _kind)| bases.contains(base))
                            .unwrap_or(false);
                        if !belongs_to_dequantized_base {
                            cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                        }
                    }
                    tracing::info!(
                        "Loaded {} MLX {}-bit linear layer(s) (group_size={}) into compact {:?} QMatMul on {:?}.",
                        bases.len(), mlx_cfg.bits, mlx_cfg.group_size, target_ggml, self.device
                    );
                } else if let Some(ct_fmt) = ct_quant {
                    use crate::loader::compressed_tensors::{
                        CompressedTensorsFormat, dequantize_fp8_linear, dequantize_pack_quantized_linear,
                        pack_quantized_group_codes,
                    };
                    match ct_fmt {
                        CompressedTensorsFormat::Fp8 => {
                            let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                            for name in raw_tensors.keys() {
                                if let Some(base) = name.strip_suffix(".weight_scale") {
                                    if raw_tensors.contains_key(&format!("{base}.weight")) {
                                        bases.insert(base.to_string());
                                    }
                                }
                            }
                            for base in &bases {
                                let w = raw_tensors.get(&format!("{base}.weight"))
                                    .ok_or_else(|| anyhow!("compressed-tensors fp8: missing {base}.weight"))?;
                                let s = raw_tensors.get(&format!("{base}.weight_scale"))
                                    .ok_or_else(|| anyhow!("compressed-tensors fp8: missing {base}.weight_scale"))?;
                                let deq = dequantize_fp8_linear(w, s, &Device::Cpu)?;
                                pack_or_dense(
                                    format!("{base}.weight"),
                                    deq,
                                    candle_core::quantized::GgmlDType::Q8_0,
                                    packed_qmatmuls,
                                    &mut packed_qmatmul_bytes,
                                    &mut cpu_tensors,
                                    &self.device,
                                    self.compute_dtype,
                                )?;
                            }
                            for (name, tensor) in raw_tensors {
                                let handled = name.strip_suffix(".weight").map(|b| bases.contains(b)).unwrap_or(false)
                                    || name.strip_suffix(".weight_scale").map(|b| bases.contains(b)).unwrap_or(false)
                                    || name.starts_with("model.visual.")
                                    || name.starts_with("mtp.");
                                if !handled {
                                    cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                                }
                            }
                            tracing::info!(
                                "Loaded {} compressed-tensors FP8 linear layer(s) into compact Q8_0 QMatMul on {:?}.",
                                bases.len(), self.device
                            );
                        }
                        CompressedTensorsFormat::PackQuantized { bits, group_size, symmetric } => {
                            let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                            for name in raw_tensors.keys() {
                                if let Some(base) = name.strip_suffix(".weight_packed") {
                                    if raw_tensors.contains_key(&format!("{base}.weight_scale")) {
                                        bases.insert(base.to_string());
                                    }
                                }
                            }
                            let target_ggml = if bits >= 8 {
                                candle_core::quantized::GgmlDType::Q8_0
                            } else {
                                candle_core::quantized::GgmlDType::Q4_0
                            };
                            for base in &bases {
                                let wp = raw_tensors.get(&format!("{base}.weight_packed"))
                                    .ok_or_else(|| anyhow!("compressed-tensors w4a16: missing {base}.weight_packed"))?;
                                let ws = raw_tensors.get(&format!("{base}.weight_scale"))
                                    .ok_or_else(|| anyhow!("compressed-tensors w4a16: missing {base}.weight_scale"))?;
                                let wzp = raw_tensors.get(&format!("{base}.weight_zero_point"));
                                let wsh = raw_tensors.get(&format!("{base}.weight_shape"));
                                if group_kernel && bits == 4 {
                                    let codes = pack_quantized_group_codes(wp, ws, wzp, wsh, group_size, symmetric)?;
                                    if let Some(c) = codes {
                                        if keep_codes(base, c, &mut packed_qmatmul_bytes)? {
                                            continue;
                                        }
                                    }
                                }
                                let deq = dequantize_pack_quantized_linear(
                                    wp, ws, wzp, wsh, bits, group_size, symmetric, &Device::Cpu,
                                )?;
                                pack_or_dense(
                                    format!("{base}.weight"),
                                    deq,
                                    target_ggml,
                                    packed_qmatmuls,
                                    &mut packed_qmatmul_bytes,
                                    &mut cpu_tensors,
                                    &self.device,
                                    self.compute_dtype,
                                )?;
                            }
                            for (name, tensor) in raw_tensors {
                                let handled = name.strip_suffix(".weight_packed").map(|b| bases.contains(b)).unwrap_or(false)
                                    || name.strip_suffix(".weight_scale").map(|b| bases.contains(b)).unwrap_or(false)
                                    || name.strip_suffix(".weight_zero_point").map(|b| bases.contains(b)).unwrap_or(false)
                                    || name.strip_suffix(".weight_shape").map(|b| bases.contains(b)).unwrap_or(false)
                                    || name.starts_with("model.visual.")
                                    || name.starts_with("mtp.");
                                if !handled {
                                    cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                                }
                            }
                            tracing::info!(
                                "Loaded {} compressed-tensors W{}A16 (group_size={}) linear layer(s) into compact {:?} QMatMul on {:?}.",
                                bases.len(), bits, group_size, target_ggml, self.device
                            );
                        }
                    }
                } else if let Some(bnb_cfg) = bnb_quant {
                    let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                    for name in raw_tensors.keys() {
                        if let Some(base) = name.strip_suffix(".weight.absmax") {
                            if raw_tensors.contains_key(&format!("{base}.weight")) {
                                bases.insert(base.to_string());
                            }
                        }
                    }
                    for base in &bases {
                        let w_u8 = raw_tensors.get(&format!("{base}.weight"))
                            .ok_or_else(|| anyhow!("bnb: missing {base}.weight"))?;
                        let absmax = raw_tensors.get(&format!("{base}.weight.absmax"))
                            .ok_or_else(|| anyhow!("bnb: missing {base}.weight.absmax"))?;
                        let qmap = raw_tensors.get(&format!("{base}.weight.quant_map"));
                        let qs = raw_tensors.get(&format!("{base}.weight.quant_state.bitsandbytes__nf4"))
                            .or_else(|| raw_tensors.get(&format!("{base}.weight.quant_state.bitsandbytes__fp4")));
                        let n_abs = raw_tensors.get(&format!("{base}.weight.nested_absmax"));
                        let n_map = raw_tensors.get(&format!("{base}.weight.nested_quant_map"));
                        let deq = crate::loader::bnb::dequantize_bnb_4bit_linear(
                            w_u8, absmax, qmap, qs, n_abs, n_map, bnb_cfg.is_nf4, bnb_cfg.default_blocksize, &Device::Cpu,
                        )?;
                        pack_or_dense(
                            format!("{base}.weight"),
                            deq,
                            candle_core::quantized::GgmlDType::Q4_0,
                            packed_qmatmuls,
                            &mut packed_qmatmul_bytes,
                            &mut cpu_tensors,
                            &self.device,
                            self.compute_dtype,
                        )?;
                    }
                    for (name, tensor) in raw_tensors {
                        let is_bnb_meta = bases.iter().any(|b| {
                            name == format!("{b}.weight") || name.starts_with(&format!("{b}.weight."))
                        });
                        if !is_bnb_meta {
                            cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                        }
                    }
                    tracing::info!(
                        "Loaded {} bitsandbytes 4-bit linear layer(s) into compact Q4_0 QMatMul on {:?}.",
                        bases.len(), self.device
                    );
                } else if let Some(ms_fmt) = ms_quant {
                    use crate::loader::microscaling::{
                        MicroscalingFormat, dequantize_nvfp4_linear, dequantize_mxfp4_linear,
                        dequantize_mxfp8_linear, dequantize_ternary_linear,
                    };
                    let target_ggml = match ms_fmt {
                        MicroscalingFormat::MxFp8 { .. } => candle_core::quantized::GgmlDType::Q8_0,
                        _ => candle_core::quantized::GgmlDType::Q4_0,
                    };
                    let mut bases: std::collections::HashSet<String> = std::collections::HashSet::new();
                    for name in raw_tensors.keys() {
                        if let Some(base) = name.strip_suffix(".weight_scale") {
                            if raw_tensors.contains_key(&format!("{base}.weight")) {
                                bases.insert(base.to_string());
                            }
                        } else if matches!(ms_fmt, MicroscalingFormat::Ternary) {
                            if let Some(base) = name.strip_suffix(".weight") {
                                if raw_tensors.get(name).map(|t| t.dtype() == DType::U8 && t.rank() == 2).unwrap_or(false) {
                                    bases.insert(base.to_string());
                                }
                            }
                        }
                    }
                    for base in &bases {
                        let w = raw_tensors.get(&format!("{base}.weight"))
                            .ok_or_else(|| anyhow!("microscaling: missing {base}.weight"))?;
                        let ws = raw_tensors.get(&format!("{base}.weight_scale"));
                        let ws2 = raw_tensors.get(&format!("{base}.weight_scale_2"));
                        let deq = match ms_fmt {
                            MicroscalingFormat::NvFp4 { block_size } => {
                                let s = ws.ok_or_else(|| anyhow!("nvfp4: missing {base}.weight_scale"))?;
                                dequantize_nvfp4_linear(w, s, ws2, block_size, &Device::Cpu)?
                            }
                            MicroscalingFormat::MxFp4 { block_size } => {
                                let s = ws.ok_or_else(|| anyhow!("mxfp4: missing {base}.weight_scale"))?;
                                dequantize_mxfp4_linear(w, s, block_size, &Device::Cpu)?
                            }
                            MicroscalingFormat::MxFp8 { block_size } => {
                                let s = ws.ok_or_else(|| anyhow!("mxfp8: missing {base}.weight_scale"))?;
                                dequantize_mxfp8_linear(w, s, block_size, &Device::Cpu)?
                            }
                            MicroscalingFormat::Ternary => {
                                dequantize_ternary_linear(w, ws, &Device::Cpu)?
                            }
                        };
                        pack_or_dense(
                            format!("{base}.weight"),
                            deq,
                            target_ggml,
                            packed_qmatmuls,
                            &mut packed_qmatmul_bytes,
                            &mut cpu_tensors,
                            &self.device,
                            self.compute_dtype,
                        )?;
                    }
                    for (name, tensor) in raw_tensors {
                        let handled = name.strip_suffix(".weight").map(|b| bases.contains(b)).unwrap_or(false)
                            || name.strip_suffix(".weight_scale").map(|b| bases.contains(b)).unwrap_or(false)
                            || name.strip_suffix(".weight_scale_2").map(|b| bases.contains(b)).unwrap_or(false);
                        if !handled {
                            cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                        }
                    }
                    tracing::info!(
                        "Loaded {} {:?} linear layer(s) into compact {:?} QMatMul on {:?}.",
                        bases.len(), ms_fmt, target_ggml, self.device
                    );
                } else {
                    for (name, tensor) in raw_tensors {
                        cpu_tensors.insert(name, tensor.to_dtype(self.compute_dtype)?);
                    }
                }

                // Weight-driven zero-centered RMSNorm detection (model-agnostic: works
                // for Gemma 2/3, Qwen 3.5, and any future HF architecture that stores
                // `weight - 1` without checking model family names).
                // Standard 1-centered RMSNorm weights (even small ones like Qwen2-1.5B
                // with mean ~0.35) are strictly non-negative, whereas zero-centered
                // `(w - 1)` weights have mean < 0.5 AND negative entries (< -0.05) in
                // layer 0 or final norm. Excludes `linear_attn.norm` (always 1-centered).
                self.use_neox_rope = true;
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
                    tracing::info!("Detected zero-centered RMSNorm weights from layer 0 stats; baking +1.0 offset once at load time.");
                    for (name, tensor) in cpu_tensors.iter_mut() {
                        if name.contains("norm")
                            && !name.contains("linear_attn.norm")
                            && name.ends_with(".weight")
                            && tensor.rank() == 1
                        {
                            *tensor = tensor.affine(1.0, 1.0)?;
                        }
                    }
                }

                if let Some(plan) = self.tp_plan.as_ref() {
                    for (name, tensor) in cpu_tensors.iter_mut() {
                        if let Some(shard) = plan.shard_dense(name, tensor)? {
                            *tensor = shard;
                        }
                    }
                }

                // Budgeted placement (see `placement.rs`): ranked, deterministic.
                let candidates: Vec<placement::Candidate> = cpu_tensors
                    .iter()
                    .map(|(name, t)| placement::Candidate {
                        rank: placement::hf_rank(name, t.rank()),
                        name: name.clone(),
                        bytes: (t.elem_count() * t.dtype().size_in_bytes()) as u64,
                    })
                    .collect();
                let plan = placement::plan(candidates, self.gpu_cache_budget.saturating_sub(packed_qmatmul_bytes));
                for (name, t) in cpu_tensors.drain() {
                    if !plan.on_device.contains(&name) {
                        weights.insert(name, t);
                        continue;
                    }
                    let bytes = (t.elem_count() * t.dtype().size_in_bytes()) as u64;
                    match t.to_device(&self.device) {
                        Ok(gpu_t) => {
                            weights.insert(name, gpu_t);
                            self.gpu_cache_bytes.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                        }
                        Err(e) => {
                            // Not silent: a failed upload (usually VRAM exhaustion)
                            // leaves this tensor host-resident, correct but slow.
                            tracing::warn!("weight {name}: GPU upload failed ({e}); keeping it in host RAM (slow path)");
                            weights.insert(name, t);
                        }
                    }
                }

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
}
