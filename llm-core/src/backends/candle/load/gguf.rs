//! Reading a GGUF file: metadata -> `ModelMeta`, tensors -> quantized /
//! packed / dense weight maps, placed under the device memory budget.

use super::super::*;
use super::{placement, LoadedTensors};
use crate::model::arch::Window;
use crate::loader::gguf_map::{map_parallel, GgufMap, HostTable};

/// Fails on metadata that changes the math in a way the native graph does not
/// follow.
fn refuse_unknown_math(m: &crate::types::GgufMeta) -> Result<()> {
    // 1: softmax.
    if let Some(f) = meta_u32_arch(m, "expert_gating_func").filter(|&f| f > 1) {
        bail!("expert_gating_func {f} (experts are not picked by softmax) is not implemented");
    }
    if let Some(s) = meta_f32_arch(m, "expert_weights_scale").filter(|&s| s != 0.0 && s != 1.0) {
        bail!("expert_weights_scale {s} (scaled expert weights) is not implemented");
    }
    if let Some(c) = meta_f32_arch(m, "attention.clamp_kqv").filter(|&c| c > 0.0) {
        bail!("attention.clamp_kqv {c} (clamped queries, keys and values) is not implemented");
    }
    for (key, runs) in [("use_parallel_residual", false), ("attention.causal", true)] {
        if let Some(candle_core::quantized::gguf_file::Value::Bool(b)) = find_meta_key(m, key).and_then(|k| m.get(&k)) {
            if *b != runs {
                bail!("{key} = {b} is not implemented");
            }
        }
    }
    Ok(())
}

impl CandleBackend {
    /// Model metadata and tensors from the GGUF file at `path`.
    pub(super) fn read_gguf(&mut self, path: &Path, t: &mut LoadedTensors) -> Result<ModelMeta> {
        let quantized_weights = &mut t.quantized_weights;
        let meta = {
                let map = GgufMap::open(path).map_err(|e| {
                    // candle-core's GGUF header parser aborts the ENTIRE file scan
                    // (not just the offending tensor) the moment it hits a GGML
                    // tensor dtype id it doesn't recognize - confirmed via a real
                    // GGUF file (a Qwen2.5-0.5B "Q2_K" export that mixes in
                    // llama.cpp's newer IQ4_NL "importance quantization" format
                    // for most weight tensors, dtype id 20). candle-core 0.9.2
                    // has no dequantization support for ANY IQ-series type
                    // (IQ1_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/IQ3_S/IQ2_S/IQ4_XS/
                    // IQ1_M - confirmed by grepping its source), so this is a
                    // real, currently-unsupported quantization family, not a
                    // corrupt file. Give an actionable message instead of the
                    // raw parser error, which just says "unknown dtype for
                    // tensor N" with no indication of what that means or what
                    // to do about it.
                    let msg = format!("{e:#}");
                    if msg.contains("unknown dtype for tensor") {
                        anyhow!(
                            "GGUF file {:?} uses a quantization format this build doesn't support \
                             yet ({msg}). This usually means an \"IQ\"-series type (IQ4_NL, IQ2_XXS, \
                             etc. - llama.cpp's newer \"importance quantization\" formats), which the \
                             underlying candle-core tensor library has no dequantization support for \
                             at all. Classic quant types (F16/F32/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, \
                             and the K-quant family Q2_K..Q8_K) all work fine - try a different quant \
                             of the same model (Q4_K_M and Q8_0 are usually safe choices; `llm pull` \
                             warns about this before downloading when it can detect it from the \
                             filename).",
                            path
                        )
                    } else {
                        e.context("Failed to read GGUF content")
                    }
                })?;
                let model = &map.content;

                // Discover and load mmproj metadata if a matching mmproj file exists.
                // An explicit --mmproj-path always wins over auto-discovery: several
                // real GGUF publishers (e.g. unsloth) name mmproj files generically
                // (`mmproj-BF16.gguf`, no model-name prefix), which auto-discovery's
                // name-matching heuristic can't find even when the file is right next
                // to the model — confirmed via a real gemma-4-E2B-it + mmproj-BF16.gguf
                // pair silently running text-only despite --mmproj-path being passed.
                let mut mmproj_metadata = HashMap::new();
                let mmproj_path = self.custom_mmproj_path.clone().or_else(|| find_mmproj_path(path));
                if let Some(ref mp_path) = mmproj_path {
                    tracing::info!("Discovered mmproj file at {:?}; loading its metadata...", mp_path);
                    if let Ok(mp) = GgufMap::open(mp_path) {
                        mmproj_metadata = mp.content.metadata.clone();
                    }
                }

                // `general.architecture` and `tokenizer.ggml.tokens` are mandatory GGUF
                // fields for any real model file. Guessing "llama"/a fixed vocab size
                // when they're absent would silently misclassify the architecture (and
                // thus mis-route arch-specific behavior like Gemma's tied-embedding /
                // activation heuristics below) or size the lm_head against the wrong
                // vocabulary — a corrupt/non-model GGUF file must fail loudly here
                // instead of quietly loading with wrong assumptions.
                let arch = match model.metadata.get("general.architecture") {
                    Some(candle_core::quantized::gguf_file::Value::String(s)) => s.as_str(),
                    _ => bail!(
                        "GGUF file {:?} is missing required 'general.architecture' metadata; \
                         cannot determine model architecture",
                        path
                    ),
                };

                let arch_info = Arch::of_gguf(arch)?;
                self.arch = Some(arch_info);
                refuse_unknown_math(&model.metadata)?;

                let vocab_size = match model.metadata.get("tokenizer.ggml.tokens") {
                    Some(candle_core::quantized::gguf_file::Value::Array(arr)) => arr.len(),
                    _ => bail!(
                        "GGUF file {:?} is missing required 'tokenizer.ggml.tokens' metadata; \
                         cannot determine vocabulary size",
                        path
                    ),
                };

                let n_layers = meta_u32_arch(&model.metadata, "block_count")
                    .ok_or_else(|| anyhow!("Missing block_count in GGUF metadata"))? as usize;

                let hidden_dim = meta_u32_arch(&model.metadata, "embedding_length")
                    .ok_or_else(|| anyhow!("Missing embedding_length in GGUF metadata"))? as usize;

                if n_layers > crate::model::config::MAX_LAYERS || hidden_dim == 0 {
                    bail!("GGUF file declares {n_layers} layers of width {hidden_dim}: corrupt file");
                }

                let first_nonzero_u32_array = |suffix: &str| -> Option<u32> {
                    let key = find_meta_key(&model.metadata, suffix)?;
                    match model.metadata.get(&key)? {
                        candle_core::quantized::gguf_file::Value::Array(arr) => arr.iter().find_map(|v| {
                            let n = match v {
                                candle_core::quantized::gguf_file::Value::U32(x) => *x,
                                candle_core::quantized::gguf_file::Value::I32(x) if *x > 0 => *x as u32,
                                candle_core::quantized::gguf_file::Value::U64(x) => *x as u32,
                                _ => 0,
                            };
                            if n > 0 { Some(n) } else { None }
                        }),
                        _ => None,
                    }
                };

                let intermediate_dim = first_nonzero_u32_array("feed_forward_length")
                    .or_else(|| meta_u32_arch(&model.metadata, "feed_forward_length"))
                    .ok_or_else(|| anyhow!("Missing feed_forward_length in GGUF metadata"))? as usize;

                let n_heads = meta_u32_arch(&model.metadata, "attention.head_count")
                    .ok_or_else(|| anyhow!("Missing head_count in GGUF metadata"))? as usize;

                let n_kv_heads = first_nonzero_u32_array("attention.head_count_kv")
                    .or_else(|| meta_u32_arch(&model.metadata, "attention.head_count_kv"))
                    .unwrap_or(n_heads as u32) as usize;

                if n_heads == 0 || n_kv_heads == 0 {
                    bail!("GGUF file declares {n_heads} attention heads and {n_kv_heads} KV heads: corrupt file");
                }

                let max_seq_len = meta_u32_arch(&model.metadata, "context_length")
                    .unwrap_or(4096) as usize;

                let rope_theta = meta_f32_arch(&model.metadata, "rope.freq_base")
                    .unwrap_or(10000.0);

                let head_dim = if let Some(info) = model.tensor_infos.get("blk.0.attn_q.weight") {
                    info.shape.dims()[0] / n_heads
                } else if let Some(info) = model.tensor_infos.get("blk.0.attn_q") {
                    info.shape.dims()[0] / n_heads
                } else {
                    meta_u32_arch(&model.metadata, "attention.key_length")
                        .unwrap_or((hidden_dim / n_heads) as u32) as usize
                };

                let rms_norm_eps = meta_f32_arch(&model.metadata, "attention.layer_norm_rms_epsilon")
                    .or_else(|| meta_f32_arch(&model.metadata, "attention.layer_norm_epsilon"))
                    .unwrap_or(1e-6);

                // Do not silently assume Llama's EOS id (2) when metadata lacks an
                // explicit one. A real checkpoint's chat-template turn-end token
                // (e.g. `<end_of_turn>`) can be a SEPARATE valid stop id from its
                // primary metadata EOS, not just a fallback for when that's
                // absent - checking vocab candidates only when the primary is
                // missing silently missed a real stop condition whenever both
                // exist (the same class of bug `eos_token_ids` was introduced to
                // fix for the HF/safetensors path - this closes it for GGUF too).
                let mut eos_token_ids: Vec<u32> = ["eos", "eot", "eom"]
                    .iter()
                    .filter_map(|t| meta_u32(&model.metadata, &format!("tokenizer.ggml.{t}_token_id")))
                    .collect();
                eos_token_ids.extend(find_eos_in_gguf_tokens(
                    &model.metadata,
                    crate::types::END_TOKENS,
                ));
                // Order-preserving dedup (NOT sort+dedup): `eos_token_id()`'s
                // single-value getter takes `.first()`, which must stay the real
                // primary metadata EOS id, not whichever value happens to sort
                // smallest.
                let mut seen = std::collections::HashSet::new();
                eos_token_ids.retain(|id| seen.insert(*id));
                if eos_token_ids.is_empty() {
                    tracing::warn!(
                        "Could not determine an EOS token id for {:?} from GGUF metadata or \
                         common tokenizer vocab entries; generation will not stop on EOS \
                         (only max_new_tokens bounds it) unless the caller resolves \
                         additional EOS candidates itself.",
                        path
                    );
                }
                self.eos_token_ids = eos_token_ids;

                tracing::info!("Loading {} GGUF tensors as QTensor", model.tensor_infos.len());

                // Phi-3 files store the two input projections of a gated MLP
                // as one tensor under the name of the second.
                let map_gguf_name = |name: &str| -> String {
                    if let Some(layer) = name.strip_suffix("ffn_up.weight") {
                        let rows = model.tensor_infos.get(name).and_then(|i| i.shape.dims().first().copied());
                        if rows == Some(2 * intermediate_dim) && !model.tensor_infos.contains_key(&format!("{layer}ffn_gate.weight")) {
                            return map_gguf_name(&format!("{layer}ffn_gate_up.weight"));
                        }
                    }
                    map_gguf_name(name)
                };
                // Before gigabytes are read for nothing.
                let names: Vec<String> = model.tensor_infos.keys().map(|n| map_gguf_name(n)).collect();
                let complete = |shared_kv_layers| -> Result<()> { scan_tensors(&names)?.check_layers(n_layers, shared_kv_layers) };
                complete(meta_u32_arch(&model.metadata, "attention.shared_kv_layers").map(|v| v as usize))?;

                // Single source of truth for Gemma-family detection, shared with model/config.rs
                // (see `is_gemma_arch`'s doc comment). GGUF only exposes a single
                // `general.architecture` string, so `architectures` is empty here.
                let is_gemma = crate::types::is_gemma_arch(arch, &[]);

                // Detect tied embeddings from GGUF tensor presence rather than arch name.
                // If neither "output.weight" nor "lm_head.weight" exists as a tensor, the model
                // uses tied embeddings (shares token_embd.weight for both input and output projection).
                // Computed up-front (tensor_infos is fully populated before any tensor is read) so the
                // VRAM-preload fast path below can use this generic, metadata-driven flag directly
                // instead of re-deriving a Gemma-only arch-name check.
                let has_dedicated_lm_head = model.tensor_infos.contains_key("output.weight")
                    || model.tensor_infos.contains_key("lm_head.weight")
                    || model.tensor_infos.contains_key("output_norm.weight") && model.tensor_infos.contains_key("output.weight");
                // For Gemma, always tie (embed_scale requires the shared weight).
                let tie_word_embeddings = is_gemma || !has_dedicated_lm_head;

                // Budgeted device placement (partial offload), ranked as in
                // `placement.rs`; per-layer token embeddings, RoPE frequency and
                // rotation tables always stay on the host.
                let tensor_class = |name: &str| -> (bool, bool, bool) {
                    let l = name.to_lowercase();
                    let is_per_layer_embd = l.contains("per_layer_token_embd");
                    let host_only = l.contains("freq") || l.contains("rot") || is_per_layer_embd;
                    let is_non_matmul = l.contains("embed") || l.contains("embd") || l.contains("norm")
                        || l.contains("bias") || l.contains("scale") || l.contains("freq")
                        || l.contains("rotors") || l.contains("rot") || l.contains("ssm_conv1d")
                        || l.ends_with("ssm_a") || l.ends_with("ssm_d");
                    (is_non_matmul, host_only, is_per_layer_embd)
                };
                self.tp_plan = self.make_tp_plan(model.tensor_infos.keys().cloned().collect(), n_heads, n_kv_heads)?;
                let tp_share = |name: &str| -> u64 {
                    match &self.tp_plan {
                        Some(p) if p.spec(&map_gguf_name(name)).is_some() => p.world as u64,
                        _ => 1,
                    }
                };
                const TIED_HEAD_KEY: &str = "\0tied_lm_head";
                // A tied table in blocks that serve both the lookup and the
                // output layer goes to the device once.
                let shares_table = tie_word_embeddings
                    && !self.device.is_cpu()
                    && !self.explicit_dequantize
                    && self.vulkan.is_none()
                    && tp_share("token_embd.weight") == 1
                    && model.tensor_infos.get("token_embd.weight").is_some_and(|i| {
                        super::quantized::readable_in_blocks(i.ggml_dtype, &i.shape, false, true)
                    });
                let mut on_device: std::collections::HashSet<String> = std::collections::HashSet::new();
                if !self.device.is_cpu() && !self.explicit_dequantize {
                    let quant_bytes = |info: &candle_core::quantized::gguf_file::TensorInfo| -> u64 {
                        let n = info.shape.elem_count() as u64;
                        let bs = info.ggml_dtype.block_size() as u64;
                        n.div_ceil(bs) * info.ggml_dtype.type_size() as u64
                    };
                    let mut candidates: Vec<placement::Candidate> = Vec::new();
                    for (name, info) in model.tensor_infos.iter() {
                        let (is_non_matmul, host_only, _) = tensor_class(name);
                        if host_only {
                            continue;
                        }
                        let f32_bytes = info.shape.elem_count() as u64 * 4;
                        let (rank, bytes) = if is_non_matmul {
                            if placement::is_lookup_table(name) {
                                (placement::Rank::Lookup, f32_bytes)
                            } else {
                                (placement::Rank::Small, f32_bytes)
                            }
                        } else if info.shape.rank() == 3 {
                            (placement::Rank::Experts, quant_bytes(info) / tp_share(name))
                        } else {
                            (placement::Rank::Matmul, quant_bytes(info) / tp_share(name))
                        };
                        if name != "token_embd.weight" || !shares_table {
                            candidates.push(placement::Candidate { rank, name: name.clone(), bytes });
                        }
                        if name == "token_embd.weight" && tie_word_embeddings {
                            candidates.push(placement::Candidate {
                                rank: placement::Rank::Matmul,
                                name: TIED_HEAD_KEY.to_string(),
                                bytes: quant_bytes(info),
                            });
                        }
                    }
                    let tables: Vec<(String, u64)> =
                        candidates.iter().filter(|c| c.rank == placement::Rank::Lookup).map(|c| (c.name.clone(), c.bytes)).collect();
                    let mut plan = placement::plan(candidates, self.gpu_cache_budget);
                    // Lookup tables are read in place from the file: they take
                    // no memory of the host's and cost no speed.
                    for (name, bytes) in tables {
                        if !plan.on_device.contains(&name) && HostTable::new(&map, &name)?.is_some() {
                            plan.host_bytes -= bytes.min(plan.host_bytes);
                        }
                    }
                    let (used, host_bytes, host_experts) =
                        (plan.device_bytes, plan.host_bytes, plan.host_count[placement::Rank::Experts as usize]);
                    on_device = plan.on_device;
                    if host_bytes > 0 {
                        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                        println!(
                            "  [weights] GGUF partial offload: {:.2} GiB on device, {:.2} GiB in host RAM \
                             ({host_experts} stacked expert tensor(s) on host; budget {:.2} GiB)",
                            gib(used),
                            gib(host_bytes),
                            gib(self.gpu_cache_budget)
                        );
                    }
                }
                self.host_tables.clear();
                self.tied_table = (shares_table && on_device.contains(TIED_HEAD_KEY)).then(|| map_gguf_name("token_embd.weight"));
                let (mut to_device, mut to_host): (Vec<String>, Vec<String>) = Default::default();
                for name in model.tensor_infos.keys() {
                    let hf_name = map_gguf_name(name);
                    if self.tied_table.as_ref() == Some(&hf_name) {
                        continue; // loaded below as the output layer
                    }
                    let placed = !self.explicit_dequantize && on_device.contains(name);
                    // Tensor parallel: read the full tensor on the host, keep
                    // this rank's rows/columns (still block-quantized), upload.
                    if let Some(plan) = self.tp_plan.as_ref().filter(|p| p.spec(&hf_name).is_some()) {
                        let load_device = if placed { self.device.clone() } else { Device::Cpu };
                        let full = map.tensor(name, &Device::Cpu)?;
                        let shard = plan.shard_quantized(&hf_name, &full, &load_device)?
                            .ok_or_else(|| anyhow!("tensor parallel: no shard for {hf_name}"))?;
                        quantized_weights.insert(hf_name, shard);
                        continue;
                    }
                    let (is_non_matmul, _, _) = tensor_class(name);
                    if placed || (is_non_matmul && self.use_vram_embeddings && !self.explicit_dequantize) {
                        to_device.push(name.clone());
                    } else if let (false, true, Some(table)) =
                        (self.explicit_dequantize, placement::is_lookup_table(name), HostTable::new(&map, name)?)
                    {
                        self.host_tables.insert(hf_name, table);
                    } else {
                        to_host.push(name.clone());
                    }
                }
                // Uploads leave from this thread, in file order, while others
                // read the file ahead of them and copy the host's share.
                to_device.sort_by_key(|n| model.tensor_infos.get(n).map(|i| i.offset));
                let device = self.device.clone();
                let (uploaded, copied) = std::thread::scope(|s| {
                    let ahead = s.spawn(|| map.read_ahead(&to_device));
                    let host = s.spawn(|| map_parallel(to_host.len(), |i| map.tensor(&to_host[i], &Device::Cpu)));
                    let uploaded: Result<Vec<_>> = to_device
                        .iter()
                        .map(|name| {
                            map.tensor(name, &device).or_else(|e| {
                                tracing::warn!("Failed to load tensor {name} on {device:?} ({e:#}); falling back to CPU");
                                map.tensor(name, &Device::Cpu)
                            })
                        })
                        .collect();
                    let _ = ahead.join();
                    (uploaded, host.join().unwrap_or_else(|_| Err(anyhow!("copying weights to host memory failed"))))
                });
                for (name, qt) in to_device.iter().zip(uploaded?).chain(to_host.iter().zip(copied?)) {
                    quantized_weights.insert(map_gguf_name(name), qt);
                }
                map.release_pages();
                // Tied-embedding architectures (Gemma): the head multiplies by
                // the quantized table on the compute device.
                if tie_word_embeddings
                    && !self.explicit_dequantize
                    && model.tensor_infos.contains_key("token_embd.weight")
                    && (self.device.is_cpu() || on_device.contains(TIED_HEAD_KEY))
                {
                    quantized_weights.insert("lm_head.weight".to_string(), map.tensor("token_embd.weight", &self.device)?);
                }

                let has_vision_ir = self.custom_mmproj_path.as_ref().is_some_and(|p| {
                    p.to_string_lossy().ends_with(".ir.json") && p.is_file()
                }) || path.parent().is_some_and(|d| d.join("vision.ir.json").is_file());
                let has_vision_encoder = has_vision_ir || match model.metadata.get("clip.has_vision_encoder")
                    .or_else(|| mmproj_metadata.get("clip.has_vision_encoder")) {
                    Some(candle_core::quantized::gguf_file::Value::Bool(b)) => *b,
                    _ => false,
                };
                let has_audio_encoder = match model.metadata.get("clip.has_audio_encoder")
                    .or_else(|| mmproj_metadata.get("clip.has_audio_encoder")) {
                    Some(candle_core::quantized::gguf_file::Value::Bool(b)) => *b,
                    _ => false,
                };
                let audio_hidden_dim = meta_u32(&model.metadata, "clip.audio.embedding_length")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.embedding_length"))
                    .map(|v| v as usize);
                let audio_block_count = meta_u32(&model.metadata, "clip.audio.block_count")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.block_count"))
                    .map(|v| v as usize);
                let audio_embedding_length = meta_u32(&model.metadata, "clip.audio.embedding_length")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.embedding_length"))
                    .map(|v| v as usize);
                let audio_num_mel_bins = meta_u32(&model.metadata, "clip.audio.num_mel_bins")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.audio.num_mel_bins"))
                    .map(|v| v as usize);
                let vision_hidden_dim = meta_u32(&model.metadata, "clip.vision.embedding_length")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.embedding_length"))
                    .map(|v| v as usize);
                let vision_patch_size = meta_u32(&model.metadata, "clip.vision.patch_size")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.patch_size"))
                    .map(|v| v as usize);
                let vision_image_size = meta_u32(&model.metadata, "clip.vision.image_size")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.image_size"))
                    .map(|v| v as usize);
                let vision_num_layers = meta_u32(&model.metadata, "clip.vision.block_count")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.block_count"))
                    .map(|v| v as usize);
                let vision_num_heads = meta_u32(&model.metadata, "clip.vision.attention.head_count")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.attention.head_count"))
                    .map(|v| v as usize);
                let vision_projection_dim = meta_u32(&model.metadata, "clip.vision.projection_dim")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.projection_dim"))
                    .map(|v| v as usize);
                let spatial_merge_size = meta_u32(&model.metadata, "clip.vision.spatial_merge_size")
                    .or_else(|| meta_u32(&mmproj_metadata, "clip.vision.spatial_merge_size"))
                    .map(|v| v as usize);

                let is_deepstack_layers = match model.metadata.get("clip.vision.is_deepstack_layers")
                    .or_else(|| mmproj_metadata.get("clip.vision.is_deepstack_layers")) {
                    Some(candle_core::quantized::gguf_file::Value::Array(arr)) => {
                        Some(arr.iter().map(|v| match v {
                            candle_core::quantized::gguf_file::Value::Bool(b) => *b,
                            _ => false,
                        }).collect())
                    }
                    _ => None,
                };

                let projector_type = match model.metadata.get("clip.vision.projector_type")
                    .or_else(|| mmproj_metadata.get("clip.vision.projector_type"))
                    .or_else(|| model.metadata.get("clip.projector_type"))
                    .or_else(|| mmproj_metadata.get("clip.projector_type")) {
                    Some(candle_core::quantized::gguf_file::Value::String(s)) => Some(s.clone()),
                    _ => None,
                };

                let shared_kv_layers = meta_u32_arch(&model.metadata, "attention.shared_kv_layers")
                    .map(|v| v as usize);

                let sliding_window = meta_u32_arch(&model.metadata, "attention.sliding_window")
                    .map(|v| v as usize)
                    .filter(|&w| w > 0);
                let declared = find_meta_key(&model.metadata, "attention.sliding_window_pattern").and_then(|k| model.metadata.get(&k));
                let sliding_window_pattern = match (sliding_window, declared) {
                    (None, _) => None,
                    (_, Some(candle_core::quantized::gguf_file::Value::Array(arr))) => Some(
                        arr.iter().map(|v| matches!(v, candle_core::quantized::gguf_file::Value::Bool(true))).collect::<Vec<bool>>(),
                    ),
                    (_, None) if arch_info.hf_window == Window::AllLayers => Some(vec![true; n_layers]),
                    // A number n: all but every n-th layer.
                    (_, declared) => arch_info.sliding_layers(declared.and_then(|v| v.to_u32().ok()).map(|n| n as usize), n_layers),
                };

                let key_length = meta_u32_arch(&model.metadata, "attention.key_length")
                    .map(|v| v as usize);

                let key_length_swa = meta_u32_arch(&model.metadata, "attention.key_length_swa")
                    .map(|v| v as usize);
                self.rope_dim = meta_u32_arch(&model.metadata, "rope.dimension_count")
                    .map(|v| v as usize);
                self.use_neox_rope = arch_info.gguf_rope != RopeOrder::Interleaved;

                // Row/column rotary axes for image tokens. How the axes share the
                // frequencies is a property of the family, not in the file.
                self.mrope = find_meta_key(&model.metadata, "rope.dimension_sections")
                    .and_then(|k| crate::backends::weights::meta_usizes(&model.metadata, &k))
                    .and_then(|s| Some([*s.first()?, *s.get(1)?, *s.get(2)?]))
                    .filter(|s| s[1] + s[2] > 0)
                    .map(|sections| crate::backends::attention::Mrope {
                        sections,
                        interleaved: matches!(arch, "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe"),
                    });

                let rope_theta_swa = meta_f32_arch(&model.metadata, "rope.freq_base_swa").or(arch_info.sliding_theta);

                let final_logit_softcapping = meta_f32_arch(&model.metadata, "final_logit_softcapping");

                let ple_dim = meta_u32_arch(&model.metadata, "embedding_length_per_layer_input")
                    .map(|v| v as usize)
                    .or((arch == "gemma4").then_some(0));

                // Detect activation function from GGUF metadata first, then fall back to arch heuristic.
                // GGUF key: "<arch>.feed_forward_type" (e.g. "llama.feed_forward_type" = "SiLU")
                let feed_forward_type = find_meta_key(&model.metadata, "feed_forward_type")
                    .and_then(|k| model.metadata.get(&k))
                    .and_then(|v| if let candle_core::quantized::gguf_file::Value::String(s) = v { Some(s.to_lowercase()) } else { None });
                let hidden_act = match feed_forward_type.as_deref() {
                    Some(s) if s.contains("relu2") || s.contains("relu_sq") => HiddenAct::ReLU2,
                    Some(s) if s.contains("gelu") => HiddenAct::GeLU,
                    Some(s) if s.contains("silu") || s.contains("swiglu") => HiddenAct::SiLU,
                    _ => arch_info.act,
                };

                let embed_scale = meta_f32_arch(&model.metadata, "embedding_scale")
                    .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
                    .or_else(|| if is_gemma { Some((hidden_dim as f32).sqrt()) } else { None });
                let residual_scale = meta_f32_arch(&model.metadata, "residual_scale")
                    .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6);
                let attention_scale = meta_f32_arch(&model.metadata, "attention.scale").filter(|&v| v > 0.0).or_else(|| {
                    (arch_info.hidden_scaled_layers == Some(n_layers)).then(|| (n_heads as f32 / hidden_dim as f32).sqrt())
                });
                // GGUF `{arch}.logit_scale` is a divisor (`logits = logits / logit_scale`, e.g. Granite 8.0).
                let logit_scale = meta_f32_arch(&model.metadata, "logit_scale")
                    .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
                    .map(|v| 1.0 / v);
                let num_experts_per_tok = meta_u32_arch(&model.metadata, "expert_used_count")
                    .map(|v| v as usize);
                // Qwen1.5-MoE / Qwen2-MoE GGUF uses raw softmax top-k weights (unnormalized)
                // alongside its sigmoid-gated shared expert; Mixtral/others renormalize top-k.
                let norm_topk_prob = !matches!(arch, "qwen2moe" | "olmoe");
                self.attn_softcap = meta_f32_arch(&model.metadata, "attn_logit_softcapping").filter(|&c| c > 0.0);

                // Model-agnostic chat template - loaded directly from GGUF metadata,
                // falling back to sibling HF sidecar files (`tokenizer_config.json`,
                // `chat_template.jinja`) when the GGUF omits `tokenizer.chat_template`.
                let mut chat_template = match model.metadata.get("tokenizer.chat_template") {
                    Some(candle_core::quantized::gguf_file::Value::String(s)) if !s.trim().is_empty() => Some(s.clone()),
                    _ => None,
                };
                if chat_template.is_none() {
                    if let Some(model_dir) = path.parent() {
                        if let Ok(tc_str) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) {
                            if let Ok(tc_val) = serde_json::from_str::<serde_json::Value>(&tc_str) {
                                if let Some(tmpl) = tc_val.get("chat_template").and_then(|v| v.as_str()) {
                                    if !tmpl.trim().is_empty() {
                                        chat_template = Some(tmpl.to_string());
                                    }
                                }
                            }
                        }
                        if chat_template.is_none() {
                            if let Ok(tmpl) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
                                if !tmpl.trim().is_empty() {
                                    chat_template = Some(tmpl);
                                }
                            }
                        }
                    }
                }

                // Real, generic BOS-prepending signal, read directly from this
                // checkpoint's own GGUF metadata - not an `is_gemma` special
                // case (see `ModelMeta::add_bos_token`'s doc comment). Confirmed
                // real: Gemma-4's own GGUF declares both of these explicitly
                // (`tokenizer.ggml.add_bos_token=true`,
                // `tokenizer.ggml.bos_token_id=2`) - this reads that real
                // declaration directly instead of hardcoding the specific value
                // it happens to resolve to for this one architecture family.
                let text = |key: &str| match model.metadata.get(key) {
                    Some(candle_core::quantized::gguf_file::Value::String(s)) => s.as_str(),
                    _ => "",
                };
                let add_bos_token = match model.metadata.get("tokenizer.ggml.add_bos_token") {
                    Some(candle_core::quantized::gguf_file::Value::Bool(b)) => *b,
                    // Writers leave the flag out where llama.cpp's default for
                    // the tokenizer is right.
                    _ => {
                        matches!(text("tokenizer.ggml.model"), "llama" | "bert")
                            || matches!(
                                text("tokenizer.ggml.pre"),
                                "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral" | "midm-2.0" | "lfm2"
                                    | "jina-v5-nano" | "tekken" | "chameleon"
                            )
                    }
                };
                let bos_token_id = meta_u32(&model.metadata, "tokenizer.ggml.bos_token_id");

                let token_text = |id: Option<u32>| match model.metadata.get("tokenizer.ggml.tokens")? {
                    candle_core::quantized::gguf_file::Value::Array(all) => all.get(id? as usize)?.to_string().ok().cloned(),
                    _ => None,
                };
                let bos_token_str = token_text(bos_token_id);
                let eos_token_str = token_text(meta_u32(&model.metadata, "tokenizer.ggml.eos_token_id"));

                let factors = |long: bool| -> Result<Option<Vec<f32>>> {
                    let name = if long { "rope_factors_long.weight" } else { "rope_factors_short.weight" };
                    if !model.tensor_infos.contains_key(name) {
                        return Ok(None);
                    }
                    Ok(Some(map.tensor(name, &Device::Cpu)?.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?))
                };
                let full = RopeScaling::from_gguf(&model.metadata, max_seq_len, factors)?;
                let sliding = if arch_info.sliding_unscaled { None } else { full.clone() };
                let mut meta = ModelMeta {
                    vocab_size,
                    hidden_dim,
                    n_layers,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    intermediate_dim,
                    max_seq_len,
                    rope_theta,
                    weight_dtype: WeightDtype::F32,
                    rms_norm_eps,
                    tie_word_embeddings,
                    hidden_act,
                    no_rope_layers: arch_info.no_rope_layers(arch_info.gguf_rope, sliding_window_pattern.as_deref(), n_layers),
                    has_vision_encoder,
                    vision_hidden_dim,
                    vision_patch_size,
                    vision_image_size,
                    vision_num_layers,
                    vision_num_heads,
                    vision_projection_dim,
                    spatial_merge_size,
                    is_deepstack_layers,
                    projector_type,
                    has_audio_encoder,
                    audio_hidden_dim,
                    audio_block_count,
                    audio_embedding_length,
                    audio_num_mel_bins,
                    image_sizing: None,
                    audio_token_count: None,
                    audio_tokens_follow_length: false,
                    image_off: None,
                    audio_off: None,
                    shared_kv_layers,
                    sliding_window_pattern,
                    sliding_window,
                    key_length,
                    key_length_swa,
                    rope_theta_swa,
                    final_logit_softcapping,
                    is_gemma,
                    ple_dim,
                    embed_scale,
                    residual_scale,
                    attention_scale,
                    logit_scale,
                    num_experts_per_tok,
                    norm_topk_prob,
                    arch: arch.to_string(),
                    chat_template,
                    eos_token_str,
                    bos_token_str,
                    add_bos_token,
                    bos_token_id,
                    traced_attention: Vec::new(),
                };
                self.set_rope_scaling(&mut meta, full.as_ref(), sliding.as_ref())?;
                meta
        };
        Ok(meta)
    }
}
