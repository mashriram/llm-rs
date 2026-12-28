use std::path::Path;
use std::fs::File;
use std::io::Read;
use anyhow::{Result, anyhow};
use crate::model::arch::{Arch, Window};
use crate::types::{ModelMeta, WeightDtype, HiddenAct};

/// More layers than any model has; a larger number is a damaged file's.
pub(crate) const MAX_LAYERS: usize = 10_000;

pub fn parse_config(path: &Path) -> Result<ModelMeta> {
    let mut file = File::open(path)?;
    let mut contents = String::new();
    file.read_to_string(&mut contents)?;

    let val: serde_json::Value = serde_json::from_str(&contents)
        .map_err(|e| anyhow!("Failed to parse config.json: {}", e))?;
    parse_value(&val, path)
}

/// The metadata of a model that runs by a traced graph, from the sizes the
/// exporter wrote into it: `config.json` may name them in its own way. How the
/// model computes is in the graph, not here. `path` is that `config.json`; the
/// tokenizer files beside it are read too.
pub fn parse_traced(sizes: &serde_json::Value, path: &Path) -> Result<ModelMeta> {
    let mut val = sizes.clone();
    let fields = val.as_object_mut().ok_or_else(|| anyhow!("the traced graph has no sizes of the model"))?;
    // The one activation function that the parser insists on; unused.
    fields.insert("hidden_act".into(), "silu".into());
    parse_value(&val, path)
}

fn parse_value(val: &serde_json::Value, path: &Path) -> Result<ModelMeta> {

    // Real multimodal HF configs (LLaVA-style, Qwen2-VL, Gemma3/Gemma4, ...)
    // commonly nest the actual text-decoder dimensions under a `text_config`
    // object, with the top level carrying only multimodal glue fields
    // (image/audio token ids, `vision_config`/`audio_config`, etc.) and NO
    // top-level `vocab_size`/`hidden_size`/... at all. Confirmed against a
    // real checkpoint, not assumed: `mlx-community/gemma-4-e2b-it-4bit`'s
    // own `config.json` has no top-level `vocab_size` - only
    // `text_config.vocab_size`. Without this fallback, `parse_config` would
    // reject every such model with "vocab_size missing from config" even
    // though the real value is right there, one level down - a direct
    // violation of "any model from HF should run." `lookup` checks the top
    // level first (so a model that DOES set these at the top level, or
    // deliberately overrides a text_config value, still wins), falling back
    // to `text_config` only when the top-level key is absent.
    let text_config = val.get("text_config");
    let lookup = |key: &str| -> Option<&serde_json::Value> {
        let set = |v: &&serde_json::Value| !v.is_null();
        val.get(key).filter(set).or_else(|| text_config.and_then(|tc| tc.get(key)).filter(set))
    };
    // `None`: not run by the native graph, whose loader refuses it.
    let arch = Arch::of_config(val).ok();

    let vocab_size = lookup("vocab_size").and_then(|v| v.as_u64()).ok_or_else(|| anyhow!("vocab_size missing from config"))? as usize;
    let hidden_size = lookup("hidden_size").and_then(|v| v.as_u64()).ok_or_else(|| anyhow!("hidden_size missing from config"))? as usize;
    let num_hidden_layers = lookup("num_hidden_layers").and_then(|v| v.as_u64()).ok_or_else(|| anyhow!("num_hidden_layers missing from config"))? as usize;
    let num_attention_heads = lookup("num_attention_heads").and_then(|v| v.as_u64()).ok_or_else(|| anyhow!("num_attention_heads missing from config"))? as usize;
    if num_attention_heads == 0 {
        return Err(anyhow!("num_attention_heads must be nonzero (malformed config.json)"));
    }
    if num_hidden_layers > MAX_LAYERS {
        return Err(anyhow!("config.json declares {num_hidden_layers} layers (malformed config.json)"));
    }

    let num_key_value_heads = lookup("num_key_value_heads").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(num_attention_heads);
    let head_dim = lookup("head_dim").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(hidden_size / num_attention_heads);

    let intermediate_size = lookup("intermediate_size").and_then(|v| v.as_u64()).ok_or_else(|| anyhow!("intermediate_size missing from config"))? as usize;
    let max_position_embeddings = lookup("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
    // transformers 5 writes the base into `rope_parameters` only.
    let rope_parameters = lookup("rope_parameters").or_else(|| lookup("rope_scaling"));
    let mut rope_theta = rope_parameters
        .and_then(|r| r.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .or_else(|| lookup("rope_theta").and_then(|v| v.as_f64()))
        .unwrap_or_else(|| arch.map_or(10_000.0, |a| a.hf_theta.into())) as f32;

    // Gemma3/Gemma4-style hybrid local/global attention: real HF configs
    // (confirmed against `mlx-community/gemma-4-e2b-it-4bit`'s own
    // `text_config`) describe this via `layer_types` (one
    // "sliding_attention"/"full_attention" string per layer),
    // `sliding_window`, `num_kv_shared_layers`, and a nested
    // `rope_parameters.{full_attention,sliding_attention}.rope_theta` dict
    // (NOT the flat `rope_theta` field read above, which this family of
    // configs may omit or use only as an unrelated default). The GGUF
    // loading path already reads GGUF's equivalent metadata keys into these
    // exact `ModelMeta` fields (`shared_kv_layers`/`sliding_window_pattern`/
    // `sliding_window`/`key_length`/`key_length_swa`/`rope_theta_swa` -
    // see `backends/candle.rs`), and the graph/forward-pass consumption of
    // these fields is already fully generic - only THIS safetensors config
    // parser was missing the equivalent read, silently leaving every layer
    // as plain full-attention/non-shared-KV for any hybrid-attention model
    // loaded from safetensors (correct-looking but numerically wrong
    // output, with no error). Ported from the GGUF path's field semantics,
    // NOT independently verified against a real forward pass here - same
    // "written, not numerically verified" posture as this codebase's
    // AWQ/GPTQ CUDA dequant path (see quant-performance-plan.md phase 4).
    // `layer_types` is the generic, standard HF config field a growing
    // family of architectures (Jamba, Zamba2, Qwen3-Next/3.5, Granite-hybrid,
    // ...) use to declare a per-layer MIX of attention mechanisms - not just
    // Gemma's local/global sliding-window split. Mapping every value that
    // isn't literally "sliding_attention" to `false` (plain full-attention)
    // was a real, confirmed bug for any OTHER declared type: a model whose
    // `layer_types` contains e.g. "linear_attention" (a genuinely different,
    // recurrent/SSM-style mixer this engine's graph builder has no operator
    // for at all - confirmed via `Qwen3.5-4B`'s own config.json, which pairs
    // this with `full_attention_interval`/`linear_conv_kernel_dim`/
    // `mamba_ssm_dtype`) would silently fall through as "ordinary dense
    // attention, no sliding window" here - WRONG, not just incomplete - and
    // only surface later as a confusing "weight not found" error deep in
    // tensor scanning, or worse, silently wrong output if names happened to
    // partially overlap. Fail clearly here instead, naming exactly what's
    // unsupported, at the one point this codebase actually knows the full
    // architecture declaration - per this project's own "no silent
    // fallback" rule applied one level up, to model loading itself.
    if let Some(arr) = lookup("layer_types").and_then(|v| v.as_array()) {
        let unsupported: std::collections::BTreeSet<&str> = arr.iter()
            .filter_map(|v| v.as_str())
            .filter(|s| *s != "full_attention" && *s != "sliding_attention" && *s != "linear_attention")
            .collect();
        if !unsupported.is_empty() {
            return Err(anyhow!(
                "this model's config.json declares layer_types {:?}, which include layer \
                 kind(s) {:?} that llm-rs's graph builder does not implement (only \
                 \"full_attention\"/\"sliding_attention\"/\"linear_attention\" are supported today)",
                arr, unsupported,
            ));
        }
    }
    let mut sliding_window = lookup("sliding_window").and_then(|v| v.as_u64()).map(|v| v as usize).filter(|&w| w > 0);
    let states_window = val.get("sliding_window").or_else(|| text_config?.get("sliding_window")).is_some();
    if !states_window && arch.is_some_and(|a| a.hf_window == Window::Period) {
        // The default of every model of this kind.
        sliding_window = Some(4096);
    }
    let declared: Option<Vec<bool>> = lookup("layer_types")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().map(|v| v.as_str() == Some("sliding_attention")).collect());
    let sliding_window_pattern = match (declared, arch.map(|a| (a, a.hf_window))) {
        (Some(p), _) => Some(p),
        (None, Some((a, Window::Period))) => {
            let period = lookup("sliding_window_pattern")
                .and_then(|v| v.as_u64().map(|n| n as usize).or_else(|| v.as_str().map(str::len)));
            sliding_window.and_then(|_| a.sliding_layers(period, num_hidden_layers))
        }
        (None, Some((_, Window::AllLayers))) => sliding_window.map(|_| vec![true; num_hidden_layers]),
        (None, Some((_, Window::OnRequest))) if lookup("use_sliding_window").and_then(|v| v.as_bool()) == Some(true) => {
            let first = lookup("max_window_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            sliding_window.map(|_| (0..num_hidden_layers).map(|i| i >= first).collect())
        }
        _ => None,
    };
    let windowed = sliding_window.is_some();
    if !windowed && sliding_window_pattern.is_some() {
        // Sliding layers without a window see everything.
        sliding_window = Some(max_position_embeddings);
    }
    // SmolLM3 lists 1 for the layers that DO rotate.
    let no_rope_layers = match lookup("no_rope_layers").and_then(|v| v.as_array()) {
        Some(uses) => uses.iter().map(|v| v.as_bool() == Some(false) || v.as_u64() == Some(0)).collect(),
        None => arch.map_or_else(
            || vec![false; num_hidden_layers],
            |a| a.no_rope_layers(a.hf_rope, sliding_window_pattern.as_deref().filter(|_| windowed), num_hidden_layers),
        ),
    };
    let shared_kv_layers = lookup("num_kv_shared_layers").and_then(|v| v.as_u64()).map(|v| v as usize);
    let rope_theta_full = rope_parameters
        .and_then(|rp| rp.get("full_attention"))
        .and_then(|t| t.get("rope_theta"))
        .and_then(|v| v.as_f64());
    let rope_theta_swa = rope_parameters
        .and_then(|rp| rp.get("sliding_attention"))
        .and_then(|t| t.get("rope_theta"))
        .or_else(|| lookup("rope_local_base_freq"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .or(arch.and_then(|a| a.sliding_theta));
    // `rope_parameters.full_attention.rope_theta`, when present, is this
    // family's real primary/non-sliding rope_theta - takes priority over
    // the flat `rope_theta` field read above (which this family's configs
    // may set to a default that's actually only correct for sliding
    // layers, per `ModelMeta::get_rope_theta`'s non-swa branch using the
    // top-level `rope_theta`).
    if let Some(v) = rope_theta_full {
        rope_theta = v as f32;
    }
    // `global_head_dim`, when present, is the K/V head dim for full-
    // attention layers specifically (Gemma-4's `head_dim`/`global_head_dim`
    // split - confirmed present side-by-side in the real config); the base
    // `head_dim` computed above serves sliding-window layers via
    // `ModelMeta::get_head_dim`'s swa branch.
    let key_length_swa = Some(head_dim);
    let key_length = match lookup("per_layer_config") {
        Some(v) => full_layer_head_dim(v, lookup("layer_types"))?,
        None => lookup("global_head_dim").and_then(|v| v.as_u64()).map(|v| v as usize),
    };

    let torch_dtype = lookup("torch_dtype").or_else(|| lookup("dtype")).and_then(|v| v.as_str()).unwrap_or("float16");
    let weight_dtype = match torch_dtype {
        "float32" => WeightDtype::F32,
        "float16" => WeightDtype::F16,
        "bfloat16" => WeightDtype::BF16,
        _ => WeightDtype::F16,
    };

    let rms_norm_eps = ["rms_norm_eps", "layer_norm_eps", "norm_epsilon", "norm_eps"].into_iter().find_map(lookup).and_then(|v| v.as_f64()).unwrap_or(1e-5) as f32;
    let tie_word_embeddings = lookup("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false);
    // Matches candle.rs's GGUF-metadata activation detection: substring match
    // so variants like "gelu_new"/"gelu_pytorch_tanh" still resolve to GeLU,
    // and "silu"/"swish" (the same function under two names, both common in
    // real HF configs) resolve to SiLU explicitly.
    //
    // Real Gemma2/Gemma3/Gemma4 HF configs use a DIFFERENT field name,
    // `hidden_activation`, instead of the more common `hidden_act` -
    // confirmed against `mlx-community/gemma-4-e2b-it-4bit`'s own
    // `text_config.hidden_activation = "gelu_pytorch_tanh"` (it has no
    // `hidden_act` field at all). Missing this alias would make every real
    // Gemma-family HF checkpoint hit the "missing field" bail below - a
    // regression from even the old silent-SiLU-default behavior for the
    // one family that behavior was ALSO already wrong for (Gemma uses GeLU,
    // not SiLU). Check both names; anything else - a genuinely missing
    // field under either name, or a real but unrecognized value like
    // "relu"/"geglu"/"swiglu" - is a clear error instead of a silent guess:
    // SiLU-gated and e.g. ReLU MLPs compute different math, not just a
    // different nonlinearity curve, so guessing wrong here produces
    // numerically wrong output with no warning - exactly the class of bug
    // this codebase's "no silent fallback" rule (see the unknown-GGML-
    // quant-type and missing-architecture-metadata bails elsewhere in this
    // file/candle.rs) exists to prevent.
    let hidden_act_raw = lookup("hidden_act").or_else(|| lookup("hidden_activation"));
    let hidden_act = match hidden_act_raw.and_then(|v| v.as_str()) {
        // The first Gemma's config says "gelu" and means the tanh form.
        Some(s) if s.contains("gelu") && arch.is_some_and(|a| a.act == HiddenAct::GeLU) => HiddenAct::GeLU,
        Some("gelu_new" | "gelu_pytorch_tanh" | "gelu_fast" | "gelu_accurate") => HiddenAct::GeLU,
        Some("gelu" | "gelu_python") => HiddenAct::GeLUExact,
        Some("silu" | "swish") => HiddenAct::SiLU,
        Some("relu2") => HiddenAct::ReLU2,
        Some(other) => return Err(anyhow!(
            "config.json's hidden_act = \"{other}\" is not a recognized activation \
             function (SiLU, GeLU and squared ReLU are) - \
             defaulting silently here would run the wrong MLP math with no warning"
        )),
        None => return Err(anyhow!(
            "config.json is missing the hidden_act field - cannot determine this model's \
             MLP activation function without guessing, which risks running the wrong MLP \
             math silently"
        )),
    };

    let mut has_vision_encoder = false;
    let mut vision_hidden_dim = None;
    let mut vision_patch_size = None;
    let mut vision_image_size = None;
    let mut vision_num_layers = None;
    let mut vision_num_heads = None;
    let mut vision_projection_dim = None;
    let mut spatial_merge_size = None;
    let mut is_deepstack_layers = None;
    let mut projector_type = None;

    let mut has_audio_encoder = false;
    let mut audio_hidden_dim = None;
    let mut audio_block_count = None;
    let mut audio_embedding_length = None;
    let mut audio_num_mel_bins = None;

    // Vision and audio modalities are detected (and their config blocks resolved)
    // SEPARATELY: audio_config/audio_*-prefixed keys are evidence of an AUDIO
    // encoder, not a vision one — treating them as vision (as a previous version
    // of this function did) mislabeled audio-only multimodal models.
    let vision_keys = ["vision_config", "vision_config_dict", "image_config", "multimodal_config"];
    let mut vision_config_block = None;
    for m in vision_keys {
        if let Some(block) = val.get(m) {
            vision_config_block = Some(block);
            has_vision_encoder = true;
            break;
        }
    }

    let audio_keys = ["audio_config", "audio_config_dict"];
    let mut audio_config_block = None;
    for m in audio_keys {
        if let Some(block) = val.get(m) {
            audio_config_block = Some(block);
            has_audio_encoder = true;
            break;
        }
    }

    if !has_vision_encoder {
        if let Some(obj) = val.as_object() {
            for key in obj.keys() {
                if key.starts_with("vision_") || key.starts_with("image_") || key.starts_with("video_") || key.starts_with("multimodal_") {
                    has_vision_encoder = true;
                    break;
                }
            }
        }
    }
    if !has_audio_encoder {
        if let Some(obj) = val.as_object() {
            for key in obj.keys() {
                if key.starts_with("audio_") {
                    has_audio_encoder = true;
                    break;
                }
            }
        }
    }

    if let Some(vc) = vision_config_block {
        // Qwen2-VL calls the tower width `embed_dim`; its `hidden_size` is the text model's.
        vision_hidden_dim = vc.get("embed_dim").or_else(|| vc.get("hidden_size")).or_else(|| vc.get("hidden_dim")).and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_patch_size = vc.get("patch_size").and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_image_size = vc.get("image_size").and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_num_layers = vc.get("num_hidden_layers").or_else(|| vc.get("num_layers")).or_else(|| vc.get("depth")).and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_num_heads = vc.get("num_attention_heads").or_else(|| vc.get("num_heads")).and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_projection_dim = vc.get("projection_dim").or_else(|| vc.get("projection_size")).and_then(|v| v.as_u64()).map(|v| v as usize);
        spatial_merge_size = vc.get("spatial_merge_size").and_then(|v| v.as_u64()).map(|v| v as usize);

        is_deepstack_layers = vc.get("is_deepstack_layers").and_then(|v| v.as_array()).map(|arr| {
            arr.iter().map(|item| item.as_bool().unwrap_or(false)).collect::<Vec<bool>>()
        });
        if let Some(marked) = vc.get("deepstack_visual_indexes").and_then(|v| v.as_array()) {
            let mut layers = vec![false; vision_num_layers.unwrap_or(0)];
            for i in marked.iter().filter_map(|v| v.as_u64()) {
                if let Some(l) = layers.get_mut(i as usize) {
                    *l = true;
                }
            }
            is_deepstack_layers = Some(layers);
        }
        projector_type = vc.get("projector_type").and_then(|v| v.as_str()).map(|s| s.to_string());
    } else if has_vision_encoder {
        vision_hidden_dim = val.get("vision_hidden_size").or_else(|| val.get("vision_hidden_dim")).and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_patch_size = val.get("vision_patch_size").and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_image_size = val.get("vision_image_size").and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_num_layers = val.get("vision_num_hidden_layers").or_else(|| val.get("vision_num_layers")).and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_num_heads = val.get("vision_num_attention_heads").or_else(|| val.get("vision_num_heads")).and_then(|v| v.as_u64()).map(|v| v as usize);
        vision_projection_dim = val.get("vision_projection_dim").and_then(|v| v.as_u64()).map(|v| v as usize);
        spatial_merge_size = val.get("spatial_merge_size").and_then(|v| v.as_u64()).map(|v| v as usize);
        projector_type = val.get("projector_type").and_then(|v| v.as_str()).map(|s| s.to_string());
    }

    if let Some(ac) = audio_config_block {
        audio_hidden_dim = ac.get("hidden_size").or_else(|| ac.get("hidden_dim")).or_else(|| ac.get("d_model")).and_then(|v| v.as_u64()).map(|v| v as usize);
        audio_block_count = ac.get("num_hidden_layers").or_else(|| ac.get("num_layers")).or_else(|| ac.get("encoder_layers")).and_then(|v| v.as_u64()).map(|v| v as usize);
        audio_embedding_length = ac.get("embedding_length").or_else(|| ac.get("hidden_size")).and_then(|v| v.as_u64()).map(|v| v as usize);
        audio_num_mel_bins = ac.get("num_mel_bins").or_else(|| ac.get("n_mels")).and_then(|v| v.as_u64()).map(|v| v as usize);
    } else if has_audio_encoder {
        audio_hidden_dim = val.get("audio_hidden_size").or_else(|| val.get("audio_hidden_dim")).and_then(|v| v.as_u64()).map(|v| v as usize);
        audio_block_count = val.get("audio_num_hidden_layers").or_else(|| val.get("audio_num_layers")).and_then(|v| v.as_u64()).map(|v| v as usize);
        audio_embedding_length = val.get("audio_embedding_length").and_then(|v| v.as_u64()).map(|v| v as usize);
        audio_num_mel_bins = val.get("audio_num_mel_bins").and_then(|v| v.as_u64()).map(|v| v as usize);
    }

    let final_logit_softcapping = lookup("final_logit_softcapping").and_then(|v| v.as_f64()).map(|v| v as f32);

    let model_type = val.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let architectures: Vec<String> = val.get("architectures")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|a| a.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    // Single source of truth shared with backends/candle.rs's GGUF loading path —
    // see `is_gemma_arch`'s doc comment for why this must not be duplicated independently.
    let is_gemma = crate::types::is_gemma_arch(model_type, &architectures);

    // `Some` also selects Gemma-4's other math (value norm, unscaled scores),
    // which its large models without per-layer embeddings share.
    let ple_dim = lookup("hidden_size_per_layer_input").and_then(|v| v.as_u64()).map(|v| v as usize)
        .or(arch.filter(|a| a.gguf.contains(&"gemma4")).map(|_| 0));

    // Real, generic BOS-prepending signal (not an `is_gemma` special case -
    // see `ModelMeta::add_bos_token`'s own doc comment): `bos_token_id` is
    // sometimes present directly in `config.json`; `add_bos_token` (whether
    // the tokenizer's own convention is to prepend it) lives in
    // `tokenizer_config.json`, a sibling file this function doesn't
    // otherwise read.
    let bos_token_id = lookup("bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32);
    let tokenizer_config = path.parent()
        .and_then(|dir| std::fs::read_to_string(dir.join("tokenizer_config.json")).ok())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    // The model's own chat template: `tokenizer_config.json` `chat_template`
    // (string, or HF's list of `{name, template}` - "default" preferred), else
    // the `chat_template.jinja` sidecar newer checkpoints ship.
    let chat_template = tokenizer_config.as_ref()
        .and_then(|tc| tc.get("chat_template"))
        .and_then(|v| match v {
            serde_json::Value::String(s) => Some(s.clone()),
            serde_json::Value::Array(items) => {
                let pick = items.iter().find(|i| i.get("name").and_then(|n| n.as_str()) == Some("default"))
                    .or_else(|| items.first());
                pick.and_then(|i| i.get("template")).and_then(|t| t.as_str()).map(str::to_string)
            }
            _ => None,
        })
        .or_else(|| path.parent().and_then(|d| std::fs::read_to_string(d.join("chat_template.jinja")).ok()))
        .filter(|t| !t.trim().is_empty());
    // Either the text itself or `{"content": text, ..}`.
    let token_text = |key: &str| {
        let token = tokenizer_config.as_ref()?.get(key)?;
        token.as_str().or_else(|| token.get("content")?.as_str()).map(str::to_string)
    };
    // Prepend BOS when the tokenizer says so, or - when it says nothing - when
    // the model's own chat template opens with `bos_token`. A prompt that
    // already starts with it does not get a second one.
    let add_bos_token = tokenizer_config.as_ref()
        .and_then(|v| v.get("add_bos_token").and_then(|b| b.as_bool()))
        .unwrap_or_else(|| chat_template.as_deref().map(|t| t.contains("bos_token")).unwrap_or(false));
    let embed_scale = lookup("embedding_multiplier")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
        .or_else(|| if is_gemma { Some((hidden_size as f32).sqrt()) } else { None });
    let residual_scale = lookup("residual_multiplier")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6);
    let attention_scale = lookup("attention_multiplier")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|&v| v > 0.0)
        .or_else(|| {
            lookup("query_pre_attn_scalar")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0)
                .map(|v| (1.0 / v.sqrt()) as f32)
        });
    // Granite/µP declare `logits_scaling` as a divisor (`logits / logits_scaling`);
    // Cohere/Command-R declare `logit_scale` as a direct multiplier (`logits * logit_scale`).
    let logit_scale = lookup("logits_scaling")
        .and_then(|v| v.as_f64())
        .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
        .map(|v| (1.0 / v) as f32)
        .or_else(|| {
            lookup("logit_scale")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-6)
                .map(|v| v as f32)
        });
    let num_experts_per_tok = lookup("num_experts_per_tok")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let norm_topk_prob = lookup("norm_topk_prob")
        .and_then(|v| v.as_bool())
        // The families that have the field leave it off; Mixtral has none.
        .unwrap_or(!matches!(crate::model::arch::hf_model_type(&val), Some("qwen2_moe" | "qwen3_moe" | "olmoe")));

    Ok(ModelMeta {
        vocab_size,
        hidden_dim: hidden_size,
        n_layers: num_hidden_layers,
        n_heads: num_attention_heads,
        n_kv_heads: num_key_value_heads,
        head_dim,
        intermediate_dim: intermediate_size,
        max_seq_len: max_position_embeddings,
        rope_theta,
        weight_dtype,
        rms_norm_eps,
        tie_word_embeddings,
        hidden_act,
        no_rope_layers,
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
        arch: model_type.to_string(),
        chat_template,
        eos_token_str: token_text("eos_token"),
        bos_token_str: token_text("bos_token"),
        add_bos_token,
        bos_token_id,
        traced_attention: Vec::new(),
    })
}

/// Newer transformers write Gemma-4's `global_head_dim` as `per_layer_config`:
/// `{"5": {"head_dim": 512}}`, one entry for each full-attention layer.
fn full_layer_head_dim(config: &serde_json::Value, layer_types: Option<&serde_json::Value>) -> anyhow::Result<Option<usize>> {
    let unsupported = || anyhow!("config.json sets per_layer_config to {config}; only one head_dim for all full-attention layers is implemented");
    let layers = config.as_object().ok_or_else(unsupported)?;
    if layers.is_empty() {
        return Ok(None);
    }
    let full: std::collections::BTreeSet<String> = layer_types
        .and_then(|v| v.as_array())
        .ok_or_else(unsupported)?
        .iter()
        .enumerate()
        .filter(|(_, t)| t.as_str() == Some("full_attention"))
        .map(|(i, _)| i.to_string())
        .collect();
    let mut dims = std::collections::BTreeSet::new();
    for set in layers.values() {
        let set = set.as_object().filter(|s| s.len() == 1).ok_or_else(unsupported)?;
        dims.insert(set.get("head_dim").and_then(|v| v.as_u64()).ok_or_else(unsupported)?);
    }
    if dims.len() != 1 || layers.len() != full.len() || !layers.keys().all(|k| full.contains(k)) {
        return Err(unsupported());
    }
    Ok(dims.first().map(|d| *d as usize))
}

#[cfg(test)]
mod hidden_act_tests {
    use super::parse_config;
    use crate::types::HiddenAct;
    use std::io::Write;

    fn write_config(dir: &std::path::Path, extra_hidden_act_line: &str) -> std::path::PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("llm_rs_hidden_act_test_{}_{}.json", std::process::id(), id));
        let json = format!(
            r#"{{
                "vocab_size": 32000,
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 11008
                {extra_hidden_act_line}
            }}"#
        );
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(json.as_bytes()).unwrap();
        path
    }

    /// A traced graph carries the sizes under their usual names, so what the
    /// config lacks (an activation, here) does not matter.
    #[test]
    fn sizes_of_a_traced_graph_are_enough() {
        let sizes = serde_json::json!({
            "vocab_size": 320, "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "intermediate_size": 128, "max_position_embeddings": 77,
        });
        let meta = super::parse_traced(&sizes, &std::env::temp_dir().join("no-such-model/config.json")).unwrap();
        assert_eq!((meta.vocab_size, meta.n_layers, meta.n_heads, meta.n_kv_heads), (320, 4, 4, 2));
        assert!(super::parse_traced(&serde_json::json!([1]), std::path::Path::new("config.json")).is_err());
    }

    /// A missing `hidden_act` must be a clear load-time error, not a silent
    /// SiLU guess - see the doc comment on this field in `parse_config`.
    #[test]
    fn missing_hidden_act_is_an_error_not_a_silent_default() {
        let path = write_config(&std::env::temp_dir(), "");
        let err = parse_config(&path).unwrap_err();
        assert!(err.to_string().contains("hidden_act"));
    }

    /// A real but unrecognized `hidden_act` value (this codebase only
    /// supports SiLU/GeLU/squared ReLU today) must also be a clear error, not silently
    /// treated as SiLU.
    #[test]
    fn unrecognized_hidden_act_is_an_error_not_a_silent_default() {
        let path = write_config(&std::env::temp_dir(), r#", "hidden_act": "xielu""#);
        let err = parse_config(&path).unwrap_err();
        assert!(err.to_string().contains("xielu"));
    }

    #[test]
    fn silu_and_swish_both_resolve_to_silu() {
        let path = write_config(&std::env::temp_dir(), r#", "hidden_act": "silu""#);
        assert!(matches!(parse_config(&path).unwrap().hidden_act, HiddenAct::SiLU));
        let path = write_config(&std::env::temp_dir(), r#", "hidden_act": "swish""#);
        assert!(matches!(parse_config(&path).unwrap().hidden_act, HiddenAct::SiLU));
    }

    #[test]
    fn gelu_variants_resolve_to_gelu() {
        let path = write_config(&std::env::temp_dir(), r#", "hidden_act": "gelu_pytorch_tanh""#);
        assert!(matches!(parse_config(&path).unwrap().hidden_act, HiddenAct::GeLU));
    }
}
