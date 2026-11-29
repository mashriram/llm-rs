use std::collections::HashMap;
use anyhow::{anyhow, Result};
use tracing::info;

#[derive(Debug, Clone)]
pub struct LayerTensors {
    pub index: usize,
    pub input_layernorm: Option<String>,
    pub input_layernorm_bias: Option<String>,
    pub q_proj: Option<String>,
    pub q_bias: Option<String>,
    pub k_proj: Option<String>,
    pub k_bias: Option<String>,
    pub v_proj: Option<String>,
    pub v_bias: Option<String>,
    pub q_norm: Option<String>,
    pub k_norm: Option<String>,
    pub o_proj: Option<String>,
    pub o_bias: Option<String>,
    pub post_attention_layernorm: Option<String>,
    pub post_attention_layernorm_bias: Option<String>,
    pub post_attention_norm: Option<String>,
    pub post_attention_norm_bias: Option<String>,
    pub post_ffw_norm: Option<String>,
    pub post_ffw_norm_bias: Option<String>,
    pub gate_proj: Option<String>,
    pub gate_bias: Option<String>,
    pub up_proj: Option<String>,
    pub up_bias: Option<String>,
    pub gate_up_proj: Option<String>,
    pub gate_up_bias: Option<String>,
    pub down_proj: Option<String>,
    pub down_bias: Option<String>,
    pub per_layer_input_gate: Option<String>,
    pub per_layer_projection: Option<String>,
    pub post_per_layer_input_norm: Option<String>,
    pub layer_output_scale: Option<String>,
    // Fused QKV (Phi-3/4, Falcon, InternLM2, OLMo-1) or Gated DeltaNet / linear-attention recurrent weights
    pub attn_qkv: Option<String>,
    pub attn_qkv_bias: Option<String>,
    pub attn_gate: Option<String>,
    pub ssm_conv1d: Option<String>,
    pub ssm_a: Option<String>,
    pub ssm_dt_bias: Option<String>,
    pub ssm_alpha: Option<String>,
    pub ssm_beta: Option<String>,
    pub ssm_norm: Option<String>,
    pub ssm_out: Option<String>,
    // Mamba-2 SSM layer weights (e.g. Nemotron-3-Nano / Nemotron-H)
    pub ssm_in: Option<String>,
    pub ssm_d: Option<String>,
    pub ssm_conv1d_bias: Option<String>,
    // Sparse Mixture-of-Experts weights (Mixtral, Qwen2/3-MoE, DeepSeek, Llama-4, Gemma-4 MoE)
    pub moe_router: Option<String>,
    pub moe_experts: std::collections::BTreeMap<usize, (Option<String>, Option<String>, Option<String>)>,
    pub moe_packed_experts: (Option<String>, Option<String>, Option<String>),
    pub moe_shared_expert: (Option<String>, Option<String>, Option<String>),
    pub moe_shared_expert_gate: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TensorGroupMap {
    pub embed_tokens: Option<String>,
    pub final_norm: Option<String>,
    pub final_norm_bias: Option<String>,
    pub lm_head: Option<String>,
    pub per_layer_token_embd: Option<String>,
    pub per_layer_model_proj: Option<String>,
    pub per_layer_proj_norm: Option<String>,
    pub layers: Vec<LayerTensors>,
}

pub fn map_gguf_name(name: &str) -> String {
    if name == "token_embd.weight" {
        return "model.embed_tokens.weight".to_string();
    }
    if name == "output_norm.weight" {
        return "model.norm.weight".to_string();
    }
    if name == "output_norm.bias" {
        return "model.norm.bias".to_string();
    }
    if name == "output.weight" {
        return "lm_head.weight".to_string();
    }
    if name == "per_layer_inp.weight" || name == "per_layer_token_embd.weight" || name == "per_layer_embed.weight" {
        return "per_layer_token_embd.weight".to_string();
    }
    if name == "per_layer_proj.weight" || name == "per_layer_model_proj.weight" {
        return "per_layer_model_proj.weight".to_string();
    }
    if name == "per_layer_norm.weight" || name == "per_layer_proj_norm.weight" {
        return "per_layer_proj_norm.weight".to_string();
    }
    
    if name.starts_with("blk.") {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() >= 3 {
            if let Ok(layer_idx) = parts[1].parse::<usize>() {
                let suffix = parts[2..].join(".");
                let mapped_suffix = match suffix.as_str() {
                    "attn_q.weight" => "self_attn.q_proj.weight",
                    "attn_k.weight" => "self_attn.k_proj.weight",
                    "attn_v.weight" => "self_attn.v_proj.weight",
                    "attn_output.weight" => "self_attn.o_proj.weight",
                    "ffn_gate.weight" => "mlp.gate_proj.weight",
                    "ffn_up.weight" => "mlp.up_proj.weight",
                    "ffn_down.weight" => "mlp.down_proj.weight",
                    "attn_norm.weight" => "input_layernorm.weight",
                    "attn_norm.bias" => "input_layernorm.bias",
                    "ffn_norm.weight" => "post_attention_layernorm.weight",
                    "ffn_norm.bias" => "post_attention_layernorm.bias",
                    "ffn_gate_up.weight" => "mlp.gate_up_proj.weight",
                    "ffn_gate_up.bias" => "mlp.gate_up_proj.bias",
                    "attn_qkv.bias" => "attn_qkv.bias",
                    "attn_q.bias" => "self_attn.q_proj.bias",
                    "attn_k.bias" => "self_attn.k_proj.bias",
                    "attn_v.bias" => "self_attn.v_proj.bias",
                    "attn_output.bias" => "self_attn.o_proj.bias",
                    "ffn_gate.bias" => "mlp.gate_proj.bias",
                    "ffn_up.bias" => "mlp.up_proj.bias",
                    "ffn_down.bias" => "mlp.down_proj.bias",
                    "attn_q_norm.weight" => "attn_q_norm.weight",
                    "attn_k_norm.weight" => "attn_k_norm.weight",
                    "inp_gate.weight" => "per_layer_input_gate.weight",
                    "proj.weight" => "per_layer_projection.weight",
                    "post_norm.weight" => "post_per_layer_input_norm.weight",
                    "layer_output_scale.weight" => "layer_output_scale.weight",
                    _ => &suffix,
                };
                return format!("model.layers.{}.{}", layer_idx, mapped_suffix);
            }
        }
    }
    name.to_string()
}

pub fn scan_tensors(names: &[String]) -> Result<TensorGroupMap> {
    let mut embed_tokens = None;
    let mut final_norm = None;
    let mut final_norm_bias = None;
    let mut lm_head = None;
    let mut per_layer_token_embd = None;
    let mut per_layer_model_proj = None;
    let mut per_layer_proj_norm = None;

    // Config-declared architecture (e.g. `config.json`'s `layer_types`,
    // checked in `model/config.rs`) can be missing, use a convention this
    // codebase doesn't parse yet, or simply not exist for a GGUF file with
    // no equivalent metadata key. The WEIGHTS themselves are the one signal
    // that's always ground truth, so independently track any per-layer
    // tensor suffix this match arm's `_ => {}` doesn't recognize - a
    // genuinely new architecture (a recurrent/SSM-style mixer, say) shows up
    // here as a real, substantive (`.weight`-suffixed) tensor name repeated
    // across most layers, which this loop would otherwise silently drop on
    // the floor and let a confusing "weight not found" error surface much
    // later, deep in graph building or the forward pass.
    let mut unrecognized: HashMap<String, usize> = HashMap::new();

    let mut layer_map: HashMap<usize, LayerTensors> = HashMap::new();
    
    for raw_name in names {
        let name = map_gguf_name(raw_name);
        
        if name == "model.embed_tokens.weight" {
            embed_tokens = Some(name.clone());
        } else if name == "model.norm.weight" {
            final_norm = Some(name.clone());
        } else if name == "model.norm.bias" {
            final_norm_bias = Some(name.clone());
        } else if name == "lm_head.weight" {
            lm_head = Some(name.clone());
        // GGUF's own flat names ("per_layer_token_embd.weight" etc) vs the
        // real HF safetensors names for this same Gemma-4 2B/4B-specific
        // per-layer-embedding (PLE) mechanism (confirmed against
        // `mlx-community/gemma-4-e2b-it-4bit`: "model.embed_tokens_per_layer.
        // weight", "model.per_layer_model_projection.weight",
        // "model.per_layer_projection_norm.weight"). Without these aliases
        // the entire PLE mechanism was silently absent for any safetensors-
        // loaded Gemma-4 2B/4B model, with no error.
        } else if name == "per_layer_token_embd.weight" || name == "model.embed_tokens_per_layer.weight" {
            per_layer_token_embd = Some(name.clone());
        } else if name == "per_layer_model_proj.weight" || name == "model.per_layer_model_projection.weight" {
            per_layer_model_proj = Some(name.clone());
        } else if name == "per_layer_proj_norm.weight" || name == "model.per_layer_projection_norm.weight" {
            per_layer_proj_norm = Some(name.clone());
        } else if name.starts_with("model.layers.") {
            let remain = &name["model.layers.".len()..];
            let parts: Vec<&str> = remain.splitn(2, '.').collect();
            if parts.len() == 2 {
                if let Ok(layer_idx) = parts[0].parse::<usize>() {
                    let suffix = parts[1];
                    let layer = layer_map.entry(layer_idx).or_insert_with(|| LayerTensors {
                        index: layer_idx,
                        input_layernorm: None,
                        input_layernorm_bias: None,
                        q_proj: None,
                        q_bias: None,
                        k_proj: None,
                        k_bias: None,
                        v_proj: None,
                        v_bias: None,
                        q_norm: None,
                        k_norm: None,
                        o_proj: None,
                        o_bias: None,
                        post_attention_layernorm: None,
                        post_attention_layernorm_bias: None,
                        post_attention_norm: None,
                        post_attention_norm_bias: None,
                        post_ffw_norm: None,
                        post_ffw_norm_bias: None,
                        gate_proj: None,
                        gate_bias: None,
                        up_proj: None,
                        up_bias: None,
                        gate_up_proj: None,
                        gate_up_bias: None,
                        down_proj: None,
                        down_bias: None,
                        per_layer_input_gate: None,
                        per_layer_projection: None,
                        post_per_layer_input_norm: None,
                        layer_output_scale: None,
                        attn_qkv: None,
                        attn_qkv_bias: None,
                        attn_gate: None,
                        ssm_conv1d: None,
                        ssm_a: None,
                        ssm_dt_bias: None,
                        ssm_alpha: None,
                        ssm_beta: None,
                        ssm_norm: None,
                        ssm_out: None,
                        ssm_in: None,
                        ssm_d: None,
                        ssm_conv1d_bias: None,
                        moe_router: None,
                        moe_experts: std::collections::BTreeMap::new(),
                        moe_packed_experts: (None, None, None),
                        moe_shared_expert: (None, None, None),
                        moe_shared_expert_gate: None,
                    });
                    
                    match suffix {
                        "input_layernorm.weight" => layer.input_layernorm = Some(name.clone()),
                        "input_layernorm.bias" => layer.input_layernorm_bias = Some(name.clone()),
                        "self_attn.q_proj.weight" => layer.q_proj = Some(name.clone()),
                        "self_attn.q_proj.bias" => layer.q_bias = Some(name.clone()),
                        "self_attn.k_proj.weight" => layer.k_proj = Some(name.clone()),
                        "self_attn.k_proj.bias" => layer.k_bias = Some(name.clone()),
                        "self_attn.v_proj.weight" => layer.v_proj = Some(name.clone()),
                        "self_attn.v_proj.bias" => layer.v_bias = Some(name.clone()),
                        // "attn_q_norm.weight"/"attn_k_norm.weight" is GGUF's own
                        // flat per-layer suffix convention; real HF safetensors
                        // checkpoints (Gemma2/3/4, Qwen3, ...) name the identical
                        // tensor "self_attn.q_norm.weight"/"self_attn.k_norm.weight"
                        // instead - confirmed against a real checkpoint
                        // (`mlx-community/gemma-4-e2b-it-4bit`'s
                        // `language_model.model.layers.N.self_attn.q_norm.weight`).
                        // Without this alias, QK-norm (RMS-normalizing queries/keys
                        // before RoPE - architecturally significant, not a minor
                        // detail) was silently dropped for every safetensors-loaded
                        // model that uses it, with no error - a real, broadly-
                        // applicable gap, not specific to Gemma or to MLX.
                        "attn_q_norm.weight" | "self_attn.q_norm.weight" => layer.q_norm = Some(name.clone()),
                        "attn_k_norm.weight" | "self_attn.k_norm.weight" => layer.k_norm = Some(name.clone()),
                        "self_attn.o_proj.weight" => layer.o_proj = Some(name.clone()),
                        "self_attn.o_proj.bias" => layer.o_bias = Some(name.clone()),
                        "post_attention_layernorm.weight" => {
                            // Order-independent 4-norm detection: if `pre_feedforward_layernorm`
                            // was already placed in `post_attention_layernorm`, then this tensor
                            // is the post-attention norm (Gemma 2/3/4); otherwise bind it as
                            // `post_attention_layernorm` (standard 2-norm Llama/Qwen/Mistral).
                            if layer.post_attention_layernorm.as_deref()
                                .map(|s| s.ends_with("pre_feedforward_layernorm.weight"))
                                .unwrap_or(false)
                            {
                                layer.post_attention_norm = Some(name.clone());
                            } else {
                                layer.post_attention_layernorm = Some(name.clone());
                            }
                        }
                        "post_attention_layernorm.bias" => layer.post_attention_layernorm_bias = Some(name.clone()),
                        "post_attention_norm.weight" => layer.post_attention_norm = Some(name.clone()),
                        "post_attention_norm.bias" => layer.post_attention_norm_bias = Some(name.clone()),
                        "pre_feedforward_layernorm.weight" => {
                            // If `post_attention_layernorm` was already seen, move it
                            // to `post_attention_norm` (4-norm architecture) and bind
                            // this tensor as the pre-MLP norm.
                            if let Some(prev) = layer.post_attention_layernorm.take() {
                                if layer.post_attention_norm.is_none() {
                                    layer.post_attention_norm = Some(prev);
                                }
                            }
                            layer.post_attention_layernorm = Some(name.clone());
                        }
                        "post_ffw_norm.weight" | "post_feedforward_layernorm.weight" => layer.post_ffw_norm = Some(name.clone()),
                        "post_ffw_norm.bias" | "post_feedforward_layernorm.bias" => layer.post_ffw_norm_bias = Some(name.clone()),
                        "mlp.gate_proj.weight" => layer.gate_proj = Some(name.clone()),
                        "mlp.gate_proj.bias" => layer.gate_bias = Some(name.clone()),
                        "mlp.up_proj.weight" => layer.up_proj = Some(name.clone()),
                        "mlp.up_proj.bias" => layer.up_bias = Some(name.clone()),
                        "mlp.gate_up_proj.weight" => layer.gate_up_proj = Some(name.clone()),
                        "mlp.gate_up_proj.bias" => layer.gate_up_bias = Some(name.clone()),
                        "mlp.down_proj.weight" => layer.down_proj = Some(name.clone()),
                        "mlp.down_proj.bias" => layer.down_bias = Some(name.clone()),
                        "per_layer_input_gate.weight" => layer.per_layer_input_gate = Some(name.clone()),
                        "per_layer_projection.weight" => layer.per_layer_projection = Some(name.clone()),
                        "post_per_layer_input_norm.weight" => layer.post_per_layer_input_norm = Some(name.clone()),
                        // GGUF `layer_output_scale.weight` == HF `layer_scalar` (Gemma-4).
                        "layer_output_scale.weight" | "layer_scalar" => layer.layer_output_scale = Some(name.clone()),
                        "attn_qkv.weight" | "self_attn.qkv_proj.weight" | "linear_attn.in_proj_qkv.weight" => layer.attn_qkv = Some(name.clone()),
                        "attn_qkv.bias" | "self_attn.qkv_proj.bias" => layer.attn_qkv_bias = Some(name.clone()),
                        "attn_gate.weight" | "linear_attn.in_proj_z.weight" => layer.attn_gate = Some(name.clone()),
                        "ssm_conv1d.weight" | "linear_attn.conv1d.weight" | "mixer.conv1d.weight" => layer.ssm_conv1d = Some(name.clone()),
                        "ssm_conv1d.bias" | "mixer.conv1d.bias" => layer.ssm_conv1d_bias = Some(name.clone()),
                        "ssm_a" | "linear_attn.A_log" | "mixer.A_log" => layer.ssm_a = Some(name.clone()),
                        "ssm_d" | "mixer.D" => layer.ssm_d = Some(name.clone()),
                        "ssm_dt.bias" | "linear_attn.dt_bias" | "mixer.dt_bias" => layer.ssm_dt_bias = Some(name.clone()),
                        "ssm_in.weight" | "mixer.in_proj.weight" => layer.ssm_in = Some(name.clone()),
                        "ssm_alpha.weight" | "linear_attn.in_proj_a.weight" => layer.ssm_alpha = Some(name.clone()),
                        "ssm_beta.weight" | "linear_attn.in_proj_b.weight" => layer.ssm_beta = Some(name.clone()),
                        "ssm_norm.weight" | "linear_attn.norm.weight" | "mixer.norm.weight" => layer.ssm_norm = Some(name.clone()),
                        "ssm_out.weight" | "linear_attn.out_proj.weight" | "mixer.out_proj.weight" => layer.ssm_out = Some(name.clone()),
                        "mlp.gate.weight" | "block_sparse_moe.gate.weight" | "ffn_gate_inp.weight" => {
                            layer.moe_router = Some(name.clone());
                        }
                        "ffn_gate_exps.weight" => layer.moe_packed_experts.0 = Some(name.clone()),
                        "ffn_up_exps.weight" => layer.moe_packed_experts.1 = Some(name.clone()),
                        "ffn_down_exps.weight" => layer.moe_packed_experts.2 = Some(name.clone()),
                        "mlp.shared_expert.gate_proj.weight" | "ffn_gate_shexp.weight" => layer.moe_shared_expert.0 = Some(name.clone()),
                        "mlp.shared_expert.up_proj.weight" | "ffn_up_shexp.weight" => layer.moe_shared_expert.1 = Some(name.clone()),
                        "mlp.shared_expert.down_proj.weight" | "ffn_down_shexp.weight" => layer.moe_shared_expert.2 = Some(name.clone()),
                        "mlp.shared_expert_gate.weight" | "ffn_gate_inp_shexp.weight" => layer.moe_shared_expert_gate = Some(name.clone()),
                        _ => {
                            // Parse per-expert MoE weights:
                            //   mlp.experts.<id>.{gate_proj,up_proj,down_proj}.weight
                            //   block_sparse_moe.experts.<id>.{w1,w3,w2}.weight
                            let expert_rest = suffix
                                .strip_prefix("mlp.experts.")
                                .or_else(|| suffix.strip_prefix("block_sparse_moe.experts."));
                            let mut handled_moe = false;
                            if let Some(rest) = expert_rest {
                                let mut sp = rest.splitn(2, '.');
                                if let (Some(id_s), Some(proj)) = (sp.next(), sp.next()) {
                                    if let Ok(eid) = id_s.parse::<usize>() {
                                        let entry = layer.moe_experts.entry(eid).or_insert((None, None, None));
                                        match proj {
                                            "gate_proj.weight" | "w1.weight" => { entry.0 = Some(name.clone()); handled_moe = true; }
                                            "up_proj.weight" | "w3.weight" => { entry.1 = Some(name.clone()); handled_moe = true; }
                                            "down_proj.weight" | "w2.weight" => { entry.2 = Some(name.clone()); handled_moe = true; }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            if !handled_moe && suffix.ends_with(".weight") {
                                *unrecognized.entry(suffix.to_string()).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    if per_layer_token_embd.is_none() && per_layer_model_proj.is_some() {
        per_layer_token_embd = embed_tokens.clone();
    }

    let mut layers: Vec<LayerTensors> = layer_map.into_values().collect();
    layers.sort_by_key(|l| l.index);
    for layer in &mut layers {
        if layer.input_layernorm.is_none() && layer.post_ffw_norm.is_some() {
            // Pure post-norm architecture (e.g. OLMo-2 / OLMo-3): there is no pre-attn
            // norm and no pre-MLP norm; HF's `post_attention_layernorm` IS the post-attn
            // residual-branch norm (paired with `post_feedforward_layernorm`).
            if layer.post_attention_norm.is_none() && layer.post_attention_layernorm.is_some() {
                layer.post_attention_norm = layer.post_attention_layernorm.take();
                layer.post_attention_norm_bias = layer.post_attention_layernorm_bias.take();
            }
        } else if layer.post_attention_layernorm.is_none()
            && layer.post_attention_norm.is_some()
            && layer.post_ffw_norm.is_none()
        {
            // GGUF pre-norm checkpoints without `ffn_norm.weight` (e.g. Qwen 3.5) store
            // the pre-MLP norm as `post_attention_norm.weight`; promote it structurally.
            layer.post_attention_layernorm = layer.post_attention_norm.take();
            layer.post_attention_layernorm_bias = layer.post_attention_norm_bias.take();
        }
    }

    // A suffix recurring across at least half the layers is systematic, not
    // a one-off/optional extra - real, independent (weight-derived, not
    // config-derived) evidence that this checkpoint needs an architecture
    // this graph builder doesn't implement. Fail now, naming exactly what
    // was found, instead of silently dropping these tensors and surfacing a
    // confusing downstream error (or worse, silently wrong output) later.
    let half_layers = (layers.len() / 2).max(1);
    let systematic: Vec<(&String, &usize)> = unrecognized.iter()
        .filter(|(_, &count)| count >= half_layers)
        .collect();
    if !systematic.is_empty() && !layers.is_empty() {
        let mut names: Vec<String> = systematic.iter()
            .map(|(suffix, count)| format!("{suffix} ({count}/{} layers)", layers.len()))
            .collect();
        names.sort();
        return Err(anyhow!(
            "this checkpoint has per-layer weight tensor(s) this graph builder does not \
             recognize, repeated systematically across layers: {} - this looks like an \
             architecture (or a per-layer mixing scheme) llm-rs does not support yet, not a \
             naming-convention gap this loader can paper over",
            names.join(", "),
        ));
    }

    info!("Scanned tensors: found {} layers", layers.len());
    Ok(TensorGroupMap {
        embed_tokens,
        final_norm,
        final_norm_bias,
        lm_head,
        per_layer_token_embd,
        per_layer_model_proj,
        per_layer_proj_norm,
        layers,
    })
}
