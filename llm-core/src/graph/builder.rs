use crate::types::ModelMeta;
use crate::graph::scan::TensorGroupMap;
use crate::graph::ops::{ComputeGraph, Operator};

/// Emit `LayerNorm` when a norm bias tensor is present (GPT-2, StarCoder2, Phi-2,
/// OLMo-1, Falcon), or `RMSNorm` when bias-free (Llama, Qwen, Gemma, OLMo-2/3, Mistral).
fn emit_norm(
    graph: &mut ComputeGraph,
    input: String,
    weight: String,
    bias: Option<String>,
    output: String,
    eps: f32,
) {
    if bias.is_some() {
        graph.add_op(Operator::LayerNorm {
            input,
            weight: Some(weight),
            bias,
            output,
            eps,
        });
    } else {
        graph.add_op(Operator::RMSNorm {
            input,
            weight,
            output,
            eps,
        });
    }
}

pub fn build_graph(meta: &ModelMeta, group: &TensorGroupMap) -> ComputeGraph {
    let mut graph = ComputeGraph::new();

    // 1. Text embedding
    let embed_weight = group.embed_tokens.clone().unwrap_or_else(|| "model.embed_tokens.weight".to_string());
    graph.add_op(Operator::Embed {
        input_ids: "input_ids".to_string(),
        weight: embed_weight.clone(),
        output: "text_embeddings".to_string(),
    });

    let mut current_hidden = "text_embeddings".to_string();

    // Models with per-layer embeddings (Gemma-4) scale text embeddings BEFORE
    // splicing multimodal embeddings (their projectors output post-scale
    // embeddings). Models with µP embedding_multiplier (Granite Vision / LLaVA)
    // scale the full spliced `inputs_embeds` AFTER splicing.
    let scale_before_splice = meta.ple_dim.is_some();
    if scale_before_splice {
        if let Some(scale) = meta.embed_scale {
            let scaled_out = format!("{}_scaled", current_hidden);
            graph.add_op(Operator::Scale {
                input: current_hidden,
                scale,
                output: scaled_out.clone(),
            });
            current_hidden = scaled_out;
        }
    }

    if meta.has_vision_encoder {
        graph.add_op(Operator::VisualEmbed {
            pixel_values: "pixel_values".to_string(),
            output: "visual_embeddings".to_string(),
        });
        graph.add_op(Operator::SpliceTensors {
            text_embeds: current_hidden.clone(),
            visual_embeds: "visual_embeddings".to_string(),
            output: "spliced_visual_embeddings".to_string(),
        });
        current_hidden = "spliced_visual_embeddings".to_string();
    }

    if meta.has_audio_encoder {
        graph.add_op(Operator::AudioEmbed {
            audio_values: "audio_values".to_string(),
            output: "audio_embeddings".to_string(),
        });
        graph.add_op(Operator::SpliceAudioTensors {
            text_embeds: current_hidden.clone(),
            audio_embeds: "audio_embeddings".to_string(),
            output: "spliced_audio_embeddings".to_string(),
        });
        current_hidden = "spliced_audio_embeddings".to_string();
    }

    if !scale_before_splice {
        if let Some(scale) = meta.embed_scale {
            let scaled_out = format!("{}_scaled", current_hidden);
            graph.add_op(Operator::Scale {
                input: current_hidden,
                scale,
                output: scaled_out.clone(),
            });
            current_hidden = scaled_out;
        }
    }

    let has_ple = meta.ple_dim.is_some()
        && group.per_layer_token_embd.is_some()
        && group.per_layer_model_proj.is_some()
        && group.per_layer_proj_norm.is_some();

    if has_ple {
        graph.add_op(Operator::PleInput {
            input_ids: "input_ids".to_string(),
            text_embeddings: current_hidden.clone(),
            per_layer_token_embd: group.per_layer_token_embd.clone()
                .expect("invariant: has_ple is true only when per_layer_token_embd is Some — see has_ple guard above"),
            per_layer_model_proj: group.per_layer_model_proj.clone()
                .expect("invariant: has_ple is true only when per_layer_model_proj is Some — see has_ple guard above"),
            per_layer_proj_norm: group.per_layer_proj_norm.clone()
                .expect("invariant: has_ple is true only when per_layer_proj_norm is Some — see has_ple guard above"),
            output: "per_layer_combined".to_string(),
        });
    }

    // 2. Decode layers
    for layer in &group.layers {
        let l_idx = layer.index;
        let layer_input = current_hidden.clone();
        // Input Norm: optional — pure post-norm models (e.g. OLMo-2 / OLMo-3)
        // omit `input_layernorm` and normalize the attention branch output instead.
        let pre_norm_out = if let Some(norm_weight) = &layer.input_layernorm {
            let out = format!("layer_{}_pre_norm", l_idx);
            emit_norm(
                &mut graph,
                layer_input.clone(),
                norm_weight.clone(),
                layer.input_layernorm_bias.clone(),
                out.clone(),
                meta.rms_norm_eps,
            );
            out
        } else {
            layer_input.clone()
        };

        // Purely weight-driven layer composition: supports standard dual-block
        // layers (Attention/DeltaNet + MLP/MoE), fused QKV / fused gate_up (Phi-3/4,
        // Falcon, InternLM2, OLMo-1), pure post-norm (OLMo-2/3), AND single-block
        // heterogeneous layers (Mamba-2-only, MLP-only, Attention-only — Nemotron-H / Jamba).
        let is_gated_deltanet = layer.attn_qkv.is_some()
            && layer.attn_gate.is_some()
            && layer.ssm_conv1d.is_some()
            && layer.ssm_a.is_some()
            && layer.ssm_alpha.is_some()
            && layer.ssm_beta.is_some()
            && layer.ssm_norm.is_some()
            && layer.ssm_out.is_some();
        let is_mamba2 = layer.ssm_in.is_some()
            && layer.ssm_conv1d.is_some()
            && layer.ssm_a.is_some()
            && layer.ssm_d.is_some()
            && layer.ssm_norm.is_some()
            && layer.ssm_out.is_some();
        let has_fused_qkv_attn = !is_gated_deltanet
            && !is_mamba2
            && layer.q_proj.is_none()
            && layer.attn_qkv.is_some();
        let has_attn = layer.q_proj.is_some() || has_fused_qkv_attn;
        let has_mixer = is_gated_deltanet || is_mamba2 || has_attn;
        let has_mlp = layer.moe_router.is_some()
            || layer.gate_proj.is_some()
            || layer.gate_up_proj.is_some()
            || layer.up_proj.is_some()
            || layer.down_proj.is_some();

        let post_attn = if has_mixer {
            let o_out = format!("layer_{}_o_proj", l_idx);
            if let (
                Some(qkv_w),
                Some(gate_w),
                Some(conv_w),
                Some(ssm_a_w),
                Some(alpha_w),
                Some(beta_w),
                Some(norm_w),
                Some(out_w),
            ) = (
                &layer.attn_qkv,
                &layer.attn_gate,
                &layer.ssm_conv1d,
                &layer.ssm_a,
                &layer.ssm_alpha,
                &layer.ssm_beta,
                &layer.ssm_norm,
                &layer.ssm_out,
            ) {
                graph.add_op(Operator::GatedDeltaNet {
                    input: pre_norm_out.clone(),
                    qkv_weight: qkv_w.clone(),
                    gate_weight: gate_w.clone(),
                    conv1d_weight: conv_w.clone(),
                    ssm_a: ssm_a_w.clone(),
                    dt_bias: layer.ssm_dt_bias.clone(),
                    alpha_weight: alpha_w.clone(),
                    beta_weight: beta_w.clone(),
                    norm_weight: norm_w.clone(),
                    out_weight: out_w.clone(),
                    layer_idx: l_idx,
                    eps: meta.rms_norm_eps,
                    output: o_out.clone(),
                });
            } else if let (
                Some(ssm_in_w),
                Some(conv_w),
                Some(ssm_a_w),
                Some(ssm_d_w),
                Some(norm_w),
                Some(out_w),
            ) = (
                &layer.ssm_in,
                &layer.ssm_conv1d,
                &layer.ssm_a,
                &layer.ssm_d,
                &layer.ssm_norm,
                &layer.ssm_out,
            ) {
                graph.add_op(Operator::Mamba2 {
                    input: pre_norm_out.clone(),
                    ssm_in_weight: ssm_in_w.clone(),
                    conv1d_weight: conv_w.clone(),
                    conv1d_bias: layer.ssm_conv1d_bias.clone(),
                    ssm_a: ssm_a_w.clone(),
                    ssm_d: ssm_d_w.clone(),
                    dt_bias: layer.ssm_dt_bias.clone(),
                    norm_weight: norm_w.clone(),
                    out_weight: out_w.clone(),
                    layer_idx: l_idx,
                    eps: meta.rms_norm_eps,
                    output: o_out.clone(),
                });
            } else {
            // QKV projections
            let is_shared = meta.is_kv_shared(l_idx);

            let q_raw = format!("layer_{}_q_proj_raw", l_idx);
            let q_out = format!("layer_{}_q_proj", l_idx);
            let q_gate = format!("layer_{}_q_gate", l_idx);
            let k_out = format!("layer_{}_k_proj", l_idx);
            let v_out = format!("layer_{}_v_proj", l_idx);

            if let (true, Some(qkv_w)) = (has_fused_qkv_attn, &layer.attn_qkv) {
                // Fused QKV projection (Phi-3/4, InternLM2, Falcon, OLMo-1):
                // [B, S, (n_heads + 2*n_kv_heads) * head_dim] -> slice Q, K, V.
                let qkv_fused = format!("layer_{}_qkv_fused", l_idx);
                let l_head_dim = meta.get_head_dim(l_idx);
                let q_dim = meta.n_heads * l_head_dim;
                let kv_dim = meta.n_kv_heads * l_head_dim;
                graph.add_op(Operator::MatMul {
                    input: pre_norm_out.clone(),
                    weight: qkv_w.clone(),
                    bias: layer.attn_qkv_bias.clone(),
                    output: qkv_fused.clone(),
                });
                graph.add_op(Operator::Slice {
                    input: qkv_fused.clone(),
                    dim: 2,
                    start: 0,
                    len: q_dim,
                    output: q_out.clone(),
                });
                if !is_shared {
                    graph.add_op(Operator::Slice {
                        input: qkv_fused.clone(),
                        dim: 2,
                        start: q_dim,
                        len: kv_dim,
                        output: k_out.clone(),
                    });
                    graph.add_op(Operator::Slice {
                        input: qkv_fused,
                        dim: 2,
                        start: q_dim + kv_dim,
                        len: kv_dim,
                        output: v_out.clone(),
                    });
                }
            } else {
                let q_proj_w = layer.q_proj.clone().unwrap_or_else(|| format!("model.layers.{}.self_attn.q_proj.weight", l_idx));
                graph.add_op(Operator::MatMul {
                    input: pre_norm_out.clone(),
                    weight: q_proj_w,
                    bias: layer.q_bias.clone(),
                    output: q_raw.clone(),
                });
                graph.add_op(Operator::ExtractQGate {
                    input: q_raw,
                    output_q: q_out.clone(),
                    output_gate: q_gate,
                    layer_idx: l_idx,
                });

                if !is_shared {
                    let k_proj_w = layer.k_proj.clone().unwrap_or_else(|| format!("model.layers.{}.self_attn.k_proj.weight", l_idx));
                    let v_proj_w = layer.v_proj.clone().unwrap_or_else(|| format!("model.layers.{}.self_attn.v_proj.weight", l_idx));

                    graph.add_op(Operator::MatMul {
                        input: pre_norm_out.clone(),
                        weight: k_proj_w,
                        bias: layer.k_bias.clone(),
                        output: k_out.clone(),
                    });
                    graph.add_op(Operator::MatMul {
                        input: pre_norm_out.clone(),
                        weight: v_proj_w,
                        bias: layer.v_bias.clone(),
                        output: v_out.clone(),
                    });
                }
            }

            // Apply QK Norms if present (e.g. Qwen3-VL / Qwen3.5 / Gemma)
            let q_post_norm = if let Some(q_norm_w) = &layer.q_norm {
                let out = format!("layer_{}_q_normed", l_idx);
                graph.add_op(Operator::RMSNorm {
                    input: q_out,
                    weight: q_norm_w.clone(),
                    output: out.clone(),
                    eps: meta.rms_norm_eps,
                });
                out
            } else {
                q_out
            };

            let k_post_norm = if !is_shared {
                if let Some(k_norm_w) = &layer.k_norm {
                    let out = format!("layer_{}_k_normed", l_idx);
                    graph.add_op(Operator::RMSNorm {
                        input: k_out,
                        weight: k_norm_w.clone(),
                        output: out.clone(),
                        eps: meta.rms_norm_eps,
                    });
                    out
                } else {
                    k_out
                }
            } else {
                "".to_string()
            };

            // Rotary Position Embedding
            let q_rope = format!("layer_{}_q_rope", l_idx);
            let k_rope = format!("layer_{}_k_rope", l_idx);
            
            let skip_rope = if l_idx < meta.no_rope_layers.len() {
                meta.no_rope_layers[l_idx]
            } else {
                false
            };

            if is_shared {
                if skip_rope {
                    graph.add_op(Operator::RopeQ {
                        q: q_post_norm,
                        output_q: q_rope.clone(),
                        layer_idx: l_idx,
                        rope_theta: 0.0,
                    });
                } else {
                    graph.add_op(Operator::RopeQ {
                        q: q_post_norm,
                        output_q: q_rope.clone(),
                        layer_idx: l_idx,
                        rope_theta: meta.get_rope_theta(l_idx),
                    });
                }
            } else {
                if skip_rope {
                    graph.add_op(Operator::RopeSkip {
                        q: q_post_norm,
                        k: k_post_norm,
                        output_q: q_rope.clone(),
                        output_k: k_rope.clone(),
                    });
                } else {
                    graph.add_op(Operator::Rope {
                        q: q_post_norm,
                        k: k_post_norm,
                        output_q: q_rope.clone(),
                        output_k: k_rope.clone(),
                        layer_idx: l_idx,
                        rope_theta: meta.get_rope_theta(l_idx),
                    });
                }
            }

            // Paged Attention
            let attn_out = format!("layer_{}_attn_out", l_idx);
            graph.add_op(Operator::PagedAttention {
                q: q_rope,
                k: k_rope,
                v: v_out,
                output: attn_out.clone(),
                layer_idx: l_idx,
                n_heads: meta.n_heads,
                n_kv_heads: meta.n_kv_heads,
                head_dim: meta.head_dim,
                mask_inputs: Vec::new(),
            });

            // Attention Output projection
            let o_proj_w = layer.o_proj.clone().unwrap_or_else(|| format!("model.layers.{}.self_attn.o_proj.weight", l_idx));
            graph.add_op(Operator::MatMul {
                input: attn_out,
                weight: o_proj_w,
                bias: layer.o_bias.clone(),
                output: o_out.clone(),
            });
        }

        let o_out_normed = if let Some(post_attn_norm_w) = &layer.post_attention_norm {
            let out = format!("layer_{}_o_proj_normed", l_idx);
            emit_norm(
                &mut graph,
                o_out,
                post_attn_norm_w.clone(),
                layer.post_attention_norm_bias.clone(),
                out.clone(),
                meta.rms_norm_eps,
            );
            out
        } else {
            o_out
        };

        let o_to_add = if let Some(res_scale) = meta.residual_scale {
            let out = format!("layer_{}_o_res_scaled", l_idx);
            graph.add_op(Operator::Scale {
                input: o_out_normed,
                scale: res_scale,
                output: out.clone(),
            });
            out
        } else {
            o_out_normed
        };

        // Residual Add (only when this layer actually had a mixer/attention block)
        let post_attn_name = format!("layer_{}_post_attn", l_idx);
        graph.add_op(Operator::Add {
            lhs: layer_input.clone(),
            rhs: o_to_add,
            output: post_attn_name.clone(),
        });
        post_attn_name
        } else {
            layer_input.clone()
        };

        if !has_mlp {
            current_hidden = post_attn;
            continue;
        }

        // Pre-MLP Norm: optional — pure post-norm models (e.g. OLMo-2 / OLMo-3)
        // omit pre-MLP norm and normalize the MLP output instead (`post_ffw_norm`).
        let post_norm_out = if let Some(post_norm_w) = &layer.post_attention_layernorm {
            let out = format!("layer_{}_post_norm", l_idx);
            emit_norm(
                &mut graph,
                post_attn.clone(),
                post_norm_w.clone(),
                layer.post_attention_layernorm_bias.clone(),
                out.clone(),
                meta.rms_norm_eps,
            );
            out
        } else if !has_mixer {
            pre_norm_out
        } else {
            post_attn.clone()
        };

        // MLP Block (Sparse MoE vs Gated MLP vs Non-Gated MLP)
        let mlp_out = format!("layer_{}_mlp_out", l_idx);
        let down_proj_w = layer.down_proj.clone().unwrap_or_else(|| format!("model.layers.{}.mlp.down_proj.weight", l_idx));

        let has_packed_moe = layer.moe_packed_experts.0.is_some()
            && layer.moe_packed_experts.1.is_some()
            && layer.moe_packed_experts.2.is_some();
        if let (Some(router_w), true) = (&layer.moe_router, !layer.moe_experts.is_empty() || has_packed_moe) {
            let experts: Vec<crate::backends::moe::MoeExpertWeights> = layer
                .moe_experts
                .values()
                .filter_map(|(g, u, d)| {
                    Some(crate::backends::moe::MoeExpertWeights {
                        gate_proj: g.clone()?,
                        up_proj: u.clone()?,
                        down_proj: d.clone()?,
                    })
                })
                .collect();
            let packed_experts = match &layer.moe_packed_experts {
                (Some(g), Some(u), Some(d)) => Some(crate::backends::moe::PackedMoeExperts {
                    gate_exps: g.clone(),
                    up_exps: u.clone(),
                    down_exps: d.clone(),
                    shared_expert_gate: layer.moe_shared_expert_gate.clone(),
                }),
                _ => None,
            };
            let shared_expert = match &layer.moe_shared_expert {
                (Some(g), Some(u), Some(d)) => Some(crate::backends::moe::MoeExpertWeights {
                    gate_proj: g.clone(),
                    up_proj: u.clone(),
                    down_proj: d.clone(),
                }),
                _ => None,
            };
            let top_k = meta
                .num_experts_per_tok
                .unwrap_or_else(|| if !experts.is_empty() { experts.len().min(2) } else { 4 })
                .max(1);
            graph.add_op(Operator::MoE {
                input: post_norm_out,
                router_weight: router_w.clone(),
                experts,
                packed_experts,
                shared_expert,
                shared_expert_gate: layer.moe_shared_expert_gate.clone(),
                top_k,
                norm_topk_prob: meta.norm_topk_prob,
                act: meta.hidden_act,
                output: mlp_out.clone(),
            });
        } else if let Some(gate_proj_w) = &layer.gate_proj {
            // Gated MLP (SwiGLU)
            let gate_out = format!("layer_{}_gate_proj", l_idx);
            let up_out = format!("layer_{}_up_proj", l_idx);
            let act_out = format!("layer_{}_act", l_idx);
            let mlp_inter = format!("layer_{}_mlp_inter", l_idx);

            let up_proj_w = layer.up_proj.clone().unwrap_or_else(|| format!("model.layers.{}.mlp.up_proj.weight", l_idx));

            graph.add_op(Operator::MatMul {
                input: post_norm_out.clone(),
                weight: gate_proj_w.clone(),
                bias: layer.gate_bias.clone(),
                output: gate_out.clone(),
            });
            graph.add_op(Operator::MatMul {
                input: post_norm_out,
                weight: up_proj_w,
                bias: layer.up_bias.clone(),
                output: up_out.clone(),
            });
            graph.add_op(Operator::Activation {
                input: gate_out,
                output: act_out.clone(),
                act: meta.hidden_act,
            });
            graph.add_op(Operator::Mul {
                lhs: act_out,
                rhs: up_out,
                output: mlp_inter.clone(),
            });
            graph.add_op(Operator::MatMul {
                input: mlp_inter,
                weight: down_proj_w,
                bias: layer.down_bias.clone(),
                output: mlp_out.clone(),
            });
        } else if let Some(gate_up_w) = &layer.gate_up_proj {
            // Fused Gate+Up Gated MLP (Phi-3/4, OLMo-1 fused): [B, S, 2*intermediate] -> slice
            let fused_out = format!("layer_{}_gate_up_fused", l_idx);
            let gate_out = format!("layer_{}_gate_proj", l_idx);
            let up_out = format!("layer_{}_up_proj", l_idx);
            let act_out = format!("layer_{}_act", l_idx);
            let mlp_inter = format!("layer_{}_mlp_inter", l_idx);
            let inter = meta.intermediate_dim;

            graph.add_op(Operator::MatMul {
                input: post_norm_out,
                weight: gate_up_w.clone(),
                bias: layer.gate_up_bias.clone(),
                output: fused_out.clone(),
            });
            graph.add_op(Operator::Slice {
                input: fused_out.clone(),
                dim: 2,
                start: 0,
                len: inter,
                output: gate_out.clone(),
            });
            graph.add_op(Operator::Slice {
                input: fused_out,
                dim: 2,
                start: inter,
                len: inter,
                output: up_out.clone(),
            });
            graph.add_op(Operator::Activation {
                input: gate_out,
                output: act_out.clone(),
                act: meta.hidden_act,
            });
            graph.add_op(Operator::Mul {
                lhs: act_out,
                rhs: up_out,
                output: mlp_inter.clone(),
            });
            graph.add_op(Operator::MatMul {
                input: mlp_inter,
                weight: down_proj_w,
                bias: layer.down_bias.clone(),
                output: mlp_out.clone(),
            });
        } else {
            // Non-Gated MLP
            let up_out = format!("layer_{}_up_proj", l_idx);
            let act_out = format!("layer_{}_act", l_idx);
            let up_proj_w = layer.up_proj.clone().unwrap_or_else(|| format!("model.layers.{}.mlp.up_proj.weight", l_idx));

            graph.add_op(Operator::MatMul {
                input: post_norm_out,
                weight: up_proj_w,
                bias: layer.up_bias.clone(),
                output: up_out.clone(),
            });
            graph.add_op(Operator::Activation {
                input: up_out,
                output: act_out.clone(),
                act: meta.hidden_act,
            });
            graph.add_op(Operator::MatMul {
                input: act_out,
                weight: down_proj_w,
                bias: layer.down_bias.clone(),
                output: mlp_out.clone(),
            });
        }

        let mlp_out_normed = if let Some(post_ffw_norm_w) = &layer.post_ffw_norm {
            let out = format!("layer_{}_mlp_out_normed", l_idx);
            emit_norm(
                &mut graph,
                mlp_out,
                post_ffw_norm_w.clone(),
                layer.post_ffw_norm_bias.clone(),
                out.clone(),
                meta.rms_norm_eps,
            );
            out
        } else {
            mlp_out
        };

        // Residual Add
        let mlp_to_add = if let Some(scale_w) = &layer.layer_output_scale {
            if meta.ple_dim.is_some() {
                mlp_out_normed
            } else {
                let scaled_out = format!("layer_{}_mlp_scaled", l_idx);
                graph.add_op(Operator::TensorScale {
                    input: mlp_out_normed,
                    scale_tensor: scale_w.clone(),
                    output: scaled_out.clone(),
                });
                scaled_out
            }
        } else {
            mlp_out_normed
        };

        let mlp_to_add = if let Some(res_scale) = meta.residual_scale {
            let out = format!("layer_{}_mlp_res_scaled", l_idx);
            graph.add_op(Operator::Scale {
                input: mlp_to_add,
                scale: res_scale,
                output: out.clone(),
            });
            out
        } else {
            mlp_to_add
        };

        let mut layer_output = format!("layer_{}_out", l_idx);
        graph.add_op(Operator::Add {
            lhs: post_attn,
            rhs: mlp_to_add,
            output: layer_output.clone(),
        });

        if has_ple {
            if let (Some(gate_w), Some(proj_w), Some(norm_w)) = (
                &layer.per_layer_input_gate,
                &layer.per_layer_projection,
                &layer.post_per_layer_input_norm,
            ) {
                let ple_out = format!("layer_{}_ple_out", l_idx);
                graph.add_op(Operator::PleLayer {
                    input: layer_output.clone(),
                    per_layer_input: "per_layer_combined".to_string(),
                    layer_idx: l_idx,
                    per_layer_input_gate: gate_w.clone(),
                    per_layer_projection: proj_w.clone(),
                    post_per_layer_input_norm: norm_w.clone(),
                    output: ple_out.clone(),
                });
                layer_output = ple_out;
            }
        }

        if meta.ple_dim.is_some() {
            if let Some(scale_w) = &layer.layer_output_scale {
                let scaled_out = format!("layer_{}_out_scaled", l_idx);
                graph.add_op(Operator::TensorScale {
                    input: layer_output.clone(),
                    scale_tensor: scale_w.clone(),
                    output: scaled_out.clone(),
                });
                layer_output = scaled_out;
            }
        }

        if meta.has_vision_encoder {
            if let Some(ds_flags) = &meta.is_deepstack_layers {
                if ds_flags.get(l_idx).copied().unwrap_or(false) {
                    let fused_out = format!("layer_{}_fused", l_idx);
                    graph.add_op(Operator::DeepStackFuse {
                        input: layer_output.clone(),
                        layer_idx: l_idx,
                        output: fused_out.clone(),
                    });
                    layer_output = fused_out;
                }
            }
        }

        current_hidden = layer_output;
    }

    // 3. Final norm
    let final_norm_w = group.final_norm.clone().unwrap_or_else(|| "model.norm.weight".to_string());
    emit_norm(
        &mut graph,
        current_hidden,
        final_norm_w,
        group.final_norm_bias.clone(),
        "final_norm_out".to_string(),
        meta.rms_norm_eps,
    );

    // 4. LM Head
    // For tied embeddings, the lm_head uses the same matrix as embed_tokens but we register
    // a separate "lm_head.weight" entry (CUDA QMatMul) to avoid CPU→GPU transfer every decode step.
    // For non-tied models, use the explicit lm_head weight if present, else fall back to embed_weight.
    let lm_head_w = if meta.tie_word_embeddings {
        // "lm_head.weight" is loaded onto CUDA as a QMatMul in candle.rs for tied-embedding models.
        // If it doesn't exist (e.g. explicit_dequantize mode), fall back to embed_weight.
        "lm_head.weight".to_string()
    } else {
        group.lm_head.clone().unwrap_or(embed_weight)
    };
    let needs_logit_post = meta.logit_scale.is_some() || meta.final_logit_softcapping.is_some();
    let mut cur_logits = if needs_logit_post {
        "raw_logits".to_string()
    } else {
        "logits".to_string()
    };
    graph.add_op(Operator::MatMul {
        input: "final_norm_out".to_string(),
        weight: lm_head_w,
        bias: None,
        output: cur_logits.clone(),
    });

    if let Some(scale) = meta.logit_scale {
        let next = if meta.final_logit_softcapping.is_some() {
            "scaled_logits".to_string()
        } else {
            "logits".to_string()
        };
        graph.add_op(Operator::Scale {
            input: cur_logits,
            scale,
            output: next.clone(),
        });
        cur_logits = next;
    }

    if let Some(cap) = meta.final_logit_softcapping {
        graph.add_op(Operator::Softcap {
            input: cur_logits,
            output: "logits".to_string(),
            cap,
        });
    }

    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::scan::scan_tensors;
    use crate::types::{HiddenAct, WeightDtype};

    fn dummy_meta(arch: &str) -> ModelMeta {
        ModelMeta {
            vocab_size: 32000,
            hidden_dim: 2048,
            n_layers: 1,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 128,
            intermediate_dim: 5504,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            weight_dtype: WeightDtype::F16,
            rms_norm_eps: 1e-5,
            tie_word_embeddings: false,
            hidden_act: HiddenAct::SiLU,
            no_rope_layers: vec![false],
            has_vision_encoder: false,
            vision_hidden_dim: None,
            vision_patch_size: None,
            vision_image_size: None,
            vision_num_layers: None,
            vision_num_heads: None,
            vision_projection_dim: None,
            spatial_merge_size: None,
            is_deepstack_layers: None,
            projector_type: None,
            has_audio_encoder: false,
            audio_hidden_dim: None,
            audio_block_count: None,
            audio_embedding_length: None,
            audio_num_mel_bins: None,
            shared_kv_layers: None,
            sliding_window_pattern: None,
            sliding_window: None,
            key_length: None,
            key_length_swa: None,
            rope_theta_swa: None,
            final_logit_softcapping: None,
            is_gemma: false,
            ple_dim: None,
            embed_scale: None,
            residual_scale: None,
            attention_scale: None,
            logit_scale: None,
            num_experts_per_tok: None,
            norm_topk_prob: true,
            arch: arch.to_string(),
            chat_template: None,
            eos_token_str: None,
            bos_token_str: None,
            add_bos_token: false,
            bos_token_id: None,
            traced_attention: Vec::new(),
            image_sizing: None,
            audio_token_count: None,
            audio_tokens_follow_length: false,
            image_off: None,
            audio_off: None,
        }
    }

    #[test]
    fn olmo2_hf_pure_post_norm_and_qk_norm() {
        let names: Vec<String> = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.post_feedforward_layernorm.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let group = scan_tensors(&names).unwrap();
        assert!(group.layers[0].input_layernorm.is_none());
        assert!(group.layers[0].post_attention_layernorm.is_none());
        assert_eq!(
            group.layers[0].post_attention_norm.as_deref(),
            Some("model.layers.0.post_attention_layernorm.weight")
        );
        assert_eq!(
            group.layers[0].post_ffw_norm.as_deref(),
            Some("model.layers.0.post_feedforward_layernorm.weight")
        );
        let g = build_graph(&dummy_meta("olmo2"), &group);
        // Must NOT synthesize missing `input_layernorm` or pre-MLP norm
        let has_pre_norm = g.ops.iter().any(|op| matches!(op, Operator::RMSNorm { output, .. } if output == "layer_0_pre_norm" || output == "layer_0_post_norm"));
        assert!(!has_pre_norm, "OLMo-2 pure post-norm must not emit pre-attn or pre-MLP norms");
        let has_post_attn_norm = g.ops.iter().any(|op| matches!(op, Operator::RMSNorm { output, .. } if output == "layer_0_o_proj_normed"));
        let has_post_ffw_norm = g.ops.iter().any(|op| matches!(op, Operator::RMSNorm { output, .. } if output == "layer_0_mlp_out_normed"));
        assert!(has_post_attn_norm && has_post_ffw_norm);
    }

    #[test]
    fn olmo2_gguf_pure_post_norm() {
        let names: Vec<String> = [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.post_attention_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.0.post_ffw_norm.weight",
            "output_norm.weight",
            "output.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let group = scan_tensors(&names).unwrap();
        assert!(group.layers[0].input_layernorm.is_none());
        assert!(group.layers[0].post_attention_layernorm.is_none());
        assert!(group.layers[0].post_attention_norm.is_some());
        assert!(group.layers[0].post_ffw_norm.is_some());
    }

    #[test]
    fn phi3_fused_qkv_and_gate_up() {
        let names: Vec<String> = [
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight",
            "lm_head.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let group = scan_tensors(&names).unwrap();
        let g = build_graph(&dummy_meta("phi3"), &group);
        let slices: Vec<&str> = g.ops.iter().filter_map(|op| match op {
            Operator::Slice { output, .. } => Some(output.as_str()),
            _ => None,
        }).collect();
        assert!(slices.contains(&"layer_0_q_proj"));
        assert!(slices.contains(&"layer_0_k_proj"));
        assert!(slices.contains(&"layer_0_v_proj"));
        assert!(slices.contains(&"layer_0_gate_proj"));
        assert!(slices.contains(&"layer_0_up_proj"));
    }

    #[test]
    fn layernorm_with_bias_emits_layernorm_ops() {
        let names: Vec<String> = [
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.input_layernorm.bias",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.post_attention_layernorm.bias",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight",
            "model.norm.bias",
            "lm_head.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let group = scan_tensors(&names).unwrap();
        let g = build_graph(&dummy_meta("starcoder2"), &group);
        let ln_count = g.ops.iter().filter(|op| matches!(op, Operator::LayerNorm { .. })).count();
        assert_eq!(ln_count, 3, "pre-attn, pre-mlp, and final norm should all emit LayerNorm when bias is present");
    }
}
