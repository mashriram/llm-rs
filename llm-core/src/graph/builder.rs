use crate::types::ModelMeta;
use crate::graph::scan::TensorGroupMap;
use crate::graph::ops::{ComputeGraph, Operator};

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
        let pre_norm_out = format!("layer_{}_pre_norm", l_idx);
        
        // Input Norm
        let norm_weight = layer.input_layernorm.clone().unwrap_or_else(|| {
            format!("model.layers.{}.input_layernorm.weight", l_idx)
        });
        graph.add_op(Operator::RMSNorm {
            input: layer_input.clone(),
            weight: norm_weight,
            output: pre_norm_out.clone(),
            eps: meta.rms_norm_eps,
        });

        // Purely weight-driven layer composition: supports standard dual-block
        // layers (Attention/DeltaNet + MLP/MoE) AND single-block heterogeneous
        // layers (Mamba-2-only, MLP-only, Attention-only — e.g. Nemotron-H / Jamba).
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
        let has_attn = layer.q_proj.is_some();
        let has_mixer = is_gated_deltanet || is_mamba2 || has_attn;
        let has_mlp = layer.moe_router.is_some()
            || layer.gate_proj.is_some()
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
            graph.add_op(Operator::RMSNorm {
                input: o_out,
                weight: post_attn_norm_w.clone(),
                output: out.clone(),
                eps: meta.rms_norm_eps,
            });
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

        // Post-Attention Norm (for MLP-only layers without a mixer, reuse `pre_norm_out`!)
        let post_norm_out = if !has_mixer && layer.post_attention_layernorm.is_none() {
            pre_norm_out
        } else {
            let out = format!("layer_{}_post_norm", l_idx);
            let post_norm_w = layer.post_attention_layernorm.clone().unwrap_or_else(|| {
                format!("model.layers.{}.post_attention_layernorm.weight", l_idx)
            });
            graph.add_op(Operator::RMSNorm {
                input: post_attn.clone(),
                weight: post_norm_w,
                output: out.clone(),
                eps: meta.rms_norm_eps,
            });
            out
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
            graph.add_op(Operator::RMSNorm {
                input: mlp_out,
                weight: post_ffw_norm_w.clone(),
                output: out.clone(),
                eps: meta.rms_norm_eps,
            });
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
    graph.add_op(Operator::RMSNorm {
        input: current_hidden,
        weight: final_norm_w,
        output: "final_norm_out".to_string(),
        eps: meta.rms_norm_eps,
    });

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
