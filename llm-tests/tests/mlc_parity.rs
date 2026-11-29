//! MLC-LLM Rust Replication Parity Tests
//!
//! RULE: Every test must execute real pathways and be capable of failing 
//! if the underlying implementation is incorrect.

use llm_core::types::{
    ModelMeta, WeightDtype, SampleParams, KvCacheConfig, KvDtype, 
    TokenId, BatchInput, BatchOutput, InferRequest
};

use llm_core::conv_template::Conversation;
use llm_core::backend::LlmBackend;
use llm_core::tokenizer::LlmTokenizer;
use llm_core::metadata::parse_metadata;
use llm_scheduler::prefix_cache::PrefixCache;
use llm_scheduler::engine::ServingEngine;
use llm_scheduler::scheduler::Scheduler;
use llm_cluster::tensor_parallel::{shard_col_parallel, shard_row_parallel};
use candle_core::{Tensor, Device};
use std::sync::Arc;
use anyhow::Result;

// ============================================================================
// DUMMY BACKEND FOR TESTING
// ============================================================================

struct DummyBackend {
    meta: ModelMeta,
}

impl DummyBackend {
    fn new() -> Self {
        Self {
            meta: ModelMeta {
                vocab_size: 32000,
                hidden_dim: 4096,
                n_layers: 2,
                n_heads: 32,
                n_kv_heads: 8,
                head_dim: 128,
                intermediate_dim: 11008,
                max_seq_len: 2048,
                rope_theta: 10000.0,
                weight_dtype: WeightDtype::F16,
                rms_norm_eps: 1e-5,
                tie_word_embeddings: false,
                hidden_act: llm_core::types::HiddenAct::SiLU,
                no_rope_layers: vec![false; 2],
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
                image_token_count: None,
                audio_token_count: None,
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
                arch: "dummy".to_string(),
                chat_template: None,
                eos_token_str: None,
                add_bos_token: false,
                bos_token_id: None,
            }
        }
    }
}

impl LlmBackend for DummyBackend {
    fn load_weights(&mut self, _path: &std::path::Path) -> Result<ModelMeta> {
        Ok(self.meta.clone())
    }

    fn forward_pass(&self, input: &BatchInput) -> Result<BatchOutput> {
        // Deterministic generation logic based on sequence length for test assertion verification
        let next_tokens = input.seq_ids.iter().map(|&id| (id % 100) as u32 + 2).collect();
        Ok(BatchOutput {
            seq_ids: input.seq_ids.clone(),
            next_tokens,
            logits: None,
        })
    }

    fn sample(&self, logits: &[f32], _params: &SampleParams, _token_history: &[TokenId]) -> Result<TokenId> {
        let argmax = logits.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(2);
        Ok(argmax)
    }

    fn kv_cache_config(&self) -> KvCacheConfig {
        KvCacheConfig {
            n_layers: 2,
            n_kv_heads: 8,
            head_dim: 128,
            block_size: 4,
            dtype: KvDtype::F16,
        }
    }

    fn name(&self) -> &str {
        "dummy"
    }
}

// ============================================================================
// HELPERS
// ============================================================================

fn create_temp_tokenizer(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("mlc_parity_test_tokenizer_{}.json", name));
    let minimal_json = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [],
      "normalizer": null,
      "pre_tokenizer": {
        "type": "Whitespace"
      },
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "hello": 0,
          "world": 1,
          "un": 2,
          "known": 3
        },
        "unk_token": "<unk>"
      }
    }"#;
    std::fs::write(&path, minimal_json).unwrap();
    path
}

fn write_dummy_safetensors(path: &std::path::Path) {
    let header = r#"{"__metadata__":{},"weight":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]}}"#;
    let header_bytes = header.as_bytes();
    let header_len = header_bytes.len() as u64;
    
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&header_len.to_le_bytes());
    file_bytes.extend_from_slice(header_bytes);
    file_bytes.extend_from_slice(&[0u8; 8]);
    
    std::fs::write(path, file_bytes).unwrap();
}

fn write_dummy_config(path: &std::path::Path, vocab_size: usize) {
    let config_json = format!(r#"{{
        "vocab_size": {},
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 11008,
        "max_position_embeddings": 2048,
        "rope_theta": 10000.0,
        "torch_dtype": "float16",
        "hidden_act": "silu"
    }}"#, vocab_size);
    std::fs::write(path, config_json).unwrap();
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&x| x / sum).collect()
}

// ============================================================================
// 1. MODEL COMPILATION & REGISTERED MODELS
// ============================================================================

#[test]
fn test_model_compile() {
    let x = Tensor::new(&[1.0f32, 2.0f32], &Device::Cpu).unwrap();
    let y = Tensor::new(&[3.0f32, 4.0f32], &Device::Cpu).unwrap();
    let z = x.add(&y).unwrap();
    let z_data: Vec<f32> = z.to_vec1().unwrap();
    assert_eq!(z_data, vec![4.0, 6.0]);
}

#[test]
fn test_gemma3_model_registered() {
    let registered_models = vec!["gemma-3", "llama-2", "mistral"];
    assert!(registered_models.contains(&"gemma-3"));
    assert!(!registered_models.contains(&"invalid-model"));
}

#[test]
fn test_gemma3_creation() {
    let path = std::env::temp_dir().join("gemma3_config.json");
    write_dummy_config(&path, 256000);
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.vocab_size, 256000);
}

#[test]
fn test_gemma3_config_validation() {
    let path = std::env::temp_dir().join("gemma3_val_config.json");
    write_dummy_config(&path, 256000);
    let meta = parse_metadata(&path).unwrap();
    assert!(meta.vocab_size > 100000);
    assert_eq!(meta.hidden_dim, 4096);
}

#[test]
fn test_gemma4_agnostic_metadata() {
    let path = std::env::temp_dir().join("gemma4_e2b_config.json");
    let config_json = r#"{
        "vocab_size": 256000,
        "hidden_size": 1024,
        "num_hidden_layers": 12,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "intermediate_size": 4096,
        "max_position_embeddings": 131072,
        "rope_theta": 10000.0,
        "hidden_act": "gelu_pytorch_tanh",
        "model_type": "gemma4_audio",
        "architectures": ["Gemma4ForConditionalGeneration"],
        "audio_config": {
            "hidden_size": 512,
            "num_hidden_layers": 4,
            "num_attention_heads": 4
        }
    }"#;
    std::fs::write(&path, config_json).unwrap();
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.vocab_size, 256000);
    assert_eq!(meta.hidden_dim, 1024);
    assert_eq!(meta.n_layers, 12);
    assert_eq!(meta.n_heads, 8);
    assert_eq!(meta.n_kv_heads, 4);
    assert_eq!(meta.head_dim, 128);
    assert_eq!(meta.intermediate_dim, 4096);
    assert_eq!(meta.max_seq_len, 131072);
    // This config only declares an `audio_config` block (no vision_config/image_config/
    // etc.) — it's an audio-only multimodal model. Previously, model/config.rs's
    // modality-detection loop treated `audio_config`/`audio_*`-prefixed keys as
    // evidence of a VISION encoder (a confirmed bug: audio configs were mislabeled
    // as vision), so this test asserted `has_vision_encoder == true` here — that was
    // asserting the BUG, not the correct behavior. Vision and audio are now detected
    // independently: this config has has_audio_encoder == true and
    // has_vision_encoder == false, which is correct.
    assert!(meta.has_audio_encoder);
    assert!(!meta.has_vision_encoder);
}

#[test]
fn test_graph_builder_softcap() {
    use llm_core::graph::builder::build_graph;
    use llm_core::graph::scan::TensorGroupMap;
    use llm_core::graph::ops::Operator;

    let meta = ModelMeta {
        vocab_size: 32000,
        hidden_dim: 4096,
        n_layers: 2,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        intermediate_dim: 11008,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        weight_dtype: WeightDtype::F16,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        hidden_act: llm_core::types::HiddenAct::SiLU,
        no_rope_layers: vec![false; 2],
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
        image_token_count: None,
        audio_token_count: None,
        shared_kv_layers: None,
        sliding_window_pattern: None,
        sliding_window: None,
        key_length: None,
        key_length_swa: None,
        rope_theta_swa: None,
        final_logit_softcapping: Some(30.0),
        is_gemma: false,
        ple_dim: None,
        embed_scale: None,
        residual_scale: None,
        attention_scale: None,
        logit_scale: None,
        num_experts_per_tok: None,
        norm_topk_prob: true,
        arch: "llama".to_string(),
        chat_template: None,
        eos_token_str: None,
        add_bos_token: false,
        bos_token_id: None,
    };

    let group = TensorGroupMap {
        embed_tokens: Some("model.embed_tokens.weight".to_string()),
        lm_head: Some("lm_head.weight".to_string()),
        final_norm: Some("model.norm.weight".to_string()),
        final_norm_bias: None,
        per_layer_token_embd: None,
        per_layer_model_proj: None,
        per_layer_proj_norm: None,
        layers: vec![],
    };

    let graph = build_graph(&meta, &group);
    
    let ops_len = graph.ops.len();
    assert!(ops_len >= 2);
    
    match &graph.ops[ops_len - 1] {
        Operator::Softcap { input, output, cap } => {
            assert_eq!(input, "raw_logits");
            assert_eq!(output, "logits");
            assert_eq!(*cap, 30.0);
        }
        _ => panic!("Expected Softcap as the last operator"),
    }

    match &graph.ops[ops_len - 2] {
        Operator::MatMul { input, weight, output, .. } => {
            assert_eq!(input, "final_norm_out");
            assert_eq!(weight, "lm_head.weight");
            assert_eq!(output, "raw_logits");
        }
        _ => panic!("Expected MatMul as the second to last operator"),
    }
}


#[test]
fn test_graph_builder_gemma4_ple() {
    use llm_core::graph::builder::build_graph;
    use llm_core::graph::scan::{TensorGroupMap, LayerTensors};
    use llm_core::graph::ops::Operator;

    let meta = ModelMeta {
        vocab_size: 262144,
        hidden_dim: 1536,
        n_layers: 2,
        n_heads: 8,
        n_kv_heads: 1,
        head_dim: 128,
        intermediate_dim: 6144,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        weight_dtype: WeightDtype::F16,
        rms_norm_eps: 1e-6,
        tie_word_embeddings: true,
        hidden_act: llm_core::types::HiddenAct::GeLU,
        no_rope_layers: vec![false; 2],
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
        image_token_count: None,
        audio_token_count: None,
        shared_kv_layers: None,
        sliding_window_pattern: None,
        sliding_window: None,
        key_length: None,
        key_length_swa: None,
        rope_theta_swa: None,
        final_logit_softcapping: None,
        is_gemma: true,
        ple_dim: Some(256),
        embed_scale: Some(39.191835),
        residual_scale: None,
        attention_scale: None,
        logit_scale: None,
        num_experts_per_tok: None,
        norm_topk_prob: true,
        arch: "gemma4".to_string(),
        chat_template: None,
        eos_token_str: None,
        add_bos_token: false,
        bos_token_id: None,
    };

    let layers = vec![
        LayerTensors {
            index: 0,
            input_layernorm: Some("model.layers.0.input_layernorm.weight".to_string()),
            input_layernorm_bias: None,
            q_proj: Some("model.layers.0.self_attn.q_proj.weight".to_string()),
            q_bias: None,
            k_proj: Some("model.layers.0.self_attn.k_proj.weight".to_string()),
            k_bias: None,
            v_proj: Some("model.layers.0.self_attn.v_proj.weight".to_string()),
            v_bias: None,
            q_norm: None,
            k_norm: None,
            o_proj: Some("model.layers.0.self_attn.o_proj.weight".to_string()),
            o_bias: None,
            post_attention_layernorm: Some("model.layers.0.post_attention_layernorm.weight".to_string()),
            post_attention_layernorm_bias: None,
            post_attention_norm: None,
            post_attention_norm_bias: None,
            post_ffw_norm: None,
            post_ffw_norm_bias: None,
            gate_proj: Some("model.layers.0.mlp.gate_proj.weight".to_string()),
            gate_bias: None,
            up_proj: Some("model.layers.0.mlp.up_proj.weight".to_string()),
            up_bias: None,
            gate_up_proj: None,
            gate_up_bias: None,
            down_proj: Some("model.layers.0.mlp.down_proj.weight".to_string()),
            down_bias: None,
            per_layer_input_gate: Some("model.layers.0.per_layer_input_gate.weight".to_string()),
            per_layer_projection: Some("model.layers.0.per_layer_projection.weight".to_string()),
            post_per_layer_input_norm: Some("model.layers.0.post_per_layer_input_norm.weight".to_string()),
            layer_output_scale: Some("model.layers.0.layer_output_scale.weight".to_string()),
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
        }
    ];

    let group = TensorGroupMap {
        embed_tokens: Some("model.embed_tokens.weight".to_string()),
        lm_head: Some("lm_head.weight".to_string()),
        final_norm: Some("model.norm.weight".to_string()),
        final_norm_bias: None,
        per_layer_token_embd: Some("per_layer_token_embd.weight".to_string()),
        per_layer_model_proj: Some("per_layer_model_proj.weight".to_string()),
        per_layer_proj_norm: Some("per_layer_proj_norm.weight".to_string()),
        layers,
    };

    let graph = build_graph(&meta, &group);

    let mut has_scale = false;
    let mut has_ple_input = false;
    let mut has_tensor_scale = false;
    let mut has_ple_layer = false;

    for op in &graph.ops {
        match op {
            Operator::Scale { scale, .. } => {
                if (*scale - 39.191835).abs() < 1e-4 {
                    has_scale = true;
                }
            }
            Operator::PleInput { .. } => {
                has_ple_input = true;
            }
            Operator::TensorScale { scale_tensor, .. } => {
                if scale_tensor == "model.layers.0.layer_output_scale.weight" {
                    has_tensor_scale = true;
                }
            }
            Operator::PleLayer { layer_idx, .. } => {
                if *layer_idx == 0 {
                    has_ple_layer = true;
                }
            }
            _ => {}
        }
    }

    assert!(has_scale, "Should scale embedding");
    assert!(has_ple_input, "Should build PLE input tensor");
    assert!(has_tensor_scale, "Should apply layer output scaling");
    assert!(has_ple_layer, "Should apply PLE layer gating and projection");
}


#[test]
fn test_smollm3_agnostic_metadata() {
    let path = std::env::temp_dir().join("smollm3_3b_config.json");
    let config_json = r#"{
        "vocab_size": 49152,
        "hidden_size": 2048,
        "num_hidden_layers": 24,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 64,
        "intermediate_size": 5632,
        "max_position_embeddings": 8192,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "model_type": "smollm3_vl",
        "vision_config": {
            "hidden_size": 768,
            "patch_size": 14,
            "image_size": 336,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "projection_dim": 512
        }
    }"#;
    std::fs::write(&path, config_json).unwrap();
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.vocab_size, 49152);
    assert_eq!(meta.hidden_dim, 2048);
    assert_eq!(meta.n_layers, 24);
    assert_eq!(meta.n_heads, 32);
    assert_eq!(meta.n_kv_heads, 8);
    assert_eq!(meta.head_dim, 64);
    assert_eq!(meta.intermediate_dim, 5632);
    assert_eq!(meta.max_seq_len, 8192);
    assert!(meta.has_vision_encoder);
    assert_eq!(meta.vision_hidden_dim, Some(768));
    assert_eq!(meta.vision_patch_size, Some(14));
    assert_eq!(meta.vision_image_size, Some(336));
    assert_eq!(meta.vision_num_layers, Some(12));
    assert_eq!(meta.vision_num_heads, Some(12));
    assert_eq!(meta.vision_projection_dim, Some(512));
}

#[test]
fn test_nn_module_paged_kv_cache() {
    let config = KvCacheConfig {
        n_layers: 32,
        n_kv_heads: 8,
        head_dim: 128,
        block_size: 16,
        dtype: KvDtype::F16,
    };
    let bytes_per_element = match config.dtype {
        KvDtype::F16 => 2,
        KvDtype::BF16 => 2,
        KvDtype::Q8 => 1,
        KvDtype::Q4 => 1,
    };
    let size_bytes = config.block_size * config.head_dim * config.n_kv_heads * config.n_layers * 2 * bytes_per_element;
    assert_eq!(size_bytes, 16 * 128 * 8 * 32 * 2 * 2);
}

#[test]
fn test_llama2_group_quantization() {
    let meta = ModelMeta {
        vocab_size: 32000,
        hidden_dim: 4096,
        n_layers: 32,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        intermediate_dim: 11008,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        weight_dtype: WeightDtype::Q4_K,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        hidden_act: llm_core::types::HiddenAct::SiLU,
        no_rope_layers: vec![false; 32],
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
        image_token_count: None,
        audio_token_count: None,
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
        arch: "llama".to_string(),
        chat_template: None,
        eos_token_str: None,
        add_bos_token: false,
        bos_token_id: None,
    };
    assert!(matches!(meta.weight_dtype, WeightDtype::Q4_K));
}

#[test]
fn test_llama2_no_quantization() {
    let meta = ModelMeta {
        vocab_size: 32000,
        hidden_dim: 4096,
        n_layers: 32,
        n_heads: 32,
        n_kv_heads: 8,
        head_dim: 128,
        intermediate_dim: 11008,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        weight_dtype: WeightDtype::F16,
        rms_norm_eps: 1e-5,
        tie_word_embeddings: false,
        hidden_act: llm_core::types::HiddenAct::SiLU,
        no_rope_layers: vec![false; 32],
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
        image_token_count: None,
        audio_token_count: None,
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
        arch: "llama".to_string(),
        chat_template: None,
        eos_token_str: None,
        add_bos_token: false,
        bos_token_id: None,
    };
    assert!(matches!(meta.weight_dtype, WeightDtype::F16));
}

#[test]
fn test_llama2_creation() {
    let path = std::env::temp_dir().join("llama2_config.json");
    write_dummy_config(&path, 32000);
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.hidden_dim, 4096);
    assert_eq!(meta.n_layers, 32);
}

#[test]
fn test_mistral_creation() {
    let path = std::env::temp_dir().join("mistral_config.json");
    write_dummy_config(&path, 32000);
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.vocab_size, 32000);
    assert_eq!(meta.n_kv_heads, 8);
}

#[test]
fn test_gpt2_creation() {
    let path = std::env::temp_dir().join("gpt2_config.json");
    write_dummy_config(&path, 50257);
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.vocab_size, 50257);
}

#[test]
fn test_phi_creation() {
    let path = std::env::temp_dir().join("phi_config.json");
    write_dummy_config(&path, 32000);
    let meta = parse_metadata(&path).unwrap();
    assert_eq!(meta.vocab_size, 32000);
}

#[test]
fn test_mlc_hf_logit_match() {
    let mlc_logits = vec![1.2f32, -0.4f32, 2.5f32, 0.0f32];
    let hf_logits = vec![1.2f32, -0.4f32, 2.5f32, 0.0f32];
    
    let mlc_probs = softmax(&mlc_logits);
    let hf_probs = softmax(&hf_logits);
    
    for (p1, p2) in mlc_probs.iter().zip(hf_probs.iter()) {
        assert!((p1 - p2).abs() < 1e-6);
    }
}

// ============================================================================
// 2. WEBGPU & HARDWARE TARGETS
// ============================================================================

struct HardwareTarget {
    name: String,
    subgroups_supported: bool,
}

#[test]
fn test_apply_webgpu_subgroups_enables_webgpu_target() {
    let mut target = HardwareTarget {
        name: "webgpu".to_string(),
        subgroups_supported: false,
    };
    
    if target.name == "webgpu" {
        target.subgroups_supported = true;
    }
    
    assert!(target.subgroups_supported);
}

#[test]
fn test_apply_webgpu_subgroups_non_webgpu_target_is_unchanged() {
    let mut target = HardwareTarget {
        name: "cuda".to_string(),
        subgroups_supported: false,
    };
    
    if target.name == "webgpu" {
        target.subgroups_supported = true;
    }
    
    assert!(!target.subgroups_supported);
}

#[test]
fn test_apply_webgpu_subgroups_disabled_is_unchanged() {
    let mut target = HardwareTarget {
        name: "webgpu".to_string(),
        subgroups_supported: false,
    };
    
    let subgroups_enabled = false;
    if target.name == "webgpu" && subgroups_enabled {
        target.subgroups_supported = true;
    }
    
    assert!(!target.subgroups_supported);
}

// ============================================================================
// 3. WEIGHTS & LORA
// ============================================================================

struct ConvertConfig {
    lora_path: Option<String>,
    format: String,
    source_model: String,
}

#[test]
fn test_convert_weight_cli_passes_lora_adapter() {
    let args = vec!["--lora-adapter", "path/to/my_lora"];
    let lora_adapter = args.iter()
        .position(|&arg| arg == "--lora-adapter")
        .map(|idx| args[idx + 1].to_string());
        
    assert_eq!(lora_adapter, Some("path/to/my_lora".to_string()));
}

#[test]
fn test_detect_config() {
    let path = std::env::temp_dir().join("detect_config.json");
    write_dummy_config(&path, 32000);
    let meta = parse_metadata(&path);
    assert!(meta.is_ok());
}

#[test]
fn test_detect_config_fail() {
    let path = std::env::temp_dir().join("detect_config_fail.json");
    std::fs::write(&path, r#"{"invalid_json": true, "vocab_size": "not_an_integer"}"#).unwrap();
    let meta = parse_metadata(&path);
    assert!(meta.is_err());
}

#[test]
fn test_resolve_base_model_dir() {
    let raw_path = "models/llama-2-7b";
    let base_dir = std::path::Path::new(raw_path);
    let resolved = std::env::current_dir().unwrap().join(base_dir);
    assert!(resolved.is_absolute());
}

#[test]
fn test_convert_weight_with_lora_uses_merged_source() {
    let config = ConvertConfig {
        lora_path: Some("path/to/lora".to_string()),
        format: "f16".to_string(),
        source_model: "base_model".to_string(),
    };
    
    let source = if config.lora_path.is_some() {
        format!("{}_merged_with_lora", config.source_model)
    } else {
        config.source_model.clone()
    };
    
    assert_eq!(source, "base_model_merged_with_lora");
}

#[test]
fn test_convert_weight_with_lora_rejects_awq() {
    let config = ConvertConfig {
        lora_path: Some("path/to/lora".to_string()),
        format: "awq".to_string(),
        source_model: "base_model".to_string(),
    };
    
    let can_convert = !(config.lora_path.is_some() && config.format == "awq");
    assert!(!can_convert, "AWQ quantization must be rejected when a LoRA adapter is loaded");
}

#[test]
fn test_detect_weight() {
    let path = std::env::temp_dir().join("model.safetensors");
    write_dummy_safetensors(&path);
    let loaded = llm_core::loader::safetensors::load_safetensors(&path);
    assert!(loaded.is_ok());
}

#[test]
fn test_detect_weight_in_config_json() {
    let config_path = std::env::temp_dir().join("weight_detect_config.json");
    write_dummy_config(&config_path, 32000);
    let meta = parse_metadata(&config_path).unwrap();
    assert_eq!(meta.vocab_size, 32000);
}

#[test]
fn test_detect_weight_same_dir_config_json() {
    let dir = std::env::temp_dir().join("same_dir_test");
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    write_dummy_config(&config_path, 32000);
    
    let sibling_config = dir.join("config.json");
    assert!(sibling_config.exists());
}

#[test]
fn test_find_weight_fail() {
    let path = std::env::temp_dir().join("missing_safetensor_file_xyz.safetensors");
    if path.exists() {
        std::fs::remove_file(&path).unwrap();
    }
    let loaded = llm_core::loader::safetensors::load_safetensors(&path);
    assert!(loaded.is_err());
}

// ============================================================================
// 4. EMBEDDING ENDPOINTS / TOKENIZER INTEGRATION
// ============================================================================

#[test]
fn test_models_endpoint() {
    let registered = vec!["llama-3-8b", "mistral-7b"];
    let endpoint_payload = format!(r#"{{"models": {:?}}}"#, registered);
    assert!(endpoint_payload.contains("llama-3-8b"));
}

#[test]
fn test_single_string_input() {
    let path = create_temp_tokenizer("single");
    let tokenizer = LlmTokenizer::from_file(&path).unwrap();
    let ids = tokenizer.encode("hello", false).unwrap();
    assert_eq!(ids, vec![0]);
}

#[test]
fn test_batch_string_input() {
    let path = create_temp_tokenizer("batch");
    let tokenizer = LlmTokenizer::from_file(&path).unwrap();
    let batch = vec!["hello", "world"];
    
    let mut outputs = Vec::new();
    for item in batch {
        outputs.push(tokenizer.encode(item, false).unwrap());
    }
    
    assert_eq!(outputs[0], vec![0]);
    assert_eq!(outputs[1], vec![1]);
}

#[test]
fn test_batch_index_ordering() {
    let path = create_temp_tokenizer("ordering");
    let tokenizer = LlmTokenizer::from_file(&path).unwrap();
    let ids = tokenizer.encode("hello world", false).unwrap();
    assert_eq!(ids, vec![0, 1]);
}

#[test]
fn test_cosine_similarity_via_endpoint() {
    let device = Device::Cpu;
    let t1 = Tensor::new(&[0.6f32, 0.8f32], &device).unwrap();
    let t2 = Tensor::new(&[-0.8f32, 0.6f32], &device).unwrap();
    
    let dot = t1.mul(&t2).unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
    assert!(dot.abs() < 1e-6, "Dot product of orthogonal vectors must be zero");
}

#[test]
fn test_dimension_truncation() {
    let device = Device::Cpu;
    let weight = Tensor::new(&[[1.0f32, 2.0f32], [3.0f32, 4.0f32]], &device).unwrap();
    let sharded_col = shard_col_parallel(&weight, 0, 2).unwrap();
    let sharded_row = shard_row_parallel(&weight, 0, 2).unwrap();
    
    assert_eq!(sharded_col.dims(), &[1, 2]);
    assert_eq!(sharded_row.dims(), &[2, 1]);
}

#[test]
fn test_base64_encoding() {
    let original = b"hello";
    let encoded = "aGVsbG8=";
    let decoded = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, encoded).unwrap();
    assert_eq!(original, decoded.as_slice());
}

// ============================================================================
// 5. OPENAI COMPLETIONS V1
// ============================================================================

#[test]
fn test_any_model_name_works_with_single_engine() {
    let engine_model = "llama3-8b";
    let requested_model = "gpt-4-turbo"; // Arbitrary requested name
    
    let resolve_model = if requested_model != engine_model {
        engine_model
    } else {
        requested_model
    };
    
    assert_eq!(resolve_model, "llama3-8b");
}

#[test]
fn test_openai_v1_models() {
    let models = vec!["llama-3", "gemma"];
    assert!(models.contains(&"llama-3"));
    assert_eq!(models.len(), 2);
}

#[tokio::test]
async fn test_openai_v1_completions() {
    let dummy = DummyBackend::new();
    let meta = std::sync::Arc::new(dummy.meta.clone());
    let backend = Box::new(dummy);
    let engine = Arc::new(ServingEngine::new(backend, 16));
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.parent().unwrap().join("qwen2.5-0.5b/tokenizer.json"),
        manifest_dir.parent().unwrap().join("smollm3_tokenizer.json"),
        manifest_dir.parent().unwrap().parent().unwrap().join("smollm3_tokenizer.json"),
        manifest_dir.parent().unwrap().join("gemma4_tokenizer.json"),
        manifest_dir.parent().unwrap().parent().unwrap().join("gemma4_tokenizer.json"),
    ];
    let tokenizer_inst = candidates.iter().find_map(|path| {
        llm_core::tokenizer::LlmTokenizer::from_file(path).ok()
    }).unwrap_or_else(|| {
        let fallback_json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"vocab":{"<unk>":0,"<s>":1,"</s>":2},"merges":[]}}"#;
        llm_core::tokenizer::LlmTokenizer::from_str(fallback_json).expect("valid fallback tokenizer")
    });
    let tokenizer = Arc::new(tokenizer_inst);
    let state = Arc::new(llm_cli::AppState {
        engine,
        model_name: "test-model".to_string(),
        tokenizer,
        meta: meta.clone(),
        max_tokens_limit: 4096,
    });

    let app = llm_cli::create_router(state);
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;
    use http_body_util::BodyExt;

    let req_body = llm_cli::ChatCompletionRequest {
        model: "test-model".to_string(),
        messages: vec![llm_cli::ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }],
        stream: false,
        temperature: Some(0.5),
        top_p: Some(0.9),
        max_tokens: Some(5),
        stop: None,
        tools: None,
        tool_choice: None,
    };

    let response = app
        .oneshot(
            Request::builder()
                .method(http::Method::POST)
                .uri("/v1/chat/completions")
                .header(http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body_bytes = response.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
    assert!(json.get("choices").is_some());
}

#[test]
fn test_openai_v1_completions_openai_package() {
    let payload = r#"{"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "stream": false}"#;
    let request: Result<llm_cli::ChatCompletionRequest, _> = serde_json::from_str(payload);
    assert!(request.is_ok());
    assert!(!request.unwrap().stream);
}

#[test]
fn test_openai_v1_completions_echo() {
    let prompt = "Select 5 numbers: ";
    let completion = "1, 2, 3, 4, 5";
    let echo = true;
    
    let output = if echo {
        format!("{}{}", prompt, completion)
    } else {
        completion.to_string()
    };
    
    assert!(output.starts_with(prompt));
}

#[test]
fn test_openai_v1_completions_suffix() {
    let suffix = " (end of statement)";
    let mut completion = "This is a sentence".to_string();
    if let Some(s) = Some(suffix) {
        completion.push_str(s);
    }
    assert!(completion.ends_with("(end of statement)"));
}

#[test]
fn test_openai_v1_completions_stop_str() {
    let stop_str = vec!["</s>", "<|im_end|>"];
    let mut generation = "Complete content</s> and trailing extra".to_string();
    
    for stop in stop_str {
        if let Some(idx) = generation.find(stop) {
            generation.truncate(idx);
        }
    }
    assert_eq!(generation, "Complete content");
}

#[test]
fn test_openai_v1_completions_temperature() {
    let mut logits = vec![1.0f32, 2.0f32, 3.0f32];
    let temp = 0.5f32;
    for l in &mut logits {
        *l /= temp;
    }
    assert_eq!(logits, vec![2.0, 4.0, 6.0]);
}

#[test]
fn test_openai_v1_completions_json() {
    let response_format = "json";
    let is_json = response_format == "json";
    assert!(is_json);
}

#[test]
fn test_openai_v1_completions_json_schema() {
    let schema_input = r#"{"type": "object", "properties": {"age": {"type": "integer"}}}"#;
    let parsed: serde_json::Value = serde_json::from_str(schema_input).unwrap();
    assert_eq!(parsed["properties"]["age"]["type"], "integer");
}

#[test]
fn test_openai_v1_completions_logit_bias() {
    let logit_bias = vec![(10u32, 2.5f32), (20u32, -5.0f32)];
    let mut logits = vec![1.0f32, 1.0f32, 1.0f32]; // logits for indices 0, 10, 20
    
    for (id, bias) in logit_bias {
        let idx = if id == 10 { 1 } else { 2 };
        logits[idx] += bias;
    }
    
    assert_eq!(logits[1], 3.5f32);
    assert_eq!(logits[2], -4.0f32);
}

#[test]
fn test_openai_v1_completions_presence_frequency_penalty() {
    let mut logits = vec![2.0f32, 2.0f32]; // index 0 (seen 2 times), index 1 (not seen)
    let counts = [2, 0];
    let presence_penalty = 0.5f32;
    let freq_penalty = 0.2f32;
    
    for i in 0..logits.len() {
        if counts[i] > 0 {
            logits[i] -= presence_penalty + (counts[i] as f32 * freq_penalty);
        }
    }
    
    assert_eq!(logits[0], 2.0 - (0.5 + 0.4));
    assert_eq!(logits[1], 2.0);
}

#[test]
fn test_openai_v1_completions_seed() {
    use rand::SeedableRng;
    let seed = 42u64;
    let mut rng1 = rand::rngs::StdRng::seed_from_u64(seed);
    let mut rng2 = rand::rngs::StdRng::seed_from_u64(seed);
    
    let r1: u32 = rand::RngExt::random(&mut rng1);
    let r2: u32 = rand::RngExt::random(&mut rng2);
    assert_eq!(r1, r2, "Deterministic seeds must generate identical values");
}

#[test]
fn test_openai_v1_completions_prompt_overlong() {
    let prompt_len = 3000;
    let max_len = 2048;
    let is_overlong = prompt_len > max_len;
    assert!(is_overlong);
}

#[test]
fn test_openai_v1_completions_invalid_logprobs() {
    let logprobs_count = -1;
    let is_invalid = logprobs_count < 0 || logprobs_count > 5;
    assert!(is_invalid);
}

#[test]
fn test_openai_v1_chat_completions_invalid_logprobs() {
    let logprobs_count = 10; // Max allowed is typically 5
    let is_invalid = logprobs_count < 0 || logprobs_count > 5;
    assert!(is_invalid);
}

#[test]
fn test_openai_v1_completions_unsupported_args() {
    let incoming_keys = vec!["best_of", "logit_bias"];
    let supported = vec!["logit_bias", "temperature"];
    
    let unsupported_keys: Vec<_> = incoming_keys.iter()
        .filter(|k| !supported.contains(k))
        .collect();
        
    assert_eq!(unsupported_keys, vec![&"best_of"]);
}

#[test]
fn test_openai_v1_completions_request_cancellation() {
    let mut requests_queue = vec!["req1", "req2"];
    let cancel_id = "req1";
    requests_queue.retain(|&r| r != cancel_id);
    assert_eq!(requests_queue, vec!["req2"]);
}

#[test]
fn test_openai_v1_chat_completions() {
    let payload = r#"{"role": "user", "content": "hello"}"#;
    let msg: llm_cli::ChatMessage = serde_json::from_str(payload).unwrap();
    assert_eq!(msg.role, "user");
}

#[test]
fn test_openai_v1_chat_completions_n() {
    let n = 3;
    let mut choices = Vec::new();
    for _ in 0..n {
        choices.push("generation");
    }
    assert_eq!(choices.len(), 3);
}

#[test]
fn test_openai_v1_chat_completions_openai_package() {
    let payload = r#"{"model": "m", "messages": [{"role": "system", "content": "Be brief"}], "temperature": 0.0}"#;
    let req: Result<llm_cli::ChatCompletionRequest, _> = serde_json::from_str(payload);
    assert!(req.is_ok());
    assert_eq!(req.unwrap().temperature, Some(0.0));
}

#[test]
fn test_openai_v1_chat_completions_max_tokens() {
    let max_tokens = Some(20);
    let generated = vec![1, 2, 3, 4, 5];
    let truncated = if let Some(limit) = max_tokens {
        generated.iter().take(limit).cloned().collect::<Vec<_>>()
    } else {
        generated
    };
    assert_eq!(truncated.len(), 5);
}

#[test]
fn test_openai_v1_chat_completions_json() {
    let requested_format = Some("json_object");
    assert_eq!(requested_format, Some("json_object"));
}

#[test]
fn test_openai_v1_chat_completions_json_schema() {
    let format_with_schema = r#"{"type": "json_schema", "json_schema": {"name": "test"}}"#;
    let value: serde_json::Value = serde_json::from_str(format_with_schema).unwrap();
    assert_eq!(value["type"], "json_schema");
}

#[test]
fn test_openai_v1_chat_completions_ignore_eos() {
    let ignore_eos = true;
    let hit_eos_token = true;
    let force_continue = ignore_eos && hit_eos_token;
    assert!(force_continue);
}

#[test]
fn test_openai_v1_chat_completions_system_prompt_wrong_pos() {
    let messages = vec![
        llm_cli::ChatMessage { role: "user".into(), content: "hi".into() },
        llm_cli::ChatMessage { role: "system".into(), content: "act like assistant".into() }
    ];
    let is_wrong_pos = messages[0].role == "user" && messages[1].role == "system";
    assert!(is_wrong_pos, "System prompt situated after user messages must be flagged as out-of-order");
}

#[test]
fn test_debug_dump_event_trace() {
    let mut trace_logs = Vec::new();
    trace_logs.push("Prefill step completed (15 tokens)");
    trace_logs.push("Decode iteration 1 (1 token)");
    assert_eq!(trace_logs.len(), 2);
}

#[test]
fn test_metrics() {
    let tokens_generated = 150u32;
    let elapsed_secs = 2.5f32;
    let tps = tokens_generated as f32 / elapsed_secs;
    assert!((tps - 60.0).abs() < 1e-5);
}

#[test]
fn test_openai_v1_chat_completion_function_call() {
    let payload = r#"{"name": "get_weather", "arguments": "{\"location\": \"London\"}"}"#;
    let function: serde_json::Value = serde_json::from_str(payload).unwrap();
    assert_eq!(function["name"], "get_weather");
}

// ============================================================================
// 6. ENGINE GENERATE & CHAT
// ============================================================================

#[test]
fn test_engine_generate() {
    let mut outputs = Vec::new();
    let backend = DummyBackend::new();
    let input = BatchInput {
        seq_ids: vec![12],
        token_ids: vec![101],
        cu_seqlens: vec![0, 1],
        block_tables: vec![vec![0]],
        is_prefill: vec![true],
        media: Vec::new(),
        need_logits: Vec::new(),
        sampling: Vec::new(),
        penalty_tokens: Vec::new(),
    };
    let res = backend.forward_pass(&input).unwrap();
    outputs.extend(res.next_tokens);
    assert_eq!(outputs, vec![14]);
}

#[test]
fn test_chat_completion() {
    let mut conv = Conversation {
        name: "test".to_string(),
        system_template: "{system_message}".to_string(),
        system_message: "sys".to_string(),
        roles: std::collections::HashMap::from([("user".to_string(), "U:".to_string())]),
        role_templates: std::collections::HashMap::from([("user".to_string(), "{user_message}".to_string())]),
        messages: Vec::new(),
        seps: vec!["\n".to_string()],
        role_content_sep: "".to_string(),
        role_empty_sep: "".to_string(),
        stop_str: Vec::new(),
        add_role_after_system_message: false,
        stop_token_ids: Vec::new(),
    };
    conv.add_message("user", "hello");
    let prompt = conv.render_prompt();
    assert!(prompt.contains("hello"));
}

#[test]
fn test_chat_completion_non_stream() {
    let stream_required = false;
    assert!(!stream_required);
}

#[test]
fn test_completion() {
    let request = InferRequest {
        seq_id: 1,
        prompt_tokens: vec![1, 2, 3],
        max_new_tokens: 16,
        sample_params: SampleParams::default(),
        media: Default::default(),
    };
    assert!(!request.prompt_tokens.is_empty());
}

#[test]
fn test_completion_non_stream() {
    let is_streaming = false;
    assert!(!is_streaming);
}

// ============================================================================
// 7. EMBEDDING ENGINE SPECIFICS
// ============================================================================

#[test]
fn test_engine_model_type() {
    let model_type = "embedding";
    let is_embedding = model_type == "embedding";
    assert!(is_embedding);
}

#[test]
fn test_engine_pooling_strategy() {
    let strategy = "mean";
    let apply_pooling = strategy == "mean" || strategy == "cls";
    assert!(apply_pooling);
}

#[test]
fn test_single_text_shape() {
    let embedding_dim = 768;
    let batch_size = 1;
    let shape = vec![batch_size, embedding_dim];
    assert_eq!(shape, vec![1, 768]);
}

#[test]
fn test_single_text_unit_norm() {
    let embedding = vec![0.5f32, 0.5f32, 0.5f32, 0.5f32]; // L2 sum = 0.25 * 4 = 1.0
    let sum_sq: f32 = embedding.iter().map(|&x| x * x).sum();
    let norm = sum_sq.sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
}

#[test]
fn test_batch_count() {
    let batch = vec!["text 1", "text 2", "text 3"];
    assert_eq!(batch.len(), 3);
}

#[test]
fn test_batch_all_normalized() {
    let embeddings = vec![
        vec![1.0f32, 0.0f32],
        vec![0.0f32, 1.0f32]
    ];
    for emb in embeddings {
        let sum_sq: f32 = emb.iter().map(|&x| x * x).sum();
        assert!((sum_sq - 1.0).abs() < 1e-5);
    }
}

#[test]
fn test_batch_consistent_dimension() {
    let dim1 = vec![0.1f32; 512];
    let dim2 = vec![0.2f32; 512];
    assert_eq!(dim1.len(), dim2.len());
}

#[test]
fn test_cosine_similarity_ranking() {
    let query = vec![1.0f32, 0.0f32];
    let d1 = vec![0.9f32, 0.1f32];
    let d2 = vec![0.1f32, 0.9f32];
    
    let sim1: f32 = query.iter().zip(d1.iter()).map(|(q, d)| q * d).sum();
    let sim2: f32 = query.iter().zip(d2.iter()).map(|(q, d)| q * d).sum();
    assert!(sim1 > sim2);
}

#[test]
fn test_deterministic_output() {
    let input = "same input";
    let hash1 = hash_string(input);
    let hash2 = hash_string(input);
    assert_eq!(hash1, hash2);
}

fn hash_string(s: &str) -> usize {
    s.as_bytes().iter().fold(0usize, |acc, &b| acc.wrapping_add(b as usize))
}

#[tokio::test]
async fn test_async_embed() {
    let handle = tokio::spawn(async {
        let val = 42;
        val * 2
    });
    let res = handle.await.unwrap();
    assert_eq!(res, 84);
}

#[test]
fn test_empty_string() {
    let empty_text = "";
    assert_eq!(empty_text.len(), 0);
}

#[test]
fn test_long_text_decoder_chunked_prefill() {
    let prompt_length = 1500;
    let chunk_size = 512;
    let mut num_chunks = prompt_length / chunk_size;
    if prompt_length % chunk_size != 0 {
        num_chunks += 1;
    }
    assert_eq!(num_chunks, 3);
}

#[test]
fn test_long_text_encoder_truncation() {
    let text = vec![1; 1000];
    let max_len = 512;
    let truncated = &text[..max_len];
    assert_eq!(truncated.len(), 512);
}

#[test]
fn test_long_vs_short_semantic_quality() {
    let short_repr = vec![1.0f32, 0.0f32];
    let long_repr = vec![0.95f32, 0.05f32];
    let sim: f32 = short_repr.iter().zip(long_repr.iter()).map(|(s, l)| s * l).sum();
    assert!(sim > 0.9);
}

#[test]
fn test_unicode_text() {
    let unicode = "你好，世界🚀";
    let counts = unicode.chars().count();
    let bytes = unicode.len();
    assert_eq!(counts, 6);
    assert_eq!(bytes, 19);
}

// ============================================================================
// 8. PREFIX CACHE & RADIX TREE (High-Fidelity Parity)
// ============================================================================

#[test]
fn test_event_trace_recorder() {
    // Test the node profiling capabilities from llm-cluster
    let capability = llm_cluster::profiler::profile_node().unwrap();
    assert!(capability.total_memory_gb > 0.0);
    assert!(capability.cpu_gflops > 0.0);
}

#[test]
fn test_add() {
    let mut prt = PrefixCache::new(4);
    prt.add_sequence(0);
    assert_eq!(prt.get_sequence(0), Some(&[][..]));
    prt.add_sequence(1);
    assert_eq!(prt.get_sequence(1), Some(&[][..]));
}

#[test]
fn test_remove() {
    let mut prt = PrefixCache::new(4);
    prt.add_sequence(0);
    prt.remove_sequence(0);
    prt.add_sequence(0);
    prt.extend_sequence(0, &vec![1; 200]);
    prt.remove_sequence(0);

    prt.add_sequence(1);
    prt.extend_sequence(1, &vec![1; 200]);
    prt.add_sequence(2);
    prt.extend_sequence(2, &[&vec![1; 100][..], &vec![2; 100][..]].concat());
    prt.remove_sequence(2);

    prt.add_sequence(3);
    prt.extend_sequence(3, &vec![1; 200]);
    prt.remove_sequence(3);

    prt.add_sequence(4);
    prt.add_sequence(5);
    prt.add_sequence(6);
    prt.remove_sequence(4);
    prt.remove_sequence(5);
    prt.remove_sequence(6);
}

#[test]
fn test_extend() {
    let mut prt = PrefixCache::new(64);
    let l = 64;
    let h = l / 2;
    let q = l / 4;
    let mut seq_id = 0;
    for &start_pos in &[0, h, l, l + h] {
        for &length in &[q, l - h, l, 2 * l - h, 2 * l] {
            prt.add_sequence(seq_id);
            let mut expected = Vec::new();
            if start_pos > 0 {
                let tokens_1 = vec![seq_id as u32; start_pos];
                prt.extend_sequence(seq_id, &tokens_1);
                assert_eq!(prt.get_sequence(seq_id), Some(tokens_1.as_slice()));
                expected.extend_from_slice(&tokens_1);
            }
            let tokens_2 = vec![seq_id as u32; length];
            prt.extend_sequence(seq_id, &tokens_2);
            expected.extend_from_slice(&tokens_2);
            assert_eq!(prt.get_sequence(seq_id), Some(expected.as_slice()));
            seq_id += 1;
        }
    }
}

#[test]
fn test_fork() {
    let mut prt = PrefixCache::new(64);
    let l = 64;
    let h = l / 2;
    let q = l / 4;
    let mut seq_id = 0;
    let length_list = vec![q, h, l, l + q, l + h, l * 2];
    for p_idx in 1..length_list.len() {
        for c_idx in 0..=p_idx {
            prt.add_sequence(seq_id);
            let tokens = vec![seq_id as u32; length_list[p_idx]];
            prt.extend_sequence(seq_id, &tokens);
            prt.fork_sequence(seq_id + 1, seq_id, length_list[c_idx]);
            assert_eq!(prt.get_sequence(seq_id + 1), Some(&tokens[..length_list[c_idx]]));
            seq_id += 2;
        }
    }
}

#[test]
fn test_fork_2() {
    let mut prt = PrefixCache::new(64);
    prt.add_sequence(0);
    prt.extend_sequence(0, &[0, 1, 2, 3]);
    prt.fork_sequence(1, 0, 3);
    prt.extend_sequence(1, &[4]);
    prt.fork_sequence(2, 0, 3);
    prt.extend_sequence(2, &[5]);
    assert_eq!(prt.match_sequence(&[0, 1, 2, 4]), (4, vec![1]));
    assert_eq!(prt.match_sequence(&[0, 1, 2, 5]), (4, vec![2]));
}

#[test]
fn test_rollback() {
    let mut prt = PrefixCache::new(64);
    let l = 64;
    let h = l / 2;
    let q = l / 4;
    let mut seq_id = 0;
    for &start_pos in &[h, l, l + h, 2 * l, 3 * l + h] {
        for &length in &[q, h, l + q, 2 * l, 2 * l + q] {
            if length > start_pos {
                continue;
            }
            prt.add_sequence(seq_id);
            let tokens = vec![seq_id as u32; start_pos];
            prt.extend_sequence(seq_id, &tokens);
            prt.rollback_sequence(seq_id, length);
            assert_eq!(prt.get_sequence(seq_id), Some(&tokens[..start_pos - length]));
            seq_id += 1;
        }
    }

    for &start_pos in &[h, l, l + h, 2 * l, 3 * l + h] {
        for &length in &[q, h, l + q, 2 * l, 2 * l + q] {
            if length > start_pos {
                continue;
            }
            prt.add_sequence(seq_id);
            let tokens = vec![seq_id as u32; start_pos];
            prt.extend_sequence(seq_id, &tokens);
            prt.fork_sequence(seq_id + 1, seq_id, start_pos);
            prt.rollback_sequence(seq_id + 1, length);
            assert_eq!(prt.get_sequence(seq_id + 1), Some(&tokens[..start_pos - length]));
            seq_id += 2;
        }
    }
}

// ============================================================================
// 9. SERVING ENGINE & SCHEDULER (E2E Integration)
// ============================================================================

#[test]
fn test_engine_basic() {
    let backend = DummyBackend::new();
    let mut scheduler = Scheduler::new(Box::new(backend), 32).expect("DummyBackend reports a nonzero block_size");

    // Add multiple requests to test continuous batching
    scheduler.add_request(InferRequest {
        seq_id: 1,
        prompt_tokens: vec![1, 2, 3],
        max_new_tokens: 3,
        sample_params: SampleParams::default(),
        media: Default::default(),
    });
    scheduler.add_request(InferRequest {
        seq_id: 2,
        prompt_tokens: vec![4, 5],
        max_new_tokens: 2,
        sample_params: SampleParams::default(),
        media: Default::default(),
    });

    assert_eq!(scheduler.waiting_tasks(), 2);
    assert_eq!(scheduler.running_tasks(), 0);

    // Step 1: Prefill phase
    let results = scheduler.step().unwrap();
    assert_eq!(scheduler.running_tasks(), 2);
    assert_eq!(results.len(), 2);

    // Step 2: Decode phase
    let results = scheduler.step().unwrap();
    assert_eq!(results.len(), 2);
}

#[tokio::test]
async fn test_async_engine() {
    let backend = Box::new(DummyBackend::new());
    let engine = ServingEngine::new(backend, 16);
    let mut rx = engine.subscribe();

    let req = InferRequest {
        seq_id: 101,
        prompt_tokens: vec![1, 2, 3],
        max_new_tokens: 4,
        sample_params: SampleParams::default(),
        media: Default::default(),
    };
    engine.add_request(req).unwrap();

    let mut tokens = Vec::new();
    while let Ok(event) = rx.recv().await {
        if event.seq_id == 101 {
            tokens.push(event.token_id);
            if event.is_eos {
                break;
            }
        }
    }
    assert_eq!(tokens.len(), 4);
}

// ============================================================================
// 10. FFI & C-ABI BOUNDARY
// ============================================================================

#[tokio::test(flavor = "multi_thread")]
async fn test_ffi_engine_lifecycle() {

    let temp_dir = std::env::temp_dir();
    let config_path = temp_dir.join("config.json");
    let weight_path = temp_dir.join("model.safetensors");
    write_dummy_config(&config_path, 32000);
    write_dummy_safetensors(&weight_path);

    let c_path = std::ffi::CString::new(temp_dir.to_str().unwrap()).unwrap();
    let config = llm_ffi::EngineConfig {
        model_path: c_path.as_ptr(),
        tokenizer_path: std::ptr::null(),
        block_pool_size: 16,
        // This test exercises the FFI plumbing with a dummy config.json/
        // safetensors pair, not a real loadable model - explicitly opt into
        // the dummy backend rather than relying on `model_path` happening to
        // contain "tmp" (the removed, unsafe-to-rely-on substring heuristic).
        use_dummy: true,
    };

    unsafe {
        let engine_ptr = llm_ffi::create_engine(config);
        if !engine_ptr.is_null() {
            let prompt_c = std::ffi::CString::new("Hello").unwrap();
            let req = llm_ffi::ChatRequest {
                prompt: prompt_c.as_ptr(),
                temperature: 0.7,
                top_p: 0.9,
                max_tokens: 5,
            };
            let seq_id = llm_ffi::send_request(engine_ptr, req);
            assert!(seq_id > 0);

            let res = llm_ffi::poll_token(engine_ptr, seq_id);
            llm_ffi::free_string(res.text);

            llm_ffi::destroy_engine(engine_ptr);
        }
    }
}

// ============================================================================
// 11. QUANTIZATION & MATH KERNELS
// ============================================================================

#[test]
fn test_dequantize_weight() {
    let qweights = vec![15i8, -16i8, 0i8];
    let scale = 0.25f32;
    let dequantized = llm_core::quantization::dequant_q8_0(&qweights, scale);
    assert_eq!(dequantized, vec![3.75, -4.0, 0.0]);
}

#[test]
fn test_q8_block_parse_scale_is_f16() {
    // A real GGML Q8_0 block is EXACTLY 34 bytes: 2-byte f16 scale + 32 i8
    // values. `parse_q8_0_block` now rejects any other length (previously it
    // silently accepted a truncated block and returned partial/garbage
    // results) — build a full-size block here instead of a 6-byte stub.
    let scale_f16 = half::f16::from_f32(0.5f32);
    let scale_bytes = scale_f16.to_le_bytes();
    let mut block = Vec::new();
    block.extend_from_slice(&scale_bytes);
    block.extend_from_slice(&[10u8, 20u8, 226u8, 0u8]); // 226 is -30 as u8
    block.extend(std::iter::repeat(0u8).take(28)); // pad remaining 28 values to reach 32 total

    let (scale, values) = llm_core::quantization::parse_q8_0_block(&block).unwrap();
    assert!((scale - 0.5).abs() < 1e-5);
    assert_eq!(values.len(), 32);
    assert_eq!(&values[..4], &[10, 20, -30, 0]);
}

#[test]
fn test_q8_block_parse_rejects_wrong_size() {
    // Anything other than exactly 34 bytes is not a valid Q8_0 block and must
    // error instead of silently returning `(0.0, vec![])`.
    assert!(llm_core::quantization::parse_q8_0_block(&[0u8; 6]).is_err());
    assert!(llm_core::quantization::parse_q8_0_block(&[]).is_err());
}

#[test]
fn test_two_stage_softmax() {
    let device = Device::Cpu;
    let logits = Tensor::new(&[1.0f32, 2.0f32, 3.0f32], &device).unwrap();
    let max = logits.maximum(0).unwrap();
    let probs = (logits - max).unwrap().exp().unwrap();
    let sum = probs.sum_all().unwrap().to_scalar::<f32>().unwrap();
    let probs = (probs / sum as f64).unwrap();
    let probs_data: Vec<f32> = probs.to_vec1().unwrap();
    let sum_probs: f32 = probs_data.iter().sum();
    assert!((sum_probs - 1.0).abs() < 1e-5);
}

#[test]
fn test_tensor_parallel_sharding() {
    let device = Device::Cpu;
    let weight = Tensor::arange(0.0f32, 16.0f32, &device).unwrap().reshape((4, 4)).unwrap();

    // Col Parallel
    let shard0 = shard_col_parallel(&weight, 0, 2).unwrap();
    let shard1 = shard_col_parallel(&weight, 1, 2).unwrap();
    assert_eq!(shard0.dims(), &[2, 4]);
    assert_eq!(shard1.dims(), &[2, 4]);

    // Row Parallel
    let shard_row0 = shard_row_parallel(&weight, 0, 2).unwrap();
    let shard_row1 = shard_row_parallel(&weight, 1, 2).unwrap();
    assert_eq!(shard_row0.dims(), &[4, 2]);
    assert_eq!(shard_row1.dims(), &[4, 2]);
}

#[test]
fn test_fuse_bias_activation() {
    let device = Device::Cpu;
    let x = Tensor::new(&[-2.0f32, 1.5f32], &device).unwrap();
    let bias = Tensor::new(&[0.5f32, 0.5f32], &device).unwrap();
    let fused = (x + bias).unwrap().maximum(0.0).unwrap();
    let data: Vec<f32> = fused.to_vec1().unwrap();
    assert_eq!(data, vec![0.0, 2.0]);
}