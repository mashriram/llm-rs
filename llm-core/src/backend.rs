use std::path::Path;
use crate::types::*;
use anyhow::Result;

/// The central abstraction for model execution.
/// 
/// Invariant: after `load_weights` returns Ok, the backend is ready to serve
/// `forward_pass` calls indefinitely without re-loading.
/// 
/// Implementors: CandleBackend (CPU/reference), CubeclBackend (GPU/production).
pub trait LlmBackend: Send + Sync {
    /// Load weights from `path` (GGUF or SafeTensors directory).
    /// Returns metadata extracted from the model config.
    fn load_weights(&mut self, path: &Path) -> Result<ModelMeta>;

    /// Execute one forward pass over the batch.
    /// The block tables in `batch` are managed by the scheduler; 
    /// the backend must not allocate or free blocks.
    fn forward_pass(&self, batch: &BatchInput) -> Result<BatchOutput>;

    /// Apply sampling to logits. Separated from forward_pass so the 
    /// scheduler can apply speculative decoding or beam search on raw logits.
    fn sample(&self, logits: &[f32], params: &SampleParams, 
              token_history: &[TokenId]) -> Result<TokenId>;

    /// Return the KV cache configuration this backend requires.
    /// Called once by the scheduler at startup to size the block pool.
    fn kv_cache_config(&self) -> KvCacheConfig;
    
    /// Backend name for logging/metrics.
    fn name(&self) -> &str;

    /// `(in use, reserved)` bytes on the accelerator, where it reports them.
    fn device_memory(&self) -> Option<(u64, u64)> {
        None
    }

    /// Why this backend can never answer again (e.g. a rank of its group is
    /// gone); `None` while it can.
    fn failure(&self) -> Option<String> {
        None
    }

    /// Clean up any resources associated with the sequence (not its KV
    /// blocks: those are released by [`Self::release_blocks`]).
    fn clear_sequence(&self, _seq_id: SeqId) {}

    /// Whether a new sequence may start on full KV blocks that another
    /// sequence filled (prefix caching). Requires every layer's per-sequence
    /// state to live in the KV blocks (no recurrent state).
    fn supports_prefix_reuse(&self) -> bool {
        false
    }

    /// Declares, before `seq_id`'s first forward pass, that its first
    /// `cached_tokens` tokens already have KV in the leading blocks of its
    /// block table. Its first step then starts at that position.
    fn begin_sequence(&self, seq_id: SeqId, cached_tokens: usize) -> Result<()> {
        if cached_tokens == 0 {
            Ok(())
        } else {
            Err(anyhow::anyhow!("backend {} cannot start sequence {seq_id} on cached KV blocks", self.name()))
        }
    }

    /// Whether [`Self::rewind`] works and a batch may carry guesses. Like
    /// prefix reuse it needs all state of a sequence to be in the KV blocks.
    fn supports_rewind(&self) -> bool {
        false
    }

    /// Forgets all but the first `tokens` tokens of `seq_id`; its next step
    /// goes on from there.
    fn rewind(&self, seq_id: SeqId, _tokens: usize) -> Result<()> {
        Err(anyhow::anyhow!("backend {} cannot take back tokens of sequence {seq_id}", self.name()))
    }

    /// KV blocks the scheduler returned to its free pool: their contents
    /// will not be read again and may be dropped.
    fn release_blocks(&self, _blocks: &[BlockId]) {}

    /// Whether this backend can apply fine-tuning adapters per request.
    fn supports_adapters(&self) -> bool {
        false
    }

    /// Loads a fine-tuning adapter (PEFT directory or llama.cpp LoRA GGUF)
    /// under `id`; sequences select it through `BatchInput::adapters`.
    fn load_adapter(&self, id: crate::adapter::AdapterId, path: &std::path::Path) -> Result<()> {
        let _ = (id, path);
        Err(anyhow::anyhow!("backend {} does not support fine-tuning adapters", self.name()))
    }

    /// Whether a sequence can generate with `mix`: every adapter is loaded.
    fn check_adapters(&self, mix: &crate::adapter::AdapterMix) -> Result<()> {
        if mix.is_empty() {
            return Ok(());
        }
        Err(anyhow::anyhow!("backend {} does not support fine-tuning adapters", self.name()))
    }

    /// Drops adapter `id` (no-op if unknown).
    fn unload_adapter(&self, _id: crate::adapter::AdapterId) {}

    /// Upper bound on concurrently running sequences this backend can hold
    /// right now (e.g. per-sequence recurrent state vs. free device memory).
    /// The scheduler queues requests beyond it instead of failing the batch.
    /// `None` = no backend-imposed limit (the KV block pool still applies).
    fn max_running_sequences(&self) -> Option<usize> {
        None
    }

    /// Free caches that can be rebuilt (captured graphs, retired buffers)
    /// after a step ran out of device memory. Must not drop request state.
    fn release_cached_memory(&self) {}

    /// Get the EOS token ID for this backend, if one could be determined.
    ///
    /// Returns `None` rather than guessing when no EOS id can be resolved from
    /// GGUF metadata (`tokenizer.ggml.eos_token_id`), HF config
    /// (`eos_token_id`), or a best-effort tokenizer lookup — silently assuming
    /// Llama's `2` is correct for every model is wrong for many non-Llama
    /// tokenizers and causes generation to never stop correctly. Callers must
    /// handle `None` explicitly (e.g. rely on `max_new_tokens` alone, or
    /// resolve additional EOS candidates via the tokenizer as `chat.rs` does).
    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    /// Get EVERY EOS token id this model's own config/metadata declares as
    /// valid, not just one. Real HF checkpoints commonly declare
    /// `eos_token_id` as a LIST (e.g. Gemma/Llama-3/Qwen often ship both a
    /// pretraining EOS and a chat-template turn-end id this way) - treating
    /// only the first/a single value as "the" EOS silently misses the
    /// others. Default implementation degrades to the single-value method
    /// (existing backends that only ever had one real id keep working
    /// unchanged); `CandleBackend` overrides this with the real full list.
    fn eos_token_ids(&self) -> Vec<u32> {
        self.eos_token_id().into_iter().collect()
    }

    /// Set whether the backend should explicitly dequantize weights to F16.
    fn set_explicit_dequantize(&mut self, _val: bool) {}

    /// Set whether the backend should load embedding tables directly into VRAM.
    fn set_use_vram_embeddings(&mut self, _val: bool) {}
}

/// A reusable DummyBackend for testing.
pub struct DummyBackend {
    pub meta: ModelMeta,
}

impl Default for DummyBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl DummyBackend {
    pub fn new() -> Self {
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
                hidden_act: crate::types::HiddenAct::SiLU,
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
                image_sizing: None,
                audio_token_count: None,
                audio_tokens_follow_length: false,
                image_off: None,
                audio_off: None,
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
                bos_token_str: None,
                add_bos_token: false,
                bos_token_id: None,
                traced_attention: Vec::new(),
            }
        }
    }
}

impl LlmBackend for DummyBackend {
    fn load_weights(&mut self, _path: &Path) -> Result<ModelMeta> {
        Ok(self.meta.clone())
    }

    fn forward_pass(&self, input: &BatchInput) -> Result<BatchOutput> {
        let next_tokens = input.seq_ids.iter().map(|&id| (id % 100) as u32 + 2).collect();
        Ok(BatchOutput {
            seq_ids: input.seq_ids.clone(),
            next_tokens,
            logits: None,
        })
    }

    fn sample(&self, _logits: &[f32], _params: &SampleParams, _token_history: &[TokenId]) -> Result<TokenId> {
        Ok(42)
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
