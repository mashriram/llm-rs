use serde::{Serialize, Deserialize};

/// A unique identifier for a sequence within the scheduler.
/// Monotonically increasing. Never reused within a session.
pub type SeqId = u64;

/// A token identifier (index into vocabulary).
pub type TokenId = u32;

/// A physical block identifier in the PagedAttention block pool.
/// Valid range: 0..BlockPool::capacity(). u32 to keep block tables cache-friendly.
pub type BlockId = u32;

/// Convenience alias for the GGUF metadata map type used throughout the engine.
pub type GgufMeta = std::collections::HashMap<String, candle_core::quantized::gguf_file::Value>;


pub use llm_kernel::{HiddenAct, KvDtype, SampleParams};

/// Single source of truth for detecting whether a model belongs to the Gemma family.
///
/// This drives numerically-significant, model-agnostic-in-name-only behavior
/// (RMSNorm formula, `embed_scale`, GeLU activation fallback, default EOS string)
/// wherever no more-specific metadata/tensor-presence signal is available.
/// Both the GGUF loading path (`backends/candle.rs`, which only has a single
/// `general.architecture` string) and the HF config.json path
/// (`model/config.rs`, which has both `model_type` and an `architectures` list)
/// call this SAME function so the heuristic can't drift between the two independently.
///
/// NOTE: any Gemma fork/variant whose architecture string isn't in this exact list
/// will NOT get Gemma-specific handling. Prefer deriving behavior from generic,
/// metadata/tensor-presence-driven flags (e.g. `ModelMeta::tie_word_embeddings`,
/// which is computed from actual tensor presence and is correct for non-Gemma
/// tied-embedding models too) instead of extending this list, wherever feasible.
pub fn is_gemma_arch(arch_or_model_type: &str, architectures: &[String]) -> bool {
    arch_or_model_type == "gemma"
        || arch_or_model_type == "gemma2"
        || arch_or_model_type == "gemma3"
        || arch_or_model_type == "gemma3n"
        || arch_or_model_type == "gemma4"
        || architectures.iter().any(|a| a.contains("Gemma"))
}

/// How a vision encoder sizes its input images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImageSizing {
    /// Every image is scaled to a `side x side` square and becomes `tokens`
    /// embeddings: the encoder's position table covers one grid only.
    Fixed { side: usize, tokens: usize },
    /// An image keeps its shape. Both sides become multiples of `align`
    /// pixels, and every `align x align` square becomes one embedding.
    Native { align: usize, min_tokens: usize, max_tokens: usize },
}

impl ImageSizing {
    /// `(width, height)` in pixels a `width x height` image is scaled to: the
    /// nearest multiple of `align`, or as close to the original shape as the
    /// token limits allow.
    pub fn target(self, width: usize, height: usize) -> (usize, usize) {
        let (align, min_tokens, max_tokens) = match self {
            ImageSizing::Fixed { side, .. } => return (side, side),
            ImageSizing::Native { align, min_tokens, max_tokens } => (align, min_tokens, max_tokens),
        };
        // Sides in units of `align`.
        let (w, h) = (width.max(1) as f64 / align as f64, height.max(1) as f64 / align as f64);
        let round = |x: f64| (x.round_ties_even() as usize).max(1);
        let (mut cols, mut rows) = (round(w), round(h));
        if cols * rows > max_tokens {
            let shrink = (w * h / max_tokens as f64).sqrt();
            let floor = |x: f64| ((x / shrink).floor() as usize).max(1);
            (cols, rows) = (floor(w), floor(h));
            // A very long image has its short side raised to one unit.
            if cols >= rows {
                cols = cols.min(max_tokens / rows);
            } else {
                rows = rows.min(max_tokens / cols);
            }
        } else if cols * rows < min_tokens {
            let grow = (min_tokens as f64 / (w * h)).sqrt();
            let ceil = |x: f64| ((x * grow).ceil() as usize).max(1);
            (cols, rows) = (ceil(w), ceil(h));
            if cols * rows > max_tokens {
                if cols >= rows {
                    cols = (max_tokens / rows).max(1);
                } else {
                    rows = (max_tokens / cols).max(1);
                }
            }
        }
        (cols * align, rows * align)
    }

    /// Embeddings of a `width x height` image.
    pub fn tokens(self, width: usize, height: usize) -> usize {
        match self {
            ImageSizing::Fixed { tokens, .. } => tokens,
            ImageSizing::Native { align, .. } => {
                let (w, h) = self.target(width, height);
                (w / align) * (h / align)
            }
        }
    }

    /// `(rows, columns)` those embeddings form, `None` if they form no grid.
    pub fn grid(self, width: usize, height: usize) -> Option<(usize, usize)> {
        match self {
            ImageSizing::Fixed { tokens, .. } => {
                let side = tokens.isqrt();
                (side * side == tokens).then_some((side, side))
            }
            ImageSizing::Native { align, .. } => {
                let (w, h) = self.target(width, height);
                Some((h / align, w / align))
            }
        }
    }
}

#[cfg(test)]
mod image_sizing_tests {
    use super::ImageSizing;

    #[test]
    fn native_sizes_keep_the_shape_within_the_limits() {
        let s = ImageSizing::Native { align: 32, min_tokens: 8, max_tokens: 2116 };
        assert_eq!(s.target(672, 672), (672, 672));
        assert_eq!(s.target(1000, 500), (992, 512));
        assert_eq!((s.tokens(1000, 500), s.grid(1000, 500)), (31 * 16, Some((16, 31))));
        // Small ones grow, large ones shrink, both without changing shape much.
        assert_eq!(s.target(20, 20), (96, 96));
        let (w, h) = s.target(8000, 4000);
        assert!(w * h <= 2116 * 32 * 32 && w * h > 2000 * 32 * 32 && (w as f64 / h as f64 - 2.0).abs() < 0.1, "{w}x{h}");
    }

    #[test]
    fn token_limits_hold_for_every_shape() {
        for (min_tokens, max_tokens) in [(8, 2116), (70, 280), (280, 280), (1, 1)] {
            let s = ImageSizing::Native { align: 48, min_tokens, max_tokens };
            for w in [1, 7, 47, 48, 200, 999, 5000, 60000] {
                for h in [1, 30, 48, 131, 1024, 60000] {
                    let (tw, th) = s.target(w, h);
                    assert!(tw >= 48 && th >= 48 && tw % 48 == 0 && th % 48 == 0, "{w}x{h} -> {tw}x{th}");
                    assert!(s.tokens(w, h) <= max_tokens, "{w}x{h} -> {tw}x{th}");
                }
            }
        }
    }

    #[test]
    fn fixed_sizes_are_square() {
        let s = ImageSizing::Fixed { side: 384, tokens: 729 };
        assert_eq!((s.target(100, 900), s.tokens(100, 900), s.grid(100, 900)), ((384, 384), 729, Some((27, 27))));
        assert_eq!(ImageSizing::Fixed { side: 384, tokens: 730 }.grid(1, 1), None);
    }
}

/// Static metadata extracted from a model's config file.
/// Populated once at load time; never mutated during inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMeta {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,       // may differ from n_heads (GQA)
    pub head_dim: usize,
    pub intermediate_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub weight_dtype: WeightDtype,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub hidden_act: HiddenAct,
    pub no_rope_layers: Vec<bool>,
    pub has_vision_encoder: bool,
    pub vision_hidden_dim: Option<usize>,
    pub vision_patch_size: Option<usize>,
    pub vision_image_size: Option<usize>,
    pub vision_num_layers: Option<usize>,
    pub vision_num_heads: Option<usize>,
    pub vision_projection_dim: Option<usize>,
    pub spatial_merge_size: Option<usize>,
    pub is_deepstack_layers: Option<Vec<bool>>,
    pub projector_type: Option<String>,
    pub has_audio_encoder: bool,
    pub audio_hidden_dim: Option<usize>,
    pub audio_block_count: Option<usize>,
    pub audio_embedding_length: Option<usize>,
    pub audio_num_mel_bins: Option<usize>,
    /// The size images are scaled to and the embeddings they become, checked
    /// at load time by running the encoder once. The prompt must carry exactly
    /// that many image placeholder tokens per image.
    #[serde(default)]
    pub image_sizing: Option<ImageSizing>,
    /// Same for one audio clip (for the probe's one-second clip where
    /// `audio_tokens_follow_length`).
    #[serde(default)]
    pub audio_token_count: Option<usize>,
    /// The number of audio embeddings depends on the clip's length (see
    /// `media::inspect`) instead of being `audio_token_count` for every clip.
    #[serde(default)]
    pub audio_tokens_follow_length: bool,
    /// Why the model's image or audio encoder cannot be used, where it has one.
    #[serde(default)]
    pub image_off: Option<String>,
    #[serde(default)]
    pub audio_off: Option<String>,
    pub shared_kv_layers: Option<usize>,
    pub sliding_window_pattern: Option<Vec<bool>>,
    pub sliding_window: Option<usize>,
    pub key_length: Option<usize>,
    pub key_length_swa: Option<usize>,
    pub rope_theta_swa: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub is_gemma: bool,
    pub ple_dim: Option<usize>,
    pub embed_scale: Option<f32>,
    /// Multiplier applied to attention and MLP residual branches before Add
    /// (GGUF `{arch}.residual_scale`, HF `residual_multiplier` — e.g. Granite, µP).
    pub residual_scale: Option<f32>,
    /// Explicit attention QK softmax scale override
    /// (GGUF `{arch}.attention.scale`, HF `attention_multiplier` or `1/sqrt(query_pre_attn_scalar)`).
    pub attention_scale: Option<f32>,
    /// Direct multiplier applied to final LM head logits
    /// (GGUF `{arch}.logit_scale` -> `1/v`, HF `logits_scaling` -> `1/v`, HF `logit_scale` -> `v`).
    pub logit_scale: Option<f32>,
    /// Number of active experts per token for MoE layers
    /// (GGUF `{arch}.expert_used_count`, HF `num_experts_per_tok`).
    pub num_experts_per_tok: Option<usize>,
    /// Whether to renormalize Top-K router probabilities (HF `norm_topk_prob`, default `true`).
    pub norm_topk_prob: bool,
    /// GGUF general.architecture value (e.g. "gemma4", "qwen3vl", "smollm3")
    pub arch: String,
    /// Raw Jinja2 chat template string from tokenizer.chat_template GGUF metadata
    pub chat_template: Option<String>,
    /// The tokenizer's end and begin tokens as text; chat templates write them.
    pub eos_token_str: Option<String>,
    #[serde(default)]
    pub bos_token_str: Option<String>,
    /// Whether this tokenizer's own convention is to prepend a BOS token to
    /// every prompt (GGUF's real `tokenizer.ggml.add_bos_token` / HF's real
    /// `tokenizer_config.json`'s `add_bos_token`) - a real, generic signal,
    /// not an `is_gemma` special case (Gemma just happens to be the family
    /// whose GGUF exports declare this `true` in every checkpoint checked so
    /// far; any other architecture that declares it the same way gets the
    /// same correct behavior for free).
    pub add_bos_token: bool,
    /// The real BOS token id this tokenizer declares, when known.
    pub bos_token_id: Option<u32>,
    /// The attentions of a traced graph in the order they run; empty for a
    /// native one. See [`ModelMeta::follow_trace`].
    #[serde(default)]
    pub traced_attention: Vec<TracedAttention>,
}

/// What a traced graph says about one of its attentions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TracedAttention {
    pub head_dim: usize,
    pub n_kv_heads: usize,
    /// Tokens each one sees up to itself; `None` for all.
    pub window: Option<usize>,
    /// Factor on the scores, unless it is `1 / sqrt(head_dim)`.
    pub scale: Option<f32>,
    /// Scores `x` become `cap * tanh(x / cap)`.
    #[serde(default)]
    pub softcap: Option<f32>,
    /// One more score for each head, whose value is zero; empty for none.
    #[serde(default)]
    pub sinks: Vec<f32>,
    /// For each head, what a score gains per token that its key is later than
    /// the query (ALiBi); empty for none.
    #[serde(default)]
    pub slopes: Vec<f32>,
    /// Tokens see only those since the last multiple of it.
    #[serde(default)]
    pub chunk: Option<usize>,
    /// Its mask is computed from the tokens, see [`crate::graph::TokenMask`].
    #[serde(default)]
    pub token_mask: bool,
}

impl ModelMeta {
    /// Describes the attentions of a traced graph. All other math is in the
    /// graph itself, so whatever the config said about it is dropped here.
    pub fn follow_trace(&mut self, mut attention: Vec<TracedAttention>) {
        // Files of older exporters do not count the KV heads.
        attention.iter_mut().filter(|a| a.n_kv_heads == 0).for_each(|a| a.n_kv_heads = self.n_kv_heads);
        self.shared_kv_layers = None;
        self.sliding_window_pattern = None;
        self.attention_scale = None;
        self.ple_dim = None;
        self.n_layers = self.n_layers.max(attention.len());
        self.traced_attention = attention;
    }

    pub fn get_n_kv_heads(&self, l_idx: usize) -> usize {
        self.traced_attention.get(l_idx).map_or(self.n_kv_heads, |a| a.n_kv_heads)
    }

    pub fn get_attention_scale(&self, l_idx: usize) -> Option<f32> {
        self.traced_attention.get(l_idx).map_or(self.attention_scale, |a| a.scale)
    }

    /// An attention that is more than a softmax of scaled scores, which only
    /// the formulation in tensor operations computes.
    pub fn has_special_scores(&self) -> bool {
        self.traced_attention.iter().any(|a| a.softcap.is_some() || !a.sinks.is_empty() || !a.slopes.is_empty() || a.chunk.is_some() || a.token_mask)
    }

    pub fn is_kv_shared(&self, l_idx: usize) -> bool {
        if let Some(shared_kv_layers) = self.shared_kv_layers {
            l_idx >= self.n_layers.saturating_sub(shared_kv_layers)
        } else {
            false
        }
    }

    pub fn get_kv_source_layer(&self, l_idx: usize) -> usize {
        if !self.is_kv_shared(l_idx) {
            return l_idx;
        }
        
        let is_swa = self.is_swa_layer(l_idx);
        let first_shared_idx = self.n_layers.saturating_sub(self.shared_kv_layers.unwrap_or(0));
        
        for prev_idx in (0..first_shared_idx).rev() {
            if self.is_swa_layer(prev_idx) == is_swa {
                return prev_idx;
            }
        }
        
        0
    }

    pub fn is_swa_layer(&self, l_idx: usize) -> bool {
        if let Some(ref pattern) = self.sliding_window_pattern {
            if l_idx < pattern.len() {
                return pattern[l_idx];
            }
        }
        false
    }

    pub fn get_head_dim(&self, l_idx: usize) -> usize {
        if let Some(a) = self.traced_attention.get(l_idx) {
            return a.head_dim;
        }
        if self.is_swa_layer(l_idx) {
            self.key_length_swa.or(self.key_length).unwrap_or(self.head_dim)
        } else {
            self.key_length.unwrap_or(self.head_dim)
        }
    }

    pub fn get_rope_theta(&self, l_idx: usize) -> f32 {
        if self.is_swa_layer(l_idx) {
            self.rope_theta_swa.unwrap_or(self.rope_theta)
        } else {
            self.rope_theta
        }
    }

    pub fn get_sliding_window_len(&self, l_idx: usize) -> Option<usize> {
        if let Some(a) = self.traced_attention.get(l_idx) {
            return a.window;
        }
        if self.is_swa_layer(l_idx) {
            Some(self.sliding_window.unwrap_or(4096))
        } else {
            None
        }
    }
}


/// Tokens that end a turn or a text in one chat format or another. A model
/// whose vocabulary has one stops there, whether its files say so or not.
pub const END_TOKENS: &[&str] = &[
    "<|im_end|>", "<end_of_turn>", "<turn|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "<|end_of_text|>", "<|endoftext|>", "</s>",
];

/// Weight quantization format. Maps to MLC-LLM's dtype strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum WeightDtype {
    F32,
    F16,
    BF16,
    Q8_0,    // 8-bit symmetric, scale per 32-weight block (GGML block-quantized layout)
    Q4_0,    // 4-bit symmetric, scale per 32-weight block
    Q4_K,    // 4-bit with k-means quantization (GGUF)
    /// Plain signed-byte tensor with NO embedded per-block scale — e.g. raw
    /// SafeTensors `I8` tensors. Distinct from `Q8_0`: a `Q8_0`-aware
    /// dequantizer expects 34-byte blocks (f16 scale + 32 i8 values) and would
    /// silently misinterpret a raw `I8` tensor's bytes if the two were conflated.
    I8,
}

/// Configuration for the KV cache, derived from ModelMeta at load time.
#[derive(Debug, Clone, Copy)]
pub struct KvCacheConfig {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,     // tokens per physical block (default: 16)
    pub dtype: KvDtype,
}

// `KvDtype` is re-exported from `llm_kernel` above.

/// Where one image/audio input comes from. Raw bytes are the server path
/// (base64 `data:` URLs decoded at the HTTP layer); `Path` is for local CLI
/// tools. The HTTP layer must never turn a client-supplied string into a
/// `Path` - that would let any client read files off the server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaSource {
    Path(std::path::PathBuf),
    Bytes(std::sync::Arc<[u8]>),
}

impl MediaSource {
    /// Short human-readable description for logs/errors (never the bytes).
    pub fn describe(&self) -> String {
        match self {
            MediaSource::Path(p) => p.display().to_string(),
            MediaSource::Bytes(b) => format!("<{} bytes in memory>", b.len()),
        }
    }
}

/// Per-request multimodal inputs. Each entry is matched, in order, to one
/// placeholder-token run in the prompt (image k -> k-th image run). This
/// travels WITH the request through the scheduler into the backend - there is
/// deliberately no process-global "active image", which would leak one
/// request's image into every other concurrent request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaInputs {
    pub images: Vec<MediaSource>,
    pub audio: Vec<MediaSource>,
}

impl MediaInputs {
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.audio.is_empty()
    }
}

/// A single request from the HTTP layer to the scheduler.
#[derive(Debug, Clone)]
pub struct InferRequest {
    pub seq_id: SeqId,
    pub prompt_tokens: Vec<TokenId>,
    pub max_new_tokens: usize,
    pub sample_params: SampleParams,
    /// Images/audio for this request's prompt (empty for text-only).
    pub media: MediaInputs,
    /// Fine-tuning adapters to generate with (empty = base model).
    pub adapters: crate::adapter::AdapterMix,
    /// What the answer has to look like, if anything.
    pub constraint: Option<Box<crate::constraint::Constraint>>,
}

// `SampleParams` is re-exported from `llm_kernel` above.

/// Input to a single forward pass: a batch of sequences.
/// Prefill and decode sequences may be mixed (Varlen path).
#[derive(Debug, Clone)]
pub struct BatchInput {
    pub seq_ids: Vec<SeqId>,
    pub token_ids: Vec<TokenId>,       // flattened; use cu_seqlens to index
    pub cu_seqlens: Vec<u32>,          // cumulative sequence lengths (len = batch+1)
    pub block_tables: Vec<Vec<BlockId>>, // per-sequence logical->physical mapping
    pub is_prefill: Vec<bool>,         // per-sequence flag
    /// Per-sequence media, aligned with `seq_ids`. Only populated for a
    /// sequence's prefill step (decode steps never re-splice). May be empty
    /// as a whole, meaning no sequence in this batch carries media.
    pub media: Vec<std::sync::Arc<MediaInputs>>,
    /// Per-sequence: does the caller need this sequence's full logits row
    /// (CPU-side sampling)? Rows that don't are reduced to their argmax on
    /// the device and never copied back. Empty = every row is needed.
    pub need_logits: Vec<bool>,
    /// Per-sequence on-device sampling: `Some(params)` -> the backend draws
    /// the next token itself (no logits transfer); `None` -> argmax (or the
    /// raw row when `need_logits` asks for it). Empty = argmax for all.
    pub sampling: Vec<Option<SampleParams>>,
    /// Token history per sequence, filled only for rows whose repetition
    /// penalty is active (empty otherwise).
    pub penalty_tokens: Vec<Vec<TokenId>>,
    /// Per-sequence fine-tuning adapters, aligned with `seq_ids`. Empty = no
    /// adapters in this batch.
    pub adapters: Vec<crate::adapter::AdapterMix>,
    /// Per sequence: how many of its last tokens are guesses at what the model
    /// will say. The output has a row for the token before the first guess and
    /// for each guess. Empty = no guesses.
    pub guesses: Vec<usize>,
}

impl BatchInput {
    /// `(sequence, token)` of every row of the output, both as indices into
    /// this batch: the last token of each sequence, and those before its guesses.
    pub fn output_rows(&self) -> Vec<(usize, u32)> {
        let ends = self.cu_seqlens.iter().skip(1).enumerate();
        ends.flat_map(|(i, &end)| {
            let guesses = self.guesses.get(i).copied().unwrap_or(0) as u32;
            (end.saturating_sub(guesses + 1)..end).map(move |t| (i, t))
        })
        .collect()
    }

    /// The batch reduced to the sequences at `rows`, in that order.
    pub fn select(&self, rows: &[usize]) -> Self {
        fn pick<T: Clone>(v: &[T], rows: &[usize]) -> Vec<T> {
            // Optional per-sequence lists are empty when unused.
            rows.iter().filter_map(|&i| v.get(i).cloned()).collect()
        }
        let (mut token_ids, mut cu_seqlens) = (Vec::new(), vec![0]);
        for &i in rows {
            let (a, b) = (self.cu_seqlens[i] as usize, self.cu_seqlens[i + 1] as usize);
            token_ids.extend_from_slice(&self.token_ids[a..b]);
            cu_seqlens.push(token_ids.len() as u32);
        }
        Self {
            seq_ids: pick(&self.seq_ids, rows),
            token_ids,
            cu_seqlens,
            block_tables: pick(&self.block_tables, rows),
            is_prefill: pick(&self.is_prefill, rows),
            media: pick(&self.media, rows),
            need_logits: pick(&self.need_logits, rows),
            sampling: pick(&self.sampling, rows),
            penalty_tokens: pick(&self.penalty_tokens, rows),
            adapters: pick(&self.adapters, rows),
            guesses: pick(&self.guesses, rows),
        }
    }
}

/// Output from a single forward pass.
#[derive(Debug, Clone)]
pub struct BatchOutput {
    pub seq_ids: Vec<SeqId>,
    /// One per row of [`BatchInput::output_rows`]: one per sequence, and one
    /// more for each guess.
    pub next_tokens: Vec<TokenId>,
    /// Raw logits of the rows the caller asked for (the others are empty). A
    /// row without a single number is always here: its `next_tokens` entry
    /// means nothing, and sampling it reports the error.
    pub logits: Option<Vec<Vec<f32>>>,
}
