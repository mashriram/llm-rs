//! What each model architecture computes, as far as its files do not say so.
//!
//! One table for GGUF files (`general.architecture`) and Hugging Face
//! checkpoints (`model_type`). An architecture that is not in it is not run by
//! the native graph: tensor names that look familiar say nothing about rotary
//! order, activation or residual layout. Hugging Face models outside the table
//! can still run from a graph traced from their own code (`graph.ir.json`).
//!
//! Every row is checked against transformers' logits, see
//! `tests/reference_tests.rs`.

use crate::types::HiddenAct;
use anyhow::{anyhow, Result};

/// Which values of a head rotate together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeOrder {
    /// `(i, i + d/2)`
    HalfSplit,
    /// `(2i, 2i + 1)`
    Interleaved,
    /// No rotary embedding.
    None,
}

/// What `sliding_window` in a `config.json` without `layer_types` means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Window {
    /// Nothing.
    Unused,
    /// Every layer slides.
    AllLayers,
    /// Layers from `max_window_layers` on, if `use_sliding_window` is set.
    OnRequest,
    /// All but every n-th layer: [`Arch::sliding_period`].
    Period,
}

#[derive(Debug, Clone, Copy)]
pub struct Arch {
    /// `model_type` in `config.json`; of multimodal models the text model's.
    pub hf: &'static [&'static str],
    /// `general.architecture` in GGUF files.
    pub gguf: &'static [&'static str],
    pub hf_rope: RopeOrder,
    pub gguf_rope: RopeOrder,
    /// MLP activation of GGUF files, which rarely state it.
    pub act: HiddenAct,
    /// Every n-th layer attends to everything, the others to the sliding
    /// window, where the file declares a window but no pattern.
    pub sliding_period: Option<usize>,
    /// Rotary base of sliding layers where it is not the model's own.
    pub sliding_theta: Option<f32>,
    /// Context scaling (`rope_scaling`) leaves the sliding layers alone.
    pub sliding_unscaled: bool,
    /// Which layers a `config.json` without `layer_types` slides.
    pub hf_window: Window,
    /// Rotary base of a `config.json` that states none.
    pub hf_theta: f32,
    /// Every n-th layer goes without rotary embedding.
    pub no_rope_period: Option<usize>,
    /// Beside sliding layers, those that attend to everything do too.
    pub full_without_rope: bool,
    /// Layer count of the size whose attention is scaled by
    /// `1/sqrt(hidden / heads)`; GGUF files do not carry the scale.
    pub hidden_scaled_layers: Option<usize>,
}

const LLAMA: Arch = Arch {
    hf: &[],
    gguf: &[],
    hf_rope: RopeOrder::HalfSplit,
    gguf_rope: RopeOrder::HalfSplit,
    act: HiddenAct::SiLU,
    sliding_period: None,
    sliding_theta: None,
    sliding_unscaled: false,
    hf_window: Window::Unused,
    hf_theta: 10_000.0,
    no_rope_period: None,
    full_without_rope: false,
    hidden_scaled_layers: None,
};

const ARCHS: &[Arch] = &[
    Arch { hf: &["llama", "internlm3", "iquestcoder", "mellum"], gguf: &["llama"], gguf_rope: RopeOrder::Interleaved, ..LLAMA },
    // Their GGUF files are `llama` ones.
    Arch { hf: &["mistral", "ministral"], gguf_rope: RopeOrder::Interleaved, hf_window: Window::AllLayers, ..LLAMA },
    Arch { hf: &["mixtral"], gguf_rope: RopeOrder::Interleaved, hf_window: Window::AllLayers, hf_theta: 1e6, ..LLAMA },
    Arch { hf: &["cwm"], gguf_rope: RopeOrder::Interleaved, hf_theta: 1e6, ..LLAMA },
    Arch { hf: &["ministral3"], gguf: &["mistral3"], gguf_rope: RopeOrder::Interleaved, ..LLAMA },
    Arch { hf: &["granite", "granite_swa"], gguf: &["granite", "granitemoe"], gguf_rope: RopeOrder::Interleaved, ..LLAMA },
    Arch { hf: &["smollm3"], gguf: &["smollm3"], gguf_rope: RopeOrder::Interleaved, no_rope_period: Some(4), hf_theta: 2e6, ..LLAMA },
    Arch { hf: &["ernie4_5"], gguf: &["ernie4_5"], hf_rope: RopeOrder::Interleaved, gguf_rope: RopeOrder::Interleaved, hf_theta: 5e5, ..LLAMA },
    Arch { hf: &["glm"], hf_rope: RopeOrder::Interleaved, ..LLAMA },
    Arch { hf: &["helium"], hf_rope: RopeOrder::Interleaved, hf_theta: 1e5, ..LLAMA },
    Arch { hf: &["qwen2", "qwen2_moe"], gguf: &["qwen2", "qwen2moe"], hf_window: Window::OnRequest, ..LLAMA },
    Arch { hf: &["qwen2_vl", "qwen2_5_vl"], gguf: &["qwen2vl"], hf_window: Window::OnRequest, hf_theta: 1e6, ..LLAMA },
    Arch { hf: &["qwen3", "qwen3_moe"], gguf: &["qwen3", "qwen3moe"], hf_window: Window::OnRequest, ..LLAMA },
    Arch { hf: &["qwen3_vl", "qwen3_vl_moe"], gguf: &["qwen3vl", "qwen3vlmoe"], hf_theta: 5e5, ..LLAMA },
    Arch { hf: &["qwen3_5", "qwen3_5_moe"], gguf: &["qwen35", "qwen35moe"], ..LLAMA },
    Arch { hf: &["phi3"], gguf: &["phi3"], hf_window: Window::AllLayers, ..LLAMA },
    Arch { hf: &["olmo2"], gguf: &["olmo2"], sliding_period: Some(4), sliding_unscaled: true, ..LLAMA },
    // GGUF files of OLMo 3 say olmo2.
    Arch { hf: &["olmo3"], sliding_period: Some(4), sliding_unscaled: true, hf_window: Window::Period, hf_theta: 5e5, ..LLAMA },
    Arch { hf: &["olmoe"], gguf: &["olmoe"], ..LLAMA },
    Arch { hf: &["seed_oss"], gguf: &["seed_oss"], ..LLAMA },
    Arch { hf: &["exaone4"], gguf: &["exaone4"], sliding_period: Some(4), hf_window: Window::Period, full_without_rope: true, ..LLAMA },
    Arch { hf: &["stablelm"], gguf: &["stablelm"], ..LLAMA },
    Arch { gguf: &["starcoder2"], act: HiddenAct::GeLU, ..LLAMA },
    Arch { hf: &["nemotron"], gguf: &["nemotron"], act: HiddenAct::ReLU2, ..LLAMA },
    Arch { gguf: &["nemotron_h"], hf_rope: RopeOrder::None, gguf_rope: RopeOrder::None, act: HiddenAct::ReLU2, ..LLAMA },
    Arch { hf: &["arcee"], gguf: &["arcee"], gguf_rope: RopeOrder::Interleaved, act: HiddenAct::ReLU2, ..LLAMA },
    Arch { hf: &["gemma"], gguf: &["gemma"], act: HiddenAct::GeLU, ..LLAMA },
    Arch { hf: &["gemma2", "vaultgemma"], gguf: &["gemma2"], act: HiddenAct::GeLU, sliding_period: Some(2), hf_window: Window::Period, hidden_scaled_layers: Some(46), ..LLAMA },
    Arch {
        hf: &["gemma3"],
        gguf: &["gemma3"],
        act: HiddenAct::GeLU,
        sliding_period: Some(6),
        sliding_theta: Some(10_000.0),
        sliding_unscaled: true,
        hf_window: Window::Period,
        hf_theta: 1e6,
        hidden_scaled_layers: Some(62),
        ..LLAMA
    },
    Arch { hf: &["gemma4", "gemma4_unified"], gguf: &["gemma4"], act: HiddenAct::GeLU, sliding_theta: Some(10_000.0), sliding_unscaled: true, hf_theta: 1e6, ..LLAMA },
];

/// Architectures whose tensor names may look like a supported one's, and what
/// they compute that the native graph does not. HF and GGUF names.
const MISSING: &[(&[&str], &str)] = &[
    (
        &["cohere", "cohere2", "cohere2_moe", "command-r", "phi", "phi2", "gptneox", "gpt_neox", "falcon", "gptj", "plm", "codegen"],
        "attention and MLP run in parallel on one norm",
    ),
    (&["gpt2", "gpt_bigcode", "starcoder", "opt", "biogpt", "xglm"], "learned position embeddings"),
    (&["bloom", "mpt", "refact", "jais", "baichuan"], "ALiBi position bias"),
    (&["olmo"], "norms without weights and clamped QKV"),
    (&["deepseek2", "deepseek_v2", "deepseek_v3", "deepseek_v32", "glm-dsa", "mistral4"], "multi-head latent attention"),
    (&["llama4", "llama4_text"], "Q/K norms without weights and chunked attention"),
    (&["gemma3n", "gemma3n_text"], "AltUp and LAuReL blocks"),
    (&["glm4moe", "glm4_moe", "dots1", "bailingmoe", "bailingmoe2", "minimax-m2", "minimax_m2"], "its expert router"),
    (&["phimoe", "flex_olmo"], "its expert block"),
    (&["minicpm", "minicpm3"], "depth-scaled residuals"),
    (&["gpt-oss", "gpt_oss"], "its MLP and expert format"),
    (&["dream", "llada", "llada-moe", "rnd1"], "text diffusion"),
    (&["bert", "modern-bert", "nomic-bert", "nomic-bert-moe", "neo-bert", "jina-bert-v2", "jina-bert-v3", "eurobert", "gemma-embedding", "llama-embed", "t5encoder"], "an encoder, which generates no text"),
    (&["granitehybrid", "falcon-h1", "jamba", "mamba", "mamba2", "rwkv6", "rwkv7", "lfm2", "plamo2", "kimi-linear", "qwen3next", "nemotron_h_moe"], "its mix of attention with recurrent or convolution layers"),
];

fn unsupported(kind: &str, name: &str) -> anyhow::Error {
    match MISSING.iter().find(|(names, _)| names.contains(&name)) {
        Some((_, what)) => anyhow!("{kind} architecture {name:?} is not supported: {what} is not implemented"),
        None => anyhow!("{kind} architecture {name:?} is not supported: how it computes is not known to this version"),
    }
}

impl Arch {
    pub fn of_gguf(name: &str) -> Result<&'static Self> {
        ARCHS.iter().find(|a| a.gguf.contains(&name)).ok_or_else(|| unsupported("GGUF", name))
    }

    /// Of a Hugging Face `config.json`.
    pub fn of_config(config: &serde_json::Value) -> Result<&'static Self> {
        let name = hf_model_type(config).ok_or_else(|| anyhow!("config.json does not declare a model_type"))?;
        ARCHS.iter().find(|a| a.hf.contains(&name)).ok_or_else(|| unsupported("Hugging Face", name))
    }

    /// Whether GGUF files of this architecture hold the output rows of the Q
    /// and K projections in another order than its Hugging Face checkpoints.
    /// The converters reorder them for an engine that rotates neighbouring
    /// values where transformers rotates the two halves.
    pub fn gguf_reorders_qk(&self) -> bool {
        self.gguf_rope == RopeOrder::Interleaved && self.hf_rope == RopeOrder::HalfSplit
    }

    /// Which layers slide, for a file that declares a window without saying.
    pub fn sliding_layers(&self, period: Option<usize>, layers: usize) -> Option<Vec<bool>> {
        let n = period.or(self.sliding_period)?;
        Some((0..layers).map(|i| n == 0 || i % n < n - 1).collect())
    }

    /// Which layers go without rotary embedding. `sliding`: which ones slide,
    /// in a model that declares a window.
    pub fn no_rope_layers(&self, rope: RopeOrder, sliding: Option<&[bool]>, layers: usize) -> Vec<bool> {
        let slides = |i: usize| sliding.is_none_or(|s| s.get(i) == Some(&true));
        (0..layers)
            .map(|i| rope == RopeOrder::None || self.no_rope_period.is_some_and(|n| (i + 1) % n == 0) || self.full_without_rope && !slides(i))
            .collect()
    }
}

/// Settings of supported architectures that change the math in a way the
/// native graph does not follow. Fails on the first one that is on.
pub fn check_settings(config: &serde_json::Value) -> Result<()> {
    const KEYS: &[(&str, &str)] = &[
        ("use_parallel_residual", "parallel attention and MLP"),
        ("clip_qkv", "clamped queries, keys and values"),
        ("use_bidirectional_attention", "bidirectional attention"),
        ("alibi", "ALiBi position bias"),
    ];
    let text = config.get("text_config").unwrap_or(config);
    for (key, what) in KEYS {
        let on = match text.get(key).or_else(|| config.get(key)) {
            None | Some(serde_json::Value::Null) => false,
            Some(serde_json::Value::Bool(b)) => *b,
            // Gemma 4: "vision" concerns image tokens alone.
            Some(serde_json::Value::String(s)) => s == "all",
            Some(_) => true,
        };
        if on {
            return Err(anyhow!("config.json sets {key}: {what} is not implemented"));
        }
    }
    Ok(())
}

/// The text model's type: `gemma3_text` and `gemma3` are both `gemma3`.
pub fn hf_model_type(config: &serde_json::Value) -> Option<&str> {
    let text = config.get("text_config").and_then(|t| t.get("model_type")).and_then(|t| t.as_str());
    let top = config.get("model_type").and_then(|t| t.as_str());
    let name = match (text, top) {
        (Some(t), _) => t,
        // The type transformers assumes for the text model of these.
        (None, Some("llava" | "llava_next" | "llava_next_video" | "vipllava" | "video_llava" | "idefics3" | "smolvlm")) => "llama",
        (None, Some("mistral3" | "pixtral")) => "mistral",
        (None, Some(t)) => t,
        (None, None) => return None,
    };
    Some(name.strip_suffix("_text").unwrap_or(name))
}
