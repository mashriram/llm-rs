//! Backend, tokenizer and EOS resolution for a model path.

use std::path::{Path, PathBuf};
use tracing::{warn, info};

use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::ModelMeta;

/// Load a `CandleBackend` from `model_path`, applying the given flags.
/// Returns an actionable error (not a raw io::Error debug-print) if the path
/// doesn't exist.
pub fn load_candle_backend(
    model_path: &Path,
    explicit_dequantize: bool,
    use_vram_embeddings: bool,
    mmproj_path: Option<PathBuf>,
) -> anyhow::Result<(Box<dyn LlmBackend>, ModelMeta)> {
    load_candle_backend_on_device_tp(
        model_path,
        explicit_dequantize,
        use_vram_embeddings,
        mmproj_path,
        0,
        None,
    )
}

/// Load a `CandleBackend` pinned to a specific CUDA GPU ordinal (used by multi-GPU
/// tensor-parallel serving ranks in `llm serve --tp-size N --tp-rank R`).
pub fn load_candle_backend_on_device(
    model_path: &Path,
    explicit_dequantize: bool,
    use_vram_embeddings: bool,
    mmproj_path: Option<PathBuf>,
    cuda_device_id: usize,
) -> anyhow::Result<(Box<dyn LlmBackend>, ModelMeta)> {
    load_candle_backend_on_device_tp(model_path, explicit_dequantize, use_vram_embeddings, mmproj_path, cuda_device_id, None)
}

/// [`load_candle_backend_on_device`] as one rank of a tensor-parallel group:
/// the backend loads only this rank's weight shards.
pub fn load_candle_backend_on_device_tp(
    model_path: &Path,
    explicit_dequantize: bool,
    use_vram_embeddings: bool,
    mmproj_path: Option<PathBuf>,
    cuda_device_id: usize,
    tp: Option<std::sync::Arc<dyn llm_core::tp::Collective>>,
) -> anyhow::Result<(Box<dyn LlmBackend>, ModelMeta)> {
    if !model_path.exists() {
        anyhow::bail!(
            "model file not found at {}: pass a valid --model-path",
            model_path.display()
        );
    }
    let mut backend = Box::new(CandleBackend::new());
    backend.set_cuda_device_id(cuda_device_id);
    if let Some(tp) = tp {
        backend.set_tensor_parallel(tp);
    }
    if explicit_dequantize {
        backend.set_explicit_dequantize(true);
    }
    if use_vram_embeddings {
        backend.set_use_vram_embeddings(true);
    }
    if let Some(p) = mmproj_path {
        backend.set_mmproj_path(p);
    }
    let meta = backend.load_weights(model_path).map_err(|e| {
        anyhow::anyhow!(
            "failed to load model weights from {}: {}",
            model_path.display(),
            e
        )
    })?;
    if std::env::var_os("LLM_DUMP_META").is_some() {
        eprintln!("[LLM_DUMP_META] {}", serde_json::to_string(&meta).unwrap_or_default());
    }
    Ok((backend, meta))
}

/// Resolve the set of token ids that should terminate generation: the
/// backend's own EOS id(s) (if it could determine any — see
/// `LlmBackend::eos_token_ids`'s doc comment; a model whose metadata omits
/// this is not assumed to use Llama's `2`), plus any of the common
/// chat-turn end markers that exist in this tokenizer's vocabulary (a real
/// checkpoint's `generation_config.json`/config/GGUF metadata already
/// covers most of these when present; this is a defense-in-depth fallback
/// for the ones it doesn't).
pub fn resolve_eos_token_ids(backend: &dyn LlmBackend, tokenizer: &LlmTokenizer) -> Vec<u32> {
    let mut ids = backend.eos_token_ids();
    if ids.is_empty() {
        tracing::warn!(
            "no EOS token id could be determined for this model; relying on \
             --max-new-tokens and known chat-template stop strings only"
        );
    }
    for tok in &["<|im_end|>", "<end_of_turn>", "<turn|>"] {
        if let Some(id) = tokenizer.token_to_id(tok) {
            ids.push(id);
        }
    }
    ids
}

/// Resolve the tokenizer.json path for `model_path`: look for `tokenizer.json`
/// next to the model file (or inside the model directory). No model-specific
/// guessing — if it isn't found, return a clear, actionable error telling the
/// caller to pass `--tokenizer-path` explicitly (audit finding #6: this used
/// to hardcode fallback guesses for two specific Qwen checkpoints).
pub fn resolve_tokenizer_path(model_path: &Path) -> anyhow::Result<PathBuf> {
    let candidate = if model_path.is_file() {
        let parent = model_path.parent().ok_or_else(|| {
            anyhow::anyhow!(
                "model_path {:?} has no parent directory to look for a tokenizer in; pass --tokenizer-path explicitly",
                model_path
            )
        })?;
        parent.join("tokenizer.json")
    } else {
        model_path.join("tokenizer.json")
    };

    if candidate.exists() {
        Ok(candidate)
    } else {
        anyhow::bail!(
            "no tokenizer.json found at {} (next to model_path {}); pass --tokenizer-path explicitly with the path to a compatible tokenizer.json",
            candidate.display(),
            model_path.display()
        )
    }
}

/// Log, once at startup, which accelerator backends this binary was actually
/// compiled with support for, and warn loudly if the detected hardware
/// doesn't match what's compiled in.
pub fn log_compiled_backend_support() {
    let cuda_compiled = cfg!(feature = "cuda");
    let metal_compiled = cfg!(feature = "metal");

    info!(
        "Compiled accelerator support: cuda={} metal={} (cpu is always available)",
        cuda_compiled, metal_compiled
    );

    match missing_gpu_support() {
        Some(text) => warn!("{text}"),
        None => info!("Detected hardware backend: {:?}", llm_core::profile::HardwareProfile::get().backend),
    }
}

/// What to tell the user if this machine has a GPU that this build cannot use.
/// `HardwareProfile` does not say so: it only sees what is compiled in.
pub fn missing_gpu_support() -> Option<String> {
    let (gpu, feature) = if llm_core::profile::env_flag("LLM_FORCE_CPU") || cfg!(any(feature = "cuda", feature = "metal", feature = "vulkan")) {
        return None;
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        ("an Apple GPU", "metal")
    } else if llm_core::profile::query_nvidia_smi().is_some() {
        ("an NVIDIA GPU", "cuda")
    } else {
        return None;
    };
    Some(format!("this machine has {gpu}, but llm-rs was built without support for it and runs on the CPU; build it with `--features {feature}`"))
}
