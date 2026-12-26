use std::sync::Arc;
use std::time::Instant;
use llm_scheduler::engine::ServingEngine;
use llm_core::types::{InferRequest, SampleParams};
use clap::Args;
use llm_cli::{
    AUDIO_MARKER, ChatMessage, IMAGE_MARKER, consume_generation, expand_media_placeholders, load_candle_backend, log_compiled_backend_support,
    maybe_prepend_bos, print_gen_stats, render_prompt, resolve_eos_token_ids,
    resolve_tokenizer_path,
};

#[derive(Args, Debug)]
pub struct RunArgs {
    /// Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder.
    #[arg(value_name = "MODEL")]
    pub model_path: String,

    /// Prompt text (can also be passed via --prompt / -p).
    #[arg(value_name = "PROMPT")]
    pub prompt_pos: Option<String>,

    /// Prompt text (overrides positional PROMPT if given).
    #[arg(short, long)]
    pub prompt: Option<String>,

    /// Path to tokenizer.json (auto-discovered next to MODEL if omitted).
    #[arg(long = "tokenizer", alias = "tokenizer-path")]
    pub tokenizer_path: Option<String>,

    /// Sampling temperature (0.0 = greedy).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Top-p nucleus sampling.
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,

    /// Repetition penalty (1.0 = disabled).
    #[arg(long, default_value_t = 1.0)]
    pub repetition_penalty: f32,

    /// Explicit dequantize mode (slower, uses F16 weights).
    #[arg(long, default_value_t = false)]
    pub explicit_dequantize: bool,

    /// Force embedding tables to VRAM (GPU) instead of CPU system RAM.
    #[arg(long, default_value_t = false)]
    pub use_vram_embeddings: bool,

    /// Explicit path to multimodal projector (mmproj) GGUF file.
    #[arg(long = "mmproj", alias = "mmproj-path")]
    pub mmproj_path: Option<String>,

    /// Image to show the model (JPEG or PNG). Repeatable.
    #[arg(long = "image", value_name = "FILE")]
    pub images: Vec<std::path::PathBuf>,

    /// Clip for the model to hear (WAV, MP3 or M4A, up to 30 s). Repeatable.
    #[arg(long = "audio", value_name = "FILE")]
    pub audio: Vec<std::path::PathBuf>,

    /// Fine-tuning adapter to use, by name (see `llm list`) or path, with a
    /// weight if it is not 1: `--adapter legal=0.7 --adapter french=0.3`.
    #[arg(long = "adapter", value_name = "ADAPTER[=WEIGHT]")]
    pub adapters: Vec<String>,

    /// Maximum number of tokens to generate.
    #[arg(short = 'n', long, default_value_t = 128)]
    pub max_new_tokens: usize,
}

pub async fn execute(mut args: RunArgs) -> anyhow::Result<()> {
    log_compiled_backend_support();

    args.model_path = llm_cli::models::resolve(&args.model_path)?;
    let model_path = std::path::Path::new(&args.model_path);
    if !model_path.exists() {
        anyhow::bail!("model file not found at {}: pass a valid model path", args.model_path);
    }
    let tokenizer_path = match args.tokenizer_path {
        Some(p) => std::path::PathBuf::from(p),
        None => resolve_tokenizer_path(model_path)?,
    };
    if !tokenizer_path.exists() {
        anyhow::bail!(
            "tokenizer.json not found at {}: pass --tokenizer explicitly with a valid path",
            tokenizer_path.display()
        );
    }

    let user_prompt = args
        .prompt
        .or(args.prompt_pos)
        .unwrap_or_else(|| "Explain the theory of relativity in 2 sentences.".to_string());

    println!("Loading tokenizer from {}...", tokenizer_path.display());
    let tokenizer = Arc::new(
        llm_core::tokenizer::LlmTokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer from {}: {}", tokenizer_path.display(), e))?,
    );

    println!("Loading model from {}...", args.model_path);
    let start_load = Instant::now();
    let (backend, meta) = load_candle_backend(
        model_path,
        args.explicit_dequantize,
        args.use_vram_embeddings,
        args.mmproj_path.map(std::path::PathBuf::from),
    )?;
    println!(
        "Model loaded in {:.2?} (vocab_size: {}, hidden_dim: {})",
        start_load.elapsed(),
        meta.vocab_size,
        meta.hidden_dim
    );

    let sources = |files: Vec<std::path::PathBuf>| files.into_iter().map(llm_core::types::MediaSource::Path).collect();
    let media = llm_core::types::MediaInputs { images: sources(args.images), audio: sources(args.audio) };
    let media_tokens = llm_core::media::inspect(&media, &meta)?;

    let eos_token_ids = resolve_eos_token_ids(backend.as_ref(), &tokenizer);
    let engine = Arc::new(ServingEngine::new(backend, 1024));
    let adapters = llm_cli::models::load_adapters(&engine, &args.adapters).await?;
    let mut rx = engine.subscribe();

    let markers = |marker: &str, n: usize| format!("{marker}\n").repeat(n);
    let content = markers(IMAGE_MARKER, media.images.len()) + &markers(AUDIO_MARKER, media.audio.len()) + &user_prompt;
    let prompt = render_prompt(&[ChatMessage { role: "user".to_string(), content }], &meta);
    let prompt = expand_media_placeholders(&prompt, &tokenizer, &media_tokens)?;
    let mut prompt_tokens = tokenizer.encode(&prompt, true)?;
    maybe_prepend_bos(&mut prompt_tokens, &meta);
    llm_core::media::check_placeholders(&prompt_tokens, &media_tokens)?;
    let prompt_len = prompt_tokens.len();
    println!("Prompt ({} tokens): \"{}\"", prompt_len, user_prompt);
    println!("Prompt token IDs: {:?}", prompt_tokens);

    let req = InferRequest {
        seq_id: 1,
        prompt_tokens,
        max_new_tokens: args.max_new_tokens,
        sample_params: SampleParams {
            temperature: args.temperature,
            top_p: args.top_p,
            top_k: 0,
            repetition_penalty: args.repetition_penalty,
            max_new_tokens: args.max_new_tokens,
            ignore_eos: false,
        },
        media,
        adapters,
    };

    println!("Sending inference request...");
    engine.add_request(req)?;

    print!("Assistant: ");
    use std::io::Write;
    std::io::stdout().flush()?;
    let result = consume_generation(&mut rx, 1, &tokenizer, &eos_token_ids, args.max_new_tokens, |token_id, text| {
        if text.is_empty() {
            print!("[ID:{}]", token_id);
        } else {
            print!("{}", text);
        }
        let _ = std::io::stdout().flush();
    }).await;
    println!("\nGenerated token IDs: {:?}", result.tokens);
    println!("\n");

    print_gen_stats(prompt_len, &result);

    Ok(())
}
