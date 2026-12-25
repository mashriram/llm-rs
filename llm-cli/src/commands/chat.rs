use std::sync::Arc;
use std::time::Instant;
use std::path::PathBuf;
use std::io::{self, Write, BufRead};
use llm_core::types::{InferRequest, SampleParams};
use llm_scheduler::engine::ServingEngine;
use clap::Args;
use llm_cli::{
    load_candle_backend, log_compiled_backend_support, maybe_prepend_bos, render_prompt,
    resolve_eos_token_ids, resolve_tokenizer_path, ChatMessage,
};

#[derive(Args, Debug)]
pub struct ChatArgs {
    /// Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder.
    #[arg(value_name = "MODEL")]
    pub model_path: String,

    /// Path to tokenizer.json (auto-discovered next to MODEL if omitted).
    #[arg(long = "tokenizer", alias = "tokenizer-path")]
    pub tokenizer_path: Option<String>,

    /// Sampling temperature (0.0 = greedy).
    /// Default: what the model's makers recommend.
    #[arg(long)]
    pub temperature: Option<f32>,

    /// Top-p nucleus sampling.
    /// Default: what the model's makers recommend.
    #[arg(long)]
    pub top_p: Option<f32>,

    /// Maximum new tokens per response.
    #[arg(short = 'n', long, default_value_t = 512)]
    pub max_new_tokens: usize,

    /// Repetition penalty.
    /// Default: what the model's makers recommend.
    #[arg(long)]
    pub repetition_penalty: Option<f32>,

    /// Explicit dequantize mode (slower, uses F16 weights).
    #[arg(long, default_value_t = false)]
    pub explicit_dequantize: bool,

    /// Force embedding tables to VRAM (GPU) instead of CPU system RAM.
    #[arg(long, default_value_t = false)]
    pub use_vram_embeddings: bool,

    /// Explicit path to multimodal projector (mmproj) GGUF file.
    #[arg(long = "mmproj", alias = "mmproj-path")]
    pub mmproj_path: Option<PathBuf>,

    /// System prompt (optional).
    #[arg(long)]
    pub system_prompt: Option<String>,
}

// Chat-template rendering (render_prompt/try_jinja_render/manual_format) and
// Gemma BOS handling (maybe_prepend_bos) now live in llm_cli (lib.rs) as the
// single shared implementation also used by the HTTP server's
// chat_completions handler — see audit findings #7/#9/#10.

/// Parse a line into a content string, possibly with an image or audio command.
/// Returns (text_content, image_path, audio_path)
fn parse_user_input(line: &str) -> (String, Option<PathBuf>, Option<PathBuf>) {
    let mut image_path = None;
    let mut audio_path = None;
    let mut text_parts: Vec<&str> = Vec::new();

    for part in line.split_whitespace().collect::<Vec<_>>().windows(1).map(|w| w[0]) {
        text_parts.push(part);
    }

    // Actually let's parse properly line by line
    let mut remaining = line.trim();
    let mut rebuilt_text = String::new();

    while !remaining.is_empty() {
        if let Some(rest) = remaining.strip_prefix("/image ") {
            let mut path_part = String::new();
            let mut after = "";
            let parts: Vec<&str> = rest.split_whitespace().collect();
            
            if rest.starts_with('"') {
                if let Some(end_quote_idx) = rest[1..].find('"') {
                    path_part = rest[1..end_quote_idx + 1].to_string();
                    after = &rest[end_quote_idx + 2..];
                }
            } else if rest.starts_with('\'') {
                if let Some(end_quote_idx) = rest[1..].find('\'') {
                    path_part = rest[1..end_quote_idx + 1].to_string();
                    after = &rest[end_quote_idx + 2..];
                }
            }
            
            if path_part.is_empty() {
                let mut found_path = false;
                for i in 1..=parts.len() {
                    let candidate = parts[0..i].join(" ");
                    let p = PathBuf::from(&candidate);
                    if p.exists() {
                        path_part = candidate;
                        after = rest.strip_prefix(&path_part).unwrap_or("").trim();
                        found_path = true;
                        break;
                    }
                }
                if !found_path && !parts.is_empty() {
                    path_part = parts[0].to_string();
                    after = rest.strip_prefix(&path_part).unwrap_or("").trim();
                }
            }

            let path = PathBuf::from(path_part.trim());
            if path.exists() {
                image_path = Some(path);
                rebuilt_text.push_str("<image> ");
            } else {
                eprintln!("[chat] Image not found: {}", path_part.trim());
            }
            remaining = after.trim();
        } else if let Some(rest) = remaining.strip_prefix("/audio ") {
            let mut path_part = String::new();
            let mut after = "";
            let parts: Vec<&str> = rest.split_whitespace().collect();
            
            if rest.starts_with('"') {
                if let Some(end_quote_idx) = rest[1..].find('"') {
                    path_part = rest[1..end_quote_idx + 1].to_string();
                    after = &rest[end_quote_idx + 2..];
                }
            } else if rest.starts_with('\'') {
                if let Some(end_quote_idx) = rest[1..].find('\'') {
                    path_part = rest[1..end_quote_idx + 1].to_string();
                    after = &rest[end_quote_idx + 2..];
                }
            }
            
            if path_part.is_empty() {
                let mut found_path = false;
                for i in 1..=parts.len() {
                    let candidate = parts[0..i].join(" ");
                    let p = PathBuf::from(&candidate);
                    if p.exists() {
                        path_part = candidate;
                        after = rest.strip_prefix(&path_part).unwrap_or("").trim();
                        found_path = true;
                        break;
                    }
                }
                if !found_path && !parts.is_empty() {
                    path_part = parts[0].to_string();
                    after = rest.strip_prefix(&path_part).unwrap_or("").trim();
                }
            }

            let path = PathBuf::from(path_part.trim());
            if path.exists() {
                audio_path = Some(path);
                rebuilt_text.push_str("<audio> ");
            } else {
                eprintln!("[chat] Audio not found: {}", path_part.trim());
            }
            remaining = after.trim();
        } else {
            rebuilt_text.push_str(remaining);
            break;
        }
    }

    (rebuilt_text.trim().to_string(), image_path, audio_path)
}

fn print_help() {
    println!("\n  Commands:");
    println!("    /clear        - Clear conversation history");
    println!("    /image <path> - Include an image in your next message");
    println!("    /audio <path> - Include an audio file in your next message");
    println!("    /help         - Show this help");
    println!("    /exit, /quit  - Exit chat\n");
}

pub async fn execute(mut args: ChatArgs) -> anyhow::Result<()> {
    log_compiled_backend_support();

    args.model_path = llm_cli::models::resolve(&args.model_path)?;
    let model_path = std::path::Path::new(&args.model_path);
    let usual = llm_cli::models::Sampling::of(model_path);
    let temperature = args.temperature.unwrap_or(usual.temperature);
    let top_p = args.top_p.unwrap_or(usual.top_p);
    let repetition_penalty = args.repetition_penalty.unwrap_or(usual.repetition_penalty);
    if !model_path.exists() {
        anyhow::bail!("model file not found at {}: pass a valid model path", args.model_path);
    }
    let tokenizer_path = match args.tokenizer_path {
        Some(p) => PathBuf::from(p),
        None => resolve_tokenizer_path(model_path)?,
    };
    if !tokenizer_path.exists() {
        anyhow::bail!(
            "tokenizer.json not found at {}: pass --tokenizer explicitly with a valid path",
            tokenizer_path.display()
        );
    }

    println!("══════════════════════════════════════════════");
    println!("  llm-rs Interactive Chat");
    println!("══════════════════════════════════════════════");
    println!("  Model:     {}", args.model_path);
    println!("  Tokenizer: {}", tokenizer_path.display());
    println!("  Temp: {}  Top-p: {}  Max tokens: {}", temperature, top_p, args.max_new_tokens);
    println!("  Type /help for commands");
    println!("══════════════════════════════════════════════\n");

    // Load tokenizer
    println!("Loading tokenizer...");
    let tokenizer = Arc::new(
        llm_core::tokenizer::LlmTokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer from {}: {}", tokenizer_path.display(), e))?,
    );

    // Load model
    println!("Loading model (this may take a moment)...");
    let load_start = Instant::now();
    let (backend, meta) = load_candle_backend(
        model_path,
        args.explicit_dequantize,
        args.use_vram_embeddings,
        args.mmproj_path,
    )?;
    println!(
        "Model loaded in {:.2?} | arch: {} | hidden: {} | layers: {} | heads: {} | vocab: {}",
        load_start.elapsed(),
        meta.arch,
        meta.hidden_dim,
        meta.n_layers,
        meta.n_heads,
        meta.vocab_size
    );
    if meta.has_vision_encoder {
        println!("  Vision encoder: YES (image inputs supported via /image <path>)");
    }
    if meta.chat_template.is_some() {
        println!("  Chat template:  Jinja loaded from GGUF ✓");
    } else {
        println!("  Chat template:  using fallback format for arch '{}'", meta.arch);
    }
    println!();

    let eos_token_ids = resolve_eos_token_ids(backend.as_ref(), &tokenizer);
    let engine = Arc::new(ServingEngine::new(backend, 2048));
    let meta = Arc::new(meta);

    let mut conversation: Vec<ChatMessage> = Vec::new();
    let mut conv_media = llm_core::types::MediaInputs::default();
    let mut seq_id: u64 = 1;

    // Add system prompt if provided
    if let Some(sys) = &args.system_prompt {
        conversation.push(ChatMessage { role: "system".to_string(), content: sys.clone() });
    }

    let stdin = io::stdin();
    loop {
        // Print prompt
        print!("You: ");
        io::stdout().flush()?;

        let mut line = String::new();
        let n = stdin.lock().read_line(&mut line)?;
        if n == 0 {
            // EOF
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        // Handle commands
        match line {
            "/exit" | "/quit" => {
                println!("Goodbye!");
                break;
            }
            "/clear" => {
                conversation.clear();
                if let Some(sys) = &args.system_prompt {
                    conversation.push(ChatMessage { role: "system".to_string(), content: sys.clone() });
                }
                conv_media = llm_core::types::MediaInputs::default();
                println!("[chat] Conversation cleared.\n");
                continue;
            }
            "/help" => {
                print_help();
                continue;
            }
            _ => {}
        }

        // Parse text + optional media paths
        let (text_content, image_path, audio_path) = parse_user_input(line);

        // Every turn re-renders the WHOLE conversation, so the request must
        // carry every image/audio the conversation has referenced so far, in
        // order (each one is matched to its own placeholder run).
        let mut turn_media = conv_media.clone();
        if let Some(ref img) = image_path {
            turn_media.images.push(llm_core::types::MediaSource::Path(img.clone()));
        }
        if let Some(ref aud) = audio_path {
            turn_media.audio.push(llm_core::types::MediaSource::Path(aud.clone()));
        }
        let media_tokens = match llm_core::media::inspect(&turn_media, &meta) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[chat] {e:#}");
                continue;
            }
        };

        if text_content.is_empty() && image_path.is_none() && audio_path.is_none() {
            continue;
        }

        // Add user message to history
        let mut msg_content = text_content.clone();
        if image_path.is_some() && !msg_content.contains("<image>") && !msg_content.contains("<|image|>") {
            msg_content = format!("<image>\n{}", msg_content);
        }
        if audio_path.is_some() && !msg_content.contains("<audio>") && !msg_content.contains("<|audio|>") {
            msg_content = format!("<audio>\n{}", msg_content);
        }
        conversation.push(ChatMessage { role: "user".to_string(), content: msg_content });

        // Render the full conversation to tokens
        let prompt_str = render_prompt(&conversation, &meta);
        let prompt_str = match llm_cli::expand_media_placeholders(
            &prompt_str, &tokenizer, &media_tokens,
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[chat] {e:#}");
                conversation.pop();
                continue;
            }
        };
        let mut prompt_tokens = tokenizer.encode(&prompt_str, true)?;
        maybe_prepend_bos(&mut prompt_tokens, &meta);
        if let Err(e) = llm_core::media::check_placeholders(&prompt_tokens, &media_tokens) {
            eprintln!("[chat] {e:#}");
            conversation.pop();
            continue;
        }
        let prompt_len = prompt_tokens.len();
        conv_media = turn_media.clone();

        let req = InferRequest {
            seq_id,
            prompt_tokens,
            max_new_tokens: args.max_new_tokens,
            sample_params: SampleParams {
                temperature,
                top_p,
                top_k: 0,
                repetition_penalty,
                max_new_tokens: args.max_new_tokens,
                ignore_eos: false,
            },
            media: turn_media,
            adapter: None,
        };

        // Subscribe to events BEFORE adding the request
        let mut rx = engine.subscribe();
        let this_seq_id = seq_id;
        seq_id += 1;

        print!("Assistant: ");
        io::stdout().flush()?;

        engine.add_request(req)?;

        let mut assistant_response = String::new();
        let gen_result = llm_cli::consume_generation(
            &mut rx,
            this_seq_id,
            &tokenizer,
            &eos_token_ids,
            args.max_new_tokens,
            |_token_id, text| {
                if !text.is_empty() {
                    print!("{}", text);
                    let _ = io::stdout().flush();
                    assistant_response.push_str(text);
                }
            },
        ).await;

        println!(); // newline after assistant response

        // Print timing stats
        let n_gen = gen_result.tokens.len();
        if let Some(ttft_dur) = gen_result.ttft {
            let prefill_tps = if ttft_dur.as_secs_f64() > 0.0 { prompt_len as f64 / ttft_dur.as_secs_f64() } else { 0.0 };
            let decode_dur = gen_result.total_dur.saturating_sub(ttft_dur);
            let decode_tps = if n_gen > 1 && decode_dur.as_secs_f64() > 0.0 { (n_gen - 1) as f64 / decode_dur.as_secs_f64() } else { 0.0 };
            println!(
                "  [stats] TTFT: {:.0}ms | Prefill: {:.1} t/s | Decode: {:.1} t/s | Tokens: {}",
                ttft_dur.as_millis(), prefill_tps, decode_tps, n_gen
            );
        }
        if gen_result.lagged {
            println!("  [warn] event stream lagged; response above may be truncated.");
        }
        println!();

        // Add assistant turn to conversation history (strip EOS tokens if present)
        let _clean_response = assistant_response.trim_end_matches(|c: char| c == '<' || c == '>' || c.is_alphanumeric()).trim().to_string();
        if !assistant_response.is_empty() {
            conversation.push(ChatMessage { role: "assistant".to_string(), content: assistant_response.clone() });
        }

        // Trim conversation to avoid exceeding context length
        // Keep system prompt + last N turns
        let max_turns = 20;
        let start_idx = if conversation.len() > max_turns * 2 + 1 {
            let sys_offset = if conversation.first().map(|m| m.role == "system").unwrap_or(false) { 1 } else { 0 };
            conversation.len() - max_turns * 2 - sys_offset
        } else {
            0
        };
        if start_idx > 0 {
            let sys = if conversation[0].role == "system" { Some(conversation[0].clone()) } else { None };
            conversation = conversation[start_idx..].to_vec();
            if let Some(s) = sys {
                if conversation.first().map(|m| m.role != "system").unwrap_or(true) {
                    conversation.insert(0, s);
                }
            }
        }
    }

    Ok(())
}
