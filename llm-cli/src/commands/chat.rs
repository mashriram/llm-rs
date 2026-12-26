use std::sync::Arc;
use std::time::Instant;
use std::path::{Path, PathBuf};
use std::io::{self, Write, BufRead};
use llm_core::types::{InferRequest, MediaInputs, MediaSource, SampleParams};
use llm_scheduler::engine::ServingEngine;
use clap::Args;
use llm_cli::{
    load_candle_backend, log_compiled_backend_support, maybe_prepend_bos, render_prompt,
    resolve_eos_token_ids, resolve_tokenizer_path, ChatMessage, AUDIO_MARKER, IMAGE_MARKER,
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

    /// Fine-tuning adapter to use, by name (see `llm list`) or path, with a
    /// weight if it is not 1: `--adapter legal=0.7 --adapter french=0.3`.
    #[arg(long = "adapter", value_name = "ADAPTER[=WEIGHT]")]
    pub adapters: Vec<String>,

    /// System prompt (optional).
    #[arg(long)]
    pub system_prompt: Option<String>,
}

// Chat-template rendering (render_prompt/try_jinja_render/manual_format) and
// Gemma BOS handling (maybe_prepend_bos) now live in llm_cli (lib.rs) as the
// single shared implementation also used by the HTTP server's
// chat_completions handler — see audit findings #7/#9/#10.

/// The path at the start of `rest`, quoted or not, and what follows it. An
/// unquoted path may hold spaces if it names something that exists.
fn leading_path(rest: &str) -> (PathBuf, &str) {
    let rest = rest.trim_start();
    if let Some(q) = rest.chars().next().filter(|c| matches!(c, '"' | '\'')) {
        if let Some((path, after)) = rest[1..].split_once(q) {
            return (path.into(), after);
        }
    }
    let ends = || rest.char_indices().filter(|(_, c)| c.is_whitespace()).map(|(i, _)| i).chain([rest.len()]);
    let end = ends().find(|&i| Path::new(&rest[..i]).exists()).or_else(|| ends().next()).unwrap_or(rest.len());
    (rest[..end].into(), &rest[end..])
}

/// The message in a line, with `/image` and `/audio` at its start attached to
/// `media`. An error names the file that is missing.
fn parse_user_input(line: &str, media: &mut MediaInputs) -> Result<String, String> {
    let (mut rest, mut text) = (line.trim(), String::new());
    loop {
        let (list, marker, after) = if let Some(after) = rest.strip_prefix("/image ") {
            (&mut media.images, IMAGE_MARKER, after)
        } else if let Some(after) = rest.strip_prefix("/audio ") {
            (&mut media.audio, AUDIO_MARKER, after)
        } else {
            text.push_str(rest);
            return Ok(text);
        };
        let (path, after) = leading_path(after);
        if !path.is_file() {
            return Err(format!("there is no file {}", path.display()));
        }
        list.push(MediaSource::Path(path));
        text.push_str(marker);
        text.push('\n');
        rest = after.trim_start();
    }
}

/// Forgets the oldest turns beyond `turns`, with their images and clips: each
/// one left must belong to a place in the text. A turn begins with a question,
/// so what is left does too, after the system prompt.
fn trim(conversation: &mut Vec<ChatMessage>, media: &mut MediaInputs, turns: usize) {
    let questions: Vec<usize> = (0..conversation.len()).filter(|&i| conversation[i].role == "user").collect();
    let Some(&first) = questions.len().checked_sub(turns).filter(|n| *n > 0).and_then(|n| questions.get(n)) else { return };
    let start = questions[0];
    for m in conversation.drain(start..first) {
        media.images.drain(..m.content.matches(IMAGE_MARKER).count().min(media.images.len()));
        media.audio.drain(..m.content.matches(AUDIO_MARKER).count().min(media.audio.len()));
    }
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
    let adapters = llm_cli::models::load_adapters(&engine, &args.adapters).await?;
    let meta = Arc::new(meta);

    let mut conversation: Vec<ChatMessage> = Vec::new();
    let mut conv_media = MediaInputs::default();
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
                conv_media = MediaInputs::default();
                println!("[chat] Conversation cleared.\n");
                continue;
            }
            "/help" => {
                print_help();
                continue;
            }
            _ => {}
        }

        // Every turn re-renders the WHOLE conversation, so the request must
        // carry every image/audio the conversation has referenced so far, in
        // order (each one is matched to its own placeholder run).
        let mut turn_media = conv_media.clone();
        let msg_content = match parse_user_input(line, &mut turn_media) {
            Ok(text) if text.is_empty() => continue,
            Ok(text) => text,
            Err(e) => {
                eprintln!("[chat] {e}");
                continue;
            }
        };
        let media_tokens = match llm_core::media::inspect(&turn_media, &meta) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[chat] {e:#}");
                continue;
            }
        };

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
            adapters: adapters.clone(),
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

        // Room for the next question.
        trim(&mut conversation, &mut conv_media, 20);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_turns_go_with_their_files() {
        let say = |role: &str, content: String| ChatMessage { role: role.into(), content };
        let file = |name: &str| MediaSource::Path(name.into());
        let mut c = vec![say("system", "s".into())];
        for i in 0..4 {
            c.extend([say("user", if i % 2 == 0 { format!("{IMAGE_MARKER}\n{i}") } else { i.to_string() }), say("assistant", "a".into())]);
        }
        let mut m = MediaInputs { images: vec![file("0"), file("2")], audio: vec![] };
        trim(&mut c, &mut m, 4);
        assert_eq!((c.len(), m.images.len()), (9, 2));
        trim(&mut c, &mut m, 2);
        assert_eq!(c.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(), ["system", "user", "assistant", "user", "assistant"]);
        assert!(c[1].content.ends_with('2') && matches!(&m.images[..], [MediaSource::Path(p)] if p.ends_with("2")));
    }

    #[test]
    fn files_of_a_line_are_attached_in_order() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("llm_chat_files_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let (a, b) = (dir.join("a b.png"), dir.join("c.wav"));
        std::fs::write(&a, "")?;
        std::fs::write(&b, "")?;
        let mut m = MediaInputs::default();
        let line = format!("/image {} /image \"{}\" /audio {} what is <image>?", a.display(), a.display(), b.display());
        assert_eq!(parse_user_input(&line, &mut m), Ok(format!("{IMAGE_MARKER}\n{IMAGE_MARKER}\n{AUDIO_MARKER}\nwhat is <image>?")));
        assert_eq!((m.images.len(), m.audio.len()), (2, 1));
        assert!(parse_user_input("/image /no/such.png hi", &mut m).is_err());
        std::fs::remove_dir_all(&dir)
    }
}
