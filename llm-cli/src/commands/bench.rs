//! Real concurrent-throughput benchmark: drives N simultaneous generation
//! requests through a real `CandleBackend` + the real `ServingEngine`, on a
//! real model, and measures real aggregate tokens/sec and per-request
//! latency (TTFT, total) at each requested concurrency level.
//!
//! This exists because the only prior "concurrency" tests
//! (`llm-tests/tests/concurrency_test.rs`) run against a dummy backend whose
//! `forward_pass` does zero computation - they prove the scheduler's request
//! lifecycle holds up under load, nothing about real batching efficiency or
//! real GPU utilization. This binary is the real measurement that was
//! missing before any "beats vLLM on concurrency" claim can be made.
//!
//! The model is loaded ONCE and all concurrency levels run against the same
//! `ServingEngine`, same as a real server would be used. An earlier version
//! of this benchmark reloaded the model fresh per level for test isolation,
//! which surfaced a real, separate finding instead: repeatedly constructing
//! a new `Device::Cuda` (one per `CandleBackend::load_weights` call) within
//! one process leaves each prior instance's allocator cache resident until
//! the whole process exits - not reclaimed when that `CandleBackend` is
//! dropped, even after waiting. Confirmed via `nvidia-smi`: free VRAM after
//! two load/unload cycles (N=1, then N=10) dropped from a 7782 MiB baseline
//! to 4628 MiB then 1588 MiB despite both backends being fully dropped and
//! their `ServingEngine`s' background tasks confirmed exited - but jumped
//! straight back to 7782 MiB the moment the whole process exited. This is a
//! real characteristic worth fixing for any server that hot-reloads models
//! without restarting (see PROGRESS.md) - not something this benchmark
//! itself needs to route around once it stops reloading per level.
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Args;
use llm_core::types::{InferRequest, SampleParams};
use llm_cli::{
    ChatMessage, encode_prompt, load_candle_backend, log_compiled_backend_support,
    render_prompt, resolve_eos_token_ids, resolve_tokenizer_path,
};
use llm_scheduler::engine::ServingEngine;

#[derive(Args, Debug)]
pub struct BenchArgs {
    /// Name of a model, as `llm list` shows it, or the path of a GGUF file or safetensors folder.
    #[arg(value_name = "MODEL")]
    pub model_path: String,

    /// A tokenizer.json, or a GGUF file to take the tokenizer from. Default: the one next to MODEL, else the one inside it.
    #[arg(long = "tokenizer", alias = "tokenizer-path")]
    pub tokenizer_path: Option<String>,

    /// Sampling temperature (0.0 = greedy).
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f32,

    /// Top-p nucleus sampling.
    #[arg(long, default_value_t = 1.0)]
    pub top_p: f32,

    /// Top-k sampling (0 = disabled).
    #[arg(long, default_value_t = 0)]
    pub top_k: usize,

    /// Repetition penalty (1.0 = disabled).
    #[arg(long, default_value_t = 1.0)]
    pub repetition_penalty: f32,

    /// Prompt text used for every request in the benchmark.
    #[arg(short, long, default_value = "Explain the theory of relativity in 2 sentences.")]
    pub prompt: String,

    /// Maximum new tokens per sequence.
    #[arg(short = 'n', long, default_value_t = 128)]
    pub max_new_tokens: usize,

    /// Comma-separated concurrency levels to benchmark, e.g. "1,8,32,64".
    #[arg(short, long, default_value = "1,8,32,64")]
    pub concurrency: String,

    /// Generate exactly `--max-new-tokens` per sequence, ignoring EOS, so
    /// every level measures the same amount of work.
    #[arg(long, default_value_t = false)]
    pub ignore_eos: bool,

    /// KV-cache blocks allocated per concurrent sequence.
    #[arg(long, default_value_t = 64)]
    pub blocks_per_seq: usize,

    /// Explicit dequantize mode (slower, uses F16 weights).
    #[arg(long, default_value_t = false)]
    pub explicit_dequantize: bool,

    /// Force embedding tables to VRAM (GPU) instead of CPU system RAM.
    #[arg(long, default_value_t = false)]
    pub use_vram_embeddings: bool,

    /// Explicit path to multimodal projector (mmproj) GGUF file.
    #[arg(long = "mmproj", alias = "mmproj-path")]
    pub mmproj_path: Option<String>,
}

struct RequestOutcome {
    ttft: Duration,
    total: Duration,
    tokens_generated: usize,
}

pub async fn execute(mut args: BenchArgs) -> anyhow::Result<()> {
    llm_cli::ui::when_page_ends(|| std::process::exit(0));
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
            "no tokenizer at {}",
            tokenizer_path.display()
        );
    }
    let tokenizer = Arc::new(
        llm_core::tokenizer::LlmTokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer from {}: {:#}", tokenizer_path.display(), e))?,
    );

    let levels: Vec<usize> = args
        .concurrency
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("--concurrency must be a comma-separated list of integers: {e}"))?;
    let max_level = levels.iter().copied().max().unwrap_or(1);

    println!("Loading model from {}...", args.model_path);
    let start_load = Instant::now();
    let (backend, meta) = load_candle_backend(
        model_path,
        args.explicit_dequantize,
        args.use_vram_embeddings,
        args.mmproj_path.clone().map(std::path::PathBuf::from),
    )?;
    println!("Model loaded in {:.2?}", start_load.elapsed());
    let eos_token_ids = resolve_eos_token_ids(backend.as_ref(), &tokenizer);

    let prompt = render_prompt(
        &[ChatMessage { role: "user".to_string(), content: args.prompt.clone() }],
        &meta,
    )?;
    let prompt_tokens = encode_prompt(&prompt, &tokenizer, &meta)?;

    // One engine, loaded once, reused across every concurrency level below -
    // the realistic way a server is actually used (load once, serve many
    // requests over time at varying load), and the thing this benchmark
    // exists to measure.
    let engine = Arc::new(ServingEngine::new(backend, max_level * args.blocks_per_seq));

    println!(
        "{:>12} {:>14} {:>14} {:>12} {:>12} {:>12}",
        "concurrency", "agg tok/s", "req/s", "ttft p50", "ttft p99", "total p99"
    );

    let mut next_seq_id: u64 = 1;
    for &n in &levels {
        let bench_start = Instant::now();
        let mut handles = Vec::with_capacity(n);
        for _ in 0..n {
            let engine = engine.clone();
            let tokens = prompt_tokens.clone();
            let eos_ids = eos_token_ids.clone();
            let max_new = args.max_new_tokens;
            let sampling = (args.temperature, args.top_p, args.top_k, args.repetition_penalty);
            let ignore_eos = args.ignore_eos;
            let seq_id = next_seq_id;
            next_seq_id += 1;

            handles.push(tokio::spawn(async move {
                let mut rx = engine.subscribe();
                let start = Instant::now();
                let req = InferRequest {
                    seq_id,
                    prompt_tokens: tokens,
                    max_new_tokens: max_new,
                    sample_params: SampleParams {
                        temperature: sampling.0,
                        top_p: sampling.1,
                        top_k: sampling.2,
                        repetition_penalty: sampling.3,
                        max_new_tokens: max_new,
                        ignore_eos,
                    },
                    media: Default::default(),
                    adapters: Default::default(),
                    constraint: None,
                };
                engine.add_request(req)?;

                let mut ttft: Option<Duration> = None;
                let mut tokens_generated = 0usize;
                loop {
                    match rx.recv().await {
                        Ok(event) if event.seq_id == seq_id => {
                            if let Some(e) = event.error {
                                anyhow::bail!("request {seq_id} failed: {e}");
                            }
                            if ttft.is_none() {
                                ttft = Some(start.elapsed());
                            }
                            // The token that hits the length limit is a
                            // generated token; an end-of-sequence one is not.
                            if event.is_eos {
                                if event.finish_reason.as_deref() == Some("length") {
                                    tokens_generated += 1;
                                }
                                break;
                            }
                            tokens_generated += 1;
                            if !ignore_eos && eos_ids.contains(&event.token_id) {
                                break;
                            }
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => anyhow::bail!("engine stopped before request {seq_id} finished"),
                    }
                }
                Ok(RequestOutcome {
                    ttft: ttft.unwrap_or_else(|| start.elapsed()),
                    total: start.elapsed(),
                    tokens_generated,
                })
            }));
        }

        let mut outcomes = Vec::with_capacity(n);
        for h in handles {
            outcomes.push(h.await??);
        }
        let wall_clock = bench_start.elapsed();

        let total_tokens: usize = outcomes.iter().map(|o| o.tokens_generated).sum();
        let agg_tok_s = total_tokens as f64 / wall_clock.as_secs_f64();
        let req_s = n as f64 / wall_clock.as_secs_f64();

        let mut ttfts: Vec<Duration> = outcomes.iter().map(|o| o.ttft).collect();
        let mut totals: Vec<Duration> = outcomes.iter().map(|o| o.total).collect();
        ttfts.sort();
        totals.sort();
        let p50 = |v: &[Duration]| v[v.len() / 2];
        let p99 = |v: &[Duration]| v[(v.len() * 99 / 100).min(v.len() - 1)];

        println!(
            "{:>12} {:>14.2} {:>14.2} {:>12.3?} {:>12.3?} {:>12.3?}",
            n,
            agg_tok_s,
            req_s,
            p50(&ttfts),
            p99(&ttfts),
            p99(&totals)
        );
    }

    Ok(())
}
