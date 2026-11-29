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

use clap::Parser;
use llm_core::types::{InferRequest, SampleParams};
use llm_cli::{
    ChatMessage, load_candle_backend, log_compiled_backend_support, maybe_prepend_bos,
    render_prompt, resolve_eos_token_ids,
};
use llm_scheduler::engine::ServingEngine;

#[derive(Parser, Debug)]
#[command(author, version, about = "Real concurrent-throughput benchmark (real backend, real ServingEngine)")]
struct Args {
    #[arg(long)]
    model_path: String,

    /// Sampling: 0 = greedy. Server-like settings exercise the on-device sampler.
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    #[arg(long, default_value_t = 0)]
    top_k: usize,
    #[arg(long, default_value_t = 1.0)]
    repetition_penalty: f32,

    #[arg(long)]
    tokenizer_path: String,

    #[arg(long, default_value = "Explain the theory of relativity in 2 sentences.")]
    prompt: String,

    #[arg(long, default_value_t = 64)]
    max_new_tokens: usize,

    /// Comma-separated concurrency levels to test, e.g. "1,10,50,100"
    #[arg(long, default_value = "1,10,50,100")]
    concurrency: String,

    /// KV-cache blocks allocated per concurrent sequence (same sizing
    /// convention as llm-tests/tests/concurrency_test.rs). Sized once for
    /// the largest requested level, since the engine is loaded only once.
    #[arg(long, default_value_t = 64)]
    blocks_per_seq: usize,

    #[arg(long, default_value_t = false)]
    explicit_dequantize: bool,

    #[arg(long, default_value_t = false)]
    use_vram_embeddings: bool,

    #[arg(long)]
    mmproj_path: Option<String>,
}

struct RequestOutcome {
    ttft: Duration,
    total: Duration,
    tokens_generated: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    log_compiled_backend_support();

    let model_path = std::path::Path::new(&args.model_path);
    let tokenizer_path = std::path::Path::new(&args.tokenizer_path);
    if !tokenizer_path.exists() {
        anyhow::bail!(
            "tokenizer.json not found at {}: pass --tokenizer-path explicitly",
            args.tokenizer_path
        );
    }
    let tokenizer = Arc::new(
        llm_core::tokenizer::LlmTokenizer::from_file(&args.tokenizer_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer from {}: {}", args.tokenizer_path, e))?,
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
    );
    let mut prompt_tokens = tokenizer.encode(&prompt, true)?;
    maybe_prepend_bos(&mut prompt_tokens, &meta);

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
                    },
                    media: Default::default(),
                };
                engine.add_request(req).expect("add_request failed");

                let mut ttft: Option<Duration> = None;
                let mut tokens_generated = 0usize;
                loop {
                    match rx.recv().await {
                        Ok(event) if event.seq_id == seq_id => {
                            if ttft.is_none() {
                                ttft = Some(start.elapsed());
                            }
                            if event.is_eos {
                                break;
                            }
                            tokens_generated += 1;
                            if eos_ids.contains(&event.token_id) {
                                break;
                            }
                        }
                        Ok(_) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
                RequestOutcome {
                    ttft: ttft.unwrap_or_else(|| start.elapsed()),
                    total: start.elapsed(),
                    tokens_generated,
                }
            }));
        }

        let mut outcomes = Vec::with_capacity(n);
        for h in handles {
            outcomes.push(h.await.expect("request task panicked"));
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
