//! Draining one sequence's token stream and reporting throughput.

use std::time::{Duration, Instant};
use tokio::sync::broadcast;
use tracing::warn;

use llm_core::tokenizer::LlmTokenizer;
use llm_scheduler::engine::TokenEvent;

/// Result of draining one sequence's generation to completion.
#[derive(Debug, Default)]
pub struct GenLoopResult {
    pub tokens: Vec<u32>,
    pub ttft: Option<Duration>,
    pub total_dur: Duration,
    /// Set if the broadcast receiver fell behind (lagged) — the returned
    /// `tokens` may be an incomplete/truncated view of what was generated.
    pub lagged: bool,
    /// Non-None if the engine reported a generation/prefill error for this sequence.
    pub error: Option<String>,
}

/// Drain generation events for `seq_id` off `rx` until EOS, `max_new_tokens`
/// is hit, or the channel closes/lags, invoking `on_token(token_id, decoded_text)`
/// for each token as it arrives (e.g. to print it immediately). This is the
/// one shared implementation of the token-receive loop duplicated (with
/// behavioral drift, e.g. missing BOS handling) across `run_model.rs`,
/// `benchmark_speed.rs`, and `chat.rs`.
pub async fn consume_generation<F: FnMut(u32, &str)>(
    rx: &mut broadcast::Receiver<TokenEvent>,
    seq_id: u64,
    tokenizer: &LlmTokenizer,
    eos_token_ids: &[u32],
    max_new_tokens: usize,
    mut on_token: F,
) -> GenLoopResult {
    let start = Instant::now();
    let mut result = GenLoopResult::default();

    loop {
        match rx.recv().await {
            Ok(event) if event.seq_id == seq_id => {
                if let Some(err) = event.error {
                    eprintln!("\n[error] {err}");
                    result.error = Some(err);
                    break;
                }
                if result.ttft.is_none() {
                    result.ttft = Some(start.elapsed());
                }
                let text = tokenizer.decode(&[event.token_id], true).unwrap_or_default();
                on_token(event.token_id, &text);
                result.tokens.push(event.token_id);

                if event.is_eos || eos_token_ids.contains(&event.token_id) {
                    break;
                }
                if result.tokens.len() >= max_new_tokens {
                    break;
                }
            }
            Ok(_) => continue, // a different sequence's token
            Err(broadcast::error::RecvError::Lagged(n)) => {
                warn!("generation loop for seq_id {} lagged by {} events; output may be incomplete", seq_id, n);
                result.lagged = true;
                break;
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }

    result.total_dur = start.elapsed();
    result
}

/// Print the standard TTFT/prefill/decode/overall throughput block shared by
/// `run_model.rs` and `benchmark_speed.rs`.
pub fn print_gen_stats(prompt_len: usize, result: &GenLoopResult) {
    println!("--------------------------------------");
    println!("Benchmark Results (llm-rs):");
    println!("--------------------------------------");
    if let Some(t) = result.ttft {
        println!("Time to First Token (TTFT): {:.2?}", t);
        if t.as_secs_f64() > 0.0 {
            println!("Prefill Speed: {:.2} tokens/sec", prompt_len as f64 / t.as_secs_f64());
        }
        let n_gen = result.tokens.len();
        let decode_dur = result.total_dur.saturating_sub(t);
        if n_gen > 1 && decode_dur.as_secs_f64() > 0.0 {
            println!("Decode Duration: {:.2?}", decode_dur);
            println!("Decode Speed: {:.2} tokens/sec", (n_gen - 1) as f64 / decode_dur.as_secs_f64());
        }
    }
    if result.lagged {
        println!("WARNING: event stream lagged; token/timing counts above may be incomplete.");
    }
    println!("Total Generation Time: {:.2?}", result.total_dur);
    println!("Total Tokens Generated: {}", result.tokens.len());
    if result.total_dur.as_secs_f64() > 0.0 {
        println!("Overall Speed: {:.2} tokens/sec", result.tokens.len() as f64 / result.total_dur.as_secs_f64());
    }
    println!("--------------------------------------");
}

// ---------------------------------------------------------------------------
// Compiled-accelerator-support transparency (audit finding #8): default
// `cargo build` compiles in no CUDA/Metal candle support at all (the `cuda`
// / `metal` Cargo features gate it out), so a HardwareProfile that detects a
// GPU has no code path to actually use it unless the binary was built with
// the matching feature. That's a legitimate build-size/toolchain tradeoff,
// but it must never be a SILENT surprise to whoever runs the binary.
// ---------------------------------------------------------------------------
