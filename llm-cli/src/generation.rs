//! Draining one sequence's token stream and reporting throughput.

use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedReceiver;

use llm_core::tokenizer::{Detokenizer, LlmTokenizer};
use llm_scheduler::engine::TokenEvent;

/// Result of draining one sequence's generation to completion.
#[derive(Debug, Default)]
pub struct GenLoopResult {
    pub tokens: Vec<u32>,
    pub ttft: Option<Duration>,
    pub total_dur: Duration,
    /// Why the generation did not end as it should.
    pub error: Option<String>,
}

/// Drains the events of one request (`ServingEngine::add_request_stream`)
/// until EOS, `max_new_tokens` or an error, and calls `on_token(token_id, text)`
/// for each token as it arrives, e.g. to print it immediately. The text is
/// empty while a character is incomplete.
pub async fn consume_generation<F: FnMut(u32, &str)>(
    rx: &mut UnboundedReceiver<TokenEvent>,
    tokenizer: &LlmTokenizer,
    eos_token_ids: &[u32],
    max_new_tokens: usize,
    mut on_token: F,
) -> GenLoopResult {
    let start = Instant::now();
    let mut result = GenLoopResult::default();
    let mut text = Detokenizer::new(tokenizer, tokenizer.special_ids(&[]));

    loop {
        let Some(event) = rx.recv().await else {
            result.error = Some("the engine stopped before the answer was complete".to_string());
            break;
        };
        if event.error.is_some() {
            result.error = event.error;
            break;
        }
        if result.ttft.is_none() {
            result.ttft = Some(start.elapsed());
        }
        result.tokens.push(event.token_id);
        let last = event.is_eos || eos_token_ids.contains(&event.token_id) || result.tokens.len() >= max_new_tokens;
        on_token(event.token_id, &text.push(event.token_id, last));
        if last {
            break;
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
