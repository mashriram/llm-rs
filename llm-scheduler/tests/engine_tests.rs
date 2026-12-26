//! The serving engine under pressure: full queues, clients that leave, and an
//! engine thread that dies.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use llm_core::backend::LlmBackend;
use llm_core::types::{BatchInput, BatchOutput, InferRequest, KvCacheConfig, KvDtype, ModelMeta, SampleParams, TokenId};
use llm_scheduler::engine::{QueueFull, ServingEngine};

const PANIC: TokenId = 13;

/// Runs one step at a time each time the test holds `gate` open.
struct Gated {
    gate: Arc<Mutex<()>>,
    steps: Arc<AtomicUsize>,
}

impl LlmBackend for Gated {
    fn load_weights(&mut self, _: &std::path::Path) -> Result<ModelMeta> {
        bail!("not needed")
    }
    fn forward_pass(&self, input: &BatchInput) -> Result<BatchOutput> {
        self.steps.fetch_add(1, Ordering::SeqCst);
        drop(self.gate.lock());
        assert!(!input.token_ids.contains(&PANIC), "a bug in the backend");
        Ok(BatchOutput { seq_ids: input.seq_ids.clone(), next_tokens: vec![42; input.seq_ids.len()], logits: None })
    }
    fn sample(&self, _: &[f32], _: &SampleParams, _: &[TokenId]) -> Result<TokenId> {
        Ok(42)
    }
    fn kv_cache_config(&self) -> KvCacheConfig {
        KvCacheConfig { n_layers: 1, n_kv_heads: 1, head_dim: 8, block_size: 4, dtype: KvDtype::F16 }
    }
    fn max_running_sequences(&self) -> Option<usize> {
        Some(1)
    }
    fn load_adapter(&self, _: llm_core::adapter::AdapterId, _: &std::path::Path) -> Result<()> {
        // Long enough for two changes at once to overlap.
        std::thread::sleep(Duration::from_millis(20));
        Ok(())
    }
    fn unload_adapter(&self, _: llm_core::adapter::AdapterId) {}
    fn check_adapters(&self, _: &llm_core::adapter::AdapterMix) -> Result<()> {
        Ok(())
    }
    fn name(&self) -> &str {
        "gated"
    }
}

fn engine() -> (ServingEngine, Arc<Mutex<()>>, Arc<AtomicUsize>) {
    let (gate, steps) = (Arc::new(Mutex::new(())), Arc::new(AtomicUsize::new(0)));
    let backend = Gated { gate: Arc::clone(&gate), steps: Arc::clone(&steps) };
    (ServingEngine::new(Box::new(backend), 64), gate, steps)
}

fn request(seq_id: u64, token: TokenId, max_new_tokens: usize) -> InferRequest {
    let sample_params = SampleParams { temperature: 0.0, top_p: 1.0, top_k: 0, repetition_penalty: 1.0, max_new_tokens, ignore_eos: true };
    InferRequest { seq_id, prompt_tokens: vec![token], sample_params, max_new_tokens, media: Default::default(), adapters: Default::default() }
}

fn wait_until(what: &str, done: impl Fn() -> bool) -> Result<()> {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > Duration::from_secs(10) {
            bail!("still not true after 10 s: {what}");
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

#[test]
fn a_full_queue_refuses_and_recovers() -> Result<()> {
    let (engine, gate, steps) = engine();
    engine.set_max_waiting(2);
    let held = gate.lock().map_err(|_| anyhow!("poisoned"))?;
    let _running = engine.add_request_stream(request(1, 1, 1))?;
    wait_until("the first request runs", || steps.load(Ordering::SeqCst) == 1)?;
    // The first one still counts as waiting until its step ends.
    let mut accepted = Vec::new();
    let refused = loop {
        match engine.add_request_stream(request(2 + accepted.len() as u64, 1, 1)) {
            Ok(rx) => accepted.push(rx),
            Err(e) => break e,
        }
        assert!(accepted.len() <= 2, "the limit does not hold");
    };
    assert!(refused.is::<QueueFull>(), "{refused:#}");
    drop(held);
    for rx in &mut accepted {
        assert!(rx.blocking_recv().is_some_and(|e| e.is_eos && e.error.is_none()));
    }
    wait_until("nothing waits", || engine.metrics().waiting_requests == 0)?;
    engine.add_request_stream(request(99, 1, 1))?;
    Ok(())
}

#[test]
fn requests_nobody_reads_are_given_up() -> Result<()> {
    let (engine, gate, _) = engine();
    let held = gate.lock().map_err(|_| anyhow!("poisoned"))?;
    // One is cancelled, of the other only the receiver goes away.
    let kept = engine.add_request_stream(request(1, 1, 200))?;
    drop(engine.add_request_stream(request(2, 1, 200))?);
    engine.cancel_request(1);
    drop(held);
    wait_until("both are gone", || {
        let m = engine.metrics();
        m.running_requests + m.waiting_requests + m.kv_blocks_used == m.prefix_cache_blocks
    })?;
    assert!(engine.metrics().total_tokens_generated < 100);
    drop(kept);
    Ok(())
}

#[test]
fn an_engine_that_panics_says_so() -> Result<()> {
    let (engine, _, _) = engine();
    let mut all = engine.subscribe();
    let mut rx = engine.add_request_stream(request(1, PANIC, 5))?;
    assert!(rx.blocking_recv().is_none(), "the client is told");
    wait_until("it reports itself dead", || !engine.is_alive())?;
    let closed = |r| matches!(r, Err(tokio::sync::broadcast::error::RecvError::Closed));
    assert!(closed(all.blocking_recv()) && closed(engine.subscribe().blocking_recv()));
    assert!(engine.add_request(request(2, 1, 1)).is_err());
    Ok(())
}

#[test]
fn names_stand_for_one_thing() -> Result<()> {
    let (engine, _, _) = engine();
    engine.reserve_name("base")?;
    let path = || std::path::PathBuf::from("a");
    assert!(engine.load_named_adapter("base", path()).is_err());
    let loaded = std::thread::scope(|s| {
        let tries: Vec<_> = (0..4).map(|_| s.spawn(|| engine.load_named_adapter("a", path()).is_ok())).collect();
        tries.into_iter().filter_map(|t| t.join().ok()).filter(|ok| *ok).count()
    });
    assert_eq!(loaded, 1);
    let parts = [("a".to_string(), 0.5)];
    assert!(engine.define_blend("base", &parts).is_err());
    engine.define_blend("b", &parts)?;
    assert!(engine.reserve_name("b").is_err());
    Ok(())
}
