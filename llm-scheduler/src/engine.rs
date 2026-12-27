use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender, Receiver, RecvTimeoutError, TrySendError};
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio::sync::mpsc as tokio_mpsc;
use anyhow::{anyhow, Result};
use tracing::{info, error};

use llm_core::adapter::{AdapterId, AdapterMix};
use llm_core::backend::LlmBackend;
use llm_core::constraint::Grammars;
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::{InferRequest, TokenId, SeqId};
use crate::draft::Draft;
use crate::scheduler::{Scheduler, StepOutcome};

/// Commands the engine thread has not picked up yet.
const MAX_PENDING_COMMANDS: usize = 1024;

/// How often an idle engine asks its backend whether it still works.
const IDLE_CHECK: std::time::Duration = std::time::Duration::from_secs(1);

/// Requests that may wait for their turn, unless [`ServingEngine::set_max_waiting`]
/// says otherwise.
pub const DEFAULT_MAX_WAITING: usize = 1024;

/// Too many requests wait already; a later try can succeed.
#[derive(Debug)]
pub struct QueueFull(pub usize);

impl std::fmt::Display for QueueFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} requests are waiting already; try again later", self.0)
    }
}

impl std::error::Error for QueueFull {}

/// Event sent from the serving engine to subscribers when a token is generated
/// or a sequence terminates/fails.
#[derive(Debug, Clone)]
pub struct TokenEvent {
    pub seq_id: SeqId,
    pub token_id: TokenId,
    pub is_eos: bool,
    pub finish_reason: Option<String>,
    pub error: Option<String>,
}

/// Snapshot of live engine health and throughput metrics (for `/metrics` & `/ready`).
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineMetricsSnapshot {
    pub alive: bool,
    pub running_requests: usize,
    pub waiting_requests: usize,
    /// Started requests whose KV others needed; they go on later.
    pub paused_requests: usize,
    pub total_pauses: u64,
    /// Tokens guessed ahead, and how many of them the model said.
    pub guessed: u64,
    pub guessed_right: u64,
    /// See [`Scheduler::steps_by_source`].
    pub steps_by_source: [u64; 3],
    pub kv_blocks_used: usize,
    pub kv_blocks_capacity: usize,
    pub total_requests: u64,
    pub total_tokens_generated: u64,
    pub total_errors: u64,
    /// Prompt tokens admitted, and how many of them were served from the
    /// prefix cache instead of being recomputed.
    pub prompt_tokens_total: u64,
    pub prompt_tokens_cached: u64,
    /// KV blocks currently held by the prefix cache.
    pub prefix_cache_blocks: usize,
    /// `(in use, reserved)` bytes on the accelerator, if it reports them.
    pub device_memory: Option<(u64, u64)>,
    /// Requests whose first token came within each of
    /// [`FIRST_TOKEN_BOUNDS`], then all of them.
    pub first_token_counts: [u64; FIRST_TOKEN_BOUNDS.len() + 1],
    pub first_token_seconds_sum: f64,
}

/// Upper bounds, in seconds, of the time-to-first-token histogram.
pub const FIRST_TOKEN_BOUNDS: [f64; 10] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];

#[derive(Default)]
struct EngineMetrics {
    alive: AtomicBool,
    /// Why the backend can never answer again.
    failure: std::sync::OnceLock<String>,
    running_requests: AtomicUsize,
    /// Accepted requests that do not run yet.
    waiting_requests: AtomicUsize,
    paused_requests: AtomicUsize,
    total_pauses: AtomicU64,
    guessed: AtomicU64,
    guessed_right: AtomicU64,
    steps_by_source: [AtomicU64; 3],
    kv_blocks_used: AtomicUsize,
    kv_blocks_capacity: AtomicUsize,
    total_requests: AtomicU64,
    total_tokens_generated: AtomicU64,
    total_errors: AtomicU64,
    prompt_tokens_total: AtomicU64,
    prompt_tokens_cached: AtomicU64,
    prefix_cache_blocks: AtomicUsize,
    device_memory: std::sync::Mutex<Option<(u64, u64)>>,
    first_token_counts: [AtomicU64; FIRST_TOKEN_BOUNDS.len() + 1],
    first_token_micros: AtomicU64,
    /// Set while the engine shuts down; the command queue may be full.
    stopping: AtomicBool,
    /// Requests to give up. Not a command, which a full queue would lose.
    cancelled: std::sync::Mutex<Vec<SeqId>>,
}

impl EngineMetrics {
    fn cancelled(&self) -> std::sync::MutexGuard<'_, Vec<SeqId>> {
        self.cancelled.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn first_token_after(&self, waited: std::time::Duration) {
        let secs = waited.as_secs_f64();
        for (count, bound) in self.first_token_counts.iter().zip(FIRST_TOKEN_BOUNDS.into_iter().chain([f64::INFINITY])) {
            if secs <= bound {
                count.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.first_token_micros.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    }
}

/// Marks the engine as stopped however its thread ends, by a panic too.
struct Alive(Arc<EngineMetrics>);

impl Drop for Alive {
    fn drop(&mut self) {
        self.0.alive.store(false, Ordering::SeqCst);
    }
}

enum EngineCommand {
    Add {
        request: InferRequest,
        direct_tx: Option<tokio_mpsc::UnboundedSender<TokenEvent>>,
    },
    /// Load (`Some(path)`) or unload (`None`) a fine-tuning adapter.
    Adapter {
        id: AdapterId,
        path: Option<std::path::PathBuf>,
        reply: std::sync::mpsc::Sender<Result<()>>,
    },
    /// Whether requests could use this mix of adapters.
    CheckAdapters {
        mix: AdapterMix,
        reply: std::sync::mpsc::Sender<Result<()>>,
    },
    /// Look at `stopping` and `cancelled`.
    Wake,
}

/// Thread-safe orchestrator for the LLM inference engine.
///
/// Runs the synchronous GPU/CPU scheduler loop on a **dedicated OS thread**
/// (`llm-engine`) rather than a Tokio async worker thread, so heavy prefill/decode
/// steps never starve HTTP accept, SSE flushing, or health checks.
pub struct ServingEngine {
    request_tx: SyncSender<EngineCommand>,
    /// The engine thread holds the sender, so receivers close when it ends.
    event_tx: broadcast::WeakSender<TokenEvent>,
    metrics: Arc<EngineMetrics>,
    /// Tokens the KV pool holds.
    pool_tokens: usize,
    max_waiting: AtomicUsize,
    worker: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    adapters: std::sync::Mutex<Adapters>,
    adapter_serving: std::sync::atomic::AtomicBool,
    /// Held while adapters or blends change, so that no change sees half of
    /// another. `adapters` itself is never locked while the engine works.
    changing: std::sync::Mutex<()>,
    /// Tokens that end an answer, by the model's own account.
    end_tokens: Vec<TokenId>,
    /// Made when the first request needs it.
    grammars: std::sync::OnceLock<std::result::Result<Grammars, String>>,
}

/// What a request can name besides the base model.
#[derive(Default)]
struct Adapters {
    loaded: HashMap<String, AdapterId>,
    /// Named blends of loaded adapters.
    blends: HashMap<String, AdapterMix>,
    /// Ids are never reused, so prefix cache entries of an unloaded adapter
    /// can never match another one.
    last_id: AdapterId,
    /// The base model's name.
    base: Option<String>,
}

impl Adapters {
    fn check_free(&self, name: &str) -> Result<()> {
        if self.base.as_deref() == Some(name) {
            return Err(anyhow!("{name:?} is the name of the served model"));
        }
        Ok(())
    }

    fn mix(&self, parts: &[(String, f32)]) -> Result<AdapterMix> {
        let id = |name: &String| self.loaded.get(name).copied().ok_or_else(|| anyhow!("adapter {name:?} is not loaded"));
        AdapterMix::new(parts.iter().map(|(name, w)| Ok((id(name)?, *w))).collect::<Result<Vec<_>>>()?)
    }

    fn name_of(&self, id: AdapterId) -> Option<&String> {
        self.loaded.iter().find(|(_, i)| **i == id).map(|(name, _)| name)
    }
}

fn valid_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 || !name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
        return Err(anyhow!("adapter name {name:?} must be 1-64 characters of letters, digits, '.', '_' or '-'"));
    }
    Ok(())
}

impl Drop for ServingEngine {
    fn drop(&mut self) {
        // Signal the dedicated engine thread to exit and wait for it to finish
        // dropping the backend (including CUDA graphs/contexts) BEFORE `main()`
        // returns and the CUDA driver tears down process state.
        self.shutdown();
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl ServingEngine {
    pub fn new(backend: Box<dyn LlmBackend>, block_pool_size: usize) -> Self {
        Self::with_draft(backend, block_pool_size, None)
    }

    /// With a small model that writes ahead (see [`crate::draft`]).
    pub fn with_draft(backend: Box<dyn LlmBackend>, block_pool_size: usize, draft: Option<Draft>) -> Self {
        let (request_tx, request_rx) = mpsc::sync_channel(MAX_PENDING_COMMANDS);
        let (event_tx, _) = broadcast::channel(32768);
        let metrics = Arc::new(EngineMetrics::default());
        metrics.alive.store(true, Ordering::SeqCst);
        metrics.kv_blocks_capacity.store(block_pool_size, Ordering::Relaxed);

        let pool_tokens = block_pool_size.saturating_mul(backend.kv_cache_config().block_size);
        let end_tokens = backend.eos_token_ids();
        let weak_tx = event_tx.downgrade();
        let metrics_clone = Arc::clone(&metrics);
        let spawn_res = std::thread::Builder::new()
            .name("llm-engine".to_string())
            .spawn(move || {
                let _alive = Alive(Arc::clone(&metrics_clone));
                if let Err(e) = Self::run_engine_loop(
                    backend,
                    draft,
                    block_pool_size,
                    request_rx,
                    event_tx,
                    metrics_clone,
                ) {
                    error!("ServingEngine background thread failed: {:?}", e);
                }
            });
        let worker = match spawn_res {
            Ok(h) => Some(h),
            Err(e) => {
                error!("Failed to spawn llm-engine thread: {:?}", e);
                metrics.alive.store(false, Ordering::SeqCst);
                None
            }
        };

        Self {
            request_tx,
            event_tx: weak_tx,
            metrics,
            pool_tokens,
            max_waiting: AtomicUsize::new(DEFAULT_MAX_WAITING),
            worker: std::sync::Mutex::new(worker),
            adapters: Default::default(),
            adapter_serving: std::sync::atomic::AtomicBool::new(false),
            changing: Default::default(),
            end_tokens,
            grammars: Default::default(),
        }
    }

    /// Requests beyond this many waiting ones are refused with [`QueueFull`].
    pub fn set_max_waiting(&self, n: usize) {
        self.max_waiting.store(n.max(1), Ordering::Relaxed);
    }

    /// What turns a rule for the answer into a constraint on this model's
    /// tokens. The first call reads the whole vocabulary of `tokenizer`.
    pub fn grammars(&self, tokenizer: &LlmTokenizer) -> Result<&Grammars> {
        let made = self.grammars.get_or_init(|| Grammars::new(tokenizer, &self.end_tokens).map_err(|e| format!("{e:#}")));
        made.as_ref().map_err(|e| anyhow!("{e}"))
    }

    /// Tokens that fit in the KV pool, prompt and answer together.
    pub fn pool_tokens(&self) -> usize {
        self.pool_tokens
    }

    /// Add a request to the serving engine (broadcast-based delivery).
    /// Returns an error if the bounded command queue is full (backpressure)
    /// or the engine thread has exited.
    pub fn add_request(&self, request: InferRequest) -> Result<()> {
        self.enqueue(EngineCommand::Add { request, direct_tx: None })
    }

    /// Add a request with a dedicated per-sequence channel (O(1) delivery,
    /// immune to broadcast lag and O(N^2) wakeups under high concurrency).
    pub fn add_request_stream(
        &self,
        request: InferRequest,
    ) -> Result<tokio_mpsc::UnboundedReceiver<TokenEvent>> {
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        self.enqueue(EngineCommand::Add {
            request,
            direct_tx: Some(tx),
        })?;
        Ok(rx)
    }

    fn enqueue(&self, cmd: EngineCommand) -> Result<()> {
        if !self.is_alive() {
            return Err(match self.failure() {
                Some(why) => anyhow!("the engine has stopped: {why}"),
                None => anyhow!("ServingEngine background thread is not running"),
            });
        }
        self.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
        let limit = self.max_waiting.load(Ordering::Relaxed);
        let place = |n: usize| (n < limit).then_some(n + 1);
        let full = || {
            self.metrics.total_errors.fetch_add(1, Ordering::Relaxed);
            anyhow!(QueueFull(limit.min(MAX_PENDING_COMMANDS)))
        };
        let waiting = &self.metrics.waiting_requests;
        waiting.try_update(Ordering::Relaxed, Ordering::Relaxed, place).map_err(|_| full())?;
        self.request_tx.try_send(cmd).map_err(|e| {
            waiting.fetch_sub(1, Ordering::Relaxed);
            match e {
                TrySendError::Full(_) => full(),
                TrySendError::Disconnected(_) => {
                    self.metrics.alive.store(false, Ordering::SeqCst);
                    anyhow!("ServingEngine background thread disconnected")
                }
            }
        })
    }

    fn registry(&self) -> Result<std::sync::MutexGuard<'_, Adapters>> {
        self.adapters.lock().map_err(|_| anyhow!("adapter registry poisoned"))
    }

    fn change(&self) -> std::sync::MutexGuard<'_, ()> {
        self.changing.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Keeps `name`, the base model's, from being given to an adapter or blend.
    pub fn reserve_name(&self, name: &str) -> Result<()> {
        let _changing = self.change();
        let mut g = self.registry()?;
        if g.loaded.contains_key(name) || g.blends.contains_key(name) {
            return Err(anyhow!("an adapter or blend has the name of the served model, {name:?}"));
        }
        g.base = Some(name.to_string());
        Ok(())
    }

    /// Loads the adapter at `path` under `name` (letters, digits, `._-`,
    /// at most 64). Blocks until loaded; call from a blocking context.
    pub fn load_named_adapter(&self, name: &str, path: std::path::PathBuf) -> Result<AdapterId> {
        valid_name(name)?;
        let _changing = self.change();
        let id = {
            let mut g = self.registry()?;
            g.check_free(name)?;
            if g.loaded.contains_key(name) || g.blends.contains_key(name) {
                return Err(anyhow!("adapter {name:?} is already loaded"));
            }
            g.last_id += 1;
            g.last_id
        };
        self.load_adapter(id, path)?;
        self.registry()?.loaded.insert(name.to_string(), id);
        self.enable_adapter_serving();
        Ok(id)
    }

    /// Unloads adapter `name`; fails while a request or a named blend uses it.
    pub fn unload_named_adapter(&self, name: &str) -> Result<()> {
        let _changing = self.change();
        let id = {
            let g = self.registry()?;
            let id = *g.loaded.get(name).ok_or_else(|| anyhow!("adapter {name:?} is not loaded"))?;
            if let Some((blend, _)) = g.blends.iter().find(|(_, m)| m.uses(id)) {
                return Err(anyhow!("adapter {name:?} is part of blend {blend:?}; remove the blend first"));
            }
            id
        };
        self.unload_adapter(id)?;
        self.registry()?.loaded.remove(name);
        Ok(())
    }

    /// Names a blend of loaded adapters, or gives a named one new parts;
    /// requests already accepted keep the old ones. Blocks like
    /// [`Self::load_named_adapter`].
    pub fn define_blend(&self, name: &str, parts: &[(String, f32)]) -> Result<()> {
        valid_name(name)?;
        let _changing = self.change();
        let mix = {
            let g = self.registry()?;
            g.check_free(name)?;
            if g.loaded.contains_key(name) {
                return Err(anyhow!("{name:?} is the name of a loaded adapter"));
            }
            g.mix(parts)?
        };
        if mix.is_empty() {
            return Err(anyhow!("a blend needs at least one adapter with a weight other than 0"));
        }
        self.check_adapters(&mix)?;
        self.registry()?.blends.insert(name.to_string(), mix);
        Ok(())
    }

    pub fn remove_blend(&self, name: &str) -> Result<()> {
        let _changing = self.change();
        self.registry()?.blends.remove(name).map(|_| ()).ok_or_else(|| anyhow!("there is no blend {name:?}"))
    }

    /// The adapters `name` stands for: a loaded adapter or a named blend.
    pub fn named_mix(&self, name: &str) -> Option<AdapterMix> {
        let g = self.registry().ok()?;
        g.loaded.get(name).map(|&id| AdapterMix::one(id)).or_else(|| g.blends.get(name).cloned())
    }

    /// Loaded adapters by name, with their weights.
    pub fn mix_of(&self, parts: &[(String, f32)]) -> Result<AdapterMix> {
        self.registry()?.mix(parts)
    }

    /// Whether requests can use `mix`. Blocks until the engine thread answers.
    pub fn check_adapters(&self, mix: &AdapterMix) -> Result<()> {
        let (reply, rx) = std::sync::mpsc::channel();
        self.request_tx
            .send(EngineCommand::CheckAdapters { mix: mix.clone(), reply })
            .map_err(|_| anyhow!("engine thread is not running"))?;
        rx.recv().map_err(|_| anyhow!("engine thread exited"))?
    }

    /// Marks this engine as serving adapters: from now on a request's
    /// `model` must name the base model or a loaded adapter (see
    /// [`Self::adapter_serving`]). Set by the first adapter load, or up front
    /// when adapters may be loaded at run time.
    pub fn enable_adapter_serving(&self) {
        self.adapter_serving.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether adapters are (or may be) served, so an unknown model name must
    /// be refused rather than silently answered by the base model.
    pub fn adapter_serving(&self) -> bool {
        self.adapter_serving.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn adapter_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.registry().map(|g| g.loaded.keys().cloned().collect()).unwrap_or_default();
        v.sort();
        v
    }

    /// Named blends with their parts.
    pub fn blends(&self) -> Vec<(String, Vec<(String, f32)>)> {
        let Ok(g) = self.registry() else { return Vec::new() };
        let parts = |m: &AdapterMix| m.parts().iter().filter_map(|&(id, w)| Some((g.name_of(id)?.clone(), w))).collect();
        let mut v: Vec<_> = g.blends.iter().map(|(name, m)| (name.clone(), parts(m))).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    /// Loads a fine-tuning adapter under `id` (blocks until the engine
    /// thread has loaded it; call from a blocking context).
    pub fn load_adapter(&self, id: AdapterId, path: std::path::PathBuf) -> Result<()> {
        self.adapter_command(id, Some(path))
    }

    /// Unloads adapter `id`; fails while a queued or running request uses it.
    pub fn unload_adapter(&self, id: AdapterId) -> Result<()> {
        self.adapter_command(id, None)
    }

    fn adapter_command(&self, id: AdapterId, path: Option<std::path::PathBuf>) -> Result<()> {
        let (reply, rx) = std::sync::mpsc::channel();
        self.request_tx
            .send(EngineCommand::Adapter { id, path, reply })
            .map_err(|_| anyhow::anyhow!("engine thread is not running"))?;
        rx.recv().map_err(|_| anyhow::anyhow!("engine thread exited"))?
    }

    /// Cancel an in-flight request (e.g. on HTTP/SSE client disconnect or timeout)
    /// so its KV blocks and GPU compute are freed immediately.
    pub fn cancel_request(&self, seq_id: SeqId) {
        self.metrics.cancelled().push(seq_id);
        // Fails when the queue is full, and then the engine is awake.
        let _ = self.request_tx.try_send(EngineCommand::Wake);
    }

    /// Makes the engine thread exit after its current step (for SIGTERM shutdown).
    pub fn shutdown(&self) {
        self.metrics.stopping.store(true, Ordering::SeqCst);
        let _ = self.request_tx.try_send(EngineCommand::Wake);
    }

    /// Returns `true` while the dedicated `llm-engine` thread is alive and healthy.
    pub fn is_alive(&self) -> bool {
        self.metrics.alive.load(Ordering::SeqCst)
    }

    /// Why the backend gave up for good, if it did.
    pub fn failure(&self) -> Option<&str> {
        self.metrics.failure.get().map(String::as_str)
    }

    /// Live snapshot of queue depth, KV cache usage, and cumulative counters.
    pub fn metrics(&self) -> EngineMetricsSnapshot {
        EngineMetricsSnapshot {
            alive: self.metrics.alive.load(Ordering::SeqCst),
            running_requests: self.metrics.running_requests.load(Ordering::Relaxed),
            waiting_requests: self.metrics.waiting_requests.load(Ordering::Relaxed),
            paused_requests: self.metrics.paused_requests.load(Ordering::Relaxed),
            total_pauses: self.metrics.total_pauses.load(Ordering::Relaxed),
            guessed: self.metrics.guessed.load(Ordering::Relaxed),
            guessed_right: self.metrics.guessed_right.load(Ordering::Relaxed),
            steps_by_source: std::array::from_fn(|i| self.metrics.steps_by_source[i].load(Ordering::Relaxed)),
            kv_blocks_used: self.metrics.kv_blocks_used.load(Ordering::Relaxed),
            kv_blocks_capacity: self.metrics.kv_blocks_capacity.load(Ordering::Relaxed),
            total_requests: self.metrics.total_requests.load(Ordering::Relaxed),
            total_tokens_generated: self.metrics.total_tokens_generated.load(Ordering::Relaxed),
            total_errors: self.metrics.total_errors.load(Ordering::Relaxed),
            prompt_tokens_total: self.metrics.prompt_tokens_total.load(Ordering::Relaxed),
            prompt_tokens_cached: self.metrics.prompt_tokens_cached.load(Ordering::Relaxed),
            prefix_cache_blocks: self.metrics.prefix_cache_blocks.load(Ordering::Relaxed),
            device_memory: self.metrics.device_memory.lock().map_or(None, |m| *m),
            first_token_counts: std::array::from_fn(|i| self.metrics.first_token_counts[i].load(Ordering::Relaxed)),
            first_token_seconds_sum: self.metrics.first_token_micros.load(Ordering::Relaxed) as f64 / 1e6,
        }
    }

    /// Subscribe to the broadcast token generation events (legacy/CLI compatibility).
    pub fn subscribe(&self) -> broadcast::Receiver<TokenEvent> {
        // Once the engine has ended, a channel that is closed already.
        self.event_tx.upgrade().map_or_else(|| broadcast::channel(1).1, |tx| tx.subscribe())
    }

    fn run_engine_loop(
        backend: Box<dyn LlmBackend>,
        draft: Option<Draft>,
        block_pool_size: usize,
        request_rx: Receiver<EngineCommand>,
        event_tx: broadcast::Sender<TokenEvent>,
        metrics: Arc<EngineMetrics>,
    ) -> Result<()> {
        let mut scheduler = Scheduler::new(backend, block_pool_size)?;
        if let Some(d) = draft {
            scheduler.set_draft(d)?;
        }
        let mut direct_senders: HashMap<SeqId, tokio_mpsc::UnboundedSender<TokenEvent>> = HashMap::new();
        // When each request arrived, until its first token.
        let mut arrived: HashMap<SeqId, std::time::Instant> = HashMap::new();
        // After the senders, so dropped before them: when this thread panics,
        // the engine counts as stopped before any caller sees its answer end.
        let _alive = Alive(Arc::clone(&metrics));
        let read_memory = |s: &Scheduler| {
            if let Ok(mut m) = metrics.device_memory.lock() {
                *m = s.device_memory();
            }
        };
        read_memory(&scheduler);
        let mut memory_read = std::time::Instant::now();
        info!("ServingEngine dedicated OS thread started.");

        let emit = |ev: TokenEvent,
                    senders: &mut HashMap<SeqId, tokio_mpsc::UnboundedSender<TokenEvent>>,
                    bcast: &broadcast::Sender<TokenEvent>| {
            let seq_id = ev.seq_id;
            let terminal = ev.is_eos || ev.error.is_some();
            let gone = senders.get(&seq_id).is_some_and(|tx| tx.send(ev.clone()).is_err());
            if terminal {
                senders.remove(&seq_id);
            }
            let _ = bcast.send(ev);
            // Nobody reads this request's tokens any more.
            gone && !terminal
        };

        loop {
            // 1. Handle incoming commands: wait for one when idle, then take
            // all there are. The cancellations are read before the commands and
            // applied after them, so none can miss its own request.
            let mut next = None;
            if !scheduler.has_work() {
                // Looks at the backend now and then: a machine of its group
                // may go away between requests.
                match request_rx.recv_timeout(IDLE_CHECK) {
                    Ok(cmd) => next = Some(cmd),
                    Err(RecvTimeoutError::Timeout) if scheduler.backend_failure().is_none() => continue,
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            let cancelled = std::mem::take(&mut *metrics.cancelled());
            let mut accepted = 0;
            let already_waiting = scheduler.waiting_tasks();
            while let Some(cmd) = next.take().or_else(|| request_rx.try_recv().ok()) {
                match cmd {
                    EngineCommand::Add { request, direct_tx } => {
                        if let Some(tx) = direct_tx {
                            direct_senders.insert(request.seq_id, tx);
                        }
                        arrived.insert(request.seq_id, std::time::Instant::now());
                        scheduler.add_request(request);
                        accepted += 1;
                    }
                    EngineCommand::Adapter { id, path, reply } => {
                        let _ = reply.send(scheduler.adapter_command(id, path.as_deref()));
                    }
                    EngineCommand::CheckAdapters { mix, reply } => {
                        let _ = reply.send(scheduler.check_adapters(&mix));
                    }
                    EngineCommand::Wake => {}
                }
            }
            if metrics.stopping.load(Ordering::SeqCst) {
                break;
            }
            for seq_id in cancelled {
                direct_senders.remove(&seq_id);
                arrived.remove(&seq_id);
                scheduler.cancel_sequence(seq_id);
            }

            // 2. Step the scheduler
            if scheduler.has_work() {
                match scheduler.step_events() {
                    Ok(outcomes) => {
                        for outcome in outcomes {
                            let ev = outcome_event(outcome);
                            if let Some(t) = arrived.remove(&ev.seq_id).filter(|_| ev.error.is_none()) {
                                metrics.first_token_after(t.elapsed());
                            }
                            if ev.error.is_some() {
                                metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                            } else {
                                metrics.total_tokens_generated.fetch_add(1, Ordering::Relaxed);
                            }
                            let seq_id = ev.seq_id;
                            if emit(ev, &mut direct_senders, &event_tx) {
                                direct_senders.remove(&seq_id);
                                scheduler.cancel_sequence(seq_id);
                            }
                        }
                    }
                    Err(e) => {
                        // `{e:#}` keeps the whole cause chain (e.g. the device's
                        // OUT_OF_MEMORY), which clients and the HTTP layer act on.
                        let msg = format!("Backend forward pass failed: {e:#}");
                        error!("Error during scheduler step: {:?}", e);
                        metrics.total_errors.fetch_add(1, Ordering::Relaxed);
                        // Requests rejected at admission in the failed step.
                        for outcome in scheduler.take_undelivered() {
                            emit(outcome_event(outcome), &mut direct_senders, &event_tx);
                        }
                        for seq_id in scheduler.running_sequence_ids() {
                            emit(
                                TokenEvent {
                                    seq_id,
                                    token_id: 0,
                                    is_eos: true,
                                    finish_reason: Some("error".to_string()),
                                    error: Some(msg.clone()),
                                },
                                &mut direct_senders,
                                &event_tx,
                            );
                        }
                        scheduler.abort_all_running();
                        // Requests that wait keep their arrival time.
                        arrived.retain(|id, _| direct_senders.contains_key(id));
                    }
                }
            }

            if let Some(why) = scheduler.backend_failure() {
                error!("the engine stops: {why}");
                let _ = metrics.failure.set(why.clone());
                metrics.alive.store(false, Ordering::SeqCst);
                for (seq_id, tx) in direct_senders.drain() {
                    let _ = tx.send(outcome_event(StepOutcome::Error { seq_id, message: why.clone() }));
                }
                break;
            }

            // Update live gauges
            metrics.running_requests.store(scheduler.running_tasks(), Ordering::Relaxed);
            let (paused, pauses) = scheduler.paused_tasks();
            metrics.paused_requests.store(paused, Ordering::Relaxed);
            metrics.total_pauses.store(pauses, Ordering::Relaxed);
            let (guessed, right) = scheduler.guess_stats();
            metrics.guessed.store(guessed, Ordering::Relaxed);
            metrics.guessed_right.store(right, Ordering::Relaxed);
            for (m, n) in metrics.steps_by_source.iter().zip(scheduler.steps_by_source()) {
                m.store(n, Ordering::Relaxed);
            }
            // Others add to this one at the same time: take off those that left.
            let left = already_waiting + accepted - scheduler.waiting_tasks();
            metrics.waiting_requests.fetch_sub(left, Ordering::Relaxed);
            metrics.kv_blocks_used.store(scheduler.kv_blocks_used(), Ordering::Relaxed);
            let (seen, cached, blocks) = scheduler.prefix_cache_stats();
            metrics.prompt_tokens_total.store(seen, Ordering::Relaxed);
            metrics.prompt_tokens_cached.store(cached, Ordering::Relaxed);
            metrics.prefix_cache_blocks.store(blocks, Ordering::Relaxed);
            let idle = !scheduler.has_work();
            if idle || memory_read.elapsed() >= std::time::Duration::from_secs(1) {
                read_memory(&scheduler);
                memory_read = std::time::Instant::now();
            }
        }

        info!("ServingEngine dedicated OS thread shutting down.");
        Ok(())
    }
}

/// The client-facing event for one scheduler outcome.
fn outcome_event(outcome: StepOutcome) -> TokenEvent {
    match outcome {
        StepOutcome::Token { seq_id, token_id, is_eos, finish_reason } => {
            TokenEvent { seq_id, token_id, is_eos, finish_reason, error: None }
        }
        StepOutcome::Error { seq_id, message } => TokenEvent {
            seq_id,
            token_id: 0,
            is_eos: true,
            finish_reason: Some("error".to_string()),
            error: Some(message),
        },
    }
}
