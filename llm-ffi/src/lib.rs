use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::io::Write;
use std::os::raw::c_char;
use std::path::Path;
use std::sync::{Arc, Mutex};
use anyhow::{anyhow, bail, ensure, Context, Result};
use libc::c_void;

use llm_cli::models::Sampling;
use llm_core::backend::LlmBackend;
use llm_core::constraint::Rule;
use llm_core::tokenizer::{Detokenizer, LlmTokenizer};
use llm_core::types::{InferRequest, ModelMeta, SampleParams};
use llm_scheduler::engine::{ServingEngine, TokenEvent};

/// Sentinel returned by [`send_request`] and [`send_request_with`] to signal failure. `0` is a valid
/// (if astronomically unlikely) random `seq_id`, so it cannot double as an
/// error code; `u64::MAX` is reserved as the error sentinel and is never
/// handed out as a real `seq_id` (see `next_seq_id`).
pub const INVALID_SEQ_ID: u64 = u64::MAX;

/// Configuration for [`create_engine`].
///
/// # ABI note
/// `tokenizer_path` and `use_dummy` were added after the initial release.
/// Callers linking against the older 2-field layout MUST be recompiled:
/// this is a breaking ABI change, not additive.
#[repr(C)]
pub struct EngineConfig {
    pub model_path: *const c_char,
    /// Path to a `tokenizer.json`, or to a GGUF file to take the tokenizer from.
    /// Null: the one next to the model, else the one inside a GGUF file. With
    /// `use_dummy` and null, the engine takes no requests.
    pub tokenizer_path: *const c_char,
    pub block_pool_size: usize,
    /// Explicit, unambiguous opt-in to a non-functional dummy backend for
    /// testing the FFI plumbing without real weights. This is never inferred
    /// from `model_path` (a real model path could legitimately contain the
    /// substrings "dummy"/"tmp"/"temp", e.g. `/tmp/models/llama.gguf`).
    /// Its answers are made-up tokens.
    pub use_dummy: bool,
}

#[repr(C)]
pub struct ChatRequest {
    /// Given to the model as it is: no chat template is applied.
    pub prompt: *const c_char,
    pub temperature: f32,
    pub top_p: f32,
    pub max_tokens: usize,
}

/// One adapter of a blend, by the name it was loaded under.
#[repr(C)]
pub struct AdapterWeight {
    pub name: *const c_char,
    /// 1 is the adapter as trained.
    pub weight: f32,
}

/// No rule: the model writes what it likes.
pub const RULE_NONE: u32 = 0;
/// `rule` is a JSON Schema.
pub const RULE_JSON_SCHEMA: u32 = 1;
/// `rule` is a regular expression that the whole answer matches.
pub const RULE_REGEX: u32 = 2;
/// `rule` is a JSON list of texts, of which the answer is one.
pub const RULE_CHOICES: u32 = 3;
/// `rule` is a grammar as llama.cpp writes them (GBNF).
pub const RULE_GRAMMAR: u32 = 4;

/// A request for [`send_request_with`]. [`default_request`] fills it in.
///
/// # ABI note
/// Later versions may add fields at the end only. `size` tells them apart, so
/// programs compiled against this layout go on working.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RequestOptions {
    /// Size of this struct where the caller was compiled.
    pub size: usize,
    /// Given to the model as it is: no chat template is applied.
    pub prompt: *const c_char,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// 0: no limit.
    pub top_k: usize,
    /// 1: none.
    pub repetition_penalty: f32,
    /// Go on past the model's end tokens until `max_tokens`.
    pub ignore_eos: bool,
    /// One of the `RULE_` constants: what `rule` is.
    pub rule_kind: u32,
    pub rule: *const c_char,
    /// `adapter_count` adapters to answer with; null and 0 for the base model.
    pub adapters: *const AdapterWeight,
    pub adapter_count: usize,
}

#[repr(C)]
pub struct GenerationResult {
    pub token: u32,
    pub text: *mut c_char,
    pub is_eos: bool,
    /// `true` if this result represents a real error (bad handle, unknown
    /// seq_id, internal panic) rather than a clean end-of-stream. Callers
    /// should check this before treating `is_eos` as "generation finished
    /// normally".
    pub is_error: bool,
}

impl GenerationResult {
    fn error() -> Self {
        GenerationResult { token: 0, text: std::ptr::null_mut(), is_eos: true, is_error: true }
    }

    fn done() -> Self {
        GenerationResult { token: 0, text: std::ptr::null_mut(), is_eos: true, is_error: false }
    }
}

/// Owns the Tokio runtime the whole engine lives on, so `extern "C"`
/// functions (which cannot themselves be `async` and have no caller-provided
/// runtime) always have a live reactor to `spawn`/`block_on` against.
pub struct FfiEngineContext {
    runtime: tokio::runtime::Runtime,
    engine: ServingEngine,
    tokenizer: Option<Arc<LlmTokenizer>>,
    meta: ModelMeta,
    /// What the model's makers recommend, for what a request cannot say.
    sampling: Sampling,
    /// The answers that are not complete yet; `None` while a `poll_token` call
    /// waits for the next token of it.
    pending: Mutex<HashMap<u64, Option<Answer>>>,
}

struct Answer {
    events: tokio::sync::mpsc::UnboundedReceiver<TokenEvent>,
    text: Detokenizer<Arc<LlmTokenizer>>,
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

/// Runs the body of an exported function. An error or a panic, which must not
/// unwind into C, is kept for [`last_error`], printed, and gives `failed`.
fn guarded<T>(function: &str, failed: T, body: impl FnOnce() -> Result<T>) -> T {
    let error = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(Ok(v)) => return v,
        Ok(Err(e)) => format!("{e:#}"),
        Err(panic) => {
            let text = panic.downcast_ref::<String>().map(String::as_str).or(panic.downcast_ref::<&str>().copied());
            format!("internal error: {}", text.unwrap_or("panic"))
        }
    };
    let _ = writeln!(std::io::stderr(), "[llm-ffi] {function}: {error}");
    // C strings cannot hold a zero byte.
    let text = CString::new(error.replace('\0', "")).unwrap_or_default();
    let _ = LAST_ERROR.try_with(|last| *last.borrow_mut() = text);
    failed
}

/// Why the last function that failed on this thread did so; empty if none has.
/// Valid until the next failure on this thread. Not to be freed.
#[no_mangle]
pub extern "C" fn last_error() -> *const c_char {
    LAST_ERROR.try_with(|last| last.borrow().as_ptr()).unwrap_or(c"".as_ptr())
}

fn text<'a>(ptr: *const c_char, what: &str) -> Result<&'a str> {
    ensure!(!ptr.is_null(), "{what} is null");
    // SAFETY: caller contract on all public FFI functions requires
    // null-terminated C strings for any non-null char pointer.
    unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|_| anyhow!("{what} is not valid UTF-8"))
}

/// # SAFETY
/// `engine` must be null or come from `create_engine` and not be destroyed yet.
unsafe fn context<'a>(engine: *mut c_void) -> Result<&'a FfiEngineContext> {
    // SAFETY: the contract above. Shared, so C threads may call concurrently.
    unsafe { (engine as *const FfiEngineContext).as_ref() }.context("the engine is null")
}

/// Create a new serving engine instance.
///
/// Returns null on any failure: null/invalid `model_path`, no tokenizer
/// given, next to the model or in it, tokenizer load failure, or model weight
/// load failure. There is no silent fallback to a dummy backend on
/// real-model load failure. [`last_error`] tells the reason.
///
/// # SAFETY: The caller must ensure `config.model_path` and
/// `config.tokenizer_path` (when non-null) point to valid null-terminated C
/// strings for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn create_engine(config: EngineConfig) -> *mut c_void {
    guarded("create_engine", std::ptr::null_mut(), || create_engine_impl(config))
}

fn create_engine_impl(config: EngineConfig) -> Result<*mut c_void> {
    let model_path = text(config.model_path, "model_path")?;
    let given = (!config.tokenizer_path.is_null()).then(|| text(config.tokenizer_path, "tokenizer_path")).transpose()?;
    // A folder with a single GGUF file stands for that file.
    let path = if config.use_dummy { model_path.to_string() } else { llm_cli::models::resolve(model_path)? };
    let path = Path::new(&path);
    let tokenizer = match (given, config.use_dummy) {
        (None, true) => None,
        (given, _) => {
            let file = given.map_or_else(|| llm_cli::resolve_tokenizer_path(path), |p| Ok(p.into()));
            Some(Arc::new(file.and_then(LlmTokenizer::from_file::<std::path::PathBuf>).context("no tokenizer")?))
        }
    };

    if config.use_dummy {
        let dummy = llm_core::backend::DummyBackend::new();
        let meta = dummy.meta.clone();
        return start_engine(Box::new(dummy), meta, tokenizer, Sampling::default(), config.block_pool_size);
    }
    if let Some(text) = llm_cli::missing_gpu_support() {
        let _ = writeln!(std::io::stderr(), "[llm-ffi] create_engine: {text}");
    }
    let (backend, meta) = llm_cli::load_candle_backend(path, false, false, None)?;
    start_engine(backend, meta, tokenizer, Sampling::of(path), config.block_pool_size)
}

fn start_engine(
    backend: Box<dyn LlmBackend>,
    meta: ModelMeta,
    tokenizer: Option<Arc<LlmTokenizer>>,
    sampling: Sampling,
    block_pool_size: usize,
) -> Result<*mut c_void> {
    // Multi-thread runtime: ServingEngine::new spawns a background driver
    // task and send_request spawns a per-request forwarding task, both of
    // which need worker threads distinct from whatever thread the C caller
    // invokes these FFI functions from.
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().context("cannot start threads")?;

    // ServingEngine::new calls tokio::spawn synchronously (it is not an
    // async fn) which panics with "there is no reactor running" unless a
    // runtime context is entered on this thread. `enter()` installs that
    // context for the duration of the guard without requiring us to
    // `block_on` anything.
    let engine = {
        let _guard = runtime.enter();
        ServingEngine::new(backend, block_pool_size)
    };

    let context = Box::new(FfiEngineContext {
        runtime,
        engine,
        tokenizer,
        meta,
        sampling,
        pending: Mutex::new(HashMap::new()),
    });
    Ok(Box::into_raw(context) as *mut c_void)
}

/// Destroy a serving engine instance.
/// # SAFETY: The caller must pass a valid pointer returned by create_engine,
/// not used by any other thread concurrently, and not used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn destroy_engine(engine: *mut c_void) {
    guarded("destroy_engine", (), || {
        if !engine.is_null() {
            // SAFETY: caller contract above.
            drop(unsafe { Box::from_raw(engine as *mut FfiEngineContext) });
        }
        Ok(())
    })
}

/// Loads the fine-tuning adapter at `path` (PEFT folder or GGUF file) for
/// requests to name. Blocks until it is loaded.
///
/// # SAFETY: The caller must pass a valid engine pointer and null-terminated C
/// strings.
#[no_mangle]
pub unsafe extern "C" fn load_adapter(engine: *mut c_void, name: *const c_char, path: *const c_char) -> bool {
    guarded("load_adapter", false, || {
        // SAFETY: caller contract above.
        let context = unsafe { context(engine) }?;
        context.engine.load_named_adapter(text(name, "name")?, text(path, "path")?.into())?;
        Ok(true)
    })
}

/// Unloads an adapter. Fails while a request uses it.
///
/// # SAFETY: The caller must pass a valid engine pointer and a null-terminated
/// C string.
#[no_mangle]
pub unsafe extern "C" fn unload_adapter(engine: *mut c_void, name: *const c_char) -> bool {
    guarded("unload_adapter", false, || {
        // SAFETY: caller contract above.
        unsafe { context(engine) }?.engine.unload_named_adapter(text(name, "name")?)?;
        Ok(true)
    })
}

/// A request for `prompt` with what the model's makers recommend, 512 tokens
/// at most, no rule and no adapter. The pointer to `prompt` is kept, not the
/// text. With a null engine, `size` is 0, which [`send_request_with`] refuses.
///
/// # SAFETY: The caller must pass a valid engine pointer.
#[no_mangle]
pub unsafe extern "C" fn default_request(engine: *mut c_void, prompt: *const c_char) -> RequestOptions {
    let of = |size, s: Sampling| RequestOptions {
        size,
        prompt,
        max_tokens: 512,
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        repetition_penalty: s.repetition_penalty,
        ignore_eos: false,
        rule_kind: RULE_NONE,
        rule: std::ptr::null(),
        adapters: std::ptr::null(),
        adapter_count: 0,
    };
    guarded("default_request", of(0, Sampling::default()), || {
        // SAFETY: caller contract above.
        Ok(of(std::mem::size_of::<RequestOptions>(), unsafe { context(engine) }?.sampling))
    })
}

/// Send a generation request to the engine.
///
/// Returns the assigned `seq_id` on success, or [`INVALID_SEQ_ID`]
/// (`u64::MAX`) on any failure. `0` is a valid, real `seq_id` and must not be
/// treated as an error.
///
/// # SAFETY: The caller must pass a valid engine pointer (from
/// `create_engine`, not yet destroyed) and `request.prompt` must be a valid
/// null-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn send_request(engine: *mut c_void, request: ChatRequest) -> u64 {
    guarded("send_request", INVALID_SEQ_ID, || {
        // SAFETY: caller contract above.
        let context = unsafe { context(engine) }?;
        let params = SampleParams {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: context.sampling.top_k,
            repetition_penalty: context.sampling.repetition_penalty,
            max_new_tokens: request.max_tokens,
            ignore_eos: false,
        };
        send(context, text(request.prompt, "prompt")?, params, None, &[])
    })
}

/// Like [`send_request`], with everything a request can ask for.
///
/// # SAFETY: The caller must pass a valid engine pointer, and `request` must
/// point to `request.size` readable bytes. Every string in it must be
/// null-terminated, and `adapters` must point to `adapter_count` adapters.
/// None of it is used after the call.
#[no_mangle]
pub unsafe extern "C" fn send_request_with(engine: *mut c_void, request: *const RequestOptions) -> u64 {
    guarded("send_request_with", INVALID_SEQ_ID, || {
        // SAFETY: caller contract above.
        let context = unsafe { context(engine) }?;
        ensure!(!request.is_null(), "the request is null");
        // SAFETY: caller contract above; `size` comes first in every version.
        let size = unsafe { request.cast::<usize>().read() };
        ensure!(size == std::mem::size_of::<RequestOptions>(), "the size of the request is {size}: fill it in with default_request()");
        // SAFETY: caller contract above, and the size is that of this version.
        let r = unsafe { &*request };
        let rule = match r.rule_kind {
            RULE_NONE => None,
            RULE_JSON_SCHEMA => Some(Rule::Schema(serde_json::from_str(text(r.rule, "rule")?).context("the schema is not JSON")?)),
            RULE_REGEX => Some(Rule::Regex(text(r.rule, "rule")?.to_string())),
            RULE_CHOICES => Some(Rule::Choice(serde_json::from_str(text(r.rule, "rule")?).context("the choices are not a JSON list of texts")?)),
            RULE_GRAMMAR => Some(Rule::Grammar(text(r.rule, "rule")?.to_string())),
            kind => bail!("there is no rule_kind {kind}"),
        };
        let adapters = match r.adapter_count {
            0 => &[],
            n => {
                ensure!(!r.adapters.is_null(), "adapters is null but adapter_count is {n}");
                // SAFETY: caller contract above.
                unsafe { std::slice::from_raw_parts(r.adapters, n) }
            }
        };
        let adapters = adapters.iter().map(|a| Ok((text(a.name, "the name of an adapter")?.to_string(), a.weight))).collect::<Result<Vec<_>>>()?;
        let params = SampleParams {
            temperature: r.temperature,
            top_p: r.top_p,
            top_k: r.top_k,
            repetition_penalty: r.repetition_penalty,
            max_new_tokens: r.max_tokens,
            ignore_eos: r.ignore_eos,
        };
        send(context, text(r.prompt, "prompt")?, params, rule, &adapters)
    })
}

fn next_seq_id() -> u64 {
    loop {
        let candidate = rand::random::<u64>();
        if candidate != INVALID_SEQ_ID {
            return candidate;
        }
    }
}

fn send(context: &FfiEngineContext, prompt: &str, params: SampleParams, rule: Option<Rule>, adapters: &[(String, f32)]) -> Result<u64> {
    let tokenizer = context.tokenizer.clone().context("this use_dummy engine was created without a tokenizer_path")?;
    ensure!((0.0..=f32::MAX).contains(&params.temperature), "temperature must be at least 0");
    ensure!(params.top_p > 0.0 && params.top_p <= 1.0, "top_p must be above 0 and at most 1");
    ensure!(params.repetition_penalty > 0.0 && params.repetition_penalty.is_finite(), "repetition_penalty must be above 0");
    ensure!(params.max_new_tokens > 0, "max_tokens must be at least 1");
    ensure!(rule.is_none() || !params.ignore_eos, "ignore_eos cannot be combined with a rule for the answer");

    let mut prompt_tokens = tokenizer.encode(prompt, true).context("cannot turn the prompt into tokens")?;
    llm_cli::maybe_prepend_bos(&mut prompt_tokens, &context.meta);
    let constraint = rule.map(|r| llm_cli::structured::constraint(&context.engine, &tokenizer, &context.meta, prompt, &r)).transpose()?;

    let seq_id = next_seq_id();
    let events = context.engine.add_request_stream(InferRequest {
        seq_id,
        prompt_tokens,
        max_new_tokens: params.max_new_tokens,
        sample_params: params,
        media: Default::default(),
        adapters: context.engine.mix_of(adapters)?,
        constraint,
    })?;
    let skip = tokenizer.special_ids(&[]);
    let answer = Answer { events, text: Detokenizer::new(tokenizer, skip) };
    context.pending().insert(seq_id, Some(answer));
    Ok(seq_id)
}

impl FfiEngineContext {
    fn pending(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Option<Answer>>> {
        // Each change of the map is a single call, so a panic leaves it whole.
        self.pending.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Cancel an in-flight request and immediately free its KV blocks. A
/// `poll_token` call that waits for it returns the end of the stream.
///
/// # SAFETY: The caller must pass a valid engine pointer.
#[no_mangle]
pub unsafe extern "C" fn cancel_request(engine: *mut c_void, seq_id: u64) {
    guarded("cancel_request", (), || {
        // SAFETY: caller contract above.
        let context = unsafe { context(engine) }?;
        context.pending().remove(&seq_id);
        context.engine.cancel_request(seq_id);
        Ok(())
    })
}

/// Poll the next token event for a sequence, blocking the calling thread
/// until one is available (this is a synchronous, C-callable function; a C
/// caller cannot `.await`, so we `block_on` the owned runtime here).
///
/// A `seq_id` that is unknown, already ended or being polled by another
/// thread is an error, not the end of a stream.
///
/// # SAFETY: The caller must pass a valid engine pointer.
#[no_mangle]
pub unsafe extern "C" fn poll_token(engine: *mut c_void, seq_id: u64) -> GenerationResult {
    guarded("poll_token", GenerationResult::error(), || {
        // SAFETY: caller contract above.
        poll(unsafe { context(engine) }?, seq_id)
    })
}

fn poll(context: &FfiEngineContext, seq_id: u64) -> Result<GenerationResult> {
    let mut answer = match context.pending().get_mut(&seq_id).map(Option::take) {
        Some(Some(answer)) => answer,
        Some(None) => bail!("another thread is polling request {seq_id}"),
        None => bail!("request {seq_id} is unknown or has ended"),
    };
    let event = context.runtime.block_on(answer.events.recv());
    let mut pending = context.pending();
    if !pending.contains_key(&seq_id) {
        return Ok(GenerationResult::done()); // cancelled meanwhile
    }
    let event = match event {
        Some(TokenEvent { error: Some(e), .. }) => Err(anyhow!(e)),
        Some(event) => Ok(event),
        None => Err(anyhow!("the engine stopped before the answer was complete")),
    };
    let event = event.inspect_err(|_| {
        pending.remove(&seq_id);
    })?;
    // C strings cannot hold a zero byte.
    let text = answer.text.push(event.token_id, event.is_eos).replace('\0', "");
    if event.is_eos {
        pending.remove(&seq_id);
    } else {
        pending.insert(seq_id, Some(answer));
    }
    Ok(GenerationResult {
        token: event.token_id,
        text: CString::new(text).unwrap_or_default().into_raw(),
        is_eos: event.is_eos,
        is_error: false,
    })
}

/// Free a string allocated by the FFI.
/// # SAFETY: The caller must pass a valid pointer returned by poll_token, or null.
#[no_mangle]
pub unsafe extern "C" fn free_string(s: *mut c_char) {
    guarded("free_string", (), || {
        if !s.is_null() {
            // SAFETY: caller contract above; `s` came from `CString::into_raw`.
            drop(unsafe { CString::from_raw(s) });
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    fn engine_config(use_dummy: bool, model: &CString, tokenizer: Option<&CString>) -> EngineConfig {
        EngineConfig {
            model_path: model.as_ptr(),
            tokenizer_path: tokenizer.map(|t| t.as_ptr()).unwrap_or(std::ptr::null()),
            block_pool_size: 16,
            use_dummy,
        }
    }

    /// Fix #3: create_engine must never silently infer a dummy backend from
    /// the model path; a legitimate path containing "tmp"/"dummy"/"temp"
    /// (e.g. under /tmp) must still attempt to load a real model.
    #[test]
    fn dummy_backend_requires_explicit_opt_in() {
        let model = CString::new("/tmp/models/definitely-not-real.gguf").unwrap();
        // use_dummy = false and a bogus path: real load must fail closed
        // (null), never silently substitute a working-looking dummy engine.
        let config = engine_config(false, &model, None);
        let ptr = unsafe { create_engine(config) };
        assert!(ptr.is_null(), "a bogus, non-dummy model path must fail to null, not silently use DummyBackend");
    }

    /// Explicit opt-in (`use_dummy: true`) must succeed even with no
    /// tokenizer path and even though the model path doesn't exist.
    #[test]
    fn dummy_backend_explicit_opt_in_succeeds() {
        let model = CString::new("/nonexistent/model.gguf").unwrap();
        let config = engine_config(true, &model, None);
        let ptr = unsafe { create_engine(config) };
        assert!(!ptr.is_null(), "use_dummy:true must succeed regardless of model_path");
        unsafe { destroy_engine(ptr) };
    }

    /// Fix #14: the send_request failure sentinel must never collide with a
    /// real seq_id space in a way that's ambiguous; specifically send_request
    /// on a null engine must return INVALID_SEQ_ID (u64::MAX), not 0.
    #[test]
    fn send_request_on_null_engine_returns_sentinel_not_zero() {
        let prompt = CString::new("hello").unwrap();
        let req = ChatRequest { prompt: prompt.as_ptr(), temperature: 0.7, top_p: 0.9, max_tokens: 8 };
        let seq_id = unsafe { send_request(std::ptr::null_mut(), req) };
        assert_eq!(seq_id, INVALID_SEQ_ID);
        assert_ne!(seq_id, 0, "0 is a valid seq_id and must not double as the error sentinel");
    }

    /// Fix #1: create_engine builds and owns its own Tokio runtime, so
    /// calling it from a plain (non-async, no-runtime) test/thread must not
    /// panic with "there is no reactor running".
    #[test]
    fn create_engine_works_with_no_ambient_tokio_runtime() {
        let model = CString::new("dummy").unwrap();
        let config = engine_config(true, &model, None);
        let ptr = unsafe { create_engine(config) };
        assert!(!ptr.is_null());
        unsafe { destroy_engine(ptr) };
    }

    /// Fix #1: a panic inside an extern "C" fn must be caught, not unwind
    /// across the FFI boundary. poll_token on a null engine should return a
    /// clean error result rather than panicking the process.
    #[test]
    fn poll_token_on_null_engine_is_a_clean_error_not_a_panic() {
        let result = unsafe { poll_token(std::ptr::null_mut(), 42) };
        assert!(result.is_error);
        assert!(result.text.is_null());
    }

    use llm_core::types::*;

    /// Answers with the tokens of `ANSWER` in turn, slowly, then ends or panics.
    struct Script {
        panics: bool,
        step: std::sync::atomic::AtomicUsize,
        prompt: Arc<Mutex<Vec<u32>>>,
    }
    const ANSWER: [u32; 6] = [0, 1, 2, 3, 4, 5];

    impl LlmBackend for Script {
        fn load_weights(&mut self, _: &Path) -> anyhow::Result<ModelMeta> {
            anyhow::bail!("nothing to load")
        }
        fn forward_pass(&self, b: &BatchInput) -> anyhow::Result<BatchOutput> {
            std::thread::sleep(std::time::Duration::from_millis(20));
            if b.is_prefill[0] {
                if let Ok(mut p) = self.prompt.lock() {
                    p.clone_from(&b.token_ids);
                }
            }
            let step = self.step.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert!(!self.panics || step < 2, "backend bug");
            Ok(BatchOutput { seq_ids: b.seq_ids.clone(), next_tokens: vec![ANSWER[step % ANSWER.len()]], logits: None })
        }
        fn sample(&self, _: &[f32], _: &SampleParams, _: &[TokenId]) -> anyhow::Result<TokenId> {
            Ok(0)
        }
        fn kv_cache_config(&self) -> KvCacheConfig {
            llm_core::backend::DummyBackend::new().kv_cache_config()
        }
        fn name(&self) -> &str {
            "script"
        }
    }

    /// Words that carry their space, and a character of four byte tokens.
    const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
        "normalizer":null,"pre_tokenizer":null,"post_processor":null,
        "decoder":{"type":"Sequence","decoders":[
            {"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":" ","start":1,"stop":0}]},
        "model":{"type":"BPE","unk_token":null,"byte_fallback":true,"merges":[],
            "vocab":{"▁Hello":0,"▁world":1,"<0xF0>":2,"<0x9F>":3,"<0x98>":4,"<0x80>":5,"h":6,"i":7}}}"#;

    /// An engine, and the prompt tokens its backend sees.
    fn scripted(panics: bool) -> (*mut c_void, Arc<Mutex<Vec<u32>>>) {
        let prompt = Arc::new(Mutex::new(Vec::new()));
        let backend = Script { panics, step: Default::default(), prompt: prompt.clone() };
        let meta = ModelMeta { add_bos_token: true, bos_token_id: Some(5), ..llm_core::backend::DummyBackend::new().meta };
        let tokenizer = Arc::new(LlmTokenizer::from_str(TOKENIZER).unwrap());
        let engine = start_engine(Box::new(backend), meta, Some(tokenizer), Sampling::default(), 64).unwrap();
        assert!(!engine.is_null());
        (engine, prompt)
    }

    fn send(engine: *mut c_void, max_tokens: usize, temperature: f32) -> u64 {
        let prompt = CString::new("hi").unwrap();
        unsafe { send_request(engine, ChatRequest { prompt: prompt.as_ptr(), temperature, top_p: 0.9, max_tokens }) }
    }

    fn poll(engine: *mut c_void, seq_id: u64) -> (String, bool, bool) {
        let r = unsafe { poll_token(engine, seq_id) };
        let part = if r.text.is_null() { "" } else { text(r.text, "text").unwrap() }.to_string();
        unsafe { free_string(r.text) };
        (part, r.is_eos, r.is_error)
    }

    #[test]
    fn an_answer_arrives_whole_and_its_id_ends_with_it() {
        let (engine, prompt) = scripted(false);
        let seq = send(engine, 6, 0.0);
        let parts: Vec<_> = (0..6).map(|_| poll(engine, seq)).collect();
        assert_eq!(parts.iter().map(|p| p.0.as_str()).collect::<String>(), "Hello world😀");
        assert_eq!(parts.iter().map(|p| (p.1, p.2)).collect::<Vec<_>>(), [[(false, false); 5].as_slice(), &[(true, false)]].concat());
        assert_eq!(*prompt.lock().unwrap(), [5, 6, 7], "the model's BOS token is missing");
        assert_eq!(poll(engine, seq), (String::new(), true, true));
        assert_eq!(send(engine, 6, f32::NAN), INVALID_SEQ_ID);
        assert_eq!(send(engine, 0, 0.0), INVALID_SEQ_ID);
        unsafe { destroy_engine(engine) };
    }

    #[test]
    fn a_crashed_engine_is_an_error_not_the_end_of_the_answer() {
        let (engine, _) = scripted(true);
        let seq = send(engine, 100, 0.0);
        let last = loop {
            let r = poll(engine, seq);
            if r.1 {
                break r;
            }
        };
        assert!(last.2, "reported as a clean end");
        assert_eq!(send(engine, 100, 0.0), INVALID_SEQ_ID);
        unsafe { destroy_engine(engine) };
    }

    #[test]
    fn a_second_poller_gets_an_error_and_a_cancelled_one_the_end() {
        let (engine, _) = scripted(false);
        let seq = send(engine, 1_000_000, 0.0);
        let shared = engine as usize;
        // Two threads poll the same id until each has seen an end or error.
        let both: Vec<_> = (0..2)
            .map(|_| {
                std::thread::spawn(move || loop {
                    let (_, end, error) = poll(shared as *mut c_void, seq);
                    if error {
                        break true;
                    }
                    if end {
                        break false;
                    }
                })
            })
            .collect();
        while both.iter().all(|t| !t.is_finished()) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        unsafe { cancel_request(engine, seq) };
        let errors = both.into_iter().map(|t| t.join().unwrap()).filter(|e| *e).count();
        assert!(errors >= 1, "both pollers saw a clean end");
        assert!(poll(engine, seq).2);
        unsafe { destroy_engine(engine) };
    }

    fn why() -> String {
        text(last_error(), "error").unwrap().to_string()
    }

    #[test]
    fn a_failure_says_why() {
        assert_eq!(unsafe { send_request_with(std::ptr::null_mut(), std::ptr::null()) }, INVALID_SEQ_ID);
        assert_eq!(why(), "the engine is null");
        let (engine, _) = scripted(false);
        assert_eq!(send(engine, 0, 0.0), INVALID_SEQ_ID);
        assert_eq!(why(), "max_tokens must be at least 1");
        assert!(std::thread::spawn(why).join().unwrap().is_empty(), "another thread's error");
        assert!(poll(engine, 7).2);
        assert_eq!(why(), "request 7 is unknown or has ended");
        let (name, path) = (c"mine", c"/nonexistent");
        assert!(!unsafe { load_adapter(engine, name.as_ptr(), path.as_ptr()) });
        assert!(why().contains("adapter"), "{}", why());
        assert!(!unsafe { unload_adapter(engine, name.as_ptr()) });
        assert!(why().contains("not loaded"), "{}", why());
        assert!(!unsafe { load_adapter(engine, name.as_ptr(), std::ptr::null()) });
        assert_eq!(why(), "path is null");
        unsafe { destroy_engine(engine) };
    }

    #[test]
    fn a_request_with_options_is_checked() {
        let (engine, _) = scripted(false);
        let good = unsafe { default_request(engine, c"hi".as_ptr()) };
        assert_eq!((good.top_k, good.repetition_penalty, good.size), (40, 1.0, std::mem::size_of::<RequestOptions>()));
        let ask = |r: RequestOptions| unsafe { send_request_with(engine, &r) };
        let seq = ask(RequestOptions { max_tokens: 1, ..good });
        assert_eq!(poll(engine, seq), (" Hello".trim_start().to_string(), true, false));
        let one = [AdapterWeight { name: c"mine".as_ptr(), weight: 1.0 }];
        for (bad, says) in [
            (RequestOptions { size: 8, ..good }, "default_request"),
            (RequestOptions { repetition_penalty: 0.0, ..good }, "repetition_penalty"),
            (RequestOptions { rule_kind: 9, ..good }, "rule_kind 9"),
            (RequestOptions { rule_kind: RULE_REGEX, ..good }, "rule is null"),
            (RequestOptions { rule_kind: RULE_JSON_SCHEMA, rule: c"{".as_ptr(), ..good }, "not JSON"),
            (RequestOptions { rule_kind: RULE_CHOICES, rule: c"[1]".as_ptr(), ..good }, "list of texts"),
            (RequestOptions { rule_kind: RULE_GRAMMAR, rule: c"root ::= (".as_ptr(), ..good }, ""),
            (RequestOptions { adapter_count: 1, ..good }, "adapters is null"),
            (RequestOptions { adapter_count: 1, adapters: one.as_ptr(), ..good }, "mine"),
        ] {
            assert_eq!(ask(bad), INVALID_SEQ_ID, "{says}");
            assert!(why().contains(says), "{says}: {}", why());
        }
        let nothing = unsafe { default_request(std::ptr::null_mut(), c"hi".as_ptr()) };
        assert_eq!(nothing.size, 0);
        unsafe { destroy_engine(engine) };
    }
}
