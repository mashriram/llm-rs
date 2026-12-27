use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::path::Path;
use std::sync::{Arc, Mutex};
use libc::c_void;

use llm_cli::models::Sampling;
use llm_core::backend::LlmBackend;
use llm_core::tokenizer::{Detokenizer, LlmTokenizer};
use llm_core::types::{InferRequest, ModelMeta, SampleParams};
use llm_scheduler::engine::{ServingEngine, TokenEvent};

/// Sentinel returned by [`send_request`] to signal failure. `0` is a valid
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

fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller contract on all public FFI functions requires
    // null-terminated C strings for any non-null char pointer.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

/// Create a new serving engine instance.
///
/// Returns null on any failure: null/invalid `model_path`, no tokenizer
/// given, next to the model or in it, tokenizer load failure, or model weight
/// load failure. There is no silent fallback to a dummy backend on
/// real-model load failure — a null return is the only failure signal.
///
/// # SAFETY: The caller must ensure `config.model_path` and
/// `config.tokenizer_path` (when non-null) point to valid null-terminated C
/// strings for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn create_engine(config: EngineConfig) -> *mut c_void {
    // The whole body runs inside catch_unwind: a panic anywhere below
    // (including inside llm-core/llm-scheduler code we call into) must never
    // unwind across this extern "C" boundary, which is documented UB.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        create_engine_impl(config)
    }));
    match result {
        Ok(ptr) => ptr,
        Err(_) => {
            eprintln!("[llm-ffi] panic caught in create_engine; returning null");
            std::ptr::null_mut()
        }
    }
}

fn create_engine_impl(config: EngineConfig) -> *mut c_void {
    let model_path = match cstr_to_str(config.model_path) {
        Some(s) => s,
        None => {
            eprintln!("[llm-ffi] create_engine: model_path is null or not valid UTF-8");
            return std::ptr::null_mut();
        }
    };

    let tokenizer = match (cstr_to_str(config.tokenizer_path), config.use_dummy) {
        (None, true) => None,
        (given, _) => {
            // Null means none was given; anything else unreadable is a mistake.
            let path = match given {
                Some(p) => Ok(p.into()),
                None if config.tokenizer_path.is_null() => llm_cli::models::resolve(model_path).and_then(|m| llm_cli::resolve_tokenizer_path(Path::new(&m))),
                None => Err(anyhow::anyhow!("tokenizer_path is not valid UTF-8")),
            };
            match path.and_then(LlmTokenizer::from_file::<std::path::PathBuf>) {
                Ok(t) => Some(Arc::new(t)),
                Err(e) => {
                    eprintln!("[llm-ffi] create_engine: no tokenizer: {e:#}");
                    return std::ptr::null_mut();
                }
            }
        }
    };

    if config.use_dummy {
        let dummy = llm_core::backend::DummyBackend::new();
        let meta = dummy.meta.clone();
        return start_engine(Box::new(dummy), meta, tokenizer, Sampling::default(), config.block_pool_size);
    }
    if let Some(text) = llm_cli::missing_gpu_support() {
        eprintln!("[llm-ffi] create_engine: {text}");
    }
    // A folder with a single GGUF file stands for that file.
    let loaded = llm_cli::models::resolve(model_path).and_then(|path| {
        let path = Path::new(&path);
        let (backend, meta) = llm_cli::load_candle_backend(path, false, false, None)?;
        Ok((backend, meta, Sampling::of(path)))
    });
    match loaded {
        Ok((backend, meta, sampling)) => start_engine(backend, meta, tokenizer, sampling, config.block_pool_size),
        Err(e) => {
            eprintln!("[llm-ffi] create_engine: {e:#}");
            std::ptr::null_mut()
        }
    }
}

fn start_engine(
    backend: Box<dyn LlmBackend>,
    meta: ModelMeta,
    tokenizer: Option<Arc<LlmTokenizer>>,
    sampling: Sampling,
    block_pool_size: usize,
) -> *mut c_void {
    // Multi-thread runtime: ServingEngine::new spawns a background driver
    // task and send_request spawns a per-request forwarding task, both of
    // which need worker threads distinct from whatever thread the C caller
    // invokes these FFI functions from.
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("[llm-ffi] create_engine: failed to build Tokio runtime: {:?}", e);
            return std::ptr::null_mut();
        }
    };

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
    Box::into_raw(context) as *mut c_void
}

/// Destroy a serving engine instance.
/// # SAFETY: The caller must pass a valid pointer returned by create_engine,
/// not used by any other thread concurrently, and not used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn destroy_engine(engine: *mut c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !engine.is_null() {
            // SAFETY: caller contract above.
            let _ = Box::from_raw(engine as *mut FfiEngineContext);
        }
    }));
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
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        send_request_impl(engine, request)
    }));
    result.unwrap_or_else(|_| {
        eprintln!("[llm-ffi] panic caught in send_request; returning INVALID_SEQ_ID");
        INVALID_SEQ_ID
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

fn send_request_impl(engine: *mut c_void, request: ChatRequest) -> u64 {
    if engine.is_null() {
        return INVALID_SEQ_ID;
    }
    // SAFETY: caller contract on send_request; shared `&FfiEngineContext` avoids
    // aliasing `&mut` UB when concurrent C threads call send_request/poll_token.
    let context = unsafe { &*(engine as *const FfiEngineContext) };

    let prompt = match cstr_to_str(request.prompt) {
        Some(s) => s,
        None => return INVALID_SEQ_ID,
    };

    let tokenizer = match &context.tokenizer {
        Some(t) => t.clone(),
        None => {
            eprintln!("[llm-ffi] send_request: this use_dummy engine was created without a tokenizer_path");
            return INVALID_SEQ_ID;
        }
    };

    if !(0.0..=f32::MAX).contains(&request.temperature) || !(request.top_p > 0.0 && request.top_p <= 1.0) || request.max_tokens == 0 {
        eprintln!("[llm-ffi] send_request: temperature must be at least 0, top_p above 0 and at most 1, and max_tokens at least 1");
        return INVALID_SEQ_ID;
    }

    let mut prompt_tokens = match tokenizer.encode(prompt, true) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("[llm-ffi] send_request: failed to tokenize prompt: {:?}", e);
            return INVALID_SEQ_ID;
        }
    };

    llm_cli::maybe_prepend_bos(&mut prompt_tokens, &context.meta);

    let seq_id = next_seq_id();

    let infer_req = InferRequest {
        seq_id,
        prompt_tokens,
        sample_params: SampleParams {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: context.sampling.top_k,
            repetition_penalty: context.sampling.repetition_penalty,
            max_new_tokens: request.max_tokens,
            ignore_eos: false,
        },
        max_new_tokens: request.max_tokens,
        media: Default::default(),
        adapters: Default::default(),
        constraint: None,
    };

    let events = match context.engine.add_request_stream(infer_req) {
        Ok(rx) => rx,
        Err(e) => {
            eprintln!("[llm-ffi] send_request: {e:#}");
            return INVALID_SEQ_ID;
        }
    };
    let skip = tokenizer.special_ids(&[]);
    let answer = Answer { events, text: Detokenizer::new(tokenizer, skip) };

    if let Ok(mut map) = context.pending.lock() {
        map.insert(seq_id, Some(answer));
    } else {
        context.engine.cancel_request(seq_id);
        return INVALID_SEQ_ID;
    }

    seq_id
}

/// Cancel an in-flight request and immediately free its KV blocks. A
/// `poll_token` call that waits for it returns the end of the stream.
///
/// # SAFETY: The caller must pass a valid engine pointer.
#[no_mangle]
pub unsafe extern "C" fn cancel_request(engine: *mut c_void, seq_id: u64) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if engine.is_null() {
            return;
        }
        // SAFETY: caller contract on cancel_request; shared reference only.
        let context = unsafe { &*(engine as *const FfiEngineContext) };
        if let Ok(mut map) = context.pending.lock() {
            map.remove(&seq_id);
        }
        context.engine.cancel_request(seq_id);
    }));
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
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        poll_token_impl(engine, seq_id)
    }));
    result.unwrap_or_else(|_| {
        eprintln!("[llm-ffi] panic caught in poll_token; returning error result");
        GenerationResult::error()
    })
}

fn poll_token_impl(engine: *mut c_void, seq_id: u64) -> GenerationResult {
    if engine.is_null() {
        return GenerationResult::error();
    }
    // SAFETY: caller contract on poll_token; shared `&FfiEngineContext` avoids
    // aliasing `&mut` UB under concurrent FFI calls.
    let context = unsafe { &*(engine as *const FfiEngineContext) };

    let mut answer = match context.pending.lock() {
        Ok(mut map) => match map.get_mut(&seq_id).map(Option::take) {
            Some(Some(answer)) => answer,
            Some(None) => {
                eprintln!("[llm-ffi] poll_token: another thread is polling seq {seq_id}");
                return GenerationResult::error();
            }
            None => {
                eprintln!("[llm-ffi] poll_token: seq {seq_id} is unknown or has ended");
                return GenerationResult::error();
            }
        },
        Err(_) => return GenerationResult::error(),
    };

    let event = context.runtime.block_on(answer.events.recv());
    let Ok(mut map) = context.pending.lock() else {
        return GenerationResult::error();
    };
    if !map.contains_key(&seq_id) {
        return GenerationResult::done(); // cancelled meanwhile
    }
    let event = match event {
        Some(TokenEvent { error: None, .. }) => event,
        Some(TokenEvent { error: Some(e), .. }) => {
            eprintln!("[llm-ffi] poll_token seq {seq_id} error: {e}");
            None
        }
        None => {
            eprintln!("[llm-ffi] poll_token seq {seq_id}: the engine stopped before the answer was complete");
            None
        }
    };
    let Some(event) = event else {
        map.remove(&seq_id);
        return GenerationResult::error();
    };
    // C strings cannot hold a zero byte.
    let text = answer.text.push(event.token_id, event.is_eos).replace('\0', "");
    if event.is_eos {
        map.remove(&seq_id);
    } else {
        map.insert(seq_id, Some(answer));
    }
    GenerationResult {
        token: event.token_id,
        text: CString::new(text).unwrap_or_default().into_raw(),
        is_eos: event.is_eos,
        is_error: false,
    }
}

/// Free a string allocated by the FFI.
/// # SAFETY: The caller must pass a valid pointer returned by poll_token, or null.
#[no_mangle]
pub unsafe extern "C" fn free_string(s: *mut c_char) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !s.is_null() {
            // SAFETY: caller contract above; `s` came from `CString::into_raw`.
            let _ = CString::from_raw(s);
        }
    }));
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
        let engine = start_engine(Box::new(backend), meta, Some(tokenizer), Sampling::default(), 64);
        assert!(!engine.is_null());
        (engine, prompt)
    }

    fn send(engine: *mut c_void, max_tokens: usize, temperature: f32) -> u64 {
        let prompt = CString::new("hi").unwrap();
        unsafe { send_request(engine, ChatRequest { prompt: prompt.as_ptr(), temperature, top_p: 0.9, max_tokens }) }
    }

    fn poll(engine: *mut c_void, seq_id: u64) -> (String, bool, bool) {
        let r = unsafe { poll_token(engine, seq_id) };
        let text = cstr_to_str(r.text).unwrap_or_default().to_string();
        unsafe { free_string(r.text) };
        (text, r.is_eos, r.is_error)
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
}
