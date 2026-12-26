//! Python bindings for llm-rs, exposing a small, vLLM-style API:
//!
//! ```python
//! from llm_rs import LLM, SamplingParams
//! llm = LLM(model="path/to/model.gguf")
//! outputs = llm.generate(["Hello, how are you?"], SamplingParams(temperature=0.7, max_tokens=64))
//! print(outputs[0].text)
//! ```
//!
//! Binds directly to llm-core/llm-scheduler (not through the C `llm-ffi` layer) so this
//! crate owns its own Tokio runtime and a real `LlmTokenizer`, sidestepping the two
//! FFI-layer bugs (`tokio::spawn` with no reactor present, placeholder char-cast
//! "tokenization") that a prior audit found in `llm-ffi`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;

use llm_cli::models::Sampling;
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::{InferRequest, ModelMeta, SampleParams, SeqId, TokenId};
use llm_scheduler::engine::{QueueFull, ServingEngine};

// Reuse the exact same chat-template rendering `llm-cli`'s HTTP server and
// chat TUI use, rather than a third independent (and, per a prior audit,
// inevitably drifting) copy of this logic.
use llm_cli::{encode_prompt, maybe_prepend_bos, render_prompt, ChatMessage};

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() > n {
        let t: String = s.chars().take(n).collect();
        format!("{t}...")
    } else {
        s.to_string()
    }
}

/// How `generate()` draws its answers. `None` means what the model's makers
/// recommend in `generation_config.json`, or else the engine's usual value, as
/// for `llm serve`. `max_tokens` limits the length of an answer.
#[pyclass(module = "llm_rs")]
#[derive(Clone, Debug)]
pub struct SamplingParams {
    #[pyo3(get, set)]
    pub temperature: Option<f32>,
    #[pyo3(get, set)]
    pub top_p: Option<f32>,
    #[pyo3(get, set)]
    pub top_k: Option<usize>,
    #[pyo3(get, set)]
    pub repetition_penalty: Option<f32>,
    #[pyo3(get, set)]
    pub max_tokens: usize,
}

impl SamplingParams {
    fn resolve(&self, usual: Sampling) -> PyResult<SampleParams> {
        let p = SampleParams {
            temperature: self.temperature.unwrap_or(usual.temperature),
            top_p: self.top_p.unwrap_or(usual.top_p),
            top_k: self.top_k.unwrap_or(usual.top_k),
            repetition_penalty: self.repetition_penalty.unwrap_or(usual.repetition_penalty),
            max_new_tokens: self.max_tokens,
            ignore_eos: false,
        };
        let wrong = if !p.temperature.is_finite() || p.temperature < 0.0 {
            "temperature must be a finite number >= 0.0"
        } else if !(0.0..=1.0).contains(&p.top_p) {
            "top_p must be between 0.0 and 1.0"
        } else if !p.repetition_penalty.is_finite() || p.repetition_penalty <= 0.0 {
            "repetition_penalty must be a finite number > 0.0"
        } else if p.max_new_tokens == 0 {
            "max_tokens must be >= 1"
        } else {
            return Ok(p);
        };
        Err(PyValueError::new_err(wrong))
    }
}

#[pymethods]
impl SamplingParams {
    #[new]
    #[pyo3(signature = (temperature=None, top_p=None, top_k=None, repetition_penalty=None, max_tokens=256))]
    fn new(
        temperature: Option<f32>,
        top_p: Option<f32>,
        top_k: Option<usize>,
        repetition_penalty: Option<f32>,
        max_tokens: usize,
    ) -> PyResult<Self> {
        let params = Self { temperature, top_p, top_k, repetition_penalty, max_tokens };
        params.resolve(Sampling::default())?;
        Ok(params)
    }

    fn __repr__(&self) -> String {
        let show = |v: Option<String>| v.unwrap_or_else(|| "None".to_string());
        format!(
            "SamplingParams(temperature={}, top_p={}, top_k={}, repetition_penalty={}, max_tokens={})",
            show(self.temperature.map(|v| v.to_string())),
            show(self.top_p.map(|v| v.to_string())),
            show(self.top_k.map(|v| v.to_string())),
            show(self.repetition_penalty.map(|v| v.to_string())),
            self.max_tokens
        )
    }
}

/// The result of generating from one prompt.
#[pyclass(module = "llm_rs")]
#[derive(Clone)]
pub struct RequestOutput {
    #[pyo3(get)]
    pub prompt: String,
    #[pyo3(get)]
    pub text: String,
    #[pyo3(get)]
    pub token_ids: Vec<u32>,
    /// "stop", "length", or "error: ..." (see `error`).
    #[pyo3(get)]
    pub finish_reason: String,
    /// Why this prompt failed; `None` if it did not. `text` then holds only
    /// what was generated before.
    #[pyo3(get)]
    pub error: Option<String>,
    #[pyo3(get)]
    pub prefill_tokens_per_sec: f64,
    #[pyo3(get)]
    pub decode_tokens_per_sec: f64,
}

#[pymethods]
impl RequestOutput {
    fn __repr__(&self) -> String {
        format!(
            "RequestOutput(prompt={:?}, text={:?}, finish_reason={:?})",
            truncate(&self.prompt, 40),
            truncate(&self.text, 60),
            self.finish_reason
        )
    }
}

/// A loaded model, ready to serve `generate()` calls. Owns its own Tokio
/// runtime and background scheduler — there is no need for a caller to be
/// inside any async context; every method here is a plain blocking call.
#[pyclass(module = "llm_rs")]
pub struct LLM {
    engine: Arc<ServingEngine>,
    tokenizer: Arc<LlmTokenizer>,
    runtime: tokio::runtime::Runtime,
    next_seq_id: AtomicU64,
    eos_token_ids: Vec<u32>,
    backend_name: String,
    model_name: String,
    meta: ModelMeta,
    sampling: Sampling,
}

fn resolve_tokenizer_path(model_path: &Path, tokenizer_path: Option<String>) -> PyResult<PathBuf> {
    if let Some(p) = tokenizer_path {
        let p = PathBuf::from(p);
        if !p.exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "tokenizer_path {:?} does not exist",
                p
            )));
        }
        return Ok(p);
    }
    let dir = if model_path.is_file() {
        model_path.parent().ok_or_else(|| {
            PyValueError::new_err(format!(
                "model path {:?} has no parent directory to look for tokenizer.json in \
                 — pass tokenizer_path=... explicitly",
                model_path
            ))
        })?
    } else {
        model_path
    };
    let candidate = dir.join("tokenizer.json");
    if !candidate.exists() {
        return Err(PyFileNotFoundError::new_err(format!(
            "no tokenizer.json found next to {:?} — pass tokenizer_path=... explicitly",
            model_path
        )));
    }
    Ok(candidate)
}

#[pymethods]
impl LLM {
    /// Load a model (GGUF file or HF-style safetensors directory) and start
    /// its serving engine. Hardware backend (CUDA/Metal/CPU) is chosen
    /// automatically by `HardwareProfile`, the same runtime dispatch used by
    /// `llm-cli` — never pinned from Python.
    #[new]
    #[pyo3(signature = (model, tokenizer_path=None, explicit_dequantize=false, use_vram_embeddings=false, block_pool_size=1024))]
    fn new(
        py: Python<'_>,
        model: String,
        tokenizer_path: Option<String>,
        explicit_dequantize: bool,
        use_vram_embeddings: bool,
        block_pool_size: usize,
    ) -> PyResult<Self> {
        if !Path::new(&model).exists() {
            return Err(PyFileNotFoundError::new_err(format!(
                "model path not found: {model} (pass a GGUF file or a HF-style safetensors \
                 directory containing config.json)"
            )));
        }

        // A folder with a single GGUF file stands for that file.
        let model = llm_cli::models::resolve(&model).map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        let model_path = Path::new(&model);
        let resolved_tokenizer_path = resolve_tokenizer_path(model_path, tokenizer_path)?;

        if let Some(text) = llm_cli::missing_gpu_support() {
            PyErr::warn_bound(py, &py.get_type_bound::<PyRuntimeWarning>(), &text, 1)?;
        }

        // Loading can take minutes: other Python threads go on meanwhile.
        py.allow_threads(|| {
            let runtime = tokio::runtime::Runtime::new()
                .map_err(|e| PyRuntimeError::new_err(format!("failed to create async runtime: {e}")))?;
            let tokenizer = LlmTokenizer::from_file(&resolved_tokenizer_path).map_err(|e| {
                PyRuntimeError::new_err(format!("failed to load tokenizer from {resolved_tokenizer_path:?}: {e:#}"))
            })?;
            let (backend, meta) = llm_cli::load_candle_backend(model_path, explicit_dequantize, use_vram_embeddings, None)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:#}")))?;
            let model_name = model_path.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
            Ok(Self {
                eos_token_ids: llm_cli::resolve_eos_token_ids(backend.as_ref(), &tokenizer),
                backend_name: backend.name().to_string(),
                engine: Arc::new(ServingEngine::new(backend, block_pool_size)),
                tokenizer: Arc::new(tokenizer),
                runtime,
                next_seq_id: AtomicU64::new(1),
                model_name,
                meta,
                sampling: Sampling::of(model_path),
            })
        })
    }

    /// Generate completions for a batch of prompts, of any size. Blocking
    /// (releases the GIL while it runs), returns once every prompt has
    /// finished. Ctrl-C stops it.
    ///
    /// A prompt that fails, e.g. because it is too long, does not stop the
    /// others: its output has `error` set, and a `RuntimeWarning` says how many
    /// failed. If the engine itself stops, this raises `RuntimeError`.
    ///
    /// By default (`apply_chat_template=True`), each prompt is treated as a
    /// single user turn and rendered through the MODEL'S OWN chat template
    /// (`meta.chat_template`, Jinja-rendered, with the same architecture-aware
    /// fallback `llm-cli`'s HTTP server and chat TUI use) before tokenizing —
    /// so e.g. a Gemma checkpoint gets Gemma's turn format, not a one-size-
    /// fits-all hardcoded format. Pass `apply_chat_template=False` to send
    /// `prompts` as raw, already-formatted text instead.
    #[pyo3(signature = (prompts, sampling_params=None, apply_chat_template=true))]
    fn generate(
        &self,
        py: Python<'_>,
        prompts: Vec<String>,
        sampling_params: Option<SamplingParams>,
        apply_chat_template: bool,
    ) -> PyResult<Vec<RequestOutput>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let params = match sampling_params {
            Some(p) => p.resolve(self.sampling)?,
            None => SamplingParams::new(None, None, None, None, 256)?.resolve(self.sampling)?,
        };

        let mut requests = Vec::with_capacity(prompts.len());
        for prompt in &prompts {
            let prompt_tokens = if apply_chat_template {
                let messages = [ChatMessage { role: "user".to_string(), content: prompt.clone() }];
                render_prompt(&messages, &self.meta).and_then(|p| encode_prompt(&p, &self.tokenizer, &self.meta))
            } else {
                self.tokenizer.encode(prompt, true).map(|mut tokens| {
                    maybe_prepend_bos(&mut tokens, &self.meta);
                    tokens
                })
            }
            .map_err(|e| PyRuntimeError::new_err(format!("failed to tokenize prompt: {e:#}")))?;
            requests.push(InferRequest {
                seq_id: self.next_seq_id.fetch_add(1, Ordering::Relaxed),
                prompt_tokens,
                max_new_tokens: params.max_new_tokens,
                sample_params: params.clone(),
                media: Default::default(),
                adapters: Default::default(),
            });
        }

        // Release the GIL for the duration of generation so other Python
        // threads aren't blocked on this potentially-long call.
        let answers = py.allow_threads(|| self.runtime.block_on(run_batch(&self.engine, &self.eos_token_ids, requests)))?;

        let failed: Vec<&String> = answers.iter().filter_map(|a| a.error.as_ref()).collect();
        if let Some(first) = failed.first() {
            let text = format!("{} of {} prompts failed (see RequestOutput.error): {first}", failed.len(), prompts.len());
            PyErr::warn_bound(py, &py.get_type_bound::<PyRuntimeWarning>(), &text, 1)?;
        }

        prompts
            .into_iter()
            .zip(answers)
            .map(|(prompt, a)| {
                let text = self
                    .tokenizer
                    .decode(&a.token_ids, true)
                    .map_err(|e| PyRuntimeError::new_err(format!("failed to decode output tokens: {e:#}")))?;
                let prefill = a.first_token.as_secs_f64();
                let decode = a.total.saturating_sub(a.first_token).as_secs_f64();
                let per_sec = |n: usize, secs: f64| if secs > 0.0 { n as f64 / secs } else { 0.0 };
                Ok(RequestOutput {
                    prompt,
                    text,
                    prefill_tokens_per_sec: per_sec(a.prompt_len, prefill),
                    decode_tokens_per_sec: per_sec(a.token_ids.len().saturating_sub(1), decode),
                    token_ids: a.token_ids,
                    finish_reason: a.error.as_ref().map_or(a.finish_reason, |e| format!("error: {e}")),
                    error: a.error,
                })
            })
            .collect()
    }

    #[getter]
    fn model_name(&self) -> &str {
        &self.model_name
    }

    #[getter]
    fn backend_name(&self) -> &str {
        &self.backend_name
    }

    #[getter]
    fn arch(&self) -> &str {
        &self.meta.arch
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.meta.vocab_size
    }

    #[getter]
    fn has_vision_encoder(&self) -> bool {
        self.meta.has_vision_encoder
    }

    #[getter]
    fn has_audio_encoder(&self) -> bool {
        self.meta.has_audio_encoder
    }

    #[getter]
    fn has_chat_template(&self) -> bool {
        self.meta.chat_template.is_some()
    }

    fn __repr__(&self) -> String {
        format!(
            "LLM(model_name={:?}, arch={:?}, backend={:?})",
            self.model_name, self.meta.arch, self.backend_name
        )
    }
}

/// Requests of one `generate()` call that the engine has at a time: more than
/// it runs together, and fewer than its queue holds.
const IN_FLIGHT: usize = 512;

struct Answer {
    prompt_len: usize,
    token_ids: Vec<TokenId>,
    finish_reason: String,
    error: Option<String>,
    first_token: Duration,
    total: Duration,
}

/// Cancels a request that nobody waits for any more.
struct Running<'a> {
    engine: &'a ServingEngine,
    seq_id: SeqId,
    ended: bool,
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        if !self.ended {
            self.engine.cancel_request(self.seq_id);
        }
    }
}

/// Runs every request to its end, the answers in the order of the requests.
/// Stops all of them if the engine dies or a signal (Ctrl-C) raises.
async fn run_batch(engine: &ServingEngine, eos_token_ids: &[u32], requests: Vec<InferRequest>) -> PyResult<Vec<Answer>> {
    let mut answers: Vec<Option<Answer>> = requests.iter().map(|_| None).collect();
    let run = |(i, request)| async move { (i, run_one(engine, eos_token_ids, request).await) };
    let mut running = std::pin::pin!(futures_util::stream::iter(requests.into_iter().enumerate()).map(run).buffer_unordered(IN_FLIGHT));
    let mut signals = tokio::time::interval(Duration::from_millis(100));
    loop {
        tokio::select! {
            done = running.next() => match done {
                Some((i, answer)) => answers[i] = Some(answer?),
                None => break,
            },
            _ = signals.tick() => Python::with_gil(|py| py.check_signals())?,
        }
    }
    Ok(answers.into_iter().flatten().collect())
}

async fn run_one(engine: &ServingEngine, eos_token_ids: &[u32], request: InferRequest) -> PyResult<Answer> {
    let start = Instant::now();
    let mut running = Running { engine, seq_id: request.seq_id, ended: true };
    let mut answer = Answer {
        prompt_len: request.prompt_tokens.len(),
        token_ids: Vec::new(),
        finish_reason: "stop".to_string(),
        error: None,
        first_token: Duration::ZERO,
        total: Duration::ZERO,
    };
    let mut events = loop {
        match engine.add_request_stream(request.clone()) {
            Ok(events) => break events,
            // Its queue is full: other threads generate as well.
            Err(e) if e.is::<QueueFull>() => tokio::time::sleep(Duration::from_millis(10)).await,
            Err(e) => return Err(PyRuntimeError::new_err(format!("{e:#}"))),
        }
    };
    running.ended = false;
    loop {
        let Some(event) = events.recv().await else {
            running.ended = true;
            return Err(PyRuntimeError::new_err("the engine stopped before the answers were complete; create a new LLM"));
        };
        answer.total = start.elapsed();
        if event.error.is_some() {
            running.ended = true;
            answer.error = event.error;
            return Ok(answer);
        }
        if answer.token_ids.is_empty() {
            answer.first_token = answer.total;
        }
        answer.token_ids.push(event.token_id);
        running.ended = event.is_eos;
        if event.is_eos || eos_token_ids.contains(&event.token_id) {
            answer.finish_reason = event.finish_reason.unwrap_or(answer.finish_reason);
            return Ok(answer);
        }
    }
}

#[pymodule]
fn _llm_rs_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    tracing_subscriber::fmt::try_init().ok();
    m.add_class::<LLM>()?;
    m.add_class::<SamplingParams>()?;
    m.add_class::<RequestOutput>()?;
    Ok(())
}
