//! HTTP server: configuration, router, and the health/metrics/models
//! handlers (chat completions live in `chat.rs`).

use std::sync::Arc;
use axum::{
    routing::{get, post},
    Json, Router, Extension,
};
use serde::Deserialize;
use serde_json::json;
use tower_http::limit::RequestBodyLimitLayer;

use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::ModelMeta;
use llm_scheduler::engine::ServingEngine;
use crate::api::{Capabilities, ModelObject, ModelsResponse};

/// Default ceiling on a client-requested `max_tokens` when the operator
/// doesn't override it with `--max-tokens-limit`. Chosen to bound how long a
/// single request can tie up engine resources.
pub const DEFAULT_MAX_TOKENS_LIMIT: usize = 4096;

/// Default cap on request body size (bytes) to stop a client from sending an
/// enormous body to exhaust server memory. `tower_http::limit::RequestBodyLimitLayer`
/// enforces this before the body is buffered/parsed.
pub const DEFAULT_MAX_BODY_BYTES: usize = 8 * 1024 * 1024; // 8 MiB

/// Optional security & operational configuration for the HTTP server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub max_body_bytes: usize,
    /// Optional key required on `/v1/*`, `/metrics` and the dashboard
    /// (`--api-key` / `LLM_API_KEY`).
    pub api_key: Option<String>,
    /// Per-request generation timeout in seconds (default: 300).
    pub request_timeout_secs: u64,
    /// Directory adapters may be loaded from at run time
    /// (`/v1/load_lora_adapter`); none disables run-time loading.
    pub lora_dir: Vec<std::path::PathBuf>,
    /// For what a request leaves out.
    pub sampling: crate::models::Sampling,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            api_key: None,
            request_timeout_secs: 300,
            lora_dir: Vec::new(),
            sampling: Default::default(),
        }
    }
}

pub struct AppState {
    pub engine: Arc<ServingEngine>,
    pub model_name: String,
    pub tokenizer: Arc<LlmTokenizer>,
    /// The served model's own metadata (architecture, chat template, etc.),
    /// so requests can be formatted with the MODEL'S chat template instead
    /// of a one-size-fits-all hardcoded format.
    pub meta: Arc<ModelMeta>,
    /// Upper bound on a client-requested `max_tokens`; requests above this
    /// are rejected with 400 Bad Request rather than silently clamped.
    pub max_tokens_limit: usize,
}

impl AppState {
    /// Tokens one conversation can hold: what the model was made for, or less
    /// if the KV pool is smaller.
    pub fn context_tokens(&self) -> usize {
        match self.meta.max_seq_len {
            0 => self.engine.pool_tokens(),
            n => n.min(self.engine.pool_tokens()),
        }
    }
}

/// Build the router with the default request body size cap
/// ([`DEFAULT_MAX_BODY_BYTES`]). Use [`create_router_with_config`] to
/// configure `--max-body-bytes`, `--api-key`, or `--request-timeout-secs`.
pub fn create_router(state: Arc<AppState>) -> Router {
    create_router_with_config(state, ServerConfig::default())
}

pub fn create_router_with_body_limit(state: Arc<AppState>, max_body_bytes: usize) -> Router {
    create_router_with_config(state, ServerConfig { max_body_bytes, ..ServerConfig::default() })
}

pub fn create_router_with_config(state: Arc<AppState>, config: ServerConfig) -> Router {
    if let Err(e) = state.engine.reserve_name(&state.model_name) {
        tracing::error!("{e:#}; requests for it get the adapter");
    }
    let api_key = Arc::new(config.api_key);
    let timeout_secs = config.request_timeout_secs;
    // Holding a weak reference, the sampler ends with the router's state.
    let watched = Arc::downgrade(&state);
    let history = crate::dashboard::sample(move || watched.upgrade().map(|s| metrics_text(&s)));
    let lora_dir = LoraDir(Arc::from(config.lora_dir));

    let keyed = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(crate::chat::chat_completions))
        .route("/v1/load_lora_adapter", post(load_lora_adapter))
        .route("/v1/unload_lora_adapter", post(unload_lora_adapter))
        .route("/v1/adapters/blends", get(blends).post(define_blend))
        .route("/v1/adapters/blends/{name}", axum::routing::delete(remove_blend))
        .route("/metrics", get(metrics))
        .route("/dashboard", get(crate::dashboard::page))
        .route("/dashboard/frame", get(crate::dashboard::frame))
        .layer(axum::middleware::from_fn(move |req: axum::extract::Request, next: axum::middleware::Next| {
            let key = Arc::clone(&api_key);
            async move {
                if key.as_deref().is_none_or(|key| has_key(req.headers(), key)) {
                    return next.run(req).await;
                }
                // Browsers cannot send a bearer token: they are asked for a
                // password, which is the key, where a person looks.
                let ask = if req.uri().path().starts_with("/dashboard") { "Basic realm=\"llm-rs: the password is the API key\"" } else { "Bearer" };
                axum::response::IntoResponse::into_response((
                    axum::http::StatusCode::UNAUTHORIZED,
                    [(axum::http::header::WWW_AUTHENTICATE, ask)],
                    Json(json!({ "error": { "message": "Invalid or missing Bearer API key", "type": "authentication_error" } })),
                ))
            }
        }));

    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .merge(keyed)
        .layer(Extension(history))
        .layer(Extension(timeout_secs))
        .layer(Extension(lora_dir))
        .layer(Extension(config.sampling))
        .layer(Extension(state))
        // Caps request body size so a client can't exhaust server memory
        // with an oversized request. Must sit "outside" body extraction.
        .layer(RequestBodyLimitLayer::new(config.max_body_bytes))
        // Axum's own limit of 2 MB would otherwise come first.
        .layer(axum::extract::DefaultBodyLimit::disable())
}

/// Equality in a time that does not tell how much of a guess is right.
pub(crate) fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && std::hint::black_box(a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y))) == 0
}

/// Whether the request carries `key`, as a bearer token or as the password of
/// basic authentication.
fn has_key(headers: &axum::http::HeaderMap, key: &str) -> bool {
    use base64::Engine as _;
    let Some((scheme, sent)) = headers.get(axum::http::header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.split_once(' ')) else {
        return false;
    };
    if scheme.eq_ignore_ascii_case("bearer") {
        return same(sent.as_bytes(), key.as_bytes());
    }
    scheme.eq_ignore_ascii_case("basic")
        && base64::engine::general_purpose::STANDARD.decode(sent).is_ok_and(|pair| {
            pair.iter().position(|&b| b == b':').is_some_and(|at| same(&pair[at + 1..], key.as_bytes()))
        })
}

pub async fn health(Extension(state): Extension<Arc<AppState>>) -> axum::response::Response {
    if state.engine.is_alive() {
        axum::response::IntoResponse::into_response((axum::http::StatusCode::OK, "OK"))
    } else {
        axum::response::IntoResponse::into_response((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            state.engine.failure().map_or_else(|| "engine thread not running".to_string(), str::to_string),
        ))
    }
}

pub async fn ready(Extension(state): Extension<Arc<AppState>>) -> axum::response::Response {
    health(Extension(state)).await
}

/// Prometheus text exposition endpoint (`/metrics`).
pub async fn metrics(Extension(state): Extension<Arc<AppState>>) -> axum::response::Response {
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        metrics_text(&state),
    ))
}

/// Memory of this process that no file backs, where the system reports it.
fn private_memory_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb = status.lines().find_map(|l| l.strip_prefix("RssAnon:"))?;
    Some(kb.trim().trim_end_matches("kB").trim().parse::<u64>().ok()? * 1024)
}

fn metrics_text(state: &AppState) -> String {
    use std::fmt::Write;
    static STARTED: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let up = STARTED.get_or_init(std::time::Instant::now).elapsed().as_secs_f64();
    let m = state.engine.metrics();
    let mut body = format!(
        "# HELP llm_engine_alive 1 if the inference engine thread is alive\n\
         # TYPE llm_engine_alive gauge\n\
         llm_engine_alive {}\n\
         # HELP llm_requests_running Number of currently running sequences\n\
         # TYPE llm_requests_running gauge\n\
         llm_requests_running {}\n\
         # HELP llm_requests_waiting Number of waiting sequences in queue\n\
         # TYPE llm_requests_waiting gauge\n\
         llm_requests_waiting {}\n\
         # HELP llm_kv_blocks_used Used KV cache blocks\n\
         # TYPE llm_kv_blocks_used gauge\n\
         llm_kv_blocks_used {}\n\
         # HELP llm_kv_blocks_capacity Total KV cache block capacity\n\
         # TYPE llm_kv_blocks_capacity gauge\n\
         llm_kv_blocks_capacity {}\n\
         # HELP llm_requests_total Cumulative inference requests received\n\
         # TYPE llm_requests_total counter\n\
         llm_requests_total {}\n\
         # HELP llm_tokens_generated_total Cumulative tokens generated\n\
         # TYPE llm_tokens_generated_total counter\n\
         llm_tokens_generated_total {}\n\
         # HELP llm_errors_total Cumulative inference errors\n\
         # TYPE llm_errors_total counter\n\
         llm_errors_total {}\n\
         # HELP llm_prompt_tokens_total Cumulative prompt tokens admitted\n\
         # TYPE llm_prompt_tokens_total counter\n\
         llm_prompt_tokens_total {}\n\
         # HELP llm_prompt_tokens_cached_total Prompt tokens served from the prefix cache\n\
         # TYPE llm_prompt_tokens_cached_total counter\n\
         llm_prompt_tokens_cached_total {}\n\
         # HELP llm_requests_paused Started requests that wait for KV blocks others use\n\
         # TYPE llm_requests_paused gauge\n\
         llm_requests_paused {}\n\
         # HELP llm_request_pauses_total Times a request was paused for want of KV blocks\n\
         # TYPE llm_request_pauses_total counter\n\
         llm_request_pauses_total {}\n\
         # HELP llm_guessed_tokens_total Tokens guessed ahead and checked by the model\n\
         # TYPE llm_guessed_tokens_total counter\n\
         llm_guessed_tokens_total {}\n\
         # HELP llm_guessed_tokens_right_total Guessed tokens that the model said\n\
         # TYPE llm_guessed_tokens_right_total counter\n\
         llm_guessed_tokens_right_total {}\n\
         # HELP llm_steps_total Steps by where their guesses came from\n\
         # TYPE llm_steps_total counter\n\
         llm_steps_total{{guesses=\"none\"}} {}\n\
         llm_steps_total{{guesses=\"repeats\"}} {}\n\
         llm_steps_total{{guesses=\"draft\"}} {}\n\
         # HELP llm_prefix_cache_blocks KV blocks held by the prefix cache (reclaimable)\n\
         # TYPE llm_prefix_cache_blocks gauge\n\
         llm_prefix_cache_blocks {}\n",
        if m.alive { 1 } else { 0 },
        m.running_requests,
        m.waiting_requests,
        m.kv_blocks_used,
        m.kv_blocks_capacity,
        m.total_requests,
        m.total_tokens_generated,
        m.total_errors,
        m.prompt_tokens_total,
        m.prompt_tokens_cached,
        m.paused_requests,
        m.total_pauses,
        m.guessed,
        m.guessed_right,
        m.steps_by_source[0],
        m.steps_by_source[1],
        m.steps_by_source[2],
        m.prefix_cache_blocks,
    );
    let mut one = |name: &str, kind: &str, help: &str, value: String| {
        // Writing to a string cannot fail.
        let _ = writeln!(body, "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{value}");
    };
    let model = state.model_name.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', " ");
    one("llm_info", "gauge", "The served model", format!("{{model=\"{model}\"}} 1"));
    one("llm_uptime_seconds", "gauge", "Seconds since the server started", format!(" {up:.0}"));
    if let Some((used, reserved)) = m.device_memory {
        one("llm_device_memory_used_bytes", "gauge", "Accelerator memory in live tensors", format!(" {used}"));
        one("llm_device_memory_reserved_bytes", "gauge", "Accelerator memory taken from the device", format!(" {reserved}"));
    }
    if let Some(bytes) = private_memory_bytes() {
        one("llm_process_private_memory_bytes", "gauge", "Process memory that no file backs", format!(" {bytes}"));
    }
    let name = "llm_time_to_first_token_seconds";
    let _ = writeln!(body, "# HELP {name} Seconds from a request's arrival at the engine to its first token\n# TYPE {name} histogram");
    let bounds = llm_scheduler::engine::FIRST_TOKEN_BOUNDS.iter().map(f64::to_string).chain(["+Inf".to_string()]);
    for (bound, count) in bounds.zip(m.first_token_counts) {
        let _ = writeln!(body, "{name}_bucket{{le=\"{bound}\"}} {count}");
    }
    let total = m.first_token_counts[m.first_token_counts.len() - 1];
    let _ = writeln!(body, "{name}_sum {}\n{name}_count {total}", m.first_token_seconds_sum);
    body
}

pub async fn models(
    Extension(state): Extension<Arc<AppState>>,
    Extension(sampling): Extension<crate::models::Sampling>,
) -> Json<ModelsResponse> {
    let template = state.meta.chat_template.as_deref().unwrap_or("");
    let capabilities = Capabilities {
        tools: template.contains("tools"),
        thinking: template.contains("enable_thinking"),
        // What `llm_core::media::inspect` accepts, not what a config mentions.
        images: state.meta.image_sizing.is_some(),
        audio: state.meta.audio_token_count.is_some(),
    };
    let mut data = vec![ModelObject {
        sampling,
        id: state.model_name.clone(),
        object: "model".to_string(),
        created: 1686935002,
        owned_by: "llm-rs".to_string(),
        parent: None,
        adapters: None,
        capabilities,
        max_model_len: state.context_tokens(),
    }];
    let blends = state.engine.blends().into_iter().map(|(name, parts)| (name, Some(parts.into_iter().collect())));
    data.extend(state.engine.adapter_names().into_iter().map(|name| (name, None)).chain(blends).map(|(id, adapters)| ModelObject {
        adapters,
        sampling,
        id,
        object: "model".to_string(),
        created: 1686935002,
        owned_by: "llm-rs".to_string(),
        parent: Some(state.model_name.clone()),
        capabilities,
        max_model_len: state.context_tokens(),
    }));
    Json(ModelsResponse { object: "list".to_string(), data })
}

pub(crate) fn bad_request_json(message: &str, error_type: &str) -> axum::response::Response {
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::BAD_REQUEST,
        Json(json!({ "error": { "message": message, "type": error_type } })),
    ))
}

pub(crate) fn service_unavailable_json(message: &str) -> axum::response::Response {
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "error": { "message": message, "type": "service_unavailable" } })),
    ))
}

/// Run-time adapter directory (`--lora-dir`), shared with the handlers.
#[derive(Clone)]
pub struct LoraDir(pub Arc<[std::path::PathBuf]>);

#[derive(Debug, Deserialize)]
pub struct LoadLoraRequest {
    pub lora_name: String,
    pub lora_path: String,
}

#[derive(Debug, Deserialize)]
pub struct UnloadLoraRequest {
    pub lora_name: String,
}

/// Resolves a client-supplied adapter path inside `dir`; anything that
/// leaves it (absolute paths elsewhere, `..`, symlinks out) is refused.
pub fn resolve_lora_path(dir: &std::path::Path, requested: &str) -> Result<std::path::PathBuf, String> {
    let root = dir.canonicalize().map_err(|e| format!("--lora-dir {} is not accessible: {e}", dir.display()))?;
    let candidate = root.join(requested);
    let real = candidate
        .canonicalize()
        .map_err(|_| format!("adapter path {requested:?} does not exist under the adapter directory"))?;
    if !real.starts_with(&root) {
        return Err(format!("adapter path {requested:?} is outside the adapter directory"));
    }
    Ok(real)
}

/// vLLM-compatible `POST /v1/load_lora_adapter`.
pub async fn load_lora_adapter(
    Extension(state): Extension<Arc<AppState>>,
    Extension(dir): Extension<LoraDir>,
    Json(req): Json<LoadLoraRequest>,
) -> axum::response::Response {
    if dir.0.is_empty() {
        return bad_request_json(
            "run-time adapter loading is disabled; start the server with --lora-dir DIR",
            "invalid_request_error",
        );
    }
    let mut tried = dir.0.iter().map(|d| resolve_lora_path(d, &req.lora_path)).collect::<Vec<_>>();
    let at = tried.iter().position(Result::is_ok).unwrap_or(0);
    let path = match tried.swap_remove(at) {
        Ok(p) => p,
        Err(e) => return bad_request_json(&e, "invalid_request_error"),
    };
    let engine = Arc::clone(&state.engine);
    let name = req.lora_name.clone();
    match tokio::task::spawn_blocking(move || engine.load_named_adapter(&name, path)).await {
        Ok(Ok(id)) => axum::response::IntoResponse::into_response((
            axum::http::StatusCode::OK,
            Json(json!({ "status": "ok", "lora_name": req.lora_name, "id": id })),
        )),
        Ok(Err(e)) => bad_request_json(&format!("{e:#}"), "invalid_request_error"),
        Err(e) => bad_request_json(&format!("adapter load task failed: {e}"), "server_error"),
    }
}

#[derive(Debug, Deserialize)]
pub struct BlendRequest {
    pub name: String,
    pub parts: std::collections::BTreeMap<String, f32>,
}

async fn blends(Extension(state): Extension<Arc<AppState>>) -> Json<serde_json::Value> {
    let parts = |parts: Vec<(String, f32)>| parts.into_iter().collect::<std::collections::BTreeMap<_, _>>();
    let all: Vec<_> = state.engine.blends().into_iter().map(|(name, p)| json!({ "name": name, "parts": parts(p) })).collect();
    Json(json!({ "blends": all }))
}

async fn define_blend(Extension(state): Extension<Arc<AppState>>, Json(req): Json<BlendRequest>) -> axum::response::Response {
    let engine = Arc::clone(&state.engine);
    let made = tokio::task::spawn_blocking(move || {
        let parts: Vec<_> = req.parts.into_iter().collect();
        engine.define_blend(&req.name, &parts).map(|()| req.name)
    });
    match made.await {
        Ok(Ok(name)) => axum::response::IntoResponse::into_response(Json(json!({ "status": "ok", "name": name }))),
        Ok(Err(e)) => bad_request_json(&format!("{e:#}"), "invalid_request_error"),
        Err(e) => bad_request_json(&format!("blend task failed: {e}"), "server_error"),
    }
}

async fn remove_blend(Extension(state): Extension<Arc<AppState>>, axum::extract::Path(name): axum::extract::Path<String>) -> axum::response::Response {
    match state.engine.remove_blend(&name) {
        Ok(()) => axum::response::IntoResponse::into_response(Json(json!({ "status": "ok", "name": name }))),
        Err(e) => bad_request_json(&format!("{e:#}"), "invalid_request_error"),
    }
}

/// vLLM-compatible `POST /v1/unload_lora_adapter`.
pub async fn unload_lora_adapter(
    Extension(state): Extension<Arc<AppState>>,
    Json(req): Json<UnloadLoraRequest>,
) -> axum::response::Response {
    let engine = Arc::clone(&state.engine);
    let name = req.lora_name.clone();
    match tokio::task::spawn_blocking(move || engine.unload_named_adapter(&name)).await {
        Ok(Ok(())) => axum::response::IntoResponse::into_response((
            axum::http::StatusCode::OK,
            Json(json!({ "status": "ok", "lora_name": req.lora_name })),
        )),
        Ok(Err(e)) => bad_request_json(&format!("{e:#}"), "invalid_request_error"),
        Err(e) => bad_request_json(&format!("adapter unload task failed: {e}"), "server_error"),
    }
}

#[cfg(test)]
mod lora_path_tests {
    use super::resolve_lora_path;

    #[test]
    fn adapter_paths_stay_inside_the_adapter_directory() -> Result<(), String> {
        let base = std::env::temp_dir().join(format!("llm_lora_dir_{}", std::process::id()));
        let inside = base.join("adapters").join("a1");
        std::fs::create_dir_all(&inside).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(base.join("secret")).map_err(|e| e.to_string())?;
        let dir = base.join("adapters");
        assert!(resolve_lora_path(&dir, "a1")?.ends_with("a1"));
        assert!(resolve_lora_path(&dir, "../secret").is_err());
        assert!(resolve_lora_path(&dir, "/etc").is_err());
        assert!(resolve_lora_path(&dir, "missing").is_err());
        #[cfg(unix)]
        {
            let link = dir.join("escape");
            let _ = std::os::unix::fs::symlink(base.join("secret"), &link);
            assert!(resolve_lora_path(&dir, "escape").is_err());
        }
        let _ = std::fs::remove_dir_all(&base);
        Ok(())
    }
}
