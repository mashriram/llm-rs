//! HTTP server: configuration, router, and the OpenAI-compatible handlers.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use axum::{
    routing::{get, post},
    response::sse::{Event, Sse},
    Json, Router, Extension,
};
use serde_json::json;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tower_http::limit::RequestBodyLimitLayer;
use tracing::{error, warn};

use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::{InferRequest, ModelMeta, SampleParams};
use llm_scheduler::engine::ServingEngine;
use crate::api::{ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatResponseMessage, DeltaMessage, ModelObject, ModelsResponse, Usage};
use crate::media::{expand_media_placeholders, extract_request_media};
use crate::prompt::{maybe_prepend_bos, render_prompt_with_tools};
use crate::tools::parse_tool_calls;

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
    /// Optional Bearer token required on `/v1/*` endpoints (`--api-key` / `LLM_API_KEY`).
    pub api_key: Option<String>,
    /// Per-request generation timeout in seconds (default: 300).
    pub request_timeout_secs: u64,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            api_key: None,
            request_timeout_secs: 300,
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

/// RAII guard that cancels an in-flight sequence when dropped unless explicitly
/// disarmed on normal completion — prevents KV-cache leaks on client disconnect
/// or request timeout for both streaming and non-streaming requests.
struct CancelGuard {
    engine: Arc<ServingEngine>,
    seq_id: u64,
    armed: bool,
}

impl CancelGuard {
    fn new(engine: Arc<ServingEngine>, seq_id: u64) -> Self {
        Self { engine, seq_id, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.engine.cancel_request(self.seq_id);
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
    let api_key = Arc::new(config.api_key);
    let timeout_secs = config.request_timeout_secs;

    let v1_routes = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(axum::middleware::from_fn(move |req: axum::extract::Request, next: axum::middleware::Next| {
            let expected = Arc::clone(&api_key);
            async move {
                if let Some(ref key) = *expected {
                    let authorized = req
                        .headers()
                        .get(axum::http::header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.strip_prefix("Bearer "))
                        .map(|tok| tok == key)
                        .unwrap_or(false);
                    if !authorized {
                        return axum::response::IntoResponse::into_response((
                            axum::http::StatusCode::UNAUTHORIZED,
                            Json(json!({ "error": { "message": "Invalid or missing Bearer API key", "type": "authentication_error" } })),
                        ));
                    }
                }
                next.run(req).await
            }
        }));

    Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/metrics", get(metrics))
        .merge(v1_routes)
        .layer(Extension(timeout_secs))
        .layer(Extension(state))
        // Caps request body size so a client can't exhaust server memory
        // with an oversized request. Must sit "outside" body extraction.
        .layer(RequestBodyLimitLayer::new(config.max_body_bytes))
}

pub async fn health(Extension(state): Extension<Arc<AppState>>) -> axum::response::Response {
    if state.engine.is_alive() {
        axum::response::IntoResponse::into_response((axum::http::StatusCode::OK, "OK"))
    } else {
        axum::response::IntoResponse::into_response((
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "engine thread not running",
        ))
    }
}

pub async fn ready(Extension(state): Extension<Arc<AppState>>) -> axum::response::Response {
    health(Extension(state)).await
}

/// Prometheus text exposition endpoint (`/metrics`).
pub async fn metrics(Extension(state): Extension<Arc<AppState>>) -> axum::response::Response {
    let m = state.engine.metrics();
    let body = format!(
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
         llm_errors_total {}\n",
        if m.alive { 1 } else { 0 },
        m.running_requests,
        m.waiting_requests,
        m.kv_blocks_used,
        m.kv_blocks_capacity,
        m.total_requests,
        m.total_tokens_generated,
        m.total_errors,
    );
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        body,
    ))
}

pub async fn models(
    Extension(state): Extension<Arc<AppState>>,
) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelObject {
            id: state.model_name.clone(),
            object: "model".to_string(),
            created: 1686935002,
            owned_by: "llm-rs".to_string(),
        }],
    })
}

fn bad_request_json(message: &str, error_type: &str) -> axum::response::Response {
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::BAD_REQUEST,
        Json(json!({ "error": { "message": message, "type": error_type } })),
    ))
}

fn service_unavailable_json(message: &str) -> axum::response::Response {
    axum::response::IntoResponse::into_response((
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({ "error": { "message": message, "type": "service_unavailable" } })),
    ))
}

pub async fn chat_completions(
    Extension(state): Extension<Arc<AppState>>,
    Extension(timeout_secs): Extension<u64>,
    Json(raw): Json<serde_json::Value>,
) -> axum::response::Response {
    // Media first (borrows the raw body), then the typed request.
    let media = match extract_request_media(&raw) {
        Ok(m) => m,
        Err(e) => return bad_request_json(&e.to_string(), "invalid_request_error"),
    };
    let req: ChatCompletionRequest = match serde_json::from_value(raw) {
        Ok(r) => r,
        Err(e) => {
            return axum::response::IntoResponse::into_response((
                axum::http::StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({ "error": { "message": format!("invalid request body: {e}"), "type": "invalid_request_error" } })),
            ))
        }
    };
    if !media.is_empty() {
        // Decode on a blocking thread: large images/audio must not stall the
        // async runtime, and a corrupt file must fail THIS request only.
        let m = media.clone();
        match tokio::task::spawn_blocking(move || llm_core::media::decode_check(&m)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return bad_request_json(&format!("{e:#}"), "invalid_request_error"),
            Err(e) => return bad_request_json(&format!("media decode task failed: {e}"), "invalid_request_error"),
        }
    }
    if let Some(requested) = req.max_tokens {
        if requested > state.max_tokens_limit {
            return bad_request_json(
                &format!(
                    "max_tokens ({}) exceeds this server's limit of {}",
                    requested, state.max_tokens_limit
                ),
                "invalid_request_error",
            );
        }
    }

    let seq_id = rand::random::<u64>();
    let has_tools = req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false)
        && req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let max_new_tokens = req.max_tokens.unwrap_or(128);
    let stop_seqs: Vec<String> = req
        .stop
        .as_ref()
        .map(|s| s.as_vec().into_iter().filter(|x| !x.is_empty()).collect())
        .unwrap_or_default();

    let prompt = render_prompt_with_tools(&req.messages, req.tools.as_deref(), &state.meta);
    let prompt = match expand_media_placeholders(
        &prompt, &state.tokenizer, &state.meta, media.images.len(), media.audio.len(),
    ) {
        Ok(p) => p,
        Err(e) => return bad_request_json(&e.to_string(), "invalid_request_error"),
    };
    let prompt_tokens = match state.tokenizer.encode(&prompt, true) {
        Ok(mut t) => {
            maybe_prepend_bos(&mut t, &state.meta);
            t
        }
        Err(e) => {
            error!("Failed to encode prompt: {:?}", e);
            return axum::response::IntoResponse::into_response(
                (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "Failed to encode prompt")
            );
        }
    };
    if let Err(e) = llm_core::media::check_placeholders(&prompt_tokens, &media, &state.meta) {
        return bad_request_json(&format!("{e:#}"), "invalid_request_error");
    }
    let prompt_token_count = prompt_tokens.len();
    if prompt_token_count == 0 {
        return bad_request_json("prompt encoded to zero tokens", "invalid_request_error");
    }
    if state.meta.max_seq_len > 0 && prompt_token_count + max_new_tokens > state.meta.max_seq_len {
        return bad_request_json(
            &format!(
                "prompt ({}) + max_tokens ({}) exceeds model context window ({})",
                prompt_token_count, max_new_tokens, state.meta.max_seq_len
            ),
            "invalid_request_error",
        );
    }

    let infer_req = InferRequest {
        seq_id,
        prompt_tokens,
        sample_params: SampleParams {
            temperature: req.temperature.unwrap_or(0.7),
            top_p: req.top_p.unwrap_or(0.9),
            top_k: 40,
            repetition_penalty: 1.1,
            max_new_tokens,
        },
        max_new_tokens,
        media,
    };

    // Dedicated O(1) per-sequence channel (immune to broadcast lag) + RAII cancel guard.
    let mut token_rx = match state.engine.add_request_stream(infer_req) {
        Ok(rx) => rx,
        Err(e) => {
            let msg = e.to_string();
            error!("Failed to enqueue request: {}", msg);
            return service_unavailable_json(&msg);
        }
    };
    let mut cancel_guard = CancelGuard::new(state.engine.clone(), seq_id);

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| std::time::Duration::from_secs(0))
        .as_secs();
    let model_name = state.model_name.clone();
    let tokenizer = state.tokenizer.clone();
    let timeout_dur = std::time::Duration::from_secs(timeout_secs.max(1));

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Event>(32);
        tokio::spawn(async move {
            let mut guard = cancel_guard;
            let mut is_first = true;
            let mut all_tokens: Vec<u32> = Vec::new();
            let mut prev_decoded = String::new();
            let deadline = tokio::time::Instant::now() + timeout_dur;

            loop {
                let recv = tokio::time::timeout_at(deadline, token_rx.recv()).await;
                match recv {
                    Ok(Some(event)) => {
                        if let Some(err_msg) = event.error {
                            let _ = tx.send(Event::default().data(
                                json!({ "error": { "message": err_msg, "type": "server_error" } }).to_string()
                            )).await;
                            guard.disarm();
                            break;
                        }
                        all_tokens.push(event.token_id);
                        // Incremental prefix-diff UTF-8 decode preserves multi-byte chars and BPE spaces.
                        let full_decoded = tokenizer.decode(&all_tokens, true).unwrap_or_default();
                        let mut delta_text = if full_decoded.starts_with(&prev_decoded) {
                            full_decoded[prev_decoded.len()..].to_string()
                        } else {
                            tokenizer.decode(&[event.token_id], true).unwrap_or_default()
                        };
                        prev_decoded = full_decoded.clone();

                        let hit_stop = stop_seqs.iter().any(|s| full_decoded.ends_with(s));
                        if hit_stop {
                            for s in &stop_seqs {
                                if let Some(stripped) = delta_text.strip_suffix(s) {
                                    delta_text = stripped.to_string();
                                    break;
                                }
                            }
                        }
                        let is_done = event.is_eos || hit_stop;

                        let (delta_content, delta_tools, finish_reason) = if is_done && has_tools {
                            let (_clean, parsed_calls) = parse_tool_calls(&full_decoded, seq_id);
                            if !parsed_calls.is_empty() {
                                (None, Some(parsed_calls), Some("tool_calls".to_string()))
                            } else {
                                (
                                    if delta_text.is_empty() { None } else { Some(delta_text) },
                                    None,
                                    event.finish_reason.or_else(|| Some("stop".to_string())),
                                )
                            }
                        } else {
                            let fr = if is_done {
                                if hit_stop {
                                    Some("stop".to_string())
                                } else {
                                    event.finish_reason.or_else(|| {
                                        if all_tokens.len() >= max_new_tokens { Some("length".to_string()) } else { Some("stop".to_string()) }
                                    })
                                }
                            } else {
                                None
                            };
                            (
                                if delta_text.is_empty() && !is_first { None } else { Some(delta_text) },
                                None,
                                fr,
                            )
                        };

                        let chunk = ChatCompletionChunk {
                            id: format!("chatcmpl-{}", seq_id),
                            object: "chat.completion.chunk".to_string(),
                            created,
                            model: model_name.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: DeltaMessage {
                                    role: if is_first { Some("assistant".to_string()) } else { None },
                                    content: delta_content,
                                    tool_calls: delta_tools,
                                },
                                finish_reason,
                            }],
                        };
                        is_first = false;
                        if let Ok(json_str) = serde_json::to_string(&chunk) {
                            if tx.send(Event::default().data(json_str)).await.is_err() {
                                // Client disconnected — `guard` drops and cancels seq_id!
                                break;
                            }
                        }
                        if is_done {
                            if hit_stop && !event.is_eos {
                                // Stop sequence hit before engine EOS: cancel remaining work.
                                drop(guard);
                            } else {
                                guard.disarm();
                            }
                            let _ = tx.send(Event::default().data("[DONE]")).await;
                            break;
                        }
                    }
                    Ok(None) => {
                        guard.disarm();
                        break;
                    }
                    Err(_) => {
                        warn!("stream for seq_id {} timed out after {}s", seq_id, timeout_secs);
                        let _ = tx.send(Event::default().data(
                            json!({ "error": { "message": "request timed out", "type": "timeout_error" } }).to_string()
                        )).await;
                        break; // guard drops and cancels seq_id
                    }
                }
            }
        });

        let stream = ReceiverStream::new(rx).map(|ev| Ok::<Event, std::convert::Infallible>(ev));
        axum::response::IntoResponse::into_response(Sse::new(stream))
    } else {
        let mut full_tokens = Vec::new();
        let mut terminal_reason: Option<String> = None;
        let deadline = tokio::time::Instant::now() + timeout_dur;

        loop {
            match tokio::time::timeout_at(deadline, token_rx.recv()).await {
                Ok(Some(event)) => {
                    if let Some(err_msg) = event.error {
                        cancel_guard.disarm();
                        // Device memory exhaustion is transient: 503 so clients
                        // and load balancers back off and retry.
                        let status = if err_msg.contains("OUT_OF_MEMORY") {
                            axum::http::StatusCode::SERVICE_UNAVAILABLE
                        } else {
                            axum::http::StatusCode::INTERNAL_SERVER_ERROR
                        };
                        return axum::response::IntoResponse::into_response((
                            status,
                            Json(json!({ "error": { "message": err_msg, "type": "server_error" } })),
                        ));
                    }
                    full_tokens.push(event.token_id);
                    if !stop_seqs.is_empty() {
                        let cur = tokenizer.decode(&full_tokens, true).unwrap_or_default();
                        if stop_seqs.iter().any(|s| cur.contains(s)) {
                            terminal_reason = Some("stop".to_string());
                            break; // cancel_guard drops and frees remaining engine work
                        }
                    }
                    if event.is_eos {
                        terminal_reason = event.finish_reason;
                        cancel_guard.disarm();
                        break;
                    }
                }
                Ok(None) => {
                    cancel_guard.disarm();
                    break;
                }
                Err(_) => {
                    return axum::response::IntoResponse::into_response((
                        axum::http::StatusCode::GATEWAY_TIMEOUT,
                        Json(json!({ "error": { "message": "request timed out", "type": "timeout_error" } })),
                    ));
                }
            }
        }

        let mut full_text = tokenizer.decode(&full_tokens, true).unwrap_or_default();
        for s in &stop_seqs {
            if let Some(pos) = full_text.find(s) {
                full_text.truncate(pos);
            }
        }
        let (clean_text, parsed_calls) = if has_tools {
            parse_tool_calls(&full_text, seq_id)
        } else {
            (full_text, Vec::new())
        };

        let (message, finish_reason) = if !parsed_calls.is_empty() {
            (
                ChatResponseMessage {
                    role: "assistant".to_string(),
                    content: if clean_text.trim().is_empty() { None } else { Some(clean_text) },
                    tool_calls: Some(parsed_calls),
                },
                "tool_calls".to_string(),
            )
        } else {
            let reason = terminal_reason.unwrap_or_else(|| {
                if full_tokens.len() >= max_new_tokens {
                    "length".to_string()
                } else {
                    "stop".to_string()
                }
            });
            (
                ChatResponseMessage {
                    role: "assistant".to_string(),
                    content: Some(clean_text),
                    tool_calls: None,
                },
                reason,
            )
        };

        let completion_tokens = full_tokens.len();
        let response = ChatCompletionResponse {
            id: format!("chatcmpl-{}", seq_id),
            object: "chat.completion".to_string(),
            created,
            model: state.model_name.clone(),
            choices: vec![ChatChoice {
                index: 0,
                message,
                finish_reason,
            }],
            usage: Usage {
                prompt_tokens: prompt_token_count,
                completion_tokens,
                total_tokens: prompt_token_count + completion_tokens,
            },
        };

        axum::response::IntoResponse::into_response(Json(response))
    }
}

// ---------------------------------------------------------------------------
// Shared chat-template rendering (used by both the HTTP server above and the
// `chat` TUI binary) — see CLAUDE.md's "one canonical X" rule and audit
// finding #7/#9/#10: this used to be duplicated (and out of sync) between
// this file (hardcoded ChatML) and bin/chat.rs (real per-arch rendering).
// ---------------------------------------------------------------------------
