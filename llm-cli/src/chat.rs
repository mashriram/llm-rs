//! `POST /v1/chat/completions`: admit a request (validate, render, tokenize,
//! enqueue), then answer it as an SSE stream or as one JSON completion.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::{http::StatusCode, Extension, Json};
use serde_json::json;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tracing::{error, warn};

use llm_core::types::{InferRequest, SampleParams};
use llm_scheduler::engine::{ServingEngine, TokenEvent};

use crate::api::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse,
    ChatResponseMessage, DeltaMessage, Usage,
};
use crate::media::{expand_media_placeholders, extract_request_media};
use crate::prompt::{maybe_prepend_bos, render_prompt_with_tools};
use crate::server::{bad_request_json, service_unavailable_json, AppState};
use crate::tools::parse_tool_calls;

const ENGINE_STOPPED: &str = "inference engine stopped before completing the request";

pub async fn chat_completions(
    Extension(state): Extension<Arc<AppState>>,
    Extension(timeout_secs): Extension<u64>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let admitted = match admit(&state, raw).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    if admitted.stream {
        stream_response(&state, admitted, timeout_secs)
    } else {
        complete_response(&state, admitted, timeout_secs).await
    }
}

/// A validated request that is now running in the engine.
struct Admitted {
    seq_id: u64,
    stream: bool,
    has_tools: bool,
    max_new_tokens: usize,
    stop_seqs: Vec<String>,
    prompt_token_count: usize,
    created: u64,
    /// Model name to report: the base model or the selected adapter.
    model: String,
    token_rx: UnboundedReceiver<TokenEvent>,
    /// Cancels the sequence if the response ends early (disconnect, timeout, stop string).
    guard: CancelGuard,
}

/// Validates the body, builds the prompt and enqueues it. Every rejection is
/// returned as the HTTP response to send.
async fn admit(state: &AppState, raw: serde_json::Value) -> Result<Admitted, Response> {
    // Media first (borrows the raw body), then the typed request.
    let media = extract_request_media(&raw).map_err(|e| bad_request_json(&e.to_string(), "invalid_request_error"))?;
    let req: ChatCompletionRequest = serde_json::from_value(raw).map_err(|e| {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({ "error": { "message": format!("invalid request body: {e}"), "type": "invalid_request_error" } })),
        )
            .into_response()
    })?;
    let mut media_tokens = llm_core::media::MediaTokens::default();
    if !media.is_empty() {
        // Decode on a blocking thread: large images/audio must not stall the
        // async runtime, and a corrupt file must fail THIS request only.
        let (m, meta) = (media.clone(), state.meta.clone());
        match tokio::task::spawn_blocking(move || llm_core::media::inspect(&m, &meta)).await {
            Ok(Ok(t)) => media_tokens = t,
            Ok(Err(e)) => return Err(bad_request_json(&format!("{e:#}"), "invalid_request_error")),
            Err(e) => return Err(bad_request_json(&format!("media decode task failed: {e}"), "invalid_request_error")),
        }
    }
    if req.repetition_penalty.is_some_and(|p| !p.is_finite() || p <= 0.0) {
        return Err(bad_request_json("repetition_penalty must be a positive number", "invalid_request_error"));
    }
    if let Some(requested) = req.max_tokens {
        if requested == 0 {
            return Err(bad_request_json("max_tokens must be at least 1", "invalid_request_error"));
        }
        if requested > state.max_tokens_limit {
            return Err(bad_request_json(
                &format!("max_tokens ({}) exceeds this server's limit of {}", requested, state.max_tokens_limit),
                "invalid_request_error",
            ));
        }
    }

    if req.messages.is_empty() {
        return Err(bad_request_json("messages must hold at least one message", "invalid_request_error"));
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
    let prompt = expand_media_placeholders(&prompt, &state.tokenizer, &media_tokens)
        .map_err(|e| bad_request_json(&e.to_string(), "invalid_request_error"))?;
    let prompt_tokens = match state.tokenizer.encode(&prompt, true) {
        Ok(mut t) => {
            maybe_prepend_bos(&mut t, &state.meta);
            t
        }
        Err(e) => {
            error!("Failed to encode prompt: {:?}", e);
            return Err((StatusCode::INTERNAL_SERVER_ERROR, "Failed to encode prompt").into_response());
        }
    };
    if let Err(e) = llm_core::media::check_placeholders(&prompt_tokens, &media_tokens) {
        return Err(bad_request_json(&format!("{e:#}"), "invalid_request_error"));
    }
    let prompt_token_count = prompt_tokens.len();
    if prompt_token_count == 0 {
        return Err(bad_request_json("prompt encoded to zero tokens", "invalid_request_error"));
    }
    if state.meta.max_seq_len > 0 && prompt_token_count + max_new_tokens > state.meta.max_seq_len {
        return Err(bad_request_json(
            &format!(
                "prompt ({}) + max_tokens ({}) exceeds model context window ({})",
                prompt_token_count, max_new_tokens, state.meta.max_seq_len
            ),
            "invalid_request_error",
        ));
    }

    // `model` naming a loaded adapter selects it. Without adapters any name
    // means the one served model (clients commonly send arbitrary names);
    // once adapters are served, an unknown name (e.g. an unloaded adapter)
    // is refused instead of silently answered by the base model.
    let adapter = state.engine.adapter_id(&req.model);
    if adapter.is_none() && state.engine.adapter_serving() && !req.model.is_empty() && req.model != state.model_name {
        return Err((
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({"error": {
                "message": format!("model {:?} is neither the served model {:?} nor a loaded adapter", req.model, state.model_name),
                "type": "invalid_request_error",
                "code": "model_not_found",
            }})),
        )
            .into_response());
    }
    let model = if adapter.is_some() { req.model.clone() } else { state.model_name.clone() };

    let infer_req = InferRequest {
        seq_id,
        prompt_tokens,
        sample_params: SampleParams {
            temperature: req.temperature.unwrap_or(0.7),
            top_p: req.top_p.unwrap_or(0.9),
            top_k: req.top_k.unwrap_or(40),
            repetition_penalty: req.repetition_penalty.unwrap_or(1.1),
            max_new_tokens,
            ignore_eos: req.ignore_eos,
        },
        max_new_tokens,
        media,
        adapter,
    };

    // Dedicated O(1) per-sequence channel (immune to broadcast lag) + RAII cancel guard.
    let token_rx = state.engine.add_request_stream(infer_req).map_err(|e| {
        let msg = e.to_string();
        error!("Failed to enqueue request: {}", msg);
        service_unavailable_json(&msg)
    })?;
    let guard = CancelGuard::new(state.engine.clone(), seq_id);
    let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_else(|_| Duration::from_secs(0)).as_secs();

    Ok(Admitted {
        seq_id,
        stream: req.stream,
        has_tools,
        max_new_tokens,
        stop_seqs,
        prompt_token_count,
        created,
        model,
        token_rx,
        guard,
    })
}

/// Server-sent events: one chunk per token, then `[DONE]`.
fn stream_response(state: &AppState, adm: Admitted, timeout_secs: u64) -> Response {
    let Admitted { seq_id, has_tools, max_new_tokens, stop_seqs, created, mut token_rx, guard, model, .. } = adm;
    let model_name = model;
    let tokenizer = state.tokenizer.clone();
    let timeout_dur = Duration::from_secs(timeout_secs.max(1));
    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(32);
    tokio::spawn(async move {
        let mut guard = guard;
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
                        let fr = if !is_done {
                            None
                        } else if hit_stop {
                            Some("stop".to_string())
                        } else {
                            event.finish_reason.or_else(|| {
                                if all_tokens.len() >= max_new_tokens { Some("length".to_string()) } else { Some("stop".to_string()) }
                            })
                        };
                        (if delta_text.is_empty() && !is_first { None } else { Some(delta_text) }, None, fr)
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
                    // The engine removes a sender only after a terminal event,
                    // so a close without one means the engine itself stopped.
                    guard.disarm();
                    let _ = tx.send(Event::default().data(
                        json!({ "error": { "message": ENGINE_STOPPED, "type": "server_error" } }).to_string()
                    )).await;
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
    Sse::new(stream).into_response()
}

/// Waits for the whole generation and answers with one `chat.completion`.
async fn complete_response(state: &AppState, adm: Admitted, timeout_secs: u64) -> Response {
    let Admitted { seq_id, has_tools, max_new_tokens, stop_seqs, prompt_token_count, created, mut token_rx, mut guard, model: adm_model, .. } = adm;
    let tokenizer = &state.tokenizer;
    let mut full_tokens = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs.max(1));

    let terminal_reason: Option<String> = loop {
        match tokio::time::timeout_at(deadline, token_rx.recv()).await {
            Ok(Some(event)) => {
                if let Some(err_msg) = event.error {
                    guard.disarm();
                    // Device memory exhaustion is transient: 503 so clients
                    // and load balancers back off and retry.
                    let status = if err_msg.contains("OUT_OF_MEMORY") {
                        StatusCode::SERVICE_UNAVAILABLE
                    } else {
                        StatusCode::INTERNAL_SERVER_ERROR
                    };
                    return (status, Json(json!({ "error": { "message": err_msg, "type": "server_error" } }))).into_response();
                }
                full_tokens.push(event.token_id);
                if !stop_seqs.is_empty() {
                    let cur = tokenizer.decode(&full_tokens, true).unwrap_or_default();
                    if stop_seqs.iter().any(|s| cur.contains(s)) {
                        break Some("stop".to_string()); // guard drops below, freeing engine work
                    }
                }
                if event.is_eos {
                    guard.disarm();
                    break event.finish_reason;
                }
            }
            Ok(None) => {
                // See `stream_response`: a close without a terminal event.
                guard.disarm();
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "error": { "message": ENGINE_STOPPED, "type": "server_error" } })),
                )
                    .into_response();
            }
            Err(_) => {
                return (
                    StatusCode::GATEWAY_TIMEOUT,
                    Json(json!({ "error": { "message": "request timed out", "type": "timeout_error" } })),
                )
                    .into_response();
            }
        }
    };
    drop(guard);

    let mut full_text = tokenizer.decode(&full_tokens, true).unwrap_or_default();
    for s in &stop_seqs {
        if let Some(pos) = full_text.find(s) {
            full_text.truncate(pos);
        }
    }
    let (clean_text, parsed_calls) = if has_tools { parse_tool_calls(&full_text, seq_id) } else { (full_text, Vec::new()) };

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
            if full_tokens.len() >= max_new_tokens { "length".to_string() } else { "stop".to_string() }
        });
        (ChatResponseMessage { role: "assistant".to_string(), content: Some(clean_text), tool_calls: None }, reason)
    };

    let completion_tokens = full_tokens.len();
    Json(ChatCompletionResponse {
        id: format!("chatcmpl-{}", seq_id),
        object: "chat.completion".to_string(),
        created,
        model: adm_model,
        choices: vec![ChatChoice { index: 0, message, finish_reason }],
        usage: Usage {
            prompt_tokens: prompt_token_count,
            completion_tokens,
            total_tokens: prompt_token_count + completion_tokens,
        },
    })
    .into_response()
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
