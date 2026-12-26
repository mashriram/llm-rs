//! `POST /v1/chat/completions`: admit a request (validate, render, tokenize,
//! enqueue), then answer it as an SSE stream or as one JSON completion.

use std::collections::HashSet;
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
    ChatResponseMessage, DeltaMessage, ToolCallDelta, Usage,
};
use crate::media::{expand_media_placeholders, extract_request_media};
use crate::prompt::{maybe_prepend_bos, output_format, render_chat, ChatExtras};
use crate::server::{bad_request_json, service_unavailable_json, AppState};
use crate::tools::{tool_call, Piece, Splitter};

const ENGINE_STOPPED: &str = "inference engine stopped before completing the request";

pub async fn chat_completions(
    Extension(state): Extension<Arc<AppState>>,
    Extension(timeout_secs): Extension<u64>,
    Extension(usual): Extension<crate::models::Sampling>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let admitted = match admit(&state, usual, raw).await {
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
    splitter: Splitter,
    /// Tokens that are not shown.
    skip: HashSet<u32>,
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
async fn admit(state: &AppState, usual: crate::models::Sampling, raw: serde_json::Value) -> Result<Admitted, Response> {
    // Media first (borrows the raw body), then the typed request.
    let media = extract_request_media(&raw).map_err(|e| bad_request_json(&e.to_string(), "invalid_request_error"))?;
    let extras = ChatExtras::of(&raw);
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

    let tools = req.tools.as_deref().filter(|_| has_tools);
    let prompt = render_chat(&req.messages, tools, &extras, &state.meta);
    let format = output_format(&state.meta);
    let skip = state.tokenizer.special_ids(&format.markers());
    let opened = format.opens_thinking(&prompt);
    let splitter = Splitter::new(format, opened, tools);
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

    // `model` naming a loaded adapter or a blend selects it. Without adapters
    // any name means the one served model (clients commonly send arbitrary
    // names); once adapters are served, an unknown name (e.g. an unloaded
    // adapter) is refused instead of silently answered by the base model.
    let named = state.engine.named_mix(&req.model);
    if named.is_none() && state.engine.adapter_serving() && !req.model.is_empty() && req.model != state.model_name {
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
    let model = if named.is_some() { req.model.clone() } else { state.model_name.clone() };
    let adapters = match (named, &req.adapters) {
        (Some(_), Some(_)) => {
            let message = format!("model {model:?} already chooses the adapters; send either it or `adapters`");
            return Err(bad_request_json(&message, "invalid_request_error"));
        }
        (Some(mix), None) => mix,
        (None, Some(parts)) => {
            let parts: Vec<_> = parts.iter().map(|(name, w)| (name.clone(), *w)).collect();
            state.engine.mix_of(&parts).map_err(|e| bad_request_json(&format!("{e:#}"), "invalid_request_error"))?
        }
        (None, None) => Default::default(),
    };

    let infer_req = InferRequest {
        seq_id,
        prompt_tokens,
        sample_params: SampleParams {
            temperature: req.temperature.unwrap_or(usual.temperature),
            top_p: req.top_p.unwrap_or(usual.top_p),
            top_k: req.top_k.unwrap_or(usual.top_k),
            repetition_penalty: req.repetition_penalty.unwrap_or(usual.repetition_penalty),
            max_new_tokens,
            ignore_eos: req.ignore_eos,
        },
        max_new_tokens,
        media,
        adapters,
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
        splitter,
        skip,
        max_new_tokens,
        stop_seqs,
        prompt_token_count,
        created,
        model,
        token_rx,
        guard,
    })
}

/// Turns tokens into text as they come. Special tokens are left out except
/// the markers of thinking and tool calls.
struct Detokenizer<'a> {
    tokenizer: &'a llm_core::tokenizer::LlmTokenizer,
    skip: HashSet<u32>,
    ids: Vec<u32>,
    /// `ids[start..shown]` is decoded again with each new token: how a token
    /// reads can depend on the ones before it.
    start: usize,
    shown: usize,
}

impl<'a> Detokenizer<'a> {
    fn new(tokenizer: &'a llm_core::tokenizer::LlmTokenizer, skip: HashSet<u32>) -> Self {
        Self { tokenizer, skip, ids: Vec::new(), start: 0, shown: 0 }
    }

    fn push(&mut self, id: u32, last: bool) -> String {
        if !self.skip.contains(&id) {
            self.ids.push(id);
        }
        let before = self.tokenizer.decode(&self.ids[self.start..self.shown], false).unwrap_or_default();
        let now = self.tokenizer.decode(&self.ids[self.start..], false).unwrap_or_default();
        // A character can take several tokens; wait for all of them.
        if (now.ends_with('\u{FFFD}') && !last) || now.len() <= before.len() || !now.is_char_boundary(before.len()) {
            return String::new();
        }
        (self.start, self.shown) = (self.shown, self.ids.len());
        now[before.len()..].to_string()
    }
}

/// Finds the first stop string in text that arrives in parts.
struct StopStrings {
    stops: Vec<String>,
    held: String,
}

impl StopStrings {
    /// Text that is certain not to belong to a stop string, and whether one
    /// was found.
    fn push(&mut self, text: &str, last: bool) -> (String, bool) {
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.held.truncate(at);
            return (std::mem::take(&mut self.held), true);
        }
        let held = &self.held;
        let keep = held.char_indices().map(|(i, _)| i).find(|&i| self.stops.iter().any(|s| s.starts_with(&held[i..])));
        let cut = if last { held.len() } else { keep.unwrap_or(held.len()) };
        (self.held.drain(..cut).collect(), false)
    }
}

/// What the client gets for one generation, token by token.
struct Output<'a> {
    text: Detokenizer<'a>,
    stops: StopStrings,
    splitter: Splitter,
    tokens: usize,
    first: Option<std::time::Instant>,
    max_new_tokens: usize,
    calls: usize,
}

impl<'a> Output<'a> {
    fn new(state: &'a AppState, splitter: Splitter, skip: HashSet<u32>, stops: Vec<String>, max_new_tokens: usize) -> Self {
        let stops = StopStrings { stops, held: String::new() };
        Self { text: Detokenizer::new(&state.tokenizer, skip), stops, splitter, tokens: 0, first: None, max_new_tokens, calls: 0 }
    }

    /// The new pieces and, at the end, why it ended.
    fn token(&mut self, event: &TokenEvent) -> (Vec<Piece>, Option<String>) {
        self.tokens += 1;
        self.first.get_or_insert_with(std::time::Instant::now);
        let text = self.text.push(event.token_id, event.is_eos);
        let (text, stopped) = self.stops.push(&text, event.is_eos);
        let mut pieces = self.splitter.push(&text);
        if !event.is_eos && !stopped {
            self.count(&pieces);
            return (pieces, None);
        }
        pieces.extend(self.splitter.finish());
        self.count(&pieces);
        let reason = if self.calls > 0 {
            "tool_calls".to_string()
        } else if stopped {
            "stop".to_string()
        } else {
            event.finish_reason.clone().unwrap_or_else(|| if self.tokens >= self.max_new_tokens { "length" } else { "stop" }.to_string())
        };
        (pieces, Some(reason))
    }

    /// The token counts, and the speed since the first token.
    fn usage(&self, prompt_tokens: usize) -> Usage {
        let seconds = self.first.map_or(0.0, |t| t.elapsed().as_secs_f64());
        Usage {
            prompt_tokens,
            completion_tokens: self.tokens,
            total_tokens: prompt_tokens + self.tokens,
            tokens_per_second: (self.tokens > 1 && seconds > 0.0).then(|| (self.tokens - 1) as f64 / seconds),
        }
    }

    fn count(&mut self, pieces: &[Piece]) {
        self.calls += pieces.iter().filter(|p| matches!(p, Piece::Call { .. })).count();
    }
}

/// Server-sent events: a chunk for each new piece of text, then `[DONE]`.
fn stream_response(state: &Arc<AppState>, adm: Admitted, timeout_secs: u64) -> Response {
    let Admitted { seq_id, splitter, skip, max_new_tokens, stop_seqs, created, mut token_rx, mut guard, model, prompt_token_count, .. } = adm;
    let state = state.clone();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let (tx, rx) = tokio::sync::mpsc::channel::<Event>(32);
    tokio::spawn(async move {
        let mut output = Output::new(&state, splitter, skip, stop_seqs, max_new_tokens);
        let chunk = |delta: DeltaMessage, finish_reason: Option<String>, usage: Option<Usage>| {
            let chunk = ChatCompletionChunk {
                id: format!("chatcmpl-{seq_id}"),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.clone(),
                choices: vec![ChatChunkChoice { index: 0, delta, finish_reason }],
                usage,
            };
            Event::default().data(serde_json::to_string(&chunk).unwrap_or_default())
        };
        let failure = |message: &str, kind: &str| Event::default().data(json!({ "error": { "message": message, "type": kind } }).to_string());
        // When a send fails the client is gone; `guard` then cancels the work.
        let start = DeltaMessage { role: Some("assistant".to_string()), content: Some(String::new()), ..Default::default() };
        if tx.send(chunk(start, None, None)).await.is_err() {
            return;
        }
        let mut sent_calls = 0;
        loop {
            let event = match tokio::time::timeout_at(deadline, token_rx.recv()).await {
                Ok(Some(event)) => event,
                Ok(None) => {
                    // The engine removes a sender only after a terminal event,
                    // so a close without one means the engine itself stopped.
                    guard.disarm();
                    let _ = tx.send(failure(ENGINE_STOPPED, "server_error")).await;
                    return;
                }
                Err(_) => {
                    warn!("stream for seq_id {} timed out after {}s", seq_id, timeout_secs);
                    let _ = tx.send(failure("request timed out", "timeout_error")).await;
                    return;
                }
            };
            if let Some(message) = &event.error {
                guard.disarm();
                let _ = tx.send(failure(message, "server_error")).await;
                return;
            }
            let (pieces, end) = output.token(&event);
            for piece in pieces {
                let delta = match piece {
                    Piece::Answer(t) => DeltaMessage { content: Some(t), ..Default::default() },
                    Piece::Thinking(t) => DeltaMessage { reasoning_content: Some(t), ..Default::default() },
                    Piece::Call { name, arguments } => {
                        let index = sent_calls;
                        sent_calls += 1;
                        let call = tool_call(seq_id, index, name, arguments);
                        DeltaMessage { tool_calls: Some(vec![ToolCallDelta { index, call }]), ..Default::default() }
                    }
                };
                if tx.send(chunk(delta, None, None)).await.is_err() {
                    return;
                }
            }
            if let Some(reason) = end {
                if event.is_eos {
                    guard.disarm(); // otherwise a stop string ended it early: cancel the rest
                }
                let _ = tx.send(chunk(DeltaMessage::default(), Some(reason), Some(output.usage(prompt_token_count)))).await;
                let _ = tx.send(Event::default().data("[DONE]")).await;
                return;
            }
        }
    });

    let stream = ReceiverStream::new(rx).map(Ok::<Event, std::convert::Infallible>);
    Sse::new(stream).into_response()
}

/// Waits for the whole generation and answers with one `chat.completion`.
async fn complete_response(state: &AppState, adm: Admitted, timeout_secs: u64) -> Response {
    let Admitted { seq_id, splitter, skip, max_new_tokens, stop_seqs, prompt_token_count, created, mut token_rx, mut guard, model, .. } = adm;
    let mut output = Output::new(state, splitter, skip, stop_seqs, max_new_tokens);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs.max(1));
    let failure = |status: StatusCode, message: &str, kind: &str| (status, Json(json!({ "error": { "message": message, "type": kind } }))).into_response();

    let (mut answer, mut thinking, mut calls) = (String::new(), String::new(), Vec::new());
    let finish_reason = loop {
        let event = match tokio::time::timeout_at(deadline, token_rx.recv()).await {
            Ok(Some(event)) => event,
            Ok(None) => {
                // See `stream_response`: a close without a terminal event.
                guard.disarm();
                return failure(StatusCode::INTERNAL_SERVER_ERROR, ENGINE_STOPPED, "server_error");
            }
            Err(_) => return failure(StatusCode::GATEWAY_TIMEOUT, "request timed out", "timeout_error"),
        };
        if let Some(message) = &event.error {
            guard.disarm();
            // Device memory exhaustion is transient: 503 so clients and load
            // balancers back off and retry.
            let transient = message.contains("OUT_OF_MEMORY");
            let status = if transient { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::INTERNAL_SERVER_ERROR };
            return failure(status, message, "server_error");
        }
        let (pieces, end) = output.token(&event);
        for piece in pieces {
            match piece {
                Piece::Answer(t) => answer.push_str(&t),
                Piece::Thinking(t) => thinking.push_str(&t),
                Piece::Call { name, arguments } => calls.push(tool_call(seq_id, calls.len(), name, arguments)),
            }
        }
        if let Some(reason) = end {
            if event.is_eos {
                guard.disarm();
            }
            break reason;
        }
    };
    drop(guard);

    let some = |s: String| Some(s).filter(|s| !s.trim().is_empty());
    let message = ChatResponseMessage {
        role: "assistant".to_string(),
        content: if calls.is_empty() { Some(answer) } else { some(answer) },
        reasoning_content: some(thinking),
        tool_calls: Some(calls).filter(|c| !c.is_empty()),
    };
    Json(ChatCompletionResponse {
        id: format!("chatcmpl-{}", seq_id),
        object: "chat.completion".to_string(),
        created,
        model,
        choices: vec![ChatChoice { index: 0, message, finish_reason }],
        usage: output.usage(prompt_token_count),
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
