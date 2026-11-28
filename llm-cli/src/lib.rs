use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use axum::{
    routing::post,
    response::sse::{Event, Sse},
    Json, Router, Extension,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::broadcast;
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;
use tower_http::limit::RequestBodyLimitLayer;
use tracing::{error, warn, info};

use llm_core::backend::LlmBackend;
use llm_core::backends::candle::CandleBackend;
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::{InferRequest, ModelMeta, SampleParams};
use llm_scheduler::engine::{ServingEngine, TokenEvent};

/// Default ceiling on a client-requested `max_tokens` when the operator
/// doesn't override it with `--max-tokens-limit`. Chosen to bound how long a
/// single request can tie up engine resources.
pub const DEFAULT_MAX_TOKENS_LIMIT: usize = 4096;

/// Default cap on request body size (bytes) to stop a client from sending an
/// enormous body to exhaust server memory. `tower_http::limit::RequestBodyLimitLayer`
/// enforces this before the body is buffered/parsed.
pub const DEFAULT_MAX_BODY_BYTES: usize = 8 * 1024 * 1024; // 8 MiB

/// Custom deserializer for OpenAI `messages[].content`: accepts a plain string,
/// `null` (e.g. assistant tool-call turns), or an OpenAI multimodal array of
/// content parts (`{"type":"text","text":"..."}`, `{"type":"image_url",...}`,
/// `{"type":"input_audio",...}`).
fn deserialize_message_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part.get("type").and_then(|t| t.as_str()) {
                    Some("text") => {
                        if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                            if !out.is_empty() && !out.ends_with('\n') {
                                out.push('\n');
                            }
                            out.push_str(t);
                        }
                    }
                    Some("image_url") | Some("image") => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("<image>");
                    }
                    Some("input_audio") | Some("audio") => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str("<audio>");
                    }
                    _ => {}
                }
            }
            Ok(out)
        }
        other => Ok(other.to_string()),
    }
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_message_content")]
    pub content: String,
}

#[derive(Debug, Deserialize, Serialize, Clone, PartialEq, Eq)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Deserialize, Serialize, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Serialize, Clone)]
pub struct ChatResponseMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
}

#[derive(Debug, Serialize)]
pub struct DeltaMessage {
    pub role: Option<String>,
    pub content: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: DeltaMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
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

use axum::routing::get;

#[derive(Debug, Serialize)]
pub struct ModelObject {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}

/// Build the router with the default request body size cap
/// ([`DEFAULT_MAX_BODY_BYTES`]). Use [`create_router_with_body_limit`] to
/// override it (e.g. from a `--max-body-bytes` CLI flag).
pub fn create_router(state: Arc<AppState>) -> Router {
    create_router_with_body_limit(state, DEFAULT_MAX_BODY_BYTES)
}

pub fn create_router_with_body_limit(state: Arc<AppState>, max_body_bytes: usize) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(Extension(state))
        // Caps request body size so a client can't exhaust server memory
        // with an oversized request. Must sit "outside" body extraction.
        .layer(RequestBodyLimitLayer::new(max_body_bytes))
}

pub async fn health() -> &'static str {
    "OK"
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
        Json(json!({ "error": { "message": message, "type": "stream_lagged" } })),
    ))
}

pub async fn chat_completions(
    Extension(state): Extension<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> axum::response::Response {
    // Reject (not silently clamp) requests asking for more tokens than the
    // configured ceiling: a client requesting `max_tokens: 999999999` would
    // otherwise tie up engine resources indefinitely.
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

    let prompt = render_prompt_with_tools(&req.messages, req.tools.as_deref(), &state.meta);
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

    let infer_req = InferRequest {
        seq_id,
        prompt_tokens,
        sample_params: SampleParams {
            temperature: req.temperature.unwrap_or(0.7),
            top_p: req.top_p.unwrap_or(0.9),
            top_k: 40,
            repetition_penalty: 1.1,
            max_new_tokens: req.max_tokens.unwrap_or(128),
        },
        max_new_tokens: req.max_tokens.unwrap_or(128),
    };

    let mut token_rx = state.engine.subscribe();

    if let Err(e) = state.engine.add_request(infer_req) {
        error!("Failed to add request: {:?}", e);
        return axum::response::IntoResponse::into_response(
            (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "Internal server error")
        );
    }

    // A clock set before the UNIX epoch would make `duration_since` fail; fall back
    // to 0 rather than panicking the request handler over a misconfigured clock.
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| std::time::Duration::from_secs(0))
        .as_secs();
    let model_name = state.model_name.clone();
    let tokenizer = state.tokenizer.clone();

    if req.stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<Event>(16);
        let engine_cancel = state.engine.clone();
        tokio::spawn(async move {
            let mut is_first = true;
            let mut emitted = 0usize;
            loop {
                match token_rx.recv().await {
                    Ok(event) if event.seq_id == seq_id => {
                        let text = tokenizer.decode(&[event.token_id], true).unwrap_or_else(|_| " ".to_string());
                        let is_eos = event.is_eos;
                        emitted += 1;
                        let finish_reason = if is_eos {
                            if emitted >= max_new_tokens { Some("length".to_string()) } else { Some("stop".to_string()) }
                        } else {
                            None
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
                                    content: Some(text),
                                },
                                finish_reason,
                            }],
                        };
                        is_first = false;
                        match serde_json::to_string(&chunk) {
                            Ok(json) => {
                                if tx.send(Event::default().data(json)).await.is_err() {
                                    engine_cancel.cancel_request(seq_id);
                                    break; // client disconnected
                                }
                            }
                            Err(e) => {
                                error!("Failed to serialize chat completion chunk: {:?}", e);
                            }
                        }
                        if is_eos {
                            let _ = tx.send(Event::default().data("[DONE]")).await;
                            break;
                        }
                    }
                    Ok(_) => continue,
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        warn!("stream for seq_id {} lagged behind by {} events; truncating with an error event", seq_id, n);
                        engine_cancel.cancel_request(seq_id);
                        let _ = tx.send(Event::default().event("error").data(
                            json!({ "error": { "message": "response stream fell behind and was truncated, please retry", "type": "stream_lagged" } }).to_string()
                        )).await;
                        break;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        });

        let stream = ReceiverStream::new(rx).map(|ev| Ok::<Event, std::convert::Infallible>(ev));
        axum::response::IntoResponse::into_response(Sse::new(stream))
    } else {
        let mut full_tokens = Vec::new();
        loop {
            match token_rx.recv().await {
                Ok(event) if event.seq_id == seq_id => {
                    full_tokens.push(event.token_id);
                    if event.is_eos {
                        break;
                    }
                }
                Ok(_) => {}
                Err(broadcast::error::RecvError::Lagged(n)) => {
                    warn!("non-streaming response for seq_id {} lagged behind by {} events; output truncated", seq_id, n);
                    return service_unavailable_json(
                        "response stream fell behind and was truncated, please retry",
                    );
                }
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }

        let full_text = tokenizer.decode(&full_tokens, true).unwrap_or_else(|_| "".to_string());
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
            let reason = if full_tokens.len() >= max_new_tokens {
                "length".to_string()
            } else {
                "stop".to_string()
            };
            (
                ChatResponseMessage {
                    role: "assistant".to_string(),
                    content: Some(clean_text),
                    tool_calls: None,
                },
                reason,
            )
        };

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

/// Parse SGLang / OpenAI-style tool calls from model output.
/// Supports:
/// 1. `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` (Qwen / Hermes)
/// 2. `<|call:func_name{...}|>` or `call:func_name{...}` (Gemma 4)
/// 3. Fenced ```json {"name": "...", "arguments": {...}} ``` or bare JSON object
pub fn parse_tool_calls(text: &str, seq_id: u64) -> (String, Vec<ToolCall>) {
    let mut calls = Vec::new();
    let mut remaining = text.to_string();

    // 1. <tool_call>...</tool_call> (Hermes / Qwen2.5 / Qwen3 / Qwen3.5)
    while let Some(start) = remaining.find("<tool_call>") {
        let after_start = start + "<tool_call>".len();
        let Some(rel_end) = remaining[after_start..].find("</tool_call>") else { break };
        let inner = remaining[after_start..after_start + rel_end].trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(inner) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                let args = match val.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => "{}".to_string(),
                };
                calls.push(ToolCall {
                    id: format!("call_{}_{}", seq_id, calls.len()),
                    call_type: "function".to_string(),
                    function: ToolCallFunction {
                        name: name.to_string(),
                        arguments: args,
                    },
                });
            }
        }
        let end = after_start + rel_end + "</tool_call>".len();
        remaining.replace_range(start..end, "");
    }

    // 2. Gemma-4 native `<|call:func_name{...}|>`
    if calls.is_empty() {
        while let Some(start) = remaining.find("<|call:") {
            let after_start = start + "<|call:".len();
            let Some(rel_end) = remaining[after_start..].find("|>") else { break };
            let inner = remaining[after_start..after_start + rel_end].trim();
            if let Some(brace) = inner.find('{') {
                let name = inner[..brace].trim();
                let args = inner[brace..].trim();
                if !name.is_empty() {
                    calls.push(ToolCall {
                        id: format!("call_{}_{}", seq_id, calls.len()),
                        call_type: "function".to_string(),
                        function: ToolCallFunction {
                            name: name.to_string(),
                            arguments: args.to_string(),
                        },
                    });
                }
            }
            let end = after_start + rel_end + "|>".len();
            remaining.replace_range(start..end, "");
        }
    }

    // 3. Fallback: bare or ```json fenced `{"name": "...", "arguments": ...}`
    if calls.is_empty() {
        let trimmed = remaining.trim();
        let candidate = trimmed
            .strip_prefix("```json")
            .or_else(|| trimmed.strip_prefix("```"))
            .and_then(|s| s.strip_suffix("```"))
            .map(str::trim)
            .unwrap_or(trimmed);
        if candidate.starts_with('{') && candidate.ends_with('}') {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(candidate) {
                if let (Some(name), Some(args_val)) = (val.get("name").and_then(|v| v.as_str()), val.get("arguments")) {
                    let args = match args_val {
                        serde_json::Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    calls.push(ToolCall {
                        id: format!("call_{}_0", seq_id),
                        call_type: "function".to_string(),
                        function: ToolCallFunction {
                            name: name.to_string(),
                            arguments: args,
                        },
                    });
                    remaining.clear();
                }
            }
        }
    }

    (remaining.trim().to_string(), calls)
}

/// Detect the chat format from `ModelMeta` and try to render via Jinja, with
/// a robust per-architecture fallback if there's no template or it fails to
/// render.
pub fn render_prompt(messages: &[ChatMessage], meta: &ModelMeta) -> String {
    render_prompt_with_tools(messages, None, meta)
}

/// Render a chat conversation with optional OpenAI `tools` definitions passed
/// straight into the model's Jinja chat template (matching HF/SGLang/vLLM).
pub fn render_prompt_with_tools(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    meta: &ModelMeta,
) -> String {
    if let Some(template_str) = &meta.chat_template {
        match try_jinja_render(template_str, messages, tools) {
            Ok(rendered) => return rendered,
            Err(e) => {
                warn!("Jinja chat-template render failed ({}), falling back to manual format", e);
            }
        }
    }
    if let Some(tools_slice) = tools.filter(|t| !t.is_empty()) {
        let tools_json = serde_json::to_string(tools_slice).unwrap_or_default();
        let mut augmented = Vec::with_capacity(messages.len() + 1);
        augmented.push(ChatMessage {
            role: "system".to_string(),
            content: format!(
                "You have access to the following tools:\n{}\nTo call a tool, respond with <tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>.",
                tools_json
            ),
        });
        augmented.extend_from_slice(messages);
        return manual_format(&augmented, meta);
    }
    manual_format(messages, meta)
}

fn json_to_minijinja(v: &serde_json::Value) -> minijinja::Value {
    match v {
        serde_json::Value::Null => minijinja::Value::from(()),
        serde_json::Value::Bool(b) => minijinja::Value::from(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                minijinja::Value::from(i)
            } else if let Some(u) = n.as_u64() {
                minijinja::Value::from(u)
            } else {
                minijinja::Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        serde_json::Value::String(s) => minijinja::Value::from(s.as_str()),
        serde_json::Value::Array(arr) => {
            minijinja::Value::from(arr.iter().map(json_to_minijinja).collect::<Vec<_>>())
        }
        serde_json::Value::Object(map) => {
            let entries: std::collections::BTreeMap<String, minijinja::Value> = map
                .iter()
                .map(|(k, v)| (k.clone(), json_to_minijinja(v)))
                .collect();
            minijinja::Value::from_iter(entries)
        }
    }
}

fn try_jinja_render(
    template_str: &str,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
) -> anyhow::Result<String> {
    let mut env = minijinja::Environment::new();
    // Add Python-compat builtins (tojson, etc.)
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    // Exact Gregorian calendar date formatter for HF templates' `strftime_now(...)`.
    env.add_function("strftime_now", |fmt: &str| -> String {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        // Howard Hinnant's civil_from_days algorithm (exact leap years).
        let z = (secs / 86400) as i64 + 719_468;
        let era = z.div_euclid(146_097);
        let doe = (z - era * 146_097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let y = yoe as i64 + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
        let year = (if month <= 2 { y + 1 } else { y }) as i32;
        const MONTHS: [&str; 12] = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ];
        const SHORT_MONTHS: [&str; 12] = [
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ];
        let m_idx = (month.saturating_sub(1) as usize).min(11);
        fmt.replace("%Y", &format!("{:04}", year))
            .replace("%m", &format!("{:02}", month))
            .replace("%d", &format!("{:02}", day))
            .replace("%B", MONTHS[m_idx])
            .replace("%b", SHORT_MONTHS[m_idx])
    });

    // Strip HuggingFace-specific non-standard Jinja2 tags that minijinja doesn't support
    let cleaned = template_str
        .replace("{% generation %}", "")
        .replace("{% endgeneration %}", "");

    let msgs: Vec<minijinja::Value> = messages.iter().map(|m| {
        minijinja::context! {
            role => m.role.as_str(),
            content => m.content.as_str(),
        }
    }).collect();

    env.add_template("chat", &cleaned)?;
    let tmpl = env.get_template("chat")?;

    let ctx = if let Some(t) = tools.filter(|t| !t.is_empty()) {
        let tools_val: Vec<minijinja::Value> = t.iter().map(json_to_minijinja).collect();
        minijinja::context! {
            messages => msgs,
            tools => tools_val,
            add_generation_prompt => true,
            enable_thinking => false,
        }
    } else {
        minijinja::context! {
            messages => msgs,
            add_generation_prompt => true,
            enable_thinking => false,
        }
    };

    let rendered = tmpl.render(ctx)?;
    Ok(rendered)
}

pub fn manual_format(messages: &[ChatMessage], meta: &ModelMeta) -> String {
    let mut result = String::new();

    if meta.arch == "gemma4" {
        // Gemma 4 format: <|turn>role\ncontent<turn|>\n
        for msg in messages {
            let role = if msg.role == "assistant" { "model" } else { &msg.role };
            result.push_str(&format!("<|turn>{}\n{}<turn|>\n", role, msg.content));
        }
        result.push_str("<|turn>model\n");
    } else if meta.eos_token_str.as_deref() == Some("<end_of_turn>") {
        // Gemma 1/2 format: <start_of_turn>role\ncontent<end_of_turn>\n
        for msg in messages {
            let role = if msg.role == "assistant" { "model" } else { &msg.role };
            result.push_str(&format!("<start_of_turn>{}\n{}<end_of_turn>\n", role, msg.content));
        }
        result.push_str("<start_of_turn>model\n");
    } else if meta.chat_template.as_deref().map(|t| t.contains("<|im_start|>")).unwrap_or(false)
        || matches!(meta.arch.as_str(), "qwen2" | "qwen3" | "qwen3vl" | "qwen2vl" | "smollm3" | "llama" | "mistral") {
        // ChatML format: <|im_start|>role\ncontent<|im_end|>\n
        for msg in messages {
            result.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", msg.role, msg.content));
        }
        result.push_str("<|im_start|>assistant\n");
    } else {
        // Generic: role: content\n\n
        for msg in messages {
            if msg.role == "system" {
                result.push_str(&format!("System: {}\n\n", msg.content));
            } else if msg.role == "user" {
                result.push_str(&format!("User: {}\n", msg.content));
            } else {
                result.push_str(&format!("Assistant: {}\n", msg.content));
            }
        }
        result.push_str("Assistant: ");
    }

    result
}

/// Insert a BOS token if this model's own tokenizer convention calls for
/// one (`meta.add_bos_token`/`meta.bos_token_id`, read directly from real
/// GGUF/HF metadata - see `ModelMeta::add_bos_token`'s doc comment). Not an
/// `is_gemma` special case: any architecture whose checkpoint declares this
/// convention gets the same correct behavior, not just Gemma. The single
/// canonical copy of this logic (previously duplicated independently in
/// `chat.rs` and `run_model.rs`, with `benchmark_speed.rs` silently missing
/// it).
pub fn maybe_prepend_bos(tokens: &mut Vec<u32>, meta: &ModelMeta) {
    if let (true, Some(bos_id)) = (meta.add_bos_token, meta.bos_token_id) {
        if tokens.is_empty() || tokens[0] != bos_id {
            tokens.insert(0, bos_id);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared model-load / generation-loop helpers (audit finding #9): factors out
// the near-identical backend-load -> EOS-resolution -> generate-loop pattern
// that was independently duplicated across run_model.rs, benchmark_speed.rs,
// and chat.rs.
// ---------------------------------------------------------------------------

/// Load a `CandleBackend` from `model_path`, applying the given flags.
/// Returns an actionable error (not a raw io::Error debug-print) if the path
/// doesn't exist.
pub fn load_candle_backend(
    model_path: &Path,
    explicit_dequantize: bool,
    use_vram_embeddings: bool,
    mmproj_path: Option<PathBuf>,
) -> anyhow::Result<(Box<dyn LlmBackend>, ModelMeta)> {
    if !model_path.exists() {
        anyhow::bail!(
            "model file not found at {}: pass a valid --model-path",
            model_path.display()
        );
    }
    let mut backend = Box::new(CandleBackend::new());
    if explicit_dequantize {
        backend.set_explicit_dequantize(true);
    }
    if use_vram_embeddings {
        backend.set_use_vram_embeddings(true);
    }
    if let Some(p) = mmproj_path {
        backend.set_mmproj_path(p);
    }
    let meta = backend.load_weights(model_path).map_err(|e| {
        anyhow::anyhow!(
            "failed to load model weights from {}: {}",
            model_path.display(),
            e
        )
    })?;
    Ok((backend, meta))
}

/// Resolve the set of token ids that should terminate generation: the
/// backend's own EOS id(s) (if it could determine any — see
/// `LlmBackend::eos_token_ids`'s doc comment; a model whose metadata omits
/// this is not assumed to use Llama's `2`), plus any of the common
/// chat-turn end markers that exist in this tokenizer's vocabulary (a real
/// checkpoint's `generation_config.json`/config/GGUF metadata already
/// covers most of these when present; this is a defense-in-depth fallback
/// for the ones it doesn't).
pub fn resolve_eos_token_ids(backend: &dyn LlmBackend, tokenizer: &LlmTokenizer) -> Vec<u32> {
    let mut ids = backend.eos_token_ids();
    if ids.is_empty() {
        tracing::warn!(
            "no EOS token id could be determined for this model; relying on \
             --max-new-tokens and known chat-template stop strings only"
        );
    }
    for tok in &["<|im_end|>", "<end_of_turn>", "<turn|>"] {
        if let Some(id) = tokenizer.token_to_id(tok) {
            ids.push(id);
        }
    }
    ids
}

/// Resolve the tokenizer.json path for `model_path`: look for `tokenizer.json`
/// next to the model file (or inside the model directory). No model-specific
/// guessing — if it isn't found, return a clear, actionable error telling the
/// caller to pass `--tokenizer-path` explicitly (audit finding #6: this used
/// to hardcode fallback guesses for two specific Qwen checkpoints).
pub fn resolve_tokenizer_path(model_path: &Path) -> anyhow::Result<PathBuf> {
    let candidate = if model_path.is_file() {
        let parent = model_path.parent().ok_or_else(|| {
            anyhow::anyhow!(
                "model_path {:?} has no parent directory to look for a tokenizer in; pass --tokenizer-path explicitly",
                model_path
            )
        })?;
        parent.join("tokenizer.json")
    } else {
        model_path.join("tokenizer.json")
    };

    if candidate.exists() {
        Ok(candidate)
    } else {
        anyhow::bail!(
            "no tokenizer.json found at {} (next to model_path {}); pass --tokenizer-path explicitly with the path to a compatible tokenizer.json",
            candidate.display(),
            model_path.display()
        )
    }
}

/// Result of draining one sequence's generation to completion.
#[derive(Debug, Default)]
pub struct GenLoopResult {
    pub tokens: Vec<u32>,
    pub ttft: Option<Duration>,
    pub total_dur: Duration,
    /// Set if the broadcast receiver fell behind (lagged) — the returned
    /// `tokens` may be an incomplete/truncated view of what was generated.
    pub lagged: bool,
}

/// Drain generation events for `seq_id` off `rx` until EOS, `max_new_tokens`
/// is hit, or the channel closes/lags, invoking `on_token(token_id, decoded_text)`
/// for each token as it arrives (e.g. to print it immediately). This is the
/// one shared implementation of the token-receive loop duplicated (with
/// behavioral drift, e.g. missing BOS handling) across `run_model.rs`,
/// `benchmark_speed.rs`, and `chat.rs`.
pub async fn consume_generation<F: FnMut(u32, &str)>(
    rx: &mut broadcast::Receiver<TokenEvent>,
    seq_id: u64,
    tokenizer: &LlmTokenizer,
    eos_token_ids: &[u32],
    max_new_tokens: usize,
    mut on_token: F,
) -> GenLoopResult {
    let start = Instant::now();
    let mut result = GenLoopResult::default();

    loop {
        match rx.recv().await {
            Ok(event) if event.seq_id == seq_id => {
                if result.ttft.is_none() {
                    result.ttft = Some(start.elapsed());
                }
                let text = tokenizer.decode(&[event.token_id], true).unwrap_or_default();
                on_token(event.token_id, &text);
                result.tokens.push(event.token_id);

                if event.is_eos || eos_token_ids.contains(&event.token_id) {
                    break;
                }
                if result.tokens.len() >= max_new_tokens {
                    break;
                }
            }
            Ok(_) => continue, // a different sequence's token
            Err(broadcast::error::RecvError::Lagged(n)) => {
                warn!("generation loop for seq_id {} lagged by {} events; output may be incomplete", seq_id, n);
                result.lagged = true;
                break;
            }
            Err(broadcast::error::RecvError::Closed) => break,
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
    if result.lagged {
        println!("WARNING: event stream lagged; token/timing counts above may be incomplete.");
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

/// Log, once at startup, which accelerator backends this binary was actually
/// compiled with support for, and warn loudly if the detected hardware
/// doesn't match what's compiled in.
pub fn log_compiled_backend_support() {
    let cuda_compiled = cfg!(feature = "cuda");
    let metal_compiled = cfg!(feature = "metal");

    info!(
        "Compiled accelerator support: cuda={} metal={} (cpu is always available)",
        cuda_compiled, metal_compiled
    );

    let profile = llm_core::profile::HardwareProfile::get();
    match profile.backend {
        llm_core::profile::BackendChoice::Cuda if !cuda_compiled => {
            warn!(
                "HardwareProfile detected a CUDA-capable GPU, but this binary was compiled WITHOUT \
                 --features cuda. Only CPU inference is available regardless of detected hardware. \
                 Rebuild with --features cuda to use the GPU."
            );
        }
        llm_core::profile::BackendChoice::Metal if !metal_compiled => {
            warn!(
                "HardwareProfile detected Metal (Apple Silicon), but this binary was compiled WITHOUT \
                 --features metal. Only CPU inference is available regardless of detected hardware. \
                 Rebuild with --features metal to use the GPU."
            );
        }
        _ => {
            info!("Detected hardware backend ({:?}) matches compiled-in support.", profile.backend);
        }
    }
}
