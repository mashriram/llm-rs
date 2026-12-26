//! OpenAI-compatible request/response wire types.

use serde::{Deserialize, Serialize};

/// Custom deserializer for OpenAI `messages[].content`: accepts a plain string,
/// `null` (e.g. assistant tool-call turns), or an OpenAI multimodal array of
/// content parts (`{"type":"text","text":"..."}`, `{"type":"image_url",...}`,
/// `{"type":"input_audio",...}`).
fn deserialize_message_content<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Null => Ok(String::new()),
        serde_json::Value::String(s) => Ok(s),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part.get("type").and_then(|t| t.as_str()) {
                    Some(kind @ ("text" | "refusal")) => {
                        let t = part.get(kind).and_then(|v| v.as_str());
                        let t = t.ok_or_else(|| D::Error::custom(format!("a content part of type {kind:?} needs the string {kind:?}")))?;
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str(t);
                    }
                    Some("image_url") | Some("image") => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str(crate::media::IMAGE_MARKER);
                    }
                    Some("input_audio") | Some("audio") => {
                        if !out.is_empty() && !out.ends_with('\n') {
                            out.push('\n');
                        }
                        out.push_str(crate::media::AUDIO_MARKER);
                    }
                    other => {
                        let kind = other.unwrap_or("(none)");
                        return Err(D::Error::custom(format!("content parts of type {kind} are not supported; use text, image_url or input_audio")));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(D::Error::custom("message content must be a string or a list of parts")),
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
    /// What the model thought before answering.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(untagged)]
pub enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub fn as_vec(&self) -> Vec<String> {
        match self {
            StopParam::Single(s) => vec![s.clone()],
            StopParam::Multiple(v) => v.clone(),
        }
    }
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
    /// OpenAI's newer name for `max_tokens`; counts if both are sent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<usize>,
    /// 0 disables top-k (vLLM / llama.cpp extension, like the next two).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// 1.0 disables the penalty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    /// Generate exactly `max_tokens` tokens, ignoring end-of-sequence.
    #[serde(default)]
    pub ignore_eos: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopParam>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    /// Loaded adapters to blend for this request, by name, with their weights.
    /// Not in OpenAI's API. `model` then names the base model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapters: Option<std::collections::BTreeMap<String, f32>>,
}

/// Names what `raw` asks for that this server does not do. Values that ask for
/// nothing, which many clients send, pass.
pub(crate) fn unsupported(raw: &serde_json::Value) -> Option<String> {
    use serde_json::Value;
    let not = |key: &str, idle: &[f64]| raw[key].as_f64().is_some_and(|v| !idle.contains(&v));
    let number = [("n", 1.0), ("best_of", 1.0), ("frequency_penalty", 0.0), ("presence_penalty", 0.0), ("min_p", 0.0), ("top_logprobs", 0.0)];
    if let Some((key, _)) = number.iter().find(|(key, idle)| not(key, &[*idle])) {
        return Some(format!("{key}={}", raw[key]));
    }
    let empty = |v: &Value| match v {
        Value::Null | Value::Bool(false) => true,
        Value::Object(o) => o.is_empty(),
        Value::Array(a) => a.is_empty(),
        _ => false,
    };
    let absent = [
        "logit_bias", "logprobs", "functions", "function_call", "guided_json", "guided_regex", "guided_choice", "guided_grammar",
        "structured_outputs", "json_schema", "grammar", "audio",
    ];
    if let Some(key) = absent.iter().find(|key| !empty(&raw[**key])) {
        return Some(key.to_string());
    }
    if raw["response_format"]["type"].as_str().is_some_and(|t| t != "text") {
        return Some(format!("response_format {}", raw["response_format"]["type"]));
    }
    if raw["modalities"].as_array().is_some_and(|m| m.iter().any(|m| m != "text")) {
        return Some("output other than text".to_string());
    }
    match &raw["tool_choice"] {
        Value::Null => None,
        Value::String(s) if s == "auto" || s == "none" => None,
        other => Some(format!("tool_choice {other} (the model decides whether to call a tool; use \"auto\" or \"none\")")),
    }
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    /// Not in OpenAI's API: the speed after the first token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokens_per_second: Option<f64>,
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
    pub usage: Usage,
}

/// A tool call in a stream: whole, with its position among the calls.
#[derive(Debug, Serialize)]
pub struct ToolCallDelta {
    pub index: usize,
    #[serde(flatten)]
    pub call: ToolCall,
}

#[derive(Debug, Serialize, Default)]
pub struct DeltaMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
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
    /// On the last chunk.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
pub struct ModelObject {
    /// Used for what a request leaves out.
    pub sampling: crate::models::Sampling,
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    /// For an adapter: the base model it applies to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    /// For a blend: its adapters and their weights.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapters: Option<std::collections::BTreeMap<String, f32>>,
    pub capabilities: Capabilities,
    /// Tokens one conversation can hold; 0 if unknown.
    pub max_model_len: usize,
}

/// What the model's chat template supports.
#[derive(Debug, Serialize, Clone, Copy)]
pub struct Capabilities {
    pub tools: bool,
    /// Thinking can be switched with `chat_template_kwargs.enable_thinking`.
    pub thinking: bool,
    pub images: bool,
    pub audio: bool,
}

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelObject>,
}
