//! Tool-call extraction from generated text (Qwen/Hermes, Gemma 4, JSON).

use crate::api::{ToolCall, ToolCallFunction};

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
