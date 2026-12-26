//! Chat prompt rendering: the model's Jinja template, or a per-architecture
//! fallback format, plus BOS handling.

use anyhow::Context;
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::ModelMeta;
use crate::api::ChatMessage;
use crate::tools::{Format, ANSWER, NAME, THOUGHT};

/// The conversation as the model's own chat template writes it. A model without
/// one gets the usual format of its architecture; a template that refuses the
/// conversation is an error, as another format would be answered badly.
pub fn render_prompt(messages: &[ChatMessage], meta: &ModelMeta) -> anyhow::Result<String> {
    render_prompt_with_tools(messages, None, meta)
}

/// Render a chat conversation with optional OpenAI `tools` definitions passed
/// straight into the model's Jinja chat template (matching HF/SGLang/vLLM).
pub fn render_prompt_with_tools(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    meta: &ModelMeta,
) -> anyhow::Result<String> {
    render_chat(messages, tools, &ChatExtras::default(), meta)
}

/// Parts of a request that only chat templates read.
#[derive(Default)]
pub(crate) struct ChatExtras {
    /// Per message: `tool_calls`, `tool_call_id`, `name`, `reasoning_content`.
    messages: Vec<serde_json::Map<String, serde_json::Value>>,
    /// Template variables, such as `enable_thinking`.
    vars: serde_json::Map<String, serde_json::Value>,
}

impl ChatExtras {
    pub(crate) fn of(raw: &serde_json::Value) -> Self {
        let messages = raw["messages"].as_array().map(Vec::as_slice).unwrap_or_default();
        let messages = messages
            .iter()
            .map(|m| {
                let mut kept = serde_json::Map::new();
                for key in ["tool_calls", "tool_call_id", "name", "reasoning_content"] {
                    if let Some(v) = m.get(key).filter(|v| !v.is_null()) {
                        kept.insert(key.to_string(), v.clone());
                    }
                }
                // Clients send arguments as JSON text; templates want the object.
                for call in kept.get_mut("tool_calls").and_then(|c| c.as_array_mut()).into_iter().flatten() {
                    if let Some(args) = call.pointer_mut("/function/arguments") {
                        if let Some(parsed) = args.as_str().and_then(|s| serde_json::from_str(s).ok()) {
                            *args = parsed;
                        }
                    }
                }
                kept
            })
            .collect();
        let mut vars = raw["chat_template_kwargs"].as_object().cloned().unwrap_or_default();
        if let (Some(effort), false) = (raw["reasoning_effort"].as_str(), vars.contains_key("enable_thinking")) {
            vars.insert("enable_thinking".into(), (effort != "none").into());
            vars.insert("reasoning_effort".into(), effort.into());
        }
        Self { messages, vars }
    }
}

/// How the model's template marks thoughts and tool calls, found by letting it
/// render one of each.
pub(crate) fn output_format(meta: &ModelMeta) -> Format {
    meta.chat_template.as_deref().map_or_else(|| Format::of(None), |t| output_format_of(t, begin_and_end(meta)))
}

/// What `bos_token` and `eos_token` stand for in the model's template.
fn begin_and_end(meta: &ModelMeta) -> [&str; 2] {
    [&meta.bos_token_str, &meta.eos_token_str].map(|t| t.as_deref().unwrap_or(""))
}

fn output_format_of(template: &str, begin_and_end: [&str; 2]) -> Format {
    use serde_json::json;
    let say = |role: &str, content: &str| ChatMessage { role: role.to_string(), content: content.to_string() };
    let messages = [say("user", "q"), say("assistant", ANSWER)];
    let call = json!({ "id": "c", "type": "function", "function": { "name": NAME, "arguments": { "k": "v" } } });
    let raw = json!({ "messages": [{}, { "reasoning_content": THOUGHT, "tool_calls": [call] }], "chat_template_kwargs": { "enable_thinking": true } });
    let tool = json!({ "type": "function", "function": { "name": NAME, "description": "d", "parameters": { "type": "object", "properties": { "k": { "type": "string", "description": "d" } }, "required": ["k"] } } });
    // A template that cannot render this leaves the known markers.
    let shown = try_jinja_render(template, &messages, Some(&[tool]), &ChatExtras::of(&raw), begin_and_end).ok();
    // The tool list in front also names the tool.
    let shown = shown.as_deref().map(|s| s.find(THOUGHT).or_else(|| s.find(ANSWER)).map_or(s, |at| {
        let from = s[..at].char_indices().rev().nth(80).map_or(0, |(i, _)| i);
        &s[from..]
    }));
    Format::of(shown)
}

pub(crate) fn render_chat(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    extras: &ChatExtras,
    meta: &ModelMeta,
) -> anyhow::Result<String> {
    if let Some(template) = &meta.chat_template {
        return try_jinja_render(template, messages, tools, extras, begin_and_end(meta)).context("the model's chat template refused the conversation");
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
        return Ok(manual_format(&augmented, meta));
    }
    Ok(manual_format(messages, meta))
}

fn try_jinja_render(
    template_str: &str,
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    extras: &ChatExtras,
    begin_and_end: [&str; 2],
) -> anyhow::Result<String> {
    let mut env = minijinja::Environment::new();
    // Add Python-compat builtins (tojson, etc.)
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |message: String| -> Result<String, minijinja::Error> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
    });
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

    let msgs: Vec<minijinja::Value> = messages
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut fields = std::collections::BTreeMap::from([
                ("role".to_string(), minijinja::Value::from(m.role.as_str())),
                ("content".to_string(), minijinja::Value::from(m.content.as_str())),
            ]);
            fields.extend(extras.messages.get(i).into_iter().flatten().map(|(k, v)| (k.clone(), minijinja::Value::from(minijinja::value::Serde(v)))));
            minijinja::Value::from(fields)
        })
        .collect();

    env.add_template("chat", &cleaned)?;
    let tmpl = env.get_template("chat")?;

    let mut ctx = std::collections::BTreeMap::from([
        ("messages".to_string(), minijinja::Value::from(msgs)),
        ("add_generation_prompt".to_string(), true.into()),
        ("enable_thinking".to_string(), false.into()),
    ]);
    ctx.extend(["bos_token", "eos_token"].into_iter().zip(begin_and_end).map(|(key, text)| (key.to_string(), text.into())));
    if let Some(t) = tools.filter(|t| !t.is_empty()) {
        ctx.insert("tools".to_string(), minijinja::Value::from(minijinja::value::Serde(t)));
    }
    for (k, v) in &extras.vars {
        if !matches!(k.as_str(), "messages" | "tools" | "add_generation_prompt") {
            ctx.insert(k.clone(), minijinja::Value::from(minijinja::value::Serde(v)));
        }
    }

    let rendered = tmpl.render(minijinja::Value::from(ctx))?;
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
    } else if meta.is_gemma {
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

/// Tokens of a rendered prompt. A template that wrote the BOS token itself does
/// not get the tokenizer's own on top.
pub fn encode_prompt(prompt: &str, tokenizer: &LlmTokenizer, meta: &ModelMeta) -> anyhow::Result<Vec<u32>> {
    let has_bos = meta.bos_token_str.as_deref().is_some_and(|bos| !bos.is_empty() && prompt.starts_with(bos));
    let mut tokens = tokenizer.encode(prompt, !has_bos)?;
    maybe_prepend_bos(&mut tokens, meta);
    Ok(tokens)
}

// ---------------------------------------------------------------------------
// Shared model-load / generation-loop helpers (audit finding #9): factors out
// the near-identical backend-load -> EOS-resolution -> generate-loop pattern
// that was independently duplicated across run_model.rs, benchmark_speed.rs,
// and chat.rs.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const TEMPLATE: &str = r#"{% for t in tools or [] %}TOOL {{ t.function.name }} {{ t | tojson }}
{% endfor %}{% for m in messages %}[{{ m.role }}]
{%- if m.reasoning_content is defined %}<reason>
{{ m.reasoning_content }}
</reason>
{% endif %}{{ m.content }}
{%- for c in m.tool_calls or [] %}<do_call>
{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}
</do_call>{% endfor %}
{%- if m.role == "tool" %} for {{ m.tool_call_id }}{% endif %};
{% endfor %}{% if enable_thinking %}<reason>
{% endif %}"#;

    #[test]
    fn templates_see_tools_calls_and_thinking() -> anyhow::Result<()> {
        let raw = json!({
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"b\": 1, \"a\": [2]}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "42"}
            ],
            "reasoning_effort": "high"
        });
        let messages: Vec<ChatMessage> = serde_json::from_value(raw["messages"].clone())?;
        let tool = json!({"type": "function", "function": {"name": "f"}});
        let shown = try_jinja_render(TEMPLATE, &messages, Some(&[tool]), &ChatExtras::of(&raw), ["", ""])?;
        assert_eq!(
            shown.replace(": ", ":").replace(", ", ","),
            "TOOL f {\"type\":\"function\",\"function\":{\"name\":\"f\"}}\n[user]q;\n[assistant]<do_call>\n{\"name\":\"f\",\"arguments\":{\"b\":1,\"a\":[2]}}\n</do_call>;\n[tool]42 for c1;\n<reason>\n"
        );
        let format = output_format_of(TEMPLATE, ["", ""]);
        assert!(format.opens_thinking(&shown) && !format.opens_thinking("[user]q;"));
        assert!(["<reason>", "</reason>", "<do_call>", "</do_call>"].iter().all(|m| format.markers().contains(m)), "{format:?}");
        Ok(())
    }

    #[test]
    fn templates_get_the_begin_and_end_tokens() -> anyhow::Result<()> {
        let template = "{% if messages[0].role == 'system' %}{{ raise_exception('no system role') }}{% endif %}{{ bos_token + '[INST]' }}{{ messages[0].content }}[/INST]{{ '' + eos_token }}";
        let say = |role: &str| [ChatMessage { role: role.to_string(), content: "q".to_string() }];
        let render = |role| try_jinja_render(template, &say(role), None, &ChatExtras::default(), ["<s>", "</s>"]);
        assert_eq!(render("user")?, "<s>[INST]q[/INST]</s>");
        assert!(render("system").is_err_and(|e| format!("{e:#}").contains("no system role")));
        Ok(())
    }
}
