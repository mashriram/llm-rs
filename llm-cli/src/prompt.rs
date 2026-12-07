//! Chat prompt rendering: the model's Jinja template, or a per-architecture
//! fallback format, plus BOS handling.

use tracing::warn;

use llm_core::types::ModelMeta;
use crate::api::ChatMessage;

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
