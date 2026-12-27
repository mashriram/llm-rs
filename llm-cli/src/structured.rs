//! What a request says its answer has to look like: OpenAI's
//! `response_format` and the fields of vLLM and llama.cpp for the same.

use std::path::Path;

use anyhow::Context;
use llm_core::constraint::{Constraint, Rule, Thoughts};
use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::ModelMeta;
use llm_scheduler::engine::ServingEngine;
use serde_json::{json, Value};

use crate::tools::Format;

/// The rule in the request `raw`, or what is wrong with it.
pub(crate) fn rule_of(raw: &Value) -> Result<Option<Rule>, String> {
    let mut rules = Vec::new();
    let format = &raw["response_format"];
    match format["type"].as_str() {
        None if format.is_null() => {}
        Some("text") => {}
        Some("json_object") => rules.push(("response_format", schema(format.get("schema").unwrap_or(&json!({ "type": "object" })))?)),
        Some("json_schema") => {
            let of = format["json_schema"].get("schema").or_else(|| format.get("schema"));
            rules.push(("response_format", schema(of.ok_or("response_format of type json_schema needs json_schema.schema")?)?));
        }
        _ => return Err("response_format takes the types text, json_object and json_schema".to_string()),
    }
    for (prefix, fields) in [("guided_", raw), ("", &raw["structured_outputs"])] {
        for kind in ["json", "regex", "choice", "grammar"] {
            let key = format!("{prefix}{kind}");
            if let Some(v) = fields.get(&key).filter(|v| !v.is_null()) {
                rules.push(("guided or structured output", rule(kind, v).map_err(|e| format!("{key}: {e}"))?));
            }
        }
    }
    for (key, v) in raw["structured_outputs"].as_object().into_iter().flatten() {
        match (key.as_str(), v) {
            ("json" | "regex" | "choice" | "grammar", _) | (_, Value::Null | Value::Bool(false)) => {}
            ("json_object", Value::Bool(true)) => rules.push(("structured_outputs", schema(&json!({ "type": "object" }))?)),
            _ => return Err(format!("this server does not support structured_outputs.{key}")),
        }
    }
    for (key, kind) in [("json_schema", "json"), ("grammar", "grammar")] {
        // llama.cpp's clients send an empty grammar for none.
        if let Some(v) = raw.get(key).filter(|v| !v.is_null() && *v != "") {
            rules.push((key, rule(kind, v).map_err(|e| format!("{key}: {e}"))?));
        }
    }
    let calls = raw["tools"].as_array().is_some_and(|t| !t.is_empty()) && raw["tool_choice"] != "none";
    if let (Some((key, _)), true) = (rules.first(), calls) {
        return Err(format!("{key} cannot be combined with tools; send tool_choice \"none\" or leave one out"));
    }
    if rules.len() > 1 {
        return Err("the request says in more than one way what the answer has to look like; send one".to_string());
    }
    Ok(rules.pop().map(|(_, r)| r))
}

fn schema(v: &Value) -> Result<Rule, String> {
    // vLLM also takes the schema as text.
    let v = match v {
        Value::String(s) => serde_json::from_str(s).map_err(|e| format!("the schema is not JSON: {e}"))?,
        v => v.clone(),
    };
    Ok(Rule::Schema(v))
}

fn rule(kind: &str, v: &Value) -> Result<Rule, String> {
    let text = || v.as_str().map(str::to_string).ok_or("must be a string".to_string());
    match kind {
        "json" => schema(v),
        "regex" => text().map(Rule::Regex),
        "grammar" => text().map(Rule::Grammar),
        _ => {
            let all = v.as_array().and_then(|a| a.iter().map(|c| c.as_str().map(str::to_string)).collect());
            all.map(Rule::Choice).ok_or("must be a list of strings".to_string())
        }
    }
}

/// The thoughts a model may write after `prompt` before it answers.
pub(crate) fn thoughts(format: &Format, prompt: &str) -> Thoughts {
    let pairs = format.thoughts();
    let opened = format.opens_thinking(prompt);
    let over = !opened && pairs.iter().any(|(_, close)| prompt.trim_end().ends_with(close.as_str()));
    let (open, close) = if over { Default::default() } else { pairs.iter().cloned().unzip() };
    Thoughts { open, close, opened }
}

/// Holds the answer to `prompt` to `rule`.
pub fn constraint(engine: &ServingEngine, tokenizer: &LlmTokenizer, meta: &ModelMeta, prompt: &str, rule: &Rule) -> anyhow::Result<Box<Constraint>> {
    let thoughts = thoughts(&crate::prompt::output_format(meta), prompt);
    Ok(Box::new(engine.grammars(tokenizer)?.constraint(rule, &thoughts)?))
}

/// The rule for `--json-schema`, which takes the schema or the name of its
/// file, or for `--grammar-file`.
pub fn rule_from_options(schema: Option<&str>, grammar: Option<&Path>) -> anyhow::Result<Option<Rule>> {
    let read = |p: &Path| std::fs::read_to_string(p).with_context(|| format!("cannot read {}", p.display()));
    Ok(match (schema, grammar) {
        (Some(s), _) => {
            let text = if s.trim_start().starts_with('{') { s.to_string() } else { read(Path::new(s))? };
            Some(Rule::Schema(serde_json::from_str(&text).context("the schema is not JSON")?))
        }
        (None, Some(p)) => Some(Rule::Grammar(read(p)?)),
        (None, None) => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_way_to_ask() {
        let object = json!({ "type": "object" });
        let ask = |v: Value| rule_of(&v);
        assert_eq!(ask(json!({ "response_format": { "type": "text" }, "grammar": "", "structured_outputs": {}, "guided_json": null })), Ok(None));
        for v in [
            json!({ "response_format": { "type": "json_object" } }),
            json!({ "response_format": { "type": "json_schema", "json_schema": { "name": "a", "strict": true, "schema": object } } }),
            json!({ "guided_json": object }),
            json!({ "guided_json": "{\"type\":\"object\"}", "tools": [], "tool_choice": "auto" }),
            json!({ "json_schema": object, "tools": [{}], "tool_choice": "none" }),
            json!({ "structured_outputs": { "json": object } }),
            json!({ "structured_outputs": { "json_object": true, "regex": null } }),
        ] {
            assert_eq!(ask(v.clone()), Ok(Some(Rule::Schema(object.clone()))), "{v}");
        }
        assert_eq!(ask(json!({ "guided_choice": ["a", "b"] })), Ok(Some(Rule::Choice(vec!["a".into(), "b".into()]))));
        assert_eq!(ask(json!({ "guided_regex": "a+" })), Ok(Some(Rule::Regex("a+".into()))));
        assert_eq!(ask(json!({ "grammar": "root ::= \"a\"" })), Ok(Some(Rule::Grammar("root ::= \"a\"".into()))));
        for v in [
            json!({ "response_format": { "type": "json_schema" } }),
            json!({ "response_format": { "type": "xml" } }),
            json!({ "response_format": "json" }),
            json!({ "guided_choice": "a" }),
            json!({ "guided_choice": [1] }),
            json!({ "guided_json": "{" }),
            json!({ "structured_outputs": { "structural_tag": "x" } }),
            json!({ "guided_json": object, "guided_regex": "a" }),
            json!({ "guided_json": object, "tools": [{}] }),
        ] {
            assert!(ask(v.clone()).is_err(), "{v}");
        }
    }

    #[test]
    fn thoughts_the_model_may_have() {
        let f = Format::of(None);
        assert!(thoughts(&f, "<|im_start|>assistant\n<think>\n").opened);
        let t = thoughts(&f, "<|im_start|>assistant\n");
        assert!(!t.opened && t.open.contains(&"<think>".to_string()) && t.close.contains(&"</think>".to_string()));
        assert!(thoughts(&f, "<|im_start|>assistant\n<think>\n\n</think>\n\n").open.is_empty());
    }
}
