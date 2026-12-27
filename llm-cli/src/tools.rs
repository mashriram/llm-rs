//! Splits generated text into thinking, answer and tool calls while it streams.
//!
//! The model's own chat template shows the markers it uses (`Format::of`).
//! Known ones cover templates that do not render thoughts or calls. Calls are
//! read the same for every model:
//! as JSON
//! (Hermes, Qwen, Mistral, Llama, Granite), as `<function=..><parameter=..>`
//! (Qwen 3.5, Nemotron) or as `call:name{..}` (Gemma).

use serde_json::{Map, Value};

use crate::api::{ToolCall, ToolCallFunction};

/// Markers around thoughts and around tool calls, known ones last.
#[derive(Clone, Debug)]
pub(crate) struct Format {
    think: Vec<(String, String)>,
    tool: Vec<(String, String)>,
}

impl Format {
    /// Reads the markers off `shown`: a conversation the model's template
    /// rendered, in which the assistant thought `THOUGHT`, answered `ANSWER`
    /// and called the tool `NAME`.
    pub(crate) fn of(shown: Option<&str>) -> Self {
        let own = |pairs: &[(&str, &str)]| pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        let mut format = Self { think: own(THINK), tool: own(TOOL) };
        let Some(shown) = shown else { return format };
        let mut add = |pair: Option<(&str, &str)>, thought: bool| {
            let to = if thought { &mut format.think } else { &mut format.tool };
            if let Some((open, close)) = pair.filter(|p| !to.iter().any(|t| p.0.starts_with(&t.0))) {
                to.insert(0, (open.to_string(), close.to_string()));
            }
        };
        if let Some((before, after)) = shown.split_once(THOUGHT) {
            let before = before.trim_end();
            let open = before.rfind(['<', '[']).map(|at| &before[at..]).filter(|m| !m.contains(char::is_whitespace));
            add(open.zip(marker(after)), true);
        }
        if let Some((_, after)) = shown.split_once(ANSWER) {
            // Only where the call directly follows the answer.
            if let Some((open, rest)) = marker(after).and_then(|m| after.split_once(m).map(|(_, r)| (m, r))) {
                let name: String = open.chars().filter(|c| c.is_alphanumeric() || *c == '_').collect();
                let close = rest.split_once(NAME).and_then(|(_, args)| {
                    let mut at = 0;
                    while let Some(i) = args[at..].find(['<', '[']) {
                        at += i;
                        match marker(&args[at..]) {
                            Some(m) if m != open && m.chars().filter(|c| c.is_alphanumeric() || *c == '_').eq(name.chars()) => return Some(m),
                            _ => at += 1,
                        }
                    }
                    None
                });
                add(Some(open).zip(close), false);
            }
        }
        format
    }

    /// Every marker, for tokenizers that list some as special tokens.
    pub(crate) fn markers(&self) -> Vec<&str> {
        let pairs = self.think.iter().chain(&self.tool).flat_map(|(a, b)| [a.as_str(), b.as_str()]);
        // A marker such as `<|channel>thought` starts with the token.
        pairs.map(|m| marker(m).unwrap_or(m)).chain(BARE.iter().copied()).chain([QUOTE]).collect()
    }

    /// Markers around thoughts.
    pub(crate) fn thoughts(&self) -> &[(String, String)] {
        &self.think
    }

    /// Whether `prompt` ends inside a thought that the model will continue.
    pub(crate) fn opens_thinking(&self, prompt: &str) -> bool {
        let p = prompt.trim_end();
        p.ends_with("<|channel>thought") || self.think.iter().any(|t| p.ends_with(&t.0))
    }
}

pub(crate) const THOUGHT: &str = "a1Thought";
pub(crate) const ANSWER: &str = "a2Answer";
pub(crate) const NAME: &str = "a3Name";
const QUOTE: &str = "<|\"|>";
/// Levels of nested arguments that are read, as many as serde_json reads.
const DEEPEST: usize = 128;

/// The `<..>` or `[..]` that `text` starts with, white space aside.
fn marker(text: &str) -> Option<&str> {
    let text = text.trim_start();
    let end = match text.chars().next()? {
        '<' => '>',
        '[' => ']',
        _ => return None,
    };
    let m = &text[..text.find(end)? + 1];
    (m.len() > 2 && !m[1..].contains(['<', '[', '{', '"']) && !m.contains(char::is_whitespace)).then_some(m)
}

const THINK: &[(&str, &str)] = &[("<think>", "</think>"), ("<|channel>", "<channel|>")];
const TOOL: &[(&str, &str)] = &[("<tool_call>", "</tool_call>"), ("<|tool_call>", "<tool_call|>"), ("<|call:", "|>")];
/// Starts of an answer that is nothing but a tool call without an end marker.
const BARE: &[&str] = &["{", "[{", "```json", "[TOOL_CALLS]", "<|python_tag|>", "<|tool_call|>"];

#[derive(Debug, PartialEq)]
pub(crate) enum Piece {
    Thinking(String),
    Answer(String),
    Call { name: String, arguments: String },
}

enum Mode {
    Answer,
    /// Index of the marker pair; `None` if the prompt opened it.
    Thinking(Option<usize>),
    Tool(usize),
    /// The whole answer may be a tool call; known only at the end.
    Bare,
}

pub(crate) struct Splitter {
    mode: Mode,
    format: Format,
    held: String,
    /// `None` leaves tool-call text in the answer.
    tools: Option<Vec<Value>>,
    /// Nothing but white space was answered so far.
    fresh: bool,
    /// White space after a block is not part of the text that follows.
    trim: bool,
}

/// The first of `marks` in `text`: position and index into `marks`.
fn first(text: &str, marks: &[&str]) -> Option<(usize, usize)> {
    marks.iter().enumerate().filter_map(|(i, m)| text.find(m).map(|at| (at, i))).min()
}

/// Whether `text`, the beginning of a call's arguments, ends inside a quoted
/// string, where a marker is only text.
fn in_string(text: &str) -> bool {
    if text.contains("<function=") {
        return false; // values are not quoted
    }
    let (mut quoted, mut rest) = (None, text);
    while let Some(c) = rest.chars().next() {
        let step = if quoted != Some("\"") && rest.starts_with(QUOTE) {
            quoted = if quoted.is_some() { None } else { Some(QUOTE) };
            QUOTE.len()
        } else if quoted == Some("\"") && c == '\\' {
            1 + rest[1..].chars().next().map_or(0, char::len_utf8)
        } else {
            if c == '"' && quoted != Some(QUOTE) {
                quoted = if quoted.is_some() { None } else { Some("\"") };
            }
            c.len_utf8()
        };
        rest = &rest[step..];
    }
    quoted.is_some()
}

/// Length of the end of `text` that could be the beginning of one of `marks`.
fn partial(text: &str, marks: &[&str]) -> usize {
    let could = |n: &usize| marks.iter().any(|m| m.len() > *n && text.is_char_boundary(text.len() - n) && m.starts_with(&text[text.len() - n..]));
    let longest = marks.iter().map(|m| m.len()).max().unwrap_or(0).min(text.len());
    (1..=longest).rev().find(could).unwrap_or(0)
}

impl Splitter {
    pub(crate) fn new(format: Format, thinking: bool, tools: Option<&[Value]>) -> Self {
        let mode = if thinking { Mode::Thinking(None) } else { Mode::Answer };
        Self { mode, format, held: String::new(), tools: tools.map(<[Value]>::to_vec), fresh: true, trim: thinking }
    }

    fn say(&mut self, n: usize, out: &mut Vec<Piece>) {
        let text: String = self.held.drain(..n).collect();
        let text = if self.trim { text.trim_start() } else { &text };
        if text.is_empty() {
            return;
        }
        self.trim = false;
        if matches!(self.mode, Mode::Thinking(_)) {
            out.push(Piece::Thinking(text.to_string()));
        } else {
            self.fresh &= text.trim().is_empty();
            out.push(Piece::Answer(text.to_string()));
        }
    }

    pub(crate) fn push(&mut self, text: &str) -> Vec<Piece> {
        self.held.push_str(text);
        let mut out = Vec::new();
        let format = self.format.clone();
        let calls = if self.tools.is_some() { &format.tool[..] } else { &[] };
        loop {
            match self.mode {
                Mode::Bare => return out,
                Mode::Tool(i) => {
                    let (open, close) = &calls[i];
                    let end = self.held.match_indices(close.as_str()).map(|(at, _)| at).find(|&at| !in_string(&self.held[..at]));
                    let Some(at) = end else { return out };
                    let block: String = self.held.drain(..at + close.len()).collect();
                    self.finish_call(open, &block[..at], close, &mut out);
                    self.mode = Mode::Answer;
                    self.trim = true;
                }
                Mode::Thinking(close) => {
                    // A prompt that opened the block does not say how it ends.
                    // Models also start a call without closing it.
                    let ends: Vec<&str> = format.think.iter().enumerate().filter(|(i, _)| close.is_none_or(|c| c == *i)).map(|(_, t)| t.1.as_str()).collect();
                    let marks: Vec<&str> = ends.iter().copied().chain(calls.iter().map(|c| c.0.as_str())).collect();
                    let Some((at, i)) = first(&self.held, &marks) else {
                        let safe = self.held.len() - partial(&self.held, &marks);
                        self.say(safe, &mut out);
                        return out;
                    };
                    self.say(at, &mut out);
                    self.held.drain(..marks[i].len());
                    self.mode = match i.checked_sub(ends.len()) {
                        Some(c) => Mode::Tool(c),
                        None => Mode::Answer,
                    };
                    self.trim = true;
                }
                Mode::Answer => {
                    if self.fresh && self.tools.is_some() {
                        let start = self.held.trim_start();
                        if BARE.iter().any(|b| start.starts_with(b)) {
                            self.mode = Mode::Bare;
                            return out;
                        }
                        if BARE.iter().any(|b| b.starts_with(start)) {
                            return out; // too short to tell
                        }
                    }
                    // `<think>` counts only at the start: later it is text
                    // about thinking. Gemma's marker is a token of its own.
                    let marks: Vec<&str> = format.think.iter().chain(calls).map(|t| t.0.as_str()).collect();
                    let Some((at, i)) = first(&self.held, &marks) else {
                        let safe = self.held.len() - partial(&self.held, &marks);
                        self.say(safe, &mut out);
                        return out;
                    };
                    self.say(at, &mut out);
                    if i < format.think.len() && !marks[i].starts_with("<|") && !self.fresh {
                        self.say(marks[i].len(), &mut out);
                        continue;
                    }
                    if marks[i] == "<|channel>" && self.held.len() < "<|channel>thought".len() && "<|channel>thought".starts_with(&self.held) {
                        return out; // the channel's name is still coming
                    }
                    self.held.drain(..marks[i].len());
                    self.mode = match i.checked_sub(format.think.len()) {
                        Some(c) => Mode::Tool(c),
                        None => Mode::Thinking(Some(i)),
                    };
                    if marks[i] == "<|channel>" && self.held.starts_with("thought") {
                        self.held.drain(.."thought".len());
                    }
                    self.trim = true;
                }
            }
        }
    }

    /// The rest, once the model has stopped.
    pub(crate) fn finish(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        match self.mode {
            Mode::Tool(i) => {
                let (open, close) = self.format.tool[i].clone();
                let block = std::mem::take(&mut self.held);
                // A quote that never ended had hidden the end of the call.
                match block.split_once(close.as_str()).filter(|_| parse_call(&block, &[], false).is_none()) {
                    Some((call, rest)) => {
                        self.finish_call(&open, call, &close, &mut out);
                        self.mode = Mode::Answer;
                        self.held = rest.to_string();
                        self.say(self.held.len(), &mut out);
                    }
                    None => self.finish_call(&open, &block, "", &mut out),
                }
            }
            Mode::Bare => {
                let text = std::mem::take(&mut self.held);
                let mut inner = text.trim();
                for b in &BARE[2..] {
                    inner = inner.strip_prefix(b).unwrap_or(inner);
                }
                match parse_call(inner.trim().trim_end_matches("```"), self.tools.as_deref().unwrap_or(&[]), false) {
                    Some(calls) => out.extend(calls),
                    None => out.push(Piece::Answer(text)),
                }
            }
            _ => self.say(self.held.len(), &mut out),
        }
        out
    }

    /// Text that is no readable call is shown, not dropped.
    fn finish_call(&mut self, open: &str, block: &str, close: &str, out: &mut Vec<Piece>) {
        match parse_call(block, self.tools.as_deref().unwrap_or(&[]), !close.is_empty()) {
            Some(calls) => out.extend(calls),
            None => out.push(Piece::Answer(format!("{open}{block}{close}"))),
        }
        self.fresh = false;
    }
}

/// `ended`: the marker after the call was seen, so nothing of it is missing.
fn parse_call(block: &str, tools: &[Value], ended: bool) -> Option<Vec<Piece>> {
    let block = block.trim();
    // Some templates show the format with doubled braces, and models copy it.
    let single = block.strip_prefix("{{").and_then(|b| b.strip_suffix('}')).map(|b| format!("{{{b}"));
    if let Ok(v) = serde_json::from_str::<Value>(block).or_else(|e| single.map_or(Err(e), |s| serde_json::from_str(&s))) {
        let list = match v {
            Value::Array(list) => list,
            one => vec![one],
        };
        let calls: Option<Vec<Piece>> = list.iter().map(json_call).collect();
        return calls.filter(|c| !c.is_empty());
    }
    if block.contains("<function=") {
        return block.split("<function=").skip(1).map(|f| tagged_call(f, tools, ended)).collect();
    }
    let call = block.strip_prefix("call:").unwrap_or(block);
    let brace = call.find('{')?;
    let name = call[..brace].trim();
    let mut rest = &call[brace..];
    let arguments = loose_value(&mut rest, DEEPEST)?;
    let named = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || "_-.:/".contains(c));
    (named && rest.trim().is_empty()).then(|| vec![Piece::Call { name: name.to_string(), arguments: arguments.to_string() }])
}

fn json_call(v: &Value) -> Option<Piece> {
    let v = v.get("function").filter(|f| f.is_object()).unwrap_or(v);
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments").or_else(|| v.get("parameters")) {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => "{}".to_string(),
    };
    Some(Piece::Call { name, arguments })
}

/// `name>` then `<parameter=key>value</parameter>` pairs. The values carry no
/// types; the tool's own schema says which are plain text. A call that breaks
/// off is refused: run with part of a value it could do harm.
fn tagged_call(f: &str, tools: &[Value], ended: bool) -> Option<Piece> {
    if !ended && !f.contains("</function>") {
        return None;
    }
    let (name, body) = f.split_once('>')?;
    let name = name.trim();
    let properties = tools.iter().map(|t| t.get("function").unwrap_or(t)).find(|t| t["name"] == name).map(|t| &t["parameters"]["properties"]);
    let mut arguments = Map::new();
    for p in body.split("<parameter=").skip(1) {
        let (key, value) = p.split_once('>')?;
        let (value, _) = value.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let text = properties.is_some_and(|p| p[key]["type"] == "string");
        let parsed = if text { None } else { serde_json::from_str(value).ok() };
        arguments.insert(key.trim().to_string(), parsed.unwrap_or_else(|| Value::String(value.to_string())));
    }
    Some(Piece::Call { name: name.to_string(), arguments: Value::Object(arguments).to_string() })
}

/// JSON with bare keys and `<|"|>` as quotes, as Gemma writes arguments.
/// Refuses more than `depth` levels, which would exhaust the stack.
fn loose_value(s: &mut &str, depth: usize) -> Option<Value> {
    let depth = depth.checked_sub(1)?;
    *s = s.trim_start();
    if let Some(rest) = s.strip_prefix(QUOTE) {
        let (text, after) = rest.split_once(QUOTE)?;
        *s = after;
        return Some(Value::String(text.to_string()));
    }
    if s.starts_with('"') {
        let mut values = serde_json::Deserializer::from_str(s).into_iter::<Value>();
        let v = values.next()?.ok()?;
        *s = &s[values.byte_offset()..];
        return Some(v);
    }
    let (object, end) = match s.chars().next()? {
        '{' => (true, '}'),
        '[' => (false, ']'),
        _ => {
            let n = s.find([',', '}', ']'])?;
            let word = s[..n].trim();
            *s = &s[n..];
            return Some(serde_json::from_str(word).unwrap_or_else(|_| Value::String(word.to_string())));
        }
    };
    *s = s[1..].trim_start();
    let (mut map, mut list) = (Map::new(), Vec::new());
    while !s.starts_with(end) {
        if object {
            let key = if s.starts_with('"') || s.starts_with(QUOTE) {
                let k = loose_value(s, depth)?.as_str()?.to_string();
                *s = s.trim_start().strip_prefix(':')?;
                k
            } else {
                let (k, rest) = s.split_once(':')?;
                *s = rest;
                k.trim().to_string()
            };
            map.insert(key, loose_value(s, depth)?);
        } else {
            list.push(loose_value(s, depth)?);
        }
        *s = s.trim_start();
        match s.strip_prefix(',') {
            Some(rest) => *s = rest.trim_start(),
            None if s.starts_with(end) => {}
            None => return None,
        }
    }
    *s = &s[1..];
    Some(if object { Value::Object(map) } else { Value::Array(list) })
}

pub(crate) fn tool_call(seq_id: u64, index: usize, name: String, arguments: String) -> ToolCall {
    ToolCall { id: format!("call_{seq_id}_{index}"), call_type: "function".to_string(), function: ToolCallFunction { name, arguments } }
}

/// The answer and the tool calls in a finished `text`.
pub fn parse_tool_calls(text: &str, seq_id: u64) -> (String, Vec<ToolCall>) {
    let mut splitter = Splitter::new(Format::of(None), false, Some(&[]));
    let mut pieces = splitter.push(text);
    pieces.extend(splitter.finish());
    let (mut answer, mut calls) = (String::new(), Vec::new());
    for p in pieces {
        match p {
            Piece::Answer(t) => answer.push_str(&t),
            Piece::Call { name, arguments } => calls.push(tool_call(seq_id, calls.len(), name, arguments)),
            Piece::Thinking(_) => {}
        }
    }
    (answer.trim().to_string(), calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Thinking, answer and calls, checked to be the same however the text is
    /// cut into tokens.
    fn split(text: &str, thinking: bool, tools: Option<&[Value]>) -> (String, String, Vec<(String, Value)>) {
        let run = |size: usize| {
            let mut s = Splitter::new(Format::of(None), thinking, tools);
            let chars: Vec<char> = text.chars().collect();
            let mut pieces: Vec<Piece> = chars.chunks(size).flat_map(|c| s.push(&c.iter().collect::<String>())).collect();
            pieces.extend(s.finish());
            let (mut t, mut a, mut c) = (String::new(), String::new(), Vec::new());
            for p in pieces {
                match p {
                    Piece::Thinking(x) => t.push_str(&x),
                    Piece::Answer(x) => a.push_str(&x),
                    Piece::Call { name, arguments } => c.push((name, serde_json::from_str(&arguments).unwrap())),
                }
            }
            (t.trim_end().to_string(), a.trim_end().to_string(), c)
        };
        let whole = run(usize::MAX);
        for size in [1, 2, 3, 7, 20] {
            assert_eq!(run(size), whole, "cut every {size}: {text}");
        }
        whole
    }

    #[test]
    fn thinking_is_separated() {
        assert_eq!(split("<think>\nhmm é\n</think>\n\nHello", false, None), ("hmm é".into(), "Hello".into(), vec![]));
        assert_eq!(split("hmm\n</think>\n\nHello", true, None), ("hmm".into(), "Hello".into(), vec![]));
        assert_eq!(split("<|channel>thought\nhmm\n<channel|>Hello", false, None), ("hmm".into(), "Hello".into(), vec![]));
        assert_eq!(split("Use the <think> tag, a < b", false, None), ("".into(), "Use the <think> tag, a < b".into(), vec![]));
        assert_eq!(split("cut off", true, None), ("cut off".into(), "".into(), vec![]));
    }

    #[test]
    fn calls_in_every_format() {
        let tools = [json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {"s": {"type": "string"}, "n": {"type": "integer"}}}}})];
        let want = vec![("f".to_string(), json!({"s": "12", "n": 3}))];
        for text in [
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"s\": \"12\", \"n\": 3}}\n</tool_call>",
            "<tool_call>\n{{\"name\": \"f\", \"arguments\": {\"s\": \"12\", \"n\": 3}}}\n</tool_call>",
            "<tool_call>\n<function=f>\n<parameter=s>\n12\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>",
            "<|tool_call>call:f{s:<|\"|>12<|\"|>,n:3}<tool_call|>",
            "<|call:f{\"s\":\"12\",\"n\":3}|>",
            "{\"name\": \"f\", \"parameters\": {\"s\": \"12\", \"n\": 3}}",
            "```json\n{\"name\": \"f\", \"arguments\": {\"s\": \"12\", \"n\": 3}}\n```",
            "[TOOL_CALLS][{\"name\": \"f\", \"arguments\": {\"s\": \"12\", \"n\": 3}}]",
            "<|tool_call|>[{\"name\": \"f\", \"arguments\": {\"s\": \"12\", \"n\": 3}}]",
        ] {
            assert_eq!(split(text, false, Some(&tools)), ("".into(), "".into(), want.clone()), "{text}");
        }
        let (t, a, c) = split("plan\n</think>\nLet me look.\n<tool_call>{\"name\":\"f\"}</tool_call>\n<tool_call>{\"name\":\"f\"}</tool_call>", true, Some(&tools));
        assert_eq!((t.as_str(), a.as_str(), c.len()), ("plan", "Let me look.", 2));
        let (t, _, c) = split("I will call <tool_call>{\"name\":\"f\"}</tool_call>", true, Some(&tools));
        assert_eq!((t.as_str(), c.len()), ("I will call", 1));
    }

    #[test]
    fn a_call_that_breaks_off_is_not_run() {
        let whole = "<tool_call>\n<function=rm>\n<parameter=path>\n/tmp/a\n</parameter>\n<parameter=all>\nno\n</parameter>\n</function>\n</tool_call>";
        let done = whole.find("</function>").unwrap() + "</function>".len();
        for end in "<tool_call>".len()..whole.len() {
            let (_, answer, calls) = split(&whole[..end], false, Some(&[]));
            assert_eq!(calls.len(), usize::from(end >= done), "{}", &whole[..end]);
            assert!(!calls.is_empty() || answer.contains("<tool_call>"), "the text is still shown");
        }
        let json = "<tool_call>{\"name\": \"rm\", \"arguments\": {\"path\": \"/tmp/a\"}}";
        assert!((11..json.len()).all(|end| split(&json[..end], false, Some(&[])).2.is_empty()));
    }

    /// What each template shows, and the markers read off it.
    #[test]
    fn markers_come_from_the_template() {
        let f = Format::of(Some("<s>bot [THINK]a1Thought[/THINK]a2Answer<|call_begin|>a3Name{\"k\": [1]}<|call_begin_end|><call_begin><end>"));
        assert_eq!(f.think[0], ("[THINK]".into(), "[/THINK]".into()));
        assert_eq!(f.tool[0], ("<|call_begin|>".into(), "<call_begin>".into()));
        let f = Format::of(Some("<|turn>model\n<|channel>thought\na1Thought\n<channel|><|tool_call>call:a3Name{k:<|\"|>v<|\"|>}<tool_call|>a2Answer<turn|>"));
        assert_eq!((f.think.len(), f.tool.len()), (THINK.len(), TOOL.len()));
        let mut s = Splitter::new(Format::of(Some("[THINK]a1Thought[/THINK]a2Answer</s>")), false, None);
        assert_eq!(s.push("[THINK]x[/THI"), [Piece::Thinking("x".into())]);
        assert_eq!(s.push("NK]y"), [Piece::Answer("y".into())]);
    }

    #[test]
    fn nested_loose_arguments() {
        let mut s = "{a:{b:[<|\"|>x, }<|\"|>,-1.5,true],\"c d\":null},e:[]}";
        assert_eq!(loose_value(&mut s, DEEPEST), Some(json!({"a": {"b": ["x, }", -1.5, true], "c d": null}, "e": []})));
        assert_eq!(s, "");
        let deep = format!("<|tool_call>call:f{{a:{}<tool_call|>", "[".repeat(1 << 20));
        let mut s = Splitter::new(Format::of(None), false, Some(&[]));
        assert!(!s.push(&deep).iter().chain(&s.finish()).any(|p| matches!(p, Piece::Call { .. })));
    }

    #[test]
    fn markers_inside_strings_are_text() {
        for (text, value) in [
            ("<|call:f{\"s\":\"a |> b\"}|>", "a |> b"),
            ("<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"\\\"</tool_call>\"}}</tool_call>", "\"</tool_call>"),
            ("<|tool_call>call:f{s:<|\"|>5\" <tool_call|><|\"|>}<tool_call|>", "5\" <tool_call|>"),
        ] {
            assert_eq!(split(text, false, Some(&[])), ("".into(), "".into(), vec![("f".into(), json!({ "s": value }))]), "{text}");
        }
        let broken = "<tool_call>{\"name: 1}</tool_call>after";
        assert_eq!(split(broken, false, Some(&[])).1, broken);
    }

    #[test]
    fn what_is_no_call_stays_visible() {
        for text in ["<tool_call>oops</tool_call>", "{\"city\": \"Paris\"}", "```json\n[1, 2]\n```", "<tool_call>{\"name\": "] {
            assert_eq!(split(text, false, Some(&[])), ("".into(), text.trim_end().into(), vec![]), "{text}");
        }
        let text = "<tool_call>{\"name\":\"f\"}</tool_call>";
        assert_eq!(split(text, false, None), ("".into(), text.into(), vec![]));
    }
}
