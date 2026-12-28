//! Answers that must follow a JSON Schema, a regular expression, a list of
//! choices or a grammar. Before each token is drawn, those that would break
//! the rule are ruled out, so any model on any backend can only write text
//! that fits. The rules themselves are run by `llguidance`.

mod gbnf;
mod vocabulary;

use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use llguidance::api::{StopReason, TopLevelGrammar};
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
use toktrie::{ApproximateTokEnv, TokEnv};

use crate::tokenizer::LlmTokenizer;
use crate::types::TokenId;

/// Bytes a rule may take.
const LONGEST_RULE: usize = 256 << 10;
/// The time an expression takes grows with the square of its length.
const LONGEST_EXPRESSION: usize = 64 << 10;
/// Nested rules are read recursively, and [`LONGEST_RULE`] bytes can hold more
/// than 10000 levels. Only what is used of this takes memory.
const STACK: usize = if cfg!(target_pointer_width = "64") { 1 << 30 } else { 64 << 20 };
/// JSON allows any amount of white space; some models would write it until
/// their tokens run out. A space, or one line break and an indentation, is
/// what printed JSON uses.
const WHITE_SPACE: &str = r"\x20|\x0D?\x0A[\x20\x09]{0,60}";

/// What an answer has to be.
#[derive(Debug, Clone, PartialEq)]
pub enum Rule {
    /// JSON that fits this schema.
    Schema(Value),
    /// Text that the expression matches as a whole.
    Regex(String),
    /// One of these texts.
    Choice(Vec<String>),
    /// A grammar as llama.cpp writes them (GBNF), starting at `root`.
    Grammar(String),
}

impl Rule {
    fn length(&self) -> usize {
        match self {
            Rule::Schema(v) => v.to_string().len(),
            Rule::Regex(s) | Rule::Grammar(s) => s.len(),
            Rule::Choice(c) => c.iter().map(String::len).sum(),
        }
    }

    fn grammar(&self) -> Result<TopLevelGrammar> {
        ensure!(self.length() <= LONGEST_RULE, "the rule for the answer is longer than {LONGEST_RULE} bytes");
        Ok(match self {
            Rule::Schema(schema) => {
                ensure!(longest_text(schema) <= LONGEST_EXPRESSION, "a text in the schema is longer than {LONGEST_EXPRESSION} bytes");
                let mut schema = match schema {
                    Value::Bool(true) => json!({}),
                    s => s.clone(),
                };
                let fields = schema.as_object_mut().context("a JSON schema must be an object")?;
                fields.entry("x-guidance").or_insert_with(|| json!({ "whitespace_pattern": WHITE_SPACE }));
                TopLevelGrammar::from_json_schema(schema)
            }
            // The whole answer has to match either way.
            Rule::Regex(rx) => {
                let rx = rx.strip_prefix('^').unwrap_or(rx);
                let escaped = |s: &str| s.bytes().rev().take_while(|b| *b == b'\\').count() % 2 == 1;
                let rx = rx.strip_suffix('$').filter(|s| !escaped(s)).unwrap_or(rx);
                ensure!(!rx.is_empty(), "the regular expression for the answer is empty");
                ensure!(rx.len() <= LONGEST_EXPRESSION, "the regular expression for the answer is longer than {LONGEST_EXPRESSION} bytes");
                TopLevelGrammar::from_regex(rx)
            }
            Rule::Choice(choices) => {
                ensure!(!choices.is_empty() && choices.iter().all(|c| !c.is_empty()), "choices must be texts that are not empty");
                let any: Vec<String> = choices.iter().map(|c| gbnf::literal(c.chars())).collect();
                TopLevelGrammar::from_regex(&any.join("|"))
            }
            Rule::Grammar(text) => TopLevelGrammar::from_lark(gbnf::to_lark(text)?),
        })
    }
}

/// Bytes of the longest text in `v`, names included.
fn longest_text(v: &Value) -> usize {
    match v {
        Value::String(s) => s.len(),
        Value::Array(a) => a.iter().map(longest_text).max().unwrap_or(0),
        Value::Object(o) => o.iter().map(|(k, v)| k.len().max(longest_text(v))).max().unwrap_or(0),
        _ => 0,
    }
}

/// How a model marks the thoughts it may write before the answer.
#[derive(Debug, Clone, Default)]
pub struct Thoughts {
    /// Markers that open a thought. Empty: the answer starts at once.
    pub open: Vec<String>,
    pub close: Vec<String>,
    /// The prompt already opened one.
    pub opened: bool,
}

/// Turns rules into constraints for one model's tokens.
pub struct Grammars {
    factory: ParserFactory,
}

impl Grammars {
    /// `end`: the tokens that end an answer.
    pub fn new(tokenizer: &LlmTokenizer, end: &[TokenId]) -> Result<Self> {
        let tokens: TokEnv = Arc::new(ApproximateTokEnv::new(vocabulary::trie(tokenizer, end)?));
        let mut factory = ParserFactory::new_simple(&tokens)?;
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        Ok(Self { factory })
    }

    /// Checks `rule` and prepares to hold one answer to it.
    pub fn constraint(&self, rule: &Rule, thoughts: &Thoughts) -> Result<Constraint> {
        let build = || {
            let mut matcher = Matcher::new(rule.grammar().and_then(|g| self.factory.create_parser(g)));
            // Also prepares the first token.
            let first = matcher.compute_mask();
            (matcher, first.is_ok_and(|m| m.is_zero()))
        };
        let (matcher, impossible) = std::thread::scope(|s| {
            let worker = std::thread::Builder::new().stack_size(STACK).spawn_scoped(s, build)?;
            worker.join().map_err(|_| anyhow::anyhow!("this rule for the answer cannot be used"))
        })?;
        if let Some(e) = matcher.get_error() {
            // It repeats the rule, and says at the end what is wrong.
            let (n, clip) = (e.chars().count(), |skip: usize, take: usize| e.chars().skip(skip).take(take).collect::<String>());
            let e = if n > 600 { format!("{} ... {}", clip(0, 200), clip(n - 300, 300)) } else { e };
            bail!("the rule for the answer cannot be used: {e}");
        }
        ensure!(!impossible, "no answer fits the rule for it");
        let tokens = self.factory.tok_env().clone();
        let close: Vec<Vec<u8>> = thoughts.close.iter().map(|c| c.clone().into_bytes()).collect();
        let stage = if thoughts.opened {
            ensure!(!close.is_empty(), "the model is thinking and nothing tells how that ends");
            Stage::Thinking(Vec::new())
        } else {
            let trie = tokens.tok_trie();
            let named = |name: &String| trie.get_special_token(name).or_else(|| trie.token_id(name.as_bytes()));
            Stage::Start(if close.is_empty() { Vec::new() } else { thoughts.open.iter().filter_map(named).collect() })
        };
        Ok(Constraint { matcher, tokens, close, stage })
    }
}

#[derive(Clone)]
enum Stage {
    /// Nothing is written; these tokens would open a thought.
    Start(Vec<TokenId>),
    /// The end of the thought so far.
    Thinking(Vec<u8>),
    Answer,
}

/// Where one answer stands within its rule.
#[derive(Clone)]
pub struct Constraint {
    matcher: Matcher,
    tokens: TokEnv,
    close: Vec<Vec<u8>>,
    stage: Stage,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Constraint")
    }
}

impl Constraint {
    /// Rules out every token that may not come next.
    pub fn mask(&mut self, logits: &mut [f32]) -> Result<()> {
        let trie = self.tokens.tok_trie();
        if let Stage::Thinking(_) = self.stage {
            // The answer is still to come.
            for &end in trie.eos_tokens() {
                if let Some(l) = logits.get_mut(end as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
        } else {
            let mut allowed = self.matcher.compute_mask()?;
            if let Stage::Start(open) = &self.stage {
                // Only if the model wants to think most of all, not because
                // what it wanted to write is ruled out.
                let best = (0..logits.len()).filter(|i| !logits[*i].is_nan()).max_by(|a, b| logits[*a].total_cmp(&logits[*b]));
                open.iter().filter(|t| best == Some(**t as usize)).for_each(|&t| allowed.allow_token(t));
            }
            for (id, l) in logits.iter_mut().enumerate() {
                if id >= allowed.len() || !allowed.get(id) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        ensure!(logits.iter().any(|l| l.is_finite()), "the model gives no usable value to any token that may come next");
        Ok(())
    }

    /// Notes the token that was drawn. True: the answer is complete.
    pub fn accept(&mut self, token: TokenId) -> Result<bool> {
        match &mut self.stage {
            Stage::Start(open) if open.contains(&token) => {
                self.stage = Stage::Thinking(Vec::new());
                return Ok(false);
            }
            Stage::Thinking(text) => {
                text.extend(self.tokens.tok_trie().decode(&[token]));
                let end = |c: &Vec<u8>| text.windows(c.len().max(1)).position(|w| w == c).map(|at| at + c.len());
                let Some(end) = self.close.iter().filter_map(end).min() else {
                    let longest = self.close.iter().map(Vec::len).max().unwrap_or(0);
                    text.drain(..text.len().saturating_sub(longest));
                    return Ok(false);
                };
                // The same token may hold the beginning of the answer.
                let rest = text[end..].trim_ascii_start().to_vec();
                self.stage = Stage::Answer;
                for t in self.tokens.tokenize_bytes(&rest) {
                    self.matcher.consume_token(t)?;
                }
            }
            _ => {
                self.stage = Stage::Answer;
                self.matcher.consume_token(token)?;
            }
        }
        match self.matcher.stop_reason() {
            StopReason::NotStopped => Ok(false),
            StopReason::NoExtension | StopReason::NoExtensionBias | StopReason::EndOfSentence => Ok(true),
            other => bail!("following the rule for the answer failed: {}", self.matcher.get_error().unwrap_or_else(|| format!("{other:?}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    const END: u32 = 266;
    const THINK: u32 = 267;
    const DONE: u32 = 268;

    /// GPT-2's kind of tokenizer: one token per byte, a few longer ones.
    fn tokenizer() -> LlmTokenizer {
        let mut vocab = serde_json::Map::new();
        for (c, b) in vocabulary::letters() {
            vocab.insert(c.to_string(), u32::from(b).into());
        }
        for (i, t) in ["{\"", "\":", "\"}", "\",", "ab", "true", "Ġ\"", "ĊĊ", "12", "Paris"].iter().enumerate() {
            vocab.insert(t.to_string(), (256 + i).into());
        }
        let added: Vec<Value> = [(END, "<|im_end|>", true), (THINK, "<think>", false), (DONE, "</think>", false)]
            .iter()
            .map(|(id, t, special)| json!({ "id": id, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": special }))
            .collect();
        let all = json!({ "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false },
            "model": { "type": "BPE", "unk_token": null, "merges": [], "vocab": vocab } });
        LlmTokenizer::from_str(&all.to_string()).unwrap()
    }

    fn grammars() -> Grammars {
        Grammars::new(&tokenizer(), &[END]).unwrap()
    }

    /// What a model writes that likes every token equally, if it finishes.
    fn babble(mut c: Constraint, most: usize) -> Option<String> {
        let (mut rng, tokenizer, mut ids) = (rand::rng(), tokenizer(), Vec::new());
        for _ in 0..most {
            let mut row: Vec<f32> = (0..320).map(|_| rng.random::<f32>()).collect();
            c.mask(&mut row).unwrap();
            let best = (0..row.len()).max_by(|a, b| row[*a].total_cmp(&row[*b])).unwrap() as u32;
            ids.push(best);
            if c.accept(best).unwrap() {
                ids.retain(|t| *t != END);
                return Some(tokenizer.decode(&ids, false).unwrap());
            }
        }
        None
    }

    /// Whether the rule allows exactly `text`, written byte by byte.
    fn allows(g: &Grammars, rule: &Rule, text: &str) -> bool {
        let mut c = g.constraint(rule, &Thoughts::default()).unwrap();
        let mut done = false;
        for b in text.bytes() {
            let mut row = vec![0.0; 320];
            if done || c.mask(&mut row).is_err() || row[b as usize] != 0.0 {
                return false;
            }
            done = c.accept(u32::from(b)).unwrap();
        }
        let mut row = vec![0.0; 320];
        done || (c.mask(&mut row).is_ok() && row[END as usize] == 0.0 && c.accept(END).unwrap())
    }

    #[test]
    fn noise_becomes_json_that_fits_the_schema() {
        let schema = json!({ "type": "object", "additionalProperties": false, "required": ["name", "age", "tags"], "properties": {
            "name": { "type": "string", "maxLength": 6 }, "age": { "type": "integer", "minimum": 0, "maximum": 150 },
            "tags": { "type": "array", "maxItems": 3, "items": { "enum": ["ab", "cd"] } }, "home": { "$ref": "#/$defs/home" } },
            "$defs": { "home": { "type": "object", "additionalProperties": false, "properties": { "far": { "type": "boolean" } } } } });
        let g = grammars();
        let mut finished = 0;
        for _ in 0..200 {
            let Some(text) = babble(g.constraint(&Rule::Schema(schema.clone()), &Thoughts::default()).unwrap(), 2000) else { continue };
            let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
            assert!(v["name"].as_str().unwrap().chars().count() <= 6 && (0.0..=150.0).contains(&v["age"].as_f64().unwrap()), "{text}");
            assert!(v["tags"].as_array().unwrap().iter().all(|t| t == "ab" || t == "cd"), "{text}");
            assert!(v.get("home").is_none_or(|h| h.as_object().unwrap().iter().all(|(k, v)| k == "far" && v.is_boolean())), "{text}");
            finished += 1;
        }
        assert!(finished > 150, "{finished} of 200 finished");
    }

    #[test]
    fn expressions_and_choices_match_as_a_whole() {
        let g = grammars();
        let date = Rule::Regex(r"^\d{4}-(0[1-9]|1[0-2])$".into());
        assert!(allows(&g, &date, "2026-12") && !allows(&g, &date, "2026-13") && !allows(&g, &date, "2026-1") && !allows(&g, &date, "2026-12 "));
        assert!(allows(&g, &Rule::Regex(r"a/b\$".into()), "a/b$"));
        let pick = Rule::Choice(vec!["a".into(), "ab".into(), "C++ (new)/\n\"é\"".into()]);
        assert!(["a", "ab", "C++ (new)/\n\"é\""].iter().all(|t| allows(&g, &pick, t)) && !allows(&g, &pick, "b") && !allows(&g, &pick, "aab"));
        for _ in 0..50 {
            assert!(matches!(babble(g.constraint(&pick, &Thoughts::default()).unwrap(), 50).unwrap().as_str(), "a" | "ab" | "C++ (new)/\n\"é\""));
        }
    }

    #[test]
    fn json_may_be_printed_but_not_padded() {
        let g = grammars();
        let rule = Rule::Schema(json!({ "type": "object", "properties": { "a": { "type": "array", "items": { "type": "integer" } } }, "required": ["a"] }));
        for good in ["{\"a\":[1,2]}", "{ \"a\": [1, 2] }", "{\n  \"a\": [\n    1,\n    2\n  ]\n}", "{\r\n\t\"a\": []\r\n}"] {
            assert!(allows(&g, &rule, good), "{good}");
        }
        for bad in ["{\n\n\"a\": [1]}", "{\"a\":   [1]}"] {
            assert!(!allows(&g, &rule, bad), "{bad}");
        }
    }

    /// llama.cpp's own examples, shortened.
    const JSON: &str = r##"
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9] [0-9a-fA-F]{3}) )* "\"" ws # a text
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]?)? ws
ws ::= | " " | "\n" [ \t]{0,20}
"##;

    #[test]
    fn grammars_of_llama_cpp() {
        let g = grammars();
        let json = Rule::Grammar(JSON.into());
        for good in ["{}", "{\"a\": [1, -2.5e3, {\"b\":null}], \"c\":\"\\u00e9 é\"}", "{ \"a\":\n  true}"] {
            assert!(allows(&g, &json, good), "{good}");
        }
        for bad in ["[]", "{\"a\"}", "{\"a\":1,}", "{\"a\":tru}", "{\"a\":\"\n\"}"] {
            assert!(!allows(&g, &json, bad), "{bad}");
        }
        let mut finished = 0;
        for _ in 0..100 {
            let Some(text) = babble(g.constraint(&json, &Thoughts::default()).unwrap(), 2000) else { continue };
            serde_json::from_str::<Value>(&text).unwrap_or_else(|e| panic!("{text:?}: {e}"));
            finished += 1;
        }
        assert!(finished > 30, "{finished} of 100 finished");
        let sums = Rule::Grammar("root ::= (expr \"=\" [ab]+ \"\\n\")+\nexpr ::= term ([-+*/] term)*\nterm ::= [a-z]+ | [0-9]+ | \"(\" expr \")\"".into());
        assert!(allows(&g, &sums, "a+(12*(b-3))/x=ab\n1=b\n") && !allows(&g, &sums, "(a=b\n") && !allows(&g, &sums, "a=c\n"));
        // Not recursive: exact, also where one text begins like another.
        let plain = Rule::Grammar("root ::= word \"b\" | .{2} \"]\"\nword ::= \"if\" | [a-z]*\nunused ::= unused \"x\"".into());
        assert!(["iffb", "ifb", "b", "bbb", "é/]"].iter().all(|t| allows(&g, &plain, t)) && !allows(&g, &plain, "if"));
        // Contains itself on the left, and can be empty.
        let left = Rule::Grammar("root ::= root \"a\" |".into());
        assert!(allows(&g, &left, "aaa") && !allows(&g, &left, "ab"));
    }

    #[test]
    fn a_thought_comes_first() {
        let g = grammars();
        let rule = Rule::Choice(vec!["Paris".into()]);
        let of = |opened| Thoughts { open: vec!["<think>".into()], close: vec!["</think>".into()], opened };
        let write = |c: &mut Constraint, t: u32| {
            let mut row = vec![0.0; 320];
            row[t as usize] = 1.0;
            c.mask(&mut row).unwrap();
            (row[t as usize] == 1.0, c.accept(t).unwrap())
        };
        let mut c = g.constraint(&rule, &of(true)).unwrap();
        let mut row = vec![0.0; 320];
        c.mask(&mut row).unwrap();
        assert!(row[END as usize] != 0.0, "a thought is not an answer");
        for t in [u32::from(b'x'), 257, DONE] {
            assert_eq!(write(&mut c, t), (true, false));
        }
        assert_eq!(write(&mut c, 265), (true, true));
        // The model may open one itself, but only at the start.
        let mut c = g.constraint(&rule, &of(false)).unwrap();
        for t in [THINK, u32::from(b'x'), DONE] {
            assert_eq!(write(&mut c, t), (true, false));
        }
        assert!({ let mut row = vec![0.0; 320]; c.mask(&mut row).unwrap(); row[THINK as usize] != 0.0 && row[b'P' as usize] == 0.0 });
        assert_eq!(write(&mut g.constraint(&rule, &of(false)).unwrap(), 265), (true, true));
        let mut row: Vec<f32> = (0..320).map(|t| if t == b'x' as usize { 2.0 } else if t == THINK as usize { 1.0 } else { 0.0 }).collect();
        g.constraint(&rule, &of(false)).unwrap().mask(&mut row).unwrap();
        assert!(row[THINK as usize] < 0.0, "thinking was only the second choice");
        // A tokenizer without the marker spells it, here with the answer behind.
        let mut c = g.constraint(&rule, &Thoughts { close: vec!["\n\n".into()], opened: true, ..Default::default() }).unwrap();
        assert_eq!(write(&mut c, u32::from(b'\n')), (true, false));
        assert_eq!(write(&mut c, u32::from(b'\n')), (true, false));
        assert_eq!(write(&mut c, 265), (true, true));
    }

    /// Bad rules are refused with a reason; none takes the program down.
    #[test]
    fn rules_that_cannot_be_used() {
        let g = grammars();
        let deep = |a: &str, b: &str, n: usize| format!("{}{}", a.repeat(n), b.repeat(n));
        let chain: String = (0..9000).map(|i| format!("r{i} ::= r{}\n", i + 1)).collect();
        let doubling: String = (0..60).map(|i| format!("r{i} ::= r{0} r{0}\n", i + 1)).collect();
        let grammar = [
            "", "root", "root ::= x", "root ::= \"a", "root ::= [a", "root ::= (\"a\"", "root ::= \"a\")", "root ::= *", "root ::= \"a\"{3,1}", "x ::= \"a\"",
            "root ::= \"a\"\nroot ::= \"b\"", "root ::= [z-a]", "root ::= \"\\q\"", "root ::= \"\\uD800\"", "root ::= <think>", "root ::= root", "::= \"a\"",
        ];
        let mut bad: Vec<Rule> = grammar.iter().map(|t| Rule::Grammar(t.to_string())).collect();
        bad.push(Rule::Grammar(format!("root ::= {}", deep("(", ")", 50_000))));
        bad.push(Rule::Grammar(format!("root ::= r0\n{chain}r9000 ::= \"a\"")));
        bad.push(Rule::Grammar(format!("root ::= r0\n{doubling}r60 ::= \"a\"")));
        bad.extend(["", "(", "(?=a)b"].map(|t| Rule::Regex(t.into())));
        bad.push(Rule::Regex(deep("(", ")", 50_000)));
        bad.push(Rule::Regex("a".repeat(65 << 10)));
        bad.push(Rule::Grammar(format!("root ::= {}", "[ab]?".repeat(20 << 10))));
        bad.push(Rule::Schema(json!({ "type": "string", "pattern": "a".repeat(65 << 10) })));
        bad.extend([Rule::Choice(vec![]), Rule::Choice(vec!["".into()])]);
        bad.extend([json!(false), json!([]), json!("x"), json!({ "type": "nothing" }), json!({ "$ref": "#/$defs/none" }), json!({ "$ref": "https://example.com/a" })].map(Rule::Schema));
        for rule in &bad {
            let e = g.constraint(rule, &Thoughts::default()).err().unwrap_or_else(|| panic!("{:.80} was accepted", format!("{rule:?}")));
            assert!(e.to_string().len() < 2000, "{e:.200}");
        }
        // Refused or not, these must return.
        let _ = g.constraint(&Rule::Regex("(a{99999999}b{999}){999}".into()), &Thoughts::default());
        let _ = g.constraint(&Rule::Regex("(a|b)?".repeat(1500)), &Thoughts::default());
        let refs: serde_json::Map<String, Value> = (0..5000).map(|i| (format!("d{i}"), json!({ "allOf": [{ "$ref": format!("#/$defs/d{}", i + 1) }] }))).collect();
        let nested = (0..100).fold(json!({}), |v, _| json!({ "anyOf": [v, { "type": "array", "items": { "type": "string" } }] }));
        // As many levels as fit: one definition refers to the next from deep within.
        let deep: String = (0..2400).map(|i| format!("\"{i:x}\":{}{{\"$ref\":\"#/$defs/{:x}\"}}{},", "{\"allOf\":[".repeat(5), i + 1, "]}".repeat(5))).collect();
        let deep = serde_json::from_str(&format!("{{\"$ref\":\"#/$defs/0\",\"$defs\":{{{deep}\"960\":{{}}}}}}")).unwrap();
        for schema in [deep, json!({ "$ref": "#/$defs/d0", "$defs": refs }), json!({ "$ref": "#" }), nested, json!({ "type": "string", "minLength": 1 << 30 })] {
            let _ = g.constraint(&Rule::Schema(schema), &Thoughts::default());
        }
    }

    #[test]
    fn other_kinds_of_vocabulary() {
        let of = |decoder: Value| {
            let vocab = json!({ "▁a": 0, "<0x0A>": 1, "b": 2, "<unk>": 3 });
            LlmTokenizer::from_str(&json!({ "version": "1.0", "added_tokens": [], "decoder": decoder, "model": { "type": "BPE", "merges": [], "vocab": vocab } }).to_string()).unwrap()
        };
        let llama = json!({ "type": "Sequence", "decoders": [{ "type": "Replace", "pattern": { "String": "▁" }, "content": " " }, { "type": "ByteFallback" }, { "type": "Fuse" }] });
        let trie = vocabulary::trie(&of(llama), &[]).unwrap();
        assert_eq!([0, 1, 2].map(|t| trie.token(t)), [b" a".as_slice(), b"\n", b"b"]);
        assert!(vocabulary::trie(&of(json!({ "type": "WordPiece", "prefix": "##", "cleanup": true })), &[]).is_err());
        assert!(vocabulary::trie(&of(Value::Null), &[]).is_err());
    }
}
