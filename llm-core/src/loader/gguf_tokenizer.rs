//! The tokenizer inside a GGUF file.
//!
//! GGUF stores the vocabulary, the merges or scores and the name of the rules
//! that split text into words, but not the rules. They are listed here, as the
//! models' own `tokenizer.json` files state them. An unknown name is an error:
//! a wrong split gives tokens the model never saw, without looking wrong.

use anyhow::{anyhow, bail, Context, Result};
use candle_core::quantized::gguf_file::Value;
use serde_json::{json, Value as Json};
use std::collections::HashMap;

/// `tokenizer.ggml.token_type`
const NORMAL: i64 = 1;
const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const LLAMA3: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT4O: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const DEEPSEEK3: &str = r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##;
const BAILING: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
const SEED: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+";

/// One step of splitting text into words.
#[derive(Clone, Copy)]
enum Step {
    /// Every match becomes a piece of its own.
    Regex(&'static str),
    Digits,
    Punctuation,
}
use Step::*;

/// How a byte-level vocabulary was trained to see text.
struct Rules {
    names: &'static [&'static str],
    steps: &'static [Step],
    /// A word that is in the vocabulary as a whole is one token.
    whole_words: bool,
    nfc: bool,
    /// Texts begin with BOS where the file does not say.
    bos: bool,
}

const fn rules(names: &'static [&'static str], steps: &'static [Step]) -> Rules {
    Rules { names, steps, whole_words: false, nfc: false, bos: false }
}

/// By `tokenizer.ggml.pre`.
const RULES: &[Rules] = &[
    Rules { whole_words: true, bos: true, ..rules(&["llama3", "llama-v3", "llama-bpe"], &[Regex(LLAMA3)]) },
    Rules { whole_words: true, ..rules(&["smaug-bpe", "glm4", "chatglm-bpe"], &[Regex(LLAMA3)]) },
    Rules { bos: true, ..rules(&["lfm2"], &[Regex(LLAMA3)]) },
    rules(&["dbrx"], &[Regex(LLAMA3)]),
    Rules { whole_words: true, bos: true, ..rules(&["tekken", "pixtral"], &[Regex(TEKKEN)]) },
    Rules { nfc: true, ..rules(&["qwen2"], &[Regex(QWEN2)]) },
    rules(&["deepseek-r1-qwen", "kormo", "megrez", "stablelm2", "hunyuan", "solar-open", "grok-2"], &[Regex(QWEN2)]),
    Rules { nfc: true, ..rules(&["qwen35"], &[Regex(QWEN35)]) },
    Rules { whole_words: true, ..rules(&["gpt-4o", "llama4", "minimax-m2"], &[Regex(GPT4O)]) },
    rules(&["gpt-2", "phi-2", "exaone4", "gigachat", "a.x-4.0", "mellum", "jais", "trillion", "granite-docling", "refact"], &[Regex(GPT2)]),
    Rules { nfc: true, ..rules(&["olmo", "mpt"], &[Regex(GPT2)]) },
    rules(&["smollm", "starcoder", "codeshell", "exaone", "minerva-7b"], &[Digits, Regex(GPT2)]),
    Rules { nfc: true, ..rules(&["command-r"], &[Digits, Regex(GPT2)]) },
    Rules { bos: true, ..rules(&["falcon3"], &[Punctuation, Regex(GPT2), Digits]) },
    Rules { bos: true, ..rules(&["falcon-h1"], &[Punctuation, Regex(TEKKEN), Digits]) },
    rules(&["deepseek-v3", "hunyuan-dense"], &[Regex(r"\p{N}{1,3}"), Regex("[一-龥\u{3040}-ゟ゠-ヿ]+"), Regex(DEEPSEEK3)]),
    rules(&["bailingmoe", "bailingmoe2", "llada-moe"], &[Regex(BAILING)]),
    rules(&["seed-coder"], &[Regex(SEED)]),
];

struct Fields<'a>(&'a HashMap<String, Value>);

impl<'a> Fields<'a> {
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.get(&format!("tokenizer.ggml.{key}"))
    }
    fn str(&self, key: &str) -> Option<&'a str> {
        self.get(key).and_then(|v| v.to_string().ok()).map(String::as_str)
    }
    fn flag(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(|v| v.to_bool().ok())
    }
    fn list(&self, key: &str) -> Option<&'a [Value]> {
        self.get(key).and_then(|v| v.to_vec().ok()).map(Vec::as_slice)
    }
    fn strings(&self, key: &str) -> Result<Vec<&'a str>> {
        let list = self.list(key).ok_or_else(|| anyhow!("the GGUF file holds no tokenizer (tokenizer.ggml.{key} is missing)"))?;
        list.iter()
            .map(|v| v.to_string().map(String::as_str).with_context(|| format!("tokenizer.ggml.{key} holds something that is not text")))
            .collect()
    }
}

fn integer(v: &Value) -> Option<i64> {
    match v {
        Value::U8(x) => Some(*x as i64),
        Value::I8(x) => Some(*x as i64),
        Value::U16(x) => Some(*x as i64),
        Value::I16(x) => Some(*x as i64),
        Value::U32(x) => Some(*x as i64),
        Value::I32(x) => Some(*x as i64),
        Value::U64(x) => i64::try_from(*x).ok(),
        Value::I64(x) => Some(*x),
        _ => None,
    }
}

/// The letters a byte-level vocabulary writes the bytes of `text` in.
fn byte_letters(text: &str) -> String {
    let visible = |b: u8| matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
    let letter = |b: u8| match (visible(b), (0..b).filter(|x| !visible(*x)).count() as u32) {
        (true, _) => char::from(b),
        (false, n) => char::from_u32(256 + n).unwrap_or(char::REPLACEMENT_CHARACTER),
    };
    text.bytes().map(letter).collect()
}

/// Merges of a SentencePiece vocabulary, which has scores instead: a pair is
/// joined where the result is a piece, the best score first.
fn merges_of_scores<'a>(tokens: &[&'a str], kinds: &[i64], scores: &[f32]) -> Vec<[&'a str; 2]> {
    let ids: HashMap<&str, usize> = tokens.iter().enumerate().filter(|(i, _)| kinds[*i] == NORMAL).map(|(i, t)| (*t, i)).collect();
    let mut merges = Vec::new();
    for (i, token) in tokens.iter().enumerate().filter(|(i, _)| kinds[*i] == NORMAL) {
        let from = merges.len();
        for (at, _) in token.char_indices().skip(1) {
            let (left, right) = token.split_at(at);
            if let (Some(l), Some(r)) = (ids.get(left), ids.get(right)) {
                merges.push((scores[i], left.chars().count(), right.chars().count(), [*l, *r], [left, right]));
            }
        }
        merges[from..].sort_by_key(|m| m.3);
    }
    merges.sort_by(|a, b| b.0.total_cmp(&a.0).then((b.1, b.2).cmp(&(a.1, a.2))));
    merges.into_iter().map(|m| m.4).collect()
}

/// `tokenizer.json` for the tokenizer in the metadata of a GGUF file.
pub fn tokenizer_json(metadata: &HashMap<String, Value>) -> Result<Vec<u8>> {
    let f = Fields(metadata);
    let architecture = metadata.get("general.architecture").and_then(|v| v.to_string().ok()).map_or("", String::as_str);
    let model = f.str("model").ok_or_else(|| anyhow!("the GGUF file holds no tokenizer (tokenizer.ggml.model is missing)"))?;
    let tokens = f.strings("tokens")?;
    let kinds: Vec<i64> = match f.list("token_type") {
        Some(l) => l.iter().map(|v| integer(v).unwrap_or(NORMAL)).collect(),
        None => vec![NORMAL; tokens.len()],
    };
    if kinds.len() != tokens.len() {
        bail!("the tokenizer in the GGUF file has {} tokens but {} token types", tokens.len(), kinds.len());
    }
    let id = |key: &str| f.get(key).and_then(integer).and_then(|i| usize::try_from(i).ok()).filter(|i| *i < tokens.len());
    let pairs = || -> Result<Vec<[&str; 2]>> {
        f.strings("merges")?
            .into_iter()
            .map(|m| {
                // The left part never is empty, so a merge may begin with a space.
                let at = m.char_indices().skip(1).find(|(_, c)| *c == ' ').map(|(i, _)| i);
                at.map(|i| [&m[..i], &m[i + 1..]]).ok_or_else(|| anyhow!("tokenizer.ggml.merges holds {m:?}, which is not a pair"))
            })
            .collect()
    };

    let replace = |from: &str, to: &str| json!({ "type": "Replace", "pattern": { "String": from }, "content": to });
    let mut whole_words = false;
    let bos;
    let unknown = id("unknown_token_id").or_else(|| kinds.iter().position(|k| *k == UNKNOWN));
    let (merges, normalizer, splitter, decoder, bytes);
    match model {
        "gpt2" => {
            let name = f.str("pre").ok_or_else(|| {
                anyhow!("the GGUF file does not say how its tokenizer splits text (tokenizer.ggml.pre is missing); put the model's tokenizer.json next to it")
            })?;
            let r = RULES.iter().find(|r| r.names.contains(&name)).ok_or_else(|| {
                anyhow!("the tokenizer in the GGUF file splits text by the rules {name:?}, which this version does not know; put the model's tokenizer.json next to it")
            })?;
            let byte_level = json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false });
            let mut steps: Vec<Json> = r.steps.iter().map(|s| match s {
                Regex(x) => json!({ "type": "Split", "pattern": { "Regex": x }, "behavior": "Isolated", "invert": false }),
                Digits => json!({ "type": "Digits", "individual_digits": true }),
                Punctuation => json!({ "type": "Punctuation", "behavior": "Contiguous" }),
            }).collect();
            steps.push(byte_level.clone());
            (whole_words, bos) = (r.whole_words, r.bos);
            merges = pairs()?;
            normalizer = if r.nfc { json!({ "type": "NFC" }) } else { Json::Null };
            splitter = json!({ "type": "Sequence", "pretokenizers": steps });
            decoder = byte_level;
            bytes = false;
        }
        // SentencePiece, and vocabularies in its style that bring merges.
        "llama" | "gemma4" => {
            // Files of ERNIE leave out that it adds none.
            let prefix = f.flag("add_space_prefix").unwrap_or(model == "llama" && !architecture.starts_with("ernie"));
            merges = if f.get("merges").is_some() {
                pairs()?
            } else {
                let scores: Vec<f32> = f.list("scores").unwrap_or_default().iter().filter_map(|v| v.to_f32().ok()).collect();
                if scores.len() != tokens.len() {
                    bail!("the tokenizer in the GGUF file has neither merges nor a score for every token");
                }
                merges_of_scores(&tokens, &kinds, &scores)
            };
            let mut normalizers = vec![replace(" ", "▁")];
            let mut decoders = vec![replace("▁", " "), json!({ "type": "ByteFallback" }), json!({ "type": "Fuse" })];
            if prefix {
                normalizers.insert(0, json!({ "type": "Prepend", "prepend": "▁" }));
                decoders.push(json!({ "type": "Strip", "content": " ", "start": 1, "stop": 0 }));
            }
            bos = true;
            normalizer = json!({ "type": "Sequence", "normalizers": normalizers });
            splitter = Json::Null;
            decoder = json!({ "type": "Sequence", "decoders": decoders });
            bytes = true;
        }
        other => bail!("the GGUF file holds a tokenizer of the kind {other:?}, which is not supported; put the model's tokenizer.json next to it"),
    }

    // Phi-3 was trained without the line break its template writes after a tag.
    let strips = architecture == "phi3" && model == "llama";
    let mut vocab: HashMap<String, usize> = tokens.iter().enumerate().map(|(i, t)| (t.to_string(), i)).collect();
    // Files hold special tokens as plain text. One that merges make is an
    // ordinary piece as well, and spelled in byte letters there.
    let mut pieces = std::collections::HashSet::new();
    if !bytes && merges.iter().flatten().any(|part| !vocab.contains_key(*part)) {
        for (i, t) in tokens.iter().enumerate().filter(|(i, _)| matches!(kinds[*i], CONTROL | USER_DEFINED)) {
            let letters = byte_letters(t);
            if !vocab.contains_key(&letters) && merges.iter().any(|m| m.contains(&letters.as_str())) {
                vocab.remove(*t);
                vocab.insert(letters, i);
                pieces.insert(i);
            }
        }
    }
    let marks = [id("bos_token_id"), id("eos_token_id"), id("eot_token_id"), id("padding_token_id"), unknown];
    let added: Vec<Json> = tokens.iter().zip(&kinds).enumerate()
        .filter(|(_, (_, k))| matches!(**k, CONTROL | USER_DEFINED | UNKNOWN))
        .filter(|(i, (t, _))| !t.is_empty() && !pieces.contains(i))
        .map(|(i, (t, k))| json!({
            "id": i, "content": t, "single_word": false, "lstrip": false, "normalized": false, "special": *k != USER_DEFINED || marks.contains(&Some(i)),
            "rstrip": strips && !["<unk>", "<s>", "<|endoftext|>"].contains(t),
        }))
        .collect();
    let bos = id("bos_token_id").filter(|_| f.flag("add_bos_token").unwrap_or(bos)).map(|i| (i, tokens[i]));
    if f.flag("add_eos_token") == Some(true) {
        tracing::info!("the GGUF file asks for an end token after every text; it is left out, because the model is to continue the text");
    }
    let text = json!({ "Sequence": { "id": "A", "type_id": 0 } });
    let second = json!({ "Sequence": { "id": "B", "type_id": 1 } });
    let post = bos.map(|(i, t)| {
        let begin = json!({ "SpecialToken": { "id": t, "type_id": 0 } });
        json!({
            "type": "TemplateProcessing", "single": [begin, text], "pair": [begin, text, second],
            "special_tokens": { t: { "id": t, "ids": [i], "tokens": [t] } },
        })
    });
    let json = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added, "normalizer": normalizer, "pre_tokenizer": splitter, "post_processor": post, "decoder": decoder,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": unknown.filter(|_| bytes).map(|i| tokens[i]),
            "continuing_subword_prefix": null, "end_of_word_suffix": null, "fuse_unk": bytes, "byte_fallback": bytes,
            "ignore_merges": whole_words, "vocab": vocab, "merges": merges,
        },
    });
    Ok(serde_json::to_vec(&json)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::LlmTokenizer;

    fn file(model: &str, pre: &str, tokens: &[(&str, i32, f32)], merges: &[&str]) -> HashMap<String, Value> {
        let text = |t: &str| Value::String(t.to_string());
        let mut all = vec![
            ("model", text(model)),
            ("pre", text(pre)),
            ("tokens", Value::Array(tokens.iter().map(|t| text(t.0)).collect())),
            ("token_type", Value::Array(tokens.iter().map(|t| Value::I32(t.1)).collect())),
            ("scores", Value::Array(tokens.iter().map(|t| Value::F32(t.2)).collect())),
            ("bos_token_id", Value::U32(0)),
        ];
        if !merges.is_empty() {
            all.push(("merges", Value::Array(merges.iter().map(|m| text(m)).collect())));
        }
        all.into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect()
    }

    fn load(f: &HashMap<String, Value>) -> Result<LlmTokenizer> {
        LlmTokenizer::from_bytes(&tokenizer_json(f)?)
    }

    #[test]
    fn scores_order_the_merges() -> Result<()> {
        let tokens = [
            ("<s>", 3, 0.0), ("▁", 1, -9.0), ("a", 1, -9.0), ("b", 1, -9.0), ("c", 1, -9.0),
            ("ab", 1, -3.0), ("bc", 1, -2.0), ("▁a", 1, -1.0), ("<0xC3>", 6, 0.0), ("<0xA9>", 6, 0.0), ("<end>", 3, 0.0),
        ];
        let t = load(&file("llama", "default", &tokens, &[]))?;
        assert_eq!(t.encode("abc", false)?, [7, 6]);
        assert_eq!(t.encode("abc<end>", true)?, [0, 7, 6, 10]);
        assert_eq!(t.encode("é", false)?, [1, 8, 9]);
        assert_eq!(t.decode(&[7, 6, 8, 9], false)?, "abcé");
        Ok(())
    }

    #[test]
    fn a_special_token_may_be_a_piece_too() -> Result<()> {
        assert_eq!(byte_letters(" \n!é"), "ĠĊ!Ã©");
        let tokens = [("<s>", 3, 0.0), ("Ã", 1, 0.0), ("©", 1, 0.0), ("é", 3, 0.0), ("x", 1, 0.0), ("Ã©x", 1, 0.0)];
        let f = file("gpt2", "qwen2", &tokens, &["Ã ©", "Ã© x"]);
        assert_eq!(load(&f)?.encode("éxé<s>", true)?, [5, 3, 0]);
        Ok(())
    }

    #[test]
    fn unknown_rules_are_refused_by_name() {
        let no = |f| load(&f).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(no(file("gpt2", "brand-new", &[("a", 1, 0.0)], &["a a"])).contains("brand-new"));
        assert!(no(file("bert", "x", &[("a", 1, 0.0)], &[])).contains("bert"));
        assert!(no(HashMap::new()).contains("holds no tokenizer"));
    }
}
