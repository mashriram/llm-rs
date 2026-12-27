//! The bytes each token stands for, read off the tokenizer's own decoder.

use std::collections::HashMap;

use anyhow::{bail, ensure, Result};
use serde_json::Value;
use toktrie::{TokRxInfo, TokTrie, INVALID_TOKEN};

use crate::tokenizer::LlmTokenizer;
use crate::types::{TokenId, END_TOKENS};

/// How the texts in a vocabulary turn into bytes.
#[derive(Default)]
struct Decoding {
    /// GPT-2's letters for bytes.
    bytes: Option<HashMap<char, u8>>,
    /// `<0x0A>` stands for that byte.
    hex: bool,
    replace: Vec<(String, String)>,
}

impl Decoding {
    fn of(decoder: &Value) -> Result<Self> {
        let mut found = Self::default();
        found.read(decoder)?;
        ensure!(found.bytes.is_some() || found.hex || !found.replace.is_empty(), "this tokenizer does not tell which bytes its tokens stand for");
        Ok(found)
    }

    fn read(&mut self, decoder: &Value) -> Result<()> {
        match decoder["type"].as_str().unwrap_or("none") {
            "Sequence" => {
                for d in decoder["decoders"].as_array().into_iter().flatten() {
                    self.read(d)?;
                }
            }
            "ByteLevel" => self.bytes = Some(letters()),
            "ByteFallback" => self.hex = true,
            "Metaspace" => self.replace.push((decoder["replacement"].as_str().unwrap_or("▁").to_string(), " ".to_string())),
            "Replace" => match (decoder["pattern"]["String"].as_str(), decoder["content"].as_str()) {
                (Some(from), Some(to)) => self.replace.push((from.to_string(), to.to_string())),
                _ => bail!("answers cannot be constrained: this tokenizer decodes with a pattern"),
            },
            // They join tokens, or change only the start of the text.
            "Fuse" | "Strip" => {}
            other => bail!("answers cannot be constrained with this tokenizer (decoder {other})"),
        }
        Ok(())
    }

    fn bytes(&self, token: &str) -> Vec<u8> {
        if let Some(letters) = &self.bytes {
            let all: Option<Vec<u8>> = token.chars().map(|c| letters.get(&c).copied()).collect();
            return all.unwrap_or_else(|| token.as_bytes().to_vec());
        }
        if self.hex && token.len() == 6 {
            if let Some(b) = token.strip_prefix("<0x").and_then(|t| t.strip_suffix('>')).and_then(|h| u8::from_str_radix(h, 16).ok()) {
                return vec![b];
            }
        }
        self.replace.iter().fold(token.to_string(), |t, (from, to)| t.replace(from, to)).into_bytes()
    }
}

/// Printable bytes stand for themselves, the others for letters from U+0100 on.
pub(super) fn letters() -> HashMap<char, u8> {
    let mut next = 0x100;
    (0..=255u8)
        .filter_map(|b| {
            let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
            let code = if printable { u32::from(b) } else { next };
            next += u32::from(!printable);
            char::from_u32(code).map(|c| (c, b))
        })
        .collect()
}

/// Every token of `tokenizer` by its bytes. Special ones, and markers such as
/// `<think>`, are kept apart so that no text can contain them.
pub(super) fn trie(tokenizer: &LlmTokenizer, end: &[TokenId]) -> Result<TokTrie> {
    let decoding = Decoding::of(&tokenizer.decoder()?)?;
    let (vocab, added) = (tokenizer.vocab(), tokenizer.added());
    let size = vocab.values().chain(added.keys()).max().map_or(0, |id| *id as usize + 1);
    // Ids are the model file's; a wild one must not take all memory.
    ensure!(size > 0 && size <= 1 << 24, "a vocabulary of {size} tokens cannot be used");
    let mut words = vec![Vec::new(); size];
    for (text, id) in &vocab {
        words[*id as usize] = decoding.bytes(text);
    }
    for (id, (text, special)) in &added {
        let marker = text.starts_with('<') && text.ends_with('>') && !text.contains(char::is_whitespace);
        words[*id as usize] = if *special || marker { special_name(text) } else { text.as_bytes().to_vec() };
    }
    let mut ends: Vec<TokenId> = end.to_vec();
    ends.extend(END_TOKENS.iter().filter_map(|t| tokenizer.token_to_id(t)));
    ends.retain(|t| (*t as usize) < size);
    ends.dedup();
    for &t in &ends {
        // An end token may be listed as an ordinary one.
        if words[t as usize].first() != Some(&TokTrie::SPECIAL_TOKEN_MARKER) {
            words[t as usize] = special_name(&format!("<end-{t}>"));
        }
    }
    let longest = words.iter().map(Vec::len).max().unwrap_or(0);
    ensure!(longest < 1 << 16, "a token of {longest} bytes cannot be used");
    let info = TokRxInfo::new(size as u32, ends.first().copied().unwrap_or(INVALID_TOKEN));
    let trie = TokTrie::from(&info, &words);
    Ok(if ends.is_empty() { trie } else { trie.with_eos_tokens(&ends) })
}

fn special_name(text: &str) -> Vec<u8> {
    [&[TokTrie::SPECIAL_TOKEN_MARKER], text.as_bytes()].concat()
}
