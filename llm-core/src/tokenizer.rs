use std::collections::HashSet;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use anyhow::Result;
use tokenizers::Tokenizer;

fn is_gguf(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// The file with the tokenizer of a model: the `tokenizer.json` in its folder,
/// else the GGUF file itself, which holds one too.
pub fn tokenizer_file(model: &Path) -> Result<PathBuf> {
    let folder = if model.is_file() { model.parent().unwrap_or(Path::new("")) } else { model };
    let json = folder.join("tokenizer.json");
    if json.exists() {
        Ok(json)
    } else if model.is_file() && is_gguf(model) {
        Ok(model.to_path_buf())
    } else {
        anyhow::bail!("no tokenizer.json found at {} (next to the model {}); name the model's one explicitly", json.display(), model.display())
    }
}

pub struct LlmTokenizer {
    tokenizer: Tokenizer,
}

impl LlmTokenizer {
    /// Load a tokenizer from a `tokenizer.json` file, or the one inside a GGUF file.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        if is_gguf(path) {
            let map = crate::loader::gguf_map::GgufMap::open(path)?;
            return Self::from_bytes(&crate::loader::gguf_tokenizer::tokenizer_json(&map.content.metadata)?);
        }
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;
        Ok(Self { tokenizer })
    }

    /// Load a tokenizer from raw bytes (JSON data).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let tokenizer = Tokenizer::from_bytes(bytes)
            .map_err(|e| anyhow::anyhow!("Failed to parse tokenizer from bytes: {}", e))?;
        Ok(Self { tokenizer })
    }

    /// Load a tokenizer from a JSON string.
    pub fn from_str(json: &str) -> Result<Self> {
        Self::from_bytes(json.as_bytes())
    }

    /// Encode input text into token IDs.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding = self.tokenizer.encode(text, add_special_tokens)
            .map_err(|e| anyhow::anyhow!("Failed to encode text: {}", e))?;
        Ok(encoding.get_ids().to_vec())
    }

    /// Decode token IDs back into a string.
    pub fn decode(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer.decode(tokens, skip_special_tokens)
            .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {}", e))
    }

    /// Ids of the special tokens, those `decode` can skip, except `keep`.
    pub fn special_ids(&self, keep: &[&str]) -> HashSet<u32> {
        let added = self.tokenizer.get_added_tokens_decoder();
        added.iter().filter(|(_, t)| t.special && !keep.contains(&t.content.as_str())).map(|(id, _)| *id).collect()
    }

    /// Texts of the ordinary tokens.
    pub(crate) fn vocab(&self) -> std::collections::HashMap<String, u32> {
        self.tokenizer.get_vocab(false).into_iter().collect()
    }

    /// By token id: whether it is the same text in `other`.
    pub fn shared_with(&self, other: &Self) -> Vec<bool> {
        let (ours, theirs) = (self.tokenizer.get_vocab(true), other.tokenizer.get_vocab(true));
        let mut shared = vec![false; ours.values().max().map_or(0, |&m| m as usize + 1)];
        for (text, id) in ours {
            shared[id as usize] = theirs.get(&text) == Some(&id);
        }
        shared
    }

    /// Text of each added token, and whether it is a special one.
    pub(crate) fn added(&self) -> std::collections::HashMap<u32, (String, bool)> {
        self.tokenizer.get_added_tokens_decoder().into_iter().map(|(id, t)| (id, (t.content, t.special))).collect()
    }

    /// How tokens turn into text, as `tokenizer.json` describes it.
    pub(crate) fn decoder(&self) -> Result<serde_json::Value> {
        Ok(serde_json::to_value(self.tokenizer.get_decoder())?)
    }

    /// Get the vocabulary size of the tokenizer.
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Get the token ID for a specific token string if it exists in the vocabulary.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }
}

/// Turns the tokens of one answer into text as they come. Decoding them one by
/// one would lose what depends on their neighbours: spaces between words and
/// characters that take several tokens.
pub struct Detokenizer<T: Deref<Target = LlmTokenizer>> {
    tokenizer: T,
    skip: HashSet<u32>,
    ids: Vec<u32>,
    /// `ids[start..shown]` is decoded again with each new token: how a token
    /// reads can depend on the ones before it.
    start: usize,
    shown: usize,
}

impl<T: Deref<Target = LlmTokenizer>> Detokenizer<T> {
    /// `skip`: tokens that leave no text (see [`LlmTokenizer::special_ids`]).
    pub fn new(tokenizer: T, skip: HashSet<u32>) -> Self {
        Self { tokenizer, skip, ids: Vec::new(), start: 0, shown: 0 }
    }

    /// The text that `id` completes; with `last`, also what is incomplete.
    pub fn push(&mut self, id: u32, last: bool) -> String {
        if !self.skip.contains(&id) {
            self.ids.push(id);
        }
        let before = self.tokenizer.decode(&self.ids[self.start..self.shown], false).unwrap_or_default();
        let now = self.tokenizer.decode(&self.ids[self.start..], false).unwrap_or_default();
        // A character can take several tokens; wait for all of them.
        if (now.ends_with('\u{FFFD}') && !last) || now.len() <= before.len() || !now.is_char_boundary(before.len()) {
            return String::new();
        }
        (self.start, self.shown) = (self.shown, self.ids.len());
        now[before.len()..].to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Llama's kind: a word's token carries its space, which `decode` drops at
    /// the start of a text, and bytes without a token of their own.
    #[test]
    fn streamed_tokens_read_like_the_whole_text() -> Result<()> {
        let tokenizer = LlmTokenizer::from_str(
            r#"{"version":"1.0","truncation":null,"padding":null,
                "added_tokens":[{"id":6,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
                "normalizer":null,"pre_tokenizer":null,"post_processor":null,
                "decoder":{"type":"Sequence","decoders":[
                    {"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},
                    {"type":"Strip","content":" ","start":1,"stop":0}]},
                "model":{"type":"BPE","unk_token":null,"byte_fallback":true,"merges":[],
                    "vocab":{"▁Hello":0,"▁world":1,"<0xF0>":2,"<0x9F>":3,"<0x98>":4,"<0x80>":5,"</s>":6}}}"#,
        )?;
        let ids = [0, 1, 2, 3, 4, 5, 1, 6];
        let mut d = Detokenizer::new(&tokenizer, tokenizer.special_ids(&[]));
        let parts: Vec<String> = ids.iter().enumerate().map(|(i, &id)| d.push(id, i + 1 == ids.len())).collect();
        assert_eq!(parts, ["Hello", " world", "", "", "", "😀", " world", ""]);
        assert_eq!(parts.concat(), tokenizer.decode(&ids, true)?);
        Ok(())
    }
}
