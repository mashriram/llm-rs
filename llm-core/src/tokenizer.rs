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
    pub fn special_ids(&self, keep: &[&str]) -> std::collections::HashSet<u32> {
        let added = self.tokenizer.get_added_tokens_decoder();
        added.iter().filter(|(_, t)| t.special && !keep.contains(&t.content.as_str())).map(|(id, _)| *id).collect()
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

