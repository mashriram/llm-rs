//! Files that accompany a model: EOS ids from tokenizer data, the
//! multimodal projector (mmproj) next to a GGUF, and a synthetic audio clip
//! used to warm the audio encoder.

use std::path::Path;

/// Best-effort EOS token id resolution from a GGUF file's `tokenizer.ggml.tokens`
/// vocabulary array, tried only when the explicit `tokenizer.ggml.eos_token_id`
/// metadata key is absent. GGUF's tokens array is index-addressed by token id,
/// so a candidate string's array position IS its token id.
/// Finds EVERY candidate string present in this vocabulary, not just the
/// first match - a real checkpoint's chat-template turn-end token is often
/// a SEPARATE valid stop id from its primary EOS (see `eos_token_ids`'s own
/// doc comment on why checking only one is a real, confirmed bug).
pub(super) fn find_eos_in_gguf_tokens(
    metadata: &std::collections::HashMap<String, candle_core::quantized::gguf_file::Value>,
    candidates: &[&str],
) -> Vec<u32> {
    let mut found = Vec::new();
    if let Some(candle_core::quantized::gguf_file::Value::Array(arr)) = metadata.get("tokenizer.ggml.tokens") {
        for cand in candidates {
            if let Some(idx) = arr.iter().position(
                |v| matches!(v, candle_core::quantized::gguf_file::Value::String(s) if s == cand)
            ) {
                found.push(idx as u32);
            }
        }
    }
    found
}

/// Best-effort EOS token id resolution from a HF model directory's
/// `tokenizer_config.json` (`added_tokens_decoder`) or `tokenizer.json`
/// (`added_tokens`), tried only when `config.json`'s `eos_token_id` is absent.
/// Finds EVERY candidate string present across these files, not just the
/// first match - see `find_eos_in_gguf_tokens`'s doc comment for why.
pub(super) fn find_eos_in_hf_tokenizer_files(model_dir: &Path, candidates: &[&str]) -> Vec<u32> {
    let mut found = Vec::new();
    for fname in ["tokenizer_config.json", "tokenizer.json"] {
        let Ok(contents) = std::fs::read_to_string(model_dir.join(fname)) else { continue };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&contents) else { continue };

        if let Some(decoder) = v.get("added_tokens_decoder").and_then(|d| d.as_object()) {
            for (id_str, tok) in decoder {
                if let Some(content) = tok.get("content").and_then(|c| c.as_str()) {
                    if candidates.contains(&content) {
                        if let Ok(id) = id_str.parse::<u32>() {
                            found.push(id);
                        }
                    }
                }
            }
        }
        if let Some(arr) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for tok in arr {
                if let Some(content) = tok.get("content").and_then(|c| c.as_str()) {
                    if candidates.contains(&content) {
                        if let Some(id) = tok.get("id").and_then(|i| i.as_u64()) {
                            found.push(id as u32);
                        }
                    }
                }
            }
        }
    }
    found
}

/// Model-agnostic mmproj (multimodal projector) file discovery for a GGUF base
/// model path: strips the base model's extension/quantization-tag suffix and
/// tries a handful of common mmproj filename patterns, falling back to a
/// same-directory scan for any `*mmproj*.gguf` file. Returns `None` if nothing
/// is found (callers decide their own fallback — e.g. some fall back to the
/// base model path itself, on the assumption the vision/audio tower may be
/// embedded in the same GGUF file; others just skip the encoder).
///
/// Previously this ~50-line block was duplicated 3 times (once each for
/// mmproj-metadata merging, VisionEncoder loading, and AudioEncoder loading) —
/// factored into this single helper so the discovery logic can't drift.
pub(super) fn find_mmproj_path(base_path: &Path) -> Option<std::path::PathBuf> {
    let base = base_path.to_string_lossy();
    // Strip any quantisation suffix (e.g. .Q4_K_M, .Q8_0, .BF16, .F16) and the
    // .gguf extension to get the base model name stem.
    let stem = if let Some(pos) = base.rfind('.') {
        let without_ext = &base[..pos]; // remove .gguf
        if let Some(q_pos) = without_ext.rfind('.') {
            without_ext[..q_pos].to_string()
        } else {
            without_ext.to_string()
        }
    } else {
        base.to_string()
    };
    let suffixes = [
        "-mmproj-f16.gguf",
        ".mmproj.gguf",
        "-mmproj.gguf",
        ".BF16-mmproj.gguf",
        "-mmproj-f32.gguf",
    ];
    for suffix in &suffixes {
        let candidate = format!("{}{}", stem, suffix);
        if std::path::Path::new(&candidate).exists() {
            return Some(std::path::PathBuf::from(candidate));
        }
    }
    // Fall back to a same-directory scan for any file matching `*<stem_prefix>*mmproj*.gguf`.
    let model_file_stem = base_path.file_stem()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let model_prefix = model_file_stem.split('-').next().unwrap_or(&model_file_stem);

    if let Some(parent) = base_path.parent() {
        if let Ok(entries) = std::fs::read_dir(parent) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() {
                    let name = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
                    if name.contains("mmproj") && name.ends_with(".gguf") && (name.contains(model_prefix) || model_file_stem.contains(name.split('-').next().unwrap_or(""))) {
                        return Some(p);
                    }
                }
            }
        }
        // HF GGUF repos commonly ship a bare `mmproj-<dtype>.gguf` next to the
        // model (one projector per folder). Prefer the highest-precision
        // half/full format, deterministically.
        if let Ok(entries) = std::fs::read_dir(parent) {
            let rank = |n: &str| -> u8 {
                if n.contains("f16") && !n.contains("bf16") { 0 } else if n.contains("bf16") { 1 } else if n.contains("f32") { 2 } else { 3 }
            };
            let mut cands: Vec<(u8, String, std::path::PathBuf)> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .filter_map(|p| {
                    let n = p.file_name()?.to_string_lossy().to_lowercase();
                    (n.starts_with("mmproj") && n.ends_with(".gguf")).then(|| (rank(&n), n, p))
                })
                .collect();
            cands.sort();
            if let Some((_, _, p)) = cands.into_iter().next() {
                return Some(p);
            }
        }
    }
    None
}

/// A mono 16-bit PCM WAV of `samples` zero samples at 16 kHz, used only to
/// probe the audio encoder's output length at load time.
pub(super) fn silent_wav_16k(samples: u32) -> Vec<u8> {
    let data_len = samples * 2;
    let mut w = Vec::with_capacity(44 + data_len as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data_len).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    w.extend_from_slice(&1u16.to_le_bytes()); // PCM
    w.extend_from_slice(&1u16.to_le_bytes()); // mono
    w.extend_from_slice(&16_000u32.to_le_bytes()); // sample rate
    w.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    w.extend_from_slice(&2u16.to_le_bytes()); // block align
    w.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data_len.to_le_bytes());
    w.resize(44 + data_len as usize, 0);
    w
}
