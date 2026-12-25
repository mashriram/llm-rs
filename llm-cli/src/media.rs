//! Image/audio inputs in chat requests: extraction from the request body
//! and expansion of their markers into placeholder tokens.

use llm_core::tokenizer::LlmTokenizer;
use llm_core::media::MediaTokens;

/// Stand in a message for an attached image or clip until the prompt is built.
/// Of private-use characters, so that text about `<image>` tags is only text.
pub const IMAGE_MARKER: &str = "\u{E000}image\u{E001}";
pub const AUDIO_MARKER: &str = "\u{E000}audio\u{E001}";

/// Pick the tokenizer's single-token placeholder (and optional start/end
/// wrapper tokens) for one media kind. Candidates are tried in order; the
/// first that exists as ONE vocabulary entry wins. No string fallback: a pad
/// that tokenizes into several pieces can never form the identical-token run
/// the backend splices into, so that is an explicit error instead.
fn media_tokens(
    tokenizer: &LlmTokenizer,
    pads: &[&'static str],
    wrappers: &[(&'static str, &'static str)],
    kind: &str,
) -> anyhow::Result<(&'static str, Option<(&'static str, &'static str)>)> {
    let pad = pads
        .iter()
        .copied()
        .find(|t| tokenizer.token_to_id(t).is_some())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "tokenizer has no single-token {kind} placeholder (looked for {pads:?}); \
                 cannot build a {kind} prompt for this model"
            )
        })?;
    let wrap = wrappers
        .iter()
        .copied()
        .find(|(a, b)| a != &pad && tokenizer.token_to_id(a).is_some() && tokenizer.token_to_id(b).is_some());
    Ok((pad, wrap))
}

/// Replace each [`IMAGE_MARKER`] / [`AUDIO_MARKER`] in a rendered prompt with the
/// model's real placeholder run, one per attached item and as long as that
/// item has embeddings (`llm_core::media::inspect`). The number of markers
/// must equal the number of attached items of that kind.
pub fn expand_media_placeholders(
    prompt: &str,
    tokenizer: &LlmTokenizer,
    media: &MediaTokens,
) -> anyhow::Result<String> {
    let mut out = prompt.to_string();
    let specs: [(&str, &str, &[usize], &[&'static str], &[(&'static str, &'static str)]); 2] = [
        (
            "image",
            IMAGE_MARKER,
            &media.images,
            &["<|image_pad|>", "<|image|>", "<image>", "<image_soft_token>"],
            &[("<|vision_start|>", "<|vision_end|>"), ("<|image>", "<image|>"), ("<start_of_image>", "<end_of_image>")],
        ),
        (
            "audio",
            AUDIO_MARKER,
            &media.audio,
            &["<|audio_pad|>", "<|AUDIO|>", "<|audio|>", "<audio>", "<audio_soft_token>"],
            &[("<|audio>", "<audio|>"), ("<|audio_bos|>", "<|audio_eos|>"), ("<start_of_audio>", "<end_of_audio>")],
        ),
    ];
    for (kind, marker, items, pads, wrappers) in specs {
        let markers = out.matches(marker).count();
        if markers != items.len() {
            anyhow::bail!(
                "the prompt has a place for {markers} {kind}(s) but {} were attached; \
                 they must match one-to-one",
                items.len()
            );
        }
        if items.is_empty() {
            continue;
        }
        let (pad, wrap) = media_tokens(tokenizer, pads, wrappers, kind)?;
        let (open, close) = wrap.unwrap_or(("", ""));
        let mut parts = out.split(marker);
        let mut expanded = parts.next().unwrap_or_default().to_string();
        for (part, &n) in parts.zip(items) {
            expanded.push_str(open);
            expanded.push_str(&pad.repeat(n));
            expanded.push_str(close);
            expanded.push_str(part);
        }
        out = expanded;
    }
    Ok(out)
}

/// Pull image/audio payloads out of an OpenAI-style request body, in prompt
/// order. Only inline base64 is accepted: fetching remote URLs (SSRF) or
/// reading server-side paths (arbitrary file read) on behalf of a client is
/// deliberately unsupported.
pub fn extract_request_media(body: &serde_json::Value) -> anyhow::Result<llm_core::types::MediaInputs> {
    use base64::Engine as _;
    use llm_core::types::{MediaInputs, MediaSource};
    let b64 = |data: &str, what: &str| -> anyhow::Result<MediaSource> {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(data.trim())
            .map_err(|e| anyhow::anyhow!("{what}: invalid base64 ({e})"))?;
        Ok(MediaSource::Bytes(bytes.into()))
    };
    let mut media = MediaInputs::default();
    let Some(messages) = body.get("messages").and_then(|m| m.as_array()) else {
        return Ok(media);
    };
    for msg in messages {
        let Some(parts) = msg.get("content").and_then(|c| c.as_array()) else { continue };
        for part in parts {
            match part.get("type").and_then(|t| t.as_str()) {
                Some("image_url") | Some("image") => {
                    let url = part
                        .get("image_url")
                        .and_then(|v| v.get("url").or(Some(v)))
                        .or_else(|| part.get("image"))
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| anyhow::anyhow!("image part has no url string"))?;
                    let data = url
                        .strip_prefix("data:")
                        .and_then(|rest| rest.split_once(";base64,"))
                        .map(|(_, d)| d)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "images must be inline base64 `data:<mime>;base64,...` URLs; \
                                 remote and file URLs are not fetched by this server"
                            )
                        })?;
                    media.images.push(b64(data, "image")?);
                }
                Some("input_audio") | Some("audio") => {
                    let data = part
                        .get("input_audio")
                        .and_then(|v| v.get("data"))
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| anyhow::anyhow!("input_audio part needs input_audio.data (base64)"))?;
                    media.audio.push(b64(data, "audio")?);
                }
                _ => {}
            }
        }
    }
    Ok(media)
}
