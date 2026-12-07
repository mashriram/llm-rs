//! Image/audio inputs in chat requests: extraction from the request body
//! and expansion of `<image>`/`<audio>` markers into placeholder tokens.

use llm_core::tokenizer::LlmTokenizer;
use llm_core::types::ModelMeta;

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

/// Replace each `<image>` / `<audio>` marker in a rendered prompt with the
/// model's real placeholder run, sized from the encoder's MEASURED output
/// length (`ModelMeta::image_token_count` / `audio_token_count`). The number
/// of markers must equal the number of attached items of that kind.
pub fn expand_media_placeholders(
    prompt: &str,
    tokenizer: &LlmTokenizer,
    meta: &ModelMeta,
    n_images: usize,
    n_audio: usize,
) -> anyhow::Result<String> {
    let mut out = prompt.to_string();
    let specs: [(&str, &str, usize, Option<usize>, &[&'static str], &[(&'static str, &'static str)]); 2] = [
        (
            "image",
            "<image>",
            n_images,
            meta.image_token_count,
            &["<|image_pad|>", "<|image|>", "<image>", "<image_soft_token>"],
            &[("<|vision_start|>", "<|vision_end|>"), ("<|image>", "<image|>"), ("<start_of_image>", "<end_of_image>")],
        ),
        (
            "audio",
            "<audio>",
            n_audio,
            meta.audio_token_count,
            &["<|audio_pad|>", "<|AUDIO|>", "<|audio|>", "<audio>", "<audio_soft_token>"],
            &[("<|audio>", "<audio|>"), ("<|audio_bos|>", "<|audio_eos|>"), ("<start_of_audio>", "<end_of_audio>")],
        ),
    ];
    for (kind, marker, items, per_item, pads, wrappers) in specs {
        let markers = out.matches(marker).count();
        if markers != items {
            anyhow::bail!(
                "prompt has {markers} {marker} marker(s) but {items} {kind}(s) were attached; \
                 they must match one-to-one"
            );
        }
        if items == 0 {
            continue;
        }
        let n = per_item.ok_or_else(|| {
            anyhow::anyhow!("this model does not accept {kind} input (no {kind} encoder loaded)")
        })?;
        let (pad, wrap) = media_tokens(tokenizer, pads, wrappers, kind)?;
        let run = pad.repeat(n);
        let replacement = match wrap {
            Some((a, b)) => format!("{a}{run}{b}"),
            None => run,
        };
        // Split-and-join (not `replace`): the replacement may itself contain
        // the marker text (e.g. Granite's pad token IS `<image>`).
        out = out.split(marker).collect::<Vec<_>>().join(&replacement);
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
