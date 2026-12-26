//! Request-time media validation, run by front-ends (HTTP server, CLI) BEFORE
//! a request is queued.
//!
//! A backend forward pass fails as a whole batch, so a single client's
//! undecodable image or mis-sized placeholder run must be rejected here, at
//! the edge, instead of aborting every other concurrent request mid-step.
//! The placeholder check reuses the exact index logic the backend splices
//! with, so "passes here" means "splices there".

use anyhow::{anyhow, Context, Result};

use crate::types::{MediaInputs, ModelMeta};

/// Embeddings (= placeholder tokens) of every attached item, in prompt order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MediaTokens {
    pub images: Vec<usize>,
    pub audio: Vec<usize>,
}

/// Fully decode every attached image and audio clip (on the CPU, without
/// touching the model) so corrupt or unsupported files fail fast with a
/// per-request error, and size their placeholder runs.
pub fn inspect(media: &MediaInputs, meta: &ModelMeta) -> Result<MediaTokens> {
    let refused = |kind: &str| anyhow!("this model does not accept {kind} input (no {kind} encoder loaded)");
    let mut tokens = MediaTokens::default();
    for (k, src) in media.images.iter().enumerate() {
        // Asked first: nothing is decoded for a model that cannot use it.
        let sizing = meta.image_sizing.ok_or_else(|| refused("image"))?;
        let img = crate::backends::vision::decode_image(src).with_context(|| format!("image #{k}"))?;
        tokens.images.push(sizing.tokens(img.width() as usize, img.height() as usize));
    }
    for (k, src) in media.audio.iter().enumerate() {
        let fixed = meta.audio_token_count.ok_or_else(|| refused("audio"))?;
        let pcm = crate::backends::audio::decode_pcm(src)
            .map_err(|e| anyhow!("audio #{k} ({}) could not be decoded: {e:#}", src.describe()))?;
        tokens.audio.push(if meta.audio_tokens_follow_length {
            match crate::backends::audio::conformer_tokens(pcm.len()) {
                0 => anyhow::bail!("audio #{k} ({}) is too short ({} ms)", src.describe(), pcm.len() / 16),
                n => n,
            }
        } else {
            fixed
        });
    }
    Ok(tokens)
}

/// Check that `prompt_tokens` carries one correctly sized placeholder run per
/// attached image/audio item, in order.
pub fn check_placeholders(prompt_tokens: &[u32], media: &MediaTokens) -> Result<()> {
    let n_tokens = prompt_tokens.len() as u32;
    for (kind, items) in [("image", &media.images), ("audio", &media.audio)] {
        if !items.is_empty() {
            crate::backends::multimodal::locate_placeholders(prompt_tokens, &[0, n_tokens], &[(0, items.clone())], kind)?;
        }
    }
    Ok(())
}
