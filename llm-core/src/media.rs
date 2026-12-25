//! Request-time media validation, run by front-ends (HTTP server, CLI) BEFORE
//! a request is queued.
//!
//! A backend forward pass fails as a whole batch, so a single client's
//! undecodable image or mis-sized placeholder run must be rejected here, at
//! the edge, instead of aborting every other concurrent request mid-step.
//! The placeholder check reuses the exact index logic the backend splices
//! with, so "passes here" means "splices there".

use anyhow::{anyhow, Context, Result};

use crate::types::{MediaInputs, MediaSource, ModelMeta};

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
    let accepts = |n: Option<usize>, kind: &str| {
        n.ok_or_else(|| anyhow!("this model does not accept {kind} input (no {kind} encoder loaded)"))
    };
    let mut tokens = MediaTokens::default();
    for (k, src) in media.images.iter().enumerate() {
        let decoded = match src {
            MediaSource::Path(p) => image::ImageReader::open(p)
                .with_context(|| format!("image #{k}: cannot open {}", p.display()))?
                .with_guessed_format()?
                .decode(),
            MediaSource::Bytes(b) => image::ImageReader::new(std::io::Cursor::new(&b[..]))
                .with_guessed_format()?
                .decode(),
        };
        decoded.map_err(|e| anyhow!("image #{k} ({}) could not be decoded: {e}", src.describe()))?;
        tokens.images.push(accepts(meta.image_token_count, "image")?);
    }
    for (k, src) in media.audio.iter().enumerate() {
        let pcm = crate::backends::audio::decode_pcm(src)
            .map_err(|e| anyhow!("audio #{k} ({}) could not be decoded: {e:#}", src.describe()))?;
        let fixed = accepts(meta.audio_token_count, "audio")?;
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
