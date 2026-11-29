//! Request-time media validation, run by front-ends (HTTP server, CLI) BEFORE
//! a request is queued.
//!
//! A backend forward pass fails as a whole batch, so a single client's
//! undecodable image or mis-sized placeholder run must be rejected here, at
//! the edge, instead of aborting every other concurrent request mid-step.
//! The placeholder check reuses the exact index logic the backend splices
//! with, so "passes here" means "splices there".

use anyhow::{anyhow, Context, Result};
use candle_core::Device;

use crate::types::{MediaInputs, MediaSource, ModelMeta};

/// Fully decode every attached image and audio clip (on the CPU, without
/// touching the model) so corrupt/unsupported files fail fast with a
/// per-request error.
pub fn decode_check(media: &MediaInputs) -> Result<()> {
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
    }
    for (k, src) in media.audio.iter().enumerate() {
        // Architecture only changes mel parameters, not whether the container
        // and codec decode, so any variant works for this check.
        crate::backends::audio::load_audio(
            src,
            &Device::Cpu,
            crate::backends::audio::AudioArchitecture::Whisper,
        )
        .map_err(|e| anyhow!("audio #{k} ({}) could not be decoded: {e:#}", src.describe()))?;
    }
    Ok(())
}

/// Check that `prompt_tokens` carries one correctly sized placeholder run per
/// attached image/audio item, in order, and that the model accepts that kind
/// of media at all.
pub fn check_placeholders(prompt_tokens: &[u32], media: &MediaInputs, meta: &ModelMeta) -> Result<()> {
    let n_tokens = prompt_tokens.len() as u32;
    for (kind, items, per_item) in [
        ("image", media.images.len(), meta.image_token_count),
        ("audio", media.audio.len(), meta.audio_token_count),
    ] {
        if items == 0 {
            continue;
        }
        let n = per_item.ok_or_else(|| {
            anyhow!("this model does not accept {kind} input (no {kind} encoder loaded)")
        })?;
        crate::backends::multimodal::locate_placeholders(
            prompt_tokens,
            &[0, n_tokens],
            &[(0, vec![n; items])],
            kind,
        )?;
    }
    Ok(())
}
