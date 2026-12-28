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
/// per-request error, and size their placeholder runs. Stops when they take
/// more than `room` tokens: the rest is then not decoded for nothing.
pub fn inspect(media: &MediaInputs, meta: &ModelMeta, room: usize) -> Result<MediaTokens> {
    let refused = |kind: &str, off: &Option<String>| match off {
        Some(why) => anyhow!("this model's {kind} encoder cannot be used: {why}"),
        None => anyhow!("this model does not accept {kind} input (no {kind} encoder loaded)"),
    };
    let mut tokens = MediaTokens::default();
    let mut used = 0usize;
    let mut fit = |n: usize| {
        used = used.saturating_add(n);
        anyhow::ensure!(used <= room, "the attached images and sound take more than the {room} tokens of the context");
        Ok(n)
    };
    for (k, src) in media.images.iter().enumerate() {
        // Asked first: nothing is decoded for a model that cannot use it.
        let sizing = meta.image_sizing.ok_or_else(|| refused("image", &meta.image_off))?;
        let img = crate::backends::vision::decode_image(src).with_context(|| format!("image #{k}"))?;
        tokens.images.push(fit(sizing.tokens(img.width() as usize, img.height() as usize))?);
    }
    for (k, src) in media.audio.iter().enumerate() {
        let fixed = meta.audio_token_count.ok_or_else(|| refused("audio", &meta.audio_off))?;
        let pcm = crate::backends::audio::decode_pcm(src)
            .map_err(|e| anyhow!("audio #{k} ({}) could not be decoded: {e:#}", src.describe()))?;
        let n = if meta.audio_tokens_follow_length {
            match crate::backends::audio::conformer_tokens(pcm.len()) {
                0 => anyhow::bail!("audio #{k} ({}) is too short ({} ms)", src.describe(), pcm.len() / 16),
                n => n,
            }
        } else {
            fixed
        };
        tokens.audio.push(fit(n)?);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MediaSource;

    #[test]
    fn media_beyond_the_context_is_not_decoded() -> Result<()> {
        let mut wav = Vec::new();
        for part in [&b"RIFF"[..], &(36u32 + 32000).to_le_bytes(), b"WAVEfmt ", &16u32.to_le_bytes(), &1u16.to_le_bytes(), &1u16.to_le_bytes(), &16000u32.to_le_bytes(), &32000u32.to_le_bytes(), &2u16.to_le_bytes(), &16u16.to_le_bytes(), b"data", &32000u32.to_le_bytes(), &[0; 32000]] {
            wav.extend_from_slice(part);
        }
        let mut meta = crate::backend::DummyBackend::new().meta.clone();
        meta.audio_token_count = Some(100);
        meta.audio_tokens_follow_length = false;
        let clip = MediaSource::Bytes(wav.into());
        let mut media = MediaInputs { audio: vec![clip.clone(), clip], ..Default::default() };
        assert_eq!(inspect(&media, &meta, 200)?.audio, [100, 100]);
        // The last one cannot be decoded, and is not reached.
        media.audio.push(MediaSource::Bytes(vec![0u8].into()));
        let e = inspect(&media, &meta, 150).err().map(|e| format!("{e:#}")).unwrap_or_default();
        assert!(e.contains("more than the 150 tokens"), "{e}");
        Ok(())
    }

    #[test]
    fn a_refusal_names_the_encoders_own_problem() -> Result<()> {
        let mut meta = crate::backend::DummyBackend::new().meta.clone();
        let media = MediaInputs { images: vec![MediaSource::Bytes(vec![0u8].into())], ..Default::default() };
        let refusal = |meta: &ModelMeta| inspect(&media, meta, 200).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(refusal(&meta).contains("does not accept image input"));
        meta.image_off = Some("v.patch_embd.weight not found".into());
        assert!(refusal(&meta).contains("v.patch_embd.weight not found"));
        Ok(())
    }
}
