//! Image and audio towers against transformers' own embeddings.
//!
//! `tests/reference/gemma4_media*` hold tiny random-weight towers made by
//! `scripts/gen_reference_models.py --media`.

use anyhow::{anyhow, Result};
use candle_core::{Device, Tensor};
use llm_core::backends::{audio::AudioEncoder, vision::VisionEncoder};
use std::collections::HashMap;
use std::path::PathBuf;

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference").join(name)
}

fn expected() -> Result<HashMap<String, Tensor>> {
    Ok(candle_core::safetensors::load(dir("gemma4_media").join("expected.safetensors"), &Device::Cpu)?)
}

fn get<'a>(all: &'a HashMap<String, Tensor>, name: &str) -> Result<&'a Tensor> {
    all.get(name).ok_or_else(|| anyhow!("{name} missing"))
}

fn assert_close(what: &str, got: &Tensor, want: &Tensor) -> Result<()> {
    assert_eq!(got.dims(), want.dims(), "{what}");
    let worst = (got - want)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    println!("{what}: {worst:.1e}");
    assert!(worst < 1e-3, "{what}: off by {worst}");
    Ok(())
}

#[test]
fn audio_matches_transformers_from_either_naming() -> Result<()> {
    let e = expected()?;
    let valid = usize::try_from(get(&e, "valid")?.to_vec1::<i64>()?[0])?;
    for name in ["gemma4_media", "gemma4_media_gguf_names"] {
        let got = AudioEncoder::load(&dir(name).join("model.safetensors"), &Device::Cpu)?.encode(get(&e, "mel")?, valid)?;
        assert_close(name, &got, get(&e, "sound")?)?;
    }
    Ok(())
}

#[test]
fn images_match_transformers_from_the_original_names() -> Result<()> {
    let e = expected()?;
    let got = VisionEncoder::load(&dir("gemma4_media").join("model.safetensors"), &Device::Cpu)?.encode(get(&e, "image")?)?;
    assert_close("image", &got, get(&e, "picture")?)
}
