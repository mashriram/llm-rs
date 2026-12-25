//! Debug aid: run the vision encoder on one image and dump the preprocessed
//! pixels and the encoder+projector output as raw little-endian f32, so they
//! can be diffed against an independent reference implementation.
//!
//!   cargo run --release --example dump_vision -- <mmproj.gguf> <image> <out_prefix>
use anyhow::{Context, Result};
use candle_core::{DType, Device};
use llm_core::backends::vision::{decode_image, image_tensor, VisionEncoder};
use llm_core::types::MediaSource;
use std::io::Write;

fn dump(path: &str, t: &candle_core::Tensor) -> Result<()> {
    let v: Vec<f32> = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let mut f = std::fs::File::create(path).with_context(|| path.to_string())?;
    for x in v {
        f.write_all(&x.to_le_bytes())?;
    }
    println!("{path}: {:?}", t.dims());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (mmproj, image, out) = match args.as_slice() {
        [_, a, b, c] => (a, b, c),
        _ => anyhow::bail!("usage: dump_vision <mmproj.gguf> <image> <out_prefix>"),
    };
    let dev = Device::Cpu;
    let enc = VisionEncoder::load(std::path::Path::new(mmproj), &dev)?;
    let src = MediaSource::Path(image.into());
    let img = decode_image(&src)?;
    let size = match enc.native {
        Some(native) => native.target(img.width() as usize, img.height() as usize),
        None => (enc.image_size, enc.image_size),
    };
    let px = image_tensor(&img, size, enc.image_mean, enc.image_std, &dev)?;
    dump(&format!("{out}.pixels.f32"), &px)?;
    let emb = enc.encode(&px)?;
    dump(&format!("{out}.embeds.f32"), &emb)?;
    Ok(())
}
