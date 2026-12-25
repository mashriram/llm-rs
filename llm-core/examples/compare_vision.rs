//! Compares the vision encoder with a reference implementation's output.
//!
//!   compare_vision <checkpoint> <in.safetensors: img [1,3,h,w] in 0..1> <out.safetensors: out [tokens, dim]>
use anyhow::{Context, Result};
use candle_core::{DType, Device};
use llm_core::backends::vision::VisionEncoder;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, input, want] = args.as_slice() else {
        anyhow::bail!("usage: compare_vision <checkpoint> <in.safetensors> <out.safetensors>");
    };
    let dev = Device::Cpu;
    let enc = VisionEncoder::load(std::path::Path::new(model), &dev)?;
    let load = |p: &str, n: &str| -> Result<_> {
        candle_core::safetensors::load(p, &dev)?.remove(n).with_context(|| format!("{p}: no tensor {n}"))
    };
    let (mean, std) = (enc.image_mean[0] as f64, enc.image_std[0] as f64);
    let px = ((load(input, "img")?.to_dtype(DType::F32)? - mean)? / std)?;
    let got = enc.encode(&px)?.squeeze(0)?.to_dtype(DType::F32)?;
    let want = load(want, "out")?;
    let rms = |t: &candle_core::Tensor| -> Result<f32> { Ok(t.sqr()?.mean_all()?.to_scalar::<f32>()?.sqrt()) };
    println!("{:?} vs {:?}: rms difference {:.5}, rms of reference {:.5}", got.dims(), want.dims(), rms(&(&got - &want)?)?, rms(&want)?);
    Ok(())
}
