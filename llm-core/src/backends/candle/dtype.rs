//! Compute dtype selection helpers.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

/// The half dtype an F32-expanded tensor came from: BF16 or F16 if every
/// value round-trips exactly (e.g. a GGUF F16 tensor candle widened to F32),
/// else `fallback` for genuinely F32 data.
pub(super) fn native_half_dtype(t: &Tensor, fallback: DType) -> Result<DType> {
    for dt in [DType::F16, DType::BF16] {
        let back = t.to_dtype(dt)?.to_dtype(DType::F32)?;
        let exact = back.eq(t)?.to_dtype(DType::F32)?.min_all()?.to_scalar::<f32>()? == 1.0;
        if exact {
            return Ok(dt);
        }
    }
    Ok(fallback)
}

pub(super) fn is_float_dtype(d: DType) -> bool {
    matches!(d, DType::F16 | DType::BF16 | DType::F32)
}

/// BF16 if this device computes a BF16 GEMM correctly, else F32. A real
/// probe, not a device-name table: covers any CUDA arch / Metal GPU.
pub(super) fn probe_bf16_matmul(device: &Device) -> DType {
    let ok = (|| -> Result<bool> {
        let a = Tensor::arange(0f32, 64., device)?.reshape((8, 8))?;
        let want = a.matmul(&a.t()?)?;
        let got = a.to_dtype(DType::BF16)?.matmul(&a.t()?.to_dtype(DType::BF16)?)?.to_dtype(DType::F32)?;
        let scale = want.abs()?.max_all()?.to_scalar::<f32>()?;
        let err = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        Ok(err.is_finite() && err <= 1e-2 * scale)
    })();
    if matches!(ok, Ok(true)) { DType::BF16 } else { DType::F32 }
}
