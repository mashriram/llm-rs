//! Unified linear-weight packing & execution helpers.
//!
//! Centralizes quantized `QMatMul` packing (so AWQ, GPTQ, MLX, compressed-tensors
//! W4A16/FP8, and bitsandbytes NF4/FP4 run in compact quantized form in VRAM
//! across CUDA, Metal, and CPU instead of expanding to dense F16/F32).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use parking_lot::Mutex;

/// Pack a dense 2D `[out_features, in_features]` F32 weight tensor into a
/// compact `QMatMul` (`Q4_0` for 4-bit formats, `Q8_0` for 8-bit/FP8 formats)
/// on `device`, returning `(qmatmul, approx_vram_bytes)`.
/// Returns `Ok(None)` when `in_features` is not divisible by the GGML block
/// size (32) so the caller can keep it as a dense tensor.
pub fn pack_dense_to_qmatmul(
    dense_f32: &Tensor,
    ggml_dtype: GgmlDType,
    device: &Device,
) -> Result<Option<(QMatMul, u64)>> {
    if dense_f32.rank() != 2 {
        return Ok(None);
    }
    let (_out_features, in_features) = dense_f32.dims2()?;
    if in_features == 0 || in_features % 32 != 0 {
        return Ok(None);
    }
    // Quantize on the CPU and upload only the blocks: a large F32 copy on the
    // device would fragment or exhaust its memory.
    let Some(host) = quantize_dense(&dense_f32.to_device(&Device::Cpu)?, ggml_dtype)? else { return Ok(None) };
    let q = to_device(host, device)?;
    let bytes = q.storage_size_in_bytes() as u64;
    Ok(Some((QMatMul::from_qtensor(q)?, bytes)))
}

/// A host tensor's blocks on `device`, unchanged.
pub fn to_device(q: QTensor, device: &Device) -> Result<QTensor> {
    if device.is_cpu() {
        return Ok(q);
    }
    Ok(QTensor::new(QStorage::from_data(q.data()?, device, q.dtype())?, q.shape())?)
}

/// The host half of [`pack_dense_to_qmatmul`]: the blocks on the CPU, or
/// `None` when the width is not whole blocks.
pub fn quantize_dense(dense: &Tensor, dt: GgmlDType) -> Result<Option<QTensor>> {
    if dense.rank() != 2 || dense.dim(1)? == 0 || dense.dim(1)? % dt.block_size() != 0 {
        return Ok(None);
    }
    // Rows are quantized independently: large weights in parts, on several
    // threads, each widened to F32 only while it is worked on.
    const PART: usize = 4 << 20;
    let (rows, cols) = dense.dims2()?;
    let per = (PART / cols).max(1);
    let one = |start: usize| -> Result<QTensor> {
        // `QTensor::quantize` reads from the start of the storage, whatever
        // the tensor's offset: give it a copy of its own.
        let part = dense.narrow(0, start, per.min(rows - start))?;
        Ok(QTensor::quantize(&part.to_dtype(DType::F32)?.force_contiguous()?, dt)?)
    };
    if rows <= per {
        return Ok(Some(one(0)?));
    }
    let starts: Vec<usize> = (0..rows).step_by(per).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
    let share = starts.len().div_ceil(threads);
    let parts: Vec<Result<Vec<QTensor>>> = std::thread::scope(|s| {
        let work: Vec<_> = starts.chunks(share).map(|c| s.spawn(|| c.iter().map(|&r| one(r)).collect::<Result<Vec<_>>>())).collect();
        work.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("a quantization thread stopped early")))).collect()
    });
    let mut bytes = Vec::with_capacity(rows * (cols / dt.block_size()) * dt.type_size());
    for part in parts {
        for q in part? {
            bytes.extend_from_slice(&q.data()?);
        }
    }
    Ok(Some(QTensor::new(QStorage::from_data(bytes.into(), &Device::Cpu, dt)?, (rows, cols))?))
}

/// Run a single linear projection `x @ weight^T` using either the compact
/// `qmatmul_cache` (GGUF or re-packed quantized SafeTensors) or a dense weight
/// from `weights`/`local_cache`.
#[allow(dead_code)]
pub fn forward_linear(
    x: &Tensor,
    weight_name: &str,
    explicit_dequantize: bool,
    qmatmul_cache: &Mutex<HashMap<String, Arc<QMatMul>>>,
    pretransposed_weights: &HashSet<String>,
    get_dense: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    let qm_opt = if explicit_dequantize {
        None
    } else {
        qmatmul_cache.lock().get(weight_name).cloned()
    };
    if let Some(qm) = qm_opt {
        let x_f32 = if x.dtype() != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        crate::moe::qmatmul_forward_any(&qm, &x_f32)
    } else {
        let x_f32 = if x.dtype() != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        let w = get_dense()?.to_device(x.device())?;
        let w_f32 = if w.dtype() != DType::F32 {
            w.to_dtype(DType::F32)?
        } else {
            w
        };
        let w_final = if pretransposed_weights.contains(weight_name) {
            w_f32
        } else {
            let last_dim = x_f32.dim(x_f32.rank() - 1)?;
            if w_f32.rank() == 2 && last_dim == w_f32.dim(1)? {
                w_f32.transpose(0, 1)?.contiguous()?
            } else {
                w_f32
            }
        };
        if x_f32.rank() == 3 {
            let (b, m, k) = x_f32.dims3()?;
            let y = x_f32.reshape((b * m, k))?.matmul(&w_final)?;
            let n = y.dim(1)?;
            Ok(y.reshape((b, m, n))?)
        } else {
            Ok(x_f32.matmul(&w_final)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_quantized_in_parts_equal_those_quantized_whole() -> Result<()> {
        let w = Tensor::randn(0f32, 1.0, (5000, 2048), &Device::Cpu)?;
        for dt in [GgmlDType::Q4_0, GgmlDType::Q8_0] {
            let parts = quantize_dense(&w, dt)?.ok_or_else(|| anyhow::anyhow!("not quantized"))?;
            assert!(parts.data()? == QTensor::quantize(&w, dt)?.data()?, "{dt:?}");
        }
        assert!(quantize_dense(&Tensor::zeros((4, 33), DType::F32, &Device::Cpu)?, GgmlDType::Q8_0)?.is_none());
        Ok(())
    }
}
