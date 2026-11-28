//! Unified linear-weight packing & execution helpers.
//!
//! Centralizes quantized `QMatMul` packing (so AWQ, GPTQ, MLX, compressed-tensors
//! W4A16/FP8, and bitsandbytes NF4/FP4 run in compact quantized form in VRAM
//! across CUDA, Metal, and CPU instead of expanding to dense F16/F32).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use anyhow::Result;
use candle_core::{DType, Device, Module, Tensor};
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use parking_lot::Mutex;

/// Pack a dense 2D `[out_features, in_features]` F32 weight tensor into a
/// compact `QMatMul` (`Q4_0` for 4-bit formats, `Q8_0` for 8-bit/FP8 formats)
/// on `device`, returning `(qmatmul, approx_vram_bytes)`.
/// Returns `Ok(None)` when `in_features` is not divisible by the GGML block
/// size (32) so the caller can keep it as a dense tensor.
pub(crate) fn pack_dense_to_qmatmul(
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
    // Quantize on CPU and upload ONLY the compact quantized blocks directly
    // onto `device` via `QTensor::quantize_onto` — avoids ever allocating large
    // transient F32 weight buffers on CUDA (which fragment/exhaust 8 GB VRAM).
    let f32_cpu = if dense_f32.dtype() == DType::F32 && dense_f32.device().is_cpu() {
        dense_f32.contiguous()?
    } else {
        dense_f32.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.contiguous()?
    };
    let qtensor = QTensor::quantize_onto(&f32_cpu, ggml_dtype, device)?;
    let actual_bytes = qtensor.storage_size_in_bytes() as u64;
    let qm = QMatMul::from_qtensor(qtensor)?;
    Ok(Some((qm, actual_bytes)))
}

/// Run a single linear projection `x @ weight^T` using either the compact
/// `qmatmul_cache` (GGUF or re-packed quantized SafeTensors) or a dense weight
/// from `weights`/`local_cache`.
#[allow(dead_code)]
pub(crate) fn forward_linear(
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
        if x_f32.rank() == 3 {
            let (b, m, k) = x_f32.dims3()?;
            let y = qm.forward(&x_f32.reshape((b * m, k))?)?;
            let n = y.dim(1)?;
            Ok(y.reshape((b, m, n))?)
        } else {
            Ok(qm.forward(&x_f32)?)
        }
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
