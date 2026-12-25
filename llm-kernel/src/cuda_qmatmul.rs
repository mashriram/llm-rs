//! GGUF matmul on CUDA. The kernels are candle's compiled ones: a vector kernel
//! (MMVQ) for a few rows and a matrix kernel (MMQ) for more. Choosing between
//! them, quantizing the activations and owning the scratch memory happens here,
//! because candle 0.11.1 (and its main branch) gets two things wrong:
//!
//! * Formats with an offset (Q4_0, Q4_1, Q5_0, Q5_1; in the matrix kernel also
//!   Q2_K, Q4_K, Q5_K) need the sum of every activation block. candle sums the
//!   values before rounding while the kernel multiplies the rounded ones, so
//!   rounding errors do not cancel and the result is two to three times as far
//!   off. llama.cpp's matrix quantizer sums the rounded integers, as here.
//! * candle keeps the quantized activations in one growing buffer per device.
//!   A captured CUDA graph keeps its address, which is freed as soon as a
//!   larger matmul grows it (huggingface/candle#4330). Here scratch belongs to
//!   the call, and inside a capture to the graph.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, Result};
use candle_core::cuda_backend::cudarc::driver::{result, sys, DevicePtr, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::DeviceId;
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{CudaDevice, DType, Device, Module, Storage, Tensor, D};
use candle_kernels::ffi;

/// Activations per block of the matrix kernel's input, and its size: the
/// int8 values plus 16 bytes of scales and sums.
const BLOCK: usize = 128;
const BLOCK_BYTES: usize = BLOCK + 16;
/// candle pads weight rows to this many values; the kernel reads as far.
const ROW_PADDING: usize = 512;
/// Largest tile of the matrix kernel.
const TILE: usize = 128;
/// Rows candle's vector kernel takes.
const VECTOR_MAX_ROWS: usize = 8;

/// Activation layouts; the first three as in llama.cpp's `mmq_q8_1_ds_layout`.
#[derive(Clone, Copy)]
enum Layout {
    /// One f32 scale per 32 values.
    D4 = 0,
    /// An f16 scale and an f16 sum per 32 values.
    DS4 = 1,
    /// An f16 scale per 64 values and an f16 sum per 16.
    D2S6 = 2,
    /// The vector kernel's: 32 values after their f16 scale and sum, row by row.
    Vector = 3,
}

/// The integer block sum times the scale is the exact sum of what the kernel
/// multiplies. An all-zero block gets scale 0.
const SOURCE: &str = r#"
__device__ __forceinline__ unsigned short half_bits(float f) {
    unsigned short h;
    asm("{ .reg .f16 t; cvt.rn.f16.f32 t, %1; mov.b16 %0, t; }" : "=h"(h) : "f"(f));
    return h;
}
extern "C" __global__ void quantize_rows(const float* __restrict__ x, char* __restrict__ y, long long k, int rows, int layout, int kblocks) {
    // One 128-value block per thread block, 4 values per thread.
    const long long kb = blockIdx.y, at = kb * 128 + threadIdx.x * 4;
    const float* xr = x + (long long)blockIdx.x * k;
    float v[4];
    float amax = 0.f;
    for (int i = 0; i < 4; ++i) { v[i] = at + i < k ? xr[at + i] : 0.f; amax = fmaxf(amax, fabsf(v[i])); }
    const int per_scale = layout == 2 ? 64 : 32, per_sum = layout == 2 ? 16 : 32;
    for (int o = per_scale / 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    const float inv = amax > 0.f ? 127.f / amax : 0.f, d = amax / 127.f;
    int q[4], sum = 0;
    for (int i = 0; i < 4; ++i) { q[i] = (int)roundf(v[i] * inv); sum += q[i]; }
    for (int o = per_sum / 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    const int iqs = threadIdx.x * 4;
    const unsigned int packed = (q[0] & 255) | (q[1] & 255) << 8 | (q[2] & 255) << 16 | (unsigned int)(q[3] & 255) << 24;
    if (layout == 3) {
        char* b = y + (((long long)blockIdx.x * kblocks + kb) * 4 + iqs / 32) * 36;
        *(unsigned int*)(b + 4 + iqs % 32) = packed;
        if (iqs % 32 == 0) { ((unsigned short*)b)[0] = half_bits(d); ((unsigned short*)b)[1] = half_bits(d * (float)sum); }
        return;
    }
    char* b = y + (kb * rows + blockIdx.x) * 144;
    *(unsigned int*)(b + 16 + iqs) = packed;
    if (layout == 2) {
        unsigned short* h = (unsigned short*)b;
        if (iqs % 16 == 0 && iqs < 96) h[2 + iqs / 16] = half_bits(d * (float)sum);
        if (iqs % 64 == 0) h[iqs / 64] = half_bits(d);
    } else if (iqs % 32 == 0) {
        if (layout == 1) {
            unsigned short* h = (unsigned short*)b;
            h[iqs / 16] = half_bits(d);
            h[iqs / 16 + 1] = half_bits(d * (float)sum);
        } else {
            ((float*)b)[iqs / 32] = d;
        }
    }
}
"#;

type MatrixLaunch = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    i64,
    i64,
    i64,
    i64,
    i64,
    i32,
    i32,
    i64,
    i32,
    *mut c_void,
);
type VectorLaunch =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, i32, i32, *mut c_void);

struct Kernels {
    vector: VectorLaunch,
    matrix: MatrixLaunch,
    /// Activation layout of the matrix kernel.
    layout: Layout,
    /// Fewest rows for which the matrix kernel is faster. The vector kernel's
    /// time grows with every row, the matrix kernel's is flat up to 16; where
    /// they cross depends on how costly the format is to unpack (measured with
    /// `qmatmul_time_by_rows`).
    matrix_from: usize,
}

fn kernels(dt: GgmlDType) -> Option<Kernels> {
    use GgmlDType::*;
    let (vector, matrix, layout, matrix_from): (VectorLaunch, MatrixLaunch, _, _) = match dt {
        Q4_0 => (ffi::launch_mmvq_gguf_q4_0_f32_plain, ffi::launch_mmq_gguf_q4_0, Layout::DS4, 4),
        Q4_1 => (ffi::launch_mmvq_gguf_q4_1_f32_plain, ffi::launch_mmq_gguf_q4_1, Layout::DS4, 4),
        Q5_0 => (ffi::launch_mmvq_gguf_q5_0_f32_plain, ffi::launch_mmq_gguf_q5_0, Layout::D4, 5),
        Q5_1 => (ffi::launch_mmvq_gguf_q5_1_f32_plain, ffi::launch_mmq_gguf_q5_1, Layout::DS4, 4),
        Q8_0 => (ffi::launch_mmvq_gguf_q8_0_f32_plain, ffi::launch_mmq_gguf_q8_0, Layout::D4, 5),
        Q2K => (ffi::launch_mmvq_gguf_q2_k_f32_plain, ffi::launch_mmq_gguf_q2_k, Layout::D2S6, 2),
        Q3K => (ffi::launch_mmvq_gguf_q3_k_f32_plain, ffi::launch_mmq_gguf_q3_k, Layout::D4, 1),
        Q4K => (ffi::launch_mmvq_gguf_q4_k_f32_plain, ffi::launch_mmq_gguf_q4_k, Layout::DS4, 2),
        Q5K => (ffi::launch_mmvq_gguf_q5_k_f32_plain, ffi::launch_mmq_gguf_q5_k, Layout::DS4, 2),
        Q6K => (ffi::launch_mmvq_gguf_q6_k_f32_plain, ffi::launch_mmq_gguf_q6_k, Layout::D4, 3),
        _ => return None,
    };
    Some(Kernels { vector, matrix, layout, matrix_from })
}

/// What the matrix kernel's launcher picks its tile size from.
#[derive(Clone, Copy)]
struct Gpu {
    cc: i32,
    sms: i32,
    shared_bytes: i64,
    warp: i32,
}

fn gpu(dev: &CudaDevice) -> Result<Gpu> {
    static SEEN: OnceLock<Mutex<HashMap<DeviceId, Gpu>>> = OnceLock::new();
    let mut seen = SEEN.get_or_init(Default::default).lock().map_err(|_| anyhow!("GPU info poisoned"))?;
    if let Some(g) = seen.get(&dev.id()) {
        return Ok(*g);
    }
    let cu = dev.cuda_stream().context().cu_device();
    let attr = |a| {
        // SAFETY: `cu` is the device of a live context.
        unsafe { result::device::get_attribute(cu, a) }.map_err(|e| anyhow!("CUDA device attribute: {e:?}"))
    };
    use sys::CUdevice_attribute::*;
    let g = Gpu {
        cc: attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)? * 100
            + attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)? * 10,
        sms: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        shared_bytes: attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as i64,
        warp: attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE)?,
    };
    seen.insert(dev.id(), g);
    Ok(g)
}

fn ptx() -> Result<Arc<str>> {
    static PTX: OnceLock<Mutex<Option<Arc<str>>>> = OnceLock::new();
    let mut p = PTX.get_or_init(Default::default).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
    if let Some(p) = p.as_ref() {
        return Ok(p.clone());
    }
    let src: Arc<str> = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(SOURCE)
        .map_err(|e| anyhow!("NVRTC compile of quantize_rows failed: {e:?}"))?
        .to_src()
        .into();
    *p = Some(src.clone());
    Ok(src)
}

/// `x @ qt^T` over the last dimension of `x`, both on the same CUDA device.
pub(crate) fn forward(qm: &QMatMul, qt: &QTensor, x: &Tensor) -> Result<Tensor> {
    let k = x.dim(D::Minus1)?;
    let rows = x.elem_count() / k.max(1);
    match kernels(qt.dtype()) {
        // Without NVRTC there is no quantizer (reported once by the probe);
        // candle's own kernels still work, less accurately.
        Some(kn) if crate::fused_delta::nvrtc_available() && rows > 0 && qt.rank() == 2 && k % qt.dtype().block_size() == 0 => {
            let matrix = rows >= kn.matrix_from;
            run(&kn, matrix, qt, x)
        }
        _ => Ok(qm.forward(x)?),
    }
}

/// `x @ qt[e]^T` for matrix `e` of a stacked `[E, n, k]` tensor, read where it
/// lies. `None` where only candle's kernels apply, which take whole tensors.
pub(crate) fn forward_part(qt: &QTensor, e: usize, x: &Tensor) -> Result<Option<Tensor>> {
    let (_, n, k) = qt.shape().dims3()?;
    let rows = x.elem_count() / k.max(1);
    match kernels(qt.dtype()) {
        Some(kn) if crate::fused_delta::nvrtc_available() && rows > 0 && k % qt.dtype().block_size() == 0 => {
            Ok(Some(run_part(&kn, rows >= kn.matrix_from, qt, (e, n, k), x)?))
        }
        _ => Ok(None),
    }
}

fn run(kn: &Kernels, matrix: bool, qt: &QTensor, x: &Tensor) -> Result<Tensor> {
    let (n, k) = qt.shape().dims2()?;
    run_part(kn, matrix, qt, (0, n, k), x)
}

/// `x` times the `e`-th `n x k` matrix in `qt`'s storage.
fn run_part(kn: &Kernels, matrix: bool, qt: &QTensor, (e, n, k): (usize, usize, usize), x: &Tensor) -> Result<Tensor> {
    let Device::Cuda(cd) = x.device() else { bail!("CUDA tensor expected") };
    let bytes = n * (k / qt.dtype().block_size()) * qt.dtype().type_size();
    if (e + 1) * bytes > qt.storage_size_in_bytes() {
        bail!("qmatmul: matrix {e} of {n} x {k} lies outside a {:?} tensor", qt.shape());
    }
    let mut dims = x.dims().to_vec();
    if dims.last() != Some(&k) {
        bail!("qmatmul: input {dims:?} does not end in {k}");
    }
    let rows = x.elem_count() / k;
    if !matrix && rows > VECTOR_MAX_ROWS {
        bail!("the vector kernel takes {VECTOR_MAX_ROWS} rows, got {rows}");
    }
    let xf = x.to_dtype(DType::F32)?.contiguous()?;
    let g = gpu(cd)?;
    let quantize = cd.get_or_load_custom_func("quantize_rows", "llm_qmatmul", &ptx()?)?;
    let stream = cd.cuda_stream();
    let blocks = k.next_multiple_of(ROW_PADDING) / BLOCK;
    // The matrix kernel loads whole tiles, up to one past the last row.
    let past = if matrix { TILE } else { 0 };
    // SAFETY: `quantize_rows` writes all blocks of all rows; what lies past
    // them is only loaded, products with it are never stored.
    let scratch = unsafe { cd.alloc::<u8>((rows * blocks + past) * BLOCK_BYTES)? };
    let partial_tiles = if matrix { g.sms.max(1) as usize * TILE * TILE } else { 1 };
    // SAFETY: the matrix kernel writes its partial tiles before adding them up.
    let fixup = unsafe { cd.alloc::<f32>(partial_tiles)? };
    // SAFETY: the kernel writes all rows * n values.
    let out = unsafe { Tensor::empty((rows, n), DType::F32, x.device())? };
    {
        let (xs, os) = (xf.storage_and_layout(), out.storage_and_layout());
        let (Storage::Cuda(xc), Storage::Cuda(oc)) = (&*xs.0, &*os.0) else { bail!("expected CUDA storage") };
        let xv = xc.as_cuda_slice::<f32>()?.slice(xs.1.start_offset()..);
        let ov = oc.as_cuda_slice::<f32>()?.slice(os.1.start_offset()..);
        let layout = if matrix { kn.layout } else { Layout::Vector };
        let (ki, ri, li, bi) = (k as i64, rows as i32, layout as i32, blocks as i32);
        let cfg = LaunchConfig { grid_dim: (rows as u32, blocks as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let mut l = quantize.builder();
        l.arg(&xv).arg(&scratch).arg(&ki).arg(&ri).arg(&li).arg(&bi);
        // SAFETY: args match `quantize_rows`; x holds rows * k values and
        // scratch rows * blocks blocks (the vector layout packs the same
        // values into the same number of bytes).
        unsafe { l.launch(cfg) }.map_err(|e| anyhow!("quantize_rows launch: {e:?}"))?;
        let (sp, _s) = scratch.device_ptr(&stream);
        let (fp, _f) = fixup.device_ptr(&stream);
        let (op, _o) = ov.device_ptr(&stream);
        let (wp, _w) = qt.device_ptr_with_guard(&stream)?;
        let (wp, sp, op) = ((wp as usize + e * bytes) as *const c_void, sp as *const c_void, op as *mut c_void);
        let cu = stream.cu_stream() as *mut c_void;
        // SAFETY: all buffers live on this stream's device with the sizes the
        // kernels expect (weights n x k at a checked offset in the padded
        // storage candle gives them, scratch and fixup as above, output rows x n) and are freed in
        // stream order, after the kernel.
        unsafe {
            if matrix {
                let row_blocks = (k / qt.dtype().block_size()) as i64;
                (kn.matrix)(
                    fp as *mut c_void, wp, sp, op, ki, n as i64, rows as i64, row_blocks, n as i64, g.cc, g.sms,
                    g.shared_bytes, g.warp, cu,
                );
            } else {
                (kn.vector)(wp, sp, op, k as i32, n as i32, bi * (BLOCK / 32) as i32, n as i32, ri, cu);
            }
        }
    }
    if let Some(l) = dims.last_mut() {
        *l = n;
    }
    Ok(out.reshape(dims)?.to_dtype(x.dtype())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QStorage;

    const FORMATS: [GgmlDType; 10] = {
        use GgmlDType::*;
        [Q4K, Q6K, Q8_0, Q4_0, Q5K, Q4_1, Q5_0, Q5_1, Q2K, Q3K]
    };

    /// Rounding activations to int8 costs the same whatever the kernel, the
    /// weight format and the row count: within 25% of what the plain Q8_0
    /// product loses, against the exact product of the dequantized weight.
    #[test]
    fn every_format_and_kernel_is_as_accurate_as_int8_activations_allow() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        let w = Tensor::randn(0f32, 1.0, (384, 1280), &Device::Cpu)?;
        for m in [1usize, 3, 8, 9, 130] {
            let x = Tensor::randn(0f32, 1.0, (1, m, 1280), &dev)?;
            // One scale per 32 values: rms rounding error of the activations
            // times the norm of a weight row.
            let steps = x.reshape(((), 32))?.abs()?.max(1)?.sqr()?.mean_all()?.to_scalar::<f32>()? / (127.0 * 127.0) / 12.0;
            let limit = (steps * 1280.0).sqrt();
            for dt in FORMATS {
                let qt = QTensor::quantize_onto(&w, dt, &dev)?;
                let want = x.squeeze(0)?.matmul(&qt.dequantize(&dev)?.t()?)?;
                let kn = kernels(dt).ok_or_else(|| anyhow!("no kernels for {dt:?}"))?;
                for matrix in [false, true] {
                    if !matrix && m > VECTOR_MAX_ROWS {
                        continue;
                    }
                    let y = run(&kn, matrix, &qt, &x)?;
                    assert_eq!(y.dims(), [1, m, 384]);
                    let rms = (y.squeeze(0)? - &want)?.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
                    println!("{dt:?} rows {m} matrix {matrix}: {:.2} of the expected error", rms / limit);
                    assert!(rms < 1.25 * limit, "{dt:?} rows {m} matrix {matrix}: error {rms}, expected {limit}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn zero_rows_and_offsets_are_handled() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()) };
        let w = Tensor::randn(0f32, 1.0, (64, 256), &Device::Cpu)?;
        let qm = QMatMul::from_qtensor(QTensor::quantize_onto(&w, GgmlDType::Q4K, &dev)?)?;
        let x = Tensor::cat(&[&Tensor::ones((3, 256), DType::F32, &dev)?, &Tensor::zeros((6, 256), DType::F32, &dev)?], 0)?;
        for n in [2, 6] {
            let y = crate::moe::qmatmul_forward_any(&qm, &x.narrow(0, 3, n)?)?;
            assert_eq!(y.abs()?.max_all()?.to_scalar::<f32>()?, 0.0, "{n} zero rows");
        }
        Ok(())
    }

    #[test]
    #[ignore = "measurement"]
    fn qmatmul_time_by_rows() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for dt in FORMATS {
            let kn = kernels(dt).ok_or_else(|| anyhow!("no kernels for {dt:?}"))?;
            for (o, i) in [(4864usize, 1024usize), (9728, 2560)] {
                let w = Tensor::randn(0f32, 1.0, (o, i), &Device::Cpu)?;
                let count = (200_000_000 / (o * i)).clamp(4, 12);
                let bytes = QTensor::quantize(&w, dt)?.data()?.into_owned();
                let qs = (0..count)
                    .map(|_| Ok(QTensor::new(QStorage::from_data((&bytes[..]).into(), &dev, dt)?, (o, i))?))
                    .collect::<Result<Vec<_>>>()?;
                print!("{dt:?} {i}->{o} vector/matrix us:");
                for m in [1usize, 2, 3, 4, 5, 6, 8] {
                    let x = Tensor::randn(0f32, 1.0, (m, i), &dev)?;
                    let mut us = [0f64; 2];
                    for (matrix, us) in [false, true].into_iter().zip(&mut us) {
                        let round = || -> Result<f64> {
                            dev.synchronize()?;
                            let t = std::time::Instant::now();
                            for q in &qs {
                                run(&kn, matrix, q, &x)?;
                            }
                            dev.synchronize()?;
                            Ok(t.elapsed().as_secs_f64() / qs.len() as f64 * 1e6)
                        };
                        let warm = std::time::Instant::now();
                        while warm.elapsed().as_millis() < 120 {
                            round()?;
                        }
                        *us = (0..8).map(|_| round()).collect::<Result<Vec<_>>>()?.into_iter().fold(f64::MAX, f64::min);
                    }
                    print!(" {m}:{:.0}/{:.0}", us[0], us[1]);
                }
                println!();
            }
        }
        Ok(())
    }
}
