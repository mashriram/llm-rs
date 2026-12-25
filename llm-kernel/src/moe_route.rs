//! Expert choice as one CUDA kernel: softmax over the router's outputs, the
//! `k` largest and their weights. Composed from tensor ops this takes about
//! six launches per chosen expert, more GPU time than the experts of a small
//! model. No host read, so decode steps stay capturable.

use anyhow::{anyhow, bail, ensure, Result};
use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
use candle_core::{DType, Device, Storage, Tensor};
use std::sync::OnceLock;

/// Most experts per token the kernel picks.
pub const MAX_K: usize = 32;

const SOURCE: &str = r#"
#define NT 128
struct Best { float v; int e; };
__device__ __forceinline__ Best better(Best a, Best b) {
    // The larger value; of equals the lower index.
    return (b.v > a.v || (b.v == a.v && b.e < a.e)) ? b : a;
}
extern "C" __global__ void moe_route(const float* __restrict__ x, unsigned int* __restrict__ ids, float* __restrict__ w,
                                     int n, int k, int norm) {
    __shared__ Best red[NT];
    __shared__ float part[NT];
    __shared__ int chosen[32];
    const float* row = x + (long long)blockIdx.x * n;
    unsigned int* oi = ids + (long long)blockIdx.x * k;
    float* ow = w + (long long)blockIdx.x * k;
    const int t = threadIdx.x;
    float top = 0.f, sum = 1.f, kept = 0.f;
    for (int c = 0; c < k; ++c) {
        Best b = { -INFINITY, 0x7fffffff };
        for (int e = t; e < n; e += NT) {
            bool used = false;
            for (int p = 0; p < c; ++p) used |= chosen[p] == e;
            if (!used) { Best o = { row[e], e }; b = better(b, o); }
        }
        red[t] = b;
        __syncthreads();
        for (int h = NT / 2; h > 0; h >>= 1) { if (t < h) red[t] = better(red[t], red[t + h]); __syncthreads(); }
        if (c == 0) {
            // The first pick is the maximum the softmax is taken against.
            top = red[0].v;
            float s = 0.f;
            for (int e = t; e < n; e += NT) s += __expf(row[e] - top);
            part[t] = s;
            __syncthreads();
            for (int h = NT / 2; h > 0; h >>= 1) { if (t < h) part[t] += part[t + h]; __syncthreads(); }
            sum = part[0];
        }
        // Nothing compares above -inf when a row is all NaN: name a real
        // expert, so that the lookup stays in bounds and the NaN shows.
        if (t == 0 && red[0].e >= n) red[0].e = c;
        __syncthreads();
        const float p = __expf(red[0].v - top) / sum;
        kept += p;
        if (t == 0) { chosen[c] = red[0].e; oi[c] = (unsigned int)red[0].e; ow[c] = p; }
        __syncthreads();
    }
    if (norm && t < k) ow[t] /= kept + 1e-9f;
}
"#;

/// Whether the kernel applies to `logits` for `k` picks.
pub fn supports(logits: &Tensor, k: usize) -> bool {
    matches!(logits.device(), Device::Cuda(_)) && (1..=MAX_K).contains(&k) && crate::fused_delta::nvrtc_available()
}

/// `(ids [T, k] u32, weights [T, k] f32)` of F32 router outputs `[T, E]`.
pub fn forward(logits: &Tensor, k: usize, norm_topk_prob: bool) -> Result<(Tensor, Tensor)> {
    static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    let (t, n) = logits.dims2()?;
    ensure!(logits.dtype() == DType::F32 && t > 0 && (1..=MAX_K.min(n)).contains(&k), "moe_route: {:?}, k {k}", logits);
    let logits = logits.contiguous()?;
    let Device::Cuda(cd) = logits.device() else { bail!("moe_route: CUDA tensor expected") };
    let ptx = PTX
        .get_or_init(|| {
            let src = format!("#define INFINITY __int_as_float(0x7f800000)\n{SOURCE}");
            candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(src).map(|p| p.to_src()).map_err(|e| format!("{e:?}"))
        })
        .as_ref()
        .map_err(|e| anyhow!("NVRTC compile of moe_route failed: {e}"))?;
    let func = cd.get_or_load_custom_func("moe_route", "llm_moe_route", ptx)?;
    // SAFETY: the kernel launched below writes every element of both.
    let (ids, w) = unsafe {
        (Tensor::empty((t, k), DType::U32, logits.device())?, Tensor::empty((t, k), DType::F32, logits.device())?)
    };
    {
        fn v<'a, T: candle_core::cuda_backend::CudaDType>(s: &'a Storage, l: &candle_core::Layout) -> Result<CudaView<'a, T>> {
            let Storage::Cuda(c) = s else { bail!("moe_route: CUDA storage expected") };
            Ok(c.as_cuda_slice::<T>()?.slice(l.start_offset()..))
        }
        let (xs, is, ws) = (logits.storage_and_layout(), ids.storage_and_layout(), w.storage_and_layout());
        let (xv, iv, wv) = (v::<f32>(&xs.0, xs.1)?, v::<u32>(&is.0, is.1)?, v::<f32>(&ws.0, ws.1)?);
        let (ni, ki, norm) = (n as i32, k as i32, norm_topk_prob as i32);
        let cfg = LaunchConfig { grid_dim: (t as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let mut b = func.builder();
        b.arg(&xv).arg(&iv).arg(&wv).arg(&ni).arg(&ki).arg(&norm);
        // SAFETY: args match `moe_route`; x holds t*n values, both outputs
        // t*k, and k <= min(32, n) (checked above).
        unsafe { b.launch(cfg) }.map_err(|e| anyhow!("moe_route launch: {e:?}"))?;
    }
    Ok((ids, w))
}
