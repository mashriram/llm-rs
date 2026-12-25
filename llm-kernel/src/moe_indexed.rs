//! Fused indexed MoE GEMV for the simple GGML block formats candle's own
//! `indexed_moe_forward` lacks (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`) or gets wrong
//! (`Q8_0`: candle 0.11.1's kernel returns wrong values - caught by
//! `moe::tests::packed_stacked_fused_and_grouped_match_reference_on_cuda`).
//!
//! `out[b, s, :] = W[ids[b, s]] @ x[b, s or 0, :]` over a stacked
//! `[E, n, k]` quantized tensor, dequantizing on the fly with F32
//! activations (no activation requantization, so numerics match a
//! dequantize-then-matmul reference). One warp per output row; each lane owns
//! whole 32-element blocks and reads them in words. No host sync: expert ids stay on the device, so decode steps
//! that use it are CUDA-graph capturable.

use anyhow::{anyhow, Result};
use candle_core::quantized::GgmlDType;

/// Whether this module has a kernel for `dt`.
pub fn supports(dt: GgmlDType) -> bool {
    matches!(dt, GgmlDType::Q4_0 | GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0)
}

/// (block bytes, offset of `m` or -1, offset of `qh` or -1, offset of `qs`,
/// signed bias subtracted from the integer value).
fn layout(dt: GgmlDType) -> Result<(usize, i32, i32, usize, i32)> {
    Ok(match dt {
        GgmlDType::Q4_0 => (18, -1, -1, 2, 8),
        GgmlDType::Q4_1 => (20, 2, -1, 4, 0),
        GgmlDType::Q5_0 => (22, -1, 2, 6, 16),
        GgmlDType::Q5_1 => (24, 2, 4, 8, 0),
        // Q8_0: 32 signed bytes (`QS_OFF` 2), no nibble packing.
        GgmlDType::Q8_0 => (34, -1, -1, 2, 0),
        other => return Err(anyhow!("moe_indexed: no kernel for {other:?}")),
    })
}

/// NVRTC source for `dt` (header-free: f16 scales via inline PTX).
pub fn kernel_source(dt: GgmlDType) -> Result<String> {
    let (bs, m_off, qh_off, qs_off, bias) = layout(dt)?;
    let q8 = i32::from(dt == GgmlDType::Q8_0);
    Ok(format!(
        r#"
#define Q8 {q8}
#define BS {bs}
#define M_OFF {m_off}
#define QH_OFF {qh_off}
#define QS_OFF {qs_off}
#define BIAS {bias}
__device__ __forceinline__ float h2f(unsigned short h) {{
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
}}
// Four bytes of a block; blocks are at least 2-aligned.
__device__ __forceinline__ unsigned int word(const unsigned char* p) {{
#if BS % 4 == 0
    return *(const unsigned int*)p;
#else
    const unsigned short* h = (const unsigned short*)p;
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
#endif
}}
// grid (ceil(n/ROWS), batch, topk), block (32, ROWS): one warp per output
// row, one lane per weight block, so a lane reads its block in whole words.
extern "C" __global__ void moe_indexed_gemv(
    const unsigned char* __restrict__ w, const float* __restrict__ x,
    const unsigned int* __restrict__ ids, float* __restrict__ out,
    int n, int k, int topk, int x_dim1)
{{
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;
    const int b = blockIdx.y, s = blockIdx.z, lane = threadIdx.x;
    const unsigned int e = ids[b * topk + s];
    const int nb = k / 32;
    const unsigned char* wr = w + ((size_t)e * n + row) * (size_t)nb * BS;
    const float* xr = x + ((size_t)b * x_dim1 + (x_dim1 == 1 ? 0 : s)) * (size_t)k;
    float acc = 0.f;
    for (int blk = lane; blk < nb; blk += 32) {{
        const unsigned char* p = wr + (size_t)blk * BS;
        const float* xb = xr + blk * 32;
        float dot = 0.f, sum = 0.f;
#if Q8
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            const int q = (int)word(p + QS_OFF + 4 * i);
            const float4 v = *(const float4*)(xb + 4 * i);
            dot += (float)((q << 24) >> 24) * v.x + (float)((q << 16) >> 24) * v.y
                 + (float)((q << 8) >> 24) * v.z + (float)(q >> 24) * v.w;
        }}
#else
#if QH_OFF >= 0
        const unsigned int qh = word(p + QH_OFF);
#define TOP(j) (((qh >> (j)) & 1u) << 4)
#else
#define TOP(j) 0u
#endif
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
            const unsigned int q = word(p + QS_OFF + 4 * i);
            const float4 l = *(const float4*)(xb + 4 * i), h = *(const float4*)(xb + 16 + 4 * i);
            dot += (float)((q & 15u) | TOP(4 * i)) * l.x + (float)(((q >> 8) & 15u) | TOP(4 * i + 1)) * l.y
                 + (float)(((q >> 16) & 15u) | TOP(4 * i + 2)) * l.z + (float)(((q >> 24) & 15u) | TOP(4 * i + 3)) * l.w
                 + (float)(((q >> 4) & 15u) | TOP(16 + 4 * i)) * h.x + (float)(((q >> 12) & 15u) | TOP(17 + 4 * i)) * h.y
                 + (float)(((q >> 20) & 15u) | TOP(18 + 4 * i)) * h.z + (float)((q >> 28) | TOP(19 + 4 * i)) * h.w;
            sum += l.x + l.y + l.z + l.w + h.x + h.y + h.z + h.w;
        }}
#endif
        const float d = h2f(*(const unsigned short*)p);
#if M_OFF >= 0
        acc += d * dot + h2f(*(const unsigned short*)(p + M_OFF)) * sum;
#else
        acc += d * (dot - (float)BIAS * sum);
#endif
    }}
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[((size_t)b * topk + s) * n + row] = acc;
}}
"#
    ))
}

/// `out[B, topk, n]` for stacked `qt` `[E, n, k]` on CUDA, `x` `[B, 1|topk, k]`
/// F32 and `ids` `[B, topk]` u32.
#[cfg(feature = "cuda")]
pub fn forward(
    qt: &candle_core::quantized::QTensor,
    x: &candle_core::Tensor,
    ids: &candle_core::Tensor,
) -> Result<candle_core::Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::{DType, Device, Storage, Tensor};
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    let dt = qt.dtype();
    let (n_exp, n, k) = qt.shape().dims3()?;
    let (batch, x_dim1, xk) = x.dims3()?;
    let (ib, topk) = ids.dims2()?;
    if xk != k || ib != batch || !(x_dim1 == 1 || x_dim1 == topk) || k % 32 != 0 {
        return Err(anyhow!(
            "moe_indexed: shapes w [{n_exp},{n},{k}] x [{batch},{x_dim1},{xk}] ids [{ib},{topk}]"
        ));
    }
    let Device::Cuda(cd) = x.device() else { return Err(anyhow!("moe_indexed: x must be on CUDA")) };
    let (bs, ..) = layout(dt)?;
    if qt.storage_size_in_bytes() < n_exp * n * (k / 32) * bs {
        return Err(anyhow!("moe_indexed: storage smaller than [{n_exp},{n},{k}] {dt:?}"));
    }

    static PTX: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
    let name = format!("llm_moe_indexed_{dt:?}");
    let ptx = {
        let mut c = PTX.get_or_init(Default::default).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        match c.get(&name) {
            Some(p) => p.clone(),
            None => {
                let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(kernel_source(dt)?)
                    .map_err(|e| anyhow!("NVRTC compile of {name} failed: {e:?}"))?
                    .to_src();
                c.insert(name.clone(), p.clone());
                p
            }
        }
    };
    let func = cd.get_or_load_custom_func("moe_indexed_gemv", &name, &ptx)?;

    let x = x.to_dtype(DType::F32)?.contiguous()?;
    // The kernel reads four activations at once.
    let x = if x.layout().start_offset() % 4 == 0 { x } else { x.force_contiguous()? };
    let ids = ids.to_dtype(DType::U32)?.contiguous()?;
    if batch == 0 || topk == 0 {
        return Ok(Tensor::zeros((batch, topk, n), DType::F32, x.device())?);
    }
    // SAFETY: the kernel launched below writes every element.
    let out = unsafe { Tensor::empty((batch, topk, n), DType::F32, x.device())? };
    const ROWS: u32 = 4;
    let cfg = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(ROWS), batch as u32, topk as u32),
        block_dim: (32, ROWS, 1),
        shared_mem_bytes: 0,
    };
    let wp: u64 = qt.device_ptr()? as u64;
    {
    let (xs, xl) = x.storage_and_layout();
    let (is, il) = ids.storage_and_layout();
    let (os, ol) = out.storage_and_layout();
    let (Storage::Cuda(xs), Storage::Cuda(is), Storage::Cuda(os)) = (&*xs, &*is, &*os) else {
        return Err(anyhow!("moe_indexed: expected CUDA storage"));
    };
    let xv = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
    let iv = is.as_cuda_slice::<u32>()?.slice(il.start_offset()..);
    let ov = os.as_cuda_slice::<f32>()?.slice(ol.start_offset()..);
    let (n_i, k_i, topk_i, xd_i) = (n as i32, k as i32, topk as i32, x_dim1 as i32);
    let mut b = func.builder();
    b.arg(&wp).arg(&xv).arg(&iv).arg(&ov).arg(&n_i).arg(&k_i).arg(&topk_i).arg(&xd_i);
    // SAFETY: arguments match `moe_indexed_gemv`'s signature. `wp` points at
    // `qt`'s device allocation of at least E*n*(k/32)*BS bytes (checked above)
    // and `qt` outlives the launch (borrowed); x is [batch, x_dim1, k]
    // contiguous F32, ids [batch, topk] contiguous u32 holding router outputs
    // < E, out [batch, topk, n] F32 - every index the kernel forms is in range.
    // The launch is ordered on the device stream with the tensors' producers.
    unsafe { b.launch(cfg) }.map_err(|e| anyhow!("moe_indexed_gemv launch: {e:?}"))?;
    }
    Ok(out)
}

#[cfg(not(feature = "cuda"))]
pub fn forward(
    _qt: &candle_core::quantized::QTensor,
    _x: &candle_core::Tensor,
    _ids: &candle_core::Tensor,
) -> Result<candle_core::Tensor> {
    Err(anyhow!("moe_indexed requires the `cuda` feature"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_generated_for_supported_formats() {
        for dt in [GgmlDType::Q4_0, GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1, GgmlDType::Q8_0] {
            let s = kernel_source(dt).unwrap();
            assert!(s.contains("moe_indexed_gemv"));
        }
        assert!(kernel_source(GgmlDType::Q4K).is_err());
    }

    /// Fused kernel == dequantize + matmul per (token, slot) on a real GPU.
    #[cfg(feature = "cuda")]
    #[test]
    fn matches_dequantized_reference_on_cuda() {
        use candle_core::quantized::{QStorage, QTensor};
        use candle_core::{Device, Tensor};
        let Ok(gpu) = Device::new_cuda(0) else { return };
        let cpu = Device::Cpu;
        let (e, n, k, batch, topk) = (5usize, 40usize, 96usize, 3usize, 2usize);
        let w = Tensor::randn(0f32, 1.0, (e, n, k), &cpu).unwrap();
        let ids_v: Vec<u32> = vec![4, 1, 0, 4, 2, 3];
        for dt in [GgmlDType::Q4_0, GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1, GgmlDType::Q8_0] {
            let q = QTensor::quantize(&w, dt).unwrap();
            let wd = q.dequantize(&cpu).unwrap(); // [e, n, k]
            let qg = QTensor::new(QStorage::from_data(q.data().unwrap(), &gpu, dt).unwrap(), (e, n, k)).unwrap();
            for x_dim1 in [1usize, topk] {
                let x = Tensor::randn(0f32, 1.0, (batch, x_dim1, k), &cpu).unwrap();
                let ids = Tensor::from_vec(ids_v.clone(), (batch, topk), &cpu).unwrap();
                let got = forward(&qg, &x.to_device(&gpu).unwrap(), &ids.to_device(&gpu).unwrap())
                    .unwrap()
                    .to_device(&cpu)
                    .unwrap();
                for b in 0..batch {
                    for s in 0..topk {
                        let ex = ids_v[b * topk + s] as usize;
                        let xr = x.get(b).unwrap().get(if x_dim1 == 1 { 0 } else { s }).unwrap();
                        let want = wd.get(ex).unwrap().matmul(&xr.unsqueeze(1).unwrap()).unwrap().squeeze(1).unwrap();
                        let g = got.get(b).unwrap().get(s).unwrap();
                        let diff: f32 = (g - &want).unwrap().abs().unwrap().max(0).unwrap().to_scalar().unwrap();
                        let scale: f32 = want.abs().unwrap().max(0).unwrap().to_scalar().unwrap();
                        assert!(diff <= 1e-3 * scale.max(1.0), "{dt:?} b{b} s{s}: diff {diff} scale {scale}");
                    }
                }
            }
        }
    }
}
