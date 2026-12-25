//! Fused gated-delta-rule decode step (Gated DeltaNet / Qwen3.5 linear
//! attention) as one CUDA kernel.
//!
//! The tensor-op formulation streams the whole `[B, H, D, D]` recurrent state
//! through memory ~8 times per layer (gather, decay, k-product, sum, outer,
//! add, scatter, q-product). This kernel reads each sequence's state from its
//! pool slot once into registers, applies decay + delta update + readout, and
//! writes it back once - the same structure as FLA's
//! `fused_recurrent_gated_delta_rule` that vLLM uses.
//!
//! Per (sequence b, head h), thread j owns value column j:
//!   S      = decay * S_prev
//!   v_pred = sum_i S[i, j] * k[i]
//!   S[i,j] += k[i] * beta * (v[j] - v_pred)
//!   y[j]   = sum_i S[i, j] * q[i]
//!
//! Compiled at runtime with NVRTC (no build-time nvcc, no CUDA headers), once
//! per (head dim, storage dtype). Capture-safe: one launch on candle's stream,
//! no host synchronization; the module is loaded on first (eager) use.

#[cfg(feature = "cuda")]
use anyhow::{anyhow, bail, Result};
#[cfg(feature = "cuda")]
use candle_core::{DType, Tensor};

/// Largest head dim the register-resident column supports.
pub const MAX_HEAD_DIM: usize = 256;

/// Whether the runtime CUDA compiler (NVRTC) works on this machine. Decided
/// once: if `libnvrtc` is missing the fused kernels are unavailable, which is
/// logged once and the tensor formulation is used from the start - never a
/// per-call try-and-fall-back.
pub fn nvrtc_available() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        #[cfg(feature = "cuda")]
        {
            // cudarc loads libnvrtc lazily and panics if it is missing, so
            // the probe catches that as "unavailable" too.
            let probe = std::panic::catch_unwind(|| {
                candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(kernel_source(64, false))
            });
            match probe {
                Ok(Ok(_)) => true,
                Ok(Err(e)) => {
                    eprintln!("[llm-kernel] NVRTC unavailable ({e:?}); runtime-compiled CUDA kernels disabled");
                    false
                }
                Err(_) => {
                    eprintln!("[llm-kernel] libnvrtc could not be loaded; runtime-compiled CUDA kernels disabled");
                    false
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    })
}

#[cfg(any(feature = "cuda", test))]
fn kernel_source(d: usize, store_bf16: bool) -> String {
    let (ty, load, store) = if store_bf16 {
        (
            "unsigned short",
            "return __uint_as_float(((unsigned int)(x)) << 16);",
            // round-to-nearest-even F32 -> BF16
            "unsigned int u = __float_as_uint(x); u += 0x7FFFu + ((u >> 16) & 1u); return (unsigned short)(u >> 16);",
        )
    } else {
        ("float", "return x;", "return x;")
    };
    format!(
        r#"
#define D {d}
typedef {ty} store_t;
__device__ __forceinline__ float ld(store_t x) {{ {load} }}
__device__ __forceinline__ store_t st(float x) {{ {store} }}

extern "C" __global__ void gdn_decode(
    store_t* __restrict__ pool, const unsigned int* __restrict__ slots,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ beta,
    float* __restrict__ y, int H, long long slot_stride)
{{
    __shared__ float sk[D];
    __shared__ float sq[D];
    const int h = blockIdx.x, b = blockIdx.y, j = threadIdx.x;
    const long long bh = (long long)b * H + h;
    sk[j] = k[bh * D + j];
    sq[j] = q[bh * D + j];
    __syncthreads();
    store_t* S = pool + (long long)slots[b] * slot_stride + (long long)h * D * D;
    const float dec = decay[bh], bt = beta[bh];
    float col[D];
    float vp = 0.f;
    #pragma unroll 8
    for (int i = 0; i < D; ++i) {{
        float s = ld(S[i * D + j]) * dec;
        col[i] = s;
        vp += s * sk[i];
    }}
    const float delta = (v[bh * D + j] - vp) * bt;
    float acc = 0.f;
    #pragma unroll 8
    for (int i = 0; i < D; ++i) {{
        float s = col[i] + sk[i] * delta;
        acc += s * sq[i];
        S[i * D + j] = st(s);
    }}
    y[bh * D + j] = acc;
}}

// Prefill: one sequence, T tokens. The state column stays in registers
// across all tokens; read once, written once.
extern "C" __global__ void gdn_prefill(
    store_t* __restrict__ pool, unsigned int slot,
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ decay, const float* __restrict__ beta,
    float* __restrict__ y, int T, int H, long long slot_stride)
{{
    __shared__ float sk[D];
    __shared__ float sq[D];
    const int h = blockIdx.x, j = threadIdx.x;
    store_t* S = pool + (long long)slot * slot_stride + (long long)h * D * D;
    float col[D];
    #pragma unroll 8
    for (int i = 0; i < D; ++i) col[i] = ld(S[i * D + j]);
    for (int t = 0; t < T; ++t) {{
        const long long th = (long long)t * H + h;
        __syncthreads();
        sk[j] = k[th * D + j];
        sq[j] = q[th * D + j];
        __syncthreads();
        const float dec = decay[th], bt = beta[th];
        float vp = 0.f;
        #pragma unroll 8
        for (int i = 0; i < D; ++i) {{ col[i] *= dec; vp += col[i] * sk[i]; }}
        const float delta = (v[th * D + j] - vp) * bt;
        float acc = 0.f;
        #pragma unroll 8
        for (int i = 0; i < D; ++i) {{ col[i] += sk[i] * delta; acc += col[i] * sq[i]; }}
        y[th * D + j] = acc;
    }}
    #pragma unroll 8
    for (int i = 0; i < D; ++i) S[i * D + j] = st(col[i]);
}}
"#
    )
}

/// Run the fused decode step in place on `pool` (`[cap, H*D*D]`, F32 or
/// BF16). `slots`: `[B]` u32; `q`,`k`,`v`: `[B, H, D]`; `decay`,`beta`:
/// `[B, H]`. Returns `y`: `[B, H, D]` F32.
#[cfg(feature = "cuda")]
pub fn gated_delta_decode(
    pool: &Tensor,
    slots: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::Device;

    let Device::Cuda(cd) = pool.device() else { bail!("gated_delta_decode: CUDA only") };
    let (b, h, d) = q.dims3()?;
    crate::launch_checks::gated_delta("gated_delta_decode", q, k, v, decay, beta)?;
    crate::launch_checks::slot_list("gated_delta_decode", slots, b)?;
    if b == 0 || h == 0 {
        // A zero-sized grid is an invalid CUDA launch: nothing to do.
        return Ok(Tensor::zeros((b, h, d), DType::F32, pool.device())?);
    }
    if d == 0 || d > MAX_HEAD_DIM {
        bail!("gated_delta_decode: head dim {d} unsupported (max {MAX_HEAD_DIM})");
    }
    let store_bf16 = match pool.dtype() {
        DType::BF16 => true,
        DType::F32 => false,
        other => bail!("gated_delta_decode: state pool dtype {other:?} unsupported"),
    };
    let slot_stride = pool.dim(1)? as i64;
    if slot_stride != (h * d * d) as i64 {
        bail!("gated_delta_decode: pool row {slot_stride} != H*D*D {}", h * d * d);
    }

    let (module, ptx) = module_ptx(d, store_bf16)?;
    let func = cd.get_or_load_custom_func("gdn_decode", &module, &ptx)?;

    let f32c = |t: &Tensor| -> Result<Tensor> { Ok(t.to_dtype(DType::F32)?.contiguous()?) };
    let (q, k, v, decay, beta) = (f32c(q)?, f32c(k)?, f32c(v)?, f32c(decay)?, f32c(beta)?);
    let slots = slots.to_dtype(DType::U32)?.contiguous()?;
    if !pool.is_contiguous() {
        bail!("gated_delta_decode: state pool must be contiguous");
    }
    let y = Tensor::zeros((b, h, d), DType::F32, pool.device())?;

    // Storage guards must outlive the device views borrowed from them.
    let (gq, lq) = q.storage_and_layout();
    let (gk, lk) = k.storage_and_layout();
    let (gv, lv) = v.storage_and_layout();
    let (gd, ld) = decay.storage_and_layout();
    let (gb, lb) = beta.storage_and_layout();
    let (gy, ly) = y.storage_and_layout();
    let (gs, ls) = slots.storage_and_layout();
    let (gp, lp) = pool.storage_and_layout();
    let q_v = view::<f32>(&gq, lq)?;
    let k_v = view::<f32>(&gk, lk)?;
    let v_v = view::<f32>(&gv, lv)?;
    let dec_v = view::<f32>(&gd, ld)?;
    let beta_v = view::<f32>(&gb, lb)?;
    let y_v = view::<f32>(&gy, ly)?;
    let slot_v = view::<u32>(&gs, ls)?;
    let h_i = h as i32;
    let cfg = LaunchConfig { grid_dim: (h as u32, b as u32, 1), block_dim: (d as u32, 1, 1), shared_mem_bytes: 0 };
    let mut builder = func.builder();
    let p_bf16;
    let p_f32;
    if store_bf16 {
        p_bf16 = view::<half::bf16>(&gp, lp)?;
        builder.arg(&p_bf16);
    } else {
        p_f32 = view::<f32>(&gp, lp)?;
        builder.arg(&p_f32);
    }
    builder.arg(&slot_v).arg(&q_v).arg(&k_v).arg(&v_v).arg(&dec_v).arg(&beta_v).arg(&y_v).arg(&h_i).arg(&slot_stride);
    // SAFETY: argument types/order match `gdn_decode`'s signature; every
    // buffer is a live CUDA allocation sized for the launch grid (shapes
    // checked above) and held alive by the guards for the whole call; the
    // launch is stream-ordered on candle's stream.
    unsafe { builder.launch(cfg) }.map_err(|e| anyhow!("gdn_decode launch: {e:?}"))?;
    drop((gq, gk, gv, gd, gb, gy, gs, gp));
    Ok(y)
}

/// Compile (once per head dim / storage dtype) and load a kernel.
#[cfg(feature = "cuda")]
fn module_ptx(d: usize, store_bf16: bool) -> Result<(String, String)> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static PTX: OnceLock<Mutex<HashMap<(usize, bool), String>>> = OnceLock::new();
    let module = format!("llm_gdn_{d}_{}", if store_bf16 { "bf16" } else { "f32" });
    let ptx = {
        let mut cache = PTX.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        match cache.get(&(d, store_bf16)) {
            Some(p) => p.clone(),
            None => {
                let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(kernel_source(d, store_bf16))
                    .map_err(|e| anyhow!("NVRTC compile of {module} failed: {e:?}"))?
                    .to_src();
                cache.insert((d, store_bf16), p.clone());
                p
            }
        }
    };
    Ok((module, ptx))
}

/// Fused prefill for ONE sequence (`slot`): `q`,`k`,`v` `[T, H, D]`,
/// `decay`,`beta` `[T, H]`. Updates the pool slot in place, returns `y`
/// `[T, H, D]` F32.
#[cfg(feature = "cuda")]
pub fn gated_delta_prefill(
    pool: &Tensor,
    slot: u32,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    decay: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    let candle_core::Device::Cuda(cd) = pool.device() else { bail!("gated_delta_prefill: CUDA only") };
    let (t, h, d) = q.dims3()?;
    crate::launch_checks::gated_delta("gated_delta_prefill", q, k, v, decay, beta)?;
    crate::launch_checks::host_slot("gated_delta_prefill", slot, pool)?;
    if t == 0 || h == 0 {
        return Ok(Tensor::zeros((t, h, d), DType::F32, pool.device())?);
    }
    if d == 0 || d > MAX_HEAD_DIM {
        bail!("gated_delta_prefill: head dim {d} unsupported (max {MAX_HEAD_DIM})");
    }
    let store_bf16 = match pool.dtype() {
        DType::BF16 => true,
        DType::F32 => false,
        other => bail!("gated_delta_prefill: state pool dtype {other:?} unsupported"),
    };
    let slot_stride = pool.dim(1)? as i64;
    if slot_stride != (h * d * d) as i64 || !pool.is_contiguous() {
        bail!("gated_delta_prefill: pool layout mismatch");
    }
    let (module, ptx) = module_ptx(d, store_bf16)?;
    let func = cd.get_or_load_custom_func("gdn_prefill", &module, &ptx)?;
    let f32c = |x: &Tensor| -> Result<Tensor> { Ok(x.to_dtype(DType::F32)?.contiguous()?) };
    let (q, k, v, decay, beta) = (f32c(q)?, f32c(k)?, f32c(v)?, f32c(decay)?, f32c(beta)?);
    let y = Tensor::zeros((t, h, d), DType::F32, pool.device())?;
    let (gq, lq) = q.storage_and_layout();
    let (gk, lk) = k.storage_and_layout();
    let (gv, lv) = v.storage_and_layout();
    let (gd, ld) = decay.storage_and_layout();
    let (gb, lb) = beta.storage_and_layout();
    let (gy, ly) = y.storage_and_layout();
    let (gp, lp) = pool.storage_and_layout();
    let (q_v, k_v, v_v) = (view::<f32>(&gq, lq)?, view::<f32>(&gk, lk)?, view::<f32>(&gv, lv)?);
    let (dec_v, beta_v, y_v) = (view::<f32>(&gd, ld)?, view::<f32>(&gb, lb)?, view::<f32>(&gy, ly)?);
    let (t_i, h_i) = (t as i32, h as i32);
    let cfg = LaunchConfig { grid_dim: (h as u32, 1, 1), block_dim: (d as u32, 1, 1), shared_mem_bytes: 0 };
    let mut builder = func.builder();
    let p_bf16;
    let p_f32;
    if store_bf16 {
        p_bf16 = view::<half::bf16>(&gp, lp)?;
        builder.arg(&p_bf16);
    } else {
        p_f32 = view::<f32>(&gp, lp)?;
        builder.arg(&p_f32);
    }
    builder.arg(&slot).arg(&q_v).arg(&k_v).arg(&v_v).arg(&dec_v).arg(&beta_v).arg(&y_v).arg(&t_i).arg(&h_i).arg(&slot_stride);
    // SAFETY: argument types/order match `gdn_prefill`; buffers are live,
    // sized for T*H*D (checked), guarded for the call, stream-ordered.
    unsafe { builder.launch(cfg) }.map_err(|e| anyhow!("gdn_prefill launch: {e:?}"))?;
    drop((gq, gk, gv, gd, gb, gy, gp));
    Ok(y)
}

#[cfg(feature = "cuda")]
fn view<'a, T: candle_core::cuda_backend::CudaDType>(
    st: &'a candle_core::Storage,
    l: &candle_core::Layout,
) -> Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, T>> {
    let candle_core::Storage::Cuda(cs) = st else { bail!("expected CUDA storage") };
    Ok(cs.as_cuda_slice::<T>()?.slice(l.start_offset()..))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_is_generated_for_both_dtypes() {
        assert!(kernel_source(128, true).contains("unsigned short"));
        assert!(kernel_source(64, false).contains("#define D 64"));
    }
}
