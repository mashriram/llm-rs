//! Fused Mamba-2 selective-state-space step as CUDA kernels (NVRTC).
//!
//! Per (sequence b, head h), thread p owns state row p (`d_state` values,
//! register-resident):
//!   S[p, n] = dA * S[p, n] + dt * x[p] * B[n]
//!   y[p]    = sum_n S[p, n] * C[n] + D * x[p]
//! Decode: one token per sequence. Prefill: one sequence, all its tokens,
//! the state staying in registers across tokens. State is read from its pool
//! slot once and written once (the tensor formulation streams it ~6 times).
//! Same conventions as `fused_delta`: runtime compile once per shape/dtype,
//! no CUDA headers, capture-safe launches on candle's stream.

#[cfg(feature = "cuda")]
use anyhow::{anyhow, bail, Result};
#[cfg(feature = "cuda")]
use candle_core::{DType, Tensor};

/// Largest `d_state` held in registers per thread.
pub const MAX_D_STATE: usize = 256;

#[cfg(any(feature = "cuda", test))]
fn source(n: usize, store_bf16: bool) -> String {
    let (ty, load, store) = if store_bf16 {
        (
            "unsigned short",
            "return __uint_as_float(((unsigned int)(x)) << 16);",
            "unsigned int u = __float_as_uint(x); u += 0x7FFFu + ((u >> 16) & 1u); return (unsigned short)(u >> 16);",
        )
    } else {
        ("float", "return x;", "return x;")
    };
    format!(
        r#"
#define N {n}
typedef {ty} store_t;
__device__ __forceinline__ float ld(store_t x) {{ {load} }}
__device__ __forceinline__ store_t st(float x) {{ {store} }}

// grid (H, B), block P. x/y: [B,H,P]; Bm/Cm: [B,H,N]; dt/da: [B,H]; Dv: [H]
extern "C" __global__ void m2_decode(
    store_t* __restrict__ pool, const unsigned int* __restrict__ slots,
    const float* __restrict__ x, const float* __restrict__ Bm, const float* __restrict__ Cm,
    const float* __restrict__ dt, const float* __restrict__ da, const float* __restrict__ Dv,
    float* __restrict__ y, int H, int P, long long slot_stride)
{{
    __shared__ float sb[N];
    __shared__ float sc[N];
    const int h = blockIdx.x, b = blockIdx.y, p = threadIdx.x;
    const long long bh = (long long)b * H + h;
    for (int i = p; i < N; i += blockDim.x) {{ sb[i] = Bm[bh * N + i]; sc[i] = Cm[bh * N + i]; }}
    __syncthreads();
    store_t* S = pool + (long long)slots[b] * slot_stride + ((long long)h * P + p) * N;
    const float a = da[bh], dx = dt[bh] * x[bh * P + p];
    float acc = 0.f;
    #pragma unroll 8
    for (int n = 0; n < N; ++n) {{
        float s = ld(S[n]) * a + dx * sb[n];
        S[n] = st(s);
        acc += s * sc[n];
    }}
    y[bh * P + p] = acc + Dv[h] * x[bh * P + p];
}}

// grid (H), block P. One sequence; x/y: [T,H,P]; Bm/Cm: [T,H,N]; dt/da: [T,H]
extern "C" __global__ void m2_prefill(
    store_t* __restrict__ pool, unsigned int slot,
    const float* __restrict__ x, const float* __restrict__ Bm, const float* __restrict__ Cm,
    const float* __restrict__ dt, const float* __restrict__ da, const float* __restrict__ Dv,
    float* __restrict__ y, int T, int H, int P, long long slot_stride)
{{
    __shared__ float sb[N];
    __shared__ float sc[N];
    const int h = blockIdx.x, p = threadIdx.x;
    store_t* S = pool + (long long)slot * slot_stride + ((long long)h * P + p) * N;
    float row[N];
    #pragma unroll 8
    for (int n = 0; n < N; ++n) row[n] = ld(S[n]);
    for (int t = 0; t < T; ++t) {{
        const long long th = (long long)t * H + h;
        __syncthreads();
        for (int i = p; i < N; i += blockDim.x) {{ sb[i] = Bm[th * N + i]; sc[i] = Cm[th * N + i]; }}
        __syncthreads();
        const float a = da[th], xv = x[th * P + p], dx = dt[th] * xv;
        float acc = 0.f;
        #pragma unroll 8
        for (int n = 0; n < N; ++n) {{ row[n] = row[n] * a + dx * sb[n]; acc += row[n] * sc[n]; }}
        y[th * P + p] = acc + Dv[h] * xv;
    }}
    #pragma unroll 8
    for (int n = 0; n < N; ++n) S[n] = st(row[n]);
}}
"#
    )
}

#[cfg(feature = "cuda")]
fn module_ptx(n: usize, store_bf16: bool) -> Result<(String, String)> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static PTX: OnceLock<Mutex<HashMap<(usize, bool), String>>> = OnceLock::new();
    let module = format!("llm_m2_{n}_{}", if store_bf16 { "bf16" } else { "f32" });
    let mut cache = PTX.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
    if let Some(p) = cache.get(&(n, store_bf16)) {
        return Ok((module, p.clone()));
    }
    let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(source(n, store_bf16))
        .map_err(|e| anyhow!("NVRTC compile of {module} failed: {e:?}"))?
        .to_src();
    cache.insert((n, store_bf16), p.clone());
    Ok((module, p))
}

#[cfg(feature = "cuda")]
fn view<'a, T: candle_core::cuda_backend::CudaDType>(
    st: &'a candle_core::Storage,
    l: &candle_core::Layout,
) -> Result<candle_core::cuda_backend::cudarc::driver::CudaView<'a, T>> {
    let candle_core::Storage::Cuda(cs) = st else { bail!("expected CUDA storage") };
    Ok(cs.as_cuda_slice::<T>()?.slice(l.start_offset()..))
}

#[cfg(feature = "cuda")]
fn pool_kind(pool: &Tensor, h: usize, p: usize, n: usize) -> Result<bool> {
    let bf16 = match pool.dtype() {
        DType::BF16 => true,
        DType::F32 => false,
        other => bail!("fused mamba2: state pool dtype {other:?} unsupported"),
    };
    if pool.dim(1)? != h * p * n || !pool.is_contiguous() {
        bail!("fused mamba2: pool layout mismatch");
    }
    if n == 0 || n > MAX_D_STATE || p == 0 || p > 1024 {
        bail!("fused mamba2: d_state {n} / d_head {p} unsupported");
    }
    Ok(bf16)
}

/// Decode step for a batch. `x`: `[B,H,P]`, `b_exp`/`c_exp`: `[B,H,N]`,
/// `dt`/`da`: `[B,H]`, `d_skip`: `[H]`. Updates the pool in place; returns
/// `y` `[B,H,P]` F32.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn decode(
    pool: &Tensor, slots: &Tensor, x: &Tensor, b_exp: &Tensor, c_exp: &Tensor, dt: &Tensor, da: &Tensor, d_skip: &Tensor,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    let candle_core::Device::Cuda(cd) = pool.device() else { bail!("fused mamba2: CUDA only") };
    let (b, h, p) = x.dims3()?;
    let n = b_exp.dim(2)?;
    crate::launch_checks::mamba2("mamba2 decode", x, b_exp, c_exp, dt, da, d_skip)?;
    crate::launch_checks::slot_list("mamba2 decode", slots, b)?;
    if b == 0 || h == 0 {
        return Ok(Tensor::zeros((b, h, p), DType::F32, pool.device())?);
    }
    let bf16 = pool_kind(pool, h, p, n)?;
    let (module, ptx) = module_ptx(n, bf16)?;
    let func = cd.get_or_load_custom_func("m2_decode", &module, &ptx)?;
    let f = |t: &Tensor| -> Result<Tensor> { Ok(t.to_dtype(DType::F32)?.contiguous()?) };
    let (x, bm, cm, dt, da, dv) = (f(x)?, f(b_exp)?, f(c_exp)?, f(dt)?, f(da)?, f(d_skip)?);
    let slots = slots.to_dtype(DType::U32)?.contiguous()?;
    let y = Tensor::zeros((b, h, p), DType::F32, pool.device())?;
    let gs: Vec<_> = [&x, &bm, &cm, &dt, &da, &dv, &y].iter().map(|t| t.storage_and_layout()).collect();
    let (gsl, lsl) = slots.storage_and_layout();
    let (gp, lp) = pool.storage_and_layout();
    let v: Vec<_> = gs.iter().map(|(g, l)| view::<f32>(g, l)).collect::<Result<_>>()?;
    let slot_v = view::<u32>(&gsl, lsl)?;
    let (h_i, p_i, stride) = (h as i32, p as i32, (h * p * n) as i64);
    let cfg = LaunchConfig { grid_dim: (h as u32, b as u32, 1), block_dim: (p as u32, 1, 1), shared_mem_bytes: 0 };
    let mut builder = func.builder();
    let (pb, pf);
    if bf16 {
        pb = view::<half::bf16>(&gp, lp)?;
        builder.arg(&pb);
    } else {
        pf = view::<f32>(&gp, lp)?;
        builder.arg(&pf);
    }
    builder.arg(&slot_v);
    for vv in &v {
        builder.arg(vv);
    }
    builder.arg(&h_i).arg(&p_i).arg(&stride);
    // SAFETY: argument order/types match `m2_decode`; buffers are live CUDA
    // allocations sized for the grid (checked), guarded for the call.
    unsafe { builder.launch(cfg) }.map_err(|e| anyhow!("m2_decode launch: {e:?}"))?;
    drop((gs, gsl, gp));
    Ok(y)
}

/// Prefill for ONE sequence. `x`: `[T,H,P]`, `b_exp`/`c_exp`: `[T,H,N]`,
/// `dt`/`da`: `[T,H]`, `d_skip`: `[H]`. Returns `y` `[T,H,P]` F32.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn prefill(
    pool: &Tensor, slot: u32, x: &Tensor, b_exp: &Tensor, c_exp: &Tensor, dt: &Tensor, da: &Tensor, d_skip: &Tensor,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    let candle_core::Device::Cuda(cd) = pool.device() else { bail!("fused mamba2: CUDA only") };
    let (t, h, p) = x.dims3()?;
    let n = b_exp.dim(2)?;
    crate::launch_checks::mamba2("mamba2 prefill", x, b_exp, c_exp, dt, da, d_skip)?;
    crate::launch_checks::host_slot("mamba2 prefill", slot, pool)?;
    if t == 0 || h == 0 {
        return Ok(Tensor::zeros((t, h, p), DType::F32, pool.device())?);
    }
    let bf16 = pool_kind(pool, h, p, n)?;
    let (module, ptx) = module_ptx(n, bf16)?;
    let func = cd.get_or_load_custom_func("m2_prefill", &module, &ptx)?;
    let f = |x: &Tensor| -> Result<Tensor> { Ok(x.to_dtype(DType::F32)?.contiguous()?) };
    let (x, bm, cm, dt, da, dv) = (f(x)?, f(b_exp)?, f(c_exp)?, f(dt)?, f(da)?, f(d_skip)?);
    let y = Tensor::zeros((t, h, p), DType::F32, pool.device())?;
    let gs: Vec<_> = [&x, &bm, &cm, &dt, &da, &dv, &y].iter().map(|tt| tt.storage_and_layout()).collect();
    let (gp, lp) = pool.storage_and_layout();
    let v: Vec<_> = gs.iter().map(|(g, l)| view::<f32>(g, l)).collect::<Result<_>>()?;
    let (t_i, h_i, p_i, stride) = (t as i32, h as i32, p as i32, (h * p * n) as i64);
    let cfg = LaunchConfig { grid_dim: (h as u32, 1, 1), block_dim: (p as u32, 1, 1), shared_mem_bytes: 0 };
    let mut builder = func.builder();
    let (pb, pf);
    if bf16 {
        pb = view::<half::bf16>(&gp, lp)?;
        builder.arg(&pb);
    } else {
        pf = view::<f32>(&gp, lp)?;
        builder.arg(&pf);
    }
    builder.arg(&slot);
    for vv in &v {
        builder.arg(vv);
    }
    builder.arg(&t_i).arg(&h_i).arg(&p_i).arg(&stride);
    // SAFETY: as in `decode`.
    unsafe { builder.launch(cfg) }.map_err(|e| anyhow!("m2_prefill launch: {e:?}"))?;
    drop((gs, gp));
    Ok(y)
}

#[cfg(test)]
mod tests {
    #[test]
    fn source_generates_both_dtypes() {
        assert!(super::source(128, true).contains("unsigned short"));
        assert!(super::source(64, false).contains("#define N 64"));
    }
}
