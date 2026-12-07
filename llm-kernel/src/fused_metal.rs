//! Metal (Apple Silicon) versions of the fused recurrent-state kernels:
//! gated delta rule (decode / prefill) and Mamba-2 selective scan (decode /
//! prefill). Same math and memory behaviour as the CUDA kernels in
//! `fused_delta.rs` / `fused_mamba2.rs`: one threadgroup per (sequence, head),
//! one thread per state column/row held in registers, state read once and
//! written once. MSL is compiled once per (shape, storage dtype) and dispatched
//! on candle's command encoder (its hazard tracking orders our reads/writes).

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, MetalDevice, Tensor};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use candle_metal_kernels::utils::EncoderProvider;
use objc2_metal::MTLSize;

fn storage_fns(bf16: bool) -> (&'static str, &'static str, &'static str) {
    if bf16 {
        (
            "ushort",
            "return as_type<float>(uint(x) << 16);",
            "uint u = as_type<uint>(x); u += 0x7FFFu + ((u >> 16) & 1u); return ushort(u >> 16);",
        )
    } else {
        ("float", "return x;", "return x;")
    }
}

fn delta_source(d: usize, bf16: bool) -> String {
    let (ty, load, store) = storage_fns(bf16);
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;
#define D {d}
typedef {ty} store_t;
inline float ld(store_t x) {{ {load} }}
inline store_t st(float x) {{ {store} }}

kernel void gdn_decode(
    device store_t* pool [[buffer(0)]], device const uint* slots [[buffer(1)]],
    device const float* q [[buffer(2)]], device const float* k [[buffer(3)]], device const float* v [[buffer(4)]],
    device const float* decay [[buffer(5)]], device const float* beta [[buffer(6)]], device float* y [[buffer(7)]],
    constant int& H [[buffer(8)]], constant long& slot_stride [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]])
{{
    const uint j = tid.x;
    threadgroup float sk[D];
    threadgroup float sq[D];
    const int h = tg.x, b = tg.y;
    const long bh = (long)b * H + h;
    sk[j] = k[bh * D + j];
    sq[j] = q[bh * D + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device store_t* S = pool + (long)slots[b] * slot_stride + (long)h * D * D;
    const float dec = decay[bh], bt = beta[bh];
    float col[D];
    float vp = 0.f;
    for (int i = 0; i < D; ++i) {{ float s = ld(S[i * D + j]) * dec; col[i] = s; vp += s * sk[i]; }}
    const float delta = (v[bh * D + j] - vp) * bt;
    float acc = 0.f;
    for (int i = 0; i < D; ++i) {{ float s = col[i] + sk[i] * delta; acc += s * sq[i]; S[i * D + j] = st(s); }}
    y[bh * D + j] = acc;
}}

kernel void gdn_prefill(
    device store_t* pool [[buffer(0)]], constant uint& slot [[buffer(1)]],
    device const float* q [[buffer(2)]], device const float* k [[buffer(3)]], device const float* v [[buffer(4)]],
    device const float* decay [[buffer(5)]], device const float* beta [[buffer(6)]], device float* y [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& H [[buffer(9)]], constant long& slot_stride [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]])
{{
    const uint j = tid.x;
    threadgroup float sk[D];
    threadgroup float sq[D];
    const int h = tg.x;
    device store_t* S = pool + (long)slot * slot_stride + (long)h * D * D;
    float col[D];
    for (int i = 0; i < D; ++i) col[i] = ld(S[i * D + j]);
    for (int t = 0; t < T; ++t) {{
        const long th = (long)t * H + h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sk[j] = k[th * D + j];
        sq[j] = q[th * D + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float dec = decay[th], bt = beta[th];
        float vp = 0.f;
        for (int i = 0; i < D; ++i) {{ col[i] *= dec; vp += col[i] * sk[i]; }}
        const float delta = (v[th * D + j] - vp) * bt;
        float acc = 0.f;
        for (int i = 0; i < D; ++i) {{ col[i] += sk[i] * delta; acc += col[i] * sq[i]; }}
        y[th * D + j] = acc;
    }}
    for (int i = 0; i < D; ++i) S[i * D + j] = st(col[i]);
}}
"#
    )
}

fn mamba_source(n: usize, bf16: bool) -> String {
    let (ty, load, store) = storage_fns(bf16);
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;
#define N {n}
typedef {ty} store_t;
inline float ld(store_t x) {{ {load} }}
inline store_t st(float x) {{ {store} }}

kernel void m2_decode(
    device store_t* pool [[buffer(0)]], device const uint* slots [[buffer(1)]],
    device const float* x [[buffer(2)]], device const float* Bm [[buffer(3)]], device const float* Cm [[buffer(4)]],
    device const float* dt [[buffer(5)]], device const float* da [[buffer(6)]], device const float* Dv [[buffer(7)]],
    device float* y [[buffer(8)]], constant int& H [[buffer(9)]], constant int& P [[buffer(10)]],
    constant long& slot_stride [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]])
{{
    const uint p = tid.x, nt = ntg.x;
    threadgroup float sb[N];
    threadgroup float sc[N];
    const int h = tg.x, b = tg.y;
    const long bh = (long)b * H + h;
    for (uint i = p; i < N; i += nt) {{ sb[i] = Bm[bh * N + i]; sc[i] = Cm[bh * N + i]; }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device store_t* S = pool + (long)slots[b] * slot_stride + ((long)h * P + p) * N;
    const float a = da[bh], xv = x[bh * P + p], dx = dt[bh] * xv;
    float acc = 0.f;
    for (int n = 0; n < N; ++n) {{ float s = ld(S[n]) * a + dx * sb[n]; S[n] = st(s); acc += s * sc[n]; }}
    y[bh * P + p] = acc + Dv[h] * xv;
}}

kernel void m2_prefill(
    device store_t* pool [[buffer(0)]], constant uint& slot [[buffer(1)]],
    device const float* x [[buffer(2)]], device const float* Bm [[buffer(3)]], device const float* Cm [[buffer(4)]],
    device const float* dt [[buffer(5)]], device const float* da [[buffer(6)]], device const float* Dv [[buffer(7)]],
    device float* y [[buffer(8)]], constant int& T [[buffer(9)]], constant int& H [[buffer(10)]],
    constant int& P [[buffer(11)]], constant long& slot_stride [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]], uint2 ntg [[threads_per_threadgroup]])
{{
    const uint p = tid.x, nt = ntg.x;
    threadgroup float sb[N];
    threadgroup float sc[N];
    const int h = tg.x;
    device store_t* S = pool + (long)slot * slot_stride + ((long)h * P + p) * N;
    float row[N];
    for (int n = 0; n < N; ++n) row[n] = ld(S[n]);
    for (int t = 0; t < T; ++t) {{
        const long th = (long)t * H + h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = p; i < N; i += nt) {{ sb[i] = Bm[th * N + i]; sc[i] = Cm[th * N + i]; }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float a = da[th], xv = x[th * P + p], dx = dt[th] * xv;
        float acc = 0.f;
        for (int n = 0; n < N; ++n) {{ row[n] = row[n] * a + dx * sb[n]; acc += row[n] * sc[n]; }}
        y[th * P + p] = acc + Dv[h] * xv;
    }}
    for (int n = 0; n < N; ++n) S[n] = st(row[n]);
}}
"#
    )
}

/// Compile (once) and return a pipeline for `func` from `src`.
fn pipeline(dev: &MetalDevice, key: String, src: impl FnOnce() -> String, func: &str) -> Result<ComputePipeline> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<String, ComputePipeline>>> = OnceLock::new();
    let full = format!("{key}/{func}");
    let mut cache = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("metal pipeline cache poisoned"))?;
    if let Some(p) = cache.get(&full) {
        return Ok(p.clone());
    }
    let lib = dev
        .device()
        .new_library_with_source(&src(), None)
        .map_err(|e| anyhow!("Metal compile ({key}) failed: {e:?}"))?;
    let f = lib.get_function(func, None).map_err(|e| anyhow!("Metal function {func}: {e:?}"))?;
    let p = dev
        .device()
        .new_compute_pipeline_state_with_function(&f)
        .map_err(|e| anyhow!("Metal pipeline {func}: {e:?}"))?;
    cache.insert(full, p.clone());
    Ok(p)
}

/// One thread per row element; the kernels need the whole row in one
/// threadgroup, so a pipeline whose register use caps the group below the row
/// width is an explicit error, never an aborted dispatch.
fn threadgroup(pipe: &ComputePipeline, width: usize) -> Result<MTLSize> {
    let max = pipe.max_total_threads_per_threadgroup();
    if width == 0 || width > max {
        bail!("fused_metal: row width {width} does not fit a threadgroup (pipeline max {max})");
    }
    Ok(MTLSize { width, height: 1, depth: 1 })
}

fn metal_dev(t: &Tensor) -> Result<MetalDevice> {
    match t.device() {
        candle_core::Device::Metal(m) => Ok(m.clone()),
        _ => bail!("fused_metal: Metal tensors expected"),
    }
}

/// (buffer, byte offset) of a contiguous Metal tensor.
macro_rules! buf {
    ($guard:expr, $layout:expr, $dt:expr) => {{
        let st: &candle_core::Storage = &$guard;
        let candle_core::Storage::Metal(ms) = st else { bail!("expected Metal storage") };
        (ms.buffer(), $layout.start_offset() * $dt.size_in_bytes())
    }};
}

fn pool_bf16(pool: &Tensor) -> Result<bool> {
    match pool.dtype() {
        DType::BF16 => Ok(true),
        DType::F32 => Ok(false),
        other => bail!("fused_metal: state pool dtype {other:?} unsupported"),
    }
}

fn f32c(t: &Tensor) -> Result<Tensor> {
    Ok(t.to_dtype(DType::F32)?.contiguous()?)
}

/// Gated delta rule decode (see `fused_delta::gated_delta_decode`).
pub fn gated_delta_decode(pool: &Tensor, slots: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<Tensor> {
    let dev = metal_dev(pool)?;
    let (b, h, d) = q.dims3()?;
    crate::launch_checks::gated_delta("fused_metal gdn_decode", q, k, v, decay, beta)?;
    crate::launch_checks::slot_list("fused_metal gdn_decode", slots, b)?;
    if b == 0 || h == 0 {
        return Ok(Tensor::zeros((b, h, d), DType::F32, pool.device())?);
    }
    let bf16 = pool_bf16(pool)?;
    if pool.dim(1)? != h * d * d || !pool.is_contiguous() || d == 0 || d > 256 {
        bail!("fused_metal gdn_decode: unsupported layout");
    }
    let pipe = pipeline(&dev, format!("gdn_{d}_{bf16}"), || delta_source(d, bf16), "gdn_decode")?;
    let (q, k, v, decay, beta) = (f32c(q)?, f32c(k)?, f32c(v)?, f32c(decay)?, f32c(beta)?);
    let slots = slots.to_dtype(DType::U32)?.contiguous()?;
    let y = Tensor::zeros((b, h, d), DType::F32, pool.device())?;
    let (gp, lp) = pool.storage_and_layout();
    let (gs, ls) = slots.storage_and_layout();
    let ins: Vec<_> = [&q, &k, &v, &decay, &beta].iter().map(|t| t.storage_and_layout()).collect();
    let (gy, ly) = y.storage_and_layout();
    let guard = dev.command_encoder()?;
    let ep = &guard;
    let enc_h = ep.encoder();
    let enc: &ComputeCommandEncoder = enc_h.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    let (pb, po) = buf!(gp, lp, pool.dtype());
    enc.set_output_buffer(0, Some(pb), po);
    let (sb, so) = buf!(gs, ls, DType::U32);
    enc.set_input_buffer(1, Some(sb), so);
    for (i, (g, l)) in ins.iter().enumerate() {
        let (bb, oo) = buf!(g, l, DType::F32);
        enc.set_input_buffer(2 + i, Some(bb), oo);
    }
    let (yb, yo) = buf!(gy, ly, DType::F32);
    enc.set_output_buffer(7, Some(yb), yo);
    enc.set_bytes(8, &(h as i32));
    enc.set_bytes(9, &((h * d * d) as i64));
    enc.dispatch_thread_groups(MTLSize { width: h, height: b, depth: 1 }, threadgroup(&pipe, d)?);
    drop(guard);
    drop((gp, gs, ins, gy));
    Ok(y)
}

/// Gated delta rule prefill for one sequence (see `fused_delta::gated_delta_prefill`).
pub fn gated_delta_prefill(pool: &Tensor, slot: u32, q: &Tensor, k: &Tensor, v: &Tensor, decay: &Tensor, beta: &Tensor) -> Result<Tensor> {
    let dev = metal_dev(pool)?;
    let (t, h, d) = q.dims3()?;
    crate::launch_checks::gated_delta("fused_metal gdn_prefill", q, k, v, decay, beta)?;
    crate::launch_checks::host_slot("fused_metal gdn_prefill", slot, pool)?;
    if t == 0 || h == 0 {
        return Ok(Tensor::zeros((t, h, d), DType::F32, pool.device())?);
    }
    let bf16 = pool_bf16(pool)?;
    if pool.dim(1)? != h * d * d || !pool.is_contiguous() || d == 0 || d > 256 {
        bail!("fused_metal gdn_prefill: unsupported layout");
    }
    let pipe = pipeline(&dev, format!("gdn_{d}_{bf16}"), || delta_source(d, bf16), "gdn_prefill")?;
    let (q, k, v, decay, beta) = (f32c(q)?, f32c(k)?, f32c(v)?, f32c(decay)?, f32c(beta)?);
    let y = Tensor::zeros((t, h, d), DType::F32, pool.device())?;
    let (gp, lp) = pool.storage_and_layout();
    let ins: Vec<_> = [&q, &k, &v, &decay, &beta].iter().map(|x| x.storage_and_layout()).collect();
    let (gy, ly) = y.storage_and_layout();
    let guard = dev.command_encoder()?;
    let ep = &guard;
    let enc_h = ep.encoder();
    let enc: &ComputeCommandEncoder = enc_h.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    let (pb, po) = buf!(gp, lp, pool.dtype());
    enc.set_output_buffer(0, Some(pb), po);
    enc.set_bytes(1, &slot);
    for (i, (g, l)) in ins.iter().enumerate() {
        let (bb, oo) = buf!(g, l, DType::F32);
        enc.set_input_buffer(2 + i, Some(bb), oo);
    }
    let (yb, yo) = buf!(gy, ly, DType::F32);
    enc.set_output_buffer(7, Some(yb), yo);
    enc.set_bytes(8, &(t as i32));
    enc.set_bytes(9, &(h as i32));
    enc.set_bytes(10, &((h * d * d) as i64));
    enc.dispatch_thread_groups(MTLSize { width: h, height: 1, depth: 1 }, threadgroup(&pipe, d)?);
    drop(guard);
    drop((gp, ins, gy));
    Ok(y)
}

/// Mamba-2 decode (see `fused_mamba2::decode`).
#[allow(clippy::too_many_arguments)]
pub fn mamba2_decode(pool: &Tensor, slots: &Tensor, x: &Tensor, b_exp: &Tensor, c_exp: &Tensor, dt: &Tensor, da: &Tensor, d_skip: &Tensor) -> Result<Tensor> {
    let dev = metal_dev(pool)?;
    let (b, h, p) = x.dims3()?;
    let n = b_exp.dim(2)?;
    crate::launch_checks::mamba2("fused_metal m2_decode", x, b_exp, c_exp, dt, da, d_skip)?;
    crate::launch_checks::slot_list("fused_metal m2_decode", slots, b)?;
    if b == 0 || h == 0 {
        return Ok(Tensor::zeros((b, h, p), DType::F32, pool.device())?);
    }
    let bf16 = pool_bf16(pool)?;
    if pool.dim(1)? != h * p * n || !pool.is_contiguous() || n == 0 || n > 256 || p == 0 || p > 1024 {
        bail!("fused_metal m2_decode: unsupported layout");
    }
    let pipe = pipeline(&dev, format!("m2_{n}_{bf16}"), || mamba_source(n, bf16), "m2_decode")?;
    let (x, bm, cm, dt, da, dv) = (f32c(x)?, f32c(b_exp)?, f32c(c_exp)?, f32c(dt)?, f32c(da)?, f32c(d_skip)?);
    let slots = slots.to_dtype(DType::U32)?.contiguous()?;
    let y = Tensor::zeros((b, h, p), DType::F32, pool.device())?;
    let (gp, lp) = pool.storage_and_layout();
    let (gs, ls) = slots.storage_and_layout();
    let ins: Vec<_> = [&x, &bm, &cm, &dt, &da, &dv].iter().map(|t| t.storage_and_layout()).collect();
    let (gy, ly) = y.storage_and_layout();
    let guard = dev.command_encoder()?;
    let ep = &guard;
    let enc_h = ep.encoder();
    let enc: &ComputeCommandEncoder = enc_h.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    let (pb, po) = buf!(gp, lp, pool.dtype());
    enc.set_output_buffer(0, Some(pb), po);
    let (sb, so) = buf!(gs, ls, DType::U32);
    enc.set_input_buffer(1, Some(sb), so);
    for (i, (g, l)) in ins.iter().enumerate() {
        let (bb, oo) = buf!(g, l, DType::F32);
        enc.set_input_buffer(2 + i, Some(bb), oo);
    }
    let (yb, yo) = buf!(gy, ly, DType::F32);
    enc.set_output_buffer(8, Some(yb), yo);
    enc.set_bytes(9, &(h as i32));
    enc.set_bytes(10, &(p as i32));
    enc.set_bytes(11, &((h * p * n) as i64));
    enc.dispatch_thread_groups(MTLSize { width: h, height: b, depth: 1 }, threadgroup(&pipe, p)?);
    drop(guard);
    drop((gp, gs, ins, gy));
    Ok(y)
}

/// Mamba-2 prefill for one sequence (see `fused_mamba2::prefill`).
#[allow(clippy::too_many_arguments)]
pub fn mamba2_prefill(pool: &Tensor, slot: u32, x: &Tensor, b_exp: &Tensor, c_exp: &Tensor, dt: &Tensor, da: &Tensor, d_skip: &Tensor) -> Result<Tensor> {
    let dev = metal_dev(pool)?;
    let (t, h, p) = x.dims3()?;
    let n = b_exp.dim(2)?;
    crate::launch_checks::mamba2("fused_metal m2_prefill", x, b_exp, c_exp, dt, da, d_skip)?;
    crate::launch_checks::host_slot("fused_metal m2_prefill", slot, pool)?;
    if t == 0 || h == 0 {
        return Ok(Tensor::zeros((t, h, p), DType::F32, pool.device())?);
    }
    let bf16 = pool_bf16(pool)?;
    if pool.dim(1)? != h * p * n || !pool.is_contiguous() || n == 0 || n > 256 || p == 0 || p > 1024 {
        bail!("fused_metal m2_prefill: unsupported layout");
    }
    let pipe = pipeline(&dev, format!("m2_{n}_{bf16}"), || mamba_source(n, bf16), "m2_prefill")?;
    let (x, bm, cm, dt, da, dv) = (f32c(x)?, f32c(b_exp)?, f32c(c_exp)?, f32c(dt)?, f32c(da)?, f32c(d_skip)?);
    let y = Tensor::zeros((t, h, p), DType::F32, pool.device())?;
    let (gp, lp) = pool.storage_and_layout();
    let ins: Vec<_> = [&x, &bm, &cm, &dt, &da, &dv].iter().map(|tt| tt.storage_and_layout()).collect();
    let (gy, ly) = y.storage_and_layout();
    let guard = dev.command_encoder()?;
    let ep = &guard;
    let enc_h = ep.encoder();
    let enc: &ComputeCommandEncoder = enc_h.as_ref();
    enc.set_compute_pipeline_state(&pipe);
    let (pb, po) = buf!(gp, lp, pool.dtype());
    enc.set_output_buffer(0, Some(pb), po);
    enc.set_bytes(1, &slot);
    for (i, (g, l)) in ins.iter().enumerate() {
        let (bb, oo) = buf!(g, l, DType::F32);
        enc.set_input_buffer(2 + i, Some(bb), oo);
    }
    let (yb, yo) = buf!(gy, ly, DType::F32);
    enc.set_output_buffer(8, Some(yb), yo);
    enc.set_bytes(9, &(t as i32));
    enc.set_bytes(10, &(h as i32));
    enc.set_bytes(11, &(p as i32));
    enc.set_bytes(12, &((h * p * n) as i64));
    enc.dispatch_thread_groups(MTLSize { width: h, height: 1, depth: 1 }, threadgroup(&pipe, p)?);
    drop(guard);
    drop((gp, ins, gy));
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// CPU reference of one gated-delta decode step for (b, h).
    #[test]
    fn metal_kernels_match_cpu_reference() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            eprintln!("no Metal device: skipping");
            return Ok(());
        };
        let (b, h, d) = (2usize, 3usize, 16usize);
        let cpu = Device::Cpu;
        let state0 = Tensor::randn(0f32, 0.3, (4, h * d * d), &cpu)?;
        let q = Tensor::randn(0f32, 1.0, (b, h, d), &cpu)?;
        let k = Tensor::randn(0f32, 1.0, (b, h, d), &cpu)?;
        let v = Tensor::randn(0f32, 1.0, (b, h, d), &cpu)?;
        let decay = Tensor::rand(0.5f32, 1.0, (b, h), &cpu)?;
        let beta = Tensor::rand(0.0f32, 1.0, (b, h), &cpu)?;
        let slots = Tensor::new(&[1u32, 3u32], &cpu)?;
        // CPU reference (same formulation as the tensor path).
        let st = state0.index_select(&slots, 0)?.reshape((b, h, d, d))?.broadcast_mul(&decay.reshape((b, h, 1, 1))?)?;
        let vp = st.broadcast_mul(&k.unsqueeze(3)?)?.sum(2)?;
        let delta = (&v - vp)?.broadcast_mul(&beta.reshape((b, h, 1))?)?;
        let new_st = (st + k.unsqueeze(3)?.broadcast_mul(&delta.unsqueeze(2)?)?)?;
        let y_ref = new_st.broadcast_mul(&q.unsqueeze(3)?)?.sum(2)?;
        // Metal fused.
        let pool = state0.to_device(&dev)?;
        let y = gated_delta_decode(
            &pool, &slots.to_device(&dev)?, &q.to_device(&dev)?, &k.to_device(&dev)?, &v.to_device(&dev)?,
            &decay.to_device(&dev)?, &beta.to_device(&dev)?,
        )?;
        let err = (y.to_device(&cpu)? - &y_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err < 1e-3, "gdn_decode max err {err}");
        let st_new = pool.to_device(&cpu)?.index_select(&slots, 0)?.reshape((b, h, d, d))?;
        let serr = (st_new - new_st)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(serr < 1e-3, "gdn_decode state err {serr}");

        // Mamba-2 decode.
        let (p, n) = (8usize, 16usize);
        let pool0 = Tensor::randn(0f32, 0.3, (4, h * p * n), &cpu)?;
        let x = Tensor::randn(0f32, 1.0, (b, h, p), &cpu)?;
        let bm = Tensor::randn(0f32, 1.0, (b, h, n), &cpu)?;
        let cm = Tensor::randn(0f32, 1.0, (b, h, n), &cpu)?;
        let dt = Tensor::rand(0.0f32, 1.0, (b, h), &cpu)?;
        let da = Tensor::rand(0.5f32, 1.0, (b, h), &cpu)?;
        let dskip = Tensor::randn(0f32, 1.0, h, &cpu)?;
        let s = pool0.index_select(&slots, 0)?.reshape((b, h, p, n))?;
        let ns = (s.broadcast_mul(&da.reshape((b, h, 1, 1))?)?
            + x.unsqueeze(3)?.broadcast_mul(&dt.reshape((b, h, 1, 1))?)?.broadcast_mul(&bm.unsqueeze(2)?)?)?;
        let yr = (ns.broadcast_mul(&cm.unsqueeze(2)?)?.sum(3)? + x.broadcast_mul(&dskip.reshape((1, h, 1))?)?)?;
        let mp = pool0.to_device(&dev)?;
        let ym = mamba2_decode(
            &mp, &slots.to_device(&dev)?, &x.to_device(&dev)?, &bm.to_device(&dev)?, &cm.to_device(&dev)?,
            &dt.to_device(&dev)?, &da.to_device(&dev)?, &dskip.to_device(&dev)?,
        )?;
        let merr = (ym.to_device(&cpu)? - yr)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(merr < 1e-3, "m2_decode max err {merr}");
        Ok(())
    }
}
