//! Fused elementwise blocks used by every transformer family:
//! - `gated_act`:    `act(gate) * up`  (SwiGLU / GeGLU / ReLU^2-gated MLPs)
//! - `add_rms_norm`: `sum = x + y; out = rms_norm(sum) * w` (residual + norm),
//!   returning both the residual sum and the normalized tensor.
//!
//! One kernel instead of 2-3 launches and one fewer full-size intermediate.
//! CUDA (NVRTC, also F16) and Metal (MSL) kernels for F32/BF16 activations; any other
//! device/dtype uses the exact candle composition. The choice is a pure
//! function of device + dtype + shape, never a try-and-fall-back.

#[cfg(any(feature = "cuda", feature = "metal"))]
use anyhow::bail;
use anyhow::{anyhow, Result};
use candle_core::{DType, Device, Tensor};

/// Gate activation of a gated MLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateAct {
    Silu,
    GeluTanh,
    Relu2,
    /// `x * sigmoid(1.702 * x)`.
    GeluQuick,
}

/// Body of a CUDA function storing float `x` as BF16, rounded to nearest even.
/// NaN is kept apart: CUDA's own is `0x7FFFFFFF`, which rounding would carry
/// into the sign bit and store as -0.0, so a broken step would look sound.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const BF16_STORE: &str = "unsigned int u = __float_as_uint(x); \
    if (x != x) return (unsigned short)((u >> 16) | 0x40u); \
    u += 0x7FFFu + ((u >> 16) & 1u); return (unsigned short)(u >> 16);";

/// Bodies converting between a stored F16 `x` and float, for CUDA sources.
#[cfg(feature = "cuda")]
pub(crate) const F16_LOAD: &str =
    r#"float r; asm("{ .reg .f16 h; mov.b16 h, %1; cvt.f32.f16 %0, h; }" : "=f"(r) : "h"(x)); return r;"#;
#[cfg(feature = "cuda")]
pub(crate) const F16_STORE: &str =
    r#"unsigned short r; asm("{ .reg .f16 h; cvt.rn.f16.f32 h, %1; mov.b16 %0, h; }" : "=h"(r) : "f"(x)); return r;"#;

impl GateAct {
    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn id(self) -> i32 {
        match self {
            GateAct::Silu => 0,
            GateAct::GeluTanh => 1,
            GateAct::Relu2 => 2,
            GateAct::GeluQuick => 3,
        }
    }
    fn compose(self, gate: &Tensor) -> Result<Tensor> {
        Ok(match self {
            GateAct::Silu => (gate * candle_nn::ops::sigmoid(gate)?)?,
            GateAct::GeluTanh => gate.gelu()?,
            GateAct::Relu2 => gate.relu()?.sqr()?,
            GateAct::GeluQuick => (gate * candle_nn::ops::sigmoid(&(gate * 1.702)?)?)?,
        })
    }
}

/// Promote two operands like the executor's Add/Mul arms: F32 if either is
/// F32, else the lhs dtype.
fn align(a: Tensor, b: Tensor) -> Result<(Tensor, Tensor)> {
    if a.dtype() == b.dtype() {
        return Ok((a, b));
    }
    if a.dtype() == DType::F32 || b.dtype() == DType::F32 {
        return Ok((a.to_dtype(DType::F32)?, b.to_dtype(DType::F32)?));
    }
    let d = a.dtype();
    Ok((a, b.to_dtype(d)?))
}

fn kernel_dtype_ok(dt: DType, dev: &Device) -> bool {
    matches!(dt, DType::F32 | DType::BF16) || (dt == DType::F16 && dev.is_cuda())
}

fn device_kernels(dev: &Device) -> bool {
    match dev {
        Device::Cuda(_) => cfg!(feature = "cuda") && crate::fused_delta::nvrtc_available(),
        Device::Metal(_) => cfg!(feature = "metal"),
        _ => false,
    }
}

/// `act(gate) * up`.
pub fn gated_act(gate: &Tensor, up: &Tensor, act: GateAct) -> Result<Tensor> {
    let gate = act.compose_input(gate)?;
    let (gate, up) = align(gate, up.clone())?;
    if gate.dims() == up.dims() && gate.elem_count() > 0 && kernel_dtype_ok(gate.dtype(), gate.device()) && device_kernels(gate.device()) {
        return run_gated(&gate.contiguous()?, &up.contiguous()?, act);
    }
    let a = act.compose(&gate)?;
    Ok(a.broadcast_mul(&up)?)
}

impl GateAct {
    // Hook kept for symmetry with the executor (no input transform today).
    fn compose_input(self, gate: &Tensor) -> Result<Tensor> {
        Ok(gate.clone())
    }
}

/// `(x + y, rms_norm(x + y) * w)`; `w` is the prepared norm weight
/// (length = last dim). Shapes where `w` doesn't span the last dim use the
/// composition (e.g. per-head QK-norm weights).
pub fn add_rms_norm(x: &Tensor, y: &Tensor, w: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    let (x, y) = align(x.clone(), y.clone())?;
    let d = *x.dims().last().ok_or_else(|| anyhow!("add_rms_norm: scalar input"))?;
    let w = if w.dtype() == x.dtype() { w.clone() } else { w.to_dtype(x.dtype())? };
    if x.dims() == y.dims() && d > 0 && x.elem_count() > 0 && w.elem_count() == d && kernel_dtype_ok(x.dtype(), x.device()) && device_kernels(x.device()) {
        return run_add_rms(&x.contiguous()?, &y.contiguous()?, &w.contiguous()?, eps);
    }
    let sum = x.broadcast_add(&y)?;
    let out = candle_nn::ops::rms_norm(&sum.contiguous()?, &w, eps)?;
    Ok((sum, out))
}

#[cfg(feature = "cuda")]
fn cuda_source(dt: DType) -> String {
    let (ty, load, store) = match dt {
        DType::BF16 => (
            "unsigned short",
            "return __uint_as_float(((unsigned int)(x)) << 16);",
            BF16_STORE,
        ),
        DType::F16 => ("unsigned short", F16_LOAD, F16_STORE),
        _ => ("float", "return x;", "return x;"),
    };
    format!(
        r#"
typedef {ty} T;
__device__ __forceinline__ float ld(T x) {{ {load} }}
__device__ __forceinline__ T st(float x) {{ {store} }}
__device__ __forceinline__ float act_fn(float g, int act) {{
    if (act == 0) return g / (1.f + __expf(-g));
    if (act == 1) {{ float c = 0.7978845608f * (g + 0.044715f * g * g * g); return 0.5f * g * (1.f + tanhf(c)); }}
    if (act == 3) return g / (1.f + __expf(-1.702f * g));
    float r = g > 0.f ? g : 0.f; return r * r;
}}
// Four values per thread, moved together when the buffers are aligned for it.
struct __align__(4 * sizeof(T)) T4 {{ T v[4]; }};
extern "C" __global__ void gated_act(const T* __restrict__ g, const T* __restrict__ u, T* __restrict__ o, long long n, int act) {{
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n && (((size_t)g | (size_t)u | (size_t)o) & (sizeof(T4) - 1)) == 0) {{
        const T4 a = *(const T4*)(g + i), b = *(const T4*)(u + i);
        T4 r;
        #pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = st(act_fn(ld(a.v[j]), act) * ld(b.v[j]));
        *(T4*)(o + i) = r;
        return;
    }}
    for (long long j = i; j < i + 4 && j < n; ++j) o[j] = st(act_fn(ld(g[j]), act) * ld(u[j]));
}}
extern "C" __global__ void add_rms(const T* __restrict__ x, const T* __restrict__ y, const T* __restrict__ w,
                                   T* __restrict__ sum, T* __restrict__ out, int D, float eps) {{
    __shared__ float red[256];
    const long long r = blockIdx.x;
    const T* xr = x + r * D; const T* yr = y + r * D; T* sr = sum + r * D; T* orow = out + r * D;
    float acc = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {{
        T s = st(ld(xr[i]) + ld(yr[i]));
        sr[i] = s;
        float f = ld(s);
        acc += f * f;
    }}
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {{ if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k]; __syncthreads(); }}
    const float rinv = rsqrtf(red[0] / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) orow[i] = st(ld(sr[i]) * rinv * ld(w[i]));
}}
"#
    )
}

#[cfg(feature = "metal")]
fn metal_source(bf16: bool) -> String {
    let (ty, load, store) = if bf16 {
        (
            "ushort",
            "return as_type<float>(uint(x) << 16);",
            "uint u = as_type<uint>(x); u += 0x7FFFu + ((u >> 16) & 1u); return ushort(u >> 16);",
        )
    } else {
        ("float", "return x;", "return x;")
    };
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;
typedef {ty} T;
inline float ld(T x) {{ {load} }}
inline T st(float x) {{ {store} }}
inline float act_fn(float g, int act) {{
    if (act == 0) return g / (1.f + exp(-g));
    if (act == 1) {{ float c = 0.7978845608f * (g + 0.044715f * g * g * g); return 0.5f * g * (1.f + precise::tanh(c)); }}
    if (act == 3) return g / (1.f + exp(-1.702f * g));
    float r = g > 0.f ? g : 0.f; return r * r;
}}
kernel void gated_act(device const T* g [[buffer(0)]], device const T* u [[buffer(1)]], device T* o [[buffer(2)]],
                      constant long& n [[buffer(3)]], constant int& act [[buffer(4)]], uint i [[thread_position_in_grid]]) {{
    if ((long)i < n) o[i] = st(act_fn(ld(g[i]), act) * ld(u[i]));
}}
kernel void add_rms(device const T* x [[buffer(0)]], device const T* y [[buffer(1)]], device const T* w [[buffer(2)]],
                    device T* sum [[buffer(3)]], device T* out [[buffer(4)]], constant int& D [[buffer(5)]],
                    constant float& eps [[buffer(6)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]],
                    uint2 ntg [[threads_per_threadgroup]]) {{
    threadgroup float red[256];
    const long r = tg.x; const uint t = tid.x, nt = ntg.x;
    device const T* xr = x + r * D; device const T* yr = y + r * D; device T* sr = sum + r * D; device T* orow = out + r * D;
    float acc = 0.f;
    for (int i = t; i < D; i += nt) {{ T s = st(ld(xr[i]) + ld(yr[i])); sr[i] = s; float f = ld(s); acc += f * f; }}
    red[t] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = nt / 2; k > 0; k >>= 1) {{ if (t < k) red[t] += red[t + k]; threadgroup_barrier(mem_flags::mem_threadgroup); }}
    const float rinv = rsqrt(red[0] / (float)D + eps);
    for (int i = t; i < D; i += nt) orow[i] = st(ld(sr[i]) * rinv * ld(w[i]));
}}
"#
    )
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(unused_variables))]
fn run_gated(gate: &Tensor, up: &Tensor, act: GateAct) -> Result<Tensor> {
    // SAFETY: the kernel launched below writes every element.
    let out = unsafe { Tensor::empty(gate.shape(), gate.dtype(), gate.device())? };
    match gate.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda::gated(gate, up, &out, act),
        #[cfg(feature = "metal")]
        Device::Metal(_) => metal::gated(gate, up, &out, act),
        _ => Err(anyhow!("fused gated_act: no kernel for this device")),
    }?;
    Ok(out)
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(unused_variables))]
fn run_add_rms(x: &Tensor, y: &Tensor, w: &Tensor, eps: f32) -> Result<(Tensor, Tensor)> {
    // SAFETY: the kernel launched below writes every element.
    let sum = unsafe { Tensor::empty(x.shape(), x.dtype(), x.device())? };
    // SAFETY: the kernel launched below writes every element.
    let out = unsafe { Tensor::empty(x.shape(), x.dtype(), x.device())? };
    match x.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda::add_rms(x, y, w, &sum, &out, eps),
        #[cfg(feature = "metal")]
        Device::Metal(_) => metal::add_rms(x, y, w, &sum, &out, eps),
        _ => Err(anyhow!("fused add_rms_norm: no kernel for this device")),
    }?;
    Ok((sum, out))
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};

    fn ptx(dt: DType) -> Result<(String, String)> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static P: OnceLock<Mutex<HashMap<String, String>>> = OnceLock::new();
        let module = format!("llm_elem_{}", dt.as_str());
        let mut c = P.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        if let Some(p) = c.get(&module) {
            return Ok((module, p.clone()));
        }
        let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(cuda_source(dt))
            .map_err(|e| anyhow!("NVRTC compile of {module} failed: {e:?}"))?
            .to_src();
        c.insert(module.clone(), p.clone());
        Ok((module, p))
    }

    fn v<'a, U: candle_core::cuda_backend::CudaDType>(s: &'a candle_core::Storage, l: &candle_core::Layout) -> Result<CudaView<'a, U>> {
        let candle_core::Storage::Cuda(cs) = s else { bail!("expected CUDA storage") };
        Ok(cs.as_cuda_slice::<U>()?.slice(l.start_offset()..))
    }

    macro_rules! with_views {
        ($dt:expr, [$($t:ident),*], $body:expr) => {{
            $( let $t = $t.storage_and_layout(); )*
            match $dt {
                DType::BF16 => {
                    $( let $t = v::<half::bf16>(&$t.0, $t.1)?; )*
                    $body
                }
                DType::F16 => {
                    $( let $t = v::<half::f16>(&$t.0, $t.1)?; )*
                    $body
                }
                _ => {
                    $( let $t = v::<f32>(&$t.0, $t.1)?; )*
                    $body
                }
            }
        }};
    }

    pub(super) fn gated(g: &Tensor, u: &Tensor, o: &Tensor, act: GateAct) -> Result<()> {
        let Device::Cuda(cd) = g.device() else { bail!("CUDA expected") };
        let dt = g.dtype();
        let (module, p) = ptx(dt)?;
        let func = cd.get_or_load_custom_func("gated_act", &module, &p)?;
        let n = g.elem_count() as i64;
        let a = act.id();
        let cfg = LaunchConfig { grid_dim: (((n + 1023) / 1024) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (gg, uu, oo) = (g, u, o);
        with_views!(dt, [gg, uu, oo], {
            let mut b = func.builder();
            b.arg(&gg).arg(&uu).arg(&oo).arg(&n).arg(&a);
            // SAFETY: args match `gated_act`; buffers hold n elements (same shape, contiguous).
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("gated_act launch: {e:?}"))?;
        });
        Ok(())
    }

    pub(super) fn add_rms(x: &Tensor, y: &Tensor, w: &Tensor, sum: &Tensor, out: &Tensor, eps: f32) -> Result<()> {
        let Device::Cuda(cd) = x.device() else { bail!("CUDA expected") };
        let dt = x.dtype();
        let (module, p) = ptx(dt)?;
        let func = cd.get_or_load_custom_func("add_rms", &module, &p)?;
        let d = *x.dims().last().ok_or_else(|| anyhow!("scalar"))? as i32;
        let rows = (x.elem_count() / d as usize) as u32;
        let cfg = LaunchConfig { grid_dim: (rows, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (xx, yy, ww, ss, oo) = (x, y, w, sum, out);
        with_views!(dt, [xx, yy, ww, ss, oo], {
            let mut b = func.builder();
            b.arg(&xx).arg(&yy).arg(&ww).arg(&ss).arg(&oo).arg(&d).arg(&eps);
            // SAFETY: args match `add_rms`; rows*D elements per buffer, w has D.
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("add_rms launch: {e:?}"))?;
        });
        Ok(())
    }
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;
    use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
    use candle_metal_kernels::utils::EncoderProvider;
    use objc2_metal::MTLSize;

    fn pipe(dev: &candle_core::MetalDevice, bf16: bool, f: &str) -> Result<ComputePipeline> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static C: OnceLock<Mutex<HashMap<(bool, String), ComputePipeline>>> = OnceLock::new();
        let mut c = C.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("pipeline cache poisoned"))?;
        if let Some(p) = c.get(&(bf16, f.to_string())) {
            return Ok(p.clone());
        }
        let lib = dev.device().new_library_with_source(&metal_source(bf16), None).map_err(|e| anyhow!("Metal compile: {e:?}"))?;
        let func = lib.get_function(f, None).map_err(|e| anyhow!("Metal fn {f}: {e:?}"))?;
        let p = dev.device().new_compute_pipeline_state_with_function(&func).map_err(|e| anyhow!("Metal pipeline: {e:?}"))?;
        c.insert((bf16, f.to_string()), p.clone());
        Ok(p)
    }

    fn mdev(t: &Tensor) -> Result<candle_core::MetalDevice> {
        match t.device() {
            Device::Metal(m) => Ok(m.clone()),
            _ => bail!("Metal expected"),
        }
    }

    macro_rules! bind {
        ($enc:expr, $idx:expr, $t:expr, out) => {{
            let (g, l) = $t.storage_and_layout();
            let st: &candle_core::Storage = &g;
            let candle_core::Storage::Metal(ms) = st else { bail!("expected Metal storage") };
            $enc.set_output_buffer($idx, Some(ms.buffer()), l.start_offset() * $t.dtype().size_in_bytes());
        }};
        ($enc:expr, $idx:expr, $t:expr, in) => {{
            let (g, l) = $t.storage_and_layout();
            let st: &candle_core::Storage = &g;
            let candle_core::Storage::Metal(ms) = st else { bail!("expected Metal storage") };
            $enc.set_input_buffer($idx, Some(ms.buffer()), l.start_offset() * $t.dtype().size_in_bytes());
        }};
    }

    pub(super) fn gated(g: &Tensor, u: &Tensor, o: &Tensor, act: GateAct) -> Result<()> {
        let dev = mdev(g)?;
        let p = pipe(&dev, g.dtype() == DType::BF16, "gated_act")?;
        let guard = dev.command_encoder()?;
        let ep = &guard;
        let eh = ep.encoder();
        let enc: &ComputeCommandEncoder = eh.as_ref();
        enc.set_compute_pipeline_state(&p);
        bind!(enc, 0, g, in);
        bind!(enc, 1, u, in);
        bind!(enc, 2, o, out);
        let n = g.elem_count() as i64;
        enc.set_bytes(3, &n);
        enc.set_bytes(4, &act.id());
        let tg = 256usize;
        enc.dispatch_thread_groups(MTLSize { width: (n as usize).div_ceil(tg), height: 1, depth: 1 }, MTLSize { width: tg, height: 1, depth: 1 });
        Ok(())
    }

    pub(super) fn add_rms(x: &Tensor, y: &Tensor, w: &Tensor, sum: &Tensor, out: &Tensor, eps: f32) -> Result<()> {
        let dev = mdev(x)?;
        let p = pipe(&dev, x.dtype() == DType::BF16, "add_rms")?;
        let d = *x.dims().last().ok_or_else(|| anyhow!("scalar"))? as i32;
        let rows = x.elem_count() / d as usize;
        let guard = dev.command_encoder()?;
        let ep = &guard;
        let eh = ep.encoder();
        let enc: &ComputeCommandEncoder = eh.as_ref();
        enc.set_compute_pipeline_state(&p);
        bind!(enc, 0, x, in);
        bind!(enc, 1, y, in);
        bind!(enc, 2, w, in);
        bind!(enc, 3, sum, out);
        bind!(enc, 4, out, out);
        enc.set_bytes(5, &d);
        enc.set_bytes(6, &eps);
        enc.dispatch_thread_groups(MTLSize { width: rows, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fused (when this device has kernels) vs composition; on CPU this checks
    /// the composition itself against a hand-computed reference.
    fn devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut v = vec![Device::Cpu];
        #[cfg(feature = "metal")]
        if let Ok(d) = Device::new_metal(0) {
            v.push(d);
        }
        #[cfg(feature = "cuda")]
        if let Ok(d) = Device::new_cuda(0) {
            v.push(d);
        }
        v
    }

    #[test]
    fn gated_act_matches_reference() -> Result<()> {
        let g = Tensor::randn(0f32, 2.0, (3, 37), &Device::Cpu)?;
        let u = Tensor::randn(0f32, 1.0, (3, 37), &Device::Cpu)?;
        for dev in devices() {
            for act in [GateAct::Silu, GateAct::GeluTanh, GateAct::Relu2, GateAct::GeluQuick] {
                let want = act.compose(&g)?.mul(&u)?;
                let got = gated_act(&g.to_device(&dev)?, &u.to_device(&dev)?, act)?.to_device(&Device::Cpu)?;
                let err = (got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(err < 1e-4, "{dev:?} {act:?} err {err}");
                // Buffers that do not start at a multiple of four values.
                let cut = |t: &Tensor| t.flatten_all()?.to_device(&dev)?.narrow(0, 1, 110);
                let got = gated_act(&cut(&g)?, &cut(&u)?, act)?.to_device(&Device::Cpu)?;
                let err = (got - want.flatten_all()?.narrow(0, 1, 110)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(err < 1e-4, "{dev:?} {act:?} unaligned err {err}");
            }
        }
        Ok(())
    }

    #[test]
    fn add_rms_norm_matches_reference() -> Result<()> {
        let x = Tensor::randn(0f32, 1.0, (4, 300), &Device::Cpu)?;
        let y = Tensor::randn(0f32, 1.0, (4, 300), &Device::Cpu)?;
        let w = Tensor::randn(1f32, 0.1, 300, &Device::Cpu)?;
        let sum_ref = (&x + &y)?;
        let ms = sum_ref.sqr()?.mean_keepdim(1)?;
        let out_ref = sum_ref.broadcast_div(&(ms + 1e-6)?.sqrt()?)?.broadcast_mul(&w)?;
        for dev in devices() {
            let (s, o) = add_rms_norm(&x.to_device(&dev)?, &y.to_device(&dev)?, &w.to_device(&dev)?, 1e-6)?;
            let es = (s.to_device(&Device::Cpu)? - &sum_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let eo = (o.to_device(&Device::Cpu)? - &out_ref)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(es < 1e-5 && eo < 1e-4, "{dev:?} sum err {es} norm err {eo}");
        }
        Ok(())
    }

    /// A NaN stays one in every stored dtype, and in its own row.
    #[test]
    fn nan_survives_the_store() -> Result<()> {
        let mut data = vec![0.5f32; 2 * 256];
        data[256..].fill(f32::NAN);
        for dev in devices() {
            for dt in [DType::F32, DType::BF16] {
                let x = Tensor::from_slice(&data, (2, 256), &dev)?.to_dtype(dt)?;
                let (sum, norm) = add_rms_norm(&x, &x, &Tensor::ones(256, dt, &dev)?, 1e-6)?;
                for (what, t) in [("sum", sum), ("norm", norm), ("gate", gated_act(&x, &x, GateAct::Silu)?)] {
                    let v = t.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                    assert!(v[0].iter().all(|f| f.is_finite()), "{dev:?} {dt:?} {what}: {:?}", &v[0][..4]);
                    assert!(v[1].iter().all(|f| f.is_nan()), "{dev:?} {dt:?} {what}: {:?}", &v[1][..4]);
                }
            }
        }
        Ok(())
    }
}
