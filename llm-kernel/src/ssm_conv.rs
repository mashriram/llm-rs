//! Causal depthwise Conv1d with a rolling per-sequence state, fused with the
//! optional SiLU - the conv primitive every HF SSM family shares (transformers'
//! `causal_conv1d_fn` / `causal_conv1d_update` hook: Mamba 1/2, Gated DeltaNet,
//! Nemotron-H, Falcon-H1, Jamba, Bamba, LFM2, ...).
//!
//! One function serves decode (1 token per sequence) and variable-length
//! prefill. Each output is computed independently from the input tokens and
//! the sequence's previous `K-1` inputs (read from its state slot), then a
//! second pass rolls the state forward. Two kernel launches on CUDA (NVRTC)
//! and Metal; other devices use the exact tensor composition.
//!
//! Layout: `x` `[tokens, C]` F32 (sequences packed, `cu_seqlens` boundaries),
//! `weight` `[K, C]` F32 (row `k` multiplies input `t - (K-1) + k`),
//! state pool `[capacity, (K-1) * C]` (F32 or BF16), slot per sequence.

#[cfg(any(feature = "cuda", feature = "metal"))]
use anyhow::anyhow;
use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};

/// Where the sequence boundaries come from.
#[derive(Clone, Copy)]
pub enum Seqs<'a> {
    /// One token per sequence (decode). `slots` is a device `[B]` u32 tensor
    /// (fixed address, CUDA-graph safe).
    Decode { slots: &'a Tensor },
    /// Packed variable-length sequences: host slots and `cu_seqlens`.
    Packed { slots: &'a [u32], cu_seqlens: &'a [u32] },
}

/// Run the fused conv (+ SiLU when `silu`) and update each sequence's state.
/// Returns `[tokens, C]` F32.
pub fn causal_conv1d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    state: Option<&Tensor>,
    seqs: Seqs<'_>,
    silu: bool,
) -> Result<Tensor> {
    let x = x.to_dtype(DType::F32)?.contiguous()?;
    let weight = weight.to_dtype(DType::F32)?.contiguous()?;
    let bias = bias.map(|b| b.to_dtype(DType::F32)?.contiguous()).transpose()?;
    let (_, c) = x.dims2()?;
    let (k, wc) = weight.dims2()?;
    if wc != c {
        bail!("causal_conv1d: weight [{k}, {wc}] does not match {c} channels");
    }
    if k == 0 {
        bail!("causal_conv1d: empty kernel");
    }
    if let Some(st) = state {
        let (_, row) = st.dims2()?;
        if row != (k - 1) * c {
            bail!("causal_conv1d: state row {row} != (K-1)*C = {}", (k - 1) * c);
        }
    }
    if k > 1 && state.is_none() {
        bail!("causal_conv1d: kernel {k} needs a state pool");
    }
    if let Some(st) = state.filter(|st| k > 1 && crate::cpu_recurrence::ok(st)) {
        return crate::cpu_recurrence::conv(&x, &weight, bias.as_ref(), st, seqs, silu);
    }
    if kernels_ok(x.device()) {
        if let Some(st) = state {
            return run_kernels(&x, &weight, bias.as_ref(), st, seqs, silu);
        }
    }
    compose(&x, &weight, bias.as_ref(), state, seqs, silu)
}

fn kernels_ok(dev: &Device) -> bool {
    if std::env::var("LLM_FUSED_SSM").as_deref() == Ok("0") {
        return false;
    }
    match dev {
        Device::Cuda(_) => cfg!(feature = "cuda") && crate::fused_delta::nvrtc_available(),
        Device::Metal(_) => cfg!(feature = "metal"),
        _ => false,
    }
}

/// Exact tensor composition (CPU and devices without kernels).
pub(crate) fn compose(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, state: Option<&Tensor>, seqs: Seqs<'_>, silu: bool) -> Result<Tensor> {
    let (_, c) = x.dims2()?;
    let k = w.dim(0)?;
    let pad = k - 1;
    let finish = |acc: Tensor| -> Result<Tensor> {
        let acc = match bias {
            Some(b) => acc.broadcast_add(&b.unsqueeze(0)?)?,
            None => acc,
        };
        Ok(if silu { candle_nn::ops::silu(&acc)? } else { acc })
    };
    match seqs {
        Seqs::Decode { slots } => {
            let b = slots.dim(0)?;
            let Some(st) = state.filter(|_| pad > 0) else {
                return finish(x.broadcast_mul(&w.narrow(0, k - 1, 1)?)?);
            };
            let prev = st.index_select(slots, 0)?.to_dtype(DType::F32)?.reshape((b, pad, c))?;
            let win = Tensor::cat(&[&prev, &x.unsqueeze(1)?], 1)?; // [B, K, C]
            let new = win.narrow(1, 1, pad)?.contiguous()?.reshape((b, pad * c))?;
            let idx = slots.unsqueeze(1)?.broadcast_as((b, pad * c))?.contiguous()?;
            st.scatter_set(&idx, &new.to_dtype(st.dtype())?, 0)?;
            finish(win.broadcast_mul(&w.unsqueeze(0)?)?.sum(1)?)
        }
        Seqs::Packed { slots, cu_seqlens } => {
            let mut outs = Vec::with_capacity(slots.len());
            for (i, &slot) in slots.iter().enumerate() {
                let (s, e) = (cu_seqlens[i] as usize, cu_seqlens[i + 1] as usize);
                if e == s {
                    continue;
                }
                let len = e - s;
                let xs = x.narrow(0, s, len)?;
                let input = match state.filter(|_| pad > 0) {
                    Some(st) => {
                        let slot = slot as usize;
                        let prev = st.narrow(0, slot, 1)?.to_dtype(DType::F32)?.reshape((pad, c))?;
                        let cat = Tensor::cat(&[&prev, &xs], 0)?;
                        let new = cat.narrow(0, len, pad)?.contiguous()?.reshape((1, pad * c))?;
                        st.slice_set(&new.to_dtype(st.dtype())?, 0, slot)?;
                        cat
                    }
                    None => xs.clone(),
                };
                let mut acc = Tensor::zeros((len, c), DType::F32, x.device())?;
                for kk in 0..k {
                    acc = (acc + input.narrow(0, kk, len)?.broadcast_mul(&w.narrow(0, kk, 1)?)?)?;
                }
                outs.push(finish(acc)?);
            }
            if outs.is_empty() {
                return Tensor::zeros((0, c), DType::F32, x.device()).map_err(Into::into);
            }
            Ok(Tensor::cat(&outs, 0)?)
        }
    }
}

/// `(slots tensor, cu tensor, n_seqs, uniform)` on the device for the kernels.
fn seq_tensors(seqs: &Seqs<'_>, dev: &Device) -> Result<(Tensor, Tensor, usize, i32)> {
    Ok(match seqs {
        Seqs::Decode { slots } => ((*slots).clone(), (*slots).clone(), slots.dim(0)?, 1),
        Seqs::Packed { slots, cu_seqlens } => (
            Tensor::from_slice(slots, slots.len(), dev)?,
            Tensor::from_slice(cu_seqlens, cu_seqlens.len(), dev)?,
            slots.len(),
            0,
        ),
    })
}

fn run_kernels(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, state: &Tensor, seqs: Seqs<'_>, silu: bool) -> Result<Tensor> {
    let (tokens, c) = x.dims2()?;
    let k = w.dim(0)?;
    let out = Tensor::zeros((tokens, c), DType::F32, x.device())?;
    if tokens == 0 {
        return Ok(out);
    }
    let (slots, cu, n, uniform) = seq_tensors(&seqs, x.device())?;
    let bf16 = match state.dtype() {
        DType::BF16 => true,
        DType::F32 => false,
        other => bail!("causal_conv1d: unsupported state dtype {other:?}"),
    };
    // A zero-length bias buffer is never read (has_bias = 0).
    let bias_t = match bias {
        Some(b) => b.clone(),
        None => Tensor::zeros(1, DType::F32, x.device())?,
    };
    let p = Params { n: n as i32, c: c as i32, k: k as i32, tokens: tokens as i64, uniform, has_bias: bias.is_some() as i32, silu: silu as i32 };
    match x.device() {
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => cuda::launch(x, state, &slots, &cu, w, &bias_t, &out, p, bf16),
        #[cfg(feature = "metal")]
        Device::Metal(_) => metal::launch(x, state, &slots, &cu, w, &bias_t, &out, p, bf16),
        _ => {
            let _ = (&slots, &cu, &bias_t, p, bf16);
            Err(anyhow::anyhow!("causal_conv1d kernels: unsupported device"))
        }
    }?;
    Ok(out)
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Params {
    n: i32,
    c: i32,
    k: i32,
    tokens: i64,
    uniform: i32,
    has_bias: i32,
    silu: i32,
}

/// Shared kernel body (CUDA and MSL differ only in qualifiers/indexing).
fn kernel_body(dev_q: &str, kern: &str, i64t: &str) -> String {
    format!(
        r#"
{dev_q} int seq_of(const {kern}unsigned int* cu, int n, {i64t} t) {{
    int lo = 0, hi = n - 1;
    while (lo < hi) {{ int mid = (lo + hi + 1) >> 1; if (({i64t})cu[mid] <= t) lo = mid; else hi = mid - 1; }}
    return lo;
}}
"#
    )
}

pub fn cuda_source(bf16: bool) -> String {
    let (ty, load, store) = if bf16 {
        (
            "unsigned short",
            "return __uint_as_float(((unsigned int)(x)) << 16);",
            "unsigned int u = __float_as_uint(x); u += 0x7FFFu + ((u >> 16) & 1u); return (unsigned short)(u >> 16);",
        )
    } else {
        ("float", "return x;", "return x;")
    };
    let helpers = kernel_body("__device__ __forceinline__", "", "long long");
    format!(
        r#"
typedef {ty} S;
__device__ __forceinline__ float lds(S x) {{ {load} }}
__device__ __forceinline__ S sts(float x) {{ {store} }}
{helpers}
extern "C" __global__ void ssm_conv_out(const float* __restrict__ x, const S* __restrict__ st, const unsigned int* __restrict__ slots,
        const unsigned int* __restrict__ cu, const float* __restrict__ w, const float* __restrict__ bias, float* __restrict__ out,
        int N, int C, int K, long long tokens, int uniform, int has_bias, int silu) {{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * C) return;
    long long t = idx / C; int c = (int)(idx % C);
    int n = uniform ? (int)t : seq_of(cu, N, t);
    long long start = uniform ? t : (long long)cu[n];
    int pos = (int)(t - start), pad = K - 1;
    const S* s = st + (long long)slots[n] * pad * C;
    float acc = has_bias ? bias[c] : 0.f;
    for (int k = 0; k < K; ++k) {{
        int i = pos + k - pad;
        float v = i >= 0 ? x[(start + i) * C + c] : lds(s[(long long)(pad + i) * C + c]);
        acc += w[k * C + c] * v;
    }}
    out[idx] = silu ? acc / (1.f + __expf(-acc)) : acc;
}}
extern "C" __global__ void ssm_conv_state(const float* __restrict__ x, S* __restrict__ st, const unsigned int* __restrict__ slots,
        const unsigned int* __restrict__ cu, int N, int C, int K, int uniform) {{
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)N * C) return;
    int n = (int)(idx / C), c = (int)(idx % C);
    long long start = uniform ? n : (long long)cu[n];
    int len = uniform ? 1 : (int)(cu[n + 1] - cu[n]);
    if (len == 0) return;
    int pad = K - 1;
    S* s = st + (long long)slots[n] * pad * C;
    for (int j = 0; j < pad; ++j) {{
        int i = len - pad + j;
        float v = i >= 0 ? x[(start + i) * C + c] : lds(s[(long long)(pad + i) * C + c]);
        s[(long long)j * C + c] = sts(v);
    }}
}}
"#
    )
}

pub fn metal_source(bf16: bool) -> String {
    let (ty, load, store) = if bf16 {
        (
            "ushort",
            "return as_type<float>(uint(x) << 16);",
            "uint u = as_type<uint>(x); u += 0x7FFFu + ((u >> 16) & 1u); return ushort(u >> 16);",
        )
    } else {
        ("float", "return x;", "return x;")
    };
    let helpers = kernel_body("inline", "device ", "long");
    format!(
        r#"
#include <metal_stdlib>
using namespace metal;
typedef {ty} S;
inline float lds(S x) {{ {load} }}
inline S sts(float x) {{ {store} }}
{helpers}
struct P {{ int N; int C; int K; int pad0; long tokens; int uniform; int has_bias; int silu; }};
kernel void ssm_conv_out(device const float* x [[buffer(0)]], device const S* st [[buffer(1)]], device const uint* slots [[buffer(2)]],
        device const uint* cu [[buffer(3)]], device const float* w [[buffer(4)]], device const float* bias [[buffer(5)]],
        device float* out [[buffer(6)]], constant P& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) {{
    long idx = (long)gid;
    if (idx >= p.tokens * p.C) return;
    long t = idx / p.C; int c = (int)(idx % p.C);
    int n = p.uniform ? (int)t : seq_of(cu, p.N, t);
    long start = p.uniform ? t : (long)cu[n];
    int pos = (int)(t - start), pad = p.K - 1;
    device const S* s = st + (long)slots[n] * pad * p.C;
    float acc = p.has_bias ? bias[c] : 0.f;
    for (int k = 0; k < p.K; ++k) {{
        int i = pos + k - pad;
        float v = i >= 0 ? x[(start + i) * p.C + c] : lds(s[(long)(pad + i) * p.C + c]);
        acc += w[k * p.C + c] * v;
    }}
    out[idx] = p.silu ? acc / (1.f + exp(-acc)) : acc;
}}
kernel void ssm_conv_state(device const float* x [[buffer(0)]], device S* st [[buffer(1)]], device const uint* slots [[buffer(2)]],
        device const uint* cu [[buffer(3)]], constant P& p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {{
    long idx = (long)gid;
    if (idx >= (long)p.N * p.C) return;
    int n = (int)(idx / p.C), c = (int)(idx % p.C);
    long start = p.uniform ? n : (long)cu[n];
    int len = p.uniform ? 1 : (int)(cu[n + 1] - cu[n]);
    if (len == 0) return;
    int pad = p.K - 1;
    device S* s = st + (long)slots[n] * pad * p.C;
    for (int j = 0; j < pad; ++j) {{
        int i = len - pad + j;
        float v = i >= 0 ? x[(start + i) * p.C + c] : lds(s[(long)(pad + i) * p.C + c]);
        s[(long)j * p.C + c] = sts(v);
    }}
}}
"#
    )
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};

    fn ptx(bf16: bool) -> Result<(String, String)> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static P: OnceLock<Mutex<HashMap<bool, String>>> = OnceLock::new();
        let module = format!("llm_ssm_conv_{}", if bf16 { "bf16" } else { "f32" });
        let mut c = P.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        if let Some(p) = c.get(&bf16) {
            return Ok((module, p.clone()));
        }
        let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(cuda_source(bf16))
            .map_err(|e| anyhow!("NVRTC compile of {module} failed: {e:?}"))?
            .to_src();
        c.insert(bf16, p.clone());
        Ok((module, p))
    }

    fn view<'a, U: candle_core::cuda_backend::CudaDType>(s: &'a candle_core::Storage, l: &candle_core::Layout) -> Result<CudaView<'a, U>> {
        let candle_core::Storage::Cuda(cs) = s else { bail!("expected CUDA storage") };
        Ok(cs.as_cuda_slice::<U>()?.slice(l.start_offset()..))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch(x: &Tensor, st: &Tensor, slots: &Tensor, cu: &Tensor, w: &Tensor, bias: &Tensor, out: &Tensor, p: Params, bf16: bool) -> Result<()> {
        let Device::Cuda(cd) = x.device() else { bail!("CUDA expected") };
        let (module, src) = ptx(bf16)?;
        let f_out = cd.get_or_load_custom_func("ssm_conv_out", &module, &src)?;
        let f_st = cd.get_or_load_custom_func("ssm_conv_state", &module, &src)?;
        let total = p.tokens * p.c as i64;
        let cfg_out = LaunchConfig { grid_dim: (((total + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let nc = p.n as i64 * p.c as i64;
        let cfg_st = LaunchConfig { grid_dim: (((nc + 255) / 256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (xg, sg, slg, cug, wg, bg, og) = (
            x.storage_and_layout(),
            st.storage_and_layout(),
            slots.storage_and_layout(),
            cu.storage_and_layout(),
            w.storage_and_layout(),
            bias.storage_and_layout(),
            out.storage_and_layout(),
        );
        let xv = view::<f32>(&xg.0, xg.1)?;
        let slv = view::<u32>(&slg.0, slg.1)?;
        let cuv = view::<u32>(&cug.0, cug.1)?;
        let wv = view::<f32>(&wg.0, wg.1)?;
        let bv = view::<f32>(&bg.0, bg.1)?;
        let ov = view::<f32>(&og.0, og.1)?;
        macro_rules! go {
            ($sv:expr) => {{
                let sv = $sv;
                let mut b = f_out.builder();
                b.arg(&xv).arg(&sv).arg(&slv).arg(&cuv).arg(&wv).arg(&bv).arg(&ov)
                    .arg(&p.n).arg(&p.c).arg(&p.k).arg(&p.tokens).arg(&p.uniform).arg(&p.has_bias).arg(&p.silu);
                // SAFETY: args match `ssm_conv_out`; x/out are [tokens, C], w [K, C], every slot indexes the state pool.
                unsafe { b.launch(cfg_out) }.map_err(|e| anyhow!("ssm_conv_out launch: {e:?}"))?;
                if p.k > 1 {
                    let mut b = f_st.builder();
                    b.arg(&xv).arg(&sv).arg(&slv).arg(&cuv).arg(&p.n).arg(&p.c).arg(&p.k).arg(&p.uniform);
                    // SAFETY: args match `ssm_conv_state`; runs after ssm_conv_out on the same stream.
                    unsafe { b.launch(cfg_st) }.map_err(|e| anyhow!("ssm_conv_state launch: {e:?}"))?;
                }
            }};
        }
        if bf16 {
            go!(view::<half::bf16>(&sg.0, sg.1)?);
        } else {
            go!(view::<f32>(&sg.0, sg.1)?);
        }
        Ok(())
    }
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;
    use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
    use candle_metal_kernels::utils::EncoderProvider;
    use objc2_metal::MTLSize;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MP {
        n: i32,
        c: i32,
        k: i32,
        pad0: i32,
        tokens: i64,
        uniform: i32,
        has_bias: i32,
        silu: i32,
    }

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

    macro_rules! bind {
        ($enc:expr, $idx:expr, $t:expr, $out:expr) => {{
            let (g, l) = $t.storage_and_layout();
            let st: &candle_core::Storage = &g;
            let candle_core::Storage::Metal(ms) = st else { bail!("expected Metal storage") };
            let off = l.start_offset() * $t.dtype().size_in_bytes();
            if $out {
                $enc.set_output_buffer($idx, Some(ms.buffer()), off);
            } else {
                $enc.set_input_buffer($idx, Some(ms.buffer()), off);
            }
        }};
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch(x: &Tensor, st: &Tensor, slots: &Tensor, cu: &Tensor, w: &Tensor, bias: &Tensor, out: &Tensor, p: Params, bf16: bool) -> Result<()> {
        let Device::Metal(dev) = x.device() else { bail!("Metal expected") };
        let mp = MP { n: p.n, c: p.c, k: p.k, pad0: 0, tokens: p.tokens, uniform: p.uniform, has_bias: p.has_bias, silu: p.silu };
        let total = (p.tokens * p.c as i64) as usize;
        {
            let pl = pipe(dev, bf16, "ssm_conv_out")?;
            let guard = dev.command_encoder()?;
            let ep = &guard;
            let eh = ep.encoder();
            let enc: &ComputeCommandEncoder = eh.as_ref();
            enc.set_compute_pipeline_state(&pl);
            bind!(enc, 0, x, false);
            bind!(enc, 1, st, false);
            bind!(enc, 2, slots, false);
            bind!(enc, 3, cu, false);
            bind!(enc, 4, w, false);
            bind!(enc, 5, bias, false);
            bind!(enc, 6, out, true);
            enc.set_bytes(7, &mp);
            enc.dispatch_thread_groups(MTLSize { width: total.div_ceil(256), height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
        }
        if p.k > 1 {
            let pl = pipe(dev, bf16, "ssm_conv_state")?;
            let guard = dev.command_encoder()?;
            let ep = &guard;
            let eh = ep.encoder();
            let enc: &ComputeCommandEncoder = eh.as_ref();
            enc.set_compute_pipeline_state(&pl);
            bind!(enc, 0, x, false);
            bind!(enc, 1, st, true);
            bind!(enc, 2, slots, false);
            bind!(enc, 3, cu, false);
            enc.set_bytes(4, &mp);
            let nc = p.n as usize * p.c as usize;
            enc.dispatch_thread_groups(MTLSize { width: nc.div_ceil(256), height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Brute-force reference: run each sequence token by token from zero state.
    fn reference(xs: &[Vec<f32>], w: &[f32], b: &[f32], c: usize, k: usize, silu: bool) -> Vec<Vec<f32>> {
        xs.iter()
            .map(|seq| {
                let t = seq.len() / c;
                let mut out = vec![0f32; t * c];
                for ti in 0..t {
                    for ch in 0..c {
                        let mut acc = b[ch];
                        for kk in 0..k {
                            let i = ti as isize + kk as isize - (k as isize - 1);
                            if i >= 0 {
                                acc += w[kk * c + ch] * seq[i as usize * c + ch];
                            }
                        }
                        out[ti * c + ch] = if silu { acc / (1.0 + (-acc).exp()) } else { acc };
                    }
                }
                out
            })
            .collect()
    }

    #[test]
    fn metal_source_uses_msl_types() {
        for bf16 in [false, true] {
            assert!(!metal_source(bf16).contains("long long"), "MSL has no `long long`");
        }
    }

    #[test]
    fn prefill_then_decode_matches_reference() -> Result<()> {
        let (c, k) = (37usize, 4usize);
        let lens = [5usize, 1, 9];
        let mut rng = 1u64;
        let mut rnd = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        // Full sequences = prefill part + 2 decode tokens.
        let full: Vec<Vec<f32>> = lens.iter().map(|&l| (0..(l + 2) * c).map(|_| rnd()).collect()).collect();
        let w: Vec<f32> = (0..k * c).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..c).map(|_| rnd()).collect();
        let want = reference(&full, &w, &b, c, k, true);
        for dev in devices() {
            for sdt in [DType::F32, DType::BF16] {
                let state = Tensor::zeros((6, (k - 1) * c), sdt, &dev)?;
                let wt = Tensor::from_vec(w.clone(), (k, c), &dev)?;
                let bt = Tensor::from_vec(b.clone(), c, &dev)?;
                let slots = [4u32, 1, 3];
                // prefill
                let mut packed = Vec::new();
                let mut cu = vec![0u32];
                for (s, &l) in lens.iter().enumerate() {
                    packed.extend_from_slice(&full[s][..l * c]);
                    cu.push(cu.last().copied().unwrap_or(0) + l as u32);
                }
                let total = *cu.last().unwrap_or(&0) as usize;
                let x = Tensor::from_vec(packed, (total, c), &dev)?;
                let got = causal_conv1d(&x, &wt, Some(&bt), Some(&state), Seqs::Packed { slots: &slots, cu_seqlens: &cu }, true)?
                    .to_device(&Device::Cpu)?
                    .to_vec2::<f32>()?;
                let tol = if sdt == DType::BF16 { 3e-2 } else { 1e-4 };
                for (s, &l) in lens.iter().enumerate() {
                    for t in 0..l {
                        for ch in 0..c {
                            let e = (got[cu[s] as usize + t][ch] - want[s][t * c + ch]).abs();
                            assert!(e < tol, "{dev:?} {sdt:?} prefill seq {s} t {t}: err {e}");
                        }
                    }
                }
                // two decode steps
                let slots_t = Tensor::new(&slots, &dev)?;
                for step in 0..2 {
                    let mut row = Vec::new();
                    for (s, &l) in lens.iter().enumerate() {
                        row.extend_from_slice(&full[s][(l + step) * c..(l + step + 1) * c]);
                    }
                    let x = Tensor::from_vec(row, (lens.len(), c), &dev)?;
                    let got = causal_conv1d(&x, &wt, Some(&bt), Some(&state), Seqs::Decode { slots: &slots_t }, true)?
                        .to_device(&Device::Cpu)?
                        .to_vec2::<f32>()?;
                    for (s, &l) in lens.iter().enumerate() {
                        for ch in 0..c {
                            let e = (got[s][ch] - want[s][(l + step) * c + ch]).abs();
                            assert!(e < tol, "{dev:?} {sdt:?} decode {step} seq {s}: err {e}");
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
