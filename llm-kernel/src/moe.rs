//! Sparse Mixture-of-Experts (MoE) execution (Mixtral, Qwen1.5/2/3-MoE, DeepSeek-V2/V3,
//! Gemma-4 MoE, Llama-4 Maverick/Scout).
//!
//! Hardware- and quantization-agnostic, strictly sparse (never executes inactive experts):
//!
//! 1. **On-device Top-K routing (`device_topk_indices_and_weights`)**: exact `[T, K]`
//!    expert ids and normalized weights on the active device.
//! 2. **Decode: fused indexed kernels** (`QTensor::indexed_moe_forward`) when stacked
//!    `[E, out, in]` GGUF experts live on CUDA in a supported format: no host sync,
//!    CUDA-graph capture-safe.
//! 3. **Prefill / large batches: token permutation + grouped expert GEMM.** One
//!    counting sort of the `T*K` assignments makes each active expert's tokens a
//!    contiguous segment; each expert then runs ONE batched GEMM over its segment
//!    (instead of one GEMV per token), and a single gather un-permutes the outputs.
//! 4. **Partial offload**: experts that did not fit in device memory are pre-split
//!    per expert at load and run on the CPU for small segments, or are uploaded
//!    for the step when a segment is large enough that one transfer is cheaper.

use std::borrow::Cow;
use std::collections::HashMap;
use anyhow::{anyhow, Result};
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor, D};
use serde::{Deserialize, Serialize};

use crate::HiddenAct;

/// Weights for one MoE expert (SwiGLU / GeGLU gated MLP).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeExpertWeights {
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

/// 3D stacked GGUF MoE expert tensors (`[num_experts, out_dim, in_dim]`)
/// with optional gated shared expert (`ffn_gate_inp_shexp.weight`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackedMoeExperts {
    pub gate_exps: String,
    pub up_exps: String,
    pub down_exps: String,
    pub shared_expert_gate: Option<String>,
}

fn apply_act(t: &Tensor, act: HiddenAct) -> Result<Tensor> {
    match act {
        HiddenAct::SiLU => Ok(candle_nn::ops::silu(t)?),
        HiddenAct::GeLU => Ok(t.gelu()?),
        HiddenAct::GeLUExact => Ok(t.gelu_erf()?),
        HiddenAct::ReLU2 => Ok(t.relu()?.sqr()?),
    }
}

/// `[1, E]` u32 `0..E` on `dev`, built once per (E, device): the routing
/// step runs inside captured CUDA graphs, where a per-call host upload is not
/// allowed. By the handle, not the GPU: every loaded model has a handle of its
/// own, and tensors of two of them cannot be used together.
fn expert_range(e: usize, dev: &Device) -> Result<Tensor> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<(usize, String), Tensor>>> = std::sync::OnceLock::new();
    let handle = match dev {
        #[cfg(feature = "cuda")]
        Device::Cuda(d) => format!("{:?}", d.id()),
        #[cfg(feature = "metal")]
        Device::Metal(d) => format!("{:?}", d.id()),
        _ => format!("{:?}", dev.location()),
    };
    let key = (e, handle);
    let mut cache = CACHE
        .get_or_init(Default::default)
        .lock()
        .map_err(|_| anyhow!("expert_range cache poisoned"))?;
    if let Some(t) = cache.get(&key) {
        return Ok(t.clone());
    }
    let t = Tensor::arange(0u32, e as u32, dev)?.unsqueeze(0)?;
    cache.insert(key, t.clone());
    Ok(t)
}

/// Pure-device Top-K routing: given softmax probabilities `probs` of shape `[T, E]` (F32),
/// returns `(topk_ids: [T, K] u32, topk_weights: [T, K] f32)` entirely on-device with zero
/// CPU synchronization.
pub fn device_topk_indices_and_weights(
    probs: &Tensor,
    k: usize,
    norm_topk_prob: bool,
) -> Result<(Tensor, Tensor)> {
    let (t, e) = probs.dims2()?;
    let k = k.clamp(1, e.max(1));
    let dev = probs.device();
    let e_range = expert_range(e, dev)?; // [1, E]
    let ones = Tensor::ones((t, e), DType::F32, dev)?;
    let mut remaining = probs.clone();
    let mut idx_cols = Vec::with_capacity(k);
    let mut val_cols = Vec::with_capacity(k);

    for _ in 0..k {
        let best_idx = remaining.argmax_keepdim(1)?; // [T, 1] u32
        let one_hot = e_range.broadcast_eq(&best_idx)?.to_dtype(DType::F32)?; // [T, E]
        let best_val = (&remaining * &one_hot)?.sum_keepdim(1)?; // [T, 1] f32
        idx_cols.push(best_idx);
        val_cols.push(best_val);
        let inv = (&ones - &one_hot)?;
        remaining = (remaining * inv)?;
    }

    let topk_ids = if idx_cols.len() == 1 {
        idx_cols.into_iter().next().ok_or_else(|| anyhow!("empty topk"))?
    } else {
        Tensor::cat(&idx_cols, 1)?
    };
    let mut topk_w = if val_cols.len() == 1 {
        val_cols.into_iter().next().ok_or_else(|| anyhow!("empty topk"))?
    } else {
        Tensor::cat(&val_cols, 1)?
    };
    if norm_topk_prob {
        let denom = (topk_w.sum_keepdim(1)? + 1e-9f64)?;
        topk_w = topk_w.broadcast_div(&denom)?;
    }
    Ok((topk_ids.contiguous()?, topk_w.contiguous()?))
}


/// Returns `true` iff a stacked 3D `QTensor` can run the fused indexed MoE
/// GEMV on CUDA: candle's kernels (`Q2_K..Q6_K`) or ours (`moe_indexed`:
/// `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`).
pub fn qtensor_supports_fused_cuda_moe(qt: &QTensor) -> bool {
    matches!(qt.device(), Device::Cuda(_))
        && qt.rank() == 3
        && (matches!(
            qt.dtype(),
            GgmlDType::Q8_0 | GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K
        ) || runtime_indexed_kernel(qt.dtype()))
}

/// Our NVRTC-compiled indexed kernel handles `dt` and NVRTC works here
/// (decided once per process, so the choice never flips mid-run).
fn runtime_indexed_kernel(dt: GgmlDType) -> bool {
    crate::moe_indexed::supports(dt) && crate::fused_delta::nvrtc_available()
}

/// Fused indexed GEMV over stacked experts: `[B, 1|K, in]` x `[B, K]` ids
/// -> `[B, K, out]`, dispatched to whichever kernel supports the format.
fn indexed_forward(qt: &QTensor, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
    if runtime_indexed_kernel(qt.dtype()) {
        crate::moe_indexed::forward(qt, x, ids)
    } else {
        Ok(qt.indexed_moe_forward(x, ids)?)
    }
}

/// Execution knobs for the MoE block, decided by the caller (backend) once.
#[derive(Debug, Clone, Copy)]
pub struct MoeExecOpts {
    /// Batches with at least this many tokens use token permutation plus a
    /// grouped per-expert GEMM; smaller ones (decode) use the fused indexed
    /// kernel when the experts allow it. The backend keeps this above the
    /// largest CUDA-graph-captured decode batch so captured steps never take
    /// the grouped path (it reads expert segment sizes on the host).
    pub grouped_min_tokens: usize,
    /// Decides where layers with experts in host RAM run.
    pub host: HostPolicy,
}

/// Where a step runs a layer whose experts are in host RAM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HostPolicy {
    /// On the CPU below this many tokens, uploaded from there on.
    Tokens(usize),
    /// Whichever costs less by these times, measured on this machine.
    Measured {
        /// One token through one expert on the CPU.
        cpu_s: f64,
        /// One expert's three matrices to the accelerator.
        upload_s: f64,
    },
}

impl HostPolicy {
    /// Whether `tokens`, each choosing `k` of `n` experts, should stay on the
    /// CPU. Uploads are paid once per distinct expert, of which even routing
    /// uses `n * (1 - (1 - k/n)^tokens)`.
    pub fn on_cpu(&self, tokens: usize, k: usize, n: usize) -> bool {
        match *self {
            HostPolicy::Tokens(limit) => tokens < limit,
            HostPolicy::Measured { cpu_s, upload_s } => {
                let miss = 1.0 - (k as f64 / n.max(1) as f64).min(1.0);
                let distinct = n as f64 * (1.0 - miss.powf(tokens as f64));
                (tokens * k) as f64 * cpu_s <= distinct * upload_s
            }
        }
    }
}

/// Times both ways of running host experts of one layer on `dev`. `None` when
/// the CPU kernels do not cover them: such experts are always uploaded.
pub fn measure_host_policy(mats: [&[QMatMul]; 3], dev: &Device, act: HiddenAct) -> Result<Option<HostPolicy>> {
    let [g, u, d] = mats;
    if dev.is_cpu() || !all_on_host([ExpertMats::Split(g), ExpertMats::Split(u), ExpertMats::Split(d)]) {
        return Ok(None);
    }
    let QMatMul::QTensor(first) = &g[0] else { return Ok(None) };
    let hidden = first.shape().dims2()?.1;
    let used = g.len().min(8);
    let tokens = 4 * used;
    let x = Tensor::ones((tokens, hidden), DType::F32, &Device::Cpu)?;
    let best = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        let mut t = f64::MAX;
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            f()?;
            t = t.min(t0.elapsed().as_secs_f64());
        }
        Ok(t)
    };
    let cpu = best(&mut || {
        let routes = (0..tokens).map(|t| vec![((t % used) as u32, 1.0)]).collect();
        let mats = [ExpertMats::Split(g), ExpertMats::Split(u), ExpertMats::Split(d)];
        run_host_layer(&x, routes, mats, g.len(), act).map(|_| ())
    })?;
    let upload = best(&mut || {
        for m in mats {
            for q in &m[..used] {
                place_on(Cow::Borrowed(q), dev)?;
            }
        }
        Ok(dev.synchronize()?)
    })?;
    Ok(Some(HostPolicy::Measured { cpu_s: cpu / tokens as f64, upload_s: upload / used as f64 }))
}

impl Default for MoeExecOpts {
    fn default() -> Self {
        Self { grouped_min_tokens: 16, host: HostPolicy::Tokens(1) }
    }
}

/// How one stacked expert projection (`[E, out, in]`) is held.
#[derive(Clone, Copy)]
pub enum ExpertMats<'a> {
    /// The 3D quantized tensor resident on CUDA in a format the fused
    /// indexed kernel supports (`qtensor_supports_fused_cuda_moe`).
    Stacked(&'a QTensor),
    /// One matrix per expert, prepared at load (`split_stacked_experts`), on
    /// whatever device placement gave it (CPU, Metal, or CUDA).
    Split(&'a [QMatMul]),
}

/// Split a stacked `[E, out, in]` quantized tensor into `E` per-expert
/// matrices on `qt`'s own device, once at load, for experts the fused CUDA
/// kernel cannot run (host-resident, Metal, unsupported formats). Host experts
/// are views of `qt`, not copies.
pub fn split_stacked_experts(qt: QTensor) -> Result<Vec<QMatMul>> {
    let (n_exp, n, k) = qt.shape().dims3()?;
    let dt = qt.dtype();
    let elems = n * k;
    if elems % dt.block_size() != 0 {
        return Err(anyhow!("split_stacked_experts: {n}x{k} not a multiple of {dt:?} block size"));
    }
    let bytes = elems / dt.block_size() * dt.type_size();
    let dev = qt.device();
    if dev.is_cpu() {
        let owner: std::sync::Arc<dyn crate::weight_view::Bytes> = std::sync::Arc::new(qt);
        return (0..n_exp).map(|e| Ok(QMatMul::from_qtensor(crate::weight_view::tensor(&owner, e * bytes, dt, &[n, k])?)?)).collect();
    }
    let raw = qt.data()?;
    if raw.len() < n_exp * bytes {
        return Err(anyhow!("split_stacked_experts: {} bytes < {n_exp} x {bytes}", raw.len()));
    }
    (0..n_exp)
        .map(|e| {
            let storage = QStorage::from_data(Cow::Borrowed(&raw[e * bytes..(e + 1) * bytes]), &dev, dt)?;
            Ok(QMatMul::from_qtensor(QTensor::new(storage, (n, k))?)?)
        })
        .collect()
}

/// Device a `QMatMul`'s weights live on.
pub fn qmatmul_device(qm: &QMatMul) -> Device {
    match qm {
        QMatMul::QTensor(qt) => qt.device(),
        QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t.device().clone(),
    }
}

/// `qm.forward(x)` where the weight may live on a different device than `x`
/// (partial offload): runs on the weight's device and returns on `x`'s.
pub fn qmatmul_forward_any(qm: &QMatMul, x: &Tensor) -> Result<Tensor> {
    let w_dev = qmatmul_device(qm);
    if let QMatMul::QTensor(qt) = qm {
        if w_dev.is_cpu() && qt.rank() == 2 && crate::cpu_qmat::preferred(qt.dtype()) {
            let (n, k) = qt.shape().dims2()?;
            let mut dims = x.dims().to_vec();
            if dims.last() != Some(&k) {
                return Err(anyhow!("qmatmul: input {dims:?} does not end in {k}"));
            }
            let m = x.elem_count() / k;
            let xs: Vec<f32> = x.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
            let y = crate::cpu_qmat::matmul_t(qt.dtype(), &qt.data()?, n, k, &xs, m)?;
            if let Some(last) = dims.last_mut() {
                *last = n;
            }
            return Ok(Tensor::from_vec(y, dims, x.device())?);
        }
    }
    if w_dev.same_device(x.device()) {
        return forward_same_device(qm, x);
    }
    Ok(forward_same_device(qm, &x.to_device(&w_dev)?)?.to_device(x.device())?)
}

fn forward_same_device(qm: &QMatMul, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let (QMatMul::QTensor(qt), Device::Cuda(_)) = (qm, x.device()) {
        return crate::cuda_qmatmul::forward(qm, qt, x);
    }
    Ok(qm.forward(x)?)
}

/// Copy of `qm` on `dev` (identity when already there).
fn place_on<'a>(qm: Cow<'a, QMatMul>, dev: &Device) -> Result<Cow<'a, QMatMul>> {
    if qmatmul_device(&qm).same_device(dev) {
        return Ok(qm);
    }
    Ok(Cow::Owned(match qm.as_ref() {
        QMatMul::QTensor(qt) => {
            let storage = QStorage::from_data(qt.data()?, dev, qt.dtype())?;
            QMatMul::from_qtensor(QTensor::new(storage, qt.shape().clone())?)?
        }
        QMatMul::Tensor(t) => QMatMul::Tensor(t.to_device(dev)?),
        QMatMul::TensorF16(t) => QMatMul::TensorF16(t.to_device(dev)?),
    }))
}

/// Expert `e` of a stacked CUDA tensor as a standalone 2D matrix: one
/// device-to-device copy of its byte range, so candle's batched MMQ GEMM can
/// run it over the expert's whole token segment.
#[cfg(feature = "cuda")]
fn cuda_expert_view(qt: &QTensor, e: usize) -> Result<QMatMul> {
    use candle_core::cuda_backend::cudarc::driver::result::memcpy_dtod_async;
    use candle_core::quantized::cuda::QCudaStorage;
    let (n_exp, n, k) = qt.shape().dims3()?;
    let Device::Cuda(cdev) = qt.device() else {
        return Err(anyhow!("cuda_expert_view: tensor is not on CUDA"));
    };
    let dt = qt.dtype();
    let elems = n * k;
    if e >= n_exp || elems % dt.block_size() != 0 {
        return Err(anyhow!("cuda_expert_view: bad expert {e} for [{n_exp}, {n}, {k}] {dt:?}"));
    }
    let bytes = elems / dt.block_size() * dt.type_size();
    if qt.storage_size_in_bytes() < n_exp * bytes {
        return Err(anyhow!("cuda_expert_view: storage smaller than {n_exp} x {bytes} bytes"));
    }
    let dst = QCudaStorage::zeros(&cdev, elems, dt)?;
    let src = qt.device_ptr()? as u64 + (e * bytes) as u64;
    let dst_ptr = dst.device_ptr()? as u64;
    let stream = cdev.cuda_stream();
    // SAFETY: the source range [e*bytes, (e+1)*bytes) lies inside `qt`'s
    // allocation (checked against storage_size_in_bytes above); `dst` was
    // just allocated with at least `bytes` (padded) bytes on the same device.
    // The copy is enqueued on the device's compute stream, so it completes
    // before any later kernel on that stream reads `dst`, and `qt` outlives
    // the call (it is borrowed from the backend's weight map).
    unsafe { memcpy_dtod_async(dst_ptr, src, bytes, stream.cu_stream())? };
    Ok(QMatMul::from_qtensor(QTensor::new(QStorage::Cuda(dst), (n, k))?)?)
}

#[cfg(not(feature = "cuda"))]
fn cuda_expert_view(_qt: &QTensor, _e: usize) -> Result<QMatMul> {
    Err(anyhow!("stacked CUDA experts require the `cuda` feature"))
}

/// One expert's matrix: on its own, or inside its layer's stacked tensor.
enum Expert<'a> {
    Whole(Cow<'a, QMatMul>),
    Part(&'a QTensor, usize),
}

impl<'a> Expert<'a> {
    fn of(m: ExpertMats<'a>, e: usize) -> Result<Self> {
        match m {
            ExpertMats::Stacked(qt) => Ok(Expert::Part(qt, e)),
            ExpertMats::Split(v) => {
                v.get(e).map(|q| Expert::Whole(Cow::Borrowed(q))).ok_or_else(|| anyhow!("expert {e} out of range ({} experts)", v.len()))
            }
        }
    }

    /// Same expert on `dev`; a stacked one is on the accelerator already.
    fn on(self, dev: &Device) -> Result<Self> {
        Ok(match self {
            Expert::Whole(q) => Expert::Whole(place_on(q, dev)?),
            part => part,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Expert::Whole(q) => qmatmul_forward_any(q, x),
            Expert::Part(qt, e) => {
                #[cfg(feature = "cuda")]
                if let Some(y) = crate::cuda_qmatmul::forward_part(qt, *e, x)? {
                    return Ok(y);
                }
                qmatmul_forward_any(&cuda_expert_view(qt, *e)?, x)
            }
        }
    }
}

/// Gated expert MLP on `x` `[M, H]` F32 (all three matrices on `x`'s device).
///
/// CUDA kernels quantize activations into blocks whose sum is stored as f16,
/// and un-normalized gated products can exceed its range, so `down`'s input is
/// scaled by `max|x| / 128` (same guard the dense `down_proj` matmul uses).
fn expert_ffn(g: &Expert<'_>, u: &Expert<'_>, d: &Expert<'_>, x: &Tensor, act: HiddenAct) -> Result<Tensor> {
    let gate = g.forward(x)?.to_dtype(DType::F32)?;
    let up = u.forward(x)?.to_dtype(DType::F32)?;
    let inter = (apply_act(&gate, act)? * up)?;
    let quantized = !matches!(d, Expert::Whole(q) if !matches!(q.as_ref(), QMatMul::QTensor(_)));
    if inter.device().is_cuda() && quantized {
        let scale = (inter.abs()?.max_keepdim(D::Minus1)?.max_keepdim(0)? / 128.0)?.maximum(1.0f64)?;
        return Ok(d.forward(&inter.broadcast_div(&scale)?)?.broadcast_mul(&scale)?);
    }
    Ok(d.forward(&inter)?.to_dtype(DType::F32)?)
}

/// Token → expert assignment sorted by expert: `tok_idx[p]` is the token of
/// the `p`-th sorted (token, slot) pair, `inv[pair]` its sorted position, and
/// `segments` the contiguous `(expert, offset, len)` runs of active experts.
pub struct ExpertGroups {
    pub tok_idx: Tensor,
    pub inv: Tensor,
    pub segments: Vec<(usize, usize, usize)>,
}

/// Build the permutation from compact `[T, K]` device Top-K ids with one
/// `T*K`-element read and an O(T*K) counting sort (no per-expert uploads).
pub fn group_by_expert(topk_ids: &Tensor, n_experts: usize) -> Result<ExpertGroups> {
    let (_t, k) = topk_ids.dims2()?;
    let ids: Vec<u32> = topk_ids.flatten_all()?.to_vec1()?;
    let mut counts = vec![0usize; n_experts];
    for &e in &ids {
        let e = e as usize;
        if e >= n_experts {
            return Err(anyhow!("router chose expert {e} but the layer has {n_experts}"));
        }
        counts[e] += 1;
    }
    let mut offsets = vec![0usize; n_experts];
    let mut acc = 0usize;
    for e in 0..n_experts {
        offsets[e] = acc;
        acc += counts[e];
    }
    let mut cursor = offsets.clone();
    let mut tok_idx = vec![0u32; ids.len()];
    let mut inv = vec![0u32; ids.len()];
    for (pair, &e) in ids.iter().enumerate() {
        let pos = cursor[e as usize];
        cursor[e as usize] += 1;
        tok_idx[pos] = (pair / k) as u32;
        inv[pair] = pos as u32;
    }
    let segments = (0..n_experts)
        .filter(|&e| counts[e] > 0)
        .map(|e| (e, offsets[e], counts[e]))
        .collect();
    let dev = topk_ids.device();
    let n = ids.len();
    Ok(ExpertGroups {
        tok_idx: Tensor::from_vec(tok_idx, n, dev)?,
        inv: Tensor::from_vec(inv, n, dev)?,
        segments,
    })
}

/// Permute tokens into expert-contiguous order, run `ffn(expert, rows)` once
/// per active expert over its whole segment (a GEMM, not one GEMV per token),
/// then un-permute and combine the K expert outputs with their router weights.
///
/// Segments for which `on_host(expert, rows)` holds receive their rows from a
/// single host copy of the permuted activations, and all host results return
/// to the device in one transfer (one round trip per layer, not per expert).
fn grouped_combine<F, H>(
    x_flat: &Tensor,
    groups: &ExpertGroups,
    topk_w: &Tensor,
    on_host: H,
    mut ffn: F,
) -> Result<Tensor>
where
    F: FnMut(usize, &Tensor) -> Result<Tensor>,
    H: Fn(usize, usize) -> bool,
{
    let (t, k) = topk_w.dims2()?;
    let h = x_flat.dim(1)?;
    let dev = x_flat.device();
    let x_perm = x_flat.index_select(&groups.tok_idx, 0)?;
    let host_mask: Vec<bool> = groups.segments.iter().map(|&(e, _, len)| !dev.is_cpu() && on_host(e, len)).collect();
    let x_host = if host_mask.iter().any(|&b| b) { Some(x_perm.to_device(&Device::Cpu)?) } else { None };
    let mut ys: Vec<Option<Tensor>> = Vec::with_capacity(groups.segments.len());
    let mut host_ys: Vec<Tensor> = Vec::new();
    for (&(e, off, len), &host) in groups.segments.iter().zip(&host_mask) {
        match (&x_host, host) {
            (Some(xh), true) => {
                host_ys.push(ffn(e, &xh.narrow(0, off, len)?.contiguous()?)?.to_dtype(DType::F32)?);
                ys.push(None);
            }
            _ => {
                let seg = x_perm.narrow(0, off, len)?.contiguous()?;
                ys.push(Some(ffn(e, &seg)?.to_dtype(DType::F32)?.to_device(dev)?));
            }
        }
    }
    if !host_ys.is_empty() {
        let back = Tensor::cat(&host_ys, 0)?.to_device(dev)?;
        let mut off = 0usize;
        for (y, &(_, _, len)) in ys.iter_mut().zip(&groups.segments) {
            if y.is_none() {
                *y = Some(back.narrow(0, off, len)?);
                off += len;
            }
        }
    }
    let ys: Vec<Tensor> = ys.into_iter().map(|y| y.ok_or_else(|| anyhow!("missing expert output"))).collect::<Result<_>>()?;
    let y_perm = if ys.len() == 1 { ys[0].clone() } else { Tensor::cat(&ys, 0)? };
    let y = y_perm.index_select(&groups.inv, 0)?.reshape((t, k, h))?;
    Ok(y.broadcast_mul(&topk_w.unsqueeze(2)?)?.sum(1)?)
}

/// Whether every expert of a layer is in host RAM in a format
/// `cpu_experts` runs.
fn all_on_host(mats: [ExpertMats<'_>; 3]) -> bool {
    mats.iter().all(|m| match m {
        ExpertMats::Split(v) => {
            !v.is_empty()
                && v.iter().all(|q| {
                    matches!(q, QMatMul::QTensor(q) if q.device().is_cpu() && crate::cpu_qmat::supports(q.dtype()))
                })
        }
        ExpertMats::Stacked(_) => false,
    })
}

/// The `k` largest router outputs of every row with their softmax weights,
/// as `route` picks them (the first of equals wins).
fn route_on_host(logits: &[f32], n_experts: usize, k: usize, norm_topk_prob: bool) -> Vec<Vec<(u32, f32)>> {
    logits
        .chunks(n_experts)
        .map(|row| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
            let mut order: Vec<u32> = (0..n_experts as u32).collect();
            order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
            let mut top: Vec<(u32, f32)> = order.iter().take(k).map(|&e| (e, (row[e as usize] - max).exp() / sum)).collect();
            if norm_topk_prob {
                let total: f32 = top.iter().map(|t| t.1).sum();
                top.iter_mut().for_each(|t| t.1 /= total.max(1e-9));
            }
            top
        })
        .collect()
}

/// A layer whose experts all live in host RAM, routed and run on the CPU.
fn run_host_layer(
    x: &Tensor,
    routes: Vec<Vec<(u32, f32)>>,
    mats: [ExpertMats<'_>; 3],
    n_experts: usize,
    act: HiddenAct,
) -> Result<Tensor> {
    use crate::cpu_experts::{self, Act, Job};
    fn host(m: ExpertMats<'_>, e: usize) -> Result<&QTensor> {
        match m {
            ExpertMats::Split(v) => match v.get(e) {
                Some(QMatMul::QTensor(q)) => Ok(q),
                _ => Err(anyhow!("expert {e} has no quantized host matrix")),
            },
            ExpertMats::Stacked(_) => Err(anyhow!("expert {e} is not in host RAM")),
        }
    }
    let mut routed: Vec<(Vec<u32>, Vec<f32>)> = vec![Default::default(); n_experts];
    for (t, row) in routes.into_iter().enumerate() {
        for (e, w) in row {
            routed[e as usize].0.push(t as u32);
            routed[e as usize].1.push(w);
        }
    }
    let jobs = routed
        .into_iter()
        .enumerate()
        .filter(|(_, r)| !r.0.is_empty())
        .map(|(e, (tokens, weights))| {
            Ok(Job { gate: host(mats[0], e)?, up: host(mats[1], e)?, down: host(mats[2], e)?, tokens, weights })
        })
        .collect::<Result<Vec<_>>>()?;
    let act = match act {
        HiddenAct::SiLU => Act::Silu,
        HiddenAct::GeLU => Act::Gelu,
        HiddenAct::GeLUExact => Act::GeluExact,
        HiddenAct::ReLU2 => Act::Relu2,
    };
    let xs = x.flatten_all()?.to_vec1::<f32>()?;
    let y = cpu_experts::run(&jobs, &xs, x.dim(1)?, act)?;
    Ok(Tensor::from_vec(y, x.shape(), x.device())?)
}

/// Router logits → softmax → device Top-K, for `x` `[1, T, H]`.
fn route<F>(x: &Tensor, n_tokens: usize, top_k: usize, norm_topk_prob: bool, router: F) -> Result<(Tensor, Tensor, usize)>
where
    F: FnOnce(&Tensor) -> Result<Tensor>,
{
    let logits = router(x)?.to_dtype(DType::F32)?;
    let n_experts = logits.dim(D::Minus1)?;
    let logits = logits.reshape((n_tokens, n_experts))?;
    let k = top_k.clamp(1, n_experts.max(1));
    #[cfg(feature = "cuda")]
    if crate::moe_route::supports(&logits, k) {
        let (ids, w) = crate::moe_route::forward(&logits, k, norm_topk_prob)?;
        return Ok((ids, w, n_experts));
    }
    let probs = candle_nn::ops::softmax(&logits, D::Minus1)?;
    let (ids, w) = device_topk_indices_and_weights(&probs, k, norm_topk_prob)?;
    Ok((ids, w, n_experts))
}

/// Execute a strictly sparse Top-K Mixture-of-Experts block on `x` of shape `[1, T, H]`
/// whose experts are separate named 2D projections (`run_proj(x, name)`).
#[allow(clippy::too_many_arguments)]
pub fn run_moe<FProj>(
    x: &Tensor,
    router_weight: &str,
    experts: &[MoeExpertWeights],
    shared_expert: Option<&MoeExpertWeights>,
    shared_expert_gate: Option<&str>,
    top_k: usize,
    norm_topk_prob: bool,
    act: HiddenAct,
    mut run_proj: FProj,
) -> Result<Tensor>
where
    FProj: FnMut(&Tensor, &str) -> Result<Tensor>,
{
    let (b_sz, seq_len, hidden) = x.dims3()?;
    let orig_dtype = x.dtype();
    let total_tokens = b_sz * seq_len;
    let x_flat = x.reshape((total_tokens, hidden))?;

    let (topk_ids, topk_w, n_experts) =
        route(x, total_tokens, top_k, norm_topk_prob, |x| run_proj(x, router_weight))?;
    if n_experts != experts.len() {
        return Err(anyhow!("router has {n_experts} outputs but {} experts are named", experts.len()));
    }
    let groups = group_by_expert(&topk_ids, n_experts)?;
    let mut acc = grouped_combine(&x_flat, &groups, &topk_w, |_, _| false, |e, seg| {
        let ex = &experts[e];
        let seg3 = seg.unsqueeze(0)?;
        let gate = run_proj(&seg3, &ex.gate_proj)?.to_dtype(DType::F32)?;
        let up = run_proj(&seg3, &ex.up_proj)?.to_dtype(DType::F32)?;
        let inter = (apply_act(&gate, act)? * up)?;
        Ok(run_proj(&inter, &ex.down_proj)?.squeeze(0)?)
    })?;

    if let Some(sh) = shared_expert {
        let gate = run_proj(x, &sh.gate_proj)?;
        let up = run_proj(x, &sh.up_proj)?;
        let inter = (apply_act(&gate, act)? * up)?;
        let mut down = run_proj(&inter, &sh.down_proj)?
            .reshape((total_tokens, hidden))?
            .to_dtype(DType::F32)?;
        if let Some(g) = shared_expert_gate {
            let g = run_proj(x, g)?.reshape((total_tokens, 1))?.to_dtype(DType::F32)?;
            down = down.broadcast_mul(&candle_nn::ops::sigmoid(&g)?)?;
        }
        acc = (acc + down)?;
    }

    let out = acc.reshape((b_sz, seq_len, hidden))?;
    Ok(if out.dtype() != orig_dtype { out.to_dtype(orig_dtype)? } else { out })
}

/// Execute a stacked-expert (`[E, out, in]`) sparse Top-K MoE block with an
/// optional (sigmoid-gated) shared expert, e.g. GGUF Qwen-MoE / Mixtral / DeepSeek.
///
/// - Decode-sized batches on CUDA-resident fused-format experts: three fused
///   indexed kernels, no host sync (CUDA-graph capture-safe).
/// - Larger batches, and experts held as split per-expert matrices: tokens are
///   permuted into expert-contiguous segments and each active expert runs ONE
///   batched GEMM over its segment. Host-resident experts run on the CPU for
///   small segments and are uploaded for large ones.
/// - `mats == None`: dense 3D tensors via `get_weight`, same grouped scheme.
#[allow(clippy::too_many_arguments)]
pub fn run_packed_moe<FProj, FWeight>(
    x: &Tensor,
    router_weight: &str,
    packed: &PackedMoeExperts,
    shared_expert: Option<&MoeExpertWeights>,
    top_k: usize,
    norm_topk_prob: bool,
    act: HiddenAct,
    local_cache: &mut HashMap<String, Tensor>,
    mats: Option<(ExpertMats<'_>, ExpertMats<'_>, ExpertMats<'_>)>,
    opts: MoeExecOpts,
    mut run_proj: FProj,
    mut get_weight: FWeight,
) -> Result<Tensor>
where
    FProj: FnMut(&Tensor, &str, &mut HashMap<String, Tensor>) -> Result<Tensor>,
    FWeight: FnMut(&str, &mut HashMap<String, Tensor>) -> Result<Tensor>,
{
    let (b_sz, seq_len, hidden) = x.dims3()?;
    let orig_dtype = x.dtype();
    let dev = x.device().clone();
    let total_tokens = b_sz * seq_len;
    let x_flat = x.reshape((total_tokens, hidden))?.to_dtype(DType::F32)?;

    let host_layer = mats.filter(|&(g, u, d)| {
        let n = if let ExpertMats::Split(v) = g { v.len() } else { 0 };
        opts.host.on_cpu(total_tokens, top_k, n) && all_on_host([g, u, d])
    });
    let mut acc = if let Some((g, u, d)) = host_layer {
        let logits = run_proj(x, router_weight, local_cache)?.to_dtype(DType::F32)?;
        let n_experts = logits.dim(D::Minus1)?;
        let routes = route_on_host(&logits.flatten_all()?.to_vec1::<f32>()?, n_experts, top_k.clamp(1, n_experts.max(1)), norm_topk_prob);
        run_host_layer(&x_flat, routes, [g, u, d], n_experts, act)?
    } else {
        let (topk_ids, topk_w, n_experts) =
            route(x, total_tokens, top_k, norm_topk_prob, |x| run_proj(x, router_weight, local_cache))?;
        match mats {
            Some((ExpertMats::Stacked(g), ExpertMats::Stacked(u), ExpertMats::Stacked(d)))
                if total_tokens < opts.grouped_min_tokens =>
            {
                let x_3d = x_flat.unsqueeze(1)?; // [T, 1, H]
                let gate = indexed_forward(g, &x_3d, &topk_ids)?; // [T, K, I]
                let up = indexed_forward(u, &x_3d, &topk_ids)?;
                let inter = (apply_act(&gate, act)? * up)?;
                // candle's kernels quantize activations and need the range guard
                // `down_forward` describes; ours multiplies them as they are.
                let down = if runtime_indexed_kernel(d.dtype()) {
                    indexed_forward(d, &inter, &topk_ids)?
                } else {
                    let scale = (inter.abs()?.max_keepdim(D::Minus1)?.max_keepdim(1)?.max_keepdim(0)? / 128.0)?
                        .maximum(1.0f64)?;
                    indexed_forward(d, &inter.broadcast_div(&scale)?.contiguous()?, &topk_ids)?.broadcast_mul(&scale)?
                }; // [T, K, H]
                down.broadcast_mul(&topk_w.unsqueeze(2)?)?.sum(1)?
            }
            Some((g, u, d)) => {
                let groups = group_by_expert(&topk_ids, n_experts)?;
                // An expert runs on the host when its matrices live there and its
                // segment is too small to be worth uploading.
                let host_resident = |m: ExpertMats<'_>, e: usize| match m {
                    ExpertMats::Split(v) => v.get(e).is_some_and(|qm| qmatmul_device(qm).is_cpu()),
                    ExpertMats::Stacked(_) => false,
                };
                let on_host = |e: usize, rows: usize| {
                    matches!(opts.host, HostPolicy::Tokens(limit) if rows < limit) && host_resident(g, e) && host_resident(u, e) && host_resident(d, e)
                };
                grouped_combine(&x_flat, &groups, &topk_w, on_host, |e, seg| {
                    let dev = seg.device();
                    let (gm, um, dm) = (Expert::of(g, e)?.on(dev)?, Expert::of(u, e)?.on(dev)?, Expert::of(d, e)?.on(dev)?);
                    expert_ffn(&gm, &um, &dm, seg, act)
                })?
            }
            None => {
                let gate_3d = get_weight(&packed.gate_exps, local_cache)?;
                let up_3d = get_weight(&packed.up_exps, local_cache)?;
                let down_3d = get_weight(&packed.down_exps, local_cache)?;
                let groups = group_by_expert(&topk_ids, n_experts)?;
                grouped_combine(&x_flat, &groups, &topk_w, |_, _| false, |e, seg| {
                    let g_w = gate_3d.get(e)?.to_device(&dev)?;
                    let u_w = up_3d.get(e)?.to_device(&dev)?;
                    let d_w = down_3d.get(e)?.to_device(&dev)?;
                    let x_sel = seg.to_dtype(g_w.dtype())?;
                    let gate = x_sel.matmul(&g_w.t()?)?.to_dtype(DType::F32)?;
                    let up = x_sel.matmul(&u_w.t()?)?.to_dtype(DType::F32)?;
                    let inter = apply_act(&gate, act)?.mul(&up)?.to_dtype(d_w.dtype())?;
                    Ok(inter.matmul(&d_w.t()?)?.to_dtype(DType::F32)?)
                })?
            }
        }
    };

    if let Some(sh) = shared_expert {
        let gate = run_proj(x, &sh.gate_proj, local_cache)?;
        let up = run_proj(x, &sh.up_proj, local_cache)?;
        let inter = (apply_act(&gate, act)? * up)?;
        let mut down = run_proj(&inter, &sh.down_proj, local_cache)?
            .reshape((total_tokens, hidden))?
            .to_dtype(DType::F32)?;
        if let Some(ref sh_gate_name) = packed.shared_expert_gate {
            let gw = get_weight(sh_gate_name, local_cache)?
                .to_device(&dev)?
                .to_dtype(DType::F32)?
                .reshape((hidden, 1))?;
            let sh_scale = candle_nn::ops::sigmoid(&x_flat.matmul(&gw)?)?;
            down = down.broadcast_mul(&sh_scale)?;
        }
        acc = (acc + down)?;
    }

    let out = acc.reshape((b_sz, seq_len, hidden))?;
    Ok(if out.dtype() != orig_dtype { out.to_dtype(orig_dtype)? } else { out })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All three ways to choose experts agree, ties included.
    #[test]
    fn routes_agree() -> Result<()> {
        let (t, e, k) = (7usize, 200usize, 5usize);
        let mut v: Vec<f32> = (0..t * e).map(|i| ((i * 7919) % 1009) as f32 / 150.0 - 3.0).collect();
        v[e + 3] = 9.0;
        v[e + 150] = 9.0; // a tie: index 3 comes first
        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        // Twice, as when two models are loaded.
        #[cfg(feature = "cuda")]
        devices.extend((0..2).filter_map(|_| Device::new_cuda(0).ok()));
        #[cfg(feature = "metal")]
        devices.extend((0..2).filter_map(|_| Device::new_metal(0).ok()));
        for norm in [false, true] {
            let host = route_on_host(&v, e, k, norm);
            for dev in &devices {
                let x = Tensor::from_slice(&v, (1, t, e), dev)?;
                let (ids, w, _) = route(&x, t, k, norm, |x| Ok(x.clone()))?;
                let (ids, w) = (ids.to_vec2::<u32>()?, w.to_vec2::<f32>()?);
                device_topk_indices_and_weights(&candle_nn::ops::softmax(&x.squeeze(0)?, 1)?, k, norm)?;
                for (row, (ids, w)) in host.iter().zip(ids.iter().zip(&w)) {
                    assert_eq!(&row.iter().map(|p| p.0).collect::<Vec<_>>(), ids, "{dev:?}");
                    assert!(row.iter().zip(w).all(|(p, w)| (p.1 - w).abs() < 1e-5), "{dev:?}: {row:?} vs {w:?}");
                }
            }
        }
        Ok(())
    }
    use std::cell::RefCell;
    use std::collections::HashMap;

    #[test]
    fn moe_top1_routes_to_selected_expert_and_skips_inactive_experts() {
        let dev = Device::Cpu;
        // 2 tokens, hidden=2, 4 experts (<= 8): only experts 0 and 1 should execute!
        let x = Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, 2, 2), &dev).unwrap();
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        // Router: token 0 -> expert 0, token 1 -> expert 1; experts 2 & 3 never picked.
        weights.insert(
            "router".into(),
            Tensor::from_vec(
                vec![10.0f32, 0.0, -10.0, -10.0, 0.0, 10.0, -10.0, -10.0],
                (4, 2),
                &dev,
            )
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap()
            .t()
            .unwrap()
            .contiguous()
            .unwrap(),
        );
        // Correct shape [E=4, H=2]: row e is expert e's weights
        weights.insert(
            "router".into(),
            Tensor::from_vec(
                vec![10.0f32, 0.0, 0.0, 10.0, -10.0, -10.0, -10.0, -10.0],
                (4, 2),
                &dev,
            )
            .unwrap(),
        );
        for (name, scale) in [("e0", 1.0f32), ("e1", 2.0f32), ("e2", 99.0f32), ("e3", 99.0f32)] {
            let eye = Tensor::from_vec(vec![scale, 0.0, 0.0, scale], (2, 2), &dev).unwrap();
            weights.insert(format!("{name}.gate"), eye.clone());
            weights.insert(format!("{name}.up"), eye.clone());
            weights.insert(
                format!("{name}.down"),
                Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (2, 2), &dev).unwrap(),
            );
        }
        let experts = vec![
            MoeExpertWeights { gate_proj: "e0.gate".into(), up_proj: "e0.up".into(), down_proj: "e0.down".into() },
            MoeExpertWeights { gate_proj: "e1.gate".into(), up_proj: "e1.up".into(), down_proj: "e1.down".into() },
            MoeExpertWeights { gate_proj: "e2.gate".into(), up_proj: "e2.up".into(), down_proj: "e2.down".into() },
            MoeExpertWeights { gate_proj: "e3.gate".into(), up_proj: "e3.up".into(), down_proj: "e3.down".into() },
        ];
        let called: RefCell<Vec<String>> = RefCell::new(Vec::new());
        let out = run_moe(&x, "router", &experts, None, None, 1, true, HiddenAct::SiLU, |inp, name| {
            called.borrow_mut().push(name.to_string());
            let w = weights.get(name).unwrap();
            let (b, m, k) = inp.dims3()?;
            let y = inp.reshape((b * m, k))?.matmul(&w.t()?)?;
            Ok(y.reshape((b, m, w.dim(0)?))?)
        })
        .unwrap();

        // Inactive experts e2 and e3 MUST NOT be executed!
        let calls = called.borrow();
        assert!(!calls.iter().any(|c| c.starts_with("e2.") || c.starts_with("e3.")), "inactive experts executed: {calls:?}");

        let v: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        assert!((v[0] - 0.7310586).abs() < 1e-4, "v={v:?}");
        assert!(v[1].abs() < 1e-4);
        assert!(v[2].abs() < 1e-4);
        assert!((v[3] - 3.523188).abs() < 1e-4, "v={v:?}");
    }

    /// Stacked-expert MoE (`run_packed_moe`) against a dequantized per-token
    /// reference, for split (host) experts and - on a GPU - for the fused
    /// decode path and the permuted grouped-GEMM path.
    struct PackedCase {
        x: Tensor,      // [1, T, H]
        router: Tensor, // [E, H]
        g: QTensor,
        u: QTensor,
        d: QTensor,
        want: Tensor, // [T, H]
    }

    fn packed_case(dt: GgmlDType, t: usize) -> PackedCase {
        let dev = Device::Cpu;
        let (e, h, i, k) = (6usize, 256usize, 512usize, 2usize);
        let x = Tensor::randn(0f32, 1.0, (1, t, h), &dev).unwrap();
        let router = Tensor::randn(0f32, 1.0, (e, h), &dev).unwrap();
        let g = QTensor::quantize(&Tensor::randn(0f32, 0.2, (e, i, h), &dev).unwrap(), dt).unwrap();
        let u = QTensor::quantize(&Tensor::randn(0f32, 0.2, (e, i, h), &dev).unwrap(), dt).unwrap();
        let d = QTensor::quantize(&Tensor::randn(0f32, 0.2, (e, h, i), &dev).unwrap(), dt).unwrap();
        let (gd, ud, dd) = (g.dequantize(&dev).unwrap(), u.dequantize(&dev).unwrap(), d.dequantize(&dev).unwrap());
        let xf = x.squeeze(0).unwrap();
        let probs = candle_nn::ops::softmax(&xf.matmul(&router.t().unwrap()).unwrap(), D::Minus1).unwrap();
        let pv: Vec<Vec<f32>> = probs.to_vec2().unwrap();
        let mut rows = Vec::new();
        for (ti, p) in pv.iter().enumerate() {
            let mut order: Vec<usize> = (0..e).collect();
            order.sort_by(|a, b| p[*b].total_cmp(&p[*a]));
            let sel = &order[..k];
            let norm: f32 = sel.iter().map(|&j| p[j]).sum();
            let xt = xf.get(ti).unwrap().unsqueeze(0).unwrap();
            let mut acc = Tensor::zeros((1, h), DType::F32, &dev).unwrap();
            for &j in sel {
                let gate = xt.matmul(&gd.get(j).unwrap().t().unwrap()).unwrap();
                let up = xt.matmul(&ud.get(j).unwrap().t().unwrap()).unwrap();
                let inter = (candle_nn::ops::silu(&gate).unwrap() * up).unwrap();
                let y = inter.matmul(&dd.get(j).unwrap().t().unwrap()).unwrap();
                acc = (acc + (y * (p[j] / norm) as f64).unwrap()).unwrap();
            }
            rows.push(acc);
        }
        let want = Tensor::cat(&rows, 0).unwrap();
        PackedCase { x, router, g, u, d, want }
    }

    fn run_case(c: &PackedCase, dev: &Device, mats: (ExpertMats<'_>, ExpertMats<'_>, ExpertMats<'_>), opts: MoeExecOpts) -> Tensor {
        let packed = PackedMoeExperts { gate_exps: "g".into(), up_exps: "u".into(), down_exps: "d".into(), shared_expert_gate: None };
        let router = c.router.to_device(dev).unwrap();
        let mut lc = HashMap::new();
        run_packed_moe(
            &c.x.to_device(dev).unwrap(),
            "router",
            &packed,
            None,
            2,
            true,
            HiddenAct::SiLU,
            &mut lc,
            Some(mats),
            opts,
            |x, _, _| {
                let (b, m, hh) = x.dims3()?;
                Ok(x.reshape((b * m, hh))?.matmul(&router.t()?)?.reshape((b, m, router.dim(0)?))?)
            },
            |name, _| Err(anyhow!("unexpected weight {name}")),
        )
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
    }

    fn split(q: &QTensor) -> Vec<QMatMul> {
        let copy = QStorage::from_data(q.data().unwrap(), &Device::Cpu, q.dtype()).unwrap();
        split_stacked_experts(QTensor::new(copy, q.shape().clone()).unwrap()).unwrap()
    }

    fn assert_close(got: &Tensor, want: &Tensor, what: &str) {
        let scale: f32 = want.abs().unwrap().max_all().unwrap().to_scalar().unwrap();
        let diff: f32 = (got - want).unwrap().abs().unwrap().max_all().unwrap().to_scalar().unwrap();
        // Quantized-activation paths (MMQ q8_1, CPU int8) bound the error.
        assert!(diff <= 0.05 * scale.max(1e-3), "{what}: max diff {diff} vs scale {scale}");
    }

    #[test]
    fn packed_split_experts_match_reference_on_cpu() {
        for dt in [GgmlDType::Q8_0, GgmlDType::Q5_0, GgmlDType::Q4_1] {
            let c = packed_case(dt, 7);
            let (gs, us, ds) = (split(&c.g), split(&c.u), split(&c.d));
            let mats = (ExpertMats::Split(&gs), ExpertMats::Split(&us), ExpertMats::Split(&ds));
            let got = run_case(&c, &Device::Cpu, mats, MoeExecOpts::default());
            assert_close(&got, &c.want, &format!("split {dt:?}"));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn packed_stacked_fused_and_grouped_match_reference_on_cuda() {
        let Ok(gpu) = Device::new_cuda(0) else { return };
        let up = |q: &QTensor| QTensor::new(QStorage::from_data(q.data().unwrap(), &gpu, q.dtype()).unwrap(), q.shape().clone()).unwrap();
        for dt in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q5_1, GgmlDType::Q4_0, GgmlDType::Q8_0] {
            let c = packed_case(dt, 9);
            let (g, u, d) = (up(&c.g), up(&c.u), up(&c.d));
            assert!(qtensor_supports_fused_cuda_moe(&g));
            let mats = (ExpertMats::Stacked(&g), ExpertMats::Stacked(&u), ExpertMats::Stacked(&d));
            let fused = run_case(&c, &gpu, mats, MoeExecOpts { grouped_min_tokens: 1000, host: HostPolicy::Tokens(1) });
            assert_close(&fused, &c.want, &format!("fused {dt:?}"));
            let grouped = run_case(&c, &gpu, mats, MoeExecOpts { grouped_min_tokens: 1, host: HostPolicy::Tokens(1) });
            assert_close(&grouped, &c.want, &format!("grouped {dt:?}"));
            // Host-split experts driven from GPU activations (uploaded per use).
            let (gs, us, ds) = (split(&c.g), split(&c.u), split(&c.d));
            let host = (ExpertMats::Split(&gs), ExpertMats::Split(&us), ExpertMats::Split(&ds));
            let measured = HostPolicy::Measured { cpu_s: 1.0, upload_s: 1e-9 };
            for host_policy in [HostPolicy::Tokens(1), HostPolicy::Tokens(1000), measured] {
                let got = run_case(&c, &gpu, host, MoeExecOpts { grouped_min_tokens: 1, host: host_policy });
                assert_close(&got, &c.want, &format!("host-split {dt:?} {host_policy:?}"));
            }
        }
    }
}
