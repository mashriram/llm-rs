//! Single-launch kernels for per-step work every decoder does, whatever its
//! architecture:
//! - `kv_write`:   store this step's K and V rows into their paged pools;
//! - `row_guard`:  per-row range guard before an int8-activation quantized
//!   matmul (`scale = max(1, max|x| / limit)`, `x / scale`);
//! - `split_columns` / `add_bias`: linear-layer bias, and the outputs of one
//!   GEMM that stands in for several projections of the same input;
//! - `swap_heads`: `[b, x, y, d] -> [b, y, x, d]` (grouped-query packing);
//! - `argmax_rows`: greedy token per logits row, read in the logits' dtype.
//!
//! CUDA kernels (NVRTC). Every other device, and any dtype the kernels do not
//! cover, runs the equivalent tensor composition. The choice is a pure
//! function of device + dtype + shape, never a try-and-fall-back.

#[cfg(feature = "cuda")]
use anyhow::{anyhow, bail};
use anyhow::Result;
use candle_core::{DType, Device, Tensor, D};

/// Whether these kernels run on `dev` (elsewhere the tensor composition does).
#[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
pub fn has_kernels(dev: &Device) -> bool {
    #[cfg(feature = "cuda")]
    {
        matches!(dev, Device::Cuda(_)) && crate::fused_delta::nvrtc_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

/// Stores rows `[tokens, d]` of K and V into pools whose rows (`d` values
/// each) are addressed by `slots` (`[tokens]` u32), in place.
pub fn kv_write(k_pool: &Tensor, v_pool: &Tensor, slots: &Tensor, k_rows: &Tensor, v_rows: &Tensor) -> Result<()> {
    let (tokens, d) = k_rows.dims2()?;
    let _ = d; // only the CUDA kernel needs it
    if tokens == 0 {
        return Ok(());
    }
    let k_rows = k_rows.to_dtype(k_pool.dtype())?.contiguous()?;
    let v_rows = v_rows.to_dtype(v_pool.dtype())?.contiguous()?;
    #[cfg(feature = "cuda")]
    if has_kernels(k_pool.device())
        && k_pool.dtype() == v_pool.dtype()
        && matches!(k_pool.dtype(), DType::F16 | DType::BF16)
        && v_rows.dims2()? == (tokens, d)
        && k_pool.elem_count() % d == 0
        && k_pool.dims() == v_pool.dims()
        && k_pool.is_contiguous()
        && v_pool.is_contiguous()
        && slots.is_contiguous()
        && slots.elem_count() == tokens
    {
        return cuda::kv_write(k_pool, v_pool, slots, &k_rows, &v_rows, tokens, d);
    }
    for (pool, rows) in [(k_pool, &k_rows), (v_pool, &v_rows)] {
        let d = rows.dim(1)?;
        let flat = pool.reshape((pool.elem_count() / d, d))?;
        let idx = slots.unsqueeze(1)?.broadcast_as((tokens, d))?.contiguous()?;
        flat.scatter_set(&idx, rows, 0)?;
    }
    Ok(())
}

/// `(x / s, s)` with `s = max(1, max|row| / limit)` for every last-dim row;
/// both F32. Rows are independent, so one sequence's outlier never changes
/// how another sequence in the batch is computed.
pub fn row_guard(x: &Tensor, limit: f32) -> Result<(Tensor, Tensor)> {
    #[cfg(feature = "cuda")]
    if has_kernels(x.device()) && matches!(x.dtype(), DType::F32 | DType::BF16) && x.elem_count() > 0 {
        return cuda::row_guard(&x.contiguous()?, limit);
    }
    let x = x.to_dtype(DType::F32)?;
    let s = (x.abs()?.max_keepdim(D::Minus1)? / limit as f64)?.maximum(1f32)?;
    Ok((x.broadcast_div(&s)?, s))
}

/// Most outputs one [`split_columns`] call produces.
pub const MAX_SPLIT: usize = 4;

/// Splits `x` `[m, sum(sizes)]` by columns into contiguous `[m, sizes[i]]`
/// tensors, adding `bias` (`[sum(sizes)]`) on the way.
pub fn split_columns(x: &Tensor, bias: Option<&Tensor>, sizes: &[usize]) -> Result<Vec<Tensor>> {
    let (m, n) = x.dims2()?;
    anyhow::ensure!(
        !sizes.is_empty() && sizes.len() <= MAX_SPLIT && sizes.iter().sum::<usize>() == n,
        "split_columns: sizes {sizes:?} do not partition {n} columns"
    );
    if let Some(b) = bias {
        anyhow::ensure!(b.dims() == [n], "split_columns: bias {:?} for {n} columns", b.dims());
    }
    #[cfg(feature = "cuda")]
    if has_kernels(x.device())
        && matches!(x.dtype(), DType::F32 | DType::BF16)
        && bias.is_none_or(|b| b.dtype() == x.dtype() && b.is_contiguous())
        && m * n > 0
    {
        let flat = cuda::split_columns(&x.contiguous()?, bias, sizes, m, n)?;
        let mut at = 0;
        return sizes
            .iter()
            .map(|&s| {
                let t = flat.narrow(0, at, m * s)?.reshape((m, s))?;
                at += m * s;
                Ok(t)
            })
            .collect();
    }
    let _ = m;
    let x = match bias {
        Some(b) => x.broadcast_add(&b.to_dtype(x.dtype())?)?,
        None => x.clone(),
    };
    let mut at = 0;
    sizes
        .iter()
        .map(|&s| {
            let t = x.narrow(1, at, s)?.contiguous()?;
            at += s;
            Ok(t)
        })
        .collect()
}

/// `x + bias` over the last dimension.
pub fn add_bias(x: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let n = x.dim(D::Minus1)?;
    if has_kernels(x.device()) && bias.dims() == [n] && x.elem_count() > 0 {
        let out = split_columns(&x.reshape(((), n))?, Some(bias), &[n])?;
        return Ok(out[0].reshape(x.shape())?);
    }
    Ok(x.broadcast_add(bias)?)
}

/// `[b, x, y, d] -> [b, y, x, d]`, contiguous.
pub fn swap_heads(t: &Tensor) -> Result<Tensor> {
    let (b, x, y, d) = t.dims4()?;
    #[cfg(feature = "cuda")]
    if has_kernels(t.device()) && matches!(t.dtype(), DType::F16 | DType::BF16) && b * x * y * d > 0 {
        return cuda::swap_heads(&t.contiguous()?, (b, x, y, d));
    }
    let _ = (b, x, y, d);
    Ok(t.transpose(1, 2)?.contiguous()?)
}

/// Index of the largest value of every row of `[rows, n]` (the first one on
/// ties). NaNs never win.
pub fn argmax_rows(x: &Tensor) -> Result<Vec<u32>> {
    let (rows, n) = x.dims2()?;
    #[cfg(feature = "cuda")]
    if has_kernels(x.device()) && matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16) && rows * n > 0 {
        return cuda::argmax_rows(&x.contiguous()?, rows, n);
    }
    let _ = (rows, n);
    Ok(x.to_dtype(DType::F32)?.argmax(D::Minus1)?.to_dtype(DType::U32)?.to_vec1()?)
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    /// `T` is the storage type; `ld` widens it to float.
    fn source(dt: DType) -> String {
        let (ty, load) = match dt {
            DType::BF16 => ("unsigned short", "return __uint_as_float(((unsigned int)x) << 16);"),
            DType::F16 => (
                "unsigned short",
                "unsigned int s = (x & 0x8000u) << 16, e = (x >> 10) & 31u, m = x & 1023u;
                 if (e == 31u) return __uint_as_float(s | 0x7F800000u | (m << 13));
                 if (e == 0u) { float f = (float)m * 5.9604644775390625e-8f; return s ? -f : f; }
                 return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));",
            ),
            _ => ("float", "return x;"),
        };
        let store = match dt {
            // Round to nearest even; NaN keeps its payload's top bits set.
            DType::BF16 => {
                "unsigned int b = __float_as_uint(x);
                 if (x != x) return (unsigned short)((b >> 16) | 0x40u);
                 return (unsigned short)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);"
            }
            DType::F16 => "return (unsigned short)0;", // no F16 kernel stores a converted value
            _ => "return x;",
        };
        format!(
            "typedef {ty} T;\n__device__ __forceinline__ float ld(T x) {{ {load} }}\n\
             __device__ __forceinline__ T st(float x) {{ {store} }}\n{BODY}"
        )
    }

    const BODY: &str = r#"
extern "C" __global__ void kv_write(T* __restrict__ kp, T* __restrict__ vp, const unsigned int* __restrict__ slot,
                                    const T* __restrict__ k, const T* __restrict__ v, long long n, int d) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long t = i / d, dst = (long long)slot[t] * d + (i - t * d);
    kp[dst] = k[i];
    vp[dst] = v[i];
}
// Part p (columns [c0, c1)) of the output starts at m * c0 and is m x (c1 - c0).
extern "C" __global__ void split_columns(const T* __restrict__ x, const T* __restrict__ b, T* __restrict__ o,
                                         long long m, int n, int has_bias, int e0, int e1, int e2) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * n) return;
    const long long r = i / n; const int c = (int)(i - r * n);
    const int c0 = c < e0 ? 0 : c < e1 ? e0 : c < e2 ? e1 : e2;
    const int c1 = c < e0 ? e0 : c < e1 ? e1 : c < e2 ? e2 : n;
    o[m * c0 + r * (c1 - c0) + (c - c0)] = has_bias ? st(ld(x[i]) + ld(b[c])) : x[i];
}
struct __align__(4 * sizeof(T)) T4 { T v[4]; };
extern "C" __global__ void swap_heads(const T* __restrict__ s, T* __restrict__ o, long long n, int x, int y, int d, int w) {
    // A thread moves `w` (1 or 4) neighbours of a row.
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * w;
    if (i >= n) return;
    const long long row = i / d, b = row / ((long long)x * y);
    const int k = (int)(i - row * d), xy = (int)(row - b * x * y), xi = xy / y, yi = xy - xi * y;
    T* to = o + ((b * y + yi) * x + xi) * d + k;
    if (w == 4) *(T4*)to = *(const T4*)(s + i); else *to = s[i];
}
extern "C" __global__ void row_guard(const T* __restrict__ x, float* __restrict__ o, float* __restrict__ s, int d, float limit) {
    __shared__ float red[256];
    const long long r = blockIdx.x;
    const T* xr = x + r * d; float* orow = o + r * d;
    float m = 0.f;
    for (int i = threadIdx.x; i < d; i += 256) m = fmaxf(m, fabsf(ld(xr[i])));
    red[threadIdx.x] = m;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (threadIdx.x < k) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + k]); __syncthreads(); }
    const float sc = fmaxf(1.f, red[0] / limit), inv = 1.f / sc;
    if (threadIdx.x == 0) s[r] = sc;
    for (int i = threadIdx.x; i < d; i += 256) orow[i] = ld(xr[i]) * inv;
}
// Key: value bits mapped to an order-preserving integer, then the inverted
// index, so the maximum key is the largest value and, on ties, the first.
extern "C" __global__ void argmax_rows(const T* __restrict__ x, unsigned long long* __restrict__ o, int n, int chunk, int per_row) {
    __shared__ unsigned long long red[256];
    const int row = blockIdx.x / per_row, c = blockIdx.x % per_row;
    const T* xr = x + (long long)row * n;
    const int lo = c * chunk, hi = lo + chunk < n ? lo + chunk : n;
    unsigned long long best = 0ull;
    for (int i = lo + threadIdx.x; i < hi; i += 256) {
        const float f = ld(xr[i]);
        if (f != f) continue;
        const unsigned int b = __float_as_uint(f + 0.f);
        const unsigned int key = (b >> 31) ? ~b : (b | 0x80000000u);
        const unsigned long long e = ((unsigned long long)key << 32) | (unsigned int)(~(unsigned int)i);
        if (e > best) best = e;
    }
    red[threadIdx.x] = best;
    __syncthreads();
    for (int k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k && red[threadIdx.x + k] > red[threadIdx.x]) red[threadIdx.x] = red[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(&o[row], red[0]);
}
"#;

    /// Module name and PTX for `dt`, compiled once per process.
    fn module(dt: DType) -> Result<(&'static str, Arc<str>)> {
        static P: OnceLock<Mutex<HashMap<&'static str, Arc<str>>>> = OnceLock::new();
        let name = match dt {
            DType::BF16 => "llm_step_bf16",
            DType::F16 => "llm_step_f16",
            _ => "llm_step_f32",
        };
        let mut c = P.get_or_init(Default::default).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        if let Some(p) = c.get(name) {
            return Ok((name, p.clone()));
        }
        let ptx: Arc<str> = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(source(dt))
            .map_err(|e| anyhow!("NVRTC compile of {name} failed: {e:?}"))?
            .to_src()
            .into();
        c.insert(name, ptx.clone());
        Ok((name, ptx))
    }

    /// candle's function type is not nameable outside candle, hence a macro.
    macro_rules! func {
        ($t:expr, $name:literal, $dt:expr) => {{
            let Device::Cuda(cd) = $t.device() else { bail!("CUDA tensor expected") };
            let (m, ptx) = module($dt)?;
            cd.get_or_load_custom_func($name, m, &ptx)?
        }};
    }

    fn v<'a, U: candle_core::cuda_backend::CudaDType>(s: &'a candle_core::Storage, l: &candle_core::Layout) -> Result<CudaView<'a, U>> {
        let candle_core::Storage::Cuda(cs) = s else { bail!("expected CUDA storage") };
        Ok(cs.as_cuda_slice::<U>()?.slice(l.start_offset()..))
    }

    /// Output buffer the launched kernel fills completely.
    fn out(shape: impl Into<candle_core::Shape>, dt: DType, dev: &Device) -> Result<Tensor> {
        // SAFETY: every element is written by the kernel launched right after,
        // before anything can read the tensor.
        Ok(unsafe { Tensor::empty(shape, dt, dev)? })
    }

    pub(super) fn kv_write(kp: &Tensor, vp: &Tensor, slots: &Tensor, k: &Tensor, val: &Tensor, tokens: usize, d: usize) -> Result<()> {
        let f = func!(kp, "kv_write", DType::BF16); // moves 16-bit values untouched
        let n = (tokens * d) as i64;
        let di = d as i32;
        let cfg = LaunchConfig { grid_dim: ((n as usize).div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (a, b, s, c, e) =
            (kp.storage_and_layout(), vp.storage_and_layout(), slots.storage_and_layout(), k.storage_and_layout(), val.storage_and_layout());
        let sv = v::<u32>(&s.0, s.1)?;
        macro_rules! go {
            ($t:ty) => {{
                let (a, b, c, e) = (v::<$t>(&a.0, a.1)?, v::<$t>(&b.0, b.1)?, v::<$t>(&c.0, c.1)?, v::<$t>(&e.0, e.1)?);
                let mut l = f.builder();
                l.arg(&a).arg(&b).arg(&sv).arg(&c).arg(&e).arg(&n).arg(&di);
                // SAFETY: args match `kv_write`; rows hold n values and every
                // slot is a pool row (checked when the step's table is built).
                unsafe { l.launch(cfg) }.map_err(|e| anyhow!("kv_write launch: {e:?}"))?;
            }};
        }
        if kp.dtype() == DType::BF16 {
            go!(half::bf16)
        } else {
            go!(half::f16)
        }
        Ok(())
    }

    pub(super) fn row_guard(x: &Tensor, limit: f32) -> Result<(Tensor, Tensor)> {
        let f = func!(x, "row_guard", x.dtype());
        let d = x.dim(D::Minus1)?;
        let rows = x.elem_count() / d;
        let mut sdims = x.dims().to_vec();
        if let Some(l) = sdims.last_mut() {
            *l = 1;
        }
        let o = out(x.shape(), DType::F32, x.device())?;
        let s = out(sdims, DType::F32, x.device())?;
        let di = d as i32;
        let cfg = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        {
            let (xs, os, ss) = (x.storage_and_layout(), o.storage_and_layout(), s.storage_and_layout());
            let (ov, sv) = (v::<f32>(&os.0, os.1)?, v::<f32>(&ss.0, ss.1)?);
            macro_rules! go {
                ($t:ty) => {{
                    let xv = v::<$t>(&xs.0, xs.1)?;
                    let mut l = f.builder();
                    l.arg(&xv).arg(&ov).arg(&sv).arg(&di).arg(&limit);
                    // SAFETY: args match `row_guard`; x and o hold rows*d values, s holds rows.
                    unsafe { l.launch(cfg) }.map_err(|e| anyhow!("row_guard launch: {e:?}"))?;
                }};
            }
            if x.dtype() == DType::BF16 {
                go!(half::bf16)
            } else {
                go!(f32)
            }
        }
        Ok((o, s))
    }

    fn blocks(n: usize) -> LaunchConfig {
        LaunchConfig { grid_dim: (n.div_ceil(256) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
    }

    pub(super) fn split_columns(x: &Tensor, bias: Option<&Tensor>, sizes: &[usize], m: usize, n: usize) -> Result<Tensor> {
        let f = func!(x, "split_columns", x.dtype());
        let o = out(m * n, x.dtype(), x.device())?;
        // Exclusive end column of parts 0..3; unused parts end at n.
        let mut ends = [n as i32; 3];
        let mut at = 0;
        for (e, s) in ends.iter_mut().zip(sizes) {
            at += *s as i32;
            *e = at;
        }
        let (mi, ni, hb) = (m as i64, n as i32, bias.is_some() as i32);
        let b = bias.unwrap_or(x); // never read when hb == 0
        {
            let (xs, bs, os) = (x.storage_and_layout(), b.storage_and_layout(), o.storage_and_layout());
            macro_rules! go {
                ($t:ty) => {{
                    let (xv, bv, ov) = (v::<$t>(&xs.0, xs.1)?, v::<$t>(&bs.0, bs.1)?, v::<$t>(&os.0, os.1)?);
                    let mut l = f.builder();
                    l.arg(&xv).arg(&bv).arg(&ov).arg(&mi).arg(&ni).arg(&hb).arg(&ends[0]).arg(&ends[1]).arg(&ends[2]);
                    // SAFETY: args match `split_columns`; x and o hold m*n values, the bias (if any) n.
                    unsafe { l.launch(blocks(m * n)) }.map_err(|e| anyhow!("split_columns launch: {e:?}"))?;
                }};
            }
            if x.dtype() == DType::BF16 {
                go!(half::bf16)
            } else {
                go!(f32)
            }
        }
        Ok(o)
    }

    pub(super) fn swap_heads(t: &Tensor, (b, x, y, d): (usize, usize, usize, usize)) -> Result<Tensor> {
        let f = func!(t, "swap_heads", DType::BF16); // moves 16-bit values untouched
        let n = b * x * y * d;
        let o = out((b, y, x, d), t.dtype(), t.device())?;
        let (ni, xi, yi, di) = (n as i64, x as i32, y as i32, d as i32);
        {
            let (ts, os) = (t.storage_and_layout(), o.storage_and_layout());
            // Four at once needs rows and buffers aligned to four values.
            let w = if d % 4 == 0 && ts.1.start_offset() % 4 == 0 && os.1.start_offset() % 4 == 0 { 4 } else { 1 };
            let wi = w as i32;
            macro_rules! go {
                ($t:ty) => {{
                    let (tv, ov) = (v::<$t>(&ts.0, ts.1)?, v::<$t>(&os.0, os.1)?);
                    let mut l = f.builder();
                    l.arg(&tv).arg(&ov).arg(&ni).arg(&xi).arg(&yi).arg(&di).arg(&wi);
                    // SAFETY: args match `swap_heads`; both tensors hold n
                    // values, and w divides n and both start offsets.
                    unsafe { l.launch(blocks(n / w)) }.map_err(|e| anyhow!("swap_heads launch: {e:?}"))?;
                }};
            }
            if t.dtype() == DType::BF16 {
                go!(half::bf16)
            } else {
                go!(half::f16)
            }
        }
        Ok(o)
    }

    pub(super) fn argmax_rows(x: &Tensor, rows: usize, n: usize) -> Result<Vec<u32>> {
        const CHUNK: usize = 16384;
        let f = func!(x, "argmax_rows", x.dtype());
        let per_row = n.div_ceil(CHUNK);
        let o = Tensor::zeros(rows, DType::I64, x.device())?;
        let (ni, ci, pi) = (n as i32, CHUNK as i32, per_row as i32);
        let cfg = LaunchConfig { grid_dim: ((rows * per_row) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        {
            let (xs, os) = (x.storage_and_layout(), o.storage_and_layout());
            let ov = v::<i64>(&os.0, os.1)?;
            macro_rules! go {
                ($t:ty) => {{
                    let xv = v::<$t>(&xs.0, xs.1)?;
                    let mut l = f.builder();
                    l.arg(&xv).arg(&ov).arg(&ni).arg(&ci).arg(&pi);
                    // SAFETY: args match `argmax_rows`; x holds rows*n values, o holds rows (zeroed).
                    unsafe { l.launch(cfg) }.map_err(|e| anyhow!("argmax_rows launch: {e:?}"))?;
                }};
            }
            match x.dtype() {
                DType::BF16 => go!(half::bf16),
                DType::F16 => go!(half::f16),
                _ => go!(f32),
            }
        }
        // An all-NaN row keeps the zero key: report token 0.
        Ok(o.to_vec1::<i64>()?.into_iter().map(|e| if e == 0 { 0 } else { !(e as u32) }).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut v = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        if let Ok(d) = Device::new_cuda(0) {
            v.push(d);
        }
        v
    }

    #[test]
    fn argmax_takes_the_first_of_ties_and_skips_long_tails() -> Result<()> {
        let n = 40_001; // spans several chunks, last one partial
        let mut data = vec![-5f32; 4 * n];
        data[17] = 3.0;
        data[30_000] = 3.0; // tie: 17 wins
        data[n + n - 1] = -1.0; // last element, all negative
        data[2 * n + 16_384] = 1e30; // chunk boundary
        // Row 3 stays constant: the first index wins.
        for dev in devices() {
            for dt in [DType::F32, DType::BF16] {
                let t = Tensor::from_slice(&data, (4, n), &dev)?.to_dtype(dt)?;
                assert_eq!(argmax_rows(&t)?, vec![17, (n - 1) as u32, 16_384, 0], "{dev:?} {dt:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn row_guard_scales_only_rows_past_the_limit() -> Result<()> {
        let mut data = vec![0.5f32; 3 * 300];
        data[300 + 299] = -1280.0;
        for dev in devices() {
            for dt in [DType::F32, DType::BF16] {
                let x = Tensor::from_slice(&data, (1, 3, 300), &dev)?.to_dtype(dt)?;
                let (y, s) = row_guard(&x, 128.0)?;
                assert_eq!(s.flatten_all()?.to_vec1::<f32>()?, vec![1.0, 10.0, 1.0], "{dev:?} {dt:?}");
                let back = y.broadcast_mul(&s)?.flatten_all()?.to_vec1::<f32>()?;
                assert!(back.iter().zip(&data).all(|(a, b)| (a - b).abs() <= 1e-4 * b.abs().max(1.0)), "{dev:?} {dt:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn kv_write_places_rows_and_leaves_the_rest() -> Result<()> {
        for dev in devices() {
            let dt = if dev.is_cpu() { DType::F32 } else { DType::BF16 };
            let pool = || Tensor::zeros((2, 4, 2, 8), dt, &dev);
            let (kp, vp) = (pool()?, pool()?);
            let k = Tensor::arange(1f32, 49.0, &Device::Cpu)?.reshape((3, 16))?.to_device(&dev)?;
            let v = (&k * -1.0)?;
            kv_write(&kp, &vp, &Tensor::new(&[6u32, 0, 3], &dev)?, &k, &v)?;
            let rows = |t: &Tensor| -> Result<Vec<Vec<f32>>> { Ok(t.reshape((8, 16))?.to_dtype(DType::F32)?.to_vec2()?) };
            let (got_k, got_v, want) = (rows(&kp)?, rows(&vp)?, k.to_vec2::<f32>()?);
            for (slot, src) in [(6, Some(0)), (0, Some(1)), (3, Some(2)), (1, None), (7, None)] {
                let w = src.map_or(vec![0.0; 16], |s: usize| want[s].clone());
                assert_eq!(got_k[slot], w, "{dev:?} k slot {slot}");
                assert_eq!(got_v[slot], w.iter().map(|x| 0.0 - x).collect::<Vec<_>>(), "{dev:?} v slot {slot}");
            }
        }
        Ok(())
    }

    #[test]
    fn split_columns_adds_bias_and_partitions() -> Result<()> {
        let (m, sizes) = (5usize, [7usize, 300, 2]);
        let n: usize = sizes.iter().sum();
        let x: Vec<f32> = (0..m * n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 8.0).collect();
        let b: Vec<f32> = (0..n).map(|i| (i % 13) as f32 / 4.0 - 1.0).collect();
        for dev in devices() {
            for dt in [DType::F32, DType::BF16] {
                let xt = Tensor::from_slice(&x, (m, n), &dev)?.to_dtype(dt)?;
                let bt = Tensor::from_slice(&b, n, &dev)?.to_dtype(dt)?;
                for bias in [None, Some(&bt)] {
                    let want = match bias {
                        Some(b) => xt.to_dtype(DType::F32)?.broadcast_add(&b.to_dtype(DType::F32)?)?.to_dtype(dt)?,
                        None => xt.clone(),
                    };
                    let mut at = 0;
                    for (t, &s) in split_columns(&xt, bias, &sizes)?.iter().zip(&sizes) {
                        assert_eq!(t.dims(), [m, s]);
                        let w = want.narrow(1, at, s)?.contiguous()?;
                        let vals = |t: &Tensor| -> Result<Vec<f32>> { Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?) };
                        assert_eq!(vals(t)?, vals(&w)?, "{dev:?} {dt:?} bias={} at {at}", bias.is_some());
                        at += s;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn swap_heads_matches_transpose() -> Result<()> {
        for dev in devices() {
            let vals = |t: &Tensor| -> Result<Vec<f32>> { Ok(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?) };
            for (d, skip) in [(4, 0), (4, 1), (5, 0), (64, 0)] {
                let n = 3 * 2 * 7 * d;
                let t = (Tensor::arange(0u32, (n + skip) as u32, &dev)?.to_dtype(DType::F32)? * 0.5)?.to_dtype(DType::BF16)?;
                let t = t.narrow(0, skip, n)?.reshape((3, 2, 7, d))?;
                assert_eq!(vals(&swap_heads(&t)?)?, vals(&t.transpose(1, 2)?.contiguous()?)?, "{dev:?} {d} {skip}");
            }
        }
        Ok(())
    }
}
