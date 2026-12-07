//! Int8-compressed paged KV cache (CUDA, NVRTC).
//!
//! Halves KV memory versus F16/BF16 pages so a VRAM-limited device can hold
//! twice the context / concurrency. Pool layout matches the F16 paged pool
//! (`[blocks, PAGE, n_kv, head_dim]`), stored as `u8` (value + 128) with one
//! F32 absmax scale per `(token, kv_head)` in `[blocks, PAGE, n_kv]`.
//!
//! Kernels:
//! - `kv_q8_write`:     quantize this step's new K or V rows and scatter them
//!   into their page slots (one warp per token x kv head).
//! - `attn_q8_decode`:  fused decode attention (one query token per sequence)
//!   reading int8 pages directly through the block table - same inputs and
//!   fixed shapes as the F16 decode step, so it is CUDA-graph capturable.
//!   GQA, sliding windows; online softmax split over warps.
//! - `kv_q8_dequant`:   expand a list of pages to the activation dtype. Prefill
//!   steps (several query tokens per sequence) dequantize only the pages the
//!   batch references and run the regular flash paged kernel over them.
//!
//! Pure function of device + KV dtype, chosen at load; any other device
//! returns an explicit error (no silent fallback).

use anyhow::{anyhow, bail, Result};
use candle_core::{DType, Tensor};

/// Kernel source for one `(activation dtype, head_dim, page size)` triple.
pub fn kernel_source(dtype: DType, head_dim: usize, page: usize) -> Result<String> {
    let (ty, load, store) = match dtype {
        DType::BF16 => (
            "unsigned short",
            "return __uint_as_float(((unsigned int)(x)) << 16);",
            "unsigned int u = __float_as_uint(x); u += 0x7FFFu + ((u >> 16) & 1u); return (unsigned short)(u >> 16);",
        ),
        DType::F16 => (
            "unsigned short",
            "float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(x)); return f;",
            "unsigned short h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(x)); return h;",
        ),
        DType::F32 => ("float", "return x;", "return x;"),
        other => bail!("int8 KV kernels: unsupported activation dtype {other:?}"),
    };
    Ok(format!(
        r#"
typedef {ty} T;
#define D {head_dim}
#define NPER ((D + 31) / 32)
#define NW 8
#define PAGE {page}
__device__ __forceinline__ float ld(T x) {{ {load} }}
__device__ __forceinline__ T st(float x) {{ {store} }}

extern "C" __global__ void kv_q8_write(const T* __restrict__ rows, const unsigned int* __restrict__ slots,
                                       unsigned char* __restrict__ pool, float* __restrict__ scales, int KVH) {{
    const int t = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    const T* r = rows + ((long long)t * KVH + h) * D;
    float x[NPER];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < NPER; ++i) {{
        int d = lane + 32 * i;
        x[i] = d < D ? ld(r[d]) : 0.f;
        amax = fmaxf(amax, fabsf(x[i]));
    }}
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = amax / 127.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    const long long row = (long long)slots[t] * KVH + h;
    unsigned char* p = pool + row * D;
    #pragma unroll
    for (int i = 0; i < NPER; ++i) {{
        int d = lane + 32 * i;
        if (d < D) {{
            int q = __float2int_rn(x[i] * inv);
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            p[d] = (unsigned char)(q + 128);
        }}
    }}
    if (lane == 0) scales[row] = s;
}}

extern "C" __global__ void kv_q8_dequant(const unsigned char* __restrict__ pool, const float* __restrict__ scales,
                                         const unsigned int* __restrict__ src, T* __restrict__ out, int KVH) {{
    const int row = blockIdx.x, h = blockIdx.y;
    const long long srow = ((long long)src[row / PAGE] * PAGE + row % PAGE) * KVH + h;
    const float s = scales[srow];
    const unsigned char* p = pool + srow * D;
    T* o = out + ((long long)row * KVH + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = st((float)((int)p[d] - 128) * s);
}}

extern "C" __global__ void attn_q8_decode(const T* __restrict__ q,
                                          const unsigned char* __restrict__ kp, const float* __restrict__ ks,
                                          const unsigned char* __restrict__ vp, const float* __restrict__ vs,
                                          const unsigned int* __restrict__ table, const unsigned int* __restrict__ cu_k,
                                          T* __restrict__ out, int H, int KVH, int maxb, float scale, int window_left) {{
    const int h = blockIdx.x, b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (H / KVH);
    const int L = (int)(cu_k[b + 1] - cu_k[b]);
    int start = 0;
    if (window_left >= 0) {{ start = L - 1 - window_left; if (start < 0) start = 0; }}
    const T* qp = q + ((long long)b * H + h) * D;
    float qr[NPER], acc[NPER];
    #pragma unroll
    for (int i = 0; i < NPER; ++i) {{
        int d = lane + 32 * i;
        qr[i] = d < D ? ld(qp[d]) * scale : 0.f;
        acc[i] = 0.f;
    }}
    float m = -1e30f, l = 0.f;
    const unsigned int* tb = table + (long long)b * maxb;
    for (int j = start + warp; j < L; j += NW) {{
        const long long row = ((long long)tb[j / PAGE] * PAGE + (j % PAGE)) * KVH + kvh;
        const unsigned char* kr = kp + row * D;
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < NPER; ++i) {{
            int d = lane + 32 * i;
            if (d < D) dot += qr[i] * (float)((int)kr[d] - 128);
        }}
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float sc = dot * ks[row];
        const float mn = fmaxf(m, sc);
        const float corr = __expf(m - mn);
        const float p = __expf(sc - mn);
        l = l * corr + p;
        const float pv = p * vs[row];
        const unsigned char* vr = vp + row * D;
        #pragma unroll
        for (int i = 0; i < NPER; ++i) {{
            int d = lane + 32 * i;
            if (d < D) acc[i] = acc[i] * corr + pv * (float)((int)vr[d] - 128);
        }}
        m = mn;
    }}
    __shared__ float sm[NW], sl[NW];
    __shared__ float sacc[NW * D];
    if (lane == 0) {{ sm[warp] = m; sl[warp] = l; }}
    #pragma unroll
    for (int i = 0; i < NPER; ++i) {{
        int d = lane + 32 * i;
        if (d < D) sacc[warp * D + d] = acc[i];
    }}
    __syncthreads();
    float M = -1e30f;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, sm[w]);
    float wt[NW];
    float tot = 0.f;
    for (int w = 0; w < NW; ++w) {{ wt[w] = __expf(sm[w] - M); tot += sl[w] * wt[w]; }}
    const float inv = tot > 0.f ? 1.f / tot : 0.f;
    T* op = out + ((long long)b * H + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {{
        float o = 0.f;
        for (int w = 0; w < NW; ++w) o += sacc[w * D + d] * wt[w];
        op[d] = st(o * inv);
    }}
}}
"#
    ))
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
    use candle_core::Device;

    fn module(dtype: DType, head_dim: usize, page: usize) -> Result<(String, String)> {
        use std::collections::HashMap;
        use std::sync::{Mutex, OnceLock};
        static P: OnceLock<Mutex<HashMap<(DType, usize, usize), String>>> = OnceLock::new();
        let name = format!("llm_kvq8_{dtype:?}_{head_dim}_{page}");
        let mut c = P.get_or_init(|| Mutex::new(HashMap::new())).lock().map_err(|_| anyhow!("ptx cache poisoned"))?;
        if let Some(p) = c.get(&(dtype, head_dim, page)) {
            return Ok((name, p.clone()));
        }
        let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(kernel_source(dtype, head_dim, page)?)
            .map_err(|e| anyhow!("NVRTC compile of {name} failed: {e:?}"))?
            .to_src();
        c.insert((dtype, head_dim, page), p.clone());
        Ok((name, p))
    }

    fn view<'a, U: candle_core::cuda_backend::CudaDType>(s: &'a candle_core::Storage, l: &candle_core::Layout) -> Result<CudaView<'a, U>> {
        let candle_core::Storage::Cuda(cs) = s else { bail!("expected CUDA storage") };
        Ok(cs.as_cuda_slice::<U>()?.slice(l.start_offset()..))
    }

    /// An int8 page pool `[blocks, PAGE, n_kv, D]` (U8) with its scales
    /// `[blocks, PAGE, n_kv]` (F32), both contiguous: the kernels address
    /// them by flat offsets. Returns `(blocks, PAGE, n_kv, D)`.
    fn check_pool(op: &str, pool: &Tensor, scales: &Tensor) -> Result<(usize, usize, usize, usize)> {
        let (blocks, page, kvh, hd) = pool.dims4()?;
        if pool.dtype() != DType::U8 || scales.dtype() != DType::F32 {
            bail!("{op}: pool/scales dtypes {:?}/{:?}, expected U8/F32", pool.dtype(), scales.dtype());
        }
        if scales.dims() != [blocks, page, kvh] {
            bail!("{op}: scales {:?} do not match pool [{blocks}, {page}, {kvh}, {hd}]", scales.dims());
        }
        if !pool.is_contiguous() || !scales.is_contiguous() {
            bail!("{op}: pool and scales must be contiguous");
        }
        Ok((blocks, page, kvh, hd))
    }

    fn cuda_dev(t: &Tensor) -> Result<candle_core::CudaDevice> {
        match t.device() {
            Device::Cuda(d) => Ok(d.clone()),
            _ => bail!("int8 KV kernels require a CUDA tensor"),
        }
    }

    /// Activation-dtype dispatch: `$a` names tensors viewed as the activation type.
    macro_rules! act_views {
        ($dt:expr, [$($a:ident),*], $body:expr) => {{
            $( let $a = $a.storage_and_layout(); )*
            match $dt {
                DType::BF16 => { $( let $a = view::<half::bf16>(&$a.0, $a.1)?; )* $body }
                DType::F16 => { $( let $a = view::<half::f16>(&$a.0, $a.1)?; )* $body }
                DType::F32 => { $( let $a = view::<f32>(&$a.0, $a.1)?; )* $body }
                other => bail!("int8 KV kernels: unsupported activation dtype {other:?}"),
            }
        }};
    }

    pub(super) fn write(pool: &Tensor, scales: &Tensor, slots: &Tensor, rows: &Tensor) -> Result<()> {
        let cd = cuda_dev(pool)?;
        let (_, page, kvh, hd) = check_pool("kv_q8_write", pool, scales)?;
        let tokens = slots.dim(0)?;
        if tokens == 0 {
            return Ok(());
        }
        if rows.dims() != [tokens, kvh * hd] || slots.dtype() != DType::U32 || !slots.is_contiguous() {
            bail!("kv_q8_write: rows {:?} / {tokens} u32 slots, expected rows [{tokens}, {}]", rows.dims(), kvh * hd);
        }
        let rows = rows.contiguous()?;
        let (name, p) = module(rows.dtype(), hd, page)?;
        let func = cd.get_or_load_custom_func("kv_q8_write", &name, &p)?;
        let cfg = LaunchConfig { grid_dim: (tokens as u32, kvh as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let kvh = kvh as i32;
        let (ps, ss, sl) = (pool.storage_and_layout(), scales.storage_and_layout(), slots.storage_and_layout());
        let (pv, sv, slv) = (view::<u8>(&ps.0, ps.1)?, view::<f32>(&ss.0, ss.1)?, view::<u32>(&sl.0, sl.1)?);
        let dt = rows.dtype();
        let rr = &rows;
        act_views!(dt, [rr], {
            let mut b = func.builder();
            b.arg(&rr).arg(&slv).arg(&pv).arg(&sv).arg(&kvh);
            // SAFETY: args match `kv_q8_write`; rows is [tokens, kvh*hd] contiguous,
            // every slot < blocks*page indexes inside pool/scales (scheduler-owned blocks).
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("kv_q8_write launch: {e:?}"))?;
        });
        Ok(())
    }

    pub(super) fn dequant(pool: &Tensor, scales: &Tensor, src: &Tensor, dtype: DType) -> Result<Tensor> {
        let cd = cuda_dev(pool)?;
        let (_, page, kvh, hd) = check_pool("kv_q8_dequant", pool, scales)?;
        let n = src.dim(0)?;
        if src.rank() != 1 || src.dtype() != DType::U32 || !src.is_contiguous() {
            bail!("kv_q8_dequant: src must be a contiguous [n] u32 block list");
        }
        let out = Tensor::zeros((n, page, kvh, hd), dtype, pool.device())?;
        if n == 0 {
            return Ok(out);
        }
        let (name, p) = module(dtype, hd, page)?;
        let func = cd.get_or_load_custom_func("kv_q8_dequant", &name, &p)?;
        let cfg = LaunchConfig { grid_dim: ((n * page) as u32, kvh as u32, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
        let kvh = kvh as i32;
        let (ps, ss, sr) = (pool.storage_and_layout(), scales.storage_and_layout(), src.storage_and_layout());
        let (pv, sv, srv) = (view::<u8>(&ps.0, ps.1)?, view::<f32>(&ss.0, ss.1)?, view::<u32>(&sr.0, sr.1)?);
        let oo = &out;
        act_views!(dtype, [oo], {
            let mut b = func.builder();
            b.arg(&pv).arg(&sv).arg(&srv).arg(&oo).arg(&kvh);
            // SAFETY: args match `kv_q8_dequant`; out holds n*page*kvh*hd elements,
            // src lists n valid block ids of pool.
            unsafe { b.launch(cfg) }.map_err(|e| anyhow!("kv_q8_dequant launch: {e:?}"))?;
        });
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode(
        q: &Tensor,
        k: &Tensor,
        ks: &Tensor,
        v: &Tensor,
        vs: &Tensor,
        table: &Tensor,
        cu_k: &Tensor,
        scale: f32,
        window_left: Option<usize>,
    ) -> Result<Tensor> {
        let cd = cuda_dev(q)?;
        let (b, h, hd) = q.dims3()?;
        let (_, page, kvh, khd) = check_pool("attn_q8_decode", k, ks)?;
        check_pool("attn_q8_decode", v, vs)?;
        if v.dims() != k.dims() {
            bail!("attn_q8_decode: V pool {:?} != K pool {:?}", v.dims(), k.dims());
        }
        if khd != hd || kvh == 0 || h % kvh != 0 {
            bail!("attn_q8_decode: q [{b},{h},{hd}] incompatible with KV pool [*, {page}, {kvh}, {khd}]");
        }
        if table.rank() != 2 || table.dim(0)? != b || table.dtype() != DType::U32 {
            bail!("attn_q8_decode: block table {:?} {:?}, expected [{b}, max_blocks] u32", table.dims(), table.dtype());
        }
        if cu_k.elem_count() != b + 1 || cu_k.dtype() != DType::U32 || !cu_k.is_contiguous() {
            bail!("attn_q8_decode: cu_seqlens_k needs {} contiguous u32 entries, got {}", b + 1, cu_k.elem_count());
        }
        let maxb = table.dim(1)? as i32;
        let q = q.contiguous()?;
        let table = table.contiguous()?;
        let dt = q.dtype();
        let out = Tensor::zeros((b, h, hd), dt, q.device())?;
        let (name, p) = module(dt, hd, page)?;
        let func = cd.get_or_load_custom_func("attn_q8_decode", &name, &p)?;
        let cfg = LaunchConfig { grid_dim: (h as u32, b as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (hi, kvhi) = (h as i32, kvh as i32);
        let wl: i32 = window_left.map(|w| w.min(i32::MAX as usize) as i32).unwrap_or(-1);
        let (kg, ksg, vg, vsg, tg, cg) = (
            k.storage_and_layout(),
            ks.storage_and_layout(),
            v.storage_and_layout(),
            vs.storage_and_layout(),
            table.storage_and_layout(),
            cu_k.storage_and_layout(),
        );
        let (kv, ksv, vv, vsv, tv, cv) = (
            view::<u8>(&kg.0, kg.1)?,
            view::<f32>(&ksg.0, ksg.1)?,
            view::<u8>(&vg.0, vg.1)?,
            view::<f32>(&vsg.0, vsg.1)?,
            view::<u32>(&tg.0, tg.1)?,
            view::<u32>(&cg.0, cg.1)?,
        );
        let (qq, oo) = (&q, &out);
        act_views!(dt, [qq, oo], {
            let mut bld = func.builder();
            bld.arg(&qq).arg(&kv).arg(&ksv).arg(&vv).arg(&vsv).arg(&tv).arg(&cv).arg(&oo)
                .arg(&hi).arg(&kvhi).arg(&maxb).arg(&scale).arg(&wl);
            // SAFETY: args match `attn_q8_decode`; q/out are [b,h,hd] contiguous, table is
            // [b,maxb] with every referenced block inside the pools, cu_k has b+1 entries.
            unsafe { bld.launch(cfg) }.map_err(|e| anyhow!("attn_q8_decode launch: {e:?}"))?;
        });
        Ok(out)
    }
}

/// Quantize `rows` (`[tokens, n_kv * head_dim]`) into `pool`/`scales` at `slots`.
pub fn write(pool: &Tensor, scales: &Tensor, slots: &Tensor, rows: &Tensor) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        cuda::write(pool, scales, slots, rows)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (pool, scales, slots, rows);
        Err(anyhow!("int8 paged KV requires the `cuda` feature"))
    }
}

/// Dequantize the pages listed in `src` (`[n]` u32) to `[n, PAGE, n_kv, head_dim]`.
pub fn dequant(pool: &Tensor, scales: &Tensor, src: &Tensor, dtype: DType) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda::dequant(pool, scales, src, dtype)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (pool, scales, src, dtype);
        Err(anyhow!("int8 paged KV requires the `cuda` feature"))
    }
}

/// Decode attention (one query token per sequence) over int8 pages.
/// `q`: `[batch, heads, head_dim]`; returns the same shape and dtype.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    q: &Tensor,
    k: &Tensor,
    k_scale: &Tensor,
    v: &Tensor,
    v_scale: &Tensor,
    block_table: &Tensor,
    cu_seqlens_k: &Tensor,
    softmax_scale: f32,
    window_left: Option<usize>,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        cuda::decode(q, k, k_scale, v, v_scale, block_table, cu_seqlens_k, softmax_scale, window_left)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, k_scale, v, v_scale, block_table, cu_seqlens_k, softmax_scale, window_left);
        Err(anyhow!("int8 paged KV requires the `cuda` feature"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_generates_for_all_activation_dtypes() {
        for dt in [DType::F16, DType::BF16, DType::F32] {
            let s = kernel_source(dt, 128, 32).expect("source");
            assert!(s.contains("attn_q8_decode") && s.contains("#define D 128"));
        }
        assert!(kernel_source(DType::U8, 64, 32).is_err());
    }

    /// GPU kernels against an F32 reference (quantize -> attend). Runs only
    /// with a CUDA device present.
    #[cfg(feature = "cuda")]
    #[test]
    fn q8_decode_matches_reference() -> Result<()> {
        use candle_core::{Device, D};
        let dev = match Device::new_cuda(0) {
            Ok(d) => d,
            Err(_) => return Ok(()),
        };
        let (page, kvh, hd, h, nb) = (32usize, 2usize, 64usize, 4usize, 8usize);
        let lens = [5usize, 70];
        let k_pool = Tensor::zeros((nb, page, kvh, hd), DType::U8, &dev)?;
        let v_pool = Tensor::zeros((nb, page, kvh, hd), DType::U8, &dev)?;
        let k_sc = Tensor::zeros((nb, page, kvh), DType::F32, &dev)?;
        let v_sc = Tensor::zeros((nb, page, kvh), DType::F32, &dev)?;
        // seq0 -> blocks [3], seq1 -> blocks [0, 5, 6]
        let tables: [Vec<u32>; 2] = [vec![3], vec![0, 5, 6]];
        let mut refs = Vec::new();
        for (s, &len) in lens.iter().enumerate() {
            let k = Tensor::randn(0f32, 1f32, (len, kvh, hd), &dev)?;
            let v = Tensor::randn(0f32, 1f32, (len, kvh, hd), &dev)?;
            let slots: Vec<u32> = (0..len).map(|t| tables[s][t / page] * page as u32 + (t % page) as u32).collect();
            let slots = Tensor::new(slots.as_slice(), &dev)?;
            write(&k_pool, &k_sc, &slots, &k.reshape((len, kvh * hd))?)?;
            write(&v_pool, &v_sc, &slots, &v.reshape((len, kvh * hd))?)?;
            refs.push((k, v));
        }
        let q = Tensor::randn(0f32, 1f32, (2, h, hd), &dev)?;
        let mut table = vec![0u32; 2 * 3];
        for (s, t) in tables.iter().enumerate() {
            for (j, &b) in t.iter().enumerate() {
                table[s * 3 + j] = b;
            }
        }
        let table = Tensor::from_vec(table, (2, 3), &dev)?;
        let cu = Tensor::new(&[0u32, 5, 75], &dev)?;
        let scale = 1.0 / (hd as f32).sqrt();
        for window in [None, Some(16usize)] {
            let out = decode(&q, &k_pool, &k_sc, &v_pool, &v_sc, &table, &cu, scale, window)?;
            for (s, (k, v)) in refs.iter().enumerate() {
                let len = lens[s];
                let st = window.map(|w| len.saturating_sub(w + 1)).unwrap_or(0);
                let k = k.narrow(0, st, len - st)?;
                let v = v.narrow(0, st, len - st)?;
                for hh in 0..h {
                    let kh = hh / (h / kvh);
                    let qv = q.get(s)?.get(hh)?.contiguous()?; // [hd]
                    let kk = k.narrow(1, kh, 1)?.squeeze(1)?.contiguous()?; // [L, hd]
                    let vv = v.narrow(1, kh, 1)?.squeeze(1)?.contiguous()?;
                    let sc = (kk.matmul(&qv.unsqueeze(1)?)?.squeeze(1)? * scale as f64)?;
                    let p = candle_nn::ops::softmax(&sc, D::Minus1)?;
                    let want = p.unsqueeze(0)?.matmul(&vv)?.squeeze(0)?;
                    let got = out.get(s)?.get(hh)?;
                    let err = (want - got)?.abs()?.max(0)?.to_scalar::<f32>()?;
                    assert!(err < 0.05, "seq {s} head {hh} window {window:?}: max err {err}");
                }
            }
        }
        // dequant round trip of seq1's second page.
        let src = Tensor::new(&[5u32], &dev)?;
        let deq = dequant(&k_pool, &k_sc, &src, DType::F32)?; // [1, page, kvh, hd]
        let want = refs[1].0.narrow(0, page, page)?;
        let err = (deq.squeeze(0)? - want)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        assert!(err < 0.05, "dequant max err {err}");
        Ok(())
    }
}
