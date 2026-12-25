//! Multithreaded CPU matmul for the simple GGML block formats whose candle
//! CPU kernels are scalar (`Q4_1`, `Q5_0`, `Q5_1`; measured 4-20x slower than
//! candle's SIMD `Q4_0`/`Q8_0`/k-quant kernels on an AVX-512 x86 host).
//!
//! `y[m, n] = x[m, k] @ W[n, k]^T`: activations are quantized to int8 per
//! 32-element block once (as ggml/candle do), each weight block is unpacked
//! to its small integers and dotted in i32, then scaled. Rows of `W` are
//! split across candle's CPU worker pool; the fixed-size inner loops vectorize, and an
//! AVX2/FMA build of them is selected at runtime on x86_64.

use anyhow::{anyhow, Result};
use candle_core::quantized::GgmlDType;

/// Formats this module accelerates (others go to candle).
pub fn supports(dt: GgmlDType) -> bool {
    matches!(dt, GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1)
}

/// The finite half-precision number at `b[o..]`, without the run-time CPU
/// check `half` makes for each one.
#[inline(always)]
pub(crate) fn half_at(b: &[u8], o: usize) -> f32 {
    let h = u16::from_le_bytes([b[o], b[o + 1]]) as u32;
    let magnitude = f32::from_bits((h & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(magnitude.to_bits() | (h & 0x8000) << 16)
}

#[inline(always)]
fn f16_at(b: &[u8], o: usize) -> f32 {
    half_at(b, o)
}

/// Activations quantized per 32-element block: `q` int8, scale `d`, and
/// `s = d * sum(q)` (for the formats' offset term).
pub(crate) struct XQ {
    pub(crate) q: Vec<i8>,
    pub(crate) d: Vec<f32>,
    pub(crate) s: Vec<f32>,
}

pub(crate) fn quantize_x(x: &[f32]) -> XQ {
    let nblk = x.len() / 32;
    let mut q = vec![0i8; x.len()];
    let mut d = vec![0f32; nblk];
    let mut s = vec![0f32; nblk];
    quantize_blocks(x, &mut q, &mut d, &mut s);
    XQ { q, d, s }
}

crate::cpu_simd::per_cpu! {
    fn quantize_blocks(x: &[f32], q: &mut [i8], d: &mut [f32], s: &mut [f32]) {
        for (((xs, q), d), s) in x.as_chunks::<32>().0.iter().zip(q.as_chunks_mut::<32>().0).zip(d).zip(s) {
            let mut top = [0f32; 16];
            for half in xs.as_chunks::<16>().0 {
                for (t, v) in top.iter_mut().zip(half) {
                    let a = v.abs();
                    *t = if a > *t { a } else { *t };
                }
            }
            let amax = top.into_iter().fold(0f32, |a, v| if v > a { v } else { a });
            let db = amax / 127.0;
            let inv = if db > 0.0 { 1.0 / db } else { 0.0 };
            let mut sum = 0i32;
            for (q, x) in q.iter_mut().zip(xs) {
                // Rounds half away from zero, as `f32::round` does.
                let v = x * inv;
                let v = (v + 0.499_999_97_f32.copysign(v)) as i32;
                *q = v as i8;
                sum += v;
            }
            *d = db;
            *s = db * sum as f32;
        }
    }
}

/// Unsigned 5/4-bit integer values of one weight block, plus `(d, m)` such
/// that `w = d * q + m`.
#[inline(always)]
fn unpack_block(dt: GgmlDType, b: &[u8], q: &mut [u8; 32]) -> (f32, f32) {
    let d = f16_at(b, 0);
    let (m, qh, qs) = match dt {
        GgmlDType::Q4_1 => (f16_at(b, 2), 0u32, &b[4..20]),
        GgmlDType::Q5_0 => (-16.0 * d, u32::from_le_bytes([b[2], b[3], b[4], b[5]]), &b[6..22]),
        // Q5_1
        _ => (f16_at(b, 2), u32::from_le_bytes([b[4], b[5], b[6], b[7]]), &b[8..24]),
    };
    for j in 0..16 {
        q[j] = qs[j] & 15;
        q[j + 16] = qs[j] >> 4;
    }
    for (j, v) in q.iter_mut().enumerate() {
        *v |= (((qh >> j) & 1) << 4) as u8;
    }
    (d, m)
}

/// Rows `r0..` of `W` against activation rows `pick` into `out` (`[rows, pick]`):
/// per block `sum_j w_j x_j = d_w d_x sum(q_w q_x) + m_w s_x` (integer dot).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rows_impl(dt: GgmlDType, w: &[u8], bs: usize, nb: usize, xq: &XQ, pick: &[u32], r0: usize, out: &mut [f32]) {
    let row_bytes = nb * bs;
    let mut q = [0u8; 32];
    for (ri, o) in out.chunks_mut(pick.len()).enumerate() {
        let r = r0 + ri;
        let wr = &w[r * row_bytes..(r + 1) * row_bytes];
        o.iter_mut().for_each(|v| *v = 0.0);
        for bi in 0..nb {
            let (d, mo) = unpack_block(dt, &wr[bi * bs..(bi + 1) * bs], &mut q);
            for (acc, &mi) in o.iter_mut().zip(pick) {
                let xb = mi as usize * nb + bi;
                let Ok(xs) = <&[i8; 32]>::try_from(&xq.q[xb * 32..xb * 32 + 32]) else { return };
                let mut dot = 0i32;
                for j in 0..32 {
                    dot += q[j] as i32 * xs[j] as i32;
                }
                *acc += d * xq.d[xb] * dot as f32 + mo * xq.s[xb];
            }
        }
    }
}

/// AVX2 rows: per block, nibbles + high bits expand to 32 unsigned bytes in
/// one register and `maddubs`/`madd` form the i32 dot with the int8
/// activations (the ggml technique).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_avx2(dt: GgmlDType, w: &[u8], bs: usize, nb: usize, xq: &XQ, pick: &[u32], r0: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (qh_off, qs_off, has_m) = match dt {
        GgmlDType::Q4_1 => (usize::MAX, 4usize, true),
        GgmlDType::Q5_0 => (2, 6, false),
        _ => (4, 8, true),
    };
    let row_bytes = nb * bs;
    let low = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let shuf = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
    let bitmask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
    let all = _mm256_set1_epi64x(-1);
    let five = _mm256_set1_epi8(0x10);
    for (ri, o) in out.chunks_mut(pick.len()).enumerate() {
        let r = r0 + ri;
        let wr = &w[r * row_bytes..(r + 1) * row_bytes];
        o.iter_mut().for_each(|v| *v = 0.0);
        for bi in 0..nb {
            let b = &wr[bi * bs..(bi + 1) * bs];
            let d = f16_at(b, 0);
            let mo = if has_m { f16_at(b, 2) } else { -16.0 * d };
            // SAFETY: `b` holds one full block (bs >= qs_off + 16 bytes), so
            // the unaligned 16-byte load reads inside it.
            let raw = _mm_loadu_si128(b.as_ptr().add(qs_off) as *const __m128i);
            let mut qv = _mm256_and_si256(low, _mm256_set_m128i(_mm_srli_epi16(raw, 4), raw));
            if qh_off != usize::MAX {
                let qh = u32::from_le_bytes([b[qh_off], b[qh_off + 1], b[qh_off + 2], b[qh_off + 3]]);
                let bits = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf);
                let set = _mm256_cmpeq_epi8(_mm256_or_si256(bits, bitmask), all);
                qv = _mm256_or_si256(qv, _mm256_and_si256(set, five));
            }
            for (acc, &mi) in o.iter_mut().zip(pick) {
                let xb = mi as usize * nb + bi;
                let xs = &xq.q[xb * 32..xb * 32 + 32];
                // SAFETY: `xs` is exactly 32 int8 values (sliced above).
                let xv = _mm256_loadu_si256(xs.as_ptr() as *const __m256i);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(qv, xv), ones);
                let h = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                let h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0b01_00_11_10));
                let h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0b10_11_00_01));
                let dot = _mm_cvtsi128_si32(h);
                *acc += d * xq.d[xb] * dot as f32 + mo * xq.s[xb];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rows(dt: GgmlDType, w: &[u8], bs: usize, nb: usize, xq: &XQ, pick: &[u32], r0: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: the CPU supports AVX2 and FMA (checked at runtime just
            // above), which is the only requirement `rows_avx2` adds over
            // the safe `rows_impl` it inlines.
            unsafe { rows_avx2(dt, w, bs, nb, xq, pick, r0, out) };
            return;
        }
    }
    rows_impl(dt, w, bs, nb, xq, pick, r0, out)
}

fn block_bytes(dt: GgmlDType) -> Result<usize> {
    Ok(match dt {
        GgmlDType::Q4_1 => 20,
        GgmlDType::Q5_0 => 22,
        GgmlDType::Q5_1 => 24,
        other => return Err(anyhow!("cpu_qgemv: unsupported {other:?}")),
    })
}

/// `x` `[m, k]` row-major F32, `w` raw `[n, k]` blocks of `dt` -> `[m, n]`.
pub fn matmul_t(dt: GgmlDType, w: &[u8], n: usize, k: usize, x: &[f32], m: usize) -> Result<Vec<f32>> {
    let bs = block_bytes(dt)?;
    if k % 32 != 0 || x.len() != m * k || w.len() < n * (k / 32) * bs {
        return Err(anyhow!("cpu_qgemv: bad shapes n={n} k={k} m={m} (x {}, w {} bytes)", x.len(), w.len()));
    }
    if m == 0 || n == 0 {
        return Ok(Vec::new());
    }
    let nb = k / 32;
    let xq = quantize_x(x);
    let every: Vec<u32> = (0..m as u32).collect();
    // Rows of W are spread over candle's CPU worker pool (the same spinning
    // pool its quantized matmuls use, so the two never oversubscribe cores;
    // a separate rayon pool measured 1.6x slower end to end).
    struct OutPtr(*mut f32);
    // SAFETY: workers write disjoint elements (distinct W rows `r`) of `out`,
    // which outlives `execute_chunked` (it returns only after all workers end).
    unsafe impl Sync for OutPtr {}
    let mut out = vec![0f32; m * n];
    let optr = OutPtr(out.as_mut_ptr());
    let optr = &optr;
    candle_core::utils::barrier_pool().execute_chunked(n, |range| {
        let mut tmp = vec![0f32; range.len() * m];
        rows(dt, w, bs, nb, &xq, &every, range.start, &mut tmp);
        for (i, r) in range.enumerate() {
            for mi in 0..m {
                // SAFETY: r < n and mi < m, so mi*n + r < m*n = out.len();
                // no other worker writes row r (ranges are disjoint).
                unsafe { *optr.0.add(mi * n + r) = tmp[i * m + mi] };
            }
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QTensor;
    use candle_core::{Device, Module, Tensor};

    #[test]
    fn matches_candle_reference() {
        let dev = Device::Cpu;
        let (n, k, m) = (48usize, 128usize, 3usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev).unwrap();
        let x = Tensor::randn(0f32, 1.0, (m, k), &dev).unwrap();
        for dt in [GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1] {
            let q = QTensor::quantize(&w, dt).unwrap();
            let want = x.matmul(&q.dequantize(&dev).unwrap().t().unwrap()).unwrap();
            let xs: Vec<f32> = x.flatten_all().unwrap().to_vec1().unwrap();
            let got = matmul_t(dt, &q.data().unwrap(), n, k, &xs, m).unwrap();
            let want: Vec<f32> = want.flatten_all().unwrap().to_vec1().unwrap();
            // int8 activations: error bounded by the block quantization step.
            let wscale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 0.02 * wscale, "{dt:?}: {g} vs {w} (scale {wscale})");
            }
            // candle's own path agrees up to its Q8 activation quantization.
            let cq = candle_core::quantized::QMatMul::from_qtensor(q).unwrap().forward(&x).unwrap();
            let cq: Vec<f32> = cq.flatten_all().unwrap().to_vec1().unwrap();
            let scale = cq.iter().fold(0f32, |a, c| a.max(c.abs()));
            for (g, c) in got.iter().zip(&cq) {
                assert!((g - c).abs() <= 0.05 * scale, "{dt:?} vs candle: {g} vs {c} (scale {scale})");
            }
        }
    }
}
