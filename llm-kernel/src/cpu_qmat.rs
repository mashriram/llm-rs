//! CPU matmul by GGML block weights read where they are.
//!
//! `y[m, n] = x[m, k] @ W[n, k]^T`. A weight block is expanded to bytes in
//! registers once and multiplied with a tile of activation rows, so prompt
//! processing needs no rearranged second copy of the weights in memory, and
//! the weights may be a read-only view of the model file.
//!
//! With enough rows, 16 weight rows at a time are first interleaved into a
//! small scratch panel, which one register then multiplies with four
//! activations of each row; the panel is dropped after use.
//!
//! On x86 with AVX-512 VNNI every format has a kernel here. Elsewhere the dot
//! products are candle's own, or `cpu_qgemv`'s for the formats candle only has
//! scalar code for.

use std::ops::Range;

use anyhow::{bail, ensure, Result};
use candle_core::quantized::k_quants::{BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ5K, BlockQ6K, BlockQ8K, BlockQ8_0};
use candle_core::quantized::{GgmlDType, GgmlType};

use crate::cpu_qgemv;

/// Formats this module multiplies by.
pub fn supports(dt: GgmlDType) -> bool {
    use GgmlDType::*;
    cpu_qgemv::supports(dt) || matches!(dt, Q2K | Q3K | Q4K | Q5K | Q6K | Q4_0 | Q8_0)
}

/// Whether these kernels, rather than candle's, should run a dense matmul.
/// candle rearranges a private copy of the weights on x86; on ARM its
/// rearranged kernels are the only fast ones.
pub fn preferred(dt: GgmlDType) -> bool {
    cpu_qgemv::supports(dt) || (cfg!(target_arch = "x86_64") && supports(dt))
}

fn has_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Activation rows as int8, one scale and the sums of 16 per 256 values.
pub(crate) struct Wide {
    q: Vec<i8>,
    d: Vec<f32>,
    sums: Vec<i16>,
}

/// Rows of activations in the form a weight format multiplies with.
pub(crate) enum Rows {
    Wide(Wide),
    K(Vec<BlockQ8K>),
    Q8(Vec<BlockQ8_0>),
    Own(cpu_qgemv::XQ),
}

/// Formats with equal kinds share quantized activations.
#[derive(PartialEq, Eq, Clone, Copy)]
pub(crate) enum Kind {
    Wide,
    K,
    Q8,
    Own,
}

pub(crate) fn kind(dt: GgmlDType) -> Kind {
    match (dt.block_size() == 256, has_vnni()) {
        (true, true) => Kind::Wide,
        (true, false) => Kind::K,
        (false, true) => Kind::Own,
        (false, false) if cpu_qgemv::supports(dt) => Kind::Own,
        (false, false) => Kind::Q8,
    }
}

impl Rows {
    pub(crate) fn quantize(dt: GgmlDType, x: &[f32]) -> Self {
        fn all<T: GgmlType>(x: &[f32]) -> Vec<T> {
            let mut v = vec![T::zeros(); x.len() / T::BLCK_SIZE];
            T::from_float(x, &mut v);
            v
        }
        match kind(dt) {
            Kind::Wide => Rows::Wide(quantize_wide(x)),
            Kind::K => Rows::K(all(x)),
            Kind::Q8 => Rows::Q8(all(x)),
            Kind::Own => Rows::Own(cpu_qgemv::quantize_x(x)),
        }
    }
}

struct Shared<T>(*mut T);
// SAFETY: used only by workers that write disjoint elements.
unsafe impl<T> Sync for Shared<T> {}

fn quantize_wide(x: &[f32]) -> Wide {
    let blocks = x.len() / 256;
    let (mut q, mut d, mut sums) = (vec![0i8; blocks * 256], vec![0f32; blocks], vec![0i16; blocks * 16]);
    let (pq, pd, ps) = (&Shared(q.as_mut_ptr()), &Shared(d.as_mut_ptr()), &Shared(sums.as_mut_ptr()));
    let run = |r: Range<usize>| {
        for b in r {
            // SAFETY: `b < blocks`, each block is handled by one worker, and
            // the buffers outlive the parallel region.
            let (q, d, s) = unsafe {
                (std::slice::from_raw_parts_mut(pq.0.add(b * 256), 256), &mut *pd.0.add(b), std::slice::from_raw_parts_mut(ps.0.add(b * 16), 16))
            };
            *d = quantize_block(&x[b * 256..(b + 1) * 256], q, s);
        }
    };
    if blocks < 64 {
        run(0..blocks);
    } else {
        candle_core::utils::barrier_pool().execute_chunked(blocks, run);
    }
    Wide { q, d, sums }
}

/// 256 values to int8 and their sums of 16; returns the scale.
fn quantize_block(x: &[f32], q: &mut [i8], sums: &mut [i16]) -> f32 {
    #[inline(always)]
    fn plain(x: &[f32], q: &mut [i8], sums: &mut [i16]) -> f32 {
        let mut top = [0f32; 16];
        for c in x.chunks_exact(16) {
            top.iter_mut().zip(c).for_each(|(t, v)| *t = t.max(v.abs()));
        }
        let max = top.iter().copied().fold(0f32, f32::max);
        let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
        for ((x, q), s) in x.chunks_exact(16).zip(q.chunks_exact_mut(16)).zip(sums) {
            let mut sum = 0i32;
            for (q, x) in q.iter_mut().zip(x) {
                let v = (x * inv).round_ties_even() as i32;
                *q = v as i8;
                sum += v;
            }
            *s = sum as i16;
        }
        max / 127.0
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        fn wide(x: &[f32], q: &mut [i8], sums: &mut [i16]) -> f32 {
            plain(x, q, sums)
        }
        if has_vnni() {
            // SAFETY: `has_vnni` checked every feature `wide` enables.
            return unsafe { wide(x, q, sums) };
        }
    }
    plain(x, q, sums)
}

/// One 256-weight block as `d * scale[g] * u - dm * min[g]`, with a scale and
/// a minimum for every 16 weights.
#[repr(align(64))]
struct Super {
    u: [u8; 256],
    /// Repeated over the four 32-bit lanes that sum 16 products.
    scale: [i32; 64],
    min: [i16; 16],
    d: f32,
    dm: f32,
}

impl Super {
    const EMPTY: Super = Super { u: [0; 256], scale: [0; 64], min: [0; 16], d: 0.0, dm: 0.0 };

    #[inline(always)]
    fn set(&mut self, g: usize, scale: i32, min: i32) {
        self.scale[4 * g..4 * g + 4].fill(scale);
        self.min[g] = min as i16;
    }

    /// Scales, minimums and factors of `b`; the weights are left to `unpack`.
    #[inline(always)]
    fn header(&mut self, dt: GgmlDType, b: &[u8]) {
        let h = |o: usize| cpu_qgemv::half_at(b, o);
        let word = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        match dt {
            GgmlDType::Q4K | GgmlDType::Q5K => {
                (self.d, self.dm) = (h(0), h(2));
                let (a, m, c) = (word(4), word(8), word(12));
                let (low, two) = (0x0f0f_0f0f, 0x0303_0303);
                let s = [a & 0x3f3f_3f3f, (c & low) | (((a >> 6) & two) << 4)];
                let t = [m & 0x3f3f_3f3f, ((c >> 4) & low) | (((m >> 6) & two) << 4)];
                for i in 0..8 {
                    let at = |w: [u32; 2]| ((w[i / 4] >> (8 * (i % 4))) & 255) as i32;
                    let (scale, min) = (at(s), at(t));
                    self.set(2 * i, scale, min);
                    self.set(2 * i + 1, scale, min);
                }
            }
            GgmlDType::Q6K => {
                self.d = h(208);
                self.dm = self.d;
                for g in 0..16 {
                    let s = b[192 + g] as i8 as i32;
                    self.set(g, s, 32 * s);
                }
            }
            GgmlDType::Q3K => {
                self.d = h(108);
                self.dm = self.d;
                let s = &b[96..108];
                for g in 0..16 {
                    let low = if g < 8 { s[g] & 15 } else { s[g - 8] >> 4 };
                    let high = (s[8 + g % 4] >> (2 * (g / 4))) & 3;
                    let v = (low | (high << 4)) as i32 - 32;
                    self.set(g, v, 4 * v);
                }
            }
            // Q2K
            _ => {
                (self.d, self.dm) = (h(80), h(82));
                for g in 0..16 {
                    self.set(g, (b[g] & 15) as i32, (b[g] >> 4) as i32);
                }
            }
        }
    }

    /// The weights of `b` as unsigned bytes.
    #[inline(always)]
    fn unpack(&mut self, dt: GgmlDType, b: &[u8]) {
        let u = &mut self.u;
        match dt {
            GgmlDType::Q4K | GgmlDType::Q5K => {
                let (qh, qs) = if dt == GgmlDType::Q5K { (Some(&b[16..48]), &b[48..176]) } else { (None, &b[16..144]) };
                for (i, u) in u.iter_mut().enumerate() {
                    let (part, l) = (i / 32, i % 32);
                    let byte = qs[part / 2 * 32 + l];
                    *u = if part % 2 == 0 { byte & 15 } else { byte >> 4 };
                    if let Some(qh) = qh {
                        *u |= ((qh[l] >> part) & 1) << 4;
                    }
                }
            }
            GgmlDType::Q6K => {
                for (i, u) in u.iter_mut().enumerate() {
                    let (half, part, l) = (i / 128, i % 128 / 32, i % 32);
                    let byte = b[half * 64 + part % 2 * 32 + l];
                    let low = if part < 2 { byte & 15 } else { byte >> 4 };
                    *u = low | (((b[128 + half * 32 + l] >> (2 * part)) & 3) << 4);
                }
            }
            GgmlDType::Q3K => {
                for (i, u) in u.iter_mut().enumerate() {
                    let (half, part, l) = (i / 128, i % 128 / 32, i % 32);
                    *u = ((b[32 + half * 32 + l] >> (2 * part)) & 3) | (((b[l] >> (half * 4 + part)) & 1) << 2);
                }
            }
            // Q2K
            _ => {
                for (i, u) in u.iter_mut().enumerate() {
                    let (half, part, l) = (i / 128, i % 128 / 32, i % 32);
                    *u = (b[16 + half * 32 + l] >> (2 * part)) & 3;
                }
            }
        }
    }
}

/// Activation rows multiplied with one expansion of a weight row; keeps their
/// bytes in the second-level cache.
const TILE: usize = 48;

#[cfg(target_arch = "x86_64")]
mod vnni {
    use super::*;
    use std::arch::x86_64::*;

    /// The weights of a 256-weight block in four registers.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn weights(dt: GgmlDType, b: &[u8], sup: &mut Super) -> [__m512i; 4] {
        let low = _mm512_set1_epi8(15);
        // SAFETY (all loads): each stays inside the slice taken just before it.
        let load32 = |s: &[u8]| -> __m256i {
            let s = &s[..32];
            unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) }
        };
        let nibbles = |s: &[u8]| {
            let v = load32(s);
            _mm512_and_si512(low, _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v), _mm256_srli_epi16::<4>(v)))
        };
        match dt {
            GgmlDType::Q4K => {
                let qs = &b[16..144];
                [nibbles(qs), nibbles(&qs[32..]), nibbles(&qs[64..]), nibbles(&qs[96..])]
            }
            GgmlDType::Q5K => {
                let (qh, qs) = (load32(&b[16..48]), &b[48..176]);
                let high = |j: usize| {
                    let bit = |p: usize| _mm256_test_epi8_mask(qh, _mm256_set1_epi8((1u8 << p) as i8)) as u64;
                    _mm512_maskz_set1_epi8(bit(2 * j) | (bit(2 * j + 1) << 32), 16)
                };
                let part = |j: usize| _mm512_or_si512(nibbles(&qs[32 * j..]), high(j));
                [part(0), part(1), part(2), part(3)]
            }
            GgmlDType::Q6K => {
                let two = _mm256_set1_epi8(0x30);
                let half = |h: usize| {
                    let ql = &b[64 * h..64 * h + 64];
                    let ql = unsafe { _mm512_loadu_si512(ql.as_ptr() as *const __m512i) };
                    let qh = load32(&b[128 + 32 * h..160 + 32 * h]);
                    let pair = |a: __m256i, c: __m256i| {
                        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_and_si256(a, two)), _mm256_and_si256(c, two))
                    };
                    [
                        _mm512_or_si512(_mm512_and_si512(ql, low), pair(_mm256_slli_epi16::<4>(qh), _mm256_slli_epi16::<2>(qh))),
                        _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(ql), low), pair(qh, _mm256_srli_epi16::<2>(qh))),
                    ]
                };
                let ([a, b], [c, d]) = (half(0), half(1));
                [a, b, c, d]
            }
            _ => {
                sup.unpack(dt, b);
                let at = |j: usize| {
                    let s = &sup.u[64 * j..64 * j + 64];
                    unsafe { _mm512_loadu_si512(s.as_ptr() as *const __m512i) }
                };
                [at(0), at(1), at(2), at(3)]
            }
        }
    }

    /// The 6-bit scales of a Q4_K or Q5_K block over the 32-bit lanes that sum
    /// their weights' products, and its minimums, one per 16 weights.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn scales_and_mins(b: &[u8]) -> ([__m512i; 4], __m256i) {
        let word = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let (a, m, c) = (word(4), word(8), word(12));
        let (low, two) = (0x0f0f_0f0f, 0x0303_0303);
        let s = [a & 0x3f3f_3f3f, (c & low) | (((a >> 6) & two) << 4)];
        let t = [m & 0x3f3f_3f3f, ((c >> 4) & low) | (((m >> 6) & two) << 4)];
        let v = _mm_set_epi32(t[1] as i32, t[0] as i32, s[1] as i32, s[0] as i32);
        let wide = _mm512_cvtepu8_epi32(v);
        let pair = |j: i32| _mm512_permutexvar_epi32(_mm512_mask_set1_epi32(_mm512_set1_epi32(2 * j), 0xff00, 2 * j + 1), wide);
        ([pair(0), pair(1), pair(2), pair(3)], _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(v, v)))
    }

    /// `out[r - rows.start][i] = row r . x[pick[i]]` for 256-weight blocks.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) fn rows256(dt: GgmlDType, w: &[u8], k: usize, rows: Range<usize>, x: &Wide, pick: &[u32], out: &mut [f32]) {
        let (nb, bs) = (k / 256, dt.type_size());
        let mut sup = Super::EMPTY;
        let mut sums = [_mm512_setzero_ps(); TILE];
        let mut mins = [_mm256_setzero_ps(); TILE];
        for (ti, tile) in pick.chunks(TILE).enumerate() {
            for (r, out) in rows.clone().zip(out.chunks_exact_mut(pick.len())) {
                sums[..tile.len()].fill(_mm512_setzero_ps());
                mins[..tile.len()].fill(_mm256_setzero_ps());
                for (bi, b) in w[r * nb * bs..(r + 1) * nb * bs].chunks_exact(bs).enumerate() {
                    let u;
                    // SAFETY: `scale` holds 64 and `min` 16 elements.
                    let (scale, min) = if matches!(dt, GgmlDType::Q4K | GgmlDType::Q5K) {
                        u = weights(dt, b, &mut sup);
                        (sup.d, sup.dm) = (cpu_qgemv::half_at(b, 0), cpu_qgemv::half_at(b, 2));
                        scales_and_mins(b)
                    } else { sup.header(dt, b); u = weights(dt, b, &mut sup); unsafe {
                        // Only the low half may take part in the 16-bit
                        // products below: the sign bits of a negative scale
                        // times those of a negative sum would add one.
                        let low = _mm512_set1_epi32(0xffff);
                        let at = |j: usize| _mm512_and_si512(low, _mm512_loadu_si512(sup.scale.as_ptr().add(16 * j) as *const __m512i));
                        (
                            [at(0), at(1), at(2), at(3)],
                            _mm256_loadu_si256(sup.min.as_ptr() as *const __m256i),
                        )
                    } };
                    for ((sum, m), &p) in sums.iter_mut().zip(&mut mins).zip(tile) {
                        let at = p as usize * nb + bi;
                        let (q, s) = (&x.q[at * 256..at * 256 + 256], &x.sums[at * 16..at * 16 + 16]);
                        let mut acc = [_mm512_setzero_si512(); 2];
                        for j in 0..4 {
                            // SAFETY: `q` holds 256 bytes.
                            let v = unsafe { _mm512_loadu_si512(q.as_ptr().add(64 * j) as *const __m512i) };
                            // Four products of at most 63 * 127 fit 16 bits, so
                            // the scale multiplies the low half of each lane.
                            let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u[j], v);
                            acc[j % 2] = _mm512_dpwssd_epi32(acc[j % 2], dot, scale[j]);
                        }
                        let acc = _mm512_add_epi32(acc[0], acc[1]);
                        let dx = x.d[at];
                        *sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(sup.d * dx), *sum);
                        // SAFETY: `s` holds 16 values.
                        let s = unsafe { _mm256_loadu_si256(s.as_ptr() as *const __m256i) };
                        *m = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(s, min)), _mm256_set1_ps(sup.dm * dx), *m);
                    }
                }
                for ((o, s), m) in out[ti * TILE..].iter_mut().zip(&sums[..tile.len()]).zip(&mins) {
                    *o = _mm512_reduce_add_ps(_mm512_sub_ps(*s, _mm512_zextps256_ps512(*m)));
                }
            }
        }
    }

    /// `(u, d, m)` of a 32-weight block with weights `d * u + m`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn block32(dt: GgmlDType, b: &[u8]) -> (__m256i, f32, f32) {
        let h = cpu_qgemv::half_at;
        let d = h(b, 0);
        let (m, qh, qs) = match dt {
            GgmlDType::Q4_0 => (-8.0 * d, None, &b[2..18]),
            GgmlDType::Q4_1 => (h(b, 2), None, &b[4..20]),
            GgmlDType::Q5_0 => (-16.0 * d, Some(2), &b[6..22]),
            GgmlDType::Q5_1 => (h(b, 2), Some(4), &b[8..24]),
            // Q8_0, shifted to unsigned.
            _ => (-128.0 * d, None, &b[2..34]),
        };
        let u = if qs.len() == 32 {
            // SAFETY: `qs` holds 32 bytes.
            let v = unsafe { _mm256_loadu_si256(qs.as_ptr() as *const __m256i) };
            _mm256_xor_si256(v, _mm256_set1_epi8(-128))
        } else {
            // SAFETY: `qs` holds 16 bytes.
            let v = unsafe { _mm_loadu_si128(qs.as_ptr() as *const __m128i) };
            let v = _mm256_and_si256(_mm256_set1_epi8(15), _mm256_set_m128i(_mm_srli_epi16::<4>(v), v));
            match qh {
                Some(o) => {
                    let bits = u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
                    _mm256_or_si256(v, _mm256_maskz_set1_epi8(bits, 16))
                }
                None => v,
            }
        };
        (u, d, m)
    }

    /// Two neighbouring 32-weight blocks as unsigned bytes, as `block32`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    #[inline]
    fn pair32(dt: GgmlDType, a: &[u8], b: &[u8]) -> __m512i {
        let (at, wide) = match dt {
            GgmlDType::Q4_0 => (2, false),
            GgmlDType::Q4_1 => (4, false),
            GgmlDType::Q5_0 => (6, false),
            GgmlDType::Q5_1 => (8, false),
            _ => (2, true),
        };
        if wide {
            let (a, b) = (&a[at..at + 32], &b[at..at + 32]);
            // SAFETY: both hold 32 bytes.
            let v = unsafe {
                let (a, b) = (_mm256_loadu_si256(a.as_ptr() as *const __m256i), _mm256_loadu_si256(b.as_ptr() as *const __m256i));
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b)
            };
            return _mm512_xor_si512(v, _mm512_set1_epi8(-128));
        }
        let (qa, qb) = (&a[at..at + 16], &b[at..at + 16]);
        // SAFETY: both hold 16 bytes.
        let v = unsafe { _mm256_set_m128i(_mm_loadu_si128(qb.as_ptr() as *const __m128i), _mm_loadu_si128(qa.as_ptr() as *const __m128i)) };
        // Each block's low nibbles, then its high ones.
        let v = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3), _mm512_castsi256_si512(v));
        let v = _mm512_srlv_epi64(v, _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4));
        let v = _mm512_and_si512(v, _mm512_set1_epi8(15));
        let high = match dt {
            GgmlDType::Q5_0 => 2,
            GgmlDType::Q5_1 => 4,
            _ => return v,
        };
        let bits = |b: &[u8]| u32::from_le_bytes([b[high], b[high + 1], b[high + 2], b[high + 3]]) as u64;
        _mm512_or_si512(v, _mm512_maskz_set1_epi8(bits(a) | bits(b) << 32, 16))
    }

    /// Scales and offsets of four neighbouring 32-weight blocks.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    fn factors32(dt: GgmlDType, b: &[u8], bs: usize) -> (__m128, __m128) {
        let four = |o: usize| {
            let h = |i: usize| i16::from_le_bytes([b[i * bs + o], b[i * bs + o + 1]]);
            _mm_cvtph_ps(_mm_setr_epi16(h(0), h(1), h(2), h(3), 0, 0, 0, 0))
        };
        let d = four(0);
        let m = match dt {
            GgmlDType::Q4_1 | GgmlDType::Q5_1 => four(2),
            GgmlDType::Q4_0 => _mm_mul_ps(d, _mm_set1_ps(-8.0)),
            GgmlDType::Q5_0 => _mm_mul_ps(d, _mm_set1_ps(-16.0)),
            _ => _mm_mul_ps(d, _mm_set1_ps(-128.0)),
        };
        (d, m)
    }

    /// The same for 32-weight blocks.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub(super) fn rows32(dt: GgmlDType, w: &[u8], k: usize, rows: Range<usize>, x: &cpu_qgemv::XQ, pick: &[u32], out: &mut [f32]) {
        // Compiled per format, which leaves no branch inside the loops.
        match dt {
            GgmlDType::Q4_0 => rows32_of::<0, 18>(w, k, rows, x, pick, out),
            GgmlDType::Q4_1 => rows32_of::<1, 20>(w, k, rows, x, pick, out),
            GgmlDType::Q5_0 => rows32_of::<2, 22>(w, k, rows, x, pick, out),
            GgmlDType::Q5_1 => rows32_of::<3, 24>(w, k, rows, x, pick, out),
            _ => rows32_of::<4, 34>(w, k, rows, x, pick, out),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    fn rows32_of<const FORMAT: usize, const BS: usize>(w: &[u8], k: usize, rows: Range<usize>, x: &cpu_qgemv::XQ, pick: &[u32], out: &mut [f32]) {
        let dt = const { [GgmlDType::Q4_0, GgmlDType::Q4_1, GgmlDType::Q5_0, GgmlDType::Q5_1, GgmlDType::Q8_0][FORMAT] };
        let (nb, bs) = (k / 32, BS);
        let mut sums = [_mm256_setzero_ps(); TILE];
        let mut mins = [0f32; TILE];
        // Four blocks at a time; the last few one by one.
        let fours = nb / 4;
        let mut wide = [[_mm512_setzero_ps(); 2]; TILE];
        let mut offs = [_mm_setzero_ps(); TILE];
        let first = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        let last = _mm512_add_epi32(first, _mm512_set1_epi32(2));
        for (ti, tile) in pick.chunks(TILE).enumerate() {
            for (r, out) in rows.clone().zip(out.chunks_exact_mut(pick.len())) {
                sums[..tile.len()].fill(_mm256_setzero_ps());
                mins[..tile.len()].fill(0.0);
                let row = &w[r * nb * bs..(r + 1) * nb * bs];
                wide[..tile.len()].fill([_mm512_setzero_ps(); 2]);
                offs[..tile.len()].fill(_mm_setzero_ps());
                for (g, b) in row.chunks_exact(4 * bs).enumerate() {
                    let (d, m) = factors32(dt, b, bs);
                    let u = [pair32(dt, b, &b[bs..]), pair32(dt, &b[2 * bs..], &b[3 * bs..])];
                    for ((sum, off), &p) in wide.iter_mut().zip(&mut offs).zip(tile) {
                        let at = p as usize * nb + 4 * g;
                        let (q, xd, xs) = (&x.q[at * 32..at * 32 + 128], &x.d[at..at + 4], &x.s[at..at + 4]);
                        // SAFETY: `q` holds 128 bytes, `xd` and `xs` 4 values.
                        let (q0, q1, xd, xs) = unsafe {
                            (
                                _mm512_loadu_si512(q.as_ptr() as *const __m512i),
                                _mm512_loadu_si512(q.as_ptr().add(64) as *const __m512i),
                                _mm_loadu_ps(xd.as_ptr()),
                                _mm_loadu_ps(xs.as_ptr()),
                            )
                        };
                        let scale = _mm512_castps128_ps512(_mm_mul_ps(d, xd));
                        for ((sum, (u, q)), lanes) in sum.iter_mut().zip(u.into_iter().zip([q0, q1])).zip([first, last]) {
                            let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, q);
                            *sum = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), _mm512_permutexvar_ps(lanes, scale), *sum);
                        }
                        *off = _mm_fmadd_ps(m, xs, *off);
                    }
                }
                for (bi, b) in row.chunks_exact(bs).enumerate().skip(4 * fours) {
                    let (u, d, m) = block32(dt, b);
                    for ((sum, off), &p) in sums.iter_mut().zip(&mut mins).zip(tile) {
                        let at = p as usize * nb + bi;
                        let q = &x.q[at * 32..at * 32 + 32];
                        // SAFETY: `q` holds 32 bytes.
                        let v = unsafe { _mm256_loadu_si256(q.as_ptr() as *const __m256i) };
                        let dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, v);
                        *sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(d * x.d[at]), *sum);
                        *off += m * x.s[at];
                    }
                }
                for (i, o) in out[ti * TILE..].iter_mut().take(tile.len()).enumerate() {
                    let s = _mm512_add_ps(_mm512_add_ps(wide[i][0], wide[i][1]), _mm512_zextps256_ps512(sums[i]));
                    *o = _mm512_reduce_add_ps(_mm512_add_ps(s, _mm512_zextps128_ps512(offs[i]))) + mins[i];
                }
            }
        }
    }

    /// 16 weight rows, four consecutive weights of each per register, with
    /// `w = scale * u + offset` for every `group` weights of a row.
    pub(super) struct Panel {
        bytes: Vec<u8>,
        plain: Vec<u8>,
        scale: Vec<f32>,
        offset: Vec<f32>,
        group: usize,
    }

    impl Panel {
        pub(super) fn new(dt: GgmlDType, k: usize) -> Self {
            let group = if matches!(dt, GgmlDType::Q6K | GgmlDType::Q3K | GgmlDType::Q2K) { 16 } else { 32 };
            let groups = k / group * PANEL;
            // One spare register to align the panel to 64 bytes.
            Self { bytes: vec![0; k * PANEL + 64], plain: vec![0; k * PANEL], scale: vec![0.0; groups], offset: vec![0.0; groups], group }
        }

        fn start(&self) -> usize {
            self.bytes.as_ptr().align_offset(64).min(64)
        }

        /// Interleaves rows `rows` (at most 16) of `w`.
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
        pub(super) fn fill(&mut self, dt: GgmlDType, w: &[u8], k: usize, rows: Range<usize>) {
            let (block, bs) = (dt.block_size(), dt.type_size());
            let (nb, n) = (k / block, rows.len());
            if n < PANEL {
                self.plain.fill(0);
                self.scale.fill(0.0);
                self.offset.fill(0.0);
            }
            let mut sup = Super::EMPTY;
            for (lane, r) in rows.enumerate() {
                let plain = &mut self.plain[lane * k..(lane + 1) * k];
                for (bi, b) in w[r * nb * bs..(r + 1) * nb * bs].chunks_exact(bs).enumerate() {
                    if block == 256 {
                        sup.header(dt, b);
                        let u = weights(dt, b, &mut sup);
                        for (to, u) in plain[bi * 256..bi * 256 + 256].chunks_exact_mut(64).zip(u) {
                            // SAFETY: `to` holds 64 bytes.
                            unsafe { _mm512_storeu_si512(to.as_mut_ptr() as *mut __m512i, u) };
                        }
                        let step = self.group / 16;
                        for g in 0..16 / step {
                            let at = (bi * 16 / step + g) * PANEL + lane;
                            self.scale[at] = sup.d * sup.scale[4 * g * step] as f32;
                            self.offset[at] = -sup.dm * sup.min[g * step] as f32;
                        }
                    } else {
                        let (u, d, m) = block32(dt, b);
                        let to = &mut plain[bi * 32..bi * 32 + 32];
                        // SAFETY: `to` holds 32 bytes.
                        unsafe { _mm256_storeu_si256(to.as_mut_ptr() as *mut __m256i, u) };
                        self.scale[bi * PANEL + lane] = d;
                        self.offset[bi * PANEL + lane] = m;
                    }
                }
            }
            let start = self.start();
            let out = &mut self.bytes[start..start + k * PANEL];
            let mut c = 0;
            while c + 64 <= k {
                // SAFETY: row `l` of `plain` holds `c + 64 <= k` bytes, and
                // `out` 16 registers from `c * PANEL`.
                unsafe {
                    let mut v = [_mm512_setzero_si512(); 16];
                    for (l, v) in v.iter_mut().enumerate() {
                        *v = _mm512_loadu_si512(self.plain.as_ptr().add(l * k + c) as *const __m512i);
                    }
                    for (i, v) in transpose(v).into_iter().enumerate() {
                        _mm512_storeu_si512(out.as_mut_ptr().add(c * PANEL + 64 * i) as *mut __m512i, v);
                    }
                }
                c += 64;
            }
            for c in (c..k).step_by(4) {
                for l in 0..PANEL {
                    out[c * PANEL + 4 * l..c * PANEL + 4 * l + 4].copy_from_slice(&self.plain[l * k + c..l * k + c + 4]);
                }
            }
        }
    }

    /// 16 x 16 transpose of 32-bit elements.
    #[target_feature(enable = "avx512f")]
    #[inline]
    fn transpose(r: [__m512i; 16]) -> [__m512i; 16] {
        let mut a = r;
        for i in (0..16).step_by(4) {
            let (x0, x1) = (_mm512_unpacklo_epi32(r[i], r[i + 1]), _mm512_unpackhi_epi32(r[i], r[i + 1]));
            let (x2, x3) = (_mm512_unpacklo_epi32(r[i + 2], r[i + 3]), _mm512_unpackhi_epi32(r[i + 2], r[i + 3]));
            a[i] = _mm512_unpacklo_epi64(x0, x2);
            a[i + 1] = _mm512_unpackhi_epi64(x0, x2);
            a[i + 2] = _mm512_unpacklo_epi64(x1, x3);
            a[i + 3] = _mm512_unpackhi_epi64(x1, x3);
        }
        let mut b = a;
        for i in 0..4 {
            let (x0, x1) = (_mm512_shuffle_i32x4::<0x88>(a[i], a[i + 4]), _mm512_shuffle_i32x4::<0xdd>(a[i], a[i + 4]));
            let (x2, x3) = (_mm512_shuffle_i32x4::<0x88>(a[i + 8], a[i + 12]), _mm512_shuffle_i32x4::<0xdd>(a[i + 8], a[i + 12]));
            b[i] = _mm512_shuffle_i32x4::<0x88>(x0, x2);
            b[i + 4] = _mm512_shuffle_i32x4::<0x88>(x1, x3);
            b[i + 8] = _mm512_shuffle_i32x4::<0xdd>(x0, x2);
            b[i + 12] = _mm512_shuffle_i32x4::<0xdd>(x1, x3);
        }
        b
    }

    /// One activation row: bytes, a scale per `span` values, and
    /// `scale * sum` per weight group.
    pub(super) struct Token<'a> {
        pub q: &'a [i8],
        pub d: &'a [f32],
        pub sums: &'a [f32],
    }

    /// All 16 rows of `p` times `T` activation rows.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) fn multiply<const T: usize>(p: &Panel, k: usize, span: usize, x: [&Token<'_>; T]) -> [[f32; PANEL]; T] {
        let (groups, per_span, quads) = (k / p.group, span / p.group, p.group / 4);
        let start = p.start();
        let bytes = &p.bytes[start..start + k * PANEL];
        assert!(p.scale.len() >= groups * PANEL && p.offset.len() >= groups * PANEL);
        for x in &x {
            assert!(x.q.len() >= k && x.d.len() * span >= k && x.sums.len() >= groups);
        }
        let mut acc = [_mm512_setzero_ps(); T];
        let mut part = [_mm512_setzero_ps(); T];
        for g in 0..groups {
            let mut dot = [_mm512_setzero_si512(); T];
            // SAFETY: groups * quads * 4 = k, so every read is inside the
            // slices whose lengths were checked above.
            unsafe {
                for c in g * quads..(g + 1) * quads {
                    let w = _mm512_loadu_si512(bytes.as_ptr().add(c * 64) as *const __m512i);
                    for t in 0..T {
                        let v = (x[t].q.as_ptr().add(4 * c) as *const i32).read_unaligned();
                        dot[t] = _mm512_dpbusd_epi32(dot[t], w, _mm512_set1_epi32(v));
                    }
                }
                let scale = _mm512_loadu_ps(p.scale.as_ptr().add(g * PANEL));
                let offset = _mm512_loadu_ps(p.offset.as_ptr().add(g * PANEL));
                let last = (g + 1) % per_span == 0;
                for t in 0..T {
                    part[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot[t]), scale, part[t]);
                    acc[t] = _mm512_fmadd_ps(offset, _mm512_set1_ps(*x[t].sums.get_unchecked(g)), acc[t]);
                    if last {
                        acc[t] = _mm512_fmadd_ps(part[t], _mm512_set1_ps(*x[t].d.get_unchecked(g / per_span)), acc[t]);
                        part[t] = _mm512_setzero_ps();
                    }
                }
            }
        }
        let mut out = [[0f32; PANEL]; T];
        for (o, a) in out.iter_mut().zip(acc) {
            // SAFETY: `o` holds 16 values.
            unsafe { _mm512_storeu_ps(o.as_mut_ptr(), a) };
        }
        out
    }

    /// `dots` by way of panels.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) fn panels(dt: GgmlDType, w: &[u8], k: usize, rows: Range<usize>, x: &Rows, pick: &[u32], out: &mut [f32]) {
        let mut p = Panel::new(dt, k);
        let groups = k / p.group;
        let (span, q, d) = match x {
            Rows::Wide(x) => (256, &x.q, &x.d),
            Rows::Own(x) => (32, &x.q, &x.d),
            _ => return,
        };
        let sums: std::borrow::Cow<'_, [f32]> = match x {
            Rows::Own(x) => (&x.s[..]).into(),
            Rows::Wide(x) => {
                let per = p.group / 16;
                let mut v = vec![0f32; pick.len() * groups];
                for (v, &t) in v.chunks_exact_mut(groups).zip(pick) {
                    for (g, v) in v.iter_mut().enumerate() {
                        let at = t as usize * (k / 16) + g * per;
                        let sum: i32 = x.sums[at..at + per].iter().map(|&s| s as i32).sum();
                        *v = x.d[at / 16] * sum as f32;
                    }
                }
                v.into()
            }
            _ => return,
        };
        let tokens: Vec<Token<'_>> = pick
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                let t = t as usize;
                let s = if span == 256 { i } else { t };
                Token { q: &q[t * k..(t + 1) * k], d: &d[t * (k / span)..(t + 1) * (k / span)], sums: &sums[s * groups..(s + 1) * groups] }
            })
            .collect();
        for (first, out) in rows.clone().step_by(PANEL).zip(out.chunks_mut(PANEL * pick.len())) {
            let n = (rows.end - first).min(PANEL);
            p.fill(dt, w, k, first..first + n);
            let mut put = |t: usize, y: &[f32; PANEL]| {
                for (l, y) in y[..n].iter().enumerate() {
                    out[l * pick.len() + t] = *y;
                }
            };
            for (i, c) in tokens.chunks(4).enumerate() {
                if let [a, b, c, d] = c {
                    for (j, y) in multiply(&p, k, span, [a, b, c, d]).iter().enumerate() {
                        put(4 * i + j, y);
                    }
                } else {
                    for (j, t) in c.iter().enumerate() {
                        put(4 * i + j, &multiply(&p, k, span, [t])[0]);
                    }
                }
            }
        }
    }
}

/// Weight rows interleaved into one panel, and the least activation rows that
/// repay interleaving them.
const PANEL: usize = 16;
#[cfg(target_arch = "x86_64")]
const PANEL_MIN: usize = 6;

/// `out[r - rows.start][i] = row r . x[pick[i]]` for `w` `[_, k]` of `dt`.
pub(crate) fn dots(dt: GgmlDType, w: &[u8], k: usize, rows: Range<usize>, x: &Rows, pick: &[u32], out: &mut [f32]) -> Result<()> {
    fn run<T: GgmlType>(w: &[u8], k: usize, rows: Range<usize>, x: &[T::VecDotType], pick: &[u32], out: &mut [f32]) -> Result<()> {
        let nb = k / T::BLCK_SIZE;
        let xb = k / T::VecDotType::BLCK_SIZE;
        // SAFETY: GGML blocks are plain integers and floats, valid for any
        // bytes; `align_to` returns a non-empty prefix if misaligned.
        let (pre, w, _) = unsafe { w.align_to::<T>() };
        ensure!(pre.is_empty(), "weight bytes are not aligned for their format");
        for (r, o) in rows.zip(out.chunks_mut(pick.len())) {
            let row = &w[r * nb..(r + 1) * nb];
            for (v, &p) in o.iter_mut().zip(pick) {
                let p = p as usize;
                *v = T::vec_dot(k, row, &x[p * xb..(p + 1) * xb]);
            }
        }
        Ok(())
    }
    ensure!(k % dt.block_size() == 0 && w.len() >= rows.end * (k / dt.block_size()) * dt.type_size(), "{dt:?} weight is too short");
    ensure!(out.len() >= rows.len() * pick.len(), "matmul output is too short");
    if pick.is_empty() {
        return Ok(());
    }
    match (dt, x) {
        #[cfg(target_arch = "x86_64")]
        (_, Rows::Wide(_) | Rows::Own(_)) if pick.len() >= PANEL_MIN && has_vnni() => {
            // SAFETY: `has_vnni` checked every feature the kernel enables.
            unsafe { vnni::panels(dt, w, k, rows, x, pick, out) };
            Ok(())
        }
        #[cfg(target_arch = "x86_64")]
        (_, Rows::Wide(x)) if dt.block_size() == 256 && has_vnni() => {
            // SAFETY: `has_vnni` checked every feature the kernel enables.
            unsafe { vnni::rows256(dt, w, k, rows, x, pick, out) };
            Ok(())
        }
        #[cfg(target_arch = "x86_64")]
        (_, Rows::Own(x)) if dt.block_size() == 32 && has_vnni() => {
            // SAFETY: as above.
            unsafe { vnni::rows32(dt, w, k, rows, x, pick, out) };
            Ok(())
        }
        (GgmlDType::Q2K, Rows::K(x)) => run::<BlockQ2K>(w, k, rows, x, pick, out),
        (GgmlDType::Q3K, Rows::K(x)) => run::<BlockQ3K>(w, k, rows, x, pick, out),
        (GgmlDType::Q4K, Rows::K(x)) => run::<BlockQ4K>(w, k, rows, x, pick, out),
        (GgmlDType::Q5K, Rows::K(x)) => run::<BlockQ5K>(w, k, rows, x, pick, out),
        (GgmlDType::Q6K, Rows::K(x)) => run::<BlockQ6K>(w, k, rows, x, pick, out),
        (GgmlDType::Q4_0, Rows::Q8(x)) => run::<BlockQ4_0>(w, k, rows, x, pick, out),
        (GgmlDType::Q8_0, Rows::Q8(x)) => run::<BlockQ8_0>(w, k, rows, x, pick, out),
        (dt, Rows::Own(x)) if cpu_qgemv::supports(dt) => {
            cpu_qgemv::rows(dt, w, dt.type_size(), k / 32, x, pick, rows.start, out);
            Ok(())
        }
        (dt, _) => bail!("activations are not quantized for {dt:?}"),
    }
}

/// `x` `[m, k]` row-major F32 times `w`, raw `[n, k]` blocks of `dt`, as
/// `[m, n]`, on candle's CPU worker pool.
pub fn matmul_t(dt: GgmlDType, w: &[u8], n: usize, k: usize, x: &[f32], m: usize) -> Result<Vec<f32>> {
    let mut out = vec![0f32; m * n];
    matmul_into(dt, w, n, k, x, m, &mut out)?;
    Ok(out)
}

/// [`matmul_t`] into a given buffer.
pub fn matmul_into(dt: GgmlDType, w: &[u8], n: usize, k: usize, x: &[f32], m: usize, out: &mut [f32]) -> Result<()> {
    ensure!(supports(dt), "cpu matmul: {dt:?} has no kernel here");
    ensure!(
        k % dt.block_size() == 0 && x.len() == m * k && w.len() >= n * (k / dt.block_size()) * dt.type_size() && out.len() == m * n,
        "cpu matmul: bad shapes n={n} k={k} m={m} (x {}, w {} bytes)",
        x.len(),
        w.len()
    );
    let xq = Rows::quantize(dt, x);
    let every: Vec<u32> = (0..m as u32).collect();
    let to = &Shared(out.as_mut_ptr());
    let failed = std::sync::Mutex::new(None);
    candle_core::utils::barrier_pool().execute_chunked(n.div_ceil(PANEL), |range| {
        let range = range.start * PANEL..(range.end * PANEL).min(n);
        let mut tmp = vec![0f32; range.len() * m];
        if let Err(e) = dots(dt, w, k, range.clone(), &xq, &every, &mut tmp) {
            if let Ok(mut f) = failed.lock() {
                *f = Some(e);
            }
            return;
        }
        for mi in 0..m {
            for (i, r) in range.clone().enumerate() {
                // SAFETY: r < n and mi < m, so the index is below m * n, the
                // length of `out`; no other worker has row r.
                unsafe { *to.0.add(mi * n + r) = tmp[i * m + mi] };
            }
        }
    });
    match failed.into_inner() {
        Ok(Some(e)) => Err(e),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QTensor;
    use candle_core::{Device, Tensor};

    fn floats<T: GgmlType>(blocks: &[T]) -> Vec<f32> {
        let mut out = vec![0f32; blocks.len() * T::BLCK_SIZE];
        T::to_float(blocks, &mut out);
        out
    }

    /// The kernels round activations to 8 bits per block and are exact from
    /// there on: the reference is the float product of the stored weights and
    /// activations rounded the same way.
    #[test]
    fn matches_the_rounded_float_product_in_every_format() -> Result<()> {
        use GgmlDType::*;
        let dev = Device::Cpu;
        let n = 37usize;
        for m in [1usize, 5, 11, 2 * TILE + 3] {
            for dt in [Q2K, Q3K, Q4K, Q5K, Q6K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0] {
                // Rows of 32-weight blocks need not fill whole registers.
                let k = if dt.block_size() == 32 { 480 } else { 512 };
                let w = Tensor::randn(0f32, 1.0, (n, k), &dev)?;
                let x = Tensor::randn(0f32, 1.0, (m, k), &dev)?;
                let xs = x.flatten_all()?.to_vec1::<f32>()?;
                let q = QTensor::quantize(&w, dt)?;
                // Rounded the way this CPU's kernel for `dt` rounds. Candle
                // keeps the step of a Q8_0 block in 16 bits.
                let block = dt.block_size();
                let ours = |q: &[i8], d: &[f32]| q.iter().enumerate().map(|(i, &c)| c as f32 * d[i / block]).collect::<Vec<f32>>();
                let (rounded, half) = match Rows::quantize(dt, &xs) {
                    Rows::Own(q) => (ours(&q.q, &q.d), 0.501),
                    Rows::Wide(q) => (ours(&q.q, &q.d), 0.501),
                    Rows::Q8(b) => (floats(&b), 0.57),
                    Rows::K(b) => (floats(&b), 0.501),
                };
                for ((x, r), i) in xs.iter().zip(&rounded).zip(0..) {
                    let top = xs[i / block * block..][..block].iter().fold(0f32, |a, v| a.max(v.abs()));
                    assert!((x - r).abs() <= half * top / 127.0, "{dt:?}: activation {x} became {r}");
                }
                let rounded = Tensor::from_vec(rounded, (m, k), &dev)?;
                let want = rounded.matmul(&q.dequantize(&dev)?.t()?)?.flatten_all()?.to_vec1::<f32>()?;
                let got = matmul_t(dt, &q.data()?, n, k, &xs, m)?;
                let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() <= 1e-4 * scale, "{dt:?} m={m}: {g} vs {w} (scale {scale})");
                }
            }
        }
        Ok(())
    }

    /// Speed next to candle's kernels: `cargo test --release -p llm-kernel
    /// cpu_qmat -- --ignored --nocapture`.
    #[test]
    #[ignore = "benchmark"]
    fn bench() -> Result<()> {
        use candle_core::{quantized::QMatMul, Module};
        let dev = Device::Cpu;
        let (n, k) = (8192usize, 2048usize);
        let w = Tensor::randn(0f32, 1.0, (n, k), &dev)?;
        for dt in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K, GgmlDType::Q4_0, GgmlDType::Q8_0] {
            let q = QTensor::quantize(&w, dt)?;
            let data = q.data()?.to_vec();
            let qm = QMatMul::from_qtensor(q)?;
            for m in [1usize, 4, 64] {
                let x = Tensor::randn(0f32, 1.0, (m, k), &dev)?;
                let xs = x.flatten_all()?.to_vec1::<f32>()?;
                let best = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
                    let mut t = f64::MAX;
                    for _ in 0..12 {
                        let t0 = std::time::Instant::now();
                        f()?;
                        t = t.min(t0.elapsed().as_secs_f64());
                    }
                    Ok((n * k * m) as f64 / t / 1e9)
                };
                let a = best(&mut || matmul_t(dt, &data, n, k, &xs, m).map(|_| ()))?;
                let b = best(&mut || Ok(qm.forward(&x).map(|_| ())?))?;
                println!("{dt:?} m={m}: here {a:.0}, candle {b:.0} GMAC/s");
            }
        }
        Ok(())
    }
}
