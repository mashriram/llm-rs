//! Fast host quantization to `Q8_0` and `Q4_0` blocks, byte for byte what
//! candle's scalar code produces. Loads quantize billions of values, and that
//! code calls a rounding function for each one.
//!
//! The loops are plain Rust the compiler vectorizes; on x86 they are compiled
//! again for AVX2 and AVX-512 and picked at run time.

use candle_core::quantized::GgmlDType;
use half::f16;

const BLOCK: usize = 32;

/// Whether [`blocks`] handles `dt`.
pub fn supports(dt: GgmlDType) -> bool {
    matches!(dt, GgmlDType::Q8_0 | GgmlDType::Q4_0)
}

/// Quantizes `xs` into `out`, which holds exactly its blocks.
pub fn blocks(dt: GgmlDType, xs: &[f32], out: &mut [u8]) -> anyhow::Result<()> {
    let whole = xs.len() % BLOCK == 0 && xs.len() / BLOCK * dt.type_size() == out.len();
    anyhow::ensure!(supports(dt) && whole, "{} values do not fill {} bytes of {dt:?} blocks", xs.len(), out.len());
    let q8 = dt == GgmlDType::Q8_0;
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl") {
            // SAFETY: the CPU has the features the function is compiled for.
            unsafe { avx512(q8, xs, out) };
            return Ok(());
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: as above.
            unsafe { avx2(q8, xs, out) };
            return Ok(());
        }
    }
    any(q8, xs, out);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn avx512(q8: bool, xs: &[f32], out: &mut [u8]) {
    any(q8, xs, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn avx2(q8: bool, xs: &[f32], out: &mut [u8]) {
    any(q8, xs, out)
}

#[inline(always)]
fn any(q8: bool, xs: &[f32], out: &mut [u8]) {
    let (xs, _) = xs.as_chunks::<BLOCK>();
    if q8 {
        xs.iter().zip(out.as_chunks_mut::<34>().0).for_each(|(x, y)| q8_0(x, y));
    } else {
        xs.iter().zip(out.as_chunks_mut::<18>().0).for_each(|(x, y)| q4_0(x, y));
    }
}

/// The largest magnitude, NaN ignored.
#[inline(always)]
fn amax(xs: &[f32; BLOCK]) -> f32 {
    let mut m = [0f32; 16];
    for c in xs.as_chunks::<16>().0 {
        for (m, x) in m.iter_mut().zip(c) {
            let a = x.abs();
            *m = if a > *m { a } else { *m };
        }
    }
    m.into_iter().fold(0.0, |a, b| if b > a { b } else { a })
}

#[inline(always)]
fn inverse(d: f32) -> f32 {
    if d != 0.0 {
        1.0 / d
    } else {
        0.0
    }
}

#[inline(always)]
fn q8_0(xs: &[f32; BLOCK], out: &mut [u8; 34]) {
    let d = amax(xs) / 127.0;
    let id = inverse(d);
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    for (y, x) in out[2..].iter_mut().zip(xs) {
        // Rounds half away from zero: the constant is the largest value
        // below 0.5, so what is just under a half does not round up.
        let v = x * id;
        *y = (v + 0.499_999_97_f32.copysign(v)) as i8 as u8;
    }
}

#[inline(always)]
fn q4_0(xs: &[f32; BLOCK], out: &mut [u8; 18]) {
    let amax = amax(xs);
    // The first of the largest values: its sign decides which end is exact.
    let max = xs.iter().copied().find(|x| x.abs() == amax).unwrap_or(0.0);
    let d = max / -8.0;
    let id = inverse(d);
    out[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
    let mut q = [0u8; BLOCK];
    for (q, x) in q.iter_mut().zip(xs) {
        *q = ((x * id + 8.5) as u8).min(15);
    }
    for (j, y) in out[2..].iter_mut().enumerate() {
        *y = q[j] | q[16 + j] << 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QTensor;
    use candle_core::{Device, Tensor};

    #[test]
    fn bytes_equal_candles() -> anyhow::Result<()> {
        let mut xs = Tensor::randn(0f32, 1.0, 1 << 18, &Device::Cpu)?.to_vec1::<f32>()?;
        // Blocks of zeros, of ties, of exact halves and of extreme sizes.
        xs[..32].fill(0.0);
        for (i, x) in xs[32..64].iter_mut().enumerate() {
            *x = if i % 2 == 0 { -1.5 } else { 1.5 };
        }
        for (i, x) in xs[64..128].iter_mut().enumerate() {
            *x = (i as f32 - 31.5).clamp(-127.0, 127.0);
        }
        xs[64] = 127.0;
        xs[96] = -127.0;
        xs[128..160].iter_mut().for_each(|x| *x *= 1e-30);
        xs[160..192].iter_mut().for_each(|x| *x *= 1e4);
        xs[192] = -0.0;
        let t = Tensor::from_slice(&xs, xs.len(), &Device::Cpu)?;
        type Run = fn(bool, &[f32], &mut [u8]);
        for dt in [GgmlDType::Q8_0, GgmlDType::Q4_0] {
            let want = QTensor::quantize(&t, dt)?.data()?.to_vec();
            let mut got = vec![0u8; want.len()];
            blocks(dt, &xs, &mut got)?;
            assert!(got == want, "{dt:?}");
            let plain: Run = any;
            got.fill(0);
            plain(dt == GgmlDType::Q8_0, &xs, &mut got);
            assert!(got == want, "{dt:?} without CPU features");
            assert!(blocks(dt, &xs[..33], &mut got).is_err());
        }
        assert!(blocks(GgmlDType::Q4K, &xs, &mut []).is_err());
        Ok(())
    }
}
